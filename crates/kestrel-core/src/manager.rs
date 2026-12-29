//! Session lifecycle management with 3-tier KV caching (Hot, Warm, Cold) and budget enforcement.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{Mutex, Notify};
use tracing::{debug, warn};

use crate::error::Error;
use crate::lru::LruCache;
use crate::session::{Session, SessionId, SessionMetadata, SessionSnapshot};
use crate::tier::{TierLevel, TierMetricsCounters, TierMetricsSnapshot, TierPolicy};
use crate::traits::{Backend, CompletionOptions, CompletionResult, SessionStore};

/// Orchestrates session lifecycle across Hot (VRAM), Warm (RAM), and Cold (disk) tiers.
pub struct SessionManager<B: Backend, S: SessionStore> {
    backend: Arc<B>,
    store: Arc<S>,
    hot: Arc<Mutex<LruCache<SessionId, Session>>>,
    warm: Arc<Mutex<LruCache<SessionId, SessionSnapshot>>>,
    session_locks: Arc<Mutex<HashMap<SessionId, Arc<Mutex<()>>>>>,
    writer_store: Option<Arc<dyn SessionStore>>,
    pending_writes: Arc<Mutex<HashMap<SessionId, (u64, SessionSnapshot)>>>,
    write_seq: Arc<AtomicU64>,
    write_notify: Arc<Notify>,
    write_lock: Arc<Mutex<()>>,
    worker_started: Arc<AtomicBool>,
    worker_shutdown: Arc<AtomicBool>,
    policy: TierPolicy,
    model_id: String,
    metrics: TierMetricsCounters,
}

impl<B: Backend, S: SessionStore> Drop for SessionManager<B, S> {
    fn drop(&mut self) {
        self.worker_shutdown.store(true, Ordering::Release);
        self.write_notify.notify_one();
    }
}

impl<B: Backend, S: SessionStore + 'static> SessionManager<B, S> {
    /// Enables or disables asynchronous write-back persistence to cold storage.
    ///
    /// When enabled, session snapshots are queued in memory and coalesced per session,
    /// then persisted by a background task without blocking completion responses.
    /// Use [`flush`](Self::flush) to force all pending writes to complete.
    pub fn with_async_write_back(mut self, enabled: bool) -> Self {
        if enabled {
            let store_dyn: Arc<dyn SessionStore> = Arc::clone(&self.store) as Arc<dyn SessionStore>;
            self.writer_store = Some(store_dyn);
            self.ensure_writer_started();
        } else {
            self.writer_store = None;
        }
        self
    }
}

impl<B: Backend, S: SessionStore> SessionManager<B, S> {
    /// Creates a new `SessionManager` with default environment-based tier policy and custom hot capacity.
    pub fn new(backend: Arc<B>, store: Arc<S>, hot_cap: usize, model: impl Into<String>) -> Self {
        let mut policy = TierPolicy::from_env();
        policy.max_hot_sessions = hot_cap;
        Self::with_policy(backend, store, policy, model)
    }

    /// Creates a new `SessionManager` configured with an explicit `TierPolicy`.
    pub fn with_policy(
        backend: Arc<B>,
        store: Arc<S>,
        policy: TierPolicy,
        model_id: impl Into<String>,
    ) -> Self {
        Self {
            backend,
            store,
            hot: Arc::new(Mutex::new(LruCache::new(policy.max_hot_sessions.max(1)))),
            warm: Arc::new(Mutex::new(LruCache::new(policy.max_warm_sessions.max(1)))),
            session_locks: Arc::new(Mutex::new(HashMap::new())),
            writer_store: None,
            pending_writes: Arc::new(Mutex::new(HashMap::new())),
            write_seq: Arc::new(AtomicU64::new(0)),
            write_notify: Arc::new(Notify::new()),
            write_lock: Arc::new(Mutex::new(())),
            worker_started: Arc::new(AtomicBool::new(false)),
            worker_shutdown: Arc::new(AtomicBool::new(false)),
            policy,
            model_id: model_id.into(),
            metrics: TierMetricsCounters::new(),
        }
    }

    /// Returns whether asynchronous write-back persistence is enabled.
    pub fn async_write_back_enabled(&self) -> bool {
        self.writer_store.is_some()
    }

    /// Returns the number of session snapshots currently queued for background persistence.
    pub async fn pending_write_count(&self) -> usize {
        self.pending_writes.lock().await.len()
    }

    /// Spawns the background write-back task if enabled, a Tokio runtime is active,
    /// and the worker has not already been started.
    fn ensure_writer_started(&self) {
        let Some(store) = self.writer_store.as_ref().cloned() else {
            return;
        };
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        if self
            .worker_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let pending_writes = Arc::clone(&self.pending_writes);
        let write_notify = Arc::clone(&self.write_notify);
        let write_lock = Arc::clone(&self.write_lock);
        let shutdown = Arc::clone(&self.worker_shutdown);

        tokio::spawn(async move {
            loop {
                write_notify.notified().await;
                if let Err(e) =
                    drain_pending_writes(store.as_ref(), &pending_writes, &write_lock).await
                {
                    warn!(error = %e, "Async write-back worker failed to persist session snapshot");
                }
                if shutdown.load(Ordering::Acquire) {
                    let _ =
                        drain_pending_writes(store.as_ref(), &pending_writes, &write_lock).await;
                    break;
                }
            }
        });
    }

    /// Flushes all pending asynchronous write-back snapshots to cold storage.
    pub async fn flush(&self) -> Result<(), Error> {
        drain_pending_writes(self.store.as_ref(), &self.pending_writes, &self.write_lock).await
    }

    async fn enqueue_write(&self, snapshot: SessionSnapshot) {
        let id = snapshot.metadata.id.clone();
        let seq = self.write_seq.fetch_add(1, Ordering::Relaxed) + 1;
        self.pending_writes.lock().await.insert(id, (seq, snapshot));
        self.ensure_writer_started();
        self.write_notify.notify_one();
    }

    async fn persist_snapshot(&self, snapshot: SessionSnapshot) -> Result<(), Error> {
        if self.writer_store.is_some() {
            self.enqueue_write(snapshot).await;
            Ok(())
        } else {
            self.store.save(&snapshot).await
        }
    }

    async fn get_session_lock(&self, id: &SessionId) -> Arc<Mutex<()>> {
        let mut locks = self.session_locks.lock().await;
        locks
            .entry(id.clone())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    async fn cleanup_session_lock(&self, id: &SessionId) {
        let mut locks = self.session_locks.lock().await;
        if let Some(lock) = locks.get(id) {
            if Arc::strong_count(lock) == 1 {
                locks.remove(id);
            }
        }
    }

    /// Returns the maximum capacity for hot active sessions.
    pub fn hot_capacity(&self) -> usize {
        self.policy.max_hot_sessions
    }

    /// Returns the active tier policy.
    pub fn policy(&self) -> &TierPolicy {
        &self.policy
    }

    /// Returns the number of sessions currently active in the hot (VRAM) tier.
    pub async fn hot_session_count(&self) -> usize {
        self.hot.lock().await.len()
    }

    /// Returns the number of sessions currently cached in the warm (RAM) tier.
    pub async fn warm_session_count(&self) -> usize {
        self.warm.lock().await.len()
    }

    /// Returns the total KV cache bytes currently resident in the hot tier.
    pub async fn hot_used_bytes(&self) -> usize {
        self.hot
            .lock()
            .await
            .values()
            .map(|s| s.metadata.kv_size_bytes)
            .sum()
    }

    /// Returns the total KV cache bytes currently resident in the warm tier.
    pub async fn warm_used_bytes(&self) -> usize {
        self.warm
            .lock()
            .await
            .values()
            .map(|s| s.metadata.kv_size_bytes)
            .sum()
    }

    /// Queries the current storage tier level of a given session.
    pub async fn session_tier(&self, id: &SessionId) -> Result<Option<TierLevel>, Error> {
        if self.hot.lock().await.contains_key(id) {
            Ok(Some(TierLevel::Hot))
        } else if self.warm.lock().await.contains_key(id) {
            Ok(Some(TierLevel::Warm))
        } else if self.pending_writes.lock().await.contains_key(id)
            || self.store.load(id).await?.is_some()
        {
            Ok(Some(TierLevel::Cold))
        } else {
            Ok(None)
        }
    }

    /// Generates a point-in-time metrics snapshot of tiering performance and utilization.
    pub async fn metrics_snapshot(&self) -> TierMetricsSnapshot {
        let (hot_sessions, hot_used) = {
            let h = self.hot.lock().await;
            (h.len(), h.values().map(|s| s.metadata.kv_size_bytes).sum())
        };
        let (warm_sessions, warm_used) = {
            let w = self.warm.lock().await;
            (w.len(), w.values().map(|s| s.metadata.kv_size_bytes).sum())
        };
        self.metrics.snapshot(
            hot_sessions,
            warm_sessions,
            hot_used,
            warm_used,
            &self.policy,
        )
    }

    /// Resolves a session for inference across Hot, Warm, Pending Write-Back, and Cold tiers.
    async fn resolve_session(&self, id: &SessionId) -> Result<Session, Error> {
        debug!(session = %id, "Resolving session across tiers");
        if let Some(session) = self.hot.lock().await.remove(id) {
            self.metrics.record_hot_hit();
            return Ok(session);
        }
        if let Some(snap) = self.warm.lock().await.remove(id) {
            self.metrics.record_warm_hit();
            self.metrics.record_promotion_warm_to_hot();
            return Ok(Session::from_snapshot(snap));
        }
        if let Some((_, snap)) = self.pending_writes.lock().await.get(id).cloned() {
            self.metrics.record_cold_hit();
            self.metrics.record_promotion_cold_to_hot();
            return Ok(Session::from_snapshot(snap));
        }
        if let Some(snap) = self.store.load(id).await? {
            self.metrics.record_cold_hit();
            self.metrics.record_promotion_cold_to_hot();
            return Ok(Session::from_snapshot(snap));
        }
        self.metrics.record_miss();
        Ok(Session::new(id.clone(), &self.model_id))
    }

    /// Resolves a session and switches model if override specified.
    async fn resolve_session_with_model(
        &self,
        id: &SessionId,
        model: Option<&str>,
    ) -> Result<Session, Error> {
        let mut session = self.resolve_session(id).await?;
        if let Some(target) = model.filter(|m| !m.is_empty() && *m != "default") {
            session.reset_for_model(target);
        }
        Ok(session)
    }

    async fn evict_hot_lru(&self, needed: usize) -> Vec<SessionSnapshot> {
        let (mut to_warm, mut hot) = (Vec::new(), self.hot.lock().await);
        while !hot.is_empty()
            && self.policy.exceeds_hot(
                hot.len(),
                hot.values().map(|s| s.metadata.kv_size_bytes).sum(),
                needed,
            )
        {
            if let Some((_, s)) = hot.pop_lru() {
                self.metrics.record_demotion_hot_to_warm();
                to_warm.push(s.to_snapshot());
            }
        }
        to_warm
    }

    async fn evict_warm_lru(&self, needed: usize) -> Vec<SessionSnapshot> {
        let (mut to_cold, mut warm) = (Vec::new(), self.warm.lock().await);
        while !warm.is_empty()
            && self.policy.exceeds_warm(
                warm.len(),
                warm.values().map(|s| s.metadata.kv_size_bytes).sum(),
                needed,
            )
        {
            if let Some((_, s)) = warm.pop_lru() {
                self.metrics.record_demotion_warm_to_cold();
                to_cold.push(s);
            }
        }
        to_cold
    }

    /// Commits an updated session back to the hot tier, enforcing hot and warm memory budgets.
    async fn commit_session(&self, id: &SessionId, s: Session) -> Result<(), Error> {
        self.persist_snapshot(s.to_snapshot()).await?;
        self.hot.lock().await.remove(id);
        let to_warm = self.evict_hot_lru(s.metadata.kv_size_bytes).await;
        self.hot.lock().await.put(id.clone(), s);
        for snap in to_warm {
            self.insert_warm(snap).await?;
        }
        Ok(())
    }

    /// Inserts a snapshot into the warm tier, enforcing warm capacity and byte budgets.
    async fn insert_warm(&self, s: SessionSnapshot) -> Result<(), Error> {
        let id = s.metadata.id.clone();
        self.warm.lock().await.remove(&id);
        let to_cold = self.evict_warm_lru(s.metadata.kv_size_bytes).await;
        self.warm.lock().await.put(id, s);
        for snap in to_cold {
            self.persist_snapshot(snap).await?;
        }
        Ok(())
    }

    /// Manually demotes an active session from hot tier to warm tier.
    pub async fn demote_hot_to_warm(&self, id: &SessionId) -> Result<bool, Error> {
        let lock = self.get_session_lock(id).await;
        let _guard = lock.lock().await;
        let demoted = match self.hot.lock().await.remove(id) {
            Some(s) => {
                self.metrics.record_demotion_hot_to_warm();
                self.insert_warm(s.to_snapshot()).await?;
                Ok(true)
            }
            None => Ok(false),
        };
        drop(_guard);
        drop(lock);
        self.cleanup_session_lock(id).await;
        demoted
    }

    /// Manually evicts a session from hot or warm tiers into cold storage.
    pub async fn evict_to_cold(&self, id: &SessionId) -> Result<(), Error> {
        let lock = self.get_session_lock(id).await;
        let _guard = lock.lock().await;
        let res = if let Some(s) = self.hot.lock().await.remove(id) {
            self.persist_snapshot(s.to_snapshot()).await
        } else if let Some(s) = self.warm.lock().await.remove(id) {
            self.persist_snapshot(s).await
        } else {
            Ok(())
        };
        drop(_guard);
        drop(lock);
        self.cleanup_session_lock(id).await;
        res
    }

    /// Executes completion within the specified session with an optional model override.
    pub async fn complete_with_model(
        &self,
        session_id: &SessionId,
        model: Option<&str>,
        prompt: &str,
        options: &CompletionOptions,
    ) -> Result<CompletionResult, Error> {
        let lock = self.get_session_lock(session_id).await;
        let _guard = lock.lock().await;
        let mut session = self.resolve_session_with_model(session_id, model).await?;
        let res = self
            .backend
            .complete_session(&mut session, prompt, options)
            .await;
        let c = self.commit_session(session_id, session).await;
        drop(_guard);
        drop(lock);
        self.cleanup_session_lock(session_id).await;
        res.and_then(|val| {
            c?;
            Ok(val)
        })
    }

    /// Executes completion within the specified session using default model.
    pub async fn complete(
        &self,
        id: &SessionId,
        prompt: &str,
        opts: &CompletionOptions,
    ) -> Result<CompletionResult, Error> {
        self.complete_with_model(id, None, prompt, opts).await
    }

    /// Executes streaming completion within the specified session with an optional model override.
    pub async fn complete_stream_with_model(
        &self,
        session_id: &SessionId,
        model: Option<&str>,
        prompt: &str,
        options: &CompletionOptions,
        token_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<CompletionResult, Error> {
        let lock = self.get_session_lock(session_id).await;
        let _guard = lock.lock().await;
        let mut session = self.resolve_session_with_model(session_id, model).await?;
        let res = self
            .backend
            .complete_session_stream(&mut session, prompt, options, token_tx)
            .await;
        let c = self.commit_session(session_id, session).await;
        drop(_guard);
        drop(lock);
        self.cleanup_session_lock(session_id).await;
        res.and_then(|val| {
            c?;
            Ok(val)
        })
    }

    /// Executes streaming completion within the specified session using default model.
    pub async fn complete_stream(
        &self,
        id: &SessionId,
        prompt: &str,
        opts: &CompletionOptions,
        tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<CompletionResult, Error> {
        self.complete_stream_with_model(id, None, prompt, opts, tx)
            .await
    }

    /// Executes batch completion across distinct sessions with model overrides.
    pub async fn complete_batch_with_models(
        &self,
        requests: &[(SessionId, Option<String>, String, CompletionOptions)],
    ) -> Result<Vec<CompletionResult>, Error> {
        // Acquire per-session locks in deterministic sorted order to avoid deadlocks.
        let mut unique_ids: Vec<SessionId> =
            requests.iter().map(|(id, _, _, _)| id.clone()).collect();
        unique_ids.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        unique_ids.dedup();

        let mut lock_arcs = Vec::with_capacity(unique_ids.len());
        for id in &unique_ids {
            lock_arcs.push(self.get_session_lock(id).await);
        }
        let mut guards = Vec::with_capacity(lock_arcs.len());
        for lock in &lock_arcs {
            guards.push(lock.lock().await);
        }

        let outcome = async {
            let mut sessions = Vec::with_capacity(requests.len());
            for (id, m, _, _) in requests {
                sessions.push(self.resolve_session_with_model(id, m.as_deref()).await?);
            }

            let mut items: Vec<_> = requests
                .iter()
                .zip(sessions.iter_mut())
                .map(
                    |((_, _, prompt, options), session)| crate::traits::BatchItem {
                        session,
                        prompt,
                        options,
                    },
                )
                .collect();

            let res = self.backend.complete_batch(&mut items).await;
            let mut err = None;
            for ((id, _, _, _), s) in requests.iter().zip(sessions) {
                if let Err(e) = self.commit_session(id, s).await {
                    err.get_or_insert(e);
                }
            }
            err.map_or(res, Err)
        }
        .await;

        drop(guards);
        drop(lock_arcs);
        for id in &unique_ids {
            self.cleanup_session_lock(id).await;
        }
        outcome
    }

    /// Executes batch completion across distinct sessions, managing resolution and budget tiering.
    pub async fn complete_batch(
        &self,
        requests: &[(SessionId, String, CompletionOptions)],
    ) -> Result<Vec<CompletionResult>, Error> {
        let reqs: Vec<_> = requests
            .iter()
            .map(|(id, p, o)| (id.clone(), None, p.clone(), o.clone()))
            .collect();
        self.complete_batch_with_models(&reqs).await
    }

    /// Computes a vector embedding for the input text, optionally targeting a specific model.
    pub async fn embed(
        &self,
        model: Option<&str>,
        input: &str,
    ) -> Result<crate::traits::EmbeddingResult, Error> {
        if let Some(m) = model.filter(|m| !m.is_empty() && *m != "default") {
            self.backend.embed_for_model(m, input).await
        } else {
            self.backend.embed(input).await
        }
    }

    /// Retrieves session metadata from hot cache, warm cache, pending write-back queue, or cold storage.
    pub async fn get_metadata(&self, id: &SessionId) -> Result<Option<SessionMetadata>, Error> {
        if let Some(s) = self.hot.lock().await.peek(id) {
            return Ok(Some(s.metadata.clone()));
        }
        if let Some(s) = self.warm.lock().await.peek(id) {
            return Ok(Some(s.metadata.clone()));
        }
        if let Some((_, s)) = self.pending_writes.lock().await.get(id) {
            return Ok(Some(s.metadata.clone()));
        }
        Ok(self.store.load(id).await?.map(|s| s.metadata))
    }

    /// Deletes a session from hot cache, warm cache, pending write-back queue, and cold storage.
    pub async fn delete_session(&self, id: &SessionId) -> Result<bool, Error> {
        let lock = self.get_session_lock(id).await;
        let _guard = lock.lock().await;
        let h = self.hot.lock().await.remove(id).is_some();
        let w = self.warm.lock().await.remove(id).is_some();
        let (p, s) = {
            // Serialize with drain_pending_writes so a queued write cannot resurrect a deleted session.
            let _wl = self.write_lock.lock().await;
            let p = self.pending_writes.lock().await.remove(id).is_some();
            let s = self.store.delete(id).await?;
            (p, s)
        };
        drop(_guard);
        drop(lock);
        self.cleanup_session_lock(id).await;
        Ok(h || w || p || s)
    }

    /// Lists metadata for all sessions across cold storage, pending write-back queue, warm cache, and hot cache.
    pub async fn list_sessions(&self) -> Result<Vec<SessionMetadata>, Error> {
        let mut sessions = self.store.list().await?;
        let in_memory: Vec<_> = {
            let pending = self.pending_writes.lock().await;
            let warm = self.warm.lock().await;
            let hot = self.hot.lock().await;
            pending
                .values()
                .map(|(_, s)| s.metadata.clone())
                .chain(warm.values().map(|s| s.metadata.clone()))
                .chain(hot.values().map(|s| s.metadata.clone()))
                .collect()
        };
        for meta in in_memory {
            if let Some(pos) = sessions.iter().position(|m| m.id == meta.id) {
                sessions[pos] = meta;
            } else {
                sessions.push(meta);
            }
        }
        Ok(sessions)
    }
}

async fn drain_pending_writes(
    store: &dyn SessionStore,
    pending_writes: &Arc<Mutex<HashMap<SessionId, (u64, SessionSnapshot)>>>,
    write_lock: &Arc<Mutex<()>>,
) -> Result<(), Error> {
    let _wl = write_lock.lock().await;
    loop {
        let batch: Vec<(SessionId, u64, SessionSnapshot)> = {
            let map = pending_writes.lock().await;
            map.iter()
                .map(|(id, (seq, snap))| (id.clone(), *seq, snap.clone()))
                .collect()
        };
        if batch.is_empty() {
            return Ok(());
        }
        let mut first_err: Option<Error> = None;
        for (id, seq, snap) in batch {
            match store.save(&snap).await {
                Ok(()) => {
                    let mut map = pending_writes.lock().await;
                    if let Some((cur_seq, _)) = map.get(&id) {
                        if *cur_seq == seq {
                            map.remove(&id);
                        }
                    }
                }
                Err(e) => {
                    warn!(session = %id, error = %e, "Failed to persist session snapshot during write-back");
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
    }
}
