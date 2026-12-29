use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tempfile::tempdir;
use tokio::sync::Notify;

use kestrel_core::error::Error;
use kestrel_core::session::{Session, SessionId, SessionMetadata, SessionSnapshot};
use kestrel_core::store::FileSessionStore;
use kestrel_core::tier::{TierLevel, TierPolicy};
use kestrel_core::traits::{
    Backend, CompletionOptions, CompletionResult, MockBackend, SessionStore,
};
use kestrel_core::SessionManager;

/// Backend wrapper that records peak concurrency per session and globally.
struct ConcurrencyTrackingBackend {
    active_global: AtomicUsize,
    peak_global: AtomicUsize,
    active_per_session: tokio::sync::Mutex<std::collections::HashMap<SessionId, usize>>,
    peak_per_session: tokio::sync::Mutex<std::collections::HashMap<SessionId, usize>>,
    delay: Duration,
}

impl ConcurrencyTrackingBackend {
    fn new(delay: Duration) -> Self {
        Self {
            active_global: AtomicUsize::new(0),
            peak_global: AtomicUsize::new(0),
            active_per_session: tokio::sync::Mutex::new(std::collections::HashMap::new()),
            peak_per_session: tokio::sync::Mutex::new(std::collections::HashMap::new()),
            delay,
        }
    }
}

#[async_trait]
impl Backend for ConcurrencyTrackingBackend {
    async fn complete_with_options(
        &self,
        _prompt: &str,
        _options: &CompletionOptions,
    ) -> Result<String, Error> {
        Ok("ok".to_string())
    }

    async fn complete_session(
        &self,
        session: &mut Session,
        prompt: &str,
        _options: &CompletionOptions,
    ) -> Result<CompletionResult, Error> {
        let g = self.active_global.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_global.fetch_max(g, Ordering::SeqCst);

        let id = session.metadata.id.clone();
        {
            let mut active = self.active_per_session.lock().await;
            let count = active.entry(id.clone()).or_insert(0);
            *count += 1;
            let mut peak = self.peak_per_session.lock().await;
            let p = peak.entry(id.clone()).or_insert(0);
            *p = (*p).max(*count);
        }

        tokio::time::sleep(self.delay).await;

        // Append turn token so any lost update would be caught by checking total_tokens.
        session.context_text.push_str(prompt);
        session.tokens.push(session.tokens.len() as u32);
        session.record_access(session.tokens.len(), session.tokens.len() * 4);

        {
            let mut active = self.active_per_session.lock().await;
            if let Some(count) = active.get_mut(&id) {
                *count -= 1;
            }
        }
        self.active_global.fetch_sub(1, Ordering::SeqCst);

        Ok(CompletionResult {
            text: format!("turn-{}", session.tokens.len()),
            prefill_tokens: 1,
            generated_tokens: 1,
        })
    }
}

/// SessionStore wrapper that can pause saves on a gate to inspect pending write-back state.
struct GatedStore {
    inner: FileSessionStore,
    block_saves: std::sync::atomic::AtomicBool,
    gate: Notify,
    save_calls: AtomicUsize,
}

impl GatedStore {
    fn new(inner: FileSessionStore) -> Self {
        Self {
            inner,
            block_saves: std::sync::atomic::AtomicBool::new(false),
            gate: Notify::new(),
            save_calls: AtomicUsize::new(0),
        }
    }

    fn set_blocked(&self, blocked: bool) {
        self.block_saves.store(blocked, Ordering::SeqCst);
        if !blocked {
            self.gate.notify_waiters();
        }
    }
}

#[async_trait]
impl SessionStore for GatedStore {
    async fn save(&self, snapshot: &SessionSnapshot) -> Result<(), Error> {
        while self.block_saves.load(Ordering::SeqCst) {
            self.gate.notified().await;
        }
        self.save_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.save(snapshot).await
    }

    async fn load(&self, id: &SessionId) -> Result<Option<SessionSnapshot>, Error> {
        self.inner.load(id).await
    }

    async fn delete(&self, id: &SessionId) -> Result<bool, Error> {
        self.inner.delete(id).await
    }

    async fn list(&self) -> Result<Vec<SessionMetadata>, Error> {
        self.inner.list().await
    }
}

#[tokio::test]
async fn test_manager_complete_lifecycle_and_eviction() {
    let dir = tempdir().unwrap();
    let store = Arc::new(FileSessionStore::new(dir.path()).unwrap());
    let backend = Arc::new(MockBackend::new("mock answer"));

    let policy = TierPolicy::new(1, 2, 1024 * 1024, 2 * 1024 * 1024);
    let manager = SessionManager::with_policy(backend, store.clone(), policy, "test-model");

    let sess_a = SessionId::from("sess-a");
    let sess_b = SessionId::from("sess-b");

    let res1 = manager
        .complete(&sess_a, "Hello A", &CompletionOptions::default())
        .await
        .unwrap();
    assert_eq!(res1.text, "mock answer");
    assert_eq!(manager.hot_session_count().await, 1);
    assert_eq!(manager.warm_session_count().await, 0);

    let res2 = manager
        .complete(&sess_b, "Hello B", &CompletionOptions::default())
        .await
        .unwrap();
    assert_eq!(res2.text, "mock answer");
    assert_eq!(manager.hot_session_count().await, 1);
    assert_eq!(manager.warm_session_count().await, 1);
    assert_eq!(
        manager.session_tier(&sess_a).await.unwrap(),
        Some(TierLevel::Warm)
    );

    let res3 = manager
        .complete(&sess_a, "Continue A", &CompletionOptions::default())
        .await
        .unwrap();
    assert_eq!(res3.text, "mock answer");
    assert_eq!(
        manager.session_tier(&sess_a).await.unwrap(),
        Some(TierLevel::Hot)
    );

    let metrics = manager.metrics_snapshot().await;
    assert_eq!(metrics.warm_hits, 1);
    assert_eq!(metrics.promotions_warm_to_hot, 1);
    assert_eq!(metrics.demotions_hot_to_warm, 2);
}

#[tokio::test]
async fn test_manager_complete_batch() {
    let dir = tempdir().unwrap();
    let store = Arc::new(FileSessionStore::new(dir.path()).unwrap());
    let backend = Arc::new(MockBackend::new("mock batch reply"));

    let policy = TierPolicy::new(4, 8, 10 * 1024 * 1024, 20 * 1024 * 1024);
    let manager = SessionManager::with_policy(backend, store.clone(), policy, "test-model");

    let requests = vec![
        (
            SessionId::from("sess-1"),
            "Hello 1".to_string(),
            CompletionOptions::default(),
        ),
        (
            SessionId::from("sess-2"),
            "Hello 2".to_string(),
            CompletionOptions::default(),
        ),
    ];

    let results = manager.complete_batch(&requests).await.unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].text, "mock batch reply");
    assert_eq!(results[1].text, "mock batch reply");
    assert_eq!(manager.hot_session_count().await, 2);
}

#[tokio::test]
async fn test_per_session_locking_serializes_same_session_and_parallelizes_different() {
    let dir = tempdir().unwrap();
    let store = Arc::new(FileSessionStore::new(dir.path()).unwrap());
    let backend = Arc::new(ConcurrencyTrackingBackend::new(Duration::from_millis(40)));
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&backend),
        store,
        8,
        "test-model",
    ));

    // 1. Concurrent calls targeting the SAME SessionId must serialize with zero lost updates.
    let same = SessionId::from("same-sess");
    let mut same_tasks = Vec::new();
    for i in 0..4 {
        let m = Arc::clone(&manager);
        let s = same.clone();
        same_tasks.push(tokio::spawn(async move {
            m.complete(&s, &format!("msg-{i}"), &CompletionOptions::default())
                .await
                .unwrap()
        }));
    }
    for t in same_tasks {
        t.await.unwrap();
    }
    {
        let peaks = backend.peak_per_session.lock().await;
        assert_eq!(peaks.get(&same).copied(), Some(1));
    }
    let meta = manager.get_metadata(&same).await.unwrap().unwrap();
    assert_eq!(meta.total_tokens, 4);

    // 2. Concurrent calls targeting DIFFERENT SessionIds must run in parallel.
    let start = Instant::now();
    let mut diff_tasks = Vec::new();
    for i in 0..4 {
        let m = Arc::clone(&manager);
        let s = SessionId::from(format!("diff-sess-{i}"));
        diff_tasks.push(tokio::spawn(async move {
            m.complete(&s, "hi", &CompletionOptions::default())
                .await
                .unwrap()
        }));
    }
    for t in diff_tasks {
        t.await.unwrap();
    }
    let elapsed = start.elapsed();
    assert!(
        backend.peak_global.load(Ordering::SeqCst) >= 2,
        "expected concurrent execution across distinct sessions"
    );
    assert!(
        elapsed < Duration::from_millis(140),
        "expected parallel execution, took {elapsed:?}"
    );
}

#[tokio::test]
async fn test_async_write_back_consistency_cancel_on_delete_and_flush() {
    let dir = tempdir().unwrap();
    let file_store = FileSessionStore::new(dir.path()).unwrap();
    let store = Arc::new(GatedStore::new(file_store));
    store.set_blocked(true);

    let backend = Arc::new(MockBackend::new("wb reply"));
    let policy = TierPolicy::new(1, 1, 1024 * 1024, 1024 * 1024);
    let manager = SessionManager::with_policy(backend, Arc::clone(&store), policy, "wb-model")
        .with_async_write_back(true);

    assert!(manager.async_write_back_enabled());

    let s1 = SessionId::from("wb-1");
    let s2 = SessionId::from("wb-2");
    let s3 = SessionId::from("wb-3");

    // Non-blocking complete even while disk store saves are blocked.
    tokio::time::timeout(
        Duration::from_millis(500),
        manager.complete(&s1, "one", &CompletionOptions::default()),
    )
    .await
    .expect("complete should not block on store save")
    .unwrap();

    // Coalescing rapid updates on s1 and evicting older sessions into cold queue.
    manager
        .complete(&s1, "one-again", &CompletionOptions::default())
        .await
        .unwrap();
    manager
        .complete(&s2, "two", &CompletionOptions::default())
        .await
        .unwrap();
    manager
        .complete(&s3, "three", &CompletionOptions::default())
        .await
        .unwrap();

    // Nothing written to disk yet because saves are blocked.
    assert_eq!(store.save_calls.load(Ordering::SeqCst), 0);

    // Reads must still be strongly consistent across hot, warm, and pending_writes.
    assert!(manager.get_metadata(&s1).await.unwrap().is_some());
    assert!(manager.get_metadata(&s2).await.unwrap().is_some());
    assert!(manager.get_metadata(&s3).await.unwrap().is_some());
    assert_eq!(
        manager.session_tier(&s1).await.unwrap(),
        Some(TierLevel::Cold)
    );

    let listed = manager.list_sessions().await.unwrap();
    assert_eq!(listed.len(), 3);

    // Deleting s1 while a background write is in flight must serialize with the writer
    // and ensure flush does not resurrect s1 on disk.
    let del_task = {
        let store_ref = Arc::clone(&store);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            store_ref.set_blocked(false);
        })
    };
    assert!(manager.delete_session(&s1).await.unwrap());
    del_task.await.unwrap();
    assert!(manager.get_metadata(&s1).await.unwrap().is_none());

    // Flush remaining pending writes.
    manager.flush().await.unwrap();
    assert_eq!(manager.pending_write_count().await, 0);

    // s1 must NOT exist on disk; s2 and s3 must be persisted.
    assert!(store.load(&s1).await.unwrap().is_none());
    assert!(store.load(&s2).await.unwrap().is_some());
    assert!(store.load(&s3).await.unwrap().is_some());
}
