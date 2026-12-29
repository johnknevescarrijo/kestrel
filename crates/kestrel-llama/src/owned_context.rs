//! Safe self-referential wrapper around `llama_cpp_2::context::LlamaContext`.
//!
//! This module isolates all `unsafe` code required by `kestrel-llama`:
//! 1. Lifetime erasure for storing a `LlamaContext<'static>` alongside its owning `Arc<LlamaModel>`.
//! 2. Raw sequence KV snapshot export/import via `state_seq_get_data_ext` / `state_seq_set_data_ext`.

use std::sync::{Arc, Mutex, OnceLock};

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::session::LlamaStateSeqFlags;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend as RawLlamaBackend;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;

use crate::error::LlamaError;

static GLOBAL_BACKEND: OnceLock<Result<RawLlamaBackend, String>> = OnceLock::new();

/// Returns the process-wide initialized `llama.cpp` backend handle.
///
/// `llama_cpp_2::llama_backend::LlamaBackend::init` can only succeed once per process;
/// caching it in a `OnceLock` ensures multi-model servers and parallel tests do not fail
/// with `BackendAlreadyInitialized`.
pub(crate) fn global_llama_backend() -> Result<&'static RawLlamaBackend, LlamaError> {
    let result =
        GLOBAL_BACKEND.get_or_init(|| RawLlamaBackend::init().map_err(|err| format!("{err:?}")));
    result.as_ref().map_err(|reason| LlamaError::LoadModel {
        path: "<llama-backend>".to_string(),
        reason: reason.clone(),
    })
}

/// Self-referential owner of a `LlamaContext` and its parent `Arc<LlamaModel>`.
///
/// Field declaration order is load-bearing for soundness: Rust drops fields in declaration
/// order, so `context` is guaranteed to be dropped **before** `_model`.
pub(crate) struct OwnedLlamaContext {
    context: LlamaContext<'static>,
    _model: Arc<LlamaModel>,
    tokens: Vec<LlamaToken>,
}

impl OwnedLlamaContext {
    /// Creates a new owned context from `model` and `params`.
    pub(crate) fn new(
        model: Arc<LlamaModel>,
        params: LlamaContextParams,
    ) -> Result<Self, LlamaError> {
        let backend = global_llama_backend()?;

        // SAFETY: `model` is held behind an `Arc<LlamaModel>` stored as the second field
        // of `OwnedLlamaContext`, which is strictly outlived by `context` (the first field,
        // dropped before `_model`). The `LlamaModel` heap allocation never moves while
        // `OwnedLlamaContext` is alive, so the erased `'static` borrow remains valid for
        // the entire lifetime of `context`.
        let model_ref: &'static LlamaModel = unsafe {
            let ptr: *const LlamaModel = Arc::as_ptr(&model);
            &*ptr
        };

        let context =
            model_ref
                .new_context(backend, params)
                .map_err(|err| LlamaError::SessionCreation {
                    reason: format!("{err:?}"),
                })?;

        Ok(Self {
            context,
            _model: model,
            tokens: Vec::new(),
        })
    }

    /// Returns an immutable reference to the underlying `LlamaContext`.
    pub(crate) fn context(&self) -> &LlamaContext<'static> {
        &self.context
    }

    /// Returns a mutable reference to the underlying `LlamaContext`.
    pub(crate) fn context_mut(&mut self) -> &mut LlamaContext<'static> {
        &mut self.context
    }

    /// Returns the tokens currently decoded in sequence `0` (single-session mode).
    pub(crate) fn tokens(&self) -> &[LlamaToken] {
        &self.tokens
    }

    /// Updates the tracked token list for sequence `0` (single-session mode).
    pub(crate) fn set_tokens(&mut self, tokens: Vec<LlamaToken>) {
        self.tokens = tokens;
    }

    /// Exports the raw binary KV cache state for `seq_id`.
    pub(crate) fn export_seq_kv_bytes(&self, seq_id: i32) -> Result<Vec<u8>, LlamaError> {
        let flags = LlamaStateSeqFlags::empty();
        let size = self.context.state_seq_get_size_ext(seq_id, flags);
        if size == 0 {
            return Ok(Vec::new());
        }

        let mut buf = vec![0u8; size];
        // SAFETY: `buf` is freshly allocated with exact capacity `size` returned by
        // `state_seq_get_size_ext(seq_id, flags)` on the same context with no intervening
        // mutations, so `llama_state_seq_get_data_ext` writes at most `size` bytes into `buf`.
        let written = unsafe {
            self.context
                .state_seq_get_data_ext(buf.as_mut_ptr(), seq_id, flags)
        };
        if written > buf.len() {
            return Err(LlamaError::Completion {
                reason: format!(
                    "KV state export for seq {seq_id} wrote {written} bytes into a {size}-byte buffer"
                ),
            });
        }
        buf.truncate(written);
        Ok(buf)
    }

    /// Imports raw binary KV cache state into `seq_id`.
    ///
    /// Returns `Ok(true)` if llama.cpp accepted and restored the snapshot, or `Ok(false)`
    /// if the buffer was empty or rejected (e.g., shape/model/quantization mismatch).
    pub(crate) fn import_seq_kv_bytes(
        &mut self,
        seq_id: i32,
        data: &[u8],
    ) -> Result<bool, LlamaError> {
        if data.is_empty() {
            return Ok(false);
        }

        let flags = LlamaStateSeqFlags::empty();
        // SAFETY: `data` is a valid immutable slice originating from a previous
        // `export_seq_kv_bytes` call wrapped inside a verified `KKV2` envelope; llama.cpp
        // validates header/shape compatibility internally and returns 0 on mismatch.
        let ok = unsafe { self.context.state_seq_set_data_ext(data, seq_id, flags) };
        Ok(ok)
    }

    /// Returns the total state size in bytes reported by llama.cpp for this context.
    pub(crate) fn memory_size(&self) -> usize {
        self.context.get_state_size()
    }
}

/// Internal wrapper around a live `OwnedLlamaContext` stored inside `Session.backend_handle`.
pub(crate) struct LlamaBackendSession(pub(crate) Mutex<OwnedLlamaContext>);
