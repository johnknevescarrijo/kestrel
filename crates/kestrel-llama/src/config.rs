#![deny(unsafe_code)]

//! Hardware and engine configuration for the `llama.cpp` backend.

use std::fmt;
use std::str::FromStr;

use llama_cpp::{CacheType, LlamaParams, SessionParams};

/// Quantization format for the KV cache tensors (`type_k` / `type_v`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum KvCacheType {
    /// 32-bit floating point (unquantized).
    F32,
    /// 16-bit floating point.
    F16,
    /// 8-bit integer quantization (block size 32).
    Q8_0,
    /// 4-bit integer quantization (variant 0).
    Q4_0,
    /// 4-bit integer quantization (variant 1).
    Q4_1,
    /// 5-bit integer quantization (variant 0).
    Q5_0,
    /// 5-bit integer quantization (variant 1).
    Q5_1,
    /// 8-bit integer quantization (variant 1).
    Q8_1,
}

impl FromStr for KvCacheType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "q8_0" => Ok(Self::Q8_0),
            "q4_0" => Ok(Self::Q4_0),
            "q4_1" => Ok(Self::Q4_1),
            "q5_0" => Ok(Self::Q5_0),
            "q5_1" => Ok(Self::Q5_1),
            "q8_1" => Ok(Self::Q8_1),
            other => Err(format!(
                "unsupported KV cache type '{other}'; expected one of: f32, f16, q8_0, q4_0, q4_1, q5_0, q5_1, q8_1"
            )),
        }
    }
}

impl fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_1 => "q8_1",
        };
        f.write_str(label)
    }
}

impl From<KvCacheType> for CacheType {
    fn from(value: KvCacheType) -> Self {
        match value {
            KvCacheType::F32 => CacheType::F32,
            KvCacheType::F16 => CacheType::F16,
            KvCacheType::Q8_0 => CacheType::Q8_0,
            KvCacheType::Q4_0 => CacheType::Q4_0,
            KvCacheType::Q4_1 => CacheType::Q4_1,
            KvCacheType::Q5_0 => CacheType::Q5_0,
            KvCacheType::Q5_1 => CacheType::Q5_1,
            KvCacheType::Q8_1 => CacheType::Q8_1,
        }
    }
}

/// Optional hardware and context configuration overrides for `LlamaBackend`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlamaConfig {
    /// Context window size in tokens (`n_ctx`).
    pub n_ctx: Option<u32>,
    /// Logical maximum batch size for prompt processing (`n_batch`).
    pub n_batch: Option<u32>,
    /// Number of transformer layers to offload to GPU VRAM (`n_gpu_layers`).
    pub n_gpu_layers: Option<u32>,
    /// Number of CPU threads for single-token generation (`n_threads`).
    pub n_threads: Option<u32>,
    /// Number of CPU threads for batch/prefill evaluation (`n_threads_batch`).
    pub n_threads_batch: Option<u32>,
    /// Quantization format for the K cache (`type_k`).
    pub cache_type_k: Option<KvCacheType>,
    /// Quantization format for the V cache (`type_v`).
    pub cache_type_v: Option<KvCacheType>,
    /// Whether to offload KQV operations and KV cache to GPU (`offload_kqv`).
    pub offload_kqv: Option<bool>,
    /// Whether to memory-map the model weights file (`use_mmap`).
    pub use_mmap: Option<bool>,
    /// Whether to lock model weights in physical RAM (`use_mlock`).
    pub use_mlock: Option<bool>,
}

impl LlamaConfig {
    /// Converts model-level overrides into `llama_cpp::LlamaParams`.
    pub fn to_llama_params(&self) -> LlamaParams {
        let mut params = LlamaParams::default();
        if let Some(n_gpu_layers) = self.n_gpu_layers {
            params.n_gpu_layers = n_gpu_layers;
        }
        if let Some(use_mmap) = self.use_mmap {
            params.use_mmap = use_mmap;
        }
        if let Some(use_mlock) = self.use_mlock {
            params.use_mlock = use_mlock;
        }
        params
    }

    /// Converts session-level overrides and an optional RNG seed into `llama_cpp::SessionParams`.
    pub fn to_session_params(&self, seed: Option<u32>) -> SessionParams {
        let mut params = SessionParams::default();
        if let Some(seed) = seed {
            params.seed = seed;
        }
        if let Some(n_ctx) = self.n_ctx {
            params.n_ctx = n_ctx;
        }
        if let Some(n_batch) = self.n_batch {
            params.n_batch = n_batch;
        }
        if let Some(n_threads) = self.n_threads {
            params.n_threads = n_threads;
        }
        if let Some(n_threads_batch) = self.n_threads_batch {
            params.n_threads_batch = n_threads_batch;
        }
        if let Some(cache_type_k) = self.cache_type_k {
            params.type_k = cache_type_k.into();
        }
        if let Some(cache_type_v) = self.cache_type_v {
            params.type_v = cache_type_v.into();
        }
        if let Some(offload_kqv) = self.offload_kqv {
            params.offload_kqv = offload_kqv;
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_cache_type_parse_display_and_convert() {
        let cases = [
            ("f32", KvCacheType::F32),
            ("F16", KvCacheType::F16),
            ("q8_0", KvCacheType::Q8_0),
            ("Q4_0", KvCacheType::Q4_0),
            ("q4_1", KvCacheType::Q4_1),
            ("Q5_0", KvCacheType::Q5_0),
            ("q5_1", KvCacheType::Q5_1),
            (" Q8_1 ", KvCacheType::Q8_1),
        ];

        for (raw, expected) in cases {
            let parsed = KvCacheType::from_str(raw).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string(), raw.trim().to_ascii_lowercase());
            let _cache_type: CacheType = parsed.into();
        }

        assert!(KvCacheType::from_str("int2").is_err());
    }

    #[test]
    fn test_llama_config_to_params() {
        let cfg = LlamaConfig {
            n_ctx: Some(8192),
            n_batch: Some(1024),
            n_gpu_layers: Some(32),
            n_threads: Some(6),
            n_threads_batch: Some(12),
            cache_type_k: Some(KvCacheType::Q8_0),
            cache_type_v: Some(KvCacheType::Q4_0),
            offload_kqv: Some(false),
            use_mmap: Some(false),
            use_mlock: Some(true),
        };

        let llama_params = cfg.to_llama_params();
        assert_eq!(llama_params.n_gpu_layers, 32);
        assert!(!llama_params.use_mmap);
        assert!(llama_params.use_mlock);

        let sess_params = cfg.to_session_params(Some(42));
        assert_eq!(sess_params.seed, 42);
        assert_eq!(sess_params.n_ctx, 8192);
        assert_eq!(sess_params.n_batch, 1024);
        assert_eq!(sess_params.n_threads, 6);
        assert_eq!(sess_params.n_threads_batch, 12);
        assert!(!sess_params.offload_kqv);
        assert!(matches!(sess_params.type_k, CacheType::Q8_0));
        assert!(matches!(sess_params.type_v, CacheType::Q4_0));
    }

    #[test]
    fn test_llama_config_default_preserves_library_defaults() {
        let cfg = LlamaConfig::default();
        let default_llama = LlamaParams::default();
        let mapped_llama = cfg.to_llama_params();
        assert_eq!(mapped_llama.n_gpu_layers, default_llama.n_gpu_layers);
        assert_eq!(mapped_llama.use_mmap, default_llama.use_mmap);
        assert_eq!(mapped_llama.use_mlock, default_llama.use_mlock);

        let default_sess = SessionParams::default();
        let mapped_sess = cfg.to_session_params(None);
        assert_eq!(mapped_sess.n_ctx, default_sess.n_ctx);
        assert_eq!(mapped_sess.n_batch, default_sess.n_batch);
        assert_eq!(mapped_sess.seed, default_sess.seed);
        assert_eq!(mapped_sess.offload_kqv, default_sess.offload_kqv);
    }
}
