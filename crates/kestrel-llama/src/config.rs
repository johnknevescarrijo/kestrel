#![deny(unsafe_code)]

//! Hardware and engine configuration for the `llama.cpp` backend.

use std::fmt;
use std::num::NonZeroU32;
use std::str::FromStr;

use llama_cpp_2::context::params::{KvCacheType as RawKvCacheType, LlamaContextParams};
use llama_cpp_2::model::params::LlamaModelParams;

/// `llama_flash_attn_type` raw enum values from `llama.h`.
const LLAMA_FLASH_ATTN_TYPE_AUTO: i32 = -1;
const LLAMA_FLASH_ATTN_TYPE_DISABLED: i32 = 0;
const LLAMA_FLASH_ATTN_TYPE_ENABLED: i32 = 1;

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

impl From<KvCacheType> for RawKvCacheType {
    fn from(value: KvCacheType) -> Self {
        match value {
            KvCacheType::F32 => RawKvCacheType::F32,
            KvCacheType::F16 => RawKvCacheType::F16,
            KvCacheType::Q8_0 => RawKvCacheType::Q8_0,
            KvCacheType::Q4_0 => RawKvCacheType::Q4_0,
            KvCacheType::Q4_1 => RawKvCacheType::Q4_1,
            KvCacheType::Q5_0 => RawKvCacheType::Q5_0,
            KvCacheType::Q5_1 => RawKvCacheType::Q5_1,
            KvCacheType::Q8_1 => RawKvCacheType::Q8_1,
        }
    }
}

/// Policy controlling Flash Attention in `llama.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttentionPolicy {
    /// Let `llama.cpp` decide automatically based on backend/hardware support.
    Auto,
    /// Force Flash Attention enabled.
    Enabled,
    /// Force Flash Attention disabled.
    Disabled,
}

impl FlashAttentionPolicy {
    /// Converts this policy to the raw `llama_flash_attn_type` value.
    fn to_raw(self) -> i32 {
        match self {
            Self::Auto => LLAMA_FLASH_ATTN_TYPE_AUTO,
            Self::Enabled => LLAMA_FLASH_ATTN_TYPE_ENABLED,
            Self::Disabled => LLAMA_FLASH_ATTN_TYPE_DISABLED,
        }
    }
}

impl FromStr for FlashAttentionPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "on" | "enabled" | "true" => Ok(Self::Enabled),
            "off" | "disabled" | "false" => Ok(Self::Disabled),
            other => Err(format!(
                "unsupported flash attention policy '{other}'; expected one of: auto, on, enabled, true, off, disabled, false"
            )),
        }
    }
}

impl fmt::Display for FlashAttentionPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Auto => "auto",
            Self::Enabled => "enabled",
            Self::Disabled => "disabled",
        };
        f.write_str(label)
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
    /// Flash Attention policy override (`flash_attn_type`).
    pub flash_attention: Option<FlashAttentionPolicy>,
}

impl LlamaConfig {
    /// Converts model-level overrides into `llama_cpp_2::model::params::LlamaModelParams`.
    pub fn to_model_params(&self) -> LlamaModelParams {
        let mut params = LlamaModelParams::default();
        if let Some(n_gpu_layers) = self.n_gpu_layers {
            params = params.with_n_gpu_layers(n_gpu_layers);
        }
        if let Some(use_mmap) = self.use_mmap {
            params = params.with_use_mmap(use_mmap);
        }
        if let Some(use_mlock) = self.use_mlock {
            params = params.with_use_mlock(use_mlock);
        }
        params
    }

    /// Converts context-level overrides into `llama_cpp_2::context::params::LlamaContextParams`.
    pub fn to_context_params(&self, n_seq_max: u32, embeddings: bool) -> LlamaContextParams {
        let mut params = LlamaContextParams::default()
            .with_n_seq_max(n_seq_max.max(1))
            .with_embeddings(embeddings);

        if n_seq_max > 1 {
            params = params.with_kv_unified(true);
        }
        if let Some(n_ctx) = self.n_ctx {
            params = params.with_n_ctx(NonZeroU32::new(n_ctx));
        }
        if let Some(n_batch) = self.n_batch {
            params = params.with_n_batch(n_batch);
        }
        if let Some(n_threads) = self.n_threads {
            params = params.with_n_threads(n_threads as i32);
        }
        if let Some(n_threads_batch) = self.n_threads_batch {
            params = params.with_n_threads_batch(n_threads_batch as i32);
        }
        if let Some(cache_type_k) = self.cache_type_k {
            params = params.with_type_k(cache_type_k.into());
        }
        if let Some(cache_type_v) = self.cache_type_v {
            params = params.with_type_v(cache_type_v.into());
        }
        if let Some(offload_kqv) = self.offload_kqv {
            params = params.with_offload_kqv(offload_kqv);
        }
        if let Some(flash_attention) = self.flash_attention {
            params = params.with_flash_attention_policy(flash_attention.to_raw());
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
            let _cache_type: RawKvCacheType = parsed.into();
        }

        assert!(KvCacheType::from_str("int2").is_err());
    }

    #[test]
    fn test_flash_attention_policy_parse_and_display() {
        assert_eq!(
            FlashAttentionPolicy::from_str("auto").unwrap(),
            FlashAttentionPolicy::Auto
        );
        assert_eq!(FlashAttentionPolicy::Auto.to_string(), "auto");

        for raw in ["on", "enabled", "TRUE", " Enabled "] {
            assert_eq!(
                FlashAttentionPolicy::from_str(raw).unwrap(),
                FlashAttentionPolicy::Enabled
            );
        }
        assert_eq!(FlashAttentionPolicy::Enabled.to_string(), "enabled");

        for raw in ["off", "disabled", "false", "OFF"] {
            assert_eq!(
                FlashAttentionPolicy::from_str(raw).unwrap(),
                FlashAttentionPolicy::Disabled
            );
        }
        assert_eq!(FlashAttentionPolicy::Disabled.to_string(), "disabled");

        assert!(FlashAttentionPolicy::from_str("maybe").is_err());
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
            flash_attention: Some(FlashAttentionPolicy::Enabled),
        };

        let model_params = cfg.to_model_params();
        assert_eq!(model_params.n_gpu_layers(), 32);
        assert!(!model_params.use_mmap());
        assert!(model_params.use_mlock());

        let ctx_params = cfg.to_context_params(4, true);
        assert_eq!(ctx_params.n_ctx(), NonZeroU32::new(8192));
        assert_eq!(ctx_params.n_batch(), 1024);
        assert_eq!(ctx_params.n_threads(), 6);
        assert_eq!(ctx_params.n_threads_batch(), 12);
        assert_eq!(ctx_params.n_seq_max(), 4);
        assert!(ctx_params.kv_unified());
        assert!(ctx_params.embeddings());
        assert!(!ctx_params.offload_kqv());
        assert_eq!(ctx_params.type_k(), RawKvCacheType::Q8_0);
        assert_eq!(ctx_params.type_v(), RawKvCacheType::Q4_0);
        assert_eq!(
            ctx_params.flash_attention_policy(),
            LLAMA_FLASH_ATTN_TYPE_ENABLED
        );
    }

    #[test]
    fn test_llama_config_default_preserves_library_defaults() {
        let cfg = LlamaConfig::default();
        let default_model = LlamaModelParams::default();
        let mapped_model = cfg.to_model_params();
        assert_eq!(mapped_model.n_gpu_layers(), default_model.n_gpu_layers());
        assert_eq!(mapped_model.use_mmap(), default_model.use_mmap());
        assert_eq!(mapped_model.use_mlock(), default_model.use_mlock());

        let default_ctx = LlamaContextParams::default();
        let mapped_ctx = cfg.to_context_params(1, false);
        assert_eq!(mapped_ctx.n_ctx(), default_ctx.n_ctx());
        assert_eq!(mapped_ctx.n_batch(), default_ctx.n_batch());
        assert_eq!(mapped_ctx.offload_kqv(), default_ctx.offload_kqv());
        assert_eq!(mapped_ctx.n_seq_max(), 1);
        assert!(!mapped_ctx.embeddings());
    }
}
