#![deny(unsafe_code)]

//! CLI binary for Kestrel inference engine.

use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use kestrel_core::traits::{Backend, CompletionOptions};
use kestrel_core::{FileSessionStore, ModelRouter, SessionId, SessionManager, TierPolicy};
use kestrel_llama::{
    EngineBackend, FlashAttentionPolicy, KvCacheType, LlamaBackend, LlamaConfig, MlxBackend,
};
use kestrel_server::prompt::ChatTemplate;
use kestrel_server::{build_router, AppState};
use tracing::{info, warn};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum BackendKind {
    Llama,
    Mlx,
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendKind::Llama => write!(f, "llama"),
            BackendKind::Mlx => write!(f, "mlx"),
        }
    }
}

#[derive(Parser)]
#[command(
    name = "kestrel",
    version,
    about = "Agent-native local LLM inference engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate a text completion for a prompt using a local model
    Complete(CompleteArgs),

    /// Start an OpenAI-compatible HTTP inference server
    Serve(ServeArgs),
}

/// Hardware and KV cache configuration flags shared between `serve` and `complete`.
#[derive(Args)]
struct EngineArgs {
    /// Context window size in tokens (`n_ctx`)
    #[arg(long)]
    ctx_size: Option<u32>,

    /// Number of transformer layers to offload to GPU VRAM (`n_gpu_layers`)
    #[arg(long)]
    gpu_layers: Option<u32>,

    /// Number of CPU threads for generation and batch evaluation
    #[arg(long)]
    threads: Option<u32>,

    /// Quantization format for the K cache (e.g. f32, f16, q8_0, q4_0)
    #[arg(long)]
    cache_type_k: Option<String>,

    /// Quantization format for the V cache (e.g. f32, f16, q8_0, q4_0)
    #[arg(long)]
    cache_type_v: Option<String>,

    /// Flash Attention policy (`auto`, `on`, or `off`)
    #[arg(long, value_name = "auto|on|off")]
    flash_attn: Option<String>,
}

impl EngineArgs {
    fn to_llama_config(&self) -> Result<LlamaConfig> {
        let cache_type_k = self
            .cache_type_k
            .as_deref()
            .map(KvCacheType::from_str)
            .transpose()
            .map_err(|err| anyhow::anyhow!("invalid --cache-type-k value: {err}"))?;
        let cache_type_v = self
            .cache_type_v
            .as_deref()
            .map(KvCacheType::from_str)
            .transpose()
            .map_err(|err| anyhow::anyhow!("invalid --cache-type-v value: {err}"))?;
        let flash_attention = self
            .flash_attn
            .as_deref()
            .map(FlashAttentionPolicy::from_str)
            .transpose()
            .map_err(|err| anyhow::anyhow!("invalid --flash-attn value: {err}"))?;

        Ok(LlamaConfig {
            n_ctx: self.ctx_size,
            n_gpu_layers: self.gpu_layers,
            n_threads: self.threads,
            n_threads_batch: self.threads,
            cache_type_k,
            cache_type_v,
            flash_attention,
            ..Default::default()
        })
    }
}

#[derive(Args)]
struct ServeArgs {
    /// Path to the primary model file
    #[arg(short, long, default_value = "./models/qwen2.5-0.5b-q4.gguf")]
    model: PathBuf,

    /// Execution backend engine (llama.cpp or mlx)
    #[arg(long, value_enum, default_value_t = BackendKind::Llama)]
    backend: BackendKind,

    /// Additional model paths to register for multi-model routing
    #[arg(long)]
    extra_model: Vec<PathBuf>,

    /// Port to listen on
    #[arg(short, long, default_value_t = 8080)]
    port: u16,

    /// Host address to bind
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Directory for storing cold session snapshots
    #[arg(long, default_value = "./.kestrel/sessions")]
    session_dir: PathBuf,

    /// Hot in-memory session capacity
    #[arg(long, default_value_t = 16)]
    hot_capacity: usize,

    /// Hot KV cache memory budget in megabytes (falls back to KESTREL_HOT_BUDGET_MB env var)
    #[arg(long)]
    hot_budget_mb: Option<usize>,

    /// Warm KV cache memory budget in megabytes (falls back to KESTREL_WARM_BUDGET_MB env var)
    #[arg(long)]
    warm_budget_mb: Option<usize>,

    #[command(flatten)]
    engine: EngineArgs,
}

#[derive(Args)]
struct CompleteArgs {
    /// The prompt to complete
    prompt: String,

    /// Path to the model file
    #[arg(short, long, default_value = "./models/qwen2.5-0.5b-q4.gguf")]
    model: PathBuf,

    /// Execution backend engine (llama.cpp or mlx)
    #[arg(long, value_enum, default_value_t = BackendKind::Llama)]
    backend: BackendKind,

    /// Optional session ID for persistent KV cache and context reuse
    #[arg(short, long)]
    session: Option<String>,

    /// Directory for storing cold session snapshots
    #[arg(long, default_value = "./.kestrel/sessions")]
    session_dir: PathBuf,

    /// Maximum tokens to generate
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,

    /// Sampling temperature
    #[arg(long)]
    temperature: Option<f32>,

    /// Nucleus sampling cumulative probability threshold (`top_p`)
    #[arg(long)]
    top_p: Option<f32>,

    /// Top-K sampling cutoff
    #[arg(long)]
    top_k: Option<i32>,

    /// Deterministic RNG seed
    #[arg(long)]
    seed: Option<u32>,

    /// Stop sequences that halt generation when matched
    #[arg(long)]
    stop: Vec<String>,

    #[command(flatten)]
    engine: EngineArgs,
}

fn load_engine_backend(
    kind: BackendKind,
    path: &std::path::Path,
    config: LlamaConfig,
) -> Result<EngineBackend> {
    match kind {
        BackendKind::Llama => {
            let b = LlamaBackend::load_from_file_with_config(path, config)
                .with_context(|| format!("failed to load GGUF model from '{}'", path.display()))?;
            Ok(EngineBackend::Llama(b))
        }
        BackendKind::Mlx => {
            let b = MlxBackend::load_from_file(path)
                .with_context(|| format!("failed to load MLX model from '{}'", path.display()))?;
            Ok(EngineBackend::Mlx(b))
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .with(tracing_subscriber::fmt::layer())
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Complete(args) => {
            if !args.model.exists() {
                anyhow::bail!(
                    "Model file not found at '{}'. Run ./scripts/fetch-test-model.sh or specify --model <path>.",
                    args.model.display()
                );
            }

            let config = args.engine.to_llama_config()?;
            let backend = load_engine_backend(args.backend, &args.model, config)?;

            let options = CompletionOptions {
                max_tokens: args.max_tokens,
                temperature: args.temperature,
                top_p: args.top_p,
                top_k: args.top_k,
                seed: args.seed,
                stop: args.stop,
                ..Default::default()
            };

            if let Some(session_id) = args.session {
                let store =
                    Arc::new(FileSessionStore::new(&args.session_dir).with_context(|| {
                        format!(
                            "failed to initialize session store at '{}'",
                            args.session_dir.display()
                        )
                    })?);

                let model_name = extract_model_name(&args.model);

                let manager = SessionManager::new(Arc::new(backend), store, 8, &model_name);
                let sess_id = SessionId::from(session_id);

                let result = manager
                    .complete(&sess_id, &args.prompt, &options)
                    .await
                    .with_context(|| {
                        format!("inference completion failed for session '{sess_id}'")
                    })?;

                info!(
                    session_id = %sess_id,
                    prefill_tokens = result.prefill_tokens,
                    generated_tokens = result.generated_tokens,
                    "Session completion succeeded"
                );

                println!("{}", result.text);
            } else {
                let completion = backend
                    .complete_with_options(&args.prompt, &options)
                    .await
                    .with_context(|| "inference completion failed")?;

                println!("{completion}");
            }
        }
        Commands::Serve(args) => {
            if !args.model.exists() {
                anyhow::bail!(
                    "Model file not found at '{}'. Run ./scripts/fetch-test-model.sh or specify --model <path>.",
                    args.model.display()
                );
            }

            let config = args.engine.to_llama_config()?;
            let default_model_name = extract_model_name(&args.model);
            let default_backend = Arc::new(load_engine_backend(
                args.backend,
                &args.model,
                config.clone(),
            )?);

            let mut templates = HashMap::new();
            templates.insert(
                default_model_name.clone(),
                ChatTemplate::detect(default_backend.chat_template(), &default_model_name),
            );

            let mut router = ModelRouter::new(&default_model_name, default_backend);

            for extra in &args.extra_model {
                if !extra.exists() {
                    anyhow::bail!("Extra model file not found at '{}'.", extra.display());
                }
                let extra_name = extract_model_name(extra);
                let extra_backend =
                    Arc::new(load_engine_backend(args.backend, extra, config.clone())?);
                templates.insert(
                    extra_name.clone(),
                    ChatTemplate::detect(extra_backend.chat_template(), &extra_name),
                );
                router.register(&extra_name, extra_backend);
            }

            let model_ids = router.model_ids();
            let router_backend = Arc::new(router);

            let store = Arc::new(FileSessionStore::new(&args.session_dir).with_context(|| {
                format!(
                    "failed to initialize session store at '{}'",
                    args.session_dir.display()
                )
            })?);

            let mut policy = TierPolicy::from_env();
            policy.max_hot_sessions = args.hot_capacity;
            if let Some(hot_mb) = args.hot_budget_mb {
                policy.hot_budget_bytes = hot_mb * 1024 * 1024;
            }
            if let Some(warm_mb) = args.warm_budget_mb {
                policy.warm_budget_bytes = warm_mb * 1024 * 1024;
            }

            let manager = Arc::new(
                SessionManager::with_policy(router_backend, store, policy, &default_model_name)
                    .with_async_write_back(true),
            );
            let manager_for_shutdown = Arc::clone(&manager);

            let state = Arc::new(
                AppState::new(manager, &default_model_name)
                    .with_models(model_ids)
                    .with_chat_templates(templates),
            );
            let router = build_router(state);

            let addr = format!("{}:{}", args.host, args.port);
            let listener = tokio::net::TcpListener::bind(&addr)
                .await
                .with_context(|| format!("failed to bind TCP listener to '{addr}'"))?;

            info!("Kestrel OpenAI HTTP server running at http://{addr}");
            axum::serve(listener, router)
                .with_graceful_shutdown(shutdown_signal())
                .await
                .with_context(|| "HTTP server runtime encountered an error")?;

            if let Err(err) = manager_for_shutdown.flush().await {
                warn!(error = %err, "Failed to flush pending session snapshots on shutdown");
            }
        }
    }

    Ok(())
}

/// Extracts the model name from a path in a cross-platform manner,
/// normalizing both Unix ('/') and Windows ('\') directory separators.
fn extract_model_name(path: &std::path::Path) -> String {
    let path_str = path.to_string_lossy();
    path_str
        .split(['/', '\\'])
        .rfind(|part| !part.is_empty())
        .unwrap_or("default-model")
        .to_string()
}

/// Listens for a CTRL+C signal across platforms (Linux, macOS, Windows) for graceful server shutdown.
async fn shutdown_signal() {
    tokio::signal::ctrl_c()
        .await
        .expect("failed to install CTRL+C signal handler");
    info!("Shutdown signal received, shutting down gracefully...");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_serve_engine_flags() {
        let cli = Cli::try_parse_from([
            "kestrel",
            "serve",
            "--flash-attn",
            "on",
            "--ctx-size",
            "4096",
            "--gpu-layers",
            "32",
            "--threads",
            "8",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q4_0",
        ])
        .expect("serve CLI args should parse");

        match cli.command {
            Commands::Serve(args) => {
                let cfg = args.engine.to_llama_config().expect("valid llama config");
                assert_eq!(cfg.flash_attention, Some(FlashAttentionPolicy::Enabled));
                assert_eq!(cfg.n_ctx, Some(4096));
                assert_eq!(cfg.n_gpu_layers, Some(32));
                assert_eq!(cfg.n_threads, Some(8));
                assert_eq!(cfg.n_threads_batch, Some(8));
                assert_eq!(cfg.cache_type_k, Some(KvCacheType::Q8_0));
                assert_eq!(cfg.cache_type_v, Some(KvCacheType::Q4_0));
            }
            Commands::Complete(_) => panic!("expected serve subcommand"),
        }
    }

    #[test]
    fn test_parse_complete_engine_and_sampling_flags() {
        let cli = Cli::try_parse_from([
            "kestrel",
            "complete",
            "Hello, world!",
            "--flash-attn",
            "on",
            "--ctx-size",
            "4096",
            "--gpu-layers",
            "32",
            "--threads",
            "8",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q4_0",
            "--temperature",
            "0.2",
            "--top-p",
            "0.9",
            "--seed",
            "42",
        ])
        .expect("complete CLI args should parse");

        match cli.command {
            Commands::Complete(args) => {
                assert_eq!(args.prompt, "Hello, world!");
                assert_eq!(args.temperature, Some(0.2));
                assert_eq!(args.top_p, Some(0.9));
                assert_eq!(args.seed, Some(42));

                let cfg = args.engine.to_llama_config().expect("valid llama config");
                assert_eq!(cfg.flash_attention, Some(FlashAttentionPolicy::Enabled));
                assert_eq!(cfg.n_ctx, Some(4096));
                assert_eq!(cfg.n_gpu_layers, Some(32));
                assert_eq!(cfg.n_threads, Some(8));
                assert_eq!(cfg.n_threads_batch, Some(8));
                assert_eq!(cfg.cache_type_k, Some(KvCacheType::Q8_0));
                assert_eq!(cfg.cache_type_v, Some(KvCacheType::Q4_0));
            }
            Commands::Serve(_) => panic!("expected complete subcommand"),
        }
    }

    #[test]
    fn test_invalid_flash_attn_and_cache_type_k_errors() {
        let invalid_flash = EngineArgs {
            ctx_size: None,
            gpu_layers: None,
            threads: None,
            cache_type_k: None,
            cache_type_v: None,
            flash_attn: Some("invalid".to_string()),
        };
        let err = invalid_flash
            .to_llama_config()
            .expect_err("invalid --flash-attn should fail");
        assert!(
            err.to_string().contains("invalid --flash-attn value"),
            "unexpected error: {err}"
        );

        let invalid_cache_k = EngineArgs {
            ctx_size: None,
            gpu_layers: None,
            threads: None,
            cache_type_k: Some("int2".to_string()),
            cache_type_v: None,
            flash_attn: None,
        };
        let err = invalid_cache_k
            .to_llama_config()
            .expect_err("invalid --cache-type-k should fail");
        assert!(
            err.to_string().contains("invalid --cache-type-k value"),
            "unexpected error: {err}"
        );
    }
}
