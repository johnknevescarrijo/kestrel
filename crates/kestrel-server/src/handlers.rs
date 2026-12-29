//! Request handlers for OpenAI compatibility and Kestrel session endpoints.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::Json;
use kestrel_core::session::SessionId;
use kestrel_core::traits::{Backend, CompletionOptions, SessionStore};
use tracing::debug;

use crate::error::ServerError;
use crate::prompt::{format_prompt, ChatTemplate};
use crate::types::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ModelListResponse,
    ModelObject, Usage,
};

/// Shared application state containing session manager, scheduler, and model metadata.
pub struct AppState<B: Backend + 'static, S: SessionStore + 'static> {
    /// Active session manager.
    pub manager: Arc<kestrel_core::manager::SessionManager<B, S>>,
    /// Continuous batching scheduler.
    pub scheduler: Arc<kestrel_core::scheduler::BatchScheduler<B, S>>,
    /// Configured model name.
    pub model_id: String,
    /// Available models served by this instance.
    pub available_models: Vec<String>,
    /// Per-model chat template mapping.
    pub model_templates: HashMap<String, ChatTemplate>,
    session_counter: AtomicU64,
}

impl<B: Backend + 'static, S: SessionStore + 'static> AppState<B, S> {
    /// Creates a new `AppState` with default batch configuration.
    pub fn new(
        manager: Arc<kestrel_core::manager::SessionManager<B, S>>,
        model_id: impl Into<String>,
    ) -> Self {
        Self::with_batch_config(
            manager,
            model_id,
            kestrel_core::scheduler::BatchConfig::default(),
        )
    }

    /// Creates a new `AppState` configured with an explicit dynamic batching configuration.
    pub fn with_batch_config(
        manager: Arc<kestrel_core::manager::SessionManager<B, S>>,
        model_id: impl Into<String>,
        config: kestrel_core::scheduler::BatchConfig,
    ) -> Self {
        let scheduler = Arc::new(kestrel_core::scheduler::BatchScheduler::new(
            Arc::clone(&manager),
            config,
        ));
        let model_str = model_id.into();
        let mut model_templates = HashMap::new();
        model_templates.insert(model_str.clone(), ChatTemplate::detect(None, &model_str));
        Self {
            manager,
            scheduler,
            model_id: model_str.clone(),
            available_models: vec![model_str],
            model_templates,
            session_counter: AtomicU64::new(1),
        }
    }

    /// Configures the list of available model IDs.
    pub fn with_models(mut self, models: Vec<String>) -> Self {
        if !models.is_empty() {
            for model in &models {
                self.model_templates
                    .entry(model.clone())
                    .or_insert_with(|| ChatTemplate::detect(None, model));
            }
            self.available_models = models;
        }
        self
    }

    /// Overrides chat templates for specific model identifiers.
    pub fn with_chat_templates(mut self, templates: HashMap<String, ChatTemplate>) -> Self {
        self.model_templates.extend(templates);
        self
    }

    /// Returns the configured [`ChatTemplate`] for `model`, falling back to name-based detection.
    pub fn template_for_model(&self, model: &str) -> ChatTemplate {
        self.model_templates
            .get(model)
            .copied()
            .unwrap_or_else(|| ChatTemplate::detect(None, model))
    }

    /// Generates a unique monotonic session identifier for requests without one.
    pub fn next_auto_session_id(&self) -> String {
        let count = self.session_counter.fetch_add(1, Ordering::Relaxed);
        format!("auto-{count}")
    }
}

/// Returns unix timestamp in seconds.
pub(crate) fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// `GET /v1/models`
pub async fn list_models<B: Backend, S: SessionStore>(
    State(state): State<Arc<AppState<B, S>>>,
) -> Result<Json<ModelListResponse>, ServerError> {
    let data = state
        .available_models
        .iter()
        .map(|id| ModelObject {
            id: id.clone(),
            object: "model".to_string(),
            created: 1677610602,
            owned_by: "kestrel".to_string(),
        })
        .collect();
    Ok(Json(ModelListResponse {
        object: "list".to_string(),
        data,
    }))
}

pub use crate::types::validate_and_create_session_id;

/// Resolves session identifier from headers, request body, or auto-generation.
fn resolve_session_id<B: Backend, S: SessionStore>(
    headers: &HeaderMap,
    req: &ChatCompletionRequest,
    state: &AppState<B, S>,
) -> Result<SessionId, ServerError> {
    // 1. Header `x-kestrel-session-id`
    if let Some(val) = headers.get("x-kestrel-session-id") {
        if let Ok(id_str) = val.to_str() {
            let trimmed = id_str.trim();
            if !trimmed.is_empty() {
                return validate_and_create_session_id(trimmed);
            }
        }
    }

    // 2. Request body `session_id`
    if let Some(ref body_id) = req.session_id {
        let trimmed = body_id.trim();
        if !trimmed.is_empty() {
            return validate_and_create_session_id(trimmed);
        }
    }

    // 3. Request body `user`
    if let Some(ref user_id) = req.user {
        let trimmed = user_id.trim();
        if !trimmed.is_empty() {
            return validate_and_create_session_id(trimmed);
        }
    }

    // 4. Auto-generated fallback
    let auto_id = state.next_auto_session_id();
    validate_and_create_session_id(&auto_id)
}

fn build_completion_options(
    req: &ChatCompletionRequest,
    template: ChatTemplate,
) -> CompletionOptions {
    let mut stop = template.stop_sequences();
    if let Some(ref req_stop) = req.stop {
        for s in req_stop.clone().into_vec() {
            if !stop.contains(&s) {
                stop.push(s);
            }
        }
    }

    CompletionOptions {
        max_tokens: req.max_tokens.unwrap_or(512),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repeat_penalty: req.repeat_penalty,
        frequency_penalty: req.frequency_penalty,
        presence_penalty: req.presence_penalty,
        seed: req.seed,
        stop,
        grammar: None,
    }
}

/// `POST /v1/chat/completions`
pub async fn chat_completions<B: Backend + 'static, S: SessionStore + 'static>(
    State(state): State<Arc<AppState<B, S>>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ServerError> {
    if req.messages.is_empty() {
        return Err(ServerError::BadRequest {
            reason: "messages array must not be empty".to_string(),
        });
    }

    let session_id = resolve_session_id(&headers, &req, &state)?;
    let requested_model = if req.model.trim().is_empty() || req.model == "default" {
        state.model_id.clone()
    } else {
        req.model.clone()
    };
    let template = state.template_for_model(&requested_model);
    let options = build_completion_options(&req, template);
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    debug!(
        session = %session_id,
        messages_count = req.messages.len(),
        stream = stream_mode,
        include_usage = include_usage,
        model = %requested_model,
        template = ?template,
        "Dispatching chat completion"
    );

    let is_none_tool_choice = matches!(
        req.tool_choice.as_ref(),
        Some(serde_json::Value::String(s)) if s == "none"
    );

    if let Some(tools) = req
        .tools
        .as_ref()
        .filter(|t| !t.is_empty() && !is_none_tool_choice)
    {
        let require_tool = match req.tool_choice.as_ref() {
            Some(serde_json::Value::String(s)) => s == "required",
            Some(serde_json::Value::Object(map)) => map.contains_key("function"),
            _ => false,
        };

        let tool_prompt = format_prompt(template, &req.messages, Some(tools), None);
        let max_retries = req.max_tool_retries.unwrap_or(3);
        let runtime = kestrel_tools::ToolRuntime::new(max_retries);

        let (model_output, result) = runtime
            .complete_with_tools_and_model(
                &state.manager,
                &session_id,
                Some(&requested_model),
                &tool_prompt,
                &options,
                tools,
                require_tool,
            )
            .await?;

        if stream_mode {
            return crate::streaming::sse_response_for_model_output(
                requested_model,
                model_output,
                result,
                include_usage,
            );
        }

        let created = current_timestamp();
        let choice = match model_output {
            kestrel_tools::ModelOutput::ToolCalls(calls) => {
                let openai_calls: Vec<kestrel_tools::OpenAiToolCall> =
                    calls.iter().map(|c| c.to_openai()).collect();
                let mut msg = ChatMessage::assistant("");
                msg.tool_calls = Some(openai_calls);
                ChatChoice {
                    index: 0,
                    message: msg,
                    finish_reason: Some("tool_calls".to_string()),
                }
            }
            kestrel_tools::ModelOutput::Text(text) => ChatChoice {
                index: 0,
                message: ChatMessage::assistant(text),
                finish_reason: Some("stop".to_string()),
            },
        };

        let response = ChatCompletionResponse {
            id: format!("chatcmpl-{created}"),
            object: "chat.completion".to_string(),
            created,
            model: requested_model,
            choices: vec![choice],
            usage: Usage {
                prompt_tokens: result.prefill_tokens,
                completion_tokens: result.generated_tokens,
                total_tokens: result.prefill_tokens + result.generated_tokens,
            },
        };

        return Ok(Json(response).into_response());
    }

    if let Some(ref rf) = req.response_format {
        if rf.format_type != "text" {
            let mode = match rf.format_type.as_str() {
                "json_object" => kestrel_tools::StructuredOutputMode::JsonObject,
                "json_schema" => {
                    let js = rf.json_schema.as_ref().ok_or_else(|| ServerError::BadRequest {
                        reason: "json_schema configuration with 'schema' is required when response_format.type is 'json_schema'".into(),
                    })?;
                    let schema = js.schema.as_ref().ok_or_else(|| ServerError::BadRequest {
                        reason: "json_schema configuration with 'schema' is required when response_format.type is 'json_schema'".into(),
                    })?;
                    kestrel_tools::StructuredOutputMode::JsonSchema {
                        name: js.name.clone(),
                        description: js.description.clone(),
                        schema: schema.clone(),
                        strict: js.strict.unwrap_or(false),
                    }
                }
                _ => {
                    return Err(ServerError::BadRequest {
                        reason: format!("unsupported response_format type '{}'", rf.format_type),
                    });
                }
            };

            let structured_prompt = format_prompt(template, &req.messages, None, Some(&mode));
            let max_retries = req.max_tool_retries.unwrap_or(3);
            let runtime = kestrel_tools::ToolRuntime::new(max_retries);
            let result = runtime
                .complete_with_structured_output(
                    &state.manager,
                    &session_id,
                    Some(&requested_model),
                    &structured_prompt,
                    &options,
                    &mode,
                )
                .await?;

            if stream_mode {
                let text = result.text.clone();
                return crate::streaming::sse_response_for_text(
                    requested_model,
                    text,
                    result,
                    include_usage,
                );
            }

            let created = current_timestamp();
            return Ok(Json(make_chat_response(created, requested_model, &result)).into_response());
        }
    }

    let prompt = format_prompt(template, &req.messages, None, None);
    if stream_mode {
        crate::streaming::handle_chat_stream(
            &state,
            session_id,
            requested_model,
            prompt,
            options,
            include_usage,
        )
    } else {
        let result = state
            .scheduler
            .submit_with_model(session_id, Some(requested_model.clone()), prompt, options)
            .await?;

        let created = current_timestamp();
        Ok(Json(make_chat_response(created, requested_model, &result)).into_response())
    }
}

pub(crate) fn make_chat_response(
    created: u64,
    model: String,
    result: &kestrel_core::traits::CompletionResult,
) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: format!("chatcmpl-{created}"),
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage::assistant(result.text.clone()),
            finish_reason: Some("stop".to_string()),
        }],
        usage: Usage {
            prompt_tokens: result.prefill_tokens,
            completion_tokens: result.generated_tokens,
            total_tokens: result.prefill_tokens + result.generated_tokens,
        },
    }
}

// Re-export session endpoints from session_handlers module.
pub use crate::session_handlers::{delete_session, get_metrics, get_session, list_sessions};

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use kestrel_core::error::Error as CoreError;
    use kestrel_core::manager::SessionManager;
    use kestrel_core::session::Session;
    use kestrel_core::store::FileSessionStore;
    use kestrel_core::traits::{CompletionResult, SessionStore};
    use std::sync::Mutex;
    use tower::ServiceExt;

    struct RecordingBackend {
        response: String,
        last_options: Mutex<Option<CompletionOptions>>,
        last_prompt: Mutex<Option<String>>,
    }

    impl RecordingBackend {
        fn new(response: impl Into<String>) -> Self {
            Self {
                response: response.into(),
                last_options: Mutex::new(None),
                last_prompt: Mutex::new(None),
            }
        }
    }

    impl Backend for RecordingBackend {
        fn complete_with_options<'life0, 'life1, 'life2, 'async_trait>(
            &'life0 self,
            _prompt: &'life1 str,
            _options: &'life2 CompletionOptions,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<String, CoreError>> + Send + 'async_trait>,
        >
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            'life2: 'async_trait,
            Self: 'async_trait,
        {
            let response = self.response.clone();
            Box::pin(async move { Ok(response) })
        }

        fn complete_session<'life0, 'life1, 'life2, 'life3, 'async_trait>(
            &'life0 self,
            _session: &'life1 mut Session,
            prompt: &'life2 str,
            options: &'life3 CompletionOptions,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<Output = Result<CompletionResult, CoreError>>
                    + Send
                    + 'async_trait,
            >,
        >
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            'life2: 'async_trait,
            'life3: 'async_trait,
            Self: 'async_trait,
        {
            *self.last_options.lock().unwrap() = Some(options.clone());
            *self.last_prompt.lock().unwrap() = Some(prompt.to_string());
            let response = self.response.clone();
            Box::pin(async move {
                Ok(CompletionResult {
                    text: response,
                    prefill_tokens: 10,
                    generated_tokens: 5,
                })
            })
        }
    }

    fn make_test_state<B: Backend + 'static>(
        backend: Arc<B>,
        model: &str,
    ) -> (Arc<AppState<B, impl SessionStore>>, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(FileSessionStore::new(dir.path()).expect("store"));
        let manager = Arc::new(SessionManager::new(backend, store, 4, model));
        let state = Arc::new(AppState::new(manager, model));
        (state, dir)
    }

    fn parse_sse_events(raw: &str) -> (Vec<crate::types::ChatCompletionChunk>, bool) {
        let mut chunks = Vec::new();
        let mut saw_done = false;
        for line in raw.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    saw_done = true;
                } else if let Ok(chunk) =
                    serde_json::from_str::<crate::types::ChatCompletionChunk>(data)
                {
                    chunks.push(chunk);
                }
            }
        }
        (chunks, saw_done)
    }

    #[tokio::test]
    async fn test_sampling_options_and_template_forwarded() {
        let backend = Arc::new(RecordingBackend::new("Hello!"));
        let (state, _dir) = make_test_state(Arc::clone(&backend), "llama-3-8b-instruct");
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "llama-3-8b-instruct",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 64,
            "temperature": 0.6,
            "top_p": 0.85,
            "top_k": 32,
            "min_p": 0.05,
            "repeat_penalty": 1.15,
            "frequency_penalty": 0.25,
            "presence_penalty": 0.35,
            "seed": 1234,
            "stop": ["CUSTOM_STOP"]
        });

        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let opts = backend.last_options.lock().unwrap().clone().unwrap();
        assert_eq!(opts.max_tokens, 64);
        assert_eq!(opts.temperature, Some(0.6));
        assert_eq!(opts.top_p, Some(0.85));
        assert_eq!(opts.top_k, Some(32));
        assert_eq!(opts.min_p, Some(0.05));
        assert_eq!(opts.repeat_penalty, Some(1.15));
        assert_eq!(opts.frequency_penalty, Some(0.25));
        assert_eq!(opts.presence_penalty, Some(0.35));
        assert_eq!(opts.seed, Some(1234));
        assert!(opts.stop.contains(&"<|eot_id|>".to_string()));
        assert!(opts.stop.contains(&"CUSTOM_STOP".to_string()));

        let prompt = backend.last_prompt.lock().unwrap().clone().unwrap();
        assert!(prompt.starts_with("<|begin_of_text|>"));
    }

    #[tokio::test]
    async fn test_stream_with_tools_emits_tool_call_deltas_and_usage() {
        let backend = Arc::new(RecordingBackend::new(
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#,
        ));
        let (state, _dir) = make_test_state(backend, "qwen2.5-0.5b");
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "qwen2.5-0.5b",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "stream": true,
            "stream_options": {"include_usage": true},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }]
        });

        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let (chunks, saw_done) = parse_sse_events(&text);
        assert!(saw_done);
        assert!(chunks
            .iter()
            .any(|c| c.choices.iter().any(|ch| ch.delta.tool_calls.is_some())));
        assert!(chunks.iter().any(|c| c
            .choices
            .iter()
            .any(|ch| ch.finish_reason.as_deref() == Some("tool_calls"))));
        let usage_chunk = chunks.last().unwrap();
        assert!(usage_chunk.choices.is_empty());
        assert_eq!(
            usage_chunk.usage,
            Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            })
        );
    }

    #[tokio::test]
    async fn test_stream_with_structured_output() {
        let backend = Arc::new(RecordingBackend::new(r#"{"answer":42}"#));
        let (state, _dir) = make_test_state(backend, "qwen2.5-0.5b");
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "qwen2.5-0.5b",
            "messages": [{"role": "user", "content": "Give JSON answer"}],
            "stream": true,
            "stream_options": {"include_usage": true},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"]
                    }
                }
            }
        });

        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let (chunks, saw_done) = parse_sse_events(&text);
        assert!(saw_done);
        let content: String = chunks
            .iter()
            .flat_map(|c| c.choices.iter())
            .filter_map(|ch| ch.delta.content.as_deref())
            .collect();
        assert_eq!(content, r#"{"answer":42}"#);
        assert!(chunks.iter().any(|c| c
            .choices
            .iter()
            .any(|ch| ch.finish_reason.as_deref() == Some("stop"))));
        assert!(chunks.last().unwrap().usage.is_some());
    }

    #[tokio::test]
    async fn test_stream_plain_with_include_usage() {
        let backend = Arc::new(RecordingBackend::new("streamed response"));
        let (state, _dir) = make_test_state(backend, "qwen2.5-0.5b");
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "qwen2.5-0.5b",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        });

        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let (chunks, saw_done) = parse_sse_events(&text);
        assert!(saw_done);
        let content: String = chunks
            .iter()
            .flat_map(|c| c.choices.iter())
            .filter_map(|ch| ch.delta.content.as_deref())
            .collect();
        assert_eq!(content, "streamed response");
        let last = chunks.last().unwrap();
        assert!(last.choices.is_empty());
        assert_eq!(
            last.usage,
            Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            })
        );
    }
}
