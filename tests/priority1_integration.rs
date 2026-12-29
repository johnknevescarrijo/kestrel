//! Cross-crate Priority 1 integration tests verifying GBNF grammar validity against
//! the real `llama.cpp` parser, full sampling option forwarding, streaming tools &
//! structured output, multi-turn agent tool history, multi-template routing, and
//! async write-back with concurrent same-session requests.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use kestrel_core::error::Error as CoreError;
use kestrel_core::session::{Session, SessionId};
use kestrel_core::store::FileSessionStore;
use kestrel_core::traits::{Backend, BatchItem, CompletionOptions, CompletionResult, SessionStore};
use kestrel_core::{SessionManager, TierPolicy};
use kestrel_llama::validate_gbnf_grammar;
use kestrel_server::prompt::ChatTemplate;
use kestrel_server::{build_router, AppState};
use kestrel_tools::{json_object_grammar, json_schema_to_gbnf, tools_to_gbnf, ToolDefinition};
use serde_json::{json, Value};
use tempfile::tempdir;
use tower::ServiceExt;

/// A test backend that records every received `(prompt, options)` pair and returns
/// a configured response string.
struct RecordingBackend {
    response: String,
    calls: Arc<Mutex<Vec<(String, CompletionOptions)>>>,
}

impl RecordingBackend {
    fn new(response: impl Into<String>) -> Self {
        Self {
            response: response.into(),
            calls: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn calls(&self) -> Vec<(String, CompletionOptions)> {
        self.calls.lock().expect("lock poisoned").clone()
    }
}

#[async_trait]
impl Backend for RecordingBackend {
    async fn complete_with_options(
        &self,
        prompt: &str,
        options: &CompletionOptions,
    ) -> Result<String, CoreError> {
        self.calls
            .lock()
            .expect("lock poisoned")
            .push((prompt.to_string(), options.clone()));
        Ok(self.response.clone())
    }

    async fn complete_session(
        &self,
        session: &mut Session,
        prompt: &str,
        options: &CompletionOptions,
    ) -> Result<CompletionResult, CoreError> {
        self.calls
            .lock()
            .expect("lock poisoned")
            .push((prompt.to_string(), options.clone()));

        let prefill_tokens = prompt.split_whitespace().count().max(1);
        let generated_tokens = self.response.split_whitespace().count().max(1);
        session.context_text = format!("{prompt}{}", self.response);
        let next_tok = session.tokens.len() as u32;
        for i in 0..(prefill_tokens + generated_tokens) {
            session.tokens.push(next_tok + i as u32);
        }
        session.kv_state = session
            .tokens
            .iter()
            .flat_map(|&t| t.to_le_bytes())
            .collect();
        session.record_access(session.tokens.len(), session.kv_state.len());

        Ok(CompletionResult {
            text: self.response.clone(),
            prefill_tokens,
            generated_tokens,
        })
    }

    async fn complete_batch(
        &self,
        items: &mut [BatchItem<'_>],
    ) -> Result<Vec<CompletionResult>, CoreError> {
        let mut out = Vec::with_capacity(items.len());
        for item in items.iter_mut() {
            out.push(
                self.complete_session(item.session, item.prompt, item.options)
                    .await?,
            );
        }
        Ok(out)
    }

    async fn complete_session_stream(
        &self,
        session: &mut Session,
        prompt: &str,
        options: &CompletionOptions,
        token_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<CompletionResult, CoreError> {
        let res = self.complete_session(session, prompt, options).await?;
        for piece in res.text.split_inclusive(' ') {
            if token_tx.is_closed() {
                break;
            }
            let _ = token_tx.send(piece.to_string());
        }
        Ok(res)
    }
}

fn parse_sse_events(raw: &str) -> (Vec<Value>, bool) {
    let mut events = Vec::new();
    let mut saw_done = false;
    for line in raw.lines() {
        let line = line.trim();
        if let Some(payload) = line.strip_prefix("data:") {
            let payload = payload.trim();
            if payload == "[DONE]" {
                saw_done = true;
            } else if !payload.is_empty() {
                let parsed: Value = serde_json::from_str(payload)
                    .unwrap_or_else(|e| panic!("invalid SSE JSON '{payload}': {e}"));
                events.push(parsed);
            }
        }
    }
    (events, saw_done)
}

async fn post_json(router: axum::Router, uri: &str, payload: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .uri(uri)
        .method(Method::POST)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .expect("failed to build request");

    let resp = router.oneshot(req).await.expect("router oneshot failed");
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("failed to collect body")
        .to_bytes();
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("invalid utf-8 response"),
    )
}

#[test]
fn test_gbnf_grammars_parse_in_llama_cpp() {
    // 1. Generic JSON object grammar
    let obj_gbnf = json_object_grammar();
    validate_gbnf_grammar(&obj_gbnf)
        .unwrap_or_else(|e| panic!("json_object_grammar failed llama.cpp parse: {e}\n{obj_gbnf}"));

    // 2. Complex JSON Schema (nested objects, required+optional, arrays, enums,
    //    additionalProperties: false, anyOf, $defs/$ref)
    let complex_schema = json!({
        "$defs": {
            "address": {
                "type": "object",
                "properties": {
                    "street": { "type": "string" },
                    "zip": { "type": ["string", "null"] }
                },
                "required": ["street"],
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "role": { "enum": ["admin", "member", "guest"] },
            "address": { "$ref": "#/$defs/address" },
            "tags": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": { "type": "string" }
            },
            "meta": {
                "anyOf": [
                    { "type": "integer" },
                    { "type": "boolean" },
                    { "type": "null" }
                ]
            },
            "notes": { "type": "string" }
        },
        "required": ["name", "role", "address"],
        "additionalProperties": false
    });
    let schema_gbnf = json_schema_to_gbnf(&complex_schema).expect("schema compile failed");
    validate_gbnf_grammar(&schema_gbnf).unwrap_or_else(|e| {
        panic!("complex schema GBNF failed llama.cpp parse: {e}\n{schema_gbnf}")
    });

    // 3. Single tool grammar
    let weather_tool = ToolDefinition::new_function(
        "get_weather",
        Some("Fetch weather for a city".to_string()),
        json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "units": { "enum": ["celsius", "fahrenheit"] }
            },
            "required": ["city"],
            "additionalProperties": false
        }),
    );
    let single_tool_gbnf =
        tools_to_gbnf(std::slice::from_ref(&weather_tool)).expect("single tool compile");
    validate_gbnf_grammar(&single_tool_gbnf).unwrap_or_else(|e| {
        panic!("single tool GBNF failed llama.cpp parse: {e}\n{single_tool_gbnf}")
    });

    // 4. Multiple tools grammar
    let search_tool = ToolDefinition::new_function(
        "web_search",
        Some("Search the web".to_string()),
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "limit": { "type": "integer" }
            },
            "required": ["query"],
            "additionalProperties": false
        }),
    );
    let multi_tool_gbnf = tools_to_gbnf(&[weather_tool, search_tool]).expect("multi tool compile");
    validate_gbnf_grammar(&multi_tool_gbnf).unwrap_or_else(|e| {
        panic!("multi tool GBNF failed llama.cpp parse: {e}\n{multi_tool_gbnf}")
    });
}

#[tokio::test]
async fn test_http_full_sampling_options_forwarded() {
    let dir = tempdir().expect("tempdir failed");
    let store = Arc::new(FileSessionStore::new(dir.path()).expect("store failed"));
    let backend = Arc::new(RecordingBackend::new("sampled response"));
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&backend),
        store,
        4,
        "test-model",
    ));
    let state = Arc::new(AppState::new(manager, "test-model"));
    let router = build_router(state);

    let payload = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 77,
        "temperature": 0.42,
        "top_p": 0.85,
        "top_k": 32,
        "min_p": 0.05,
        "repeat_penalty": 1.15,
        "frequency_penalty": 0.3,
        "presence_penalty": 0.2,
        "seed": 12345,
        "stop": ["STOP_HERE", "END"]
    });

    let (status, _body) = post_json(router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::OK);

    let calls = backend.calls();
    assert_eq!(calls.len(), 1);
    let opts = &calls[0].1;
    assert_eq!(opts.max_tokens, 77);
    assert_eq!(opts.temperature, Some(0.42));
    assert_eq!(opts.top_p, Some(0.85));
    assert_eq!(opts.top_k, Some(32));
    assert_eq!(opts.min_p, Some(0.05));
    assert_eq!(opts.repeat_penalty, Some(1.15));
    assert_eq!(opts.frequency_penalty, Some(0.3));
    assert_eq!(opts.presence_penalty, Some(0.2));
    assert_eq!(opts.seed, Some(12345));
    assert!(
        opts.stop.contains(&"<|im_end|>".to_string()),
        "expected ChatML default stop sequence in {:?}",
        opts.stop
    );
    assert!(
        opts.stop.contains(&"STOP_HERE".to_string()),
        "expected STOP_HERE in {:?}",
        opts.stop
    );
    assert!(
        opts.stop.contains(&"END".to_string()),
        "expected END in {:?}",
        opts.stop
    );
}

#[tokio::test]
async fn test_streaming_with_tools_and_usage() {
    let dir = tempdir().expect("tempdir failed");
    let store = Arc::new(FileSessionStore::new(dir.path()).expect("store failed"));
    let tool_output =
        r#"<tool_call>{"name":"get_weather","arguments":{"city":"Tokyo"}}</tool_call>"#;
    let backend = Arc::new(RecordingBackend::new(tool_output));
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&backend),
        store,
        4,
        "tool-model",
    ));
    let state = Arc::new(AppState::new(manager, "tool-model"));
    let router = build_router(state);

    let payload = json!({
        "model": "tool-model",
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    },
                    "required": ["city"]
                }
            }
        }]
    });

    let (status, body) = post_json(router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let (events, saw_done) = parse_sse_events(&body);
    assert!(saw_done, "expected [DONE] sentinel in SSE stream:\n{body}");

    let mut saw_tool_call = false;
    let mut saw_finish_tool_calls = false;
    let mut saw_usage = false;

    for ev in &events {
        if let Some(usage) = ev.get("usage").and_then(|u| u.as_object()) {
            assert!(usage.contains_key("prompt_tokens"));
            assert!(usage.contains_key("completion_tokens"));
            assert!(usage.contains_key("total_tokens"));
            saw_usage = true;
        }
        if let Some(choices) = ev.get("choices").and_then(|c| c.as_array()) {
            for choice in choices {
                if choice.get("finish_reason").and_then(|f| f.as_str()) == Some("tool_calls") {
                    saw_finish_tool_calls = true;
                }
                if let Some(tcs) = choice
                    .get("delta")
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(|t| t.as_array())
                {
                    for tc in tcs {
                        if let Some(func) = tc.get("function") {
                            assert_eq!(
                                func.get("name").and_then(|n| n.as_str()),
                                Some("get_weather")
                            );
                            let args = func.get("arguments").and_then(|a| a.as_str()).unwrap_or("");
                            assert!(args.contains("Tokyo"), "unexpected args: {args}");
                            saw_tool_call = true;
                        }
                    }
                }
            }
        }
    }

    assert!(saw_tool_call, "missing delta.tool_calls in stream:\n{body}");
    assert!(
        saw_finish_tool_calls,
        "missing finish_reason='tool_calls' in stream:\n{body}"
    );
    assert!(saw_usage, "missing usage chunk in stream:\n{body}");
}

#[tokio::test]
async fn test_streaming_with_structured_output_attaches_grammar() {
    let dir = tempdir().expect("tempdir failed");
    let store = Arc::new(FileSessionStore::new(dir.path()).expect("store failed"));
    let backend = Arc::new(RecordingBackend::new(r#"{"answer":"ok","score":42}"#));
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&backend),
        store,
        4,
        "json-model",
    ));
    let state = Arc::new(AppState::new(manager, "json-model"));
    let router = build_router(state);

    let payload = json!({
        "model": "json-model",
        "stream": true,
        "messages": [{"role": "user", "content": "Return status"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "StatusResult",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "score": {"type": "integer"}
                    },
                    "required": ["answer", "score"],
                    "additionalProperties": false
                }
            }
        }
    });

    let (status, body) = post_json(router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let calls = backend.calls();
    assert_eq!(calls.len(), 1);
    let grammar = calls[0]
        .1
        .grammar
        .as_deref()
        .expect("expected GBNF grammar to be attached to CompletionOptions");
    validate_gbnf_grammar(grammar).expect("attached GBNF grammar must parse in llama.cpp");

    let (events, saw_done) = parse_sse_events(&body);
    assert!(saw_done, "expected [DONE] sentinel in SSE stream:\n{body}");

    let mut content = String::new();
    for ev in &events {
        if let Some(choices) = ev.get("choices").and_then(|c| c.as_array()) {
            for choice in choices {
                if let Some(piece) = choice
                    .get("delta")
                    .and_then(|d| d.get("content"))
                    .and_then(|c| c.as_str())
                {
                    content.push_str(piece);
                }
            }
        }
    }
    let parsed: Value = serde_json::from_str(&content)
        .unwrap_or_else(|e| panic!("streamed structured output is invalid JSON '{content}': {e}"));
    assert_eq!(parsed["answer"], "ok");
    assert_eq!(parsed["score"], 42);
}

#[tokio::test]
async fn test_multi_turn_agent_tool_history() {
    let dir = tempdir().expect("tempdir failed");
    let store = Arc::new(FileSessionStore::new(dir.path()).expect("store failed"));
    let backend = Arc::new(RecordingBackend::new("It is 22C in Tokyo."));
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&backend),
        store,
        4,
        "agent-model",
    ));
    let state = Arc::new(AppState::new(manager, "agent-model"));
    let router = build_router(state);

    let payload = json!({
        "model": "agent-model",
        "messages": [
            {"role": "user", "content": "What is the weather in Tokyo?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Tokyo\"}"
                    }
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "get_weather",
                "content": "{\"temp\": 22}"
            }
        ]
    });

    let (status, body) = post_json(router, "/v1/chat/completions", payload).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let calls = backend.calls();
    assert_eq!(calls.len(), 1);
    let prompt = &calls[0].0;
    assert!(
        prompt.contains("get_weather"),
        "prompt missing prior tool name: {prompt}"
    );
    assert!(
        prompt.contains("call_1"),
        "prompt missing tool_call_id: {prompt}"
    );
    assert!(
        prompt.contains("\"temp\": 22"),
        "prompt missing tool result content: {prompt}"
    );
}

#[tokio::test]
async fn test_multi_template_routing() {
    let dir = tempdir().expect("tempdir failed");
    let store = Arc::new(FileSessionStore::new(dir.path()).expect("store failed"));
    let backend = Arc::new(RecordingBackend::new("ok"));
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&backend),
        store,
        4,
        "model-a",
    ));

    let mut templates = HashMap::new();
    templates.insert("model-a".to_string(), ChatTemplate::ChatMl);
    templates.insert("model-b".to_string(), ChatTemplate::Llama3);

    let state = Arc::new(
        AppState::new(manager, "model-a")
            .with_models(vec!["model-a".to_string(), "model-b".to_string()])
            .with_chat_templates(templates),
    );
    let router = build_router(state);

    let (status_a, _) = post_json(
        router.clone(),
        "/v1/chat/completions",
        json!({
            "model": "model-a",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status_a, StatusCode::OK);

    let (status_b, _) = post_json(
        router,
        "/v1/chat/completions",
        json!({
            "model": "model-b",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status_b, StatusCode::OK);

    let calls = backend.calls();
    assert_eq!(calls.len(), 2);
    assert!(
        calls[0].0.contains("<|im_start|>user"),
        "expected ChatML markers for model-a, got: {}",
        calls[0].0
    );
    assert!(
        calls[1]
            .0
            .contains("<|start_header_id|>user<|end_header_id|>"),
        "expected Llama3 markers for model-b, got: {}",
        calls[1].0
    );
}

#[tokio::test]
async fn test_async_write_back_flush_and_concurrent_same_session() {
    let dir = tempdir().expect("tempdir failed");
    let store = Arc::new(FileSessionStore::new(dir.path()).expect("store failed"));
    let backend = Arc::new(RecordingBackend::new("concurrent reply"));
    let manager = Arc::new(
        SessionManager::with_policy(
            Arc::clone(&backend),
            Arc::clone(&store),
            TierPolicy::default(),
            "conc-model",
        )
        .with_async_write_back(true),
    );
    let state = Arc::new(AppState::new(Arc::clone(&manager), "conc-model"));
    let router = build_router(state);

    let n = 8usize;
    let mut handles = Vec::with_capacity(n);
    for i in 0..n {
        let r = router.clone();
        handles.push(tokio::spawn(async move {
            let req = Request::builder()
                .uri("/v1/chat/completions")
                .method(Method::POST)
                .header(header::CONTENT_TYPE, "application/json")
                .header("X-Kestrel-Session-Id", "shared-concurrent-session")
                .body(Body::from(
                    json!({
                        "model": "conc-model",
                        "messages": [{"role": "user", "content": format!("msg {i}")}]
                    })
                    .to_string(),
                ))
                .expect("request build failed");

            let resp = r.oneshot(req).await.expect("oneshot failed");
            assert_eq!(resp.status(), StatusCode::OK);
        }));
    }

    for h in handles {
        h.await.expect("task panicked");
    }

    assert_eq!(backend.calls().len(), n);

    manager.flush().await.expect("flush failed");

    let snapshot = store
        .load(&SessionId::from("shared-concurrent-session"))
        .await
        .expect("load failed")
        .expect("expected persisted session snapshot after flush()");
    assert!(
        !snapshot.tokens.is_empty(),
        "persisted snapshot must contain tokens from concurrent requests"
    );
    assert!(
        !snapshot.kv_state.is_empty(),
        "persisted snapshot must contain kv_state after flush()"
    );
    // Each call in RecordingBackend adds prefill_tokens + generated_tokens (>= 2 per turn).
    // If updates were lost across concurrent requests, total tokens would be much smaller.
    assert!(
        snapshot.tokens.len() >= n * 2,
        "expected >= {} tokens without lost updates, got {}",
        n * 2,
        snapshot.tokens.len()
    );
}
