//! SSE streaming response handler for OpenAI chat completions.

use std::sync::Arc;

use axum::http::{header, StatusCode};
use axum::response::Response;
use kestrel_core::session::SessionId;
use kestrel_core::traits::{Backend, CompletionOptions, CompletionResult, SessionStore};
use kestrel_tools::ModelOutput;
use tokio_stream::wrappers::ReceiverStream;
use tracing::error;

use crate::error::ServerError;
use crate::handlers::{current_timestamp, AppState};
use crate::types::{
    ChatChunkChoice, ChatCompletionChunk, ChatDelta, StreamToolCallDelta,
    StreamToolCallFunctionDelta, Usage,
};

fn build_sse_response(
    sse_rx: tokio::sync::mpsc::Receiver<Result<axum::body::Bytes, std::convert::Infallible>>,
) -> Result<Response, ServerError> {
    let body = axum::body::Body::from_stream(ReceiverStream::new(sse_rx));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .body(body)
        .map_err(|e| ServerError::Internal {
            reason: e.to_string(),
        })
}

async fn send_chunk(
    sse_tx: &tokio::sync::mpsc::Sender<Result<axum::body::Bytes, std::convert::Infallible>>,
    chunk: &ChatCompletionChunk,
) -> bool {
    if let Ok(json) = serde_json::to_string(chunk) {
        let msg = format!("data: {json}\n\n");
        return sse_tx.send(Ok(axum::body::Bytes::from(msg))).await.is_ok();
    }
    true
}

fn make_usage_chunk(
    chunk_id: String,
    created: u64,
    model: String,
    result: &CompletionResult,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        id: chunk_id,
        object: "chat.completion.chunk".to_string(),
        created,
        model,
        choices: Vec::new(),
        usage: Some(Usage {
            prompt_tokens: result.prefill_tokens,
            completion_tokens: result.generated_tokens,
            total_tokens: result.prefill_tokens + result.generated_tokens,
        }),
    }
}

/// Dispatches streaming completion task and returns SSE response stream.
pub fn handle_chat_stream<B: Backend + 'static, S: SessionStore + 'static>(
    state: &Arc<AppState<B, S>>,
    session_id: SessionId,
    model: String,
    prompt: String,
    options: CompletionOptions,
    include_usage: bool,
) -> Result<Response, ServerError> {
    let (token_tx, mut token_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let (result_tx, result_rx) = tokio::sync::oneshot::channel::<CompletionResult>();
    let manager = Arc::clone(&state.manager);
    let sess_id_clone = session_id.clone();
    let prompt_clone = prompt.clone();
    let options_clone = options.clone();
    let requested_model = model.clone();

    tokio::spawn(async move {
        match manager
            .complete_stream_with_model(
                &sess_id_clone,
                Some(&requested_model),
                &prompt_clone,
                &options_clone,
                token_tx,
            )
            .await
        {
            Ok(res) => {
                let _ = result_tx.send(res);
            }
            Err(err) => {
                error!(session = %sess_id_clone, error = %err, "Streaming completion task failed");
            }
        }
    });

    let (sse_tx, sse_rx) =
        tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::convert::Infallible>>(32);
    let created = current_timestamp();
    let chunk_id = format!("chatcmpl-{created}");
    let model_name = model;

    tokio::spawn(async move {
        // 1. Initial role chunk
        let initial_chunk = ChatCompletionChunk {
            id: chunk_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model_name.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: Some("assistant".to_string()),
                    content: Some(String::new()),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };

        if !send_chunk(&sse_tx, &initial_chunk).await {
            drop(token_rx);
            return;
        }

        // 2. Stream subsequent tokens
        while let Some(piece) = token_rx.recv().await {
            if piece.is_empty() {
                continue;
            }
            let chunk = ChatCompletionChunk {
                id: chunk_id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model_name.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: Some(piece),
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
            };

            if !send_chunk(&sse_tx, &chunk).await {
                // Cooperative cancellation: dropping receiver closes backend's token_tx.
                drop(token_rx);
                return;
            }
        }

        // 3. Final chunk with finish_reason
        let final_chunk = ChatCompletionChunk {
            id: chunk_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model_name.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta::default(),
                finish_reason: Some("stop".to_string()),
            }],
            usage: None,
        };

        if !send_chunk(&sse_tx, &final_chunk).await {
            return;
        }

        // 4. Optional usage chunk
        if include_usage {
            if let Ok(res) = result_rx.await {
                let usage_chunk = make_usage_chunk(chunk_id, created, model_name, &res);
                if !send_chunk(&sse_tx, &usage_chunk).await {
                    return;
                }
            }
        }

        // 5. SSE termination signal
        let _ = sse_tx
            .send(Ok(axum::body::Bytes::from("data: [DONE]\n\n")))
            .await;
    });

    build_sse_response(sse_rx)
}

/// Emits an OpenAI-compliant SSE response for a completed text result (e.g. structured output).
pub fn sse_response_for_text(
    model: String,
    text: String,
    result: CompletionResult,
    include_usage: bool,
) -> Result<Response, ServerError> {
    let (sse_tx, sse_rx) =
        tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::convert::Infallible>>(32);
    let created = current_timestamp();
    let chunk_id = format!("chatcmpl-{created}");

    tokio::spawn(async move {
        let initial_chunk = ChatCompletionChunk {
            id: chunk_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: Some("assistant".to_string()),
                    content: Some(String::new()),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if !send_chunk(&sse_tx, &initial_chunk).await {
            return;
        }

        if !text.is_empty() {
            let content_chunk = ChatCompletionChunk {
                id: chunk_id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: Some(text),
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
            };
            if !send_chunk(&sse_tx, &content_chunk).await {
                return;
            }
        }

        let final_chunk = ChatCompletionChunk {
            id: chunk_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta::default(),
                finish_reason: Some("stop".to_string()),
            }],
            usage: None,
        };
        if !send_chunk(&sse_tx, &final_chunk).await {
            return;
        }

        if include_usage {
            let usage_chunk = make_usage_chunk(chunk_id, created, model, &result);
            if !send_chunk(&sse_tx, &usage_chunk).await {
                return;
            }
        }

        let _ = sse_tx
            .send(Ok(axum::body::Bytes::from("data: [DONE]\n\n")))
            .await;
    });

    build_sse_response(sse_rx)
}

/// Emits an OpenAI-compliant SSE response for a [`ModelOutput`] produced by `ToolRuntime`.
pub fn sse_response_for_model_output(
    model: String,
    output: ModelOutput,
    result: CompletionResult,
    include_usage: bool,
) -> Result<Response, ServerError> {
    match output {
        ModelOutput::Text(text) => sse_response_for_text(model, text, result, include_usage),
        ModelOutput::ToolCalls(calls) => {
            let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<
                Result<axum::body::Bytes, std::convert::Infallible>,
            >(32);
            let created = current_timestamp();
            let chunk_id = format!("chatcmpl-{created}");

            tokio::spawn(async move {
                let initial_chunk = ChatCompletionChunk {
                    id: chunk_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: Some("assistant".to_string()),
                            content: None,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                if !send_chunk(&sse_tx, &initial_chunk).await {
                    return;
                }

                for (index, call) in calls.iter().enumerate() {
                    let openai_call = call.to_openai();
                    let delta_chunk = ChatCompletionChunk {
                        id: chunk_id.clone(),
                        object: "chat.completion.chunk".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: None,
                                content: None,
                                tool_calls: Some(vec![StreamToolCallDelta {
                                    index,
                                    id: Some(openai_call.id),
                                    call_type: Some(openai_call.call_type),
                                    function: Some(StreamToolCallFunctionDelta {
                                        name: Some(openai_call.function.name),
                                        arguments: Some(openai_call.function.arguments),
                                    }),
                                }]),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if !send_chunk(&sse_tx, &delta_chunk).await {
                        return;
                    }
                }

                let final_chunk = ChatCompletionChunk {
                    id: chunk_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta::default(),
                        finish_reason: Some("tool_calls".to_string()),
                    }],
                    usage: None,
                };
                if !send_chunk(&sse_tx, &final_chunk).await {
                    return;
                }

                if include_usage {
                    let usage_chunk = make_usage_chunk(chunk_id, created, model, &result);
                    if !send_chunk(&sse_tx, &usage_chunk).await {
                        return;
                    }
                }

                let _ = sse_tx
                    .send(Ok(axum::body::Bytes::from("data: [DONE]\n\n")))
                    .await;
            });

            build_sse_response(sse_rx)
        }
    }
}
