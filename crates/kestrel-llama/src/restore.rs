//! Session restoration, KV snapshot replay, and batched token decoding helpers.

use std::sync::Arc;

use kestrel_core::session::Session;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use tracing::debug;

use crate::config::LlamaConfig;
use crate::error::LlamaError;
use crate::kv_snapshot::decode_kv_snapshot;
use crate::owned_context::OwnedLlamaContext;

/// Computes the length of the shared token prefix between `a` and `b`.
pub(crate) fn shared_prefix_len(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()))
}

/// Decodes `tokens` into `seq_id` starting at position `start_pos` in chunks of `n_batch`.
///
/// If `logits_on_last` is true, logits are requested only for the very last token.
pub(crate) fn decode_tokens_in_batches(
    ctx: &mut LlamaContext<'_>,
    seq_id: i32,
    tokens: &[LlamaToken],
    start_pos: i32,
    n_batch: usize,
    logits_on_last: bool,
) -> Result<(), LlamaError> {
    if tokens.is_empty() {
        return Ok(());
    }

    let chunk_size = n_batch.max(1);
    let mut pos = start_pos;
    let total = tokens.len();
    let mut offset = 0usize;

    while offset < total {
        let end = (offset + chunk_size).min(total);
        let chunk = &tokens[offset..end];
        let mut batch = LlamaBatch::new(chunk.len(), 1);

        for (idx, &tok) in chunk.iter().enumerate() {
            let is_last = offset + idx + 1 == total;
            batch
                .add(tok, pos, &[seq_id], logits_on_last && is_last)
                .map_err(|err| LlamaError::ContextAdvance {
                    reason: format!("failed to add token to batch: {err:?}"),
                })?;
            pos += 1;
        }

        ctx.decode(&mut batch)
            .map_err(|err| LlamaError::ContextAdvance {
                reason: format!("batch decode failed: {err:?}"),
            })?;

        offset = end;
    }

    Ok(())
}

/// Decodes legacy 4-byte little-endian token IDs stored in `session.kv_state`.
pub(crate) fn decode_legacy_token_bytes(bytes: &[u8]) -> Vec<LlamaToken> {
    bytes
        .chunks_exact(4)
        .map(|chunk| {
            let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            LlamaToken(id as i32)
        })
        .collect()
}

/// Creates a new `OwnedLlamaContext` and restores `session` state.
///
/// Prefers lossless binary `KKV2` KV cache restoration (`import_seq_kv_bytes`) with zero
/// prefill recomputation, and falls back gracefully to token replay if the snapshot is
/// legacy or rejected by `llama.cpp`.
pub(crate) fn create_restored_context(
    model: Arc<LlamaModel>,
    config: &LlamaConfig,
    session: &Session,
    n_seq_max: u32,
) -> Result<OwnedLlamaContext, LlamaError> {
    let params = config.to_context_params(n_seq_max, false);
    let mut owned = OwnedLlamaContext::new(Arc::clone(&model), params)?;

    if let Some((snap_tokens, kv_bytes)) = decode_kv_snapshot(&session.kv_state) {
        if !kv_bytes.is_empty() {
            match owned.import_seq_kv_bytes(0, kv_bytes) {
                Ok(true) => {
                    let tokens = snap_tokens.into_iter().map(LlamaToken).collect();
                    owned.set_tokens(tokens);
                    debug!(
                        session_id = %session.metadata.id,
                        kv_bytes = kv_bytes.len(),
                        "Restored session from KKV2 binary KV snapshot with zero prefill"
                    );
                    return Ok(owned);
                }
                Ok(false) => {
                    debug!(
                        session_id = %session.metadata.id,
                        "KKV2 binary KV snapshot rejected by llama.cpp; falling back to token replay"
                    );
                }
                Err(err) => {
                    debug!(
                        session_id = %session.metadata.id,
                        error = %err,
                        "KKV2 import failed; falling back to token replay"
                    );
                }
            }
        }
    }

    let tokens: Vec<LlamaToken> = if !session.tokens.is_empty() {
        session
            .tokens
            .iter()
            .map(|&t| LlamaToken(t as i32))
            .collect()
    } else if !session.kv_state.is_empty() {
        if let Some((snap_tokens, _)) = decode_kv_snapshot(&session.kv_state) {
            snap_tokens.into_iter().map(LlamaToken).collect()
        } else {
            decode_legacy_token_bytes(&session.kv_state)
        }
    } else if !session.context_text.is_empty() {
        model
            .vocab()
            .tokenize(session.context_text.as_bytes(), true, true)
    } else {
        Vec::new()
    };

    if !tokens.is_empty() {
        let n_batch = owned.context().n_batch() as usize;
        decode_tokens_in_batches(owned.context_mut(), 0, &tokens, 0, n_batch, false)?;
        owned.set_tokens(tokens);
    }

    Ok(owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_core::session::SessionId;

    #[test]
    fn test_kv_state_token_deserialization() {
        let mut session = Session::new(SessionId::from("sess-test"), "test-model");
        let token_ids: Vec<u32> = vec![101, 102, 103, 104];
        session.kv_state = token_ids.iter().flat_map(|&t| t.to_le_bytes()).collect();

        let decoded_tokens = decode_legacy_token_bytes(&session.kv_state);
        assert_eq!(
            decoded_tokens,
            vec![
                LlamaToken(101),
                LlamaToken(102),
                LlamaToken(103),
                LlamaToken(104)
            ]
        );
    }

    #[test]
    fn test_shared_prefix_len() {
        let a = [LlamaToken(1), LlamaToken(2), LlamaToken(3), LlamaToken(4)];
        let b = [LlamaToken(1), LlamaToken(2), LlamaToken(9)];
        assert_eq!(shared_prefix_len(&a, &b), 2);
        assert_eq!(shared_prefix_len(&a, &a), 4);
        assert_eq!(shared_prefix_len(&[], &b), 0);
        assert_eq!(shared_prefix_len(&a, &[LlamaToken(1), LlamaToken(2)]), 2);
    }
}
