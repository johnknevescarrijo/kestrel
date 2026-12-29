//! Session restoration and KV state replay helpers for llama.cpp.

use llama_cpp::{LlamaModel, LlamaSession, SessionParams, Token};

use crate::error::LlamaError;
use kestrel_core::session::Session;

/// Creates a new `LlamaSession` with the given parameters and replays stored session tokens or context text.
pub(crate) fn create_restored_session(
    model: &LlamaModel,
    session: &Session,
    session_params: SessionParams,
) -> Result<LlamaSession, LlamaError> {
    let mut new_sess =
        model
            .create_session(session_params)
            .map_err(|err| LlamaError::SessionCreation {
                reason: format!("{err:?}"),
            })?;

    let tokens: Vec<Token> = if !session.tokens.is_empty() {
        session.tokens.iter().map(|&t| Token(t as i32)).collect()
    } else if !session.kv_state.is_empty() {
        session
            .kv_state
            .chunks_exact(4)
            .map(|chunk| {
                let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                Token(id as i32)
            })
            .collect()
    } else {
        Vec::new()
    };

    if !tokens.is_empty() {
        new_sess
            .advance_context_with_tokens(&tokens)
            .map_err(|err| LlamaError::ContextAdvance {
                reason: format!("{err:?}"),
            })?;
    } else if !session.context_text.is_empty() {
        new_sess
            .advance_context(&session.context_text)
            .map_err(|err| LlamaError::ContextAdvance {
                reason: format!("{err:?}"),
            })?;
    }

    Ok(new_sess)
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

        let decoded_tokens: Vec<Token> = session
            .kv_state
            .chunks_exact(4)
            .map(|chunk| {
                let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                Token(id as i32)
            })
            .collect();

        assert_eq!(
            decoded_tokens,
            vec![Token(101), Token(102), Token(103), Token(104)]
        );
    }
}
