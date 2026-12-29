//! Real multi-sequence continuous batching over a single unified `LlamaContext`.

use std::sync::Arc;

use kestrel_core::traits::{BatchItem, CompletionOptions, CompletionResult};
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use crate::config::LlamaConfig;
use crate::error::LlamaError;
use crate::kv_snapshot::{decode_kv_snapshot, encode_kv_snapshot};
use crate::owned_context::OwnedLlamaContext;
use crate::restore::shared_prefix_len;
use crate::sampler::{build_sampler, check_stop_buffer, collect_stop_sequences, StopCheck};

/// Whether a prompt replaces the full session context or appends a delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptMode {
    FullReplace,
    Delta,
}

/// Owned snapshot of one batch item sent to the blocking continuous-batching task.
pub(crate) struct BatchSeqInput {
    pub(crate) prompt: String,
    pub(crate) mode: PromptMode,
    pub(crate) options: CompletionOptions,
    pub(crate) prev_kv_state: Vec<u8>,
    pub(crate) prev_context_text: String,
}

/// Result produced for one sequence after continuous batching finishes.
pub(crate) struct BatchSeqOutput {
    pub(crate) output: String,
    pub(crate) prefill_tokens: usize,
    pub(crate) generated_tokens: usize,
    pub(crate) all_tokens: Vec<u32>,
    pub(crate) kv_snapshot: Vec<u8>,
    pub(crate) kv_size: usize,
}

struct ActiveSeqState {
    item_idx: usize,
    seq_id: i32,
    pos: i32,
    batch_idx: i32,
    sampler: LlamaSampler,
    generated: usize,
    max_tokens: usize,
    stops: Vec<String>,
    raw_bytes: Vec<u8>,
    output: String,
    tokens: Vec<LlamaToken>,
    prefill_tokens: usize,
    active: bool,
}

struct PreparedPrefill {
    item_idx: usize,
    seq_id: i32,
    start_pos: i32,
    delta_tokens: Vec<LlamaToken>,
    all_prompt_tokens: Vec<LlamaToken>,
    prefill_tokens: usize,
}

/// Plans which tokens must be decoded for a sequence given its restored tokens and prompt mode.
pub(crate) fn plan_sequence_tokens(
    existing: &[LlamaToken],
    prompt_tokens: &[LlamaToken],
    mode: PromptMode,
) -> (usize, Vec<LlamaToken>, Vec<LlamaToken>) {
    match mode {
        PromptMode::FullReplace => {
            let shared = shared_prefix_len(existing, prompt_tokens);
            let delta = prompt_tokens[shared..].to_vec();
            (shared, delta, prompt_tokens.to_vec())
        }
        PromptMode::Delta => {
            let mut combined = existing.to_vec();
            combined.extend_from_slice(prompt_tokens);
            (existing.len(), prompt_tokens.to_vec(), combined)
        }
    }
}

/// Executes multiple sequences concurrently inside a single `OwnedLlamaContext`.
pub(crate) async fn execute_batch_completion(
    model: Arc<LlamaModel>,
    config: &LlamaConfig,
    items: &mut [BatchItem<'_>],
    classify_prompt: fn(&kestrel_core::session::Session, &str) -> PromptMode,
) -> Result<Vec<CompletionResult>, kestrel_core::Error> {
    let inputs: Vec<BatchSeqInput> = items
        .iter()
        .map(|item| BatchSeqInput {
            prompt: item.prompt.to_string(),
            mode: classify_prompt(item.session, item.prompt),
            options: item.options.clone(),
            prev_kv_state: item.session.kv_state.clone(),
            prev_context_text: item.session.context_text.clone(),
        })
        .collect();

    let cfg = config.clone();
    let outputs = tokio::task::spawn_blocking(move || run_continuous_batch(model, &cfg, inputs))
        .await
        .map_err(|err| LlamaError::TaskJoin {
            reason: err.to_string(),
        })??;

    let mut results = Vec::with_capacity(items.len());
    for (item, out) in items.iter_mut().zip(outputs) {
        let mode = classify_prompt(item.session, item.prompt);
        match mode {
            PromptMode::FullReplace => {
                item.session.context_text = format!("{}{}", item.prompt, out.output);
            }
            PromptMode::Delta => {
                item.session.context_text =
                    format!("{}{}{}", item.session.context_text, item.prompt, out.output);
            }
        }
        item.session.tokens = out.all_tokens;
        item.session.kv_state = out.kv_snapshot;
        item.session
            .record_access(item.session.tokens.len(), out.kv_size);
        // Clear any stale single-session handle so the next turn restores from the KKV2 snapshot.
        item.session.backend_handle = None;

        results.push(CompletionResult {
            text: out.output,
            prefill_tokens: out.prefill_tokens,
            generated_tokens: out.generated_tokens,
        });
    }

    Ok(results)
}

fn run_continuous_batch(
    model: Arc<LlamaModel>,
    config: &LlamaConfig,
    inputs: Vec<BatchSeqInput>,
) -> Result<Vec<BatchSeqOutput>, LlamaError> {
    let n_seq_max = inputs.len() as u32;
    let params = config.to_context_params(n_seq_max, false);
    let mut owned = OwnedLlamaContext::new(Arc::clone(&model), params)?;
    let n_batch = (owned.context().n_batch() as usize).max(1);
    let vocab = model.vocab();

    // 1. Restore snapshots per sequence and plan delta prefill tokens.
    let mut prepared = Vec::with_capacity(inputs.len());
    for (i, input) in inputs.iter().enumerate() {
        let seq_id = i as i32;
        let existing: Vec<LlamaToken> =
            if let Some((snap_tokens, kv_bytes)) = decode_kv_snapshot(&input.prev_kv_state) {
                if !kv_bytes.is_empty() && owned.import_seq_kv_bytes(seq_id, kv_bytes)? {
                    snap_tokens.into_iter().map(LlamaToken).collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

        let add_special = matches!(input.mode, PromptMode::FullReplace);
        let mut prompt_tokens = vocab.tokenize(input.prompt.as_bytes(), add_special, true);
        if prompt_tokens.is_empty() && existing.is_empty() && !input.prev_context_text.is_empty() {
            prompt_tokens = vocab.tokenize(input.prev_context_text.as_bytes(), true, true);
        }

        let (shared_prefix, mut delta_tokens, all_prompt_tokens) =
            plan_sequence_tokens(&existing, &prompt_tokens, input.mode);

        if shared_prefix < existing.len() {
            owned
                .context_mut()
                .clear_kv_cache_seq(Some(seq_id as u32), Some(shared_prefix as u32), None)
                .map_err(|err| LlamaError::ContextAdvance {
                    reason: format!("failed to truncate seq {seq_id} KV cache: {err:?}"),
                })?;
        }

        // If the prompt matched the existing snapshot completely, re-evaluate the last token
        // so that this sequence has fresh logits in the final prefill batch.
        let mut start_pos = shared_prefix as i32;
        if delta_tokens.is_empty() && !all_prompt_tokens.is_empty() {
            let last_idx = all_prompt_tokens.len() - 1;
            owned
                .context_mut()
                .clear_kv_cache_seq(Some(seq_id as u32), Some(last_idx as u32), None)
                .map_err(|err| LlamaError::ContextAdvance {
                    reason: format!("failed to rewind last token on seq {seq_id}: {err:?}"),
                })?;
            delta_tokens.push(all_prompt_tokens[last_idx]);
            start_pos = last_idx as i32;
        }

        let prefill_tokens = delta_tokens.len();
        prepared.push(PreparedPrefill {
            item_idx: i,
            seq_id,
            start_pos,
            delta_tokens,
            all_prompt_tokens,
            prefill_tokens,
        });
    }

    // 2. Shared prefill phase: pack all non-final delta tokens into shared batches (logits = false).
    let mut prefill_queue: Vec<(LlamaToken, i32, i32)> = Vec::new();
    let mut final_tokens: Vec<(usize, i32, LlamaToken, i32)> = Vec::with_capacity(prepared.len());

    for prep in &prepared {
        if prep.delta_tokens.is_empty() {
            continue;
        }
        let last_offset = prep.delta_tokens.len() - 1;
        for (idx, &tok) in prep.delta_tokens[..last_offset].iter().enumerate() {
            prefill_queue.push((tok, prep.start_pos + idx as i32, prep.seq_id));
        }
        final_tokens.push((
            prep.item_idx,
            prep.seq_id,
            prep.delta_tokens[last_offset],
            prep.start_pos + last_offset as i32,
        ));
    }

    let mut offset = 0usize;
    while offset < prefill_queue.len() {
        let end = (offset + n_batch).min(prefill_queue.len());
        let chunk = &prefill_queue[offset..end];
        let mut batch = LlamaBatch::new(chunk.len(), 1);
        for &(tok, pos, seq_id) in chunk {
            batch
                .add(tok, pos, &[seq_id], false)
                .map_err(|err| LlamaError::ContextAdvance {
                    reason: format!("failed to pack prefill batch: {err:?}"),
                })?;
        }
        owned
            .context_mut()
            .decode(&mut batch)
            .map_err(|err| LlamaError::ContextAdvance {
                reason: format!("shared prefill decode failed: {err:?}"),
            })?;
        offset = end;
    }

    // Decode every sequence's final prompt token in one batch with logits = true so every
    // sequence starts continuous decoding with valid logits simultaneously.
    let mut seq_states: Vec<ActiveSeqState> = prepared
        .into_iter()
        .map(|prep| {
            let opt = &inputs[prep.item_idx].options;
            let sampler = build_sampler(model.as_ref(), opt)?;
            let pos = prep.start_pos + prep.delta_tokens.len() as i32;
            Ok(ActiveSeqState {
                item_idx: prep.item_idx,
                seq_id: prep.seq_id,
                pos,
                batch_idx: -1,
                sampler,
                generated: 0,
                max_tokens: opt.max_tokens,
                stops: collect_stop_sequences(&opt.stop),
                raw_bytes: Vec::new(),
                output: String::new(),
                tokens: prep.all_prompt_tokens,
                prefill_tokens: prep.prefill_tokens,
                active: opt.max_tokens > 0 && !prep.delta_tokens.is_empty(),
            })
        })
        .collect::<Result<Vec<_>, LlamaError>>()?;

    if !final_tokens.is_empty() {
        let mut final_batch = LlamaBatch::new(final_tokens.len(), 1);
        for (batch_idx, &(item_idx, seq_id, tok, pos)) in final_tokens.iter().enumerate() {
            final_batch.add(tok, pos, &[seq_id], true).map_err(|err| {
                LlamaError::ContextAdvance {
                    reason: format!("failed to add final prompt token: {err:?}"),
                }
            })?;
            seq_states[item_idx].batch_idx = batch_idx as i32;
        }
        owned
            .context_mut()
            .decode(&mut final_batch)
            .map_err(|err| LlamaError::ContextAdvance {
                reason: format!("final prefill batch decode failed: {err:?}"),
            })?;
    }

    // 3. Continuous decoding phase: sample and decode all active sequences together.
    while seq_states.iter().any(|s| s.active) {
        let mut next_step_tokens: Vec<(usize, LlamaToken)> = Vec::new();

        for state in &mut seq_states {
            if !state.active || state.batch_idx < 0 {
                continue;
            }
            // `LlamaSampler::sample` calls `llama_sampler_accept` internally.
            let tok = state.sampler.sample(owned.context(), state.batch_idx);

            if vocab.is_eog(tok) {
                state.active = false;
                continue;
            }

            state.generated += 1;

            vocab.token_to_piece_into(tok, &mut state.raw_bytes, true, None);
            state.output = String::from_utf8_lossy(&state.raw_bytes).into_owned();

            if let StopCheck::Matched(stop_pos) = check_stop_buffer(&state.output, &state.stops) {
                state.output.truncate(stop_pos);
                state.active = false;
                continue;
            }

            if state.generated >= state.max_tokens {
                state.active = false;
                continue;
            }

            next_step_tokens.push((state.item_idx, tok));
        }

        if next_step_tokens.is_empty() {
            break;
        }

        let mut step_batch = LlamaBatch::new(next_step_tokens.len(), 1);
        for (batch_idx, &(item_idx, tok)) in next_step_tokens.iter().enumerate() {
            let state = &mut seq_states[item_idx];
            step_batch
                .add(tok, state.pos, &[state.seq_id], true)
                .map_err(|err| LlamaError::Completion {
                    reason: format!(
                        "failed to add decode token for seq {}: {err:?}",
                        state.seq_id
                    ),
                })?;
            state.pos += 1;
            state.batch_idx = batch_idx as i32;
        }

        owned
            .context_mut()
            .decode(&mut step_batch)
            .map_err(|err| LlamaError::Completion {
                reason: format!("continuous batch decode failed: {err:?}"),
            })?;

        for &(item_idx, tok) in &next_step_tokens {
            seq_states[item_idx].tokens.push(tok);
        }
    }

    // 4. Export per-sequence binary KKV2 snapshots.
    let mut outputs = Vec::with_capacity(seq_states.len());
    for state in seq_states {
        let kv_bytes = owned.export_seq_kv_bytes(state.seq_id)?;
        let kv_size = kv_bytes.len();
        let all_tokens_i32: Vec<i32> = state.tokens.iter().map(|t| t.0).collect();
        let all_tokens: Vec<u32> = all_tokens_i32.iter().map(|&t| t as u32).collect();
        let kv_snapshot = encode_kv_snapshot(&all_tokens_i32, &kv_bytes);

        outputs.push(BatchSeqOutput {
            output: state.output,
            prefill_tokens: state.prefill_tokens,
            generated_tokens: state.generated,
            all_tokens,
            kv_snapshot,
            kv_size,
        });
    }

    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_sequence_tokens_full_replace_and_delta() {
        let existing = vec![LlamaToken(1), LlamaToken(2), LlamaToken(3)];
        let prompt = vec![LlamaToken(1), LlamaToken(2), LlamaToken(9), LlamaToken(10)];

        let (shared, delta, all) =
            plan_sequence_tokens(&existing, &prompt, PromptMode::FullReplace);
        assert_eq!(shared, 2);
        assert_eq!(delta, vec![LlamaToken(9), LlamaToken(10)]);
        assert_eq!(all, prompt);

        let delta_prompt = vec![LlamaToken(4), LlamaToken(5)];
        let (shared_d, delta_d, all_d) =
            plan_sequence_tokens(&existing, &delta_prompt, PromptMode::Delta);
        assert_eq!(shared_d, 3);
        assert_eq!(delta_d, vec![LlamaToken(4), LlamaToken(5)]);
        assert_eq!(
            all_d,
            vec![
                LlamaToken(1),
                LlamaToken(2),
                LlamaToken(3),
                LlamaToken(4),
                LlamaToken(5)
            ]
        );
    }
}
