#![deny(unsafe_code)]

//! Sampling chain construction, stop-sequence detection, and pure-Rust GBNF validation.

use kestrel_core::traits::CompletionOptions;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;

use crate::error::LlamaError;

/// Default RNG seed matching `LLAMA_DEFAULT_SEED` (`0xFFFFFFFF`).
pub(crate) const LLAMA_DEFAULT_SEED: u32 = u32::MAX;

/// Default EOS / chat-turn stop sequences applied across common model templates.
pub(crate) const DEFAULT_STOP_SEQUENCES: &[&str] = &[
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "</s>",
    "<end_of_turn>",
];

/// Result of checking a generated output buffer against stop sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StopCheck {
    /// A stop sequence was matched starting at the given byte index in `output`.
    Matched(usize),
    /// No stop sequence matched yet; bytes up to `safe_end` cannot start any stop sequence.
    Continue { safe_end: usize },
}

/// Builds a `LlamaSampler` chain from `CompletionOptions` and the loaded `LlamaModel`.
pub(crate) fn build_sampler(
    model: &LlamaModel,
    options: &CompletionOptions,
) -> Result<LlamaSampler, LlamaError> {
    let mut chain = Vec::with_capacity(7);

    if let Some(ref grammar_src) = options.grammar {
        if !grammar_src.is_empty() {
            validate_gbnf_grammar(grammar_src)?;
            let grammar = LlamaSampler::grammar(model, grammar_src, "root").map_err(|err| {
                LlamaError::Completion {
                    reason: format!("invalid GBNF grammar: {err}"),
                }
            })?;
            chain.push(grammar);
        }
    }

    chain.push(LlamaSampler::penalties(
        model.n_vocab(),
        64,
        options.repeat_penalty.unwrap_or(1.1),
        options.frequency_penalty.unwrap_or(0.0),
        options.presence_penalty.unwrap_or(0.0),
    ));
    chain.push(LlamaSampler::top_k(options.top_k.unwrap_or(40)));
    chain.push(LlamaSampler::top_p(options.top_p.unwrap_or(0.95), 1));
    chain.push(LlamaSampler::min_p(options.min_p.unwrap_or(0.05), 1));

    let temp = options.temperature.unwrap_or(0.8);
    if temp <= 0.0 {
        chain.push(LlamaSampler::greedy());
    } else {
        chain.push(LlamaSampler::temp(temp));
        chain.push(LlamaSampler::dist(
            options.seed.unwrap_or(LLAMA_DEFAULT_SEED),
        ));
    }

    Ok(LlamaSampler::chain_simple(chain))
}

/// Combines default EOS stops with caller-supplied custom stop sequences.
pub(crate) fn collect_stop_sequences(custom: &[String]) -> Vec<String> {
    let mut stops: Vec<String> = DEFAULT_STOP_SEQUENCES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    for s in custom {
        if !s.is_empty() && !stops.iter().any(|existing| existing == s) {
            stops.push(s.clone());
        }
    }
    stops
}

/// Checks `output` against `stops`, handling matches split across multiple token pieces.
pub(crate) fn check_stop_buffer(output: &str, stops: &[String]) -> StopCheck {
    let mut earliest_match: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = output.find(stop.as_str()) {
            earliest_match = Some(match earliest_match {
                Some(prev) => prev.min(pos),
                None => pos,
            });
        }
    }

    if let Some(pos) = earliest_match {
        return StopCheck::Matched(pos);
    }

    let mut max_pending_prefix = 0usize;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        for (idx, _) in stop.char_indices().skip(1) {
            if output.ends_with(&stop[..idx]) && idx > max_pending_prefix {
                max_pending_prefix = idx;
            }
        }
    }

    StopCheck::Continue {
        safe_end: output.len().saturating_sub(max_pending_prefix),
    }
}

/// Trims a complete string at the earliest occurrence of any stop sequence.
pub(crate) fn trim_at_stop<'a>(text: &'a str, stops: &[String]) -> &'a str {
    match check_stop_buffer(text, stops) {
        StopCheck::Matched(pos) => &text[..pos],
        StopCheck::Continue { .. } => text,
    }
}

/// Validates GBNF grammar syntax without requiring a loaded model.
///
/// Checks that the grammar is non-empty, defines a `root ::= ...` rule, uses valid rule
/// identifiers, balances quotes/brackets/parentheses, uses valid escape sequences, and
/// rejects unsupported `{m,n}` quantifier syntax.
pub fn validate_gbnf_grammar(grammar: &str) -> Result<(), LlamaError> {
    let err = |msg: String| LlamaError::Completion {
        reason: format!("invalid GBNF grammar: {msg}"),
    };

    if grammar.trim().is_empty() {
        return Err(err("grammar is empty".to_string()));
    }

    let mut has_root = false;
    let mut paren_depth: usize = 0;

    for (line_idx, raw_line) in grammar.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let rhs = if let Some(pos) = line.find("::=") {
            // Only treat `::=` as a rule definition if it occurs outside quotes/brackets.
            let lhs = line[..pos].trim();
            if is_valid_rule_name(lhs) {
                if lhs == "root" {
                    has_root = true;
                }
                &line[pos + 3..]
            } else {
                return Err(err(format!("invalid rule name '{lhs}' on line {line_no}")));
            }
        } else {
            line
        };

        validate_gbnf_expr(rhs, line_no, &mut paren_depth)?;
    }

    if paren_depth != 0 {
        return Err(err("unclosed '(' parenthesis".to_string()));
    }
    if !has_root {
        return Err(err("missing required 'root' rule definition".to_string()));
    }

    Ok(())
}

fn is_valid_rule_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn validate_gbnf_expr(
    expr: &str,
    line_no: usize,
    paren_depth: &mut usize,
) -> Result<(), LlamaError> {
    let err = |msg: String| LlamaError::Completion {
        reason: format!("invalid GBNF grammar: {msg} (line {line_no})"),
    };

    let bytes = expr.as_bytes();
    let mut i = 0usize;
    let mut in_quote = false;
    let mut in_bracket = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quote {
            if b == b'\\' {
                i += 1;
                if i >= bytes.len() {
                    return Err(err("trailing backslash inside string literal".to_string()));
                }
                validate_escape(bytes, &mut i, line_no)?;
            } else if b == b'"' {
                in_quote = false;
            }
            i += 1;
            continue;
        }

        if in_bracket {
            if b == b'\\' {
                i += 1;
                if i >= bytes.len() {
                    return Err(err("trailing backslash inside character class".to_string()));
                }
                validate_escape(bytes, &mut i, line_no)?;
            } else if b == b']' {
                in_bracket = false;
            }
            i += 1;
            continue;
        }

        match b {
            b'#' => break,
            b'"' => in_quote = true,
            b'[' => in_bracket = true,
            b']' => return Err(err("unexpected closing ']'".to_string())),
            b'(' => *paren_depth += 1,
            b')' => {
                if *paren_depth == 0 {
                    return Err(err("unexpected closing ')'".to_string()));
                }
                *paren_depth -= 1;
            }
            b'{' => {
                return Err(err(
                    "unsupported '{m,n}' repetition syntax; use '*', '+', '?', or explicit rules"
                        .to_string(),
                ));
            }
            b'}' => return Err(err("unexpected closing '}'".to_string())),
            _ => {}
        }
        i += 1;
    }

    if in_quote {
        return Err(err("unclosed string literal '\"'".to_string()));
    }
    if in_bracket {
        return Err(err("unclosed character class '['".to_string()));
    }

    Ok(())
}

fn validate_escape(bytes: &[u8], i: &mut usize, line_no: usize) -> Result<(), LlamaError> {
    let err = |msg: &str| LlamaError::Completion {
        reason: format!("invalid GBNF grammar: {msg} (line {line_no})"),
    };

    match bytes[*i] {
        b'"' | b'\\' | b'n' | b'r' | b't' | b']' | b'-' => Ok(()),
        b'x' => {
            if *i + 2 >= bytes.len()
                || !bytes[*i + 1].is_ascii_hexdigit()
                || !bytes[*i + 2].is_ascii_hexdigit()
            {
                return Err(err("invalid \\xHH escape sequence"));
            }
            *i += 2;
            Ok(())
        }
        b'u' => {
            if *i + 4 >= bytes.len() || !bytes[*i + 1..*i + 5].iter().all(u8::is_ascii_hexdigit) {
                return Err(err("invalid \\uHHHH escape sequence"));
            }
            *i += 4;
            Ok(())
        }
        b'U' => {
            if *i + 8 >= bytes.len() || !bytes[*i + 1..*i + 9].iter().all(u8::is_ascii_hexdigit) {
                return Err(err("invalid \\UHHHHHHHH escape sequence"));
            }
            *i += 8;
            Ok(())
        }
        _ => Err(err("invalid escape sequence")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_gbnf_grammar_valid_complex() {
        let g = r#"
# Comment line
root ::= "{" ws "\"ok\"" ws ":" ws value ws "}"
value ::= "true" | "false" | string | number
string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number ::= "-"? ("0" | [1-9] [0-9]*)
ws ::= [ \t\n]*
"#;
        // Note: `\/` inside GBNF literal is written as `"/"`, let's test valid GBNF escapes:
        let valid = g.replace(r#"["\\/bfnrt]"#, r#"["\\bfnrt]"#);
        assert!(validate_gbnf_grammar(&valid).is_ok());
    }

    #[test]
    fn test_validate_gbnf_grammar_rejects_invalid() {
        assert!(validate_gbnf_grammar("").is_err());
        assert!(validate_gbnf_grammar("   \n# only comment").is_err());
        assert!(validate_gbnf_grammar(r#"value ::= "ok""#).is_err());
        assert!(validate_gbnf_grammar("root ::= [unclosed-bracket").is_err());
        assert!(validate_gbnf_grammar(r#"root ::= "unclosed"#).is_err());
        assert!(validate_gbnf_grammar("root ::= (\"a\"").is_err());
        assert!(validate_gbnf_grammar("root ::= \"a\")").is_err());
        assert!(validate_gbnf_grammar("root ::= \"a\"{2,4}").is_err());
        assert!(validate_gbnf_grammar(r#"root ::= "\xZZ""#).is_err());
        assert!(validate_gbnf_grammar(r#"1bad ::= "a""#).is_err());
    }

    #[test]
    fn test_stop_sequence_matching_single_and_split_tokens() {
        let stops = collect_stop_sequences(&["END_TURN".to_string()]);

        assert_eq!(
            check_stop_buffer("hello world<|im_end|>ignored", &stops),
            StopCheck::Matched(11)
        );
        assert_eq!(trim_at_stop("abcEND_TURNxyz", &stops), "abc");

        let mut buf = String::new();
        buf.push_str("hello ");
        assert_eq!(
            check_stop_buffer(&buf, &stops),
            StopCheck::Continue { safe_end: 6 }
        );

        buf.push_str("<|im_");
        assert_eq!(
            check_stop_buffer(&buf, &stops),
            StopCheck::Continue { safe_end: 6 }
        );

        buf.push_str("end|>");
        assert_eq!(check_stop_buffer(&buf, &stops), StopCheck::Matched(6));

        assert_eq!(
            check_stop_buffer("done END_", &stops),
            StopCheck::Continue { safe_end: 5 }
        );
    }
}
