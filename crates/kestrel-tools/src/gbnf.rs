//! JSON Schema to llama.cpp GBNF grammar compiler.
//!
//! Compiles JSON Schemas, [`StructuredOutputMode`] values, and [`ToolDefinition`]
//! slices into GBNF grammars compatible with `llama.cpp` / `llama_cpp` 0.3.2
//! (no `{m,n}` range quantifiers; only `*`, `+`, and `?`).

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;

use crate::error::ToolError;
use crate::structured::StructuredOutputMode;
use crate::types::ToolDefinition;

/// Maximum explicit repetition count emitted for `minItems`/`maxItems` without `{m,n}` quantifiers.
const MAX_EXPLICIT_ARRAY_BOUNDS: usize = 16;

/// Base JSON primitive rules shared by every generated GBNF grammar.
const BASE_RULES: &str = "\
ws ::= [ \\t\\n\\r]*
string ::= \"\\\"\" ([^\"\\\\] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* \"\\\"\"
number ::= (\"-\"? ([0-9] | [1-9] [0-9]*)) (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?
integer ::= \"-\"? ([0-9] | [1-9] [0-9]*)
boolean ::= \"true\" | \"false\"
null ::= \"null\"
value ::= object | array | string | number | boolean | null
object ::= \"{\" ws (string ws \":\" ws value (ws \",\" ws string ws \":\" ws value)*)? ws \"}\"
array ::= \"[\" ws (value (ws \",\" ws value)*)? ws \"]\"";

/// Returns a complete llama.cpp GBNF grammar matching any valid JSON object.
pub fn json_object_grammar() -> String {
    format!("root ::= ws object ws\n{BASE_RULES}\n")
}

/// Compiles a JSON Schema into a valid llama.cpp GBNF grammar with a `root` rule.
///
/// Supports `type` (single and union arrays), `properties`, `required`,
/// `additionalProperties`, `enum`, `const`, `items` (with optional `minItems`/`maxItems`),
/// `anyOf`, `oneOf`, and local `$ref` (`#/$defs/...` and `#/definitions/...`) with
/// cycle detection.
pub fn json_schema_to_gbnf(schema: &Value) -> Result<String, ToolError> {
    let mut compiler = GbnfCompiler::new(schema, "root");
    let root_expr = compiler.compile_node(schema)?;
    Ok(compiler.finish(format!("ws {root_expr} ws")))
}

/// Compiles a [`StructuredOutputMode`] into a llama.cpp GBNF grammar.
pub fn structured_mode_to_gbnf(mode: &StructuredOutputMode) -> Result<String, ToolError> {
    match mode {
        StructuredOutputMode::JsonObject => Ok(json_object_grammar()),
        StructuredOutputMode::JsonSchema { name, schema, .. } => {
            if schema.is_null() {
                return Ok(json_object_grammar());
            }
            let mut compiler = GbnfCompiler::new(schema, name);
            let root_expr = compiler.compile_node(schema)?;
            Ok(compiler.finish(format!("ws {root_expr} ws")))
        }
    }
}

/// Compiles a slice of [`ToolDefinition`]s into a llama.cpp GBNF grammar matching
/// one or more `<tool_call>` blocks constrained to each tool's exact name and argument schema.
pub fn tools_to_gbnf(tools: &[ToolDefinition]) -> Result<String, ToolError> {
    if tools.is_empty() {
        return Err(ToolError::InvalidSchemaDefinition {
            tool_name: "<tools>".to_string(),
            reason: "at least one tool definition is required to generate a GBNF grammar"
                .to_string(),
        });
    }

    let mut rules: Vec<(String, String)> = Vec::new();
    let mut tool_rule_names: Vec<String> = Vec::with_capacity(tools.len());

    for (idx, tool) in tools.iter().enumerate() {
        let name = &tool.function.name;
        if name.trim().is_empty() {
            return Err(ToolError::InvalidSchemaDefinition {
                tool_name: format!("<tool-{idx}>"),
                reason: "tool name must not be empty".to_string(),
            });
        }

        let params = &tool.function.parameters;
        let args_rule = if params.is_null() || params == &Value::Object(Default::default()) {
            "object".to_string()
        } else {
            let prefix = format!("t{idx}");
            let mut compiler = GbnfCompiler::with_prefix(params, name, &prefix);
            let expr = compiler.compile_node(params)?;
            let args_rule_name = format!("{prefix}-args");
            rules.extend(compiler.rules);
            rules.push((args_rule_name.clone(), expr));
            args_rule_name
        };

        let tool_rule_name = format!("tool-{idx}");
        let name_lit = gbnf_json_string_literal(name);
        let tool_expr = format!(
            "\"<tool_call>\" ws \"{{\" ws \"\\\"name\\\"\" ws \":\" ws {name_lit} ws \",\" ws \"\\\"arguments\\\"\" ws \":\" ws {args_rule} ws \"}}\" ws \"</tool_call>\""
        );
        rules.push((tool_rule_name.clone(), tool_expr));
        tool_rule_names.push(tool_rule_name);
    }

    let single_call = tool_rule_names.join(" | ");
    let mut out = String::new();
    out.push_str(&format!(
        "root ::= ws ({single_call}) (ws ({single_call}))* ws\n"
    ));
    for (rule_name, expr) in rules {
        out.push_str(&format!("{rule_name} ::= {expr}\n"));
    }
    out.push_str(BASE_RULES);
    out.push('\n');
    Ok(out)
}

/// Escapes a raw string into a GBNF double-quoted literal.
fn gbnf_escape_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Encodes a string as a JSON string literal (including quotes and JSON escaping),
/// then escapes that JSON literal for embedding inside a GBNF double-quoted string.
fn gbnf_json_string_literal(s: &str) -> String {
    let json = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    gbnf_escape_literal(&json)
}

/// Encodes an arbitrary JSON value as a canonical compact JSON literal in GBNF.
fn gbnf_json_value_literal(value: &Value) -> Result<String, ToolError> {
    let json = serde_json::to_string(value).map_err(|err| ToolError::InvalidSchemaDefinition {
        tool_name: "schema".to_string(),
        reason: format!("failed to serialize JSON literal: {err}"),
    })?;
    Ok(gbnf_escape_literal(&json))
}

/// Sanitizes an arbitrary identifier into a valid GBNF rule name (`[a-z0-9-]+`).
fn sanitize_rule_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "rule".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolves a local JSON Pointer reference (`#/$defs/Foo`, `#/definitions/Bar`, etc.)
/// against the root schema document.
fn resolve_json_pointer<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    if pointer.is_empty() {
        return Some(root);
    }
    if !pointer.starts_with('/') {
        return None;
    }
    root.pointer(pointer)
}

struct GbnfCompiler<'a> {
    root_schema: &'a Value,
    tool_name: &'a str,
    prefix: String,
    counter: usize,
    /// Generated rules in emission order.
    rules: Vec<(String, String)>,
    /// Maps JSON Pointer `$ref` strings to reserved GBNF rule names (breaks cycles).
    ref_map: HashMap<String, String>,
}

impl<'a> GbnfCompiler<'a> {
    fn new(root_schema: &'a Value, tool_name: &'a str) -> Self {
        Self {
            root_schema,
            tool_name,
            prefix: "r".to_string(),
            counter: 0,
            rules: Vec::new(),
            ref_map: HashMap::new(),
        }
    }

    fn with_prefix(root_schema: &'a Value, tool_name: &'a str, prefix: &str) -> Self {
        Self {
            root_schema,
            tool_name,
            prefix: sanitize_rule_name(prefix),
            counter: 0,
            rules: Vec::new(),
            ref_map: HashMap::new(),
        }
    }

    fn next_rule_name(&mut self, hint: &str) -> String {
        let id = self.counter;
        self.counter += 1;
        let clean = sanitize_rule_name(hint);
        format!("{}-{clean}-{id}", self.prefix)
    }

    fn push_rule(&mut self, name: String, expr: String) -> String {
        self.rules.push((name.clone(), expr));
        name
    }

    fn finish(self, root_expr: String) -> String {
        let mut out = String::new();
        out.push_str(&format!("root ::= {root_expr}\n"));
        for (name, expr) in self.rules {
            out.push_str(&format!("{name} ::= {expr}\n"));
        }
        out.push_str(BASE_RULES);
        out.push('\n');
        out
    }

    fn invalid(&self, reason: impl Into<String>) -> ToolError {
        ToolError::InvalidSchemaDefinition {
            tool_name: self.tool_name.to_string(),
            reason: reason.into(),
        }
    }

    fn compile_node(&mut self, schema: &Value) -> Result<String, ToolError> {
        let obj = match schema {
            Value::Bool(true) => return Ok("value".to_string()),
            Value::Bool(false) => {
                return Err(self.invalid("boolean schema 'false' cannot be satisfied"));
            }
            Value::Object(map) => map,
            _ => return Err(self.invalid("JSON schema node must be an object or boolean")),
        };

        if obj.is_empty() {
            return Ok("value".to_string());
        }

        // Local $ref with cycle detection.
        if let Some(ref_val) = obj.get("$ref") {
            let ref_str = ref_val
                .as_str()
                .ok_or_else(|| self.invalid("'$ref' value must be a string"))?;
            return self.compile_ref(ref_str);
        }

        // Exact constant value.
        if let Some(const_val) = obj.get("const") {
            return gbnf_json_value_literal(const_val);
        }

        // Enumerated literal values.
        if let Some(enum_val) = obj.get("enum") {
            return self.compile_enum(enum_val);
        }

        // Combinators: anyOf / oneOf.
        if let Some(any_of) = obj.get("anyOf") {
            return self.compile_alternation(any_of, "anyof");
        }
        if let Some(one_of) = obj.get("oneOf") {
            return self.compile_alternation(one_of, "oneof");
        }

        // Schema type (single string or array of types).
        match obj.get("type") {
            Some(Value::String(t)) => self.compile_typed(t, obj),
            Some(Value::Array(types)) => {
                if types.is_empty() {
                    return Err(self.invalid("'type' array must not be empty"));
                }
                let mut alts = Vec::with_capacity(types.len());
                for t in types {
                    let t_str = t
                        .as_str()
                        .ok_or_else(|| self.invalid("'type' array entries must be strings"))?;
                    alts.push(self.compile_typed(t_str, obj)?);
                }
                if alts.len() == 1 {
                    Ok(alts.remove(0))
                } else {
                    let rule_name = self.next_rule_name("union");
                    Ok(self.push_rule(rule_name, alts.join(" | ")))
                }
            }
            None => {
                // Infer object or array if structural keywords are present.
                if obj.contains_key("properties") || obj.contains_key("additionalProperties") {
                    self.compile_object(obj)
                } else if obj.contains_key("items") {
                    self.compile_array(obj)
                } else {
                    Ok("value".to_string())
                }
            }
            Some(_) => Err(self.invalid("'type' must be a string or an array of strings")),
        }
    }

    fn compile_ref(&mut self, ref_str: &str) -> Result<String, ToolError> {
        if let Some(existing) = self.ref_map.get(ref_str) {
            return Ok(existing.clone());
        }

        let target = resolve_json_pointer(self.root_schema, ref_str)
            .ok_or_else(|| self.invalid(format!("unresolvable local $ref '{ref_str}'")))?;

        let hint = ref_str.rsplit('/').next().unwrap_or("ref");
        let rule_name = self.next_rule_name(hint);
        // Reserve rule name before recursing so self-recursive schemas terminate cleanly.
        self.ref_map.insert(ref_str.to_string(), rule_name.clone());

        let expr = self.compile_node(target)?;
        self.rules.push((rule_name.clone(), expr));
        Ok(rule_name)
    }

    fn compile_enum(&mut self, enum_val: &Value) -> Result<String, ToolError> {
        let arr = enum_val
            .as_array()
            .ok_or_else(|| self.invalid("'enum' must be an array"))?;
        if arr.is_empty() {
            return Err(self.invalid("'enum' array must not be empty"));
        }
        let mut lits = Vec::with_capacity(arr.len());
        for item in arr {
            lits.push(gbnf_json_value_literal(item)?);
        }
        if lits.len() == 1 {
            Ok(lits.remove(0))
        } else {
            let rule_name = self.next_rule_name("enum");
            Ok(self.push_rule(rule_name, lits.join(" | ")))
        }
    }

    fn compile_alternation(
        &mut self,
        variants_val: &Value,
        keyword: &str,
    ) -> Result<String, ToolError> {
        let variants = variants_val
            .as_array()
            .ok_or_else(|| self.invalid(format!("'{keyword}' must be an array")))?;
        if variants.is_empty() {
            return Err(self.invalid(format!("'{keyword}' array must not be empty")));
        }
        let mut alts = Vec::with_capacity(variants.len());
        for variant in variants {
            alts.push(self.compile_node(variant)?);
        }
        if alts.len() == 1 {
            Ok(alts.remove(0))
        } else {
            let rule_name = self.next_rule_name(keyword);
            Ok(self.push_rule(rule_name, alts.join(" | ")))
        }
    }

    fn compile_typed(
        &mut self,
        type_name: &str,
        obj: &serde_json::Map<String, Value>,
    ) -> Result<String, ToolError> {
        match type_name {
            "object" => self.compile_object(obj),
            "array" => self.compile_array(obj),
            "string" => Ok("string".to_string()),
            "integer" => Ok("integer".to_string()),
            "number" => Ok("number".to_string()),
            "boolean" => Ok("boolean".to_string()),
            "null" => Ok("null".to_string()),
            other => Err(self.invalid(format!("unsupported JSON Schema type '{other}'"))),
        }
    }

    fn compile_object(
        &mut self,
        obj: &serde_json::Map<String, Value>,
    ) -> Result<String, ToolError> {
        let additional_rule = match obj.get("additionalProperties") {
            Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) | None => Some("value".to_string()),
            Some(sub) if sub.is_object() => Some(self.compile_node(sub)?),
            Some(_) => None,
        };

        let props_map = match obj.get("properties") {
            Some(Value::Object(map)) if !map.is_empty() => map,
            _ => {
                // No explicit properties declared.
                return match additional_rule {
                    None => {
                        let name = self.next_rule_name("obj");
                        Ok(self.push_rule(name, "\"{\" ws \"}\"".to_string()))
                    }
                    Some(val_rule) if val_rule == "value" => Ok("object".to_string()),
                    Some(val_rule) => {
                        let kv_name = self.next_rule_name("kv");
                        let kv_rule =
                            self.push_rule(kv_name, format!("string ws \":\" ws {val_rule}"));
                        let obj_name = self.next_rule_name("obj");
                        Ok(self.push_rule(
                            obj_name,
                            format!("\"{{\" ws ({kv_rule} (ws \",\" ws {kv_rule})*)? ws \"}}\""),
                        ))
                    }
                };
            }
        };

        let required_set: HashSet<&str> = match obj.get("required") {
            Some(Value::Array(arr)) => arr.iter().filter_map(|v| v.as_str()).collect(),
            _ => HashSet::new(),
        };

        // Sort keys deterministically regardless of serde_json map backing.
        let sorted_props: BTreeMap<&String, &Value> = props_map.iter().collect();

        let mut required_rules: Vec<String> = Vec::new();
        let mut optional_rules: Vec<String> = Vec::new();

        for (key, prop_schema) in sorted_props {
            let val_rule = self.compile_node(prop_schema)?;
            let kv_name = self.next_rule_name(&format!("prop-{key}"));
            let key_lit = gbnf_json_string_literal(key);
            let kv_rule = self.push_rule(kv_name, format!("{key_lit} ws \":\" ws {val_rule}"));
            if required_set.contains(key.as_str()) {
                required_rules.push(kv_rule);
            } else {
                optional_rules.push(kv_rule);
            }
        }

        let extra_rule = match additional_rule {
            None => None,
            Some(val_rule) => {
                let extra_name = self.next_rule_name("extra");
                Some(self.push_rule(extra_name, format!("string ws \":\" ws {val_rule}")))
            }
        };

        let obj_name = self.next_rule_name("obj");

        let body = if !required_rules.is_empty() {
            let mut parts = vec![required_rules.join(" ws \",\" ws ")];
            for opt in &optional_rules {
                parts.push(format!("(ws \",\" ws {opt})?"));
            }
            if let Some(extra) = &extra_rule {
                parts.push(format!("(ws \",\" ws {extra})*"));
            }
            parts.join(" ")
        } else {
            // Only optional (and/or additional) properties: build right-to-left suffix rules
            // so grammar size remains O(N) while accepting any subset in deterministic key order.
            let extra_tail = extra_rule
                .as_ref()
                .map(|e| format!("(ws \",\" ws {e})*"))
                .unwrap_or_default();

            let mut tail_names: Vec<String> = vec![String::new(); optional_rules.len() + 1];
            tail_names[optional_rules.len()] = extra_tail;

            for i in (0..optional_rules.len()).rev() {
                let opt = &optional_rules[i];
                let next_tail = &tail_names[i + 1];
                let tail_expr = if next_tail.is_empty() {
                    format!("(ws \",\" ws {opt})?")
                } else {
                    format!("(ws \",\" ws {opt})? {next_tail}")
                };
                let tail_rule_name = self.next_rule_name("opt-tail");
                tail_names[i] = self.push_rule(tail_rule_name, tail_expr);
            }

            let mut first_choices: Vec<String> = Vec::new();
            for (i, opt) in optional_rules.iter().enumerate() {
                let next_tail = &tail_names[i + 1];
                if next_tail.is_empty() {
                    first_choices.push(opt.clone());
                } else {
                    first_choices.push(format!("{opt} {next_tail}"));
                }
            }
            if let Some(extra) = &extra_rule {
                let base_tail = &tail_names[optional_rules.len()];
                first_choices.push(format!("{extra} {base_tail}"));
            }

            if first_choices.is_empty() {
                String::new()
            } else {
                format!("({})?", first_choices.join(" | "))
            }
        };

        let obj_expr = if body.is_empty() {
            "\"{\" ws \"}\"".to_string()
        } else {
            format!("\"{{\" ws {body} ws \"}}\"")
        };

        Ok(self.push_rule(obj_name, obj_expr))
    }

    fn compile_array(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String, ToolError> {
        let item_rule = match obj.get("items") {
            Some(items_schema) if items_schema.is_object() || items_schema.is_boolean() => {
                self.compile_node(items_schema)?
            }
            None => return Ok("array".to_string()),
            Some(_) => return Err(self.invalid("'items' must be a schema object or boolean")),
        };

        let min_items = obj
            .get("minItems")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let max_items = obj
            .get("maxItems")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let expr = match (min_items, max_items) {
            (Some(min), Some(max)) if min > max => {
                return Err(self.invalid(format!(
                    "'minItems' ({min}) cannot exceed 'maxItems' ({max})"
                )));
            }
            (_, Some(0)) => "\"[\" ws \"]\"".to_string(),
            (Some(min), Some(max)) if max <= MAX_EXPLICIT_ARRAY_BOUNDS => {
                let mut inner = String::new();
                if min == 0 {
                    inner.push_str(&item_rule);
                    for _ in 1..max {
                        inner.push_str(&format!(" (ws \",\" ws {item_rule})?"));
                    }
                    format!("\"[\" ws ({inner})? ws \"]\"")
                } else {
                    inner.push_str(&item_rule);
                    for _ in 1..min {
                        inner.push_str(&format!(" ws \",\" ws {item_rule}"));
                    }
                    for _ in min..max {
                        inner.push_str(&format!(" (ws \",\" ws {item_rule})?"));
                    }
                    format!("\"[\" ws {inner} ws \"]\"")
                }
            }
            (Some(min), None) if (1..=MAX_EXPLICIT_ARRAY_BOUNDS).contains(&min) => {
                let mut inner = item_rule.clone();
                for _ in 1..min {
                    inner.push_str(&format!(" ws \",\" ws {item_rule}"));
                }
                format!("\"[\" ws {inner} (ws \",\" ws {item_rule})* ws \"]\"")
            }
            _ => {
                format!("\"[\" ws ({item_rule} (ws \",\" ws {item_rule})*)? ws \"]\"")
            }
        };

        let arr_name = self.next_rule_name("arr");
        Ok(self.push_rule(arr_name, expr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Validates structural invariants required by llama_cpp 0.3.2 GBNF parser:
    /// - contains a `root ::= ` rule
    /// - every rule name matches `[a-zA-Z0-9-]+`
    /// - no `{m,n}` range quantifiers appear outside double-quoted string literals
    fn assert_valid_gbnf(grammar: &str) {
        let mut has_root = false;
        for line in grammar.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (name, rhs) = trimmed
                .split_once("::=")
                .unwrap_or_else(|| panic!("invalid GBNF rule line (missing ::=): {trimmed}"));
            let name = name.trim();
            assert!(!name.is_empty(), "empty rule name in line: {trimmed}");
            assert!(
                name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'),
                "invalid rule name '{name}' in line: {trimmed}"
            );
            if name == "root" {
                has_root = true;
            }

            // Scan outside string literals and character classes for `{m,n}` quantifiers.
            let mut in_quotes = false;
            let mut in_class = false;
            let mut escaped = false;
            for ch in rhs.chars() {
                if escaped {
                    escaped = false;
                    continue;
                }
                if ch == '\\' && (in_quotes || in_class) {
                    escaped = true;
                    continue;
                }
                if ch == '"' && !in_class {
                    in_quotes = !in_quotes;
                    continue;
                }
                if !in_quotes && ch == '[' {
                    in_class = true;
                    continue;
                }
                if !in_quotes && ch == ']' {
                    in_class = false;
                    continue;
                }
                if !in_quotes && !in_class && ch == '{' {
                    panic!("unsupported range quantifier '{{...}}' in rule: {trimmed}");
                }
            }
        }
        assert!(has_root, "GBNF grammar missing 'root' rule:\n{grammar}");
    }

    #[test]
    fn test_json_object_grammar_structure() {
        let g = json_object_grammar();
        assert_valid_gbnf(&g);
        assert!(g.starts_with("root ::= ws object ws\n"));
        assert!(g.contains("string ::="));
        assert!(g.contains("number ::="));
        assert!(g.contains("integer ::="));
        assert!(g.contains("boolean ::="));
        assert!(g.contains("null ::="));
        assert!(g.contains("ws ::="));
    }

    #[test]
    fn test_schema_object_required_and_optional_fields() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "age": { "type": "integer" },
                "score": { "type": "number" },
                "active": { "type": "boolean" },
                "note": { "type": "null" }
            },
            "required": ["name", "age"],
            "additionalProperties": false
        });
        let g = json_schema_to_gbnf(&schema).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.contains("prop-name"));
        assert!(g.contains("prop-age"));
        assert!(g.contains("prop-score"));
        assert!(g.contains("prop-active"));
        assert!(g.contains("prop-note"));
        // additionalProperties: false should omit extra rule
        assert!(!g.contains("-extra-"));
    }

    #[test]
    fn test_schema_additional_properties_true_vs_false() {
        let schema_open = json!({
            "type": "object",
            "properties": { "a": { "type": "string" } },
            "required": ["a"],
            "additionalProperties": true
        });
        let g_open = json_schema_to_gbnf(&schema_open).unwrap();
        assert_valid_gbnf(&g_open);
        assert!(g_open.contains("-extra-"));

        let schema_closed = json!({
            "type": "object",
            "properties": { "a": { "type": "string" } },
            "required": ["a"],
            "additionalProperties": false
        });
        let g_closed = json_schema_to_gbnf(&schema_closed).unwrap();
        assert_valid_gbnf(&g_closed);
        assert!(!g_closed.contains("-extra-"));
    }

    #[test]
    fn test_schema_only_optional_properties() {
        let schema = json!({
            "type": "object",
            "properties": {
                "first": { "type": "string" },
                "second": { "type": "integer" }
            },
            "additionalProperties": false
        });
        let g = json_schema_to_gbnf(&schema).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.contains("prop-first"));
        assert!(g.contains("prop-second"));
        assert!(g.contains("opt-tail"));
    }

    #[test]
    fn test_schema_nested_objects_and_arrays() {
        let schema = json!({
            "type": "object",
            "properties": {
                "users": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "integer" },
                            "tags": {
                                "type": "array",
                                "items": { "type": "string" }
                            }
                        },
                        "required": ["id"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["users"],
            "additionalProperties": false
        });
        let g = json_schema_to_gbnf(&schema).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.contains("prop-users"));
        assert!(g.contains("prop-id"));
        assert!(g.contains("prop-tags"));
    }

    #[test]
    fn test_schema_enum_and_const_with_escaping() {
        let schema = json!({
            "type": "object",
            "properties": {
                "status": {
                    "enum": ["ok", "say \"hi\"", "line\nbreak", 42, true, null]
                },
                "kind": {
                    "const": "event\\v1"
                }
            },
            "required": ["status", "kind"],
            "additionalProperties": false
        });
        let g = json_schema_to_gbnf(&schema).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.contains("\"\\\"ok\\\"\""));
        assert!(g.contains("\"\\\"say \\\\\\\"hi\\\\\\\"\\\"\""));
        assert!(g.contains("\"\\\"line\\\\nbreak\\\"\""));
        assert!(g.contains("\"42\""));
        assert!(g.contains("\"true\""));
        assert!(g.contains("\"null\""));
        assert!(g.contains("\"\\\"event\\\\\\\\v1\\\"\""));
    }

    #[test]
    fn test_schema_anyof_oneof_and_union_types() {
        let schema = json!({
            "type": "object",
            "properties": {
                "nullable_str": { "type": ["string", "null"] },
                "choice_any": {
                    "anyOf": [
                        { "type": "string" },
                        { "type": "integer" }
                    ]
                },
                "choice_one": {
                    "oneOf": [
                        { "type": "boolean" },
                        { "type": "null" }
                    ]
                }
            },
            "required": ["nullable_str", "choice_any", "choice_one"],
            "additionalProperties": false
        });
        let g = json_schema_to_gbnf(&schema).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.contains("union"));
        assert!(g.contains("anyof"));
        assert!(g.contains("oneof"));
        assert!(g.contains("string | null"));
        assert!(g.contains("string | integer"));
        assert!(g.contains("boolean | null"));
    }

    #[test]
    fn test_schema_defs_ref_and_recursion() {
        let schema = json!({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "value": { "type": "integer" },
                        "next": {
                            "anyOf": [
                                { "$ref": "#/$defs/Node" },
                                { "type": "null" }
                            ]
                        }
                    },
                    "required": ["value"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Node"
        });
        let g = json_schema_to_gbnf(&schema).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.contains("node-0"));
        assert!(g.contains("prop-value"));
        assert!(g.contains("prop-next"));
    }

    #[test]
    fn test_schema_definitions_ref_and_missing_ref_error() {
        let schema = json!({
            "definitions": {
                "Label": { "type": "string" }
            },
            "type": "object",
            "properties": {
                "label": { "$ref": "#/definitions/Label" }
            },
            "required": ["label"],
            "additionalProperties": false
        });
        let g = json_schema_to_gbnf(&schema).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.contains("label-0"));

        let bad_schema = json!({ "$ref": "#/$defs/DoesNotExist" });
        let err = json_schema_to_gbnf(&bad_schema);
        assert!(matches!(
            err,
            Err(ToolError::InvalidSchemaDefinition { .. })
        ));
    }

    #[test]
    fn test_empty_schema_falls_back_to_value() {
        let g = json_schema_to_gbnf(&json!({})).unwrap();
        assert_valid_gbnf(&g);
        assert!(g.starts_with("root ::= ws value ws\n"));
    }

    #[test]
    fn test_structured_mode_to_gbnf() {
        let g_obj = structured_mode_to_gbnf(&StructuredOutputMode::JsonObject).unwrap();
        assert_valid_gbnf(&g_obj);
        assert!(g_obj.starts_with("root ::= ws object ws\n"));

        let mode = StructuredOutputMode::JsonSchema {
            name: "Person".to_string(),
            description: Some("A person".to_string()),
            schema: json!({
                "type": "object",
                "properties": { "name": { "type": "string" } },
                "required": ["name"],
                "additionalProperties": false
            }),
            strict: true,
        };
        let g_schema = structured_mode_to_gbnf(&mode).unwrap();
        assert_valid_gbnf(&g_schema);
        assert!(g_schema.contains("prop-name"));
    }

    #[test]
    fn test_tools_to_gbnf_single_and_multiple() {
        let single = vec![ToolDefinition::new_function(
            "get_weather",
            Some("Fetch weather".to_string()),
            json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
                "additionalProperties": false
            }),
        )];
        let g1 = tools_to_gbnf(&single).unwrap();
        assert_valid_gbnf(&g1);
        assert!(g1.contains("<tool_call>"));
        assert!(g1.contains("</tool_call>"));
        assert!(g1.contains("get_weather"));
        assert!(g1.contains("prop-city"));

        let multi = vec![
            single[0].clone(),
            ToolDefinition::new_function(
                "add_numbers",
                None,
                json!({
                    "type": "object",
                    "properties": {
                        "a": { "type": "number" },
                        "b": { "type": "number" }
                    },
                    "required": ["a", "b"],
                    "additionalProperties": false
                }),
            ),
        ];
        let g2 = tools_to_gbnf(&multi).unwrap();
        assert_valid_gbnf(&g2);
        assert!(g2.contains("tool-0"));
        assert!(g2.contains("tool-1"));
        assert!(g2.contains("get_weather"));
        assert!(g2.contains("add_numbers"));
        assert!(g2.contains("prop-city"));
        assert!(g2.contains("prop-a"));
        assert!(g2.contains("prop-b"));
    }

    #[test]
    fn test_tools_to_gbnf_empty_returns_error() {
        let err = tools_to_gbnf(&[]);
        assert!(matches!(
            err,
            Err(ToolError::InvalidSchemaDefinition { .. })
        ));
    }
}
