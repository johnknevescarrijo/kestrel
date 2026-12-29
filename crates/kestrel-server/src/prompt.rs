//! Multi-template prompt formatting utilities for standard, tool-augmented, and structured completions.

use crate::types::ChatMessage;
use kestrel_tools::{
    format_structured_output_prompt, format_tools_prompt, OpenAiToolCall, StructuredOutputMode,
    ToolDefinition,
};

/// Supported chat prompt templates for open-weights instruct models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplate {
    /// ChatML format (`<|im_start|>role\n...<|im_end|>`), used by Qwen, Yi, Hermes, etc.
    #[default]
    ChatMl,
    /// Llama 3 instruct format (`<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>`).
    Llama3,
    /// Mistral/Mixtral instruct format (`[INST] ... [/INST] ...</s>`).
    Mistral,
    /// Gemma instruct format (`<start_of_turn>role\n...<end_of_turn>`).
    Gemma,
}

impl ChatTemplate {
    /// Detects the appropriate chat template from optional GGUF `tokenizer.chat_template`
    /// metadata and/or the model identifier string.
    pub fn detect(gguf_template: Option<&str>, model_name: &str) -> Self {
        if let Some(tpl) = gguf_template {
            if tpl.contains("<|start_header_id|>") {
                return Self::Llama3;
            }
            if tpl.contains("[INST]") {
                return Self::Mistral;
            }
            if tpl.contains("<start_of_turn>") {
                return Self::Gemma;
            }
            if tpl.contains("<|im_start|>") {
                return Self::ChatMl;
            }
        }

        let lower = model_name.to_ascii_lowercase();
        if lower.contains("llama-3") || lower.contains("llama3") {
            Self::Llama3
        } else if lower.contains("mistral") || lower.contains("mixtral") {
            Self::Mistral
        } else if lower.contains("gemma") {
            Self::Gemma
        } else {
            Self::ChatMl
        }
    }

    /// Returns the default stop sequences associated with this chat template.
    pub fn stop_sequences(&self) -> Vec<String> {
        match self {
            Self::ChatMl => vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()],
            Self::Llama3 => vec!["<|eot_id|>".to_string(), "<|end_of_text|>".to_string()],
            Self::Mistral => vec!["</s>".to_string(), "[/INST]".to_string()],
            Self::Gemma => vec!["<end_of_turn>".to_string(), "<eos>".to_string()],
        }
    }
}

/// Renders an assistant message's structured tool calls into `<tool_call>` JSON blocks.
fn format_tool_calls(calls: &[OpenAiToolCall]) -> String {
    let mut out = String::new();
    for (idx, call) in calls.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let arguments: serde_json::Value = serde_json::from_str(&call.function.arguments)
            .unwrap_or_else(|_| serde_json::Value::String(call.function.arguments.clone()));
        let payload = serde_json::json!({
            "name": call.function.name,
            "arguments": arguments,
        });
        let json = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
        out.push_str("<tool_call>\n");
        out.push_str(&json);
        out.push_str("\n</tool_call>");
    }
    out
}

/// Renders a single message's content, including assistant `tool_calls` and `role: "tool"` metadata.
fn render_message_content(msg: &ChatMessage) -> String {
    if msg.role == "tool" {
        let mut header = String::from("[Tool Result");
        if let Some(ref name) = msg.name {
            header.push_str(" name=");
            header.push_str(name);
        }
        if let Some(ref id) = msg.tool_call_id {
            header.push_str(" id=");
            header.push_str(id);
        }
        header.push(']');
        if msg.content.is_empty() {
            return header;
        }
        return format!("{header}\n{}", msg.content);
    }

    if let Some(ref calls) = msg.tool_calls {
        if !calls.is_empty() {
            let calls_block = format_tool_calls(calls);
            if msg.content.is_empty() {
                return calls_block;
            }
            return format!("{}\n{calls_block}", msg.content);
        }
    }

    msg.content.clone()
}

/// Builds the combined extra system instruction from optional tools and structured output mode.
fn build_extra_system_instruction(
    tools: Option<&[ToolDefinition]>,
    structured: Option<&StructuredOutputMode>,
) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            parts.push(format_tools_prompt(tool_list));
        }
    }
    if let Some(mode) = structured {
        parts.push(format_structured_output_prompt(mode));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

/// Formats chat messages into a prompt string using the specified [`ChatTemplate`],
/// optionally injecting tool definitions and/or structured output instructions.
pub fn format_prompt(
    template: ChatTemplate,
    messages: &[ChatMessage],
    tools: Option<&[ToolDefinition]>,
    structured: Option<&StructuredOutputMode>,
) -> String {
    let extra_system = build_extra_system_instruction(tools, structured);
    match template {
        ChatTemplate::ChatMl => format_chatml(messages, extra_system.as_deref()),
        ChatTemplate::Llama3 => format_llama3(messages, extra_system.as_deref()),
        ChatTemplate::Mistral => format_mistral(messages, extra_system.as_deref()),
        ChatTemplate::Gemma => format_gemma(messages, extra_system.as_deref()),
    }
}

fn format_chatml(messages: &[ChatMessage], extra_system: Option<&str>) -> String {
    let mut prompt = String::new();
    let has_system = messages.iter().any(|m| m.role == "system");

    if !has_system {
        if let Some(extra) = extra_system {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(extra);
            prompt.push_str("<|im_end|>\n");
        }
    }

    for msg in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&render_message_content(msg));
        if msg.role == "system" {
            if let Some(extra) = extra_system {
                prompt.push_str("\n\n");
                prompt.push_str(extra);
            }
        }
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn format_llama3(messages: &[ChatMessage], extra_system: Option<&str>) -> String {
    let mut prompt = String::from("<|begin_of_text|>");
    let has_system = messages.iter().any(|m| m.role == "system");

    if !has_system {
        if let Some(extra) = extra_system {
            prompt.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            prompt.push_str(extra);
            prompt.push_str("<|eot_id|>");
        }
    }

    for msg in messages {
        prompt.push_str("<|start_header_id|>");
        prompt.push_str(&msg.role);
        prompt.push_str("<|end_header_id|>\n\n");
        prompt.push_str(&render_message_content(msg));
        if msg.role == "system" {
            if let Some(extra) = extra_system {
                prompt.push_str("\n\n");
                prompt.push_str(extra);
            }
        }
        prompt.push_str("<|eot_id|>");
    }
    prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    prompt
}

fn format_mistral(messages: &[ChatMessage], extra_system: Option<&str>) -> String {
    let mut prompt = String::new();
    let mut system_parts = Vec::new();
    let mut non_system = Vec::new();

    for msg in messages {
        if msg.role == "system" {
            system_parts.push(msg.content.clone());
        } else {
            non_system.push(msg);
        }
    }
    if let Some(extra) = extra_system {
        system_parts.push(extra.to_string());
    }

    let mut pending_system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    for msg in non_system {
        let content = render_message_content(msg);
        if msg.role == "assistant" {
            prompt.push_str(&content);
            prompt.push_str("</s>");
        } else {
            prompt.push_str("[INST] ");
            if let Some(sys) = pending_system.take() {
                prompt.push_str(&sys);
                prompt.push_str("\n\n");
            }
            prompt.push_str(&content);
            prompt.push_str(" [/INST]");
        }
    }

    if let Some(sys) = pending_system {
        prompt.push_str("[INST] ");
        prompt.push_str(&sys);
        prompt.push_str(" [/INST]");
    }

    prompt
}

fn format_gemma(messages: &[ChatMessage], extra_system: Option<&str>) -> String {
    let mut prompt = String::new();
    let mut system_parts = Vec::new();
    let mut non_system = Vec::new();

    for msg in messages {
        if msg.role == "system" {
            system_parts.push(msg.content.clone());
        } else {
            non_system.push(msg);
        }
    }
    if let Some(extra) = extra_system {
        system_parts.push(extra.to_string());
    }

    let mut pending_system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    for msg in non_system {
        let role = if msg.role == "assistant" {
            "model"
        } else {
            "user"
        };
        let content = render_message_content(msg);
        prompt.push_str("<start_of_turn>");
        prompt.push_str(role);
        prompt.push('\n');
        if role == "user" {
            if let Some(sys) = pending_system.take() {
                prompt.push_str(&sys);
                prompt.push_str("\n\n");
            }
        }
        prompt.push_str(&content);
        prompt.push_str("<end_of_turn>\n");
    }

    if let Some(sys) = pending_system {
        prompt.push_str("<start_of_turn>user\n");
        prompt.push_str(&sys);
        prompt.push_str("<end_of_turn>\n");
    }

    prompt.push_str("<start_of_turn>model\n");
    prompt
}

/// Formats a series of chat messages into a ChatML prompt template.
pub fn format_chatml_prompt(messages: &[ChatMessage]) -> String {
    format_prompt(ChatTemplate::ChatMl, messages, None, None)
}

/// Formats chat messages and injects structured output instructions into the system prompt.
pub fn format_chatml_prompt_with_structured(
    messages: &[ChatMessage],
    mode: &StructuredOutputMode,
) -> String {
    format_prompt(ChatTemplate::ChatMl, messages, None, Some(mode))
}

/// Formats chat messages and optionally injects tool definitions into the ChatML prompt.
pub fn format_chatml_prompt_with_tools(
    messages: &[ChatMessage],
    tools: Option<&[ToolDefinition]>,
) -> String {
    format_prompt(ChatTemplate::ChatMl, messages, tools, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_tools::{OpenAiFunctionCall, OpenAiToolCall};

    #[test]
    fn test_format_chatml_prompt() {
        let messages = vec![
            ChatMessage::new("system", "You are helpful."),
            ChatMessage::new("user", "Hello!"),
        ];

        let prompt = format_chatml_prompt(&messages);
        let expected = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(prompt, expected);
    }

    #[test]
    fn test_chat_template_detect() {
        assert_eq!(
            ChatTemplate::detect(Some("<|start_header_id|>user<|end_header_id|>"), "custom"),
            ChatTemplate::Llama3
        );
        assert_eq!(
            ChatTemplate::detect(Some("[INST] {{ message }} [/INST]"), "custom"),
            ChatTemplate::Mistral
        );
        assert_eq!(
            ChatTemplate::detect(Some("<start_of_turn>user\n"), "custom"),
            ChatTemplate::Gemma
        );
        assert_eq!(
            ChatTemplate::detect(Some("<|im_start|>user\n"), "llama-3-8b"),
            ChatTemplate::ChatMl
        );
        assert_eq!(
            ChatTemplate::detect(None, "Meta-Llama-3-8B-Instruct"),
            ChatTemplate::Llama3
        );
        assert_eq!(
            ChatTemplate::detect(None, "llama3-8b-q4.gguf"),
            ChatTemplate::Llama3
        );
        assert_eq!(
            ChatTemplate::detect(None, "Mistral-7B-Instruct"),
            ChatTemplate::Mistral
        );
        assert_eq!(
            ChatTemplate::detect(None, "Mixtral-8x7B"),
            ChatTemplate::Mistral
        );
        assert_eq!(
            ChatTemplate::detect(None, "gemma-2-2b-it"),
            ChatTemplate::Gemma
        );
        assert_eq!(
            ChatTemplate::detect(None, "qwen2.5-0.5b-q4"),
            ChatTemplate::ChatMl
        );
    }

    #[test]
    fn test_format_prompt_all_templates_with_tool_history() {
        let mut assistant_calls = ChatMessage::assistant("");
        assistant_calls.tool_calls = Some(vec![OpenAiToolCall {
            id: "call_1".to_string(),
            call_type: "function".to_string(),
            function: OpenAiFunctionCall {
                name: "get_weather".to_string(),
                arguments: r#"{"city":"Lisbon"}"#.to_string(),
            },
        }]);
        let mut tool_msg = ChatMessage::tool("call_1", r#"{"temp_c":22}"#);
        tool_msg.name = Some("get_weather".to_string());

        let messages = vec![
            ChatMessage::system("You are an assistant."),
            ChatMessage::user("Weather in Lisbon?"),
            assistant_calls,
            tool_msg,
        ];

        // ChatML
        let chatml = format_prompt(ChatTemplate::ChatMl, &messages, None, None);
        assert!(chatml.contains("<|im_start|>system\nYou are an assistant.<|im_end|>"));
        assert!(chatml.contains("<tool_call>\n{\"arguments\":{\"city\":\"Lisbon\"},\"name\":\"get_weather\"}\n</tool_call>"));
        assert!(chatml.contains("[Tool Result name=get_weather id=call_1]\n{\"temp_c\":22}"));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));

        // Llama 3
        let llama3 = format_prompt(ChatTemplate::Llama3, &messages, None, None);
        assert!(llama3.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>"));
        assert!(llama3.contains("<tool_call>"));
        assert!(llama3.contains("[Tool Result name=get_weather id=call_1]"));
        assert!(llama3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        // Mistral
        let mistral = format_prompt(ChatTemplate::Mistral, &messages, None, None);
        assert!(mistral.starts_with("[INST] You are an assistant.\n\nWeather in Lisbon? [/INST]"));
        assert!(mistral.contains("<tool_call>"));
        assert!(mistral.contains("</s>"));
        assert!(mistral.contains("[Tool Result name=get_weather id=call_1]"));

        // Gemma
        let gemma = format_prompt(ChatTemplate::Gemma, &messages, None, None);
        assert!(gemma.starts_with(
            "<start_of_turn>user\nYou are an assistant.\n\nWeather in Lisbon?<end_of_turn>\n"
        ));
        assert!(gemma.contains("<start_of_turn>model\n<tool_call>"));
        assert!(gemma.contains("[Tool Result name=get_weather id=call_1]"));
        assert!(gemma.ends_with("<start_of_turn>model\n"));
    }
}
