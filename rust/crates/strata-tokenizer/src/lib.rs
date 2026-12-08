//! Native GGUF tokenizer, Jinja2 chat templates, and fault-tolerant streaming
//! reasoning / tool-call parsers for InsanelyBiasedStrata.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strata_gguf::GgufFile;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] strata_gguf::GgufError),
    #[error("missing tokenizer metadata: {0}")]
    MissingMetadata(String),
    #[error("unsupported tokenizer model: {0}")]
    UnsupportedModel(String),
    #[error("template error: {0}")]
    Template(String),
    #[error("regex error: {0}")]
    Regex(String),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDef {
    #[serde(rename = "type", default = "default_tool_type")]
    pub kind: String,
    pub function: Value,
}

fn default_tool_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParserDialect {
    QwenXml,
    BailingGlm,
    DeepSeekDsml,
    Gemma4,
    GenericThink,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedDelta {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ParsedDelta {
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning_content.is_empty() && self.tool_calls.is_empty()
    }
}

/// Phase 0 contract stub — full BPE/SPM implementation lands in `rust/tokenizer-parsers`.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: Vec<String>,
    eos_ids: Vec<i32>,
    bos_id: Option<i32>,
    chat_template: Option<String>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let vocab = gguf
            .get_string_array("tokenizer.ggml.tokens")
            .unwrap_or_default();
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").map(|v| v as i32);
        let eot_id = gguf.get_u32("tokenizer.ggml.eot_token_id").map(|v| v as i32);
        let mut eos_ids = Vec::new();
        if let Some(id) = eos_id {
            eos_ids.push(id);
        }
        if let Some(id) = eot_id {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id").map(|v| v as i32);
        let chat_template = gguf
            .get_string("tokenizer.chat_template")
            .map(|s| s.to_string());
        Ok(Self {
            vocab,
            eos_ids,
            bos_id,
            chat_template,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn bos_token_id(&self) -> Option<i32> {
        self.bos_id
    }

    pub fn eos_tokens(&self) -> &[i32] {
        &self.eos_ids
    }

    pub fn is_eos(&self, id: i32) -> bool {
        self.eos_ids.contains(&id)
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    pub fn find_token(&self, piece: &str) -> Option<i32> {
        self.vocab
            .iter()
            .position(|t| t == piece)
            .map(|i| i as i32)
    }

    pub fn token_to_piece(&self, id: i32, _special: bool) -> Vec<u8> {
        self.vocab
            .get(id as usize)
            .map(|s| s.as_bytes().to_vec())
            .unwrap_or_default()
    }

    pub fn encode(&self, text: &str, _add_special: bool, _parse_special: bool) -> Vec<i32> {
        text.bytes().map(|b| b as i32).collect()
    }

    pub fn decode(&self, ids: &[i32], special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.token_to_piece(id, special));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Phase 0 contract stub — full minijinja implementation lands in `rust/tokenizer-parsers`.
#[derive(Debug, Clone)]
pub struct ChatTemplateEngine {
    template: String,
}

impl ChatTemplateEngine {
    pub fn new(template: impl Into<String>) -> Result<Self> {
        Ok(Self {
            template: template.into(),
        })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDef]>,
        add_generation_prompt: bool,
        extra_kwargs: Option<&Value>,
    ) -> Result<String> {
        let _ = (&self.template, tools, extra_kwargs);
        let mut out = String::new();
        for m in messages {
            out.push_str(&m.role);
            out.push_str(": ");
            if let Some(s) = m.content.as_str() {
                out.push_str(s);
            }
            out.push('\n');
        }
        if add_generation_prompt {
            out.push_str("assistant: ");
        }
        Ok(out)
    }

    pub fn detect_dialect(&self, arch: Option<&str>) -> ParserDialect {
        let _ = arch;
        ParserDialect::GenericThink
    }

    pub fn turn_at_prefix(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDef]>,
        extra_kwargs: Option<&Value>,
    ) -> Option<String> {
        let _ = (messages, tools, extra_kwargs);
        None
    }
}

/// Phase 0 contract stub — full streaming parser lands in `rust/tokenizer-parsers`.
#[derive(Debug, Clone)]
pub struct ReasoningToolParser {
    _dialect: ParserDialect,
}

impl ReasoningToolParser {
    pub fn new(dialect: ParserDialect) -> Self {
        Self { _dialect: dialect }
    }

    pub fn push(&mut self, text: &str) -> ParsedDelta {
        ParsedDelta {
            content: text.to_string(),
            ..Default::default()
        }
    }

    pub fn finish(&mut self) -> ParsedDelta {
        ParsedDelta::default()
    }
}
