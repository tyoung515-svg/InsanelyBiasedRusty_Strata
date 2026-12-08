//! Native GGUF tokenizer, Jinja2 chat templates, and fault-tolerant streaming
//! reasoning / tool-call parsers for InsanelyBiasedStrata.

pub mod parser;
pub mod template;
pub mod tokenizer;

pub use parser::ReasoningToolParser;
pub use template::ChatTemplateEngine;
pub use tokenizer::Tokenizer;

use serde::{Deserialize, Serialize};
use serde_json::Value;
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use strata_gguf::GgufFile;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn llama_models_dir() -> PathBuf {
        let local = repo_root().join("third_party/llama.cpp/models");
        if local.exists() {
            return local;
        }
        // Git worktree fallback when submodules live in the main repo root.
        repo_root()
            .parent()
            .unwrap()
            .join("third_party/llama.cpp/models")
    }

    /// Parse llama.cpp's `ggml-vocab-*.gguf.inp` / `.out` test corpus.
    fn load_vocab_corpus(stem: &str) -> (PathBuf, Vec<String>, Vec<Vec<i32>>) {
        let dir = llama_models_dir();
        let gguf_path = dir.join(format!("{stem}.gguf"));
        let inp_path = dir.join(format!("{stem}.gguf.inp"));
        let out_path = dir.join(format!("{stem}.gguf.out"));

        let inp_raw = std::fs::read_to_string(&inp_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", inp_path.display()));
        // Normalize CRLF -> LF in case git checked out with CRLF on Windows.
        let inp_norm = inp_raw.replace("\r\n", "\n");
        let mut inputs: Vec<String> = inp_norm
            .split("\n__ggml_vocab_test__\n")
            .map(|s| s.to_string())
            .collect();
        // Trailing delimiter produces an empty tail entry after the final `\n__ggml_vocab_test__\n` or `\n__ggml_vocab_test__`.
        if let Some(last) = inputs.last_mut() {
            if let Some(stripped) = last.strip_suffix("\n__ggml_vocab_test__") {
                *last = stripped.to_string();
            } else if last == "__ggml_vocab_test__" || last.is_empty() {
                inputs.pop();
            }
        }

        let out_raw = std::fs::read_to_string(&out_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", out_path.display()));
        let expected: Vec<Vec<i32>> = out_raw
            .lines()
            .map(|line| {
                line.split_whitespace()
                    .map(|tok| tok.parse::<i32>().unwrap())
                    .collect()
            })
            .collect();

        assert_eq!(
            inputs.len(),
            expected.len(),
            "corpus length mismatch for {stem}: {} inputs vs {} outputs",
            inputs.len(),
            expected.len()
        );
        (gguf_path, inputs, expected)
    }

    #[test]
    fn qwen35_vocab_parity() {
        let (gguf_path, inputs, expected) = load_vocab_corpus("ggml-vocab-qwen35");
        let gguf = GgufFile::open(&gguf_path).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();

        assert_eq!(
            tok.encode("Hello, world!", false, true),
            vec![9707, 11, 1879, 0]
        );
        assert_eq!(tok.decode(&[9707, 11, 1879, 0], false), "Hello, world!");

        for (i, (inp, exp)) in inputs.iter().zip(expected.iter()).enumerate() {
            let got = tok.encode(inp, false, true);
            assert_eq!(
                &got, exp,
                "qwen35 case #{i} mismatch for input {:?}",
                inp
            );
            // Round-trip decode check.
            let decoded = tok.decode(&got, false);
            assert_eq!(decoded, *inp, "qwen35 decode roundtrip mismatch on case #{i}");
        }
    }

    #[test]
    fn qwen2_vocab_parity() {
        let (gguf_path, inputs, expected) = load_vocab_corpus("ggml-vocab-qwen2");
        let gguf = GgufFile::open(&gguf_path).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();

        assert_eq!(
            tok.encode("Hello, world!", false, true),
            vec![9707, 11, 1879, 0]
        );

        for (i, (inp, exp)) in inputs.iter().zip(expected.iter()).enumerate() {
            let got = tok.encode(inp, false, true);
            assert_eq!(
                &got, exp,
                "qwen2 case #{i} mismatch for input {:?}",
                inp
            );
        }

        // Special token splitting check.
        if let Some(im_start) = tok.find_token("<|im_start|>") {
            let ids = tok.encode("<|im_start|>user\nHi", false, true);
            assert_eq!(ids[0], im_start);
            assert!(!tok.decode(&ids, false).contains("<|im_start|>"));
            assert!(tok.decode(&ids, true).starts_with("<|im_start|>"));
        }
    }

    #[test]
    fn spm_llama_vocab_parity() {
        let (gguf_path, inputs, expected) = load_vocab_corpus("ggml-vocab-llama-spm");
        let gguf = GgufFile::open(&gguf_path).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();

        for (i, (inp, exp)) in inputs.iter().zip(expected.iter()).enumerate() {
            let got = tok.encode(inp, false, true);
            assert_eq!(
                &got, exp,
                "llama-spm case #{i} mismatch for input {:?}",
                inp
            );
        }
    }

    #[test]
    fn template_bailing_v3_renders_multiturn_tools_and_thinking() {
        let tmpl_path = repo_root().join("tools/bailing_v3.jinja");
        let tmpl_src = std::fs::read_to_string(&tmpl_path).unwrap();
        let engine = ChatTemplateEngine::new(&tmpl_src).unwrap();
        assert_eq!(engine.detect_dialect(Some("bailingmoe3")), ParserDialect::BailingGlm);

        let tools = vec![ToolDef {
            kind: "function".into(),
            function: json!({
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }),
        }];

        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: json!("You are helpful."),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: json!("What is the weather in Tokyo?"),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: json!(""),
                reasoning_content: None, // omitted reasoning_content
                tool_calls: Some(vec![ToolCall {
                    id: "call_0".into(),
                    kind: "function".into(),
                    function: ToolCallFunction {
                        name: "get_weather".into(),
                        arguments: r#"{"city":"Tokyo","unit":"celsius"}"#.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: json!(r#"{"temp": 22}"#),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_0".into()),
                name: Some("get_weather".into()),
            },
        ];

        // enable_thinking = true
        let extra_on = json!({ "enable_thinking": true });
        let out_on = engine
            .render(&messages, Some(&tools), true, Some(&extra_on))
            .unwrap();
        assert!(out_on.contains("<role>SYSTEM</role>You are helpful."));
        assert!(out_on.contains("detailed thinking on<|role_end|>"));
        assert!(out_on.contains("<tool_call>get_weather"));
        assert!(out_on.contains("<arg_key>city</arg_key>"));
        assert!(out_on.contains("<arg_value>Tokyo</arg_value>"));
        assert!(out_on.contains("<role>OBSERVATION</role>"));
        assert!(out_on.ends_with("<role>ASSISTANT</role>\n<think>"));

        // enable_thinking = false
        let extra_off = json!({ "enable_thinking": false });
        let out_off = engine
            .render(&messages, Some(&tools), true, Some(&extra_off))
            .unwrap();
        assert!(out_off.contains("detailed thinking off<|role_end|>"));
        assert!(out_off.ends_with("<role>ASSISTANT</role>\n<think></think>"));

        // turn_at_prefix must be a strict prefix of the rendered prompt.
        let prefix = engine
            .turn_at_prefix(&messages, Some(&tools), Some(&extra_on))
            .unwrap();
        assert!(out_on.starts_with(&prefix));
        assert!(prefix.ends_with("<|role_end|>"));
    }

    #[test]
    fn template_qwen3_renders_tools_and_thinking() {
        let tmpl_path = repo_root().join("frontend/tests/data/qwen3-chat-template.jinja");
        let tmpl_src = std::fs::read_to_string(&tmpl_path).unwrap();
        let engine = ChatTemplateEngine::new(&tmpl_src).unwrap();
        assert_eq!(engine.detect_dialect(Some("qwen3")), ParserDialect::QwenXml);

        let tools = vec![ToolDef {
            kind: "function".into(),
            function: json!({
                "name": "search",
                "description": "Search docs",
                "parameters": { "type": "object", "properties": { "q": { "type": "string" } } }
            }),
        }];

        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: json!("Be concise."),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: json!("Find Rust docs"),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: json!(""),
                reasoning_content: Some("Need to call search.".into()),
                tool_calls: Some(vec![ToolCall {
                    id: "call_0".into(),
                    kind: "function".into(),
                    function: ToolCallFunction {
                        name: "search".into(),
                        arguments: r#"{"q":"rust"}"#.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: json!("Found 3 results"),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_0".into()),
                name: Some("search".into()),
            },
        ];

        let out = engine.render(&messages, Some(&tools), true, None).unwrap();
        assert!(out.contains("<|im_start|>system\n"));
        assert!(out.contains("<function=search>"));
        assert!(out.contains("<parameter=q>\nrust\n</parameter>"));
        assert!(out.contains("<tool_response>\nFound 3 results\n</tool_response>"));
        assert!(out.ends_with("<|im_start|>assistant\n<think>\n"));

        let extra_off = json!({ "enable_thinking": false });
        let out_off = engine
            .render(&messages, Some(&tools), true, Some(&extra_off))
            .unwrap();
        assert!(out_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    fn feed_char_by_char(parser: &mut ReasoningToolParser, input: &str) -> ParsedDelta {
        let mut acc = ParsedDelta::default();
        for ch in input.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let d = parser.push(s);
            acc.content.push_str(&d.content);
            acc.reasoning_content.push_str(&d.reasoning_content);
            acc.tool_calls.extend(d.tool_calls);
        }
        let fin = parser.finish();
        acc.content.push_str(&fin.content);
        acc.reasoning_content.push_str(&fin.reasoning_content);
        acc.tool_calls.extend(fin.tool_calls);
        acc
    }

    #[test]
    fn parser_streaming_qwen_xml_and_stuttered_tags() {
        let input = concat!(
            "<think>Planning the call</think>",
            "Sure!\n",
            "<tool_call>\n",
            "<function=write_file>\n",
            "<parameter=content>\nhello world\n</parameter>\n",
            "</parameter></content></invoke>\n",
            "<parameter=path>\n/tmp/a.txt\n</parameter>\n",
            "\n\n",
            "</function>\n\n",
            "</tool_call>",
            "</parameter></content></invoke>",
            "Done."
        );

        let mut p = ReasoningToolParser::new(ParserDialect::QwenXml);
        let res = feed_char_by_char(&mut p, input);
        assert_eq!(res.reasoning_content, "Planning the call");
        assert_eq!(res.content, "Sure!\nDone.");
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].function.name, "write_file");
        let args: Value = serde_json::from_str(&res.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["path"], "/tmp/a.txt");
        assert_eq!(args["content"], "hello world");
    }

    #[test]
    fn parser_streaming_bailing_glm() {
        let input = concat!(
            "Checking weather...</think>",
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n",
            "<arg_value>Tokyo</arg_value>\n",
            "<arg_key>days</arg_key>\n",
            "<arg_value>3</arg_value>\n",
            "</tool_call>"
        );

        let mut p = ReasoningToolParser::new(ParserDialect::BailingGlm).with_initial_thinking(true);
        let res = feed_char_by_char(&mut p, input);
        assert_eq!(res.reasoning_content, "Checking weather...");
        assert_eq!(res.content, "");
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&res.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["days"], 3);
    }

    #[test]
    fn parser_streaming_deepseek_dsml() {
        let input = concat!(
            "<think>Need lookup</think>",
            "<｜DSML｜function_calls>",
            "<｜DSML｜invoke name=\"lookup\">",
            "<｜DSML｜parameter name=\"id\" string=\"false\">42</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"label\" string=\"true\">007</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜function_calls>"
        );

        let mut p = ReasoningToolParser::new(ParserDialect::DeepSeekDsml);
        let res = feed_char_by_char(&mut p, input);
        assert_eq!(res.reasoning_content, "Need lookup");
        assert_eq!(res.content, "");
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].function.name, "lookup");
        let args: Value = serde_json::from_str(&res.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["id"], 42);
        assert_eq!(args["label"], "007");
    }

    #[test]
    fn parser_streaming_gemma4() {
        let input = concat!(
            "<|channel>thought\nLet me call the tool.<channel|>",
            "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>,days:5,units:\"metric\"}<tool_call|>",
            "Waiting for result."
        );

        let mut p = ReasoningToolParser::new(ParserDialect::Gemma4);
        let res = feed_char_by_char(&mut p, input);
        assert_eq!(res.reasoning_content, "\nLet me call the tool.");
        assert_eq!(res.content, "Waiting for result.");
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&res.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["days"], 5);
        assert_eq!(args["units"], "metric");
    }

    #[test]
    fn parser_malformed_truncated_tool_call_falls_back_to_content() {
        let truncated = "Before <tool_call><function=broken><parameter=x>partial";
        let mut p = ReasoningToolParser::new(ParserDialect::QwenXml);
        let res = feed_char_by_char(&mut p, truncated);
        assert!(res.tool_calls.is_empty());
        assert_eq!(res.content, truncated);
    }

    #[test]
    fn template_strftime_now_and_tojson_kwargs() {
        let tmpl = r#"Date={{ strftime_now('%Y-%m-%d') }}|ASCII={{ obj | tojson(ensure_ascii=True) }}|UTF8={{ obj | tojson(ensure_ascii=False) }}"#;
        let engine = ChatTemplateEngine::new(tmpl).unwrap();
        let extra = json!({ "obj": { "city": "東京" } });
        let out = engine.render(&[], None, false, Some(&extra)).unwrap();
        assert!(out.contains(r#"ASCII={"city":"\u6771\u4eac"}"#), "got: {out}");
        assert!(out.contains(r#"UTF8={"city":"東京"}"#), "got: {out}");
        assert!(out.starts_with("Date=20"), "got: {out}");
    }

    #[test]
    fn spm_gemma4_and_bpe_llama3_smoke() {
        let dir = llama_models_dir();
        let gemma_path = dir.join("ggml-vocab-gemma-4.gguf");
        if gemma_path.exists() {
            let gguf = GgufFile::open(&gemma_path).unwrap();
            let tok = Tokenizer::from_gguf(&gguf).unwrap();
            let ids = tok.encode("Hello, world!", false, true);
            assert!(!ids.is_empty());
            assert_eq!(tok.decode(&ids, false), "Hello, world!");
        }
        let llama_bpe_path = dir.join("ggml-vocab-llama-bpe.gguf");
        if llama_bpe_path.exists() {
            let (_, inputs, expected) = load_vocab_corpus("ggml-vocab-llama-bpe");
            let gguf = GgufFile::open(&llama_bpe_path).unwrap();
            let tok = Tokenizer::from_gguf(&gguf).unwrap();
            for (i, (inp, exp)) in inputs.iter().zip(expected.iter()).enumerate() {
                let got = tok.encode(inp, false, true);
                assert_eq!(&got, exp, "llama-bpe case #{i} mismatch for {:?}", inp);
            }
        }
    }
}
