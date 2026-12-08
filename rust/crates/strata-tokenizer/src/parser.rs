//! Fault-tolerant streaming reasoning and tool-call parser supporting
//! QwenXml, BailingGlm, DeepSeekDsml, Gemma4, and GenericThink dialects.

use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::{ParsedDelta, ParserDialect, ToolCall, ToolCallFunction};

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Normal,
    InThinking {
        close_tag: &'static str,
    },
    InToolCall {
        open_tag: &'static str,
        close_tag: &'static str,
    },
}

#[derive(Debug, Clone, Copy)]
enum TriggerKind {
    OpenThink(&'static str),
    StrayClose,
    OpenTool {
        open_tag: &'static str,
        close_tag: &'static str,
    },
}

struct Trigger {
    pat: &'static str,
    kind: TriggerKind,
}

#[derive(Debug, Clone)]
pub struct ReasoningToolParser {
    dialect: ParserDialect,
    state: State,
    pending: String,
    call_counter: usize,
}

impl ReasoningToolParser {
    pub fn new(dialect: ParserDialect) -> Self {
        Self {
            dialect,
            state: State::Normal,
            pending: String::new(),
            call_counter: 0,
        }
    }

    /// Start the parser inside an implicit `<think>` block (e.g. when the chat template
    /// appends `<think>\n` to the generation prompt).
    pub fn with_initial_thinking(mut self, in_thinking: bool) -> Self {
        if in_thinking {
            self.state = State::InThinking {
                close_tag: if self.dialect == ParserDialect::Gemma4 {
                    "<channel|>"
                } else {
                    "</think>"
                },
            };
        }
        self
    }

    pub fn push(&mut self, text: &str) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if text.is_empty() {
            return delta;
        }
        self.pending.push_str(text);
        self.drain(&mut delta);
        delta
    }

    pub fn finish(&mut self) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        self.drain(&mut delta);

        let leftover = std::mem::take(&mut self.pending);
        let prev_state = std::mem::replace(&mut self.state, State::Normal);
        match prev_state {
            State::Normal => {
                if !leftover.is_empty() {
                    delta.content.push_str(&leftover);
                }
            }
            State::InThinking { .. } => {
                if !leftover.is_empty() {
                    delta.reasoning_content.push_str(&leftover);
                }
            }
            State::InToolCall { open_tag, .. } => {
                // Malformed or truncated partial tool call: gracefully emit as raw content.
                delta.content.push_str(open_tag);
                delta.content.push_str(&leftover);
            }
        }
        delta
    }

    fn normal_triggers(&self) -> Vec<Trigger> {
        let mut t = vec![
            Trigger {
                pat: "<think>",
                kind: TriggerKind::OpenThink("</think>"),
            },
            Trigger {
                pat: "<|channel>thought",
                kind: TriggerKind::OpenThink("<channel|>"),
            },
            Trigger {
                pat: "</think>",
                kind: TriggerKind::StrayClose,
            },
            Trigger {
                pat: "<channel|>",
                kind: TriggerKind::StrayClose,
            },
        ];

        match self.dialect {
            ParserDialect::QwenXml => {
                t.push(Trigger {
                    pat: "<tool_call>",
                    kind: TriggerKind::OpenTool {
                        open_tag: "<tool_call>",
                        close_tag: "</tool_call>",
                    },
                });
                // Stuttered/stray close tags outside a tool call.
                for stray in [
                    "</parameter>",
                    "</content>",
                    "</invoke>",
                    "</function>",
                    "</tool_call>",
                ] {
                    t.push(Trigger {
                        pat: stray,
                        kind: TriggerKind::StrayClose,
                    });
                }
            }
            ParserDialect::BailingGlm => {
                t.push(Trigger {
                    pat: "<tool_call>",
                    kind: TriggerKind::OpenTool {
                        open_tag: "<tool_call>",
                        close_tag: "</tool_call>",
                    },
                });
                t.push(Trigger {
                    pat: "</tool_call>",
                    kind: TriggerKind::StrayClose,
                });
            }
            ParserDialect::DeepSeekDsml => {
                t.push(Trigger {
                    pat: "<｜DSML｜invoke",
                    kind: TriggerKind::OpenTool {
                        open_tag: "<｜DSML｜invoke",
                        close_tag: "</｜DSML｜invoke>",
                    },
                });
                t.push(Trigger {
                    pat: "<|DSML|invoke",
                    kind: TriggerKind::OpenTool {
                        open_tag: "<|DSML|invoke",
                        close_tag: "</|DSML|invoke>",
                    },
                });
                for wrapper in [
                    "<｜DSML｜function_calls>",
                    "</｜DSML｜function_calls>",
                    "<|DSML|function_calls>",
                    "</|DSML|function_calls>",
                ] {
                    t.push(Trigger {
                        pat: wrapper,
                        kind: TriggerKind::StrayClose,
                    });
                }
            }
            ParserDialect::Gemma4 => {
                t.push(Trigger {
                    pat: "<|tool_call>",
                    kind: TriggerKind::OpenTool {
                        open_tag: "<|tool_call>",
                        close_tag: "<tool_call|>",
                    },
                });
            }
            ParserDialect::GenericThink => {}
        }
        t
    }

    fn drain(&mut self, delta: &mut ParsedDelta) {
        loop {
            match self.state.clone() {
                State::Normal => {
                    let triggers = self.normal_triggers();
                    let mut earliest: Option<(usize, usize)> = None; // (byte_pos, trigger_idx)
                    for (idx, trig) in triggers.iter().enumerate() {
                        if let Some(pos) = self.pending.find(trig.pat) {
                            match earliest {
                                None => earliest = Some((pos, idx)),
                                Some((best_pos, best_idx)) => {
                                    if pos < best_pos
                                        || (pos == best_pos
                                            && trig.pat.len() > triggers[best_idx].pat.len())
                                    {
                                        earliest = Some((pos, idx));
                                    }
                                }
                            }
                        }
                    }

                    if let Some((pos, idx)) = earliest {
                        if pos > 0 {
                            delta.content.push_str(&self.pending[..pos]);
                        }
                        let pat_len = triggers[idx].pat.len();
                        let kind = triggers[idx].kind;
                        self.pending.drain(..pos + pat_len);

                        match kind {
                            TriggerKind::OpenThink(close_tag) => {
                                self.state = State::InThinking { close_tag };
                            }
                            TriggerKind::StrayClose => {
                                // Drop stray/stuttered close tag cleanly.
                            }
                            TriggerKind::OpenTool {
                                open_tag,
                                close_tag,
                            } => {
                                self.state = State::InToolCall {
                                    open_tag,
                                    close_tag,
                                };
                            }
                        }
                        continue;
                    }

                    // No complete trigger; emit everything except the longest suffix that
                    // could be a proper prefix of any trigger.
                    let pats: Vec<&str> = triggers.iter().map(|t| t.pat).collect();
                    let hold = longest_prefix_suffix(&self.pending, &pats);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        delta.content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }

                State::InThinking { close_tag } => {
                    if let Some(pos) = self.pending.find(close_tag) {
                        if pos > 0 {
                            delta.reasoning_content.push_str(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + close_tag.len());
                        self.state = State::Normal;
                        continue;
                    }

                    let hold = longest_prefix_suffix(&self.pending, &[close_tag]);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        delta.reasoning_content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }

                State::InToolCall {
                    open_tag,
                    close_tag,
                } => {
                    if let Some(pos) = self.pending.find(close_tag) {
                        let body = self.pending[..pos].to_string();
                        self.pending.drain(..pos + close_tag.len());
                        self.state = State::Normal;

                        if let Some((name, args_json)) = self.parse_tool_body(&body) {
                            let id = format!("call_{}", self.call_counter);
                            self.call_counter += 1;
                            delta.tool_calls.push(ToolCall {
                                id,
                                kind: "function".to_string(),
                                function: ToolCallFunction {
                                    name,
                                    arguments: args_json,
                                },
                            });
                        } else {
                            // Unparseable tool call body -> graceful fallback to raw content.
                            delta.content.push_str(open_tag);
                            delta.content.push_str(&body);
                            delta.content.push_str(close_tag);
                        }
                        continue;
                    }
                    // Wait for closing tag or finish().
                    break;
                }
            }
        }
    }

    fn parse_tool_body(&self, body: &str) -> Option<(String, String)> {
        match self.dialect {
            ParserDialect::QwenXml => parse_qwen_xml(body),
            ParserDialect::BailingGlm => parse_bailing_glm(body),
            ParserDialect::DeepSeekDsml => parse_deepseek_dsml(body),
            ParserDialect::Gemma4 => parse_gemma4(body),
            ParserDialect::GenericThink => None,
        }
    }
}

/// Returns the byte length of the longest suffix of `haystack` that is a proper prefix
/// of at least one pattern in `patterns`.
fn longest_prefix_suffix(haystack: &str, patterns: &[&str]) -> usize {
    let mut best = 0usize;
    let h_bytes = haystack.as_bytes();
    for &pat in patterns {
        let p_bytes = pat.as_bytes();
        let max_len = h_bytes.len().min(p_bytes.len().saturating_sub(1));
        for len in (best + 1..=max_len).rev() {
            if h_bytes[h_bytes.len() - len..] == p_bytes[..len] {
                best = len;
                break;
            }
        }
    }
    best
}

/// Strip at most one leading `\r\n`/`\n` and one trailing `\r\n`/`\n`.
fn trim_single_boundary_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

/// Convert a raw parameter value string into a JSON value: parses structured JSON
/// objects/arrays/booleans/null/numbers when appropriate, otherwise keeps as String.
fn coerce_param_value(raw: &str) -> JsonValue {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return JsonValue::String(raw.to_string());
    }
    if matches!(trimmed, "true" | "false" | "null")
        || (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        if let Ok(v) = serde_json::from_str::<JsonValue>(trimmed) {
            return v;
        }
    }
    // Parse plain JSON numbers (avoid leading-zero strings like "01234").
    let first = trimmed.as_bytes()[0];
    if first == b'-' || first.is_ascii_digit() {
        if let Ok(v) = serde_json::from_str::<JsonValue>(trimmed) {
            if v.is_number() {
                return v;
            }
        }
    }
    JsonValue::String(raw.to_string())
}

/// Parse `<function=NAME><parameter=K>V</parameter>...</function>` (tolerates
/// out-of-order params, blank lines, and stuttered/stray close tags).
fn parse_qwen_xml(body: &str) -> Option<(String, String)> {
    let fn_start = body.find("<function=")?;
    let after_eq = &body[fn_start + "<function=".len()..];
    let fn_gt = after_eq.find('>')?;
    let name = after_eq[..fn_gt].trim();
    if name.is_empty() {
        return None;
    }

    let inner_all = &after_eq[fn_gt + 1..];
    let inner = match inner_all.find("</function>") {
        Some(end) => &inner_all[..end],
        None => inner_all,
    };

    let mut args = JsonMap::new();
    let mut rest = inner;

    while let Some(p_start) = rest.find("<parameter=") {
        let after_peq = &rest[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_peq.find('>') else {
            break;
        };
        let key = after_peq[..p_gt].trim().to_string();
        let val_region = &after_peq[p_gt + 1..];

        // Value ends at `</parameter>`, or (if missing) at the next `<parameter=`.
        let (val_raw, consumed) = match val_region.find("</parameter>") {
            Some(end) => (&val_region[..end], end + "</parameter>".len()),
            None => match val_region.find("<parameter=") {
                Some(next_p) => (&val_region[..next_p], next_p),
                None => (val_region, val_region.len()),
            },
        };

        let val_clean = trim_single_boundary_newlines(val_raw);
        if !key.is_empty() {
            args.insert(key, coerce_param_value(val_clean));
        }

        rest = &val_region[consumed..];
        // Skip any stuttered/stray close tags between parameters.
        loop {
            let trimmed = rest.trim_start();
            let mut stripped = false;
            for stray in ["</parameter>", "</content>", "</invoke>", "</function>"] {
                if let Some(after) = trimmed.strip_prefix(stray) {
                    rest = after;
                    stripped = true;
                    break;
                }
            }
            if !stripped {
                break;
            }
        }
    }

    let args_json = serde_json::to_string(&JsonValue::Object(args)).ok()?;
    Some((name.to_string(), args_json))
}

/// Parse `NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`
fn parse_bailing_glm(body: &str) -> Option<(String, String)> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    let (name_raw, mut rest) = match trimmed.find("<arg_key>") {
        Some(pos) => (&trimmed[..pos], &trimmed[pos..]),
        None => (trimmed, ""),
    };
    let name = name_raw.trim();
    if name.is_empty() {
        return None;
    }

    let mut args = JsonMap::new();
    while let Some(k_start) = rest.find("<arg_key>") {
        let after_k = &rest[k_start + "<arg_key>".len()..];
        let Some(k_end) = after_k.find("</arg_key>") else {
            break;
        };
        let key = after_k[..k_end].trim().to_string();
        let after_k_close = &after_k[k_end + "</arg_key>".len()..];

        let Some(v_start) = after_k_close.find("<arg_value>") else {
            break;
        };
        let after_v = &after_k_close[v_start + "<arg_value>".len()..];
        let (val_raw, consumed) = match after_v.find("</arg_value>") {
            Some(v_end) => (&after_v[..v_end], v_end + "</arg_value>".len()),
            None => (after_v, after_v.len()),
        };

        if !key.is_empty() {
            args.insert(key, coerce_param_value(val_raw));
        }
        rest = &after_v[consumed..];
    }

    let args_json = serde_json::to_string(&JsonValue::Object(args)).ok()?;
    Some((name.to_string(), args_json))
}

/// Extract an XML-like attribute `attr="value"` from a tag header slice.
fn extract_attr<'a>(header: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = header.find(&needle)? + needle.len();
    let rest = &header[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Parse ` name="NAME"><｜DSML｜parameter name="K" ...>V</｜DSML｜parameter>`
fn parse_deepseek_dsml(body: &str) -> Option<(String, String)> {
    let gt = body.find('>')?;
    let header = &body[..gt];
    let name = extract_attr(header, "name")?.trim();
    if name.is_empty() {
        return None;
    }

    let mut args = JsonMap::new();
    let mut rest = &body[gt + 1..];

    loop {
        let next_full = rest.find("<｜DSML｜parameter");
        let next_ascii = rest.find("<|DSML|parameter");
        let (p_start, p_open_len, p_close_tag) = match (next_full, next_ascii) {
            (Some(a), Some(b)) if a <= b => (a, "<｜DSML｜parameter".len(), "</｜DSML｜parameter>"),
            (Some(_), Some(b)) => (b, "<|DSML|parameter".len(), "</|DSML|parameter>"),
            (Some(a), None) => (a, "<｜DSML｜parameter".len(), "</｜DSML｜parameter>"),
            (None, Some(b)) => (b, "<|DSML|parameter".len(), "</|DSML|parameter>"),
            (None, None) => break,
        };

        let after_open = &rest[p_start + p_open_len..];
        let Some(p_gt) = after_open.find('>') else {
            break;
        };
        let p_header = &after_open[..p_gt];
        let Some(key) = extract_attr(p_header, "name") else {
            rest = &after_open[p_gt + 1..];
            continue;
        };
        let is_string_attr = extract_attr(p_header, "string");

        let val_region = &after_open[p_gt + 1..];
        let (val_raw, consumed) = match val_region.find(p_close_tag) {
            Some(end) => (&val_region[..end], end + p_close_tag.len()),
            None => (val_region, val_region.len()),
        };

        let val = match is_string_attr {
            Some("true") => JsonValue::String(val_raw.to_string()),
            Some("false") => serde_json::from_str::<JsonValue>(val_raw.trim())
                .unwrap_or_else(|_| JsonValue::String(val_raw.to_string())),
            _ => coerce_param_value(val_raw),
        };
        args.insert(key.to_string(), val);
        rest = &val_region[consumed..];
    }

    let args_json = serde_json::to_string(&JsonValue::Object(args)).ok()?;
    Some((name.to_string(), args_json))
}

/// Parse `call:NAME{k:v,...}` (Gemma 4 tool call format).
fn parse_gemma4(body: &str) -> Option<(String, String)> {
    let trimmed = body.trim();
    let rest = trimmed.strip_prefix("call:").unwrap_or(trimmed).trim();
    let brace = rest.find('{')?;
    let name = rest[..brace].trim();
    if name.is_empty() {
        return None;
    }
    let obj_src = rest[brace..].trim();
    let mut p = Gemma4Parser::new(obj_src);
    let val = p.parse_object()?;
    let args_json = serde_json::to_string(&val).ok()?;
    Some((name.to_string(), args_json))
}

struct Gemma4Parser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Gemma4Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.rest().chars().next() {
            if c.is_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_object(&mut self) -> Option<JsonValue> {
        self.skip_ws();
        if !self.rest().starts_with('{') {
            return None;
        }
        self.pos += 1;
        let mut map = JsonMap::new();
        loop {
            self.skip_ws();
            if self.rest().starts_with('}') {
                self.pos += 1;
                return Some(JsonValue::Object(map));
            }
            let key = self.parse_key()?;
            self.skip_ws();
            if !self.rest().starts_with(':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
            } else if self.rest().starts_with('}') {
                self.pos += 1;
                return Some(JsonValue::Object(map));
            } else {
                return None;
            }
        }
    }

    fn parse_key(&mut self) -> Option<String> {
        self.skip_ws();
        if self.rest().starts_with('"') {
            return self.parse_json_string();
        }
        if self.rest().starts_with("<|\"|>") {
            return self.parse_gemma_string();
        }
        let start = self.pos;
        while let Some(c) = self.rest().chars().next() {
            if c == ':' || c.is_whitespace() || c == '}' || c == ',' {
                break;
            }
            self.pos += c.len_utf8();
        }
        if self.pos == start {
            None
        } else {
            Some(self.src[start..self.pos].to_string())
        }
    }

    fn parse_value(&mut self) -> Option<JsonValue> {
        self.skip_ws();
        let r = self.rest();
        if r.starts_with('{') {
            return self.parse_object();
        }
        if r.starts_with('[') {
            return self.parse_array();
        }
        if r.starts_with("<|\"|>") {
            return self.parse_gemma_string().map(JsonValue::String);
        }
        if r.starts_with('"') {
            return self.parse_json_string().map(JsonValue::String);
        }
        // Primitive token up to `,`, `}`, `]`, or whitespace.
        let start = self.pos;
        while let Some(c) = self.rest().chars().next() {
            if c == ',' || c == '}' || c == ']' || c.is_whitespace() {
                break;
            }
            self.pos += c.len_utf8();
        }
        if self.pos == start {
            return None;
        }
        let tok = &self.src[start..self.pos];
        match tok {
            "true" => Some(JsonValue::Bool(true)),
            "false" => Some(JsonValue::Bool(false)),
            "null" => Some(JsonValue::Null),
            _ => serde_json::from_str::<JsonValue>(tok)
                .ok()
                .or_else(|| Some(JsonValue::String(tok.to_string()))),
        }
    }

    fn parse_array(&mut self) -> Option<JsonValue> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            if self.rest().starts_with(']') {
                self.pos += 1;
                return Some(JsonValue::Array(arr));
            }
            arr.push(self.parse_value()?);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
            } else if self.rest().starts_with(']') {
                self.pos += 1;
                return Some(JsonValue::Array(arr));
            } else {
                return None;
            }
        }
    }

    fn parse_gemma_string(&mut self) -> Option<String> {
        const DELIM: &str = "<|\"|>";
        if !self.rest().starts_with(DELIM) {
            return None;
        }
        self.pos += DELIM.len();
        let end = self.rest().find(DELIM)?;
        let s = self.rest()[..end].to_string();
        self.pos += end + DELIM.len();
        Some(s)
    }

    fn parse_json_string(&mut self) -> Option<String> {
        let r = self.rest();
        if !r.starts_with('"') {
            return None;
        }
        let bytes = r.as_bytes();
        let mut i = 1;
        let mut escaped = false;
        while i < bytes.len() {
            let b = bytes[i];
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                let raw = &r[..=i];
                self.pos += i + 1;
                return serde_json::from_str::<String>(raw).ok();
            }
            i += 1;
        }
        None
    }
}
