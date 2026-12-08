//! Jinja2 chat template engine built on `minijinja` + `minijinja-contrib::pycompat`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use minijinja::value::{Enumerator, Kwargs, Object, Value as MjValue};
use minijinja::{Environment, Error as MjError, ErrorKind, State};
use regex::Regex;
use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::{ChatMessage, ParserDialect, Result, TokenizerError, ToolDef};

/// Mutable Jinja2 `namespace(**kwargs)` object.
#[derive(Debug, Default)]
struct Namespace {
    fields: Mutex<BTreeMap<String, MjValue>>,
}

impl Object for Namespace {
    fn get_value(self: &Arc<Self>, key: &MjValue) -> Option<MjValue> {
        let k = key.as_str()?;
        self.fields.lock().ok()?.get(k).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let keys: Vec<MjValue> = self
            .fields
            .lock()
            .map(|m| m.keys().cloned().map(MjValue::from).collect())
            .unwrap_or_default();
        Enumerator::Values(keys)
    }

    fn call_method(
        self: &Arc<Self>,
        _state: &State,
        name: &str,
        args: &[MjValue],
    ) -> std::result::Result<MjValue, MjError> {
        match name {
            "__set_attr__" | "set" => {
                if args.len() != 2 {
                    return Err(MjError::new(
                        ErrorKind::MissingArgument,
                        "namespace.__set_attr__ requires (key, value)",
                    ));
                }
                let key = args[0]
                    .as_str()
                    .ok_or_else(|| {
                        MjError::new(ErrorKind::InvalidOperation, "namespace key must be string")
                    })?
                    .to_string();
                let val = args[1].clone();
                if let Ok(mut map) = self.fields.lock() {
                    map.insert(key, val);
                }
                Ok(MjValue::from(()))
            }
            _ => Err(MjError::from(ErrorKind::UnknownMethod)),
        }
    }
}

fn make_namespace(kwargs: Kwargs) -> std::result::Result<MjValue, MjError> {
    let mut map = BTreeMap::new();
    for key in kwargs.args() {
        let val: MjValue = kwargs.get(key)?;
        map.insert(key.to_string(), val);
    }
    Ok(MjValue::from_object(Namespace {
        fields: Mutex::new(map),
    }))
}

fn raise_exception(msg: String) -> std::result::Result<String, MjError> {
    Err(MjError::new(ErrorKind::InvalidOperation, msg))
}

fn escape_non_ascii_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as u32;
        if cp < 0x80 {
            out.push(ch);
        } else if cp <= 0xFFFF {
            out.push_str(&format!("\\u{cp:04x}"));
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

fn filter_tojson(
    value: MjValue,
    kwargs: Kwargs,
) -> std::result::Result<String, MjError> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<MjValue> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;

    let json_val: JsonValue = serde_json::to_value(&value)
        .map_err(|e| MjError::new(ErrorKind::InvalidOperation, format!("tojson error: {e}")))?;

    let mut rendered = match indent {
        Some(v) if !v.is_none() && v.is_true() => serde_json::to_string_pretty(&json_val),
        _ => serde_json::to_string(&json_val),
    }
    .map_err(|e| MjError::new(ErrorKind::InvalidOperation, format!("tojson error: {e}")))?;

    if ensure_ascii.unwrap_or(false) {
        rendered = escape_non_ascii_json(&rendered);
    }
    Ok(rendered)
}

/// Format current UTC wall-clock time using common `strftime` directives.
fn strftime_now(fmt: String) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let (year, month, day, hour, min, sec, wday) = unix_secs_to_utc(secs);
    const MONTHS_FULL: [&str; 12] = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ];
    const MONTHS_ABBR: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const DAYS_FULL: [&str; 7] = [
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    ];
    const DAYS_ABBR: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.next() {
                Some('Y') => out.push_str(&format!("{year:04}")),
                Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
                Some('m') => out.push_str(&format!("{month:02}")),
                Some('d') => out.push_str(&format!("{day:02}")),
                Some('H') => out.push_str(&format!("{hour:02}")),
                Some('M') => out.push_str(&format!("{min:02}")),
                Some('S') => out.push_str(&format!("{sec:02}")),
                Some('B') => out.push_str(MONTHS_FULL[(month - 1) as usize]),
                Some('b') | Some('h') => out.push_str(MONTHS_ABBR[(month - 1) as usize]),
                Some('A') => out.push_str(DAYS_FULL[wday as usize]),
                Some('a') => out.push_str(DAYS_ABBR[wday as usize]),
                Some('F') => out.push_str(&format!("{year:04}-{month:02}-{day:02}")),
                Some('T') => out.push_str(&format!("{hour:02}:{min:02}:{sec:02}")),
                Some('%') => out.push('%'),
                Some(other) => {
                    out.push('%');
                    out.push(other);
                }
                None => out.push('%'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Howard Hinnant civil-from-days algorithm (UTC).
fn unix_secs_to_utc(secs: i64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let wday = (days + 4).rem_euclid(7) as u32; // 1970-01-01 was Thursday (4)

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32, hour, min, sec, wday)
}

/// Rewrite Jinja2 namespace attribute mutations `{%-? set ns.attr = expr -?%}` into
/// `{%-? set _ns_tmp = ns.__set_attr__('attr', expr) -?%}` so MiniJinja (which does
/// not support `set obj.attr = ...` assignment targets natively) can execute them.
/// Also rewrites `expr[::-1]` to `expr|reverse` for Python negative-step slice idioms.
fn preprocess_jinja_template(src: &str) -> String {
    // 1. Rewrite `{%(-?) set <ident>.<attr> = <expr> (-?)%}`
    let re_ns = Regex::new(
        r"(?s)\{%(-?)\s*set\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*(-?)%\}",
    )
    .unwrap();
    let step1 = re_ns.replace_all(src, |caps: &regex::Captures| {
        let open_dash = &caps[1];
        let obj = &caps[2];
        let attr = &caps[3];
        let expr = &caps[4];
        let close_dash = &caps[5];
        format!("{{%{open_dash} set __ns_ignore = {obj}.__set_attr__('{attr}', {expr}) {close_dash}%}}")
    });

    // 2. Strip HuggingFace training-only `{% generation %}` / `{% endgeneration %}` block markers
    let re_gen = Regex::new(r"\{%-?\s*(?:end)?generation\s*-?%\}").unwrap();
    let step2 = re_gen.replace_all(&step1, "");

    // 3. Rewrite `[::-1]` -> `|reverse`
    step2.replace("[::-1]", "|reverse")
}

/// Convert `ChatMessage` slice into JSON values suitable for HuggingFace/llama.cpp Jinja templates.
/// Specifically parses `tool_call.function.arguments` from a JSON string into a JSON object when valid.
fn prepare_messages_json(messages: &[ChatMessage]) -> JsonValue {
    let mut arr = Vec::with_capacity(messages.len());
    for msg in messages {
        let mut obj = JsonMap::new();
        obj.insert("role".into(), JsonValue::String(msg.role.clone()));
        obj.insert("content".into(), msg.content.clone());
        if let Some(rc) = &msg.reasoning_content {
            obj.insert("reasoning_content".into(), JsonValue::String(rc.clone()));
        }
        if let Some(tcs) = &msg.tool_calls {
            let mut tc_arr = Vec::with_capacity(tcs.len());
            for tc in tcs {
                let parsed_args = serde_json::from_str::<JsonValue>(&tc.function.arguments)
                    .unwrap_or_else(|_| JsonValue::String(tc.function.arguments.clone()));
                let mut fn_obj = JsonMap::new();
                fn_obj.insert("name".into(), JsonValue::String(tc.function.name.clone()));
                fn_obj.insert("arguments".into(), parsed_args);

                let mut tc_obj = JsonMap::new();
                tc_obj.insert("id".into(), JsonValue::String(tc.id.clone()));
                tc_obj.insert("type".into(), JsonValue::String(tc.kind.clone()));
                tc_obj.insert("function".into(), JsonValue::Object(fn_obj));
                tc_arr.push(JsonValue::Object(tc_obj));
            }
            obj.insert("tool_calls".into(), JsonValue::Array(tc_arr));
        }
        if let Some(id) = &msg.tool_call_id {
            obj.insert("tool_call_id".into(), JsonValue::String(id.clone()));
        }
        if let Some(name) = &msg.name {
            obj.insert("name".into(), JsonValue::String(name.clone()));
        }
        arr.push(JsonValue::Object(obj));
    }
    JsonValue::Array(arr)
}

#[derive(Debug, Clone)]
pub struct ChatTemplateEngine {
    raw_template: String,
    compiled_template: String,
}

impl ChatTemplateEngine {
    pub fn new(template: impl Into<String>) -> Result<Self> {
        let raw_template = template.into();
        let compiled_template = preprocess_jinja_template(&raw_template);

        // Validate template syntax eagerly.
        let mut env = build_env();
        env.add_template("chat", &compiled_template)
            .map_err(|e| TokenizerError::Template(e.to_string()))?;

        Ok(Self {
            raw_template,
            compiled_template,
        })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDef]>,
        add_generation_prompt: bool,
        extra_kwargs: Option<&JsonValue>,
    ) -> Result<String> {
        let mut env = build_env();
        env.add_template("chat", &self.compiled_template)
            .map_err(|e| TokenizerError::Template(e.to_string()))?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| TokenizerError::Template(e.to_string()))?;

        let mut ctx = JsonMap::new();
        ctx.insert("bos_token".into(), JsonValue::String(String::new()));
        ctx.insert("eos_token".into(), JsonValue::String(String::new()));

        if let Some(JsonValue::Object(extra)) = extra_kwargs {
            for (k, v) in extra {
                ctx.insert(k.clone(), v.clone());
            }
        }

        ctx.insert("messages".into(), prepare_messages_json(messages));
        if let Some(t) = tools {
            if !t.is_empty() {
                let tools_val = serde_json::to_value(t)
                    .map_err(|e| TokenizerError::Template(e.to_string()))?;
                ctx.insert("tools".into(), tools_val);
            }
        }
        ctx.insert(
            "add_generation_prompt".into(),
            JsonValue::Bool(add_generation_prompt),
        );

        tmpl.render(MjValue::from_serialize(&JsonValue::Object(ctx)))
            .map_err(|e| TokenizerError::Template(e.to_string()))
    }

    pub fn detect_dialect(&self, arch: Option<&str>) -> ParserDialect {
        let t = &self.raw_template;
        let a = arch.unwrap_or("").to_ascii_lowercase();

        if t.contains("<｜DSML｜") || t.contains("<|DSML|") || a.contains("deepseek") {
            return ParserDialect::DeepSeekDsml;
        }
        if t.contains("<|tool_call>") || t.contains("<|channel>thought") || a.contains("gemma4") || a.contains("gemma-4") {
            return ParserDialect::Gemma4;
        }
        if t.contains("<arg_key>") || t.contains("<role>ASSISTANT</role>") || a.contains("bailing") || a.contains("glm") {
            return ParserDialect::BailingGlm;
        }
        if t.contains("<function=") || t.contains("<parameter=") || a.contains("qwen") {
            return ParserDialect::QwenXml;
        }
        ParserDialect::GenericThink
    }

    /// Renders the prompt prefix up to and including the last `user` or `tool` turn
    /// (without the generation prompt suffix) so the engine can checkpoint turn boundaries.
    pub fn turn_at_prefix(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDef]>,
        extra_kwargs: Option<&JsonValue>,
    ) -> Option<String> {
        let last_idx = messages
            .iter()
            .rposition(|m| m.role == "user" || m.role == "tool")?;
        self.render(&messages[..=last_idx], tools, false, extra_kwargs)
            .ok()
    }
}

fn build_env<'a>() -> Environment<'a> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("namespace", make_namespace);
    env.add_function("strftime_now", strftime_now);
    env.add_function("raise_exception", raise_exception);
    env.add_filter("tojson", filter_tojson);
    env
}
