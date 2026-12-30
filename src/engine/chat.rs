//! Turns an OpenAI-style request into a prompt, and the model's raw output back
//! into text, reasoning and tool calls.

use crate::config::MOST;

use super::{
    gguf::{Gguf, Meta},
    grammar::Grammar,
    hearing::is_sound,
    sampler::Settings,
    tokenizer::Tokenizer,
};
use anyhow::{Result, anyhow, bail};
use minijinja::{Environment, Error, ErrorKind, value::Kwargs};
use serde_json::{Value, json};
use std::time::{Duration, SystemTime};

#[derive(Debug, Clone)]
pub struct Request {
    pub prompt: Prompt,
    pub settings: Settings,
    pub seed: Option<u64>,
    pub limit: Option<usize>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub usage: bool,
    /// What the reply must look like.
    pub format: Option<Grammar>,
    /// Tokens of context the app wants, at least.
    pub room: usize,
    /// How long the model stays loaded afterwards.
    pub keep: Option<Duration>,
}

#[derive(Debug, Clone)]
pub enum Prompt {
    /// Only load the model.
    Nothing,
    Raw(String),
    /// What comes before and after the text to write.
    Middle(String, String),
    Chat {
        messages: Vec<Value>,
        tools: Vec<Value>,
        think: Option<bool>,
        /// How much to think: low, medium or high (gpt-oss).
        effort: Option<String>,
        /// All pictures and sounds, in the order the messages mention them.
        files: Vec<Media>,
    },
}

/// A file in a message.
#[derive(Debug, Clone, PartialEq)]
pub enum Media {
    /// Whether to look closely, for models that can do both.
    Picture(Vec<u8>, bool),
    Sound(Vec<u8>),
}

/// How long to keep a model, as Ollama writes it: seconds, or a text such as
/// "5m" or "1h30m". Anything below zero means forever.
pub fn keep_alive(v: &Value) -> Result<Option<Duration>> {
    let bad = || anyhow!("keep_alive must be seconds or a text such as \"5m\"");
    let seconds = match v {
        Value::Null => return Ok(None),
        Value::Number(n) => n.as_f64().ok_or_else(bad)?,
        Value::String(s) => {
            let (sign, mut rest) = match s.trim().strip_prefix('-') {
                Some(r) => (-1.0, r),
                None => (1.0, s.trim()),
            };
            let mut sum = 0.0;
            if rest.is_empty() {
                return Err(bad());
            }
            while !rest.is_empty() {
                let digit = |c: char| c.is_ascii_digit() || c == '.';
                let end = rest.find(|c| !digit(c)).unwrap_or(rest.len());
                let (n, tail) = rest.split_at(end);
                let end = tail.find(digit).unwrap_or(tail.len());
                let (unit, tail) = tail.split_at(end);
                let unit = match unit {
                    "" | "s" => 1.0,
                    "ms" => 0.001,
                    "m" => 60.0,
                    "h" => 3600.0,
                    _ => return Err(bad()),
                };
                sum += n.parse::<f64>().map_err(|_| bad())? * unit;
                rest = tail;
            }
            sign * sum
        }
        _ => return Err(bad()),
    };
    // Longer than a century is forever too.
    Ok(Some(match (0.0..3e9).contains(&seconds) {
        true => Duration::from_secs_f64(seconds),
        false => Duration::MAX,
    }))
}

impl Request {
    /// Only loads the model.
    pub fn nothing(room: usize, keep: Option<Duration>) -> Self {
        Self {
            prompt: Prompt::Nothing,
            settings: Settings::default(),
            seed: None,
            limit: None,
            stop: vec![],
            stream: false,
            usage: false,
            format: None,
            room,
            keep,
        }
    }

    pub fn parse(path: &str, body: &Value) -> Result<Self> {
        let prompt = match path {
            "completions" => {
                let before = body["prompt"].as_str();
                let before = before.ok_or(anyhow!("\"prompt\" must be a text"))?;
                match body["suffix"].as_str().filter(|s| !s.is_empty()) {
                    Some(after) => Prompt::Middle(before.into(), after.into()),
                    None => Prompt::Raw(before.into()),
                }
            }
            "chat/completions" => {
                let list = body["messages"].as_array().filter(|m| !m.is_empty());
                let list = list.ok_or(anyhow!("the request needs \"messages\""))?;
                let mut tools = body["tools"].as_array().cloned().unwrap_or_default();
                match &body["tool_choice"] {
                    Value::Null => {}
                    v if v == "auto" => {}
                    v if v == "none" => tools.clear(),
                    _ => {
                        bail!("the built-in engine only supports tool_choice \"auto\" and \"none\"")
                    }
                }
                let kwargs = &body["chat_template_kwargs"]["enable_thinking"];
                let mut files = vec![];
                let messages = list.iter().map(|m| message(m, &mut files));
                let mut messages = messages.collect::<Result<Vec<_>>>()?;
                name_results(&mut messages);
                let effort = body["reasoning_effort"].as_str();
                Prompt::Chat {
                    effort: effort
                        .filter(|e| matches!(*e, "low" | "medium" | "high"))
                        .map(String::from),
                    messages,
                    files,
                    tools,
                    think: kwargs
                        .as_bool()
                        .or(body["think"].as_bool())
                        .or((body["reasoning_effort"] == "none").then_some(false)),
                }
            }
            _ => bail!("the built-in engine doesn't support /v1/{path}"),
        };
        if body["n"].as_u64().unwrap_or(1) != 1 {
            bail!("the built-in engine gives one answer at a time (n = 1)");
        }
        let shape = &body["response_format"];
        let format = match shape["type"].as_str() {
            None | Some("text") => None,
            Some("json_object") => Some(Grammar::any_object()),
            Some("json_schema") => Some(Grammar::from_schema(&shape["json_schema"]["schema"])?),
            Some(t) => bail!("the built-in engine doesn't know response_format \"{t}\""),
        };
        let d = Settings::default();
        let num = |k: &str, d: f32| body[k].as_f64().map_or(d, |v| v as f32);
        Ok(Self {
            prompt,
            settings: Settings {
                temperature: num("temperature", d.temperature),
                top_k: body["top_k"].as_u64().map_or(d.top_k, |v| v as usize),
                top_p: num("top_p", d.top_p),
                min_p: num("min_p", d.min_p),
                repeat: num("repeat_penalty", d.repeat).max(0.01),
                presence: num("presence_penalty", d.presence),
                frequency: num("frequency_penalty", d.frequency),
            },
            seed: body["seed"].as_i64().map(|s| s as u64),
            limit: body["max_completion_tokens"]
                .as_u64()
                .or(body["max_tokens"].as_u64())
                .map(|v| v as usize),
            stop: match &body["stop"] {
                Value::String(s) => vec![s.clone()],
                Value::Array(a) => a
                    .iter()
                    .filter_map(|s| s.as_str().map(String::from))
                    .collect(),
                _ => vec![],
            }
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect(),
            stream: body["stream"] == true,
            usage: body["stream_options"]["include_usage"] == true,
            format,
            room: body["num_ctx"].as_u64().unwrap_or(0).min(MOST as u64) as usize,
            keep: keep_alive(&body["keep_alive"])?,
        })
    }
}

/// Gets a picture or a sound out of its message part. They come along as text:
/// fetching them from somewhere would let any app make this PC call any address.
fn media(part: &Value) -> Result<Option<Media>> {
    use base64::prelude::*;
    let sound = &part["input_audio"]["data"];
    if let Some(data) = sound.as_str() {
        let bytes = BASE64_STANDARD.decode(data.trim());
        let bytes = bytes.map_err(|e| anyhow!("a sound isn't proper base64: {e}"))?;
        return Ok(Some(Media::Sound(bytes)));
    }
    let inner = &part["image_url"];
    let url = inner["url"].as_str().or(inner.as_str());
    let Some(url) = url else { return Ok(None) };
    let data = url
        .strip_prefix("data:")
        .and_then(|u| u.split_once(";base64,"))
        .ok_or(anyhow!(
            "pictures must be sent along as \"data:image/png;base64,...\", not as a link"
        ))?;
    let bytes = BASE64_STANDARD.decode(data.1.trim());
    let bytes = bytes.map_err(|e| anyhow!("a picture isn't proper base64: {e}"))?;
    // Ollama has one place for both.
    Ok(Some(match is_sound(&bytes) {
        true => Media::Sound(bytes),
        false => Media::Picture(bytes, inner["detail"] == "high"),
    }))
}

/// Evens out the ways clients write messages, for the chat templates.
fn message(m: &Value, files: &mut Vec<Media>) -> Result<Value> {
    let mut m = m.clone();
    if !m["role"].is_string() {
        bail!("every message needs a \"role\"");
    }
    if m["role"] == "developer" {
        m["role"] = json!("system");
    }
    if let Some(parts) = m["content"].as_array() {
        let mut text = String::new();
        let mut mixed = vec![];
        for p in parts {
            if let Some(t) = p["text"].as_str() {
                text += t;
                mixed.push(json!({"type": "text", "text": t}));
            } else if let Some(file) = media(p)? {
                mixed.push(json!({"type": match file {
                    Media::Picture(..) => "image",
                    Media::Sound(_) => "audio",
                }}));
                files.push(file);
            } else {
                bail!("the built-in engine takes text, pictures and sound only");
            }
        }
        // Not every template can read a list, so text alone stays text.
        let only_text = mixed.iter().all(|p| p["type"] == "text");
        m["content"] = if only_text { json!(text) } else { json!(mixed) };
    } else if !m["content"].is_string() {
        m["content"] = json!("");
    }
    // The name that chat templates look for.
    if m["reasoning_content"].is_null() && m["reasoning"].is_string() {
        m["reasoning_content"] = m["reasoning"].take();
    }
    // Templates ask whether a field is there, so an empty one must go.
    if let Some(fields) = m.as_object_mut() {
        fields.retain(|_, v| !v.is_null());
    }
    if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for c in calls {
            let args = &mut c["function"]["arguments"];
            if let Some(parsed) = args.as_str().and_then(|a| serde_json::from_str(a).ok()) {
                *args = parsed;
            }
        }
    }
    Ok(m)
}

/// Adds the tool's name to results that only have the number of the call.
fn name_results(messages: &mut [Value]) {
    let mut names = std::collections::HashMap::new();
    for m in messages {
        for c in m["tool_calls"].as_array().into_iter().flatten() {
            if let (Some(id), Some(name)) = (c["id"].as_str(), c["function"]["name"].as_str()) {
                names.insert(id.to_string(), name.to_string());
            }
        }
        if m["role"] == "tool"
            && !m["name"].is_string()
            && let Some(name) = m["tool_call_id"].as_str().and_then(|id| names.get(id))
        {
            m["name"] = json!(name);
        }
    }
}

/// JSON the way Python writes it, which is what models were trained on.
fn python_json(v: &Value) -> String {
    let join = |parts: Vec<String>| parts.join(", ");
    match v {
        Value::Array(a) => format!("[{}]", join(a.iter().map(python_json).collect())),
        Value::Object(m) => format!(
            "{{{}}}",
            join(
                m.iter()
                    .map(|(k, v)| format!("{}: {}", json!(k), python_json(v)))
                    .collect()
            )
        ),
        v => v.to_string(),
    }
}

/// Mistral models know tools, but their files often come with a template that
/// doesn't. Theirs belong right before the last question.
const MISTRAL: &str = r#"
{{- bos_token -}}
{%- set at = namespace(last=-1) -%}
{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set at.last = loop.index0 -%}{%- endif -%}{%- endfor -%}
{%- set system = messages[0].content + '\n\n' if messages[0].role == 'system' and messages[0].content else '' -%}
{%- for m in messages -%}
{%- if m.role == 'user' -%}
{%- if tools and loop.index0 == at.last -%}{{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}{%- endif -%}
{{- '[INST]' + (system if loop.index0 == at.last else '') + m.content + '[/INST]' -}}
{%- elif m.role == 'tool' -%}
{{- '[TOOL_RESULTS]{"content": ' + (m.content | tojson) + (', "call_id": "' + m.tool_call_id + '"' if m.tool_call_id else '') + '}[/TOOL_RESULTS]' -}}
{%- elif m.tool_calls -%}
{{- '[TOOL_CALLS][' -}}
{%- for c in m.tool_calls -%}
{{- '{"name": "' + c.function.name + '", "arguments": ' + (c.function.arguments | tojson) + (', "id": "' + c.id + '"' if c.id else '') + '}' + ('' if loop.last else ', ') -}}
{%- endfor -%}
{{- ']' + eos_token -}}
{%- elif m.role == 'assistant' -%}
{{- m.content + eos_token -}}
{%- endif -%}
{%- endfor -%}
"#;

/// Phi-4 mini knows tools too, but its template leaves out most of it. It only calls
/// them reliably when it is told how.
const PHI: &str = r#"
{%- set system = messages[0].content if messages[0].role == 'system' else '' -%}
{%- if tools -%}
{{- '<|system|>' + (system or 'You are a helpful assistant.') + ' To use a tool, answer only with a JSON list of calls, such as [{"name": "tool", "arguments": {"key": "value"}}]. Only the tools listed here exist. If none of them fits, answer in plain words, without JSON.<|tool|>' + (tools | tojson) + '<|/tool|><|end|>' -}}
{%- elif system -%}
{{- '<|system|>' + system + '<|end|>' -}}
{%- endif -%}
{%- for m in messages -%}
{%- if m.role == 'tool' -%}
{{- '<|tool_response|>' + m.content + '<|end|>' -}}
{%- elif m.tool_calls -%}
{{- '<|assistant|>[' -}}
{%- for c in m.tool_calls -%}
{{- '{"name": "' + c.function.name + '", "arguments": ' + (c.function.arguments | tojson) + '}' + ('' if loop.last else ', ') -}}
{%- endfor -%}
{{- ']<|end|>' -}}
{%- elif not (loop.first and m.role == 'system') -%}
{{- '<|' + m.role + '|>' + m.content + '<|end|>' -}}
{%- endif -%}
{%- endfor -%}
{{- '<|assistant|>' -}}
"#;

/// For files without a template of their own: how Qwen models are talked to.
const QWEN: &str = r#"
{%- set system = messages[0].content if messages[0].role == 'system' else '' -%}
{%- if tools -%}
{{- '<|im_start|>system\n' + (system + '\n\n' if system else '') -}}
{{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' -}}
{%- for tool in tools -%}{{- '\n' + (tool | tojson) -}}{%- endfor -%}
{{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n' -}}
{%- elif system -%}
{{- '<|im_start|>system\n' + system + '<|im_end|>\n' -}}
{%- endif -%}
{%- for m in messages -%}
{%- if m.role == 'tool' -%}
{%- if loop.first or messages[loop.index0 - 1].role != 'tool' -%}{{- '<|im_start|>user' -}}{%- endif -%}
{{- '\n<tool_response>\n' + m.content + '\n</tool_response>' -}}
{%- if loop.last or messages[loop.index0 + 1].role != 'tool' -%}{{- '<|im_end|>\n' -}}{%- endif -%}
{%- elif not (loop.first and m.role == 'system') -%}
{{- '<|im_start|>' + m.role + '\n' + m.content -}}
{%- for c in m.tool_calls or [] -%}
{{- ('\n' if m.content or not loop.first else '') + '<tool_call>\n{"name": "' + c.function.name + '", "arguments": ' + (c.function.arguments | tojson) + '}\n</tool_call>' -}}
{%- endfor -%}
{{- '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{{- '<|im_start|>assistant\n' -}}
"#;
/// For those that think, when they shouldn't.
const QUIET: &str = r#"{%- if enable_thinking is defined and not enable_thinking -%}{{- '<think>\n\n</think>\n\n' -}}{%- endif -%}"#;
/// The same for Llama 3.
const LLAMA: &str = r#"
{{- bos_token -}}
{%- for m in messages -%}
{{- '<|start_header_id|>' + m.role + '<|end_header_id|>\n\n' + m.content.strip() + '<|eot_id|>' -}}
{%- endfor -%}
{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}
"#;

/// How gpt-oss is talked to. Its messages go to channels: one for thinking, one
/// for tools and one for the answer. It always thinks: "off" is as little as it can.
const HARMONY: &str = r#"
{%- set system = messages[0].content if messages[0].role == 'system' else '' -%}
{{- '<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: ' + today -}}
{{- '\n\nReasoning: ' + (effort if enable_thinking is not defined or enable_thinking else 'low') -}}
{{- '\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.' -}}
{%- if tools -%}{{- "\nCalls to these tools must go to the commentary channel: 'functions'." -}}{%- endif -%}
{{- '<|end|>' -}}
{%- if tools or system -%}
{{- '<|start|>developer<|message|>' -}}
{%- if tools -%}
{{- '# Tools\n\n## functions\n\nnamespace functions {' -}}
{%- for tool in tools -%}
{%- set f = tool.function -%}
{%- if f.description -%}{{- '\n\n// ' + f.description -}}{%- else -%}{{- '\n' -}}{%- endif -%}
{%- if f.parameters and f.parameters.properties -%}
{{- '\ntype ' + f.name + ' = (_: {' -}}
{%- for name, p in f.parameters.properties | items -%}
{%- if p.description -%}{{- '\n  // ' + p.description -}}{%- endif -%}
{%- set kind = p.type if p.type is string else (p.type | join(' | ') if p.type else 'any') -%}
{{- '\n  ' + name + ('' if name in (f.parameters.required or []) else '?') + ': ' + kind + ',' -}}
{%- if p.enum -%}{{- ' // one of: ' + (p.enum | join(', ')) -}}{%- endif -%}
{%- endfor -%}
{{- '\n}) => any;' -}}
{%- else -%}
{{- '\ntype ' + f.name + ' = () => any;' -}}
{%- endif -%}
{%- endfor -%}
{{- '\n\n} // namespace functions' -}}
{%- endif -%}
{%- if system -%}{{- ('\n\n' if tools else '') + '# Instructions\n\n' + system -}}{%- endif -%}
{{- '<|end|>' -}}
{%- endif -%}
{%- set ns = namespace(asked=-1) -%}
{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set ns.asked = loop.index0 -%}{%- endif -%}{%- endfor -%}
{%- for m in messages -%}
{%- if m.role == 'tool' -%}
{{- '<|start|>functions.' + (m.name or 'tool') + ' to=assistant<|channel|>commentary<|message|>' + m.content + '<|end|>' -}}
{%- elif m.role == 'assistant' -%}
{%- if m.reasoning_content and loop.index0 > ns.asked -%}
{{- '<|start|>assistant<|channel|>analysis<|message|>' + m.reasoning_content + '<|end|>' -}}
{%- endif -%}
{%- if m.content -%}{{- '<|start|>assistant<|channel|>final<|message|>' + m.content + '<|end|>' -}}{%- endif -%}
{%- for c in m.tool_calls or [] -%}
{{- '<|start|>assistant<|channel|>commentary to=functions.' + c.function.name + ' <|constrain|>json<|message|>' + (c.function.arguments | tojson) + '<|call|>' -}}
{%- endfor -%}
{%- elif not (loop.first and m.role == 'system') -%}
{{- '<|start|>' + ('developer' if m.role == 'system' else m.role) + '<|message|>' + m.content + '<|end|>' -}}
{%- endif -%}
{%- endfor -%}
{{- '<|start|>assistant' -}}
"#;

/// A model's own chat template, or else the usual one for its kind.
pub fn template_of(g: &Gguf) -> Option<String> {
    let tokens = g.list("tokenizer.ggml.tokens").unwrap_or_default();
    let has = |name: &str| {
        tokens
            .iter()
            .any(|t| matches!(t, Meta::Text(t) if t == name))
    };
    // The files for this one come with different versions, some of them broken.
    if g.text("general.architecture") == Some("gpt-oss") {
        return Some(HARMONY.trim().into());
    }
    if let Some(own) = g.text("tokenizer.chat_template") {
        return Some(own.into());
    }
    if has("<|im_start|>") {
        let quiet = if has("<think>") { QUIET } else { "" };
        return Some(format!("{}{quiet}", QWEN.trim()));
    }
    has("<|start_header_id|>").then(|| LLAMA.trim().into())
}

/// How a model writes its calls.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Calls {
    /// Between marks, or in a channel of their own.
    #[default]
    Marked,
    /// The whole answer is `{"name": ..., "parameters": ...}` (Llama).
    Bare,
    /// `[TOOL_CALLS]` and a list, or a name and `[ARGS]` in newer ones.
    Mistral,
    /// The whole answer is a list or one call, perhaps as a block of code (Phi).
    Loose,
}

pub struct Template {
    env: Environment<'static>,
    pub calls: Calls,
    /// There is a second one, for tools and instructions.
    second: bool,
    pub tools: bool,
    pub thinks: bool,
}

impl Template {
    /// The right one for a model file.
    pub fn of(g: &Gguf) -> Result<Option<Self>> {
        let Some(source) = template_of(g) else {
            return Ok(None);
        };
        let mut t = Self::new(&source)?;
        let tokens = g.list("tokenizer.ggml.tokens").unwrap_or_default();
        let has = |name: &str| {
            tokens
                .iter()
                .any(|t| matches!(t, Meta::Text(t) if t == name))
        };
        if has("[AVAILABLE_TOOLS]") && has("[TOOL_CALLS]") && !has("[ARGS]") {
            t.add_mistral()?;
        }
        if g.text("general.architecture") == Some("phi3") && has("<|/tool|>") && !t.tools {
            t.add_phi()?;
        }
        Ok(Some(t))
    }

    fn add_mistral(&mut self) -> Result<()> {
        self.env.add_template("second", MISTRAL.trim())?;
        (self.second, self.tools, self.calls) = (true, true, Calls::Mistral);
        Ok(())
    }

    fn add_phi(&mut self) -> Result<()> {
        self.env.add_template("second", PHI.trim())?;
        (self.second, self.tools, self.calls) = (true, true, Calls::Loose);
        Ok(())
    }

    pub fn new(source: &str) -> Result<Self> {
        let mut env = Environment::new();
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_fuel(Some(50_000_000));
        env.add_function("raise_exception", |m: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, m))
        });
        env.add_filter(
            "tojson",
            |v: minijinja::Value, options: Kwargs| -> Result<String, Error> {
                let bad =
                    |e: serde_json::Error| Error::new(ErrorKind::BadSerialization, e.to_string());
                let v = serde_json::to_value(&v).map_err(bad)?;
                match options.get::<Option<usize>>("indent")? {
                    Some(_) => serde_json::to_string_pretty(&v).map_err(bad),
                    None => Ok(python_json(&v)),
                }
            },
        );
        // Marks for training that only Hugging Face's own program knows.
        let marks = fancy_regex::Regex::new(r"\{%(-?)\s*(end)?generation\s*(-?)%\}")?;
        let source = &marks.replace_all(source, |c: &fancy_regex::Captures<str>| {
            let word = if c.get(2).is_some() {
                "endif"
            } else {
                "if true"
            };
            format!("{{%{} {word} {}%}}", &c[1], &c[3])
        });
        env.add_template_owned("chat", source.to_string())
            .map_err(|e| anyhow!("its chat template can't be read: {e}"))?;
        let bare = source.contains(r#"{"name": function name, "parameters": "#);
        let mistral = source.contains("[TOOL_CALLS]");
        Ok(Self {
            env,
            second: false,
            calls: match bare {
                true => Calls::Bare,
                false if mistral => Calls::Mistral,
                false => Calls::Marked,
            },
            tools: bare
                || mistral
                || source.contains("<tool_call>")
                || source.contains("<|tool_call>")
                || source.contains("<|tool_call_start|>")
                || source.contains("namespace functions"),
            thinks: source.contains("enable_thinking")
                || source.contains("<think>")
                || source.contains("[THINK]"),
        })
    }

    pub fn render(&self, prompt: &Prompt, tok: &Tokenizer) -> Result<String> {
        let Prompt::Chat {
            messages,
            tools,
            think,
            effort,
            ..
        } = prompt
        else {
            bail!("not a chat");
        };
        if !tools.is_empty() && !self.tools {
            bail!(
                "this model wasn't made to use tools. Qwen, Gemma 4, LFM, Phi-4 mini, gpt-oss, Mistral, and Llama from 3.1 on were"
            );
        }
        let mut messages = messages.clone();
        match self.calls {
            Calls::Marked | Calls::Loose => {}
            Calls::Bare => {
                messages = one_call_each(messages);
                if !tools.is_empty() {
                    explain_results(&mut messages);
                }
            }
            Calls::Mistral => messages.iter_mut().for_each(short_ids),
        }
        let special = |m: &Value| m["role"] != "user" && m["role"] != "assistant";
        let needs = |m: &Value| special(m) || !m["tool_calls"].is_null();
        let second = self.second && (!tools.is_empty() || messages.iter().any(needs));
        let today = &crate::ollama_api::time(SystemTime::now())[..10];
        let mut context = json!({
            "add_generation_prompt": true, "date_string": written_date(today),
            "bos_token": tok.bos.as_deref().unwrap_or(""),
            "eos_token": tok.eos.as_deref().unwrap_or(""),
            "today": today,
            "effort": effort.as_deref().unwrap_or("medium"),
        });
        // Llama asks for the same thing again and again if it still sees the tools when
        // it has the result.
        let done = messages.last().is_some_and(|m| m["role"] == "tool");
        if !tools.is_empty() && !(self.calls == Calls::Bare && done) {
            context["tools"] = json!(tools);
        }
        if let Some(think) = think {
            context["enable_thinking"] = json!(think);
        }
        let name = if second { "second" } else { "chat" };
        let template = self.env.get_template(name)?;
        let mut fill = |messages: &[Value]| -> Result<String> {
            context["messages"] = json!(messages);
            let context = serde_json::from_value::<minijinja::Value>(context.clone())?;
            template
                .render(context)
                .map_err(|e| anyhow!("this model's chat template refused the messages: {e}"))
        };
        let first = fill(&messages);
        // Some know no instructions. They go in front of the first question then.
        if first.is_err()
            && let [system, user, ..] = &messages[..]
            && (system["role"] == "system" && user["role"] == "user")
            && let (Some(a), Some(b)) = (system["content"].as_str(), user["content"].as_str())
        {
            let joined = json!({"role": "user", "content": format!("{a}\n\n{b}")});
            messages.splice(..2, [joined]);
            return fill(&messages);
        }
        first
    }
}

/// "27 Dec 2026", from "2026-12-27".
fn written_date(day: &str) -> String {
    const MONTHS: &str = "JanFebMarAprMayJunJulAugSepOctNovDec";
    let month = day[5..7].parse::<usize>().unwrap_or(1).clamp(1, 12);
    format!(
        "{} {} {}",
        &day[8..],
        &MONTHS[month * 3 - 3..month * 3],
        &day[..4]
    )
}

/// Mistral's calls are numbered with nine letters and digits.
fn short_ids(m: &mut Value) {
    let short = |id: &mut Value| {
        if let Some(text) = id.as_str() {
            let all: Vec<char> = text.chars().filter(char::is_ascii_alphanumeric).collect();
            let end: String = all[all.len().saturating_sub(9)..].iter().collect();
            *id = json!(format!("{end:0>9}"));
        }
    };
    if let Some(id) = m.get_mut("tool_call_id") {
        short(id);
    }
    let calls = m.get_mut("tool_calls").and_then(Value::as_array_mut);
    for c in calls.into_iter().flatten() {
        if let Some(id) = c.get_mut("id") {
            short(id);
        }
    }
}

/// Without this Llama says that it can't know, right after a tool told it.
fn explain_results(messages: &mut Vec<Value>) {
    const NOTE: &str = "You are a helpful assistant with tool calling capabilities. When you receive a tool call response, use the output to format an answer to the original user question.";
    match messages.first_mut().filter(|m| m["role"] == "system") {
        Some(m) => {
            let own = m["content"].as_str().unwrap_or_default();
            m["content"] = json!(format!("{NOTE}\n\n{own}"));
        }
        None => messages.insert(0, json!({"role": "system", "content": NOTE})),
    }
}

/// Llama's template takes one call per message, each followed by its result.
fn one_call_each(messages: Vec<Value>) -> Vec<Value> {
    let mut out = vec![];
    let mut rest = messages.into_iter().peekable();
    while let Some(m) = rest.next() {
        let calls = m["tool_calls"].as_array().cloned().unwrap_or_default();
        if calls.len() < 2 {
            out.push(m);
            continue;
        }
        let mut results = vec![];
        while let Some(r) = rest.next_if(|r| r["role"] == "tool") {
            results.push(r);
        }
        for c in calls {
            let own = results
                .iter()
                .position(|r| c["id"].is_string() && r["tool_call_id"] == c["id"]);
            let mut part = m.clone();
            part["tool_calls"] = json!([c]);
            out.push(part);
            if let Some(i) = own.or((!results.is_empty()).then_some(0)) {
                out.push(results.remove(i));
            }
        }
        out.extend(results);
    }
    out
}

/// What a text stands for, if the tool wants something else than text there.
fn typed(tools: &[Value], name: &str, key: &str, value: &str) -> Option<Value> {
    let tool = tools.iter().find(|t| t["function"]["name"] == name)?;
    let kind = &tool["function"]["parameters"]["properties"][key]["type"];
    let is = |k: &str| kind == k || kind.as_array().is_some_and(|a| a.iter().any(|v| v == k));
    if kind.is_null() || is("string") {
        return None;
    }
    serde_json::from_str(match value.trim() {
        "True" => "true",
        "False" => "false",
        "None" => "null",
        v => v,
    })
    .ok()
}

/// Reads Phi's calls: JSON, perhaps as a block of code, and often with the wrong
/// brackets at the end.
fn loose_calls(text: &str, tools: &[Value]) -> Option<Vec<(String, Value)>> {
    let text = text.trim();
    let inner = text
        .strip_prefix("```json")
        .and_then(|t| t.split("```").next());
    let mut rest = inner
        .unwrap_or(text)
        .trim_start_matches([' ', '\n', '\r', '[']);
    let mut one_by_one = String::new();
    while rest.starts_with('{') {
        let mut stream = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let Some(Ok(v)) = stream.next() else {
            break;
        };
        one_by_one += &v.to_string();
        rest = rest[stream.byte_offset()..].trim_start_matches([' ', '\n', '\r', ',', ']', '}']);
    }
    json_calls(&one_by_one, tools).map(|(calls, _)| calls)
}

/// Reads calls that are plain JSON, one or several. Returns what comes after them.
fn json_calls<'a>(text: &'a str, tools: &[Value]) -> Option<(Vec<(String, Value)>, &'a str)> {
    let mut list = vec![];
    let mut rest = text.trim_start();
    while rest.starts_with(['{', '[']) {
        let mut stream = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let Some(Ok(v)) = stream.next() else {
            return None;
        };
        rest = rest[stream.byte_offset()..].trim_start_matches([' ', '\n', '\r', ';', ',']);
        match v {
            Value::Array(a) => list.extend(a),
            v => list.push(v),
        }
    }
    let read = |mut c: Value| {
        let name = c["name"].as_str()?.to_string();
        let known = tools.is_empty() || tools.iter().any(|t| t["function"]["name"] == *name);
        let mut args = ["arguments", "parameters"]
            .iter()
            .find_map(|k| c.get_mut(*k).map(Value::take))
            .unwrap_or(json!({}));
        if let Some(inner) = args.as_str().and_then(|a| serde_json::from_str(a).ok()) {
            args = inner;
        }
        for (key, v) in args.as_object_mut()? {
            if let Some(better) = v.as_str().and_then(|v| typed(tools, &name, key, v)) {
                *v = better;
            }
        }
        known.then_some((name, args))
    };
    let calls: Vec<_> = list.into_iter().map(read).collect::<Option<_>>()?;
    (!calls.is_empty()).then_some((calls, rest))
}

/// Reads Qwen 3.5's way of calling a tool:
/// `<function=name><parameter=city>Oslo</parameter></function>`, over several lines.
fn qwen_call(text: &str, tools: &[Value]) -> Option<(String, Value)> {
    let (name, mut rest) = text.strip_prefix("<function=")?.split_once('>')?;
    let mut out = serde_json::Map::new();
    loop {
        rest = rest.trim_start();
        if rest.starts_with("</function>") {
            break;
        }
        let (key, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        rest = after;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        // Without a known type it stays text.
        let value = typed(tools, name, key, value).unwrap_or(json!(value));
        out.insert(key.into(), value);
    }
    (!name.trim().is_empty()).then(|| (name.trim().into(), Value::Object(out)))
}

/// Reads Gemma's way of calling a tool: `call:name{city:<|"|>Oslo<|"|>,days:3}`.
fn gemma_call(text: &str) -> Option<(String, Value)> {
    let (name, args) = text.strip_prefix("call:")?.split_once('{')?;
    let mut rest = &text[text.len() - args.len() - 1..];
    let value = gemma_value(&mut rest, 0)?;
    (rest.trim().is_empty() && !name.trim().is_empty()).then(|| (name.trim().into(), value))
}

fn gemma_value(rest: &mut &str, depth: u32) -> Option<Value> {
    const QUOTE: &str = "<|\"|>";
    let skip = |rest: &mut &str, c: char| -> bool {
        let t = rest.trim_start();
        let found = t.strip_prefix(c);
        *rest = found.unwrap_or(t);
        found.is_some()
    };
    let quoted = |rest: &mut &str| -> Option<String> {
        let (text, after) = rest.trim_start().strip_prefix(QUOTE)?.split_once(QUOTE)?;
        *rest = after;
        Some(text.into())
    };
    if depth > 32 {
        return None;
    }
    if let Some(text) = quoted(rest) {
        return Some(json!(text));
    }
    if skip(rest, '{') {
        let mut out = serde_json::Map::new();
        while !skip(rest, '}') {
            let key = match quoted(rest) {
                Some(k) => {
                    skip(rest, ':').then_some(())?;
                    k
                }
                None => {
                    let (k, after) = rest.split_once(':')?;
                    *rest = after;
                    k.trim().into()
                }
            };
            out.insert(key, gemma_value(rest, depth + 1)?);
            skip(rest, ',');
        }
        return Some(Value::Object(out));
    }
    if skip(rest, '[') {
        let mut out = vec![];
        while !skip(rest, ']') {
            out.push(gemma_value(rest, depth + 1)?);
            skip(rest, ',');
        }
        return Some(Value::Array(out));
    }
    let end = rest.find([',', '}', ']']).filter(|e| *e > 0)?;
    let word = rest[..end].trim();
    let value = serde_json::from_str(word).unwrap_or(json!(word));
    *rest = &rest[end..];
    Some(value)
}

/// Reads calls the way LFM 2.5 writes them: `[name(city="Oslo", days=3), other()]`.
fn python_calls(text: &str) -> Option<Vec<(String, Value)>> {
    let mut rest = text.strip_prefix('[')?;
    let mut out = vec![];
    loop {
        rest = rest.trim_start_matches([' ', '\n', ',']);
        if let Some(after) = rest.strip_prefix(']') {
            return (after.trim().is_empty() && !out.is_empty()).then_some(out);
        }
        let (name, after) = rest.split_once('(')?;
        let mut args = serde_json::Map::new();
        rest = after.trim_start();
        while !rest.starts_with(')') {
            let (key, after) = rest.split_once('=')?;
            rest = after;
            args.insert(key.trim().into(), python_value(&mut rest, 0)?);
            rest = rest.trim_start_matches([' ', '\n', ',']);
        }
        rest = &rest[1..];
        out.push((name.trim().into(), Value::Object(args)));
    }
}

fn python_value(rest: &mut &str, depth: u32) -> Option<Value> {
    const BETWEEN: [char; 4] = [' ', '\n', ',', ':'];
    *rest = rest.trim_start();
    let first = rest.chars().next().filter(|_| depth < 32)?;
    if let '"' | '\'' = first {
        let mut text = String::new();
        let mut chars = rest.char_indices().skip(1);
        while let Some((at, c)) = chars.next() {
            match c {
                '\\' => match chars.next()?.1 {
                    'n' => text.push('\n'),
                    't' => text.push('\t'),
                    'r' => text.push('\r'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).map(|(_, c)| c).collect();
                        let code = u32::from_str_radix(&hex, 16).ok()?;
                        text.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    }
                    c => text.push(c),
                },
                c if c == first => {
                    *rest = &rest[at + 1..];
                    return Some(json!(text));
                }
                c => text.push(c),
            }
        }
        return None;
    }
    if let '[' | '{' = first {
        let (mut list, mut map) = (vec![], serde_json::Map::new());
        *rest = rest[1..].trim_start();
        while !rest.starts_with([']', '}']) {
            let v = python_value(rest, depth + 1)?;
            if first == '[' {
                list.push(v);
            } else {
                *rest = rest.trim_start_matches(BETWEEN);
                let key = v.as_str().map_or_else(|| v.to_string(), String::from);
                map.insert(key, python_value(rest, depth + 1)?);
            }
            *rest = rest.trim_start_matches(BETWEEN);
        }
        *rest = &rest[1..];
        return Some(match first {
            '[' => json!(list),
            _ => Value::Object(map),
        });
    }
    let end = rest.find([',', ')', ']', '}', ':', '\n'])?;
    let word = rest[..end].trim();
    *rest = &rest[end..];
    match word {
        "True" => Some(json!(true)),
        "False" => Some(json!(false)),
        "None" => Some(Value::Null),
        _ => serde_json::from_str(word).ok(),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Text(String),
    Thinking(String),
    /// Function name and JSON arguments.
    Tool(String, String),
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Text,
    Thinking,
    Tool,
    /// gpt-oss: what comes before a message and says where it goes.
    Header,
}

/// Sorts streamed output into pieces and watches for stop texts.
pub struct Splitter {
    buf: String,
    mode: Mode,
    chat: bool,
    trim: bool,
    stop: Vec<String>,
    pub stopped: bool,
    /// Every message starts with a header (gpt-oss).
    headers: bool,
    /// The tool that the current message goes to.
    tool: String,
    /// What the model was offered, to tell numbers from text in its calls.
    pub tools: Vec<Value>,
    pub calls: Calls,
    /// Nothing was sent yet.
    fresh: bool,
}

impl Splitter {
    pub fn new(chat: bool, prompt: &str, stop: Vec<String>) -> Self {
        // Some templates open the thinking part themselves.
        let open = ["<think>", "<|channel>thought"];
        let thinking = chat && open.iter().any(|o| prompt.trim_end().ends_with(o));
        let headers = chat && prompt.ends_with("<|start|>assistant");
        Self {
            buf: String::new(),
            mode: match thinking {
                true => Mode::Thinking,
                false if headers => Mode::Header,
                false => Mode::Text,
            },
            headers,
            tool: String::new(),
            chat,
            trim: chat,
            calls: Calls::default(),
            fresh: true,
            stop,
            stopped: false,
            tools: vec![],
        }
    }

    pub fn feed(&mut self, text: &str) -> Vec<Piece> {
        self.buf += text;
        self.drain(false)
    }

    /// Whether the answer hasn't started.
    pub fn thinking(&self) -> bool {
        matches!(self.mode, Mode::Thinking | Mode::Header)
    }

    /// Call once at the end, to get what was held back.
    pub fn finish(&mut self) -> Vec<Piece> {
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Vec<Piece> {
        let mut out = vec![];
        while !self.stopped {
            if self.trim {
                self.buf = self.buf.trim_start().to_string();
                if self.buf.is_empty() {
                    break;
                }
                self.trim = false;
            }
            let bare = self.calls == Calls::Bare && !self.tools.is_empty();
            if bare && self.fresh && self.mode == Mode::Text && self.buf.starts_with('{') {
                self.mode = Mode::Tool;
            }
            if self.calls == Calls::Loose
                && !self.tools.is_empty()
                && self.fresh
                && self.mode == Mode::Text
            {
                let start = self.buf.trim_start();
                if start.starts_with(['{', '[']) || start.starts_with("```json") {
                    self.mode = Mode::Tool;
                } else if !last && "```json".starts_with(start) {
                    break;
                }
            }
            let mut marks: Vec<(&str, Option<Mode>)> = match self.mode {
                Mode::Header => vec![("<|message|>", Some(Mode::Text))],
                _ if self.headers => vec![
                    ("<|end|>", Some(Mode::Header)),
                    ("<|start|>", Some(Mode::Header)),
                ],
                Mode::Text if self.chat => vec![
                    ("<think>", Some(Mode::Thinking)),
                    ("<tool_call>", Some(Mode::Tool)),
                    // The way Gemma writes them
                    ("<|channel>thought", Some(Mode::Thinking)),
                    ("<|tool_call>", Some(Mode::Tool)),
                    // The way LFM 2.5 does
                    ("<|tool_call_start|>", Some(Mode::Tool)),
                ],
                Mode::Text => vec![],
                Mode::Tool if self.calls == Calls::Mistral => {
                    vec![("[TOOL_CALLS]", Some(Mode::Tool))]
                }
                Mode::Tool if matches!(self.calls, Calls::Bare | Calls::Loose) => vec![],
                Mode::Thinking => vec![
                    ("[/THINK]", Some(Mode::Text)),
                    ("</think>", Some(Mode::Text)),
                    ("<channel|>", Some(Mode::Text)),
                ],
                Mode::Tool => vec![
                    ("</tool_call>", Some(Mode::Text)),
                    ("<tool_call|>", Some(Mode::Text)),
                    ("<|tool_call_end|>", Some(Mode::Text)),
                ],
            };
            if self.mode == Mode::Text && self.calls == Calls::Mistral {
                marks.push(("[TOOL_CALLS]", Some(Mode::Tool)));
                marks.push(("[THINK]", Some(Mode::Thinking)));
            }
            if self.mode == Mode::Text {
                marks.extend(self.stop.iter().map(|s| (s.as_str(), None)));
            }
            let hit = marks
                .iter()
                .filter_map(|(m, to)| self.buf.find(m).map(|at| (at, m.len(), *to)))
                .min_by_key(|(at, len, _)| (*at, std::cmp::Reverse(*len)));
            if let Some((at, len, to)) = hit {
                let before = self.buf[..at].to_string();
                self.buf.drain(..at + len);
                if self.mode == Mode::Header {
                    let to = before.split_once("to=functions.").map(|(_, name)| name);
                    let end = |c: char| c.is_whitespace() || c == '<';
                    self.tool = to.and_then(|n| n.split(end).next()).unwrap_or("").into();
                    self.mode = match before.contains("analysis") {
                        _ if !self.tool.is_empty() => Mode::Tool,
                        true => Mode::Thinking,
                        false => Mode::Text,
                    };
                    continue;
                }
                self.emit(before, &mut out);
                match to {
                    Some(mode) => {
                        self.mode = mode;
                        self.trim = true;
                    }
                    None => self.stopped = true,
                }
                continue;
            }
            // Hold back an ending that could still grow into a mark.
            let held = match last {
                true => 0,
                false if matches!(self.mode, Mode::Tool | Mode::Header) => self.buf.len(),
                false => marks
                    .iter()
                    .flat_map(|(m, _)| m.char_indices().skip(1).map(move |(i, _)| &m[..i]))
                    .filter(|start| self.buf.ends_with(start))
                    .map(str::len)
                    .max()
                    .unwrap_or(0),
            };
            let ready: String = self.buf.drain(..self.buf.len() - held).collect();
            self.emit(ready, &mut out);
            break;
        }
        out
    }

    fn emit(&mut self, text: String, out: &mut Vec<Piece>) {
        if text.is_empty() {
            return;
        }
        self.fresh = false;
        if self.mode == Mode::Tool && self.calls == Calls::Loose {
            match loose_calls(&text, &self.tools) {
                Some(calls) => {
                    let calls = calls.into_iter();
                    out.extend(calls.map(|(name, args)| Piece::Tool(name, args.to_string())));
                }
                None => out.push(Piece::Text(text)),
            }
            return;
        }
        if self.mode == Mode::Tool && self.calls != Calls::Marked {
            // Newer Mistral models write `name[ARGS]{...}`.
            let named = text.split_once("[ARGS]").and_then(|(name, args)| {
                let name = name.split("[CALL_ID]").next()?.trim();
                let args = serde_json::from_str::<Value>(args.trim()).ok()?;
                Some((vec![(name.to_string(), args)], ""))
            });
            match named.or_else(|| json_calls(&text, &self.tools)) {
                Some((calls, rest)) => {
                    let calls = calls.into_iter();
                    out.extend(calls.map(|(name, args)| Piece::Tool(name, args.to_string())));
                    if !rest.trim().is_empty() {
                        out.push(Piece::Text(rest.into()));
                    }
                }
                None => out.push(Piece::Text(text)),
            }
            return;
        }
        out.push(match self.mode {
            Mode::Header => return,
            Mode::Tool if self.headers => match serde_json::from_str::<Value>(&text) {
                Ok(args) => Piece::Tool(self.tool.clone(), args.to_string()),
                Err(_) => Piece::Text(text),
            },
            Mode::Text => Piece::Text(text),
            Mode::Thinking => Piece::Thinking(text),
            Mode::Tool if text.trim_start().starts_with("call:") => match gemma_call(text.trim()) {
                Some((name, args)) => Piece::Tool(name, args.to_string()),
                None => Piece::Text(format!("<|tool_call>{text}<tool_call|>")),
            },
            Mode::Tool if text.trim_start().starts_with("<function=") => {
                match qwen_call(text.trim(), &self.tools) {
                    Some((name, args)) => Piece::Tool(name, args.to_string()),
                    None => Piece::Text(format!("<tool_call>{text}</tool_call>")),
                }
            }
            Mode::Tool if text.trim_start().starts_with('[') => match python_calls(text.trim()) {
                Some(calls) => {
                    let calls = calls.into_iter();
                    out.extend(calls.map(|(name, args)| Piece::Tool(name, args.to_string())));
                    return;
                }
                None => Piece::Text(text),
            },
            Mode::Tool => match serde_json::from_str::<Value>(text.trim()) {
                Ok(v) if v["name"].is_string() => {
                    let args = match &v["arguments"] {
                        Value::Null => "{}".into(),
                        Value::String(s) => s.clone(),
                        a => a.to_string(),
                    };
                    Piece::Tool(v["name"].as_str().unwrap_or_default().into(), args)
                }
                // Not a usable call: show it rather than lose it.
                _ => Piece::Text(format!("<tool_call>{text}</tool_call>")),
            },
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(prompt: &str, stop: &[&str], parts: &[&str]) -> (Vec<Piece>, bool) {
        let mut s = Splitter::new(true, prompt, stop.iter().map(|s| s.to_string()).collect());
        let mut out: Vec<Piece> = parts.iter().flat_map(|p| s.feed(p)).collect();
        out.extend(s.finish());
        let mut joined: Vec<Piece> = vec![];
        for p in out {
            match (joined.last_mut(), p) {
                (Some(Piece::Text(a)), Piece::Text(b)) => *a += &b,
                (Some(Piece::Thinking(a)), Piece::Thinking(b)) => *a += &b,
                (_, p) => joined.push(p),
            }
        }
        (joined, s.stopped)
    }

    fn call(calls: Calls, parts: &[&str]) -> Vec<Piece> {
        let mut s = Splitter::new(true, "", vec![]);
        s.calls = calls;
        s.tools = vec![
            json!({"function": {"name": "add", "parameters": {"properties":
            {"a": {"type": "integer"}, "b": {"type": "string"}}}}}),
        ];
        let mut out: Vec<Piece> = parts.iter().flat_map(|p| s.feed(p)).collect();
        out.extend(s.finish());
        out
    }

    #[test]
    fn reads_calls_without_marks() {
        let add = |args: &str| Piece::Tool("add".into(), args.into());
        let bare = [
            " {\"name\": \"add\", ",
            r#""parameters": {"a": "1", "b": "2"}}"#,
        ];
        assert_eq!(call(Calls::Bare, &bare), [add(r#"{"a":1,"b":"2"}"#)]);
        let two = r#"{"name": "add", "parameters": {"a": 1}}; {"name": "add", "parameters": {}}"#;
        assert_eq!(call(Calls::Bare, &[two]), [add(r#"{"a":1}"#), add("{}")]);
        // Something else that looks like it stays as it is.
        for text in [
            r#"{"name": "other", "parameters": {}}"#,
            "{a}",
            r#"{"a": 1}"#,
        ] {
            assert_eq!(call(Calls::Bare, &[text]), [Piece::Text(text.into())]);
        }
        let list = [
            "Sure.[TOOL_",
            r#"CALLS][{"name": "add", "arguments": {"a": 1}}]"#,
        ];
        let want = [Piece::Text("Sure.".into()), add(r#"{"a":1}"#)];
        assert_eq!(call(Calls::Mistral, &list), want);
        let new = r#"[TOOL_CALLS]add[ARGS]{"a": 1}[TOOL_CALLS]add[CALL_ID]x[ARGS]{}"#;
        assert_eq!(call(Calls::Mistral, &[new]), [add(r#"{"a":1}"#), add("{}")]);
    }

    fn fill(t: &Template, messages: Value, tools: Value) -> String {
        let context =
            json!({"messages": messages, "tools": tools, "bos_token": "<s>", "eos_token": "</s>"});
        let context = serde_json::from_value::<minijinja::Value>(context).unwrap();
        t.env
            .get_template(if t.second { "second" } else { "chat" })
            .unwrap()
            .render(context)
            .unwrap()
    }

    #[test]
    fn talks_to_mistral() {
        let mut t = Template::new("").unwrap();
        t.add_mistral().unwrap();
        let mut messages = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0123456789", "function": {"name": "f", "arguments": {"a": 1}}}]}),
            json!({"role": "tool", "tool_call_id": "call_0123456789", "content": "a \"b\""}),
            json!({"role": "assistant", "content": "Done"}),
            json!({"role": "user", "content": "Again"}),
        ];
        messages.iter_mut().for_each(short_ids);
        assert_eq!(
            fill(&t, json!(messages), json!([{"x": 1}])),
            r#"<s>[INST]Hi[/INST][TOOL_CALLS][{"name": "f", "arguments": {"a": 1}, "id": "123456789"}]</s>[TOOL_RESULTS]{"content": "a \"b\"", "call_id": "123456789"}[/TOOL_RESULTS]Done</s>[AVAILABLE_TOOLS][{"x": 1}][/AVAILABLE_TOOLS][INST]Be brief.

Again[/INST]"#
        );
    }

    #[test]
    fn gives_every_call_its_message() {
        let calls = json!([{"id": "a"}, {"id": "b"}]);
        let got = one_call_each(vec![
            json!({"role": "assistant", "tool_calls": calls}),
            json!({"role": "tool", "tool_call_id": "b"}),
            json!({"role": "tool", "tool_call_id": "a"}),
            json!({"role": "user"}),
        ]);
        let order: Vec<_> = got
            .iter()
            .map(|m| {
                m["tool_calls"][0]["id"]
                    .as_str()
                    .or(m["tool_call_id"].as_str())
            })
            .collect();
        assert_eq!(order, [Some("a"), Some("a"), Some("b"), Some("b"), None]);
        assert_eq!(written_date("2026-12-07"), "07 Dec 2026");
    }

    #[test]
    fn sorts_output_into_pieces() {
        let text = |s: &str| Piece::Text(s.into());
        let think = |s: &str| Piece::Thinking(s.into());
        assert_eq!(
            split("", &[], &["<thi", "nk>\nhm", "m</thin", "k>\n\nHi <", "b>"]).0,
            [think("hmm"), text("Hi <b>")]
        );
        assert_eq!(
            split("<|channel>thought\n", &[], &["ok<chan", "nel|>yes"]).0,
            [Piece::Thinking("ok".into()), Piece::Text("yes".into())]
        );
        assert_eq!(
            split("...<think>\n", &[], &["ok</think>", "yes"]).0,
            [think("ok"), text("yes")]
        );
        assert_eq!(
            split(
                "",
                &[],
                &[
                    "<tool_call>\n{\"name\": \"add\", ",
                    "\"arguments\": {\"a\": 1}}\n</tool_call>"
                ]
            )
            .0,
            [Piece::Tool("add".into(), "{\"a\":1}".into())]
        );
        assert_eq!(
            split("", &["END"], &["one E", "ND two"]),
            (vec![text("one ")], true)
        );
        assert_eq!(
            split("", &["END"], &["one E"]),
            (vec![text("one E")], false)
        );
        assert_eq!(split("", &["é!"], &["caf", "é"]).0, [text("café")]);
    }

    #[test]
    fn reads_gpt_oss_channels() {
        let parts = [
            "<|channel|>analysis<|mess",
            "age|>hm<|en",
            "d|><|start|>assistant<|channel|>final<|message|>Hi",
            " there<|end|><|start|>assistant<|channel|>commentary to=functions.add <|constrain|>json",
            "<|message|>{\"a\": 1}",
        ];
        assert_eq!(
            split("...<|start|>assistant", &[], &parts).0,
            [
                Piece::Thinking("hm".into()),
                Piece::Text("Hi there".into()),
                Piece::Tool("add".into(), r#"{"a":1}"#.into())
            ]
        );
        let early = split("<|start|>assistant", &[], &["<|channel|>fin"]);
        assert!(early.0.is_empty());
    }

    #[test]
    fn writes_gpt_oss_prompts() {
        let t = Template::new(HARMONY.trim()).unwrap();
        assert!(t.tools && t.thinks);
        let mut messages = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Weather?"}),
            json!({"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": [
                {"id": "c1", "function": {"name": "weather", "arguments": {"city": "Oslo"}}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "Rain"}),
        ];
        name_results(&mut messages);
        let context = json!({"messages": messages, "today": "2026-01-02", "effort": "low", "tools": [
            {"type": "function", "function": {"name": "weather", "description": "Looks outside.", "parameters": {
                "required": ["city"], "properties": {"city": {"type": "string", "description": "Where"},
                "day": {"type": ["string", "null"]}}}}}]});
        let context = serde_json::from_value::<minijinja::Value>(context).unwrap();
        let out = t.env.get_template("chat").unwrap().render(context).unwrap();
        assert_eq!(
            out,
            "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-01-02\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.\nCalls to these tools must go to the commentary channel: 'functions'.<|end|><|start|>developer<|message|># Tools\n\n## functions\n\nnamespace functions {\n\n// Looks outside.\ntype weather = (_: {\n  // Where\n  city: string,\n  day?: string | null,\n}) => any;\n\n} // namespace functions\n\n# Instructions\n\nBe brief.<|end|><|start|>user<|message|>Weather?<|end|><|start|>assistant<|channel|>analysis<|message|>hm<|end|><|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json<|message|>{\"city\": \"Oslo\"}<|call|><|start|>functions.weather to=assistant<|channel|>commentary<|message|>Rain<|end|><|start|>assistant"
        );
    }

    #[test]
    fn reads_phi_calls() {
        let tools = [json!({"function": {"name": "add"}})];
        let read = |parts: &[&str]| {
            let mut s = Splitter::new(true, "<|assistant|>", vec![]);
            (s.calls, s.tools) = (Calls::Loose, tools.to_vec());
            let mut out: Vec<Piece> = parts.iter().flat_map(|p| s.feed(p)).collect();
            out.extend(s.finish());
            out
        };
        let call = Piece::Tool("add".into(), r#"{"a":1}"#.into());
        let one = r#"{"name": "add", "arguments": {"a": 1}}"#;
        assert_eq!(read(&[one]), [call.clone()]);
        assert_eq!(read(&["[", one, "}"]), [call.clone()]);
        assert_eq!(
            read(&["``", "`json\n[", one, ", ", one, "]\n```"]),
            [call.clone(), call]
        );
        // Other answers stay as they are, and unknown tools show up as text.
        let text = |t: &str| [Piece::Text(t.into())];
        assert_eq!(read(&["```rust"]), text("```rust"));
        assert_eq!(read(&["[1] is odd"]), text("[1] is odd"));
        assert_eq!(
            read(&[r#"{"name": "greet"}"#]),
            text(r#"{"name": "greet"}"#)
        );
    }

    #[test]
    fn talks_to_phi() {
        let mut t = Template::new("{{ messages[0].content }}").unwrap();
        t.add_phi().unwrap();
        let talk = json!([
            {"role": "user", "content": "1+2?"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "add", "arguments": {"a": 1}}}]},
            {"role": "tool", "content": "3"}
        ]);
        let out = fill(&t, talk, json!([{"function": {"name": "add"}}]));
        assert!(out.starts_with("<|system|>You are a helpful assistant. To use a tool"));
        assert!(out.ends_with(
            r#"<|tool|>[{"function": {"name": "add"}}]<|/tool|><|end|><|user|>1+2?<|end|><|assistant|>[{"name": "add", "arguments": {"a": 1}}]<|end|><|tool_response|>3<|end|><|assistant|>"#
        ));
        let plain = fill(
            &t,
            json!([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]),
            json!([]),
        );
        assert_eq!(plain, "<|system|>S<|end|><|user|>U<|end|><|assistant|>");
    }

    #[test]
    fn reads_lfm_calls() {
        let text = r#"<|tool_call_start|>[add(a=1, b=-2.5, on=True), say(text='it\'s "so", (ok)', more={"k": [1, "x"], "n": null}), stop()]<|tool_call_end|>Done"#;
        let got = call(Calls::Marked, &[text]);
        let tool = |n: &str, a: Value| Piece::Tool(n.into(), a.to_string());
        assert_eq!(
            got[..2],
            [
                tool("add", json!({"a": 1, "b": -2.5, "on": true})),
                // null isn't Python, but models write it.
                tool(
                    "say",
                    json!({"text": "it's \"so\", (ok)", "more": {"k": [1, "x"], "n": null}})
                ),
            ]
        );
        assert_eq!(
            got[2..],
            [tool("stop", json!({})), Piece::Text("Done".into())]
        );
        for bad in ["[1, 2]", "[add(a=", "[add(a='x)]", "[]"] {
            assert_eq!(python_calls(bad), None);
        }
    }

    /// Shows what a template file in CRABBO_TEMPLATE makes of a talk with a tool.
    #[test]
    #[ignore = "needs a template"]
    fn fills_a_template_file() {
        let source = std::fs::read_to_string(std::env::var("CRABBO_TEMPLATE").unwrap()).unwrap();
        let t = Template::new(&source).unwrap();
        let tool = json!([{"type": "function", "function": {"name": "add", "description": "Adds", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]);
        let talk = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 1+2?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "add", "arguments": {"a": 1}}}]},
            {"role": "tool", "tool_call_id": "1", "content": "3"},
            {"role": "assistant", "content": "3"},
            {"role": "user", "content": "Thanks"}
        ]);
        println!("tools {} thinks {}", t.tools, t.thinks);
        println!("{}", fill(&t, talk, tool));
    }

    #[test]
    fn ignores_marks_for_training() {
        let t = Template::new("a\n{%- generation -%}\n b {%- endgeneration %}\nc").unwrap();
        assert_eq!(fill(&t, json!([]), Value::Null), "abc");
    }

    #[test]
    fn reads_gemmas_thinking_and_calls() {
        let parts = [
            "<|channel>",
            "thought\nhmm<chan",
            "nel|>Hi<|tool_call>call:add{a:1,tags:[<|\"|>x, y<|\"|>,true],",
            "at:{<|\"|>city<|\"|>:<|\"|>Os}lo<|\"|>}}<tool_call|>",
        ];
        assert_eq!(
            split("", &[], &parts).0,
            [
                Piece::Thinking("hmm".into()),
                Piece::Text("Hi".into()),
                Piece::Tool(
                    "add".into(),
                    r#"{"a":1,"tags":["x, y",true],"at":{"city":"Os}lo"}}"#.into()
                )
            ]
        );
        for bad in ["call:add{a:1", "call:{}", "call:add{a}", "call:add{a:1} x"] {
            assert!(gemma_call(bad).is_none(), "{bad}");
        }
        assert_eq!(gemma_call("call:now{}").unwrap().1, json!({}));
    }

    #[test]
    fn reads_qwen_35_calls() {
        let tools = [
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "properties": {"n": {"type": "integer"}, "s": {"type": "string"}, "b": {"type": "boolean"}}}}}),
        ];
        let call = "<function=f>\n<parameter=n>\n5\n</parameter>\n<parameter=s>\n12\nx <y>\n</parameter>\n<parameter=b>\nTrue\n</parameter>\n</function>";
        assert_eq!(
            qwen_call(call, &tools),
            Some(("f".into(), json!({"n": 5, "s": "12\nx <y>", "b": true})))
        );
        for bad in [
            "<function=f>\n<parameter=n>5",
            "<function=f",
            "<function=f>hi</function>",
        ] {
            assert!(qwen_call(bad, &tools).is_none(), "{bad}");
        }
    }

    #[test]
    fn reads_how_long_to_keep_a_model() {
        let of = |v: Value| keep_alive(&v).unwrap().map(|d| d.as_secs());
        assert_eq!(of(json!(null)), None);
        assert_eq!(of(json!(0)), Some(0));
        assert_eq!(of(json!("90")), Some(90));
        assert_eq!(of(json!("1h30m")), Some(5400));
        assert_eq!(of(json!("0s")), Some(0));
        assert_eq!(of(json!(-1)), Some(u64::MAX));
        assert_eq!(of(json!("-1m")), Some(u64::MAX));
        for bad in [json!(""), json!("soon"), json!("5 days"), json!([])] {
            assert!(keep_alive(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reads_requests() {
        let body = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
            "temperature": 0, "stop": "x", "max_tokens": 5});
        let r = Request::parse("chat/completions", &body).unwrap();
        assert_eq!(
            (r.settings.temperature, r.limit, r.stop.len()),
            (0.0, Some(5), 1)
        );
        let Prompt::Chat { messages, .. } = r.prompt else {
            panic!()
        };
        assert_eq!(messages[0]["content"], "ab");
        assert!(messages[0].get("tool_calls").is_none());
        let with = |url: &str| {
            let image = json!({"type": "image_url", "image_url": {"url": url}});
            let content = json!([image, {"type": "text", "text": "what?"}]);
            let body = json!({"messages": [{"role": "user", "content": content}]});
            Request::parse("chat/completions", &body)
        };
        let r = with("data:image/png;base64,aGk=").unwrap();
        let Prompt::Chat {
            messages, files, ..
        } = r.prompt
        else {
            panic!()
        };
        assert_eq!(files, [Media::Picture(b"hi".into(), false)]);
        assert_eq!(messages[0]["content"][0], json!({"type": "image"}));
        // A sound goes to the ears, also from Ollama's place for pictures.
        let sound =
            json!({"type": "input_audio", "input_audio": {"data": "SUQzBA==", "format": "mp3"}});
        for part in [
            sound,
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,SUQzBA=="}}),
        ] {
            let mut files = vec![];
            let m = message(&json!({"role": "user", "content": [part]}), &mut files).unwrap();
            assert_eq!(files, [Media::Sound(b"ID3\x04".into())]);
            assert_eq!(m["content"][0], json!({"type": "audio"}));
        }
        for bad in ["https://example.com/a.png", "data:image/png;base64,?"] {
            assert!(with(bad).is_err(), "{bad}");
        }
        let sound = json!({"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]});
        assert!(Request::parse("chat/completions", &sound).is_err());
        assert!(Request::parse("embeddings", &json!({})).is_err());
    }

    #[test]
    fn has_templates_for_files_without_one() {
        let show = |source: &str, context: Value| {
            let t = Template::new(source).unwrap();
            let context = serde_json::from_value::<minijinja::Value>(context).unwrap();
            let t = t.env.get_template("chat").unwrap();
            t.render(context).unwrap()
        };
        let qwen = format!("{}{QUIET}", QWEN.trim());
        let user = json!({"role": "user", "content": "hi"});
        assert_eq!(
            show(
                &qwen,
                json!({"messages": [{"role": "system", "content": "S"}, user], "enable_thinking": false})
            ),
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let calls = json!([{"function": {"name": "f", "arguments": {"a": 1}}}]);
        let out = show(
            &qwen,
            json!({"tools": [{"x": 1}], "messages": [user,
                {"role": "assistant", "content": "", "tool_calls": calls},
                {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}]}),
        );
        assert!(out.contains("<tools>\n{\"x\": 1}\n</tools>"), "{out}");
        assert!(
            out.ends_with("<|im_start|>assistant\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n1\n</tool_response>\n<tool_response>\n2\n</tool_response><|im_end|>\n<|im_start|>assistant\n"),
            "{out}"
        );
        assert_eq!(
            show(
                LLAMA.trim(),
                json!({"bos_token": "<B>", "messages": [user]})
            ),
            "<B><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn renders_python_style_templates() {
        let t = Template::new(
            "{%- for m in messages %}\n{{ m.content.strip() + (tools | tojson) }}\n{% endfor %}",
        )
        .unwrap();
        let ctx = json!({"messages": [{"content": " hi "}], "tools": [{"a": "<b>", "c": 1}]});
        let out = t
            .env
            .get_template("chat")
            .unwrap()
            .render(serde_json::from_value::<minijinja::Value>(ctx).unwrap())
            .unwrap();
        assert_eq!(out, "hi[{\"a\": \"<b>\", \"c\": 1}]\n");
    }
}
