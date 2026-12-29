//! Ollama's own API, so that apps made for Ollama can use the gateway instead.
//!
//! Chats become OpenAI-style requests, which every provider understands, and the
//! answers are turned back. So all models work here, not only the engine's own.

use crate::{
    App,
    config::LOCAL,
    engine::{
        chat::keep_alive,
        custom,
        hub::{About, Installed, parse_name},
    },
    models::{self, Answer},
};
use anyhow::Result;
use axum::{
    Json,
    body::{Body, Bytes},
    extract::State,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use futures_util::{StreamExt, stream};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// The Ollama version that these answers were checked against. Some apps refuse
/// to work with one they think is too old.
const VERSION: &str = "0.40.18";

type Reply = Result<Response, Response>;

/// How much of a model's file is in normal memory. `in_ram` also counts what
/// those layers remember, so it can be more than the file.
fn away(bytes: u64, in_ram: u64, layers: Option<[usize; 2]>) -> u64 {
    let share = layers.map_or(bytes, |[on_card, all]| {
        bytes * all.saturating_sub(on_card) as u64 / all.max(1) as u64
    });
    share.min(in_ram)
}

fn fail(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({"error": message.into()}))).into_response()
}

async fn missing(app: &App, name: &str) -> Response {
    fail(StatusCode::NOT_FOUND, crate::help::missing(app, name).await)
}

fn read(body: &Bytes) -> Result<Value, Response> {
    if body.is_empty() {
        return Err(fail(StatusCode::BAD_REQUEST, "missing request body"));
    }
    serde_json::from_slice(body)
        .map_err(|e| fail(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))
}

fn name_in(body: &Value) -> Result<&str, Response> {
    // Ollama's own app sends both, with one of them empty.
    let names = [&body["model"], &body["name"]].into_iter();
    names
        .filter_map(|n| n.as_str().map(str::trim))
        .find(|n| !n.is_empty())
        .ok_or_else(|| fail(StatusCode::BAD_REQUEST, "model is required"))
}

/// Time as `2026-12-26T12:42:04.415Z`.
pub fn time(at: SystemTime) -> String {
    let at = at.duration_since(UNIX_EPOCH).unwrap_or_default();
    let (days, rest) = (at.as_secs() / 86_400, at.as_secs() % 86_400);
    // Counted in years that start in March, so that leap days come last.
    let z = days + 719_468;
    let (era, day) = (z / 146_097, z % 146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let date = day - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    let year = year + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{date:02}T{:02}:{:02}:{:02}.{:03}Z",
        rest / 3600,
        rest / 60 % 60,
        rest % 60,
        at.subsec_millis()
    )
}

// ---- Models ----

/// The engine's name for a model without the part that says it's from Ollama's
/// folder, so that apps find their models under the names they know.
fn shown(m: &Installed) -> &str {
    match m.from_ollama {
        true => m.name.strip_prefix("ollama/").unwrap_or(&m.name),
        false => &m.name,
    }
}

fn local(app: &App, name: &str) -> Option<Installed> {
    let hub = &app.engine.as_ref()?.hub;
    let name = name.strip_prefix("local/").unwrap_or(name);
    hub.find(name)
        .or_else(|| hub.find(&format!("ollama/{name}")))
        .or_else(|| hub.find(&format!("ollama/{name}:latest")))
}

/// Where a model can be had, in the order to try.
async fn places(app: &App, name: &str) -> Vec<(String, String)> {
    let short = name.strip_suffix(":latest").unwrap_or(name);
    if !app.cfg.aliases.contains_key(short)
        && let Some(m) = local(app, name)
    {
        return vec![(LOCAL.into(), m.name)];
    }
    let found = models::find(app, name).await;
    match found.is_empty() {
        true => models::find(app, short).await,
        false => found,
    }
}

fn parameter_size(n: u64) -> String {
    match n {
        1_000_000_000.. => format!("{:.1}B", n as f64 / 1e9),
        1_000_000.. => format!("{:.2}M", n as f64 / 1e6),
        n => n.to_string(),
    }
}

/// What a model that was made stands on, the way apps know it.
fn below(m: &Installed) -> Option<&str> {
    let from = m.made.as_ref()?.from.as_str();
    Some(from.strip_prefix("ollama/").unwrap_or(from))
}

fn details(a: &About) -> Value {
    json!({"parent_model": "", "format": "gguf", "family": a.family, "families": [a.family],
        "parameter_size": parameter_size(a.parameters), "quantization_level": a.quant,
        "context_length": a.context, "embedding_length": a.width})
}

fn abilities(a: &About) -> Value {
    if a.embeds {
        return json!(["embedding"]);
    }
    let mut out = vec!["completion"];
    out.extend(a.tools.then_some("tools"));
    out.extend(a.thinks.then_some("thinking"));
    out.extend(a.sees.then_some("vision"));
    out.extend(a.hears.then_some("audio"));
    out.extend(a.fills.then_some("insert"));
    json!(out)
}

/// Reading about a model for the first time takes a moment on a slow disk.
async fn about(app: &App, all: Vec<Installed>) -> Vec<(Installed, Arc<About>)> {
    let Some(engine) = app.engine.clone() else {
        return vec![];
    };
    let read = move || {
        all.into_iter()
            .map(|m| (engine.hub.about(&m), m))
            .map(|(a, m)| (m, a))
            .collect()
    };
    tokio::task::spawn_blocking(read).await.unwrap_or_default()
}

/// GET /api/tags
pub async fn tags(State(app): State<Arc<App>>) -> Json<Value> {
    let all = app.engine.as_ref().map(|e| e.hub.installed());
    let all = about(&app, all.unwrap_or_default()).await;
    let mut out = vec![];
    for (m, a) in &all {
        let mut one = json!({"name": shown(m), "model": shown(m), "modified_at": time(m.modified),
            "size": m.bytes, "digest": m.digest, "details": details(a), "capabilities": abilities(a)});
        if let Some(from) = below(m) {
            one["details"]["parent_model"] = json!(from);
        }
        out.push(one);
    }
    let mut others: Vec<String> = app
        .cfg
        .aliases
        .keys()
        .map(|a| format!("{a}:latest"))
        .collect();
    for p in app.models.providers(&app).await.iter() {
        let names = p.models.iter().map(|m| format!("{}/{m}", p.name));
        others.extend(names.filter(|n| p.name != LOCAL && !all.iter().any(|(m, _)| m.name == *n)));
    }
    for name in others {
        let digest = crate::engine::hub::hex(&Sha256::digest(&name));
        out.push(
            json!({"name": name, "model": name, "modified_at": time(SystemTime::now()),
            "size": 0, "digest": digest, "details": details(&About::default())}),
        );
    }
    Json(json!({"models": out}))
}

/// POST /api/show
pub async fn show(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    let body = read(&body)?;
    let name = name_in(&body)?;
    let places = places(&app, name).await;
    let Some((provider, model)) = places.first() else {
        return Err(missing(&app, name).await);
    };
    let found = match provider.as_str() {
        LOCAL => about(&app, local(&app, model).into_iter().collect())
            .await
            .pop(),
        _ => None,
    };
    let Some((m, a)) = found else {
        // Elsewhere, so little is known about it.
        return Ok(
            Json(json!({"modelfile": "", "parameters": "", "template": "",
            "details": details(&About::default()), "model_info": {},
            "capabilities": ["completion", "tools"], "modified_at": time(SystemTime::now())}))
            .into_response(),
        );
    };
    let mut parameters = vec![];
    for (k, v) in &m.extras.settings {
        let list = match v {
            Value::Array(a) => a.clone(),
            v => vec![v.clone()],
        };
        parameters.extend(list.iter().map(|v| format!("{k:<30} {v}")));
    }
    let mut out = json!({"modelfile": custom::write_modelfile(below(&m).unwrap_or(shown(&m)), &m.extras),
        "parameters": parameters.join("\n"), "template": a.template, "details": details(&a),
        "model_info": a.info, "capabilities": abilities(&a), "modified_at": time(m.modified)});
    if let Some(system) = &m.extras.system {
        out["system"] = json!(system);
    }
    if !m.extras.messages.is_empty() {
        out["messages"] = json!(m.extras.messages);
    }
    if let Some(from) = below(&m) {
        out["details"]["parent_model"] = json!(from);
    }
    Ok(Json(out).into_response())
}

/// GET /api/ps
pub async fn ps(State(app): State<Arc<App>>) -> Json<Value> {
    let status = app.engine.as_ref().map(|e| e.status()).unwrap_or_default();
    let loaded = status.loaded.and_then(|name| local(&app, &name));
    let loaded = about(&app, loaded.into_iter().collect()).await;
    let forever = SystemTime::now() + Duration::from_secs(100 * 365 * 86_400);
    let until = status
        .until
        .and_then(|s| UNIX_EPOCH.checked_add(Duration::from_secs(s)))
        .map_or(forever, |t| t.min(forever));
    let list: Vec<Value> = loaded
        .iter()
        .map(|(m, a)| {
            json!({"name": shown(m), "model": shown(m), "size": m.bytes, "digest": m.digest,
                "details": details(a), "expires_at": time(until),
                "size_vram": m.bytes - away(m.bytes, status.in_ram, status.layers),
                "context_length": status.context})
        })
        .collect();
    Json(json!({"models": list}))
}

/// GET /api/version
pub async fn version() -> Json<Value> {
    Json(json!({"version": VERSION, "rust_gateway": env!("CARGO_PKG_VERSION")}))
}

/// What this can't do.
pub async fn unsupported() -> Response {
    let why = "Crabbo doesn't support this part of Ollama's API";
    fail(StatusCode::NOT_IMPLEMENTED, why)
}

/// POST /api/create: a model with its own instructions and settings.
pub async fn create(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    let body = read(&body)?;
    let bad = |why: String| fail(StatusCode::BAD_REQUEST, why);
    let name = name_in(&body)?;
    let Some(engine) = &app.engine else {
        return Err(bad("the engine is turned off".into()));
    };
    let (extras, left) = custom::wishes(&body).map_err(|e| bad(format!("{e:#}")))?;
    let from = body["from"].as_str().unwrap_or_default().trim();
    if from.is_empty() {
        let why = "\"from\" is missing: the model to make this one of";
        return Err(bad(why.into()));
    }
    let base = local(&app, from);
    let file = std::path::Path::new(from);
    // Paths of other computers could send this one's sign-in there.
    let here = file.is_absolute() && !from.starts_with("\\\\") && !from.starts_with("//");
    if base.is_none() && !here {
        return Err(missing(&app, from).await);
    }
    not_short(&app, name)?;
    let made = engine.hub.make(name, base.as_ref(), file, extras);
    made.map_err(|e| bad(format!("{e:#}")))?;
    app.models.forget().await;
    if body["stream"] == false {
        return Ok(Json(json!({"status": "success", "left_out": left})).into_response());
    }
    let left = left
        .iter()
        .map(|l| json!({"status": format!("left out: {l}")}));
    let news: Vec<Value> = left.chain([json!({"status": "success"})]).collect();
    Ok(lines(stream::iter(news)))
}

/// Refuses names that mean something else already.
fn not_short(app: &App, name: &str) -> Result<(), Response> {
    let short = name.strip_suffix(":latest").unwrap_or(name);
    match app.cfg.aliases.contains_key(short) {
        true => Err(fail(
            StatusCode::BAD_REQUEST,
            format!("{short} is a short name in gateway.toml. Choose another"),
        )),
        false => Ok(()),
    }
}

/// POST /api/copy: the same model under another name.
pub async fn copy(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    let body = read(&body)?;
    let bad = |why: String| fail(StatusCode::BAD_REQUEST, why);
    let (Some(from), Some(to)) = (body["source"].as_str(), body["destination"].as_str()) else {
        return Err(bad("source and destination are required".into()));
    };
    let (Some(engine), Some(base)) = (&app.engine, local(&app, from)) else {
        return Err(missing(&app, from).await);
    };
    not_short(&app, to)?;
    let made = engine
        .hub
        .make(to, Some(&base), "".as_ref(), Default::default());
    made.map_err(|e| bad(format!("{e:#}")))?;
    app.models.forget().await;
    Ok(StatusCode::OK.into_response())
}

/// DELETE /api/delete
pub async fn delete(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    let body = read(&body)?;
    let name = name_in(&body)?;
    let (Some(engine), Some(m)) = (&app.engine, local(&app, name)) else {
        return Err(missing(&app, name).await);
    };
    let result = engine.remove(&m.name).await;
    app.models.forget().await;
    match result {
        Ok(()) => Ok(StatusCode::OK.into_response()),
        Err(e) => Err(fail(StatusCode::FORBIDDEN, format!("{e:#}"))),
    }
}

fn lines(values: impl futures_util::Stream<Item = Value> + Send + 'static) -> Response {
    let body = values.map(|v| Ok::<_, std::convert::Infallible>(format!("{v}\n")));
    let kind = [(header::CONTENT_TYPE, "application/x-ndjson")];
    (kind, Body::from_stream(body)).into_response()
}

/// Stops a download when the app that asked for it goes away, as Ollama does.
/// It carries on from there the next time.
struct Download {
    app: Arc<App>,
    name: String,
    done: bool,
}

impl Drop for Download {
    fn drop(&mut self) {
        if let (false, Some(e)) = (self.done, &self.app.engine) {
            e.hub.cancel(&self.name);
        }
    }
}

/// POST /api/pull
pub async fn pull(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    let body = read(&body)?;
    let name = name_in(&body)?.to_string();
    let whole = body["stream"] == false;
    let success = json!({"status": "success"});
    let Some(engine) = app.engine.clone() else {
        return Err(fail(StatusCode::BAD_REQUEST, "the engine is turned off"));
    };
    if local(&app, &name).is_some() {
        return Ok(match whole {
            true => Json(success).into_response(),
            false => lines(stream::iter([
                json!({"status": "pulling manifest"}),
                success,
            ])),
        });
    }
    if parse_name(&name).is_err() {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            format!(
                "\"{name}\" isn't installed. Crabbo installs models from Hugging Face, by names such as Qwen/Qwen3-4B-GGUF:Q4_K_M. Search for it on the Models page of the app or the dashboard"
            ),
        ));
    }
    let mut guard = Download {
        app: app.clone(),
        name: name.clone(),
        done: false,
    };
    let (hub, wanted) = (engine.clone(), name.clone());
    let mut work = tokio::spawn(async move { hub.hub.pull(&wanted).await });
    if whole {
        let result = work.await;
        guard.done = true;
        app.models.forget().await;
        return match result {
            Ok(Ok(_)) => Ok(Json(success).into_response()),
            Ok(Err(e)) => Err(fail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"))),
            Err(_) => Err(fail(StatusCode::INTERNAL_SERVER_ERROR, "it crashed")),
        };
    }
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    tokio::spawn(async move {
        // All of it moves in here, to be dropped when this ends and not before.
        let mut guard = guard;
        let mut last = json!({"status": "pulling manifest"});
        let mut news = Some(last.clone());
        loop {
            if let Some(v) = news.take()
                && tx.send(v).await.is_err()
            {
                return; // the app has gone
            }
            tokio::select! {
                result = &mut work => {
                    guard.done = true;
                    app.models.forget().await;
                    let end = match result {
                        Ok(Ok(_)) => json!({"status": "success"}),
                        Ok(Err(e)) => json!({"error": format!("{e:#}")}),
                        Err(_) => json!({"error": "it crashed"}),
                    };
                    let _ = tx.send(end).await;
                    return;
                }
                () = tx.closed() => return,
                () = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
            let now = engine.hub.pulls.lock().unwrap().get(&name).cloned();
            let now = match now {
                Some(p) if p.state == "downloading" => {
                    // Apps add up what they see for each digest.
                    let digest =
                        format!("sha256:{}", crate::engine::hub::hex(&Sha256::digest(&name)));
                    json!({"status": format!("pulling {}", &digest[7..19]), "digest": digest,
                        "total": p.total, "completed": p.done})
                }
                Some(p) if p.state == "checking" => json!({"status": "verifying sha256 digest"}),
                _ => continue,
            };
            if now != last {
                last = now.clone();
                news = Some(now);
            }
        }
    });
    Ok(lines(stream::unfold(rx, |mut rx| async {
        rx.recv().await.map(|v| (v, rx))
    })))
}

// ---- Chats ----

/// Ollama's messages the way OpenAI writes them.
fn messages(list: &[Value]) -> Vec<Value> {
    // Calls that haven't been answered yet: name and id.
    let mut open: Vec<(String, String)> = vec![];
    let mut count = 0;
    let mut out = vec![];
    for m in list {
        let mut to = json!({"role": m["role"]});
        let text = m["content"].as_str().unwrap_or_default();
        to["content"] = match m["images"].as_array().filter(|i| !i.is_empty()) {
            None => json!(text),
            Some(images) => {
                // Pictures come first, as with Ollama.
                let images = images.iter().filter_map(Value::as_str);
                let parts = images.map(|i| {
                    let kind = match i {
                        i if i.starts_with("/9j/") => "jpeg",
                        i if i.starts_with("UklGR") => "webp",
                        _ => "png",
                    };
                    let url = format!("data:image/{kind};base64,{i}");
                    json!({"type": "image_url", "image_url": {"url": url}})
                });
                let text = json!({"type": "text", "text": text});
                json!(parts.chain([text]).collect::<Vec<_>>())
            }
        };
        if let Some(t) = m["thinking"].as_str().filter(|t| !t.is_empty()) {
            to["reasoning"] = json!(t);
        }
        if let Some(calls) = m["tool_calls"].as_array().filter(|c| !c.is_empty()) {
            let mut list = vec![];
            for c in calls {
                count += 1;
                let id = c["id"].as_str().map(String::from);
                let id = id.unwrap_or(format!("call_{count}"));
                let f = &c["function"];
                let args = match &f["arguments"] {
                    Value::String(s) => s.clone(),
                    Value::Null => "{}".into(),
                    v => v.to_string(),
                };
                open.push((f["name"].as_str().unwrap_or_default().into(), id.clone()));
                list.push(json!({"id": id, "type": "function",
                    "function": {"name": f["name"], "arguments": args}}));
            }
            to["tool_calls"] = json!(list);
        }
        if m["role"] == "tool" {
            let name = m["tool_name"].as_str().or(m["name"].as_str());
            let at = open.iter().position(|(n, _)| Some(n.as_str()) == name);
            let known = m["tool_call_id"].as_str().map(String::from);
            let next = (!open.is_empty()).then(|| open.remove(at.unwrap_or(0)));
            let id = known.or(next.map(|(_, id)| id));
            to["tool_call_id"] = json!(id.unwrap_or("call_0".into()));
            if let Some(name) = name {
                to["name"] = json!(name);
            }
        }
        out.push(to);
    }
    out
}

/// The whole request as OpenAI writes it. What only the engine understands is
/// under `engine`, and isn't sent to others.
fn request(b: &Value, chat: bool) -> Result<(&'static str, Value), Response> {
    let bad = |m: &str| Err(fail(StatusCode::BAD_REQUEST, m));
    let given = |k: &str| b[k].as_str().is_some_and(|t| !t.is_empty());
    let mut out = json!({"stream": true, "stream_options": {"include_usage": true}});
    let mut path = "chat/completions";
    if chat {
        let list = b["messages"].as_array().map_or(&[][..], Vec::as_slice);
        out["messages"] = json!(messages(list));
        if let Some(tools) = b["tools"].as_array().filter(|t| !t.is_empty()) {
            out["tools"] = json!(tools);
        }
    } else {
        if given("template") {
            return bad(
                "Crabbo uses the model's own template. Leave out \"template\", or set \"raw\"",
            );
        }
        if given("suffix") {
            path = "completions";
            out["prompt"] = b["prompt"].clone();
            out["suffix"] = b["suffix"].clone();
        } else if b["raw"] == true {
            path = "completions";
            out["prompt"] = b["prompt"].clone();
        } else {
            let user = json!({"role": "user", "content": b["prompt"], "images": b["images"]});
            let system = json!({"role": "system", "content": b["system"]});
            let list = match given("system") {
                true => vec![system, user],
                false => vec![user],
            };
            out["messages"] = json!(messages(&list));
        }
    }
    match &b["format"] {
        Value::Null => {}
        Value::String(s) if s.is_empty() => {}
        Value::String(s) if s == "json" => out["response_format"] = json!({"type": "json_object"}),
        v if v.is_object() => {
            out["response_format"] =
                json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": v}});
        }
        _ => return bad("format must be \"json\" or a JSON schema"),
    }
    let o = &b["options"];
    for k in [
        "temperature",
        "top_p",
        "seed",
        "stop",
        "presence_penalty",
        "frequency_penalty",
    ] {
        if !o[k].is_null() {
            out[k] = o[k].clone();
        }
    }
    // Below zero means no limit.
    if let Some(n) = o["num_predict"].as_i64().filter(|n| *n > 0) {
        out["max_tokens"] = json!(n);
    }
    let mut engine = Map::new();
    for k in ["top_k", "min_p", "repeat_penalty", "num_ctx"] {
        if !o[k].is_null() {
            engine.insert(k.into(), o[k].clone());
        }
    }
    // Ollama lets models think unless told not to. "low" and so on count as yes.
    engine.insert("think".into(), json!(b["think"] != false));
    if b["think"].is_string() {
        engine.insert("reasoning_effort".into(), b["think"].clone());
    }
    engine.insert("keep_alive".into(), b["keep_alive"].clone());
    out["engine"] = Value::Object(engine);
    Ok((path, out))
}

/// Turns an OpenAI-style stream into Ollama's.
struct Turn {
    model: String,
    chat: bool,
    start: Instant,
    first: Option<Instant>,
    buf: Vec<u8>,
    streamed: bool,
    calls: BTreeMap<u64, [String; 3]>,
    reason: Option<String>,
    usage: Value,
    timings: Value,
    failed: bool,
}

impl Turn {
    fn new(model: &str, chat: bool) -> Self {
        Self {
            model: model.into(),
            chat,
            start: Instant::now(),
            first: None,
            buf: vec![],
            streamed: false,
            calls: BTreeMap::new(),
            reason: None,
            usage: Value::Null,
            timings: Value::Null,
            failed: false,
        }
    }

    fn line(&self, text: &str, thinking: &str, calls: Vec<Value>, done: bool) -> Value {
        let mut out = json!({"model": self.model, "created_at": time(SystemTime::now())});
        let mut message = json!({"role": "assistant", "content": text});
        if !thinking.is_empty() {
            message["thinking"] = json!(thinking);
        }
        if !calls.is_empty() {
            message["tool_calls"] = json!(calls);
        }
        if self.chat {
            out["message"] = message;
        } else {
            out["response"] = json!(text);
            if !thinking.is_empty() {
                out["thinking"] = json!(thinking);
            }
        }
        out["done"] = json!(done);
        out
    }

    fn feed(&mut self, chunk: &[u8]) -> Vec<Value> {
        self.buf.extend_from_slice(chunk);
        let mut out = vec![];
        while let Some(end) = self.buf.iter().position(|b| *b == b'\n') {
            if !self.streamed && !self.buf.trim_ascii_start().starts_with(b"data:") {
                // Comments and event names, or an answer that isn't streamed.
                if self.buf.trim_ascii_start().starts_with(b"{") {
                    break;
                }
            }
            let line: Vec<u8> = self.buf.drain(..=end).collect();
            let Some(data) = line.trim_ascii().strip_prefix(b"data:") else {
                continue;
            };
            self.streamed = true;
            if let Ok(v) = serde_json::from_slice(data) {
                self.event(&v, &mut out);
            }
        }
        out
    }

    fn event(&mut self, v: &Value, out: &mut Vec<Value>) {
        if self.failed {
            return;
        }
        if !v["error"].is_null() {
            self.failed = true;
            out.push(json!({"error": message_of(v)}));
            return;
        }
        for (k, to) in [("usage", &mut self.usage), ("timings", &mut self.timings)] {
            if v[k].is_object() {
                *to = v[k].clone();
            }
        }
        let choice = &v["choices"][0];
        if let Some(r) = choice["finish_reason"].as_str() {
            self.reason = Some(r.into());
        }
        let part = match &choice["delta"] {
            Value::Null => &choice["message"],
            d => d,
        };
        let text = part["content"].as_str().or(choice["text"].as_str());
        let thinking = part["reasoning"]
            .as_str()
            .or(part["reasoning_content"].as_str());
        let (text, thinking) = (text.unwrap_or_default(), thinking.unwrap_or_default());
        for (i, c) in part["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let at = c["index"].as_u64().unwrap_or(i as u64);
            let [id, name, args] = self.calls.entry(at).or_default();
            let f = &c["function"];
            for (to, from) in [(id, &c["id"]), (name, &f["name"]), (args, &f["arguments"])] {
                *to += from.as_str().unwrap_or_default();
            }
        }
        if !text.is_empty() || !thinking.is_empty() {
            self.first.get_or_insert_with(Instant::now);
            out.push(self.line(text, thinking, vec![], false));
        }
    }

    /// The rest, once the answer has ended.
    fn finish(&mut self) -> Vec<Value> {
        let mut out = vec![];
        if !self.streamed
            && let Ok(v) = serde_json::from_slice(&self.buf)
        {
            self.event(&v, &mut out);
        }
        if self.failed {
            return out;
        }
        let Some(reason) = &self.reason else {
            out.push(json!({"error": "the answer broke off"}));
            return out;
        };
        let calls: Vec<Value> = self
            .calls
            .values()
            .enumerate()
            .map(|(i, [id, name, args])| {
                let args = serde_json::from_str(args).unwrap_or(json!({}));
                json!({"id": id, "function": {"index": i, "name": name, "arguments": args}})
            })
            .collect();
        if !calls.is_empty() {
            out.push(self.line("", "", calls, false));
        }
        let mut end = self.line("", "", vec![], true);
        end["done_reason"] = json!(if reason == "length" { "length" } else { "stop" });
        // The engine says how long each part took. For others this is a guess.
        let all = self.start.elapsed();
        let first = self.first.map_or(all, |f| f - self.start);
        let took = |k: &str, guess: Duration| match self.timings[k].as_f64() {
            Some(ms) => (ms * 1e6) as u64,
            None => guess.as_nanos() as u64,
        };
        let count = |k: &str| self.usage[k].as_u64().unwrap_or(0);
        let known = &self.usage["prompt_tokens_details"]["cached_tokens"];
        end["total_duration"] = json!(all.as_nanos() as u64);
        end["load_duration"] = json!(took("load_ms", Duration::ZERO));
        end["prompt_eval_count"] = json!(count("prompt_tokens"));
        end["prompt_eval_cached_count"] = json!(known.as_u64().unwrap_or(0));
        end["prompt_eval_duration"] = json!(took("prompt_ms", first));
        end["eval_count"] = json!(count("completion_tokens"));
        // Not from Ollama: what the chat has room for, if known.
        if count("context_length") > 0 {
            end["context_length"] = json!(count("context_length"));
        }
        end["eval_duration"] = json!(took("predicted_ms", all - first));
        out.push(end);
        out
    }

    /// All parts of an answer as one.
    fn whole(&self, parts: Vec<Value>) -> Reply {
        let (mut text, mut thinking, mut calls) = (String::new(), String::new(), vec![]);
        let mut end = Value::Null;
        for p in parts {
            if let Some(e) = p["error"].as_str() {
                return Err(fail(StatusCode::INTERNAL_SERVER_ERROR, e));
            }
            let m = if self.chat { &p["message"] } else { &p };
            text += m["content"]
                .as_str()
                .or(m["response"].as_str())
                .unwrap_or("");
            thinking += m["thinking"].as_str().unwrap_or("");
            calls.extend(m["tool_calls"].as_array().into_iter().flatten().cloned());
            end = p;
        }
        let mut out = self.line(&text, thinking.trim_end(), calls, true);
        for (k, v) in end.as_object().into_iter().flatten() {
            if out[k].is_null() {
                out[k] = v.clone();
            }
        }
        Ok(Json(out).into_response())
    }
}

/// What went wrong, from the ways servers write it.
fn message_of(v: &Value) -> String {
    let e = &v["error"];
    let text = e["message"]
        .as_str()
        .or(e.as_str())
        .or(v["message"].as_str());
    text.map_or_else(|| v.to_string(), String::from)
}

async fn collect(answer: &mut Answer) -> Result<Vec<u8>> {
    let mut out = vec![];
    while let Some(chunk) = answer.body.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok(out)
}

/// Sends a request on, with errors the way Ollama writes them.
async fn send(app: &App, path: &str, name: &str, body: Value) -> Result<Answer, Response> {
    let places = places(app, name).await;
    if places.is_empty() {
        return Err(missing(app, name).await);
    }
    let routed = models::route(app, path, name, places, body).await;
    let mut answer = routed.map_err(|(status, m)| fail(status, m))?;
    if answer.status.is_success() {
        return Ok(answer);
    }
    let text = collect(&mut answer).await.unwrap_or_default();
    let message = match serde_json::from_slice(&text) {
        Ok(v) => message_of(&v),
        Err(_) => String::from_utf8_lossy(&text).chars().take(500).collect(),
    };
    Err(fail(answer.status, message))
}

/// POST /api/chat
pub async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    talk(&app, &body, true).await
}

/// POST /api/generate
pub async fn generate(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    talk(&app, &body, false).await
}

async fn talk(app: &App, body: &Bytes, chat: bool) -> Reply {
    let body = read(body)?;
    let name = name_in(&body)?;
    let mut turn = Turn::new(name, chat);
    let empty = match chat {
        true => body["messages"].as_array().is_none_or(Vec::is_empty),
        false => body["prompt"].as_str().is_none_or(str::is_empty),
    };
    if empty {
        let reason = prepare(app, name, &body).await?;
        let mut done = turn.line("", "", vec![], true);
        done["done_reason"] = json!(reason);
        return Ok(Json(done).into_response());
    }
    let (path, request) = request(&body, chat)?;
    let mut answer = send(app, path, name, request).await?;
    if body["stream"] == false {
        let mut parts = vec![];
        while let Some(chunk) = answer.body.next().await {
            let Ok(chunk) = chunk else { break };
            parts.extend(turn.feed(&chunk));
        }
        parts.extend(turn.finish());
        return turn.whole(parts);
    }
    let parts = stream::unfold(Some((answer.body, turn)), |state| async {
        let (mut body, mut turn) = state?;
        Some(match body.next().await {
            Some(Ok(chunk)) => (turn.feed(&chunk), Some((body, turn))),
            _ => (turn.finish(), None),
        })
    });
    Ok(lines(parts.flat_map(stream::iter)))
}

/// A request without words only loads a model, or lets go of it.
async fn prepare(app: &App, name: &str, body: &Value) -> Result<&'static str, Response> {
    let bad = |e: anyhow::Error| fail(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let broken = |e: anyhow::Error| fail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"));
    let keep = keep_alive(&body["keep_alive"]).map_err(bad)?;
    let places = places(app, name).await;
    let away = keep.is_some_and(|k| k.is_zero());
    let reason = if away { "unload" } else { "load" };
    match (places.first(), &app.engine) {
        (None, _) => return Err(missing(app, name).await),
        (Some((provider, model)), Some(engine)) if provider == LOCAL => {
            if !away {
                let room = body["options"]["num_ctx"].as_u64().unwrap_or(0);
                let load = engine.prepare(model, room as usize, keep).await;
                load.map_err(broken)?;
            } else if engine.status().loaded.as_ref() == Some(model) {
                engine.unload().await.map_err(broken)?;
            }
        }
        // Others see to that themselves.
        _ => {}
    }
    Ok(reason)
}

async fn vectors(app: &App, name: &str, body: Value) -> Result<(Vec<Value>, u64), Response> {
    let mut answer = send(app, "embeddings", name, body).await?;
    let odd = || fail(StatusCode::BAD_GATEWAY, "the model gave no embeddings");
    let text = collect(&mut answer).await.map_err(|_| odd())?;
    let v: Value = serde_json::from_slice(&text).map_err(|_| odd())?;
    let list = v["data"].as_array().ok_or_else(odd)?;
    let tokens = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    Ok((
        list.iter().map(|d| d["embedding"].clone()).collect(),
        tokens,
    ))
}

/// POST /api/embed
pub async fn embed(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    let (start, body) = (Instant::now(), read(&body)?);
    let name = name_in(&body)?;
    let mut ask = json!({"input": body["input"]});
    if !body["dimensions"].is_null() {
        ask["dimensions"] = body["dimensions"].clone();
    }
    ask["engine"] = json!({"truncate": body["truncate"].as_bool().unwrap_or(true)});
    let (list, tokens) = vectors(&app, name, ask).await?;
    Ok(Json(json!({"model": name, "embeddings": list,
        "total_duration": start.elapsed().as_nanos() as u64, "load_duration": 0,
        "prompt_eval_count": tokens}))
    .into_response())
}

/// POST /api/embeddings, the older way
pub async fn embeddings(State(app): State<Arc<App>>, body: Bytes) -> Reply {
    let body = read(&body)?;
    // The older way never evened out the vectors.
    let ask = json!({"input": body["prompt"], "engine": {"raw": true}});
    let (mut list, _) = vectors(&app, name_in(&body)?, ask).await?;
    Ok(Json(json!({"embedding": list.pop()})).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_times() {
        for (secs, want) in [
            (0, "1970-01-01T00:00:00.000Z"),
            (951_782_400, "2000-02-29T00:00:00.000Z"),
            (1_798_288_924, "2026-12-26T12:42:04.000Z"),
            (4_107_542_400, "2100-03-01T00:00:00.000Z"),
        ] {
            assert_eq!(time(UNIX_EPOCH + Duration::from_secs(secs)), want);
        }
    }

    #[test]
    fn rewrites_messages() {
        let out = messages(&[
            json!({"role": "user", "content": "hi", "images": ["/9j/x"]}),
            json!({"role": "assistant", "content": "", "thinking": "hm", "tool_calls": [
                {"function": {"name": "a", "arguments": {"x": 1}}},
                {"function": {"name": "b", "arguments": {}}}]}),
            json!({"role": "tool", "tool_name": "b", "content": "2"}),
            json!({"role": "tool", "content": "1"}),
        ]);
        let url = &out[0]["content"][0]["image_url"]["url"];
        assert_eq!(url, "data:image/jpeg;base64,/9j/x");
        assert_eq!(out[1]["reasoning"], "hm");
        assert_eq!(
            out[1]["tool_calls"][0]["function"]["arguments"],
            "{\"x\":1}"
        );
        assert_eq!(out[2]["tool_call_id"], "call_2");
        assert_eq!(out[3]["tool_call_id"], "call_1");
    }

    #[test]
    fn rewrites_requests() {
        let b = json!({"prompt": "p", "system": "s", "think": "low", "format": {"type": "object"},
            "keep_alive": "5m", "options": {"num_predict": -1, "top_k": 3, "num_ctx": 9000, "stop": ["x"]}});
        let (path, r) = request(&b, false).unwrap();
        assert_eq!(path, "chat/completions");
        assert_eq!(r["messages"][0]["content"], "s");
        assert!(r["max_tokens"].is_null() && r["top_k"].is_null());
        assert_eq!(r["response_format"]["type"], "json_schema");
        assert_eq!(
            r["engine"],
            json!({"top_k": 3, "num_ctx": 9000, "think": true, "reasoning_effort": "low", "keep_alive": "5m"})
        );
        let (path, r) =
            request(&json!({"prompt": "p", "raw": true, "think": false}), false).unwrap();
        assert_eq!((path, &r["prompt"]), ("completions", &json!("p")));
        assert_eq!(r["engine"]["think"], false);
        let (path, r) = request(&json!({"prompt": "p", "suffix": "x"}), false).unwrap();
        assert_eq!((path, &r["suffix"]), ("completions", &json!("x")));
    }

    #[test]
    fn counts_what_is_away() {
        assert_eq!(away(100, 0, Some([4, 4])), 0);
        assert_eq!(away(100, 200, Some([1, 4])), 75);
        assert_eq!(away(100, 40, Some([1, 4])), 40);
    }

    #[test]
    fn rewrites_streams_in_any_pieces() {
        let sse = concat!(
            ": hello\n\n",
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"hm\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"é\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\":1}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4},\"timings\":{\"load_ms\":1.5}}\n\n",
            "data: [DONE]\n\n"
        );
        for size in [1, 7, 10_000] {
            let mut t = Turn::new("m", true);
            let mut out: Vec<Value> = sse
                .as_bytes()
                .chunks(size)
                .flat_map(|c| t.feed(c))
                .collect();
            out.extend(t.finish());
            assert_eq!(out.len(), 4, "{out:?}");
            assert_eq!(out[0]["message"]["thinking"], "hm");
            assert_eq!(out[1]["message"]["content"], "é");
            let call = &out[2]["message"]["tool_calls"][0]["function"];
            assert_eq!(call["arguments"], json!({"a": 1}));
            assert_eq!(
                (&out[3]["done"], &out[3]["done_reason"]),
                (&json!(true), &json!("stop"))
            );
            assert_eq!(out[3]["eval_count"], 4);
            assert_eq!(out[3]["load_duration"], 1_500_000);
        }
        // Some answer in one go even when asked to stream.
        let mut t = Turn::new("m", false);
        let whole = br#"{"choices":[{"text":"yo","finish_reason":"length"}],
            "usage":{"prompt_tokens":1}}"#;
        assert!(t.feed(whole).is_empty());
        let out = t.finish();
        assert_eq!(
            (&out[0]["response"], &out[1]["done_reason"]),
            (&json!("yo"), &json!("length"))
        );
        let mut t = Turn::new("m", true);
        t.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n");
        assert_eq!(t.finish()[0]["error"], "the answer broke off");
    }
}
