//! The engine's OpenAI-style answers, and the routes to install and remove models.

use super::{Engine, Event, Times, chat::Piece};
use crate::{
    App,
    models::{Answer, error},
};
use anyhow::Result;
use axum::{
    Json,
    extract::{Query, State},
    http::{HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, prelude::BASE64_STANDARD};
use futures_util::{StreamExt, stream};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn answer(status: StatusCode, body: Value) -> Answer {
    Answer {
        status,
        content_type: Some(HeaderValue::from_static("application/json")),
        retry_after: None,
        target: String::new(),
        body: stream::iter([Ok(body.to_string().into())]).boxed(),
    }
}

fn problem(status: StatusCode, message: String) -> Answer {
    let body =
        json!({"error": {"message": message, "type": "engine_error", "code": status.as_u16()}});
    answer(status, body)
}

struct Shape {
    id: String,
    created: u64,
    model: String,
    chat: bool,
    calls: usize,
}

impl Shape {
    fn wrap(&self, stream: bool, choice: Value) -> Value {
        let object = match (self.chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        json!({"id": self.id, "object": object, "created": self.created, "model": self.model, "choices": [choice]})
    }

    /// One streamed piece.
    fn chunk(&mut self, piece: Piece) -> Value {
        let delta = match piece {
            Piece::Text(t) if !self.chat => {
                return self.wrap(true, json!({"index": 0, "text": t, "finish_reason": null}));
            }
            Piece::Text(t) => json!({"content": t}),
            Piece::Thinking(t) => json!({"reasoning": t}),
            Piece::Tool(name, arguments) => {
                let mut call = self.call(name, arguments);
                call["index"] = json!(self.calls - 1);
                json!({"tool_calls": [call]})
            }
        };
        self.wrap(
            true,
            json!({"index": 0, "delta": delta, "finish_reason": null}),
        )
    }

    fn call(&mut self, name: String, arguments: String) -> Value {
        self.calls += 1;
        json!({"id": format!("call_{}_{}", self.created, self.calls), "type": "function",
            "function": {"name": name, "arguments": arguments}})
    }
}

/// Adds the counts, and how long each part took.
fn count(body: &mut Value, tokens_in: usize, tokens_out: usize, times: Times) {
    let ms = |d: Duration| (d.as_secs_f64() * 1e6).round() / 1e3;
    body["usage"] = json!({"prompt_tokens": tokens_in, "completion_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
        "prompt_tokens_details": {"cached_tokens": times.known},
        "context_length": times.context});
    body["timings"] = json!({"load_ms": ms(times.load), "prompt_ms": ms(times.prompt),
        "predicted_ms": ms(times.reply)});
}

impl Engine {
    /// Same job as sending a request to an HTTP provider.
    pub async fn answer(&self, path: &str, body: &Value) -> Result<Answer> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let name = body["model"].as_str().unwrap_or_default();
        if path == "embeddings" {
            return self.vectors(name, body).await;
        }
        if self.embeds(name) {
            let why = format!("\"{name}\" makes embeddings and does not support chat");
            return Ok(problem(StatusCode::BAD_REQUEST, why));
        }
        let request = match self.request(name, path, body) {
            Ok(r) => r,
            Err(e) => return Ok(problem(StatusCode::BAD_REQUEST, format!("{e:#}"))),
        };
        let (streaming, with_usage) = (request.stream, request.usage);
        let model = body["model"].as_str().unwrap_or_default().to_string();
        let mut events = self.start(&model, request)?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let mut shape = Shape {
            id: format!("local-{}", NEXT.fetch_add(1, Relaxed)),
            created: now.map_or(0, |d| d.as_secs()),
            model,
            chat: path != "completions",
            calls: 0,
        };

        // Loading and prompt problems get a proper error status.
        match events.recv().await {
            Some(Event::Started) => {}
            Some(Event::Refused(m)) => return Ok(problem(StatusCode::BAD_REQUEST, m)),
            Some(Event::Failed(m)) => return Ok(problem(StatusCode::INTERNAL_SERVER_ERROR, m)),
            _ => {
                return Ok(problem(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "the engine stopped".into(),
                ));
            }
        }

        if streaming {
            let mut first = shape.chat.then(|| {
                let role = json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null});
                shape.wrap(true, role)
            });
            let lines = stream::poll_fn(move |cx| {
                if let Some(v) = first.take() {
                    return std::task::Poll::Ready(Some(vec![v]));
                }
                events.poll_recv(cx).map(|e| {
                    Some(match e? {
                        Event::Piece(p) => vec![shape.chunk(p)],
                        Event::Done {
                            reason,
                            tokens_in,
                            tokens_out,
                            times,
                        } => {
                            let mut end = json!({"index": 0, "finish_reason": reason});
                            match shape.chat {
                                true => end["delta"] = json!({}),
                                false => end["text"] = json!(""),
                            }
                            let mut out = vec![shape.wrap(true, end)];
                            if with_usage {
                                let mut u = shape.wrap(true, Value::Null);
                                u["choices"] = json!([]);
                                count(&mut u, tokens_in, tokens_out, times);
                                out.push(u);
                            }
                            out.push(Value::Null); // becomes [DONE]
                            out
                        }
                        Event::Failed(m) | Event::Refused(m) => {
                            vec![json!({"error": {"message": m}})]
                        }
                        Event::Started => vec![],
                    })
                })
            });
            let body = lines.map(|values| {
                let text: String = values
                    .iter()
                    .map(|v| match v {
                        Value::Null => "data: [DONE]\n\n".to_string(),
                        v => format!("data: {v}\n\n"),
                    })
                    .collect();
                Ok(text.into())
            });
            return Ok(Answer {
                status: StatusCode::OK,
                content_type: Some(HeaderValue::from_static("text/event-stream")),
                retry_after: None,
                target: String::new(),
                body: body.boxed(),
            });
        }

        let (mut text, mut thinking, mut calls) = (String::new(), String::new(), vec![]);
        while let Some(event) = events.recv().await {
            match event {
                Event::Piece(Piece::Text(t)) => text += &t,
                Event::Piece(Piece::Thinking(t)) => thinking += &t,
                Event::Piece(Piece::Tool(n, a)) => calls.push(shape.call(n, a)),
                Event::Done {
                    reason,
                    tokens_in,
                    tokens_out,
                    times,
                } => {
                    let mut choice = json!({"index": 0, "finish_reason": reason});
                    if shape.chat {
                        let mut m = json!({"role": "assistant", "content": text});
                        if !thinking.is_empty() {
                            m["reasoning"] = json!(thinking.trim_end());
                        }
                        if !calls.is_empty() {
                            m["tool_calls"] = json!(calls);
                        }
                        choice["message"] = m;
                    } else {
                        choice["text"] = json!(text);
                    }
                    let mut body = shape.wrap(false, choice);
                    count(&mut body, tokens_in, tokens_out, times);
                    return Ok(answer(StatusCode::OK, body));
                }
                Event::Failed(m) | Event::Refused(m) => {
                    return Ok(problem(StatusCode::INTERNAL_SERVER_ERROR, m));
                }
                Event::Started => {}
            }
        }
        Ok(problem(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the engine stopped".into(),
        ))
    }
}

impl Engine {
    /// Answers a request for embeddings.
    async fn vectors(&self, name: &str, body: &Value) -> Result<Answer> {
        let ask = match super::embed::Ask::parse(body) {
            Ok(a) => a,
            Err(e) => return Ok(problem(StatusCode::BAD_REQUEST, format!("{e:#}"))),
        };
        let (list, tokens) = match self.embed(name, ask).await {
            Ok(Ok(found)) => found,
            Ok(Err(why)) => return Ok(problem(StatusCode::BAD_REQUEST, why)),
            Err(e) => {
                let why = format!("{e:#}");
                return Ok(problem(StatusCode::INTERNAL_SERVER_ERROR, why));
            }
        };
        // OpenAI's own library asks for this unless told otherwise.
        let packed = body["encoding_format"] == "base64";
        let write = |v: &Vec<f32>| match packed {
            true => {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                json!(BASE64_STANDARD.encode(bytes))
            }
            false => json!(v),
        };
        let data: Vec<Value> = list
            .iter()
            .enumerate()
            .map(|(i, v)| json!({"object": "embedding", "index": i, "embedding": write(v)}))
            .collect();
        let body = json!({"object": "list", "data": data, "model": name,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}});
        Ok(answer(StatusCode::OK, body))
    }
}

// ---- Routes used by the dashboard ----

type Reply = Result<Json<Value>, Response>;

fn parts<'a>(app: &'a App, body: &'a Value) -> Result<(&'a Arc<Engine>, &'a str), Response> {
    let bad = |m: &str| error(StatusCode::BAD_REQUEST, m);
    let engine = app
        .engine
        .as_ref()
        .ok_or_else(|| bad("the engine is turned off"))?;
    let model = body["model"]
        .as_str()
        .ok_or_else(|| bad("the request needs a \"model\""))?;
    Ok((engine, model))
}

/// Starts a download and returns at once. Progress is in /api/status.
pub async fn pull(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Reply {
    let (engine, model) = parts(&app, &body)?;
    super::hub::parse_name(model).map_err(|e| error(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    let (app, model) = (app.clone(), model.trim().to_string());
    let engine = engine.clone();
    tokio::spawn(async move {
        if engine.hub.pull(&model).await.is_ok() {
            app.models.forget().await;
        }
    });
    Ok(Json(json!({"ok": true})))
}

/// Models on Hugging Face: `?q=words`.
pub async fn search(State(app): State<Arc<App>>, Query(ask): Query<Ask>) -> Reply {
    let bad = |m: String| error(StatusCode::BAD_GATEWAY, m);
    let engine = app.engine.clone();
    let engine = engine.ok_or_else(|| bad("the engine is turned off".into()))?;
    let list = engine.hub.search(&ask.q).await;
    let mut list = list.map_err(|e| bad(format!("{e:#}")))?;
    // Looking up the card takes a moment the first time.
    let list = tokio::task::spawn_blocking(move || {
        for m in &mut list {
            let size = usual(m["parameters"].as_u64().unwrap_or(0));
            m["place"] = json!(if size > 0 { engine.place(size) } else { "" });
        }
        list
    });
    let list = list.await.map_err(|e| bad(e.to_string()))?;
    Ok(Json(json!({"models": list})))
}

/// How big the usual version is: a little over half a byte per weight.
fn usual(parameters: u64) -> u64 {
    parameters * 6 / 10
}

/// A few models to start with, out of the popular ones. `today` is a date as text.
fn choose(all: &[Value], today: &str) -> Vec<Value> {
    let size = |m: &Value| m["parameters"].as_u64().unwrap_or(0);
    let loads = |m: &Value| m["downloads"].as_u64().unwrap_or(0);
    let named = |m: &Value, words: &[&str]| {
        let name = m["name"].as_str().unwrap_or_default().to_lowercase();
        words.iter().any(|w| name.contains(w))
    };
    let code = |m: &Value| named(m, &["coder", "devstral", "codestral"]);
    let special =
        |m: &Value| code(m) || named(m, &["med", "math", "guard", "ocr", "mobile", "base"]);
    let year = |s: &str| s.get(..4).and_then(|y| y.parse::<i32>().ok()).unwrap_or(0);
    let month = |s: &str| s.get(5..7).and_then(|m| m.parse::<i32>().ok()).unwrap_or(0);
    let age = |s: &str| (year(today) - year(s)) * 12 + month(today) - month(s);
    let new = |m: &Value| age(m["created"].as_str().unwrap_or_default()) <= 18;
    let here = |m: &Value, places: &[&str]| places.iter().any(|p| m["place"] == *p);

    // The most downloaded that fit. Of those, more weights mean better answers.
    let mut chats: Vec<&Value> = all
        .iter()
        .filter(|m| m["embeds"] == false && !special(m) && new(m) && here(m, &["card"]))
        .collect();
    chats.sort_by_key(|m| std::cmp::Reverse(loads(m)));
    chats.truncate(6);
    let best = chats.iter().max_by_key(|m| size(m)).copied();
    let small =
        |m: &&&Value| best.is_some_and(|b| size(m) * 2 <= size(b)) && size(m) > 1_500_000_000;
    let quick = chats.iter().find(small).copied();
    let coder = |places: &[&str]| {
        let mut some: Vec<&Value> = all.iter().filter(|m| code(m) && here(m, places)).collect();
        some.sort_by_key(|m| std::cmp::Reverse(loads(m)));
        some.first().copied()
    };
    let coder = coder(&["card"]).or_else(|| coder(&["ram"]));
    let mut search: Vec<&Value> = all
        .iter()
        .filter(|m| m["embeds"] == true && here(m, &["card"]))
        .collect();
    search.sort_by_key(|m| std::cmp::Reverse(loads(m)));

    let picks = [
        (
            best,
            "Best answers",
            "The most capable popular model that fits on your card.",
        ),
        (
            quick,
            "Quick",
            "Smaller and faster, and leaves room for other programs.",
        ),
        (coder, "Coding", "Made for writing code."),
        (
            search.first().copied(),
            "Search in documents",
            "Only for apps that search your files. It can't chat.",
        ),
    ];
    let mut out: Vec<Value> = vec![];
    for (m, title, why) in picks {
        let Some(m) = m else { continue };
        let mut m = m.clone();
        let mut why = why.to_string();
        if m["place"] == "ram" {
            why += " It doesn't fit on your card, so part of it runs in RAM, which is slower.";
        }
        if m["sees"] == true {
            why += " Can look at pictures.";
        }
        m["title"] = json!(title);
        m["why"] = json!(why);
        out.push(m);
    }
    out
}

/// The year and month now, as in 2026-12.
fn today() -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    // Good enough for months: a year has 365.2425 days.
    let months = now.map_or(0.0, |d| d.as_secs_f64() / 86400.0 / 365.2425 * 12.0) as u64;
    format!("{}-{:02}", 1970 + months / 12, months % 12 + 1)
}

/// Which models to start with on this PC.
pub async fn advice(State(app): State<Arc<App>>) -> Reply {
    let bad = |m: String| error(StatusCode::BAD_GATEWAY, m);
    let engine = app.engine.clone();
    let engine = engine.ok_or_else(|| bad("the engine is turned off".into()))?;
    let list = engine.hub.popular().await;
    let mut list = list.map_err(|e| bad(format!("{e:#}")))?;
    let list = tokio::task::spawn_blocking(move || {
        for m in &mut list {
            let size = usual(m["parameters"].as_u64().unwrap_or(0));
            m["place"] = json!(if size > 0 { engine.place(size) } else { "" });
        }
        choose(&list, &today())
    });
    let list = list.await.map_err(|e| bad(e.to_string()))?;
    Ok(Json(json!({"models": list})))
}

/// What a version means, in plain words.
fn meaning(quant: &str) -> &'static str {
    match quant {
        q if q.starts_with("Q4") => "good balance of size and quality",
        q if q.starts_with("Q5") || q.starts_with("Q6") => "a little better, and larger",
        q if q.starts_with("Q8") => "nearly full quality",
        q if q.contains("F16") => "full quality, rarely worth its size",
        _ => "",
    }
}

/// Which of a model's versions to take: the best that fits on the card, or the usual
/// one when none does. They come with the smallest first.
fn best(versions: &[(String, &'static str)]) -> Option<usize> {
    let worth = |q: &str| !q.contains("F16") && !q.contains("F32");
    let on_card = versions
        .iter()
        .rposition(|(q, place)| *place == "card" && worth(q));
    let usual = || {
        let first = versions.iter().position(|(q, _)| q == "Q4_K_M");
        first.or_else(|| versions.iter().position(|(q, _)| worth(q)))
    };
    let usual = || usual().filter(|i| versions[*i].1 != "no");
    on_card.or_else(usual)
}

/// Uses the models in a folder, or no longer: `{"add": "D:/Models"}` or
/// `{"remove": "D:/Models"}`. The files stay as they are.
pub async fn folders(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Reply {
    let bad = |m: String| error(StatusCode::BAD_REQUEST, m);
    let engine = app.engine.as_ref();
    let engine = engine.ok_or_else(|| bad("the engine is turned off".into()))?;
    let (path, on) = match (body["add"].as_str(), body["remove"].as_str()) {
        (Some(p), None) => (p, true),
        (None, Some(p)) => (p, false),
        _ => return Err(bad("give a folder to \"add\" or \"remove\"".into()).into_response()),
    };
    engine
        .set_folder(path, on)
        .map_err(|e| bad(format!("{e:#}")))?;
    app.models.forget().await;
    let all = engine.hub.folders.folders();
    let last = if on { all.last() } else { None };
    Ok(Json(json!({"ok": true, "folder": last})))
}

/// The versions of one of them: `?q=owner/repo`.
pub async fn versions(State(app): State<Arc<App>>, Query(ask): Query<Ask>) -> Reply {
    let bad = |m: String| error(StatusCode::BAD_GATEWAY, m);
    let engine = app.engine.as_ref();
    let engine = engine.ok_or_else(|| bad("the engine is turned off".into()))?;
    let found = engine.hub.versions(&ask.q).await;
    let found = found.map_err(|e| bad(format!("{e:#}")))?;
    let places: Vec<_> = found
        .iter()
        // The part for pictures needs room too.
        .map(|(quant, size, eyes)| (quant.clone(), engine.place(size + eyes)))
        .collect();
    let best = best(&places);
    let mut list: Vec<Value> = found
        .iter()
        .enumerate()
        .map(|(i, (quant, size, eyes))| {
            json!({"name": format!("{}:{quant}", ask.q), "version": quant,
                "bytes": size + eyes, "place": places[i].1,
                "best": best == Some(i), "meaning": meaning(quant)})
        })
        .collect();
    // The one to take comes first.
    if let Some(i) = best {
        list[..=i].rotate_right(1);
    }
    Ok(Json(json!({"versions": list})))
}

#[derive(serde::Deserialize)]
pub struct Ask {
    #[serde(default)]
    q: String,
}

pub async fn cancel(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Reply {
    let (engine, model) = parts(&app, &body)?;
    engine.hub.cancel(model);
    Ok(Json(json!({"ok": true})))
}

pub async fn remove(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Reply {
    let (engine, model) = parts(&app, &body)?;
    let result = engine.remove(model).await;
    app.models.forget().await;
    match result {
        Ok(()) => Ok(Json(json!({"ok": true}))),
        Err(e) => Err(error(StatusCode::CONFLICT, format!("{e:#}")).into_response()),
    }
}

/// Changes how long conversations can get: `{"context": "auto"}` or a number.
pub async fn context(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Reply {
    let bad = |m: String| error(StatusCode::BAD_REQUEST, m);
    let engine = app.engine.as_ref();
    let engine = engine.ok_or_else(|| bad("the engine is turned off".into()))?;
    crate::config::context_size(&body["context"])
        .and_then(|size| engine.set_context(size))
        .map_err(|e| bad(format!("{e:#}")))?;
    Ok(Json(json!({"ok": true})))
}

/// Changes how closely Gemma models look at pictures: `{"photo_detail": "high"}`.
pub async fn photo_detail(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Reply {
    let bad = |m: String| error(StatusCode::BAD_REQUEST, m);
    let engine = app.engine.as_ref();
    let engine = engine.ok_or_else(|| bad("the engine is turned off".into()))?;
    let detail = serde_json::from_value(body["photo_detail"].clone());
    let detail =
        detail.map_err(|_| bad("\"photo_detail\" must be \"normal\" or \"high\"".into()))?;
    engine
        .set_detail(detail)
        .map_err(|e| bad(format!("{e:#}")))?;
    Ok(Json(json!({"ok": true})))
}

/// Allows or forbids keeping part of a model in RAM: `{"offload": true}`.
pub async fn offload(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Reply {
    let bad = |m: String| error(StatusCode::BAD_REQUEST, m);
    let engine = app.engine.as_ref();
    let engine = engine.ok_or_else(|| bad("the engine is turned off".into()))?;
    let on = body["offload"].as_bool();
    let on = on.ok_or_else(|| bad("\"offload\" must be true or false".into()))?;
    engine.set_offload(on).map_err(|e| bad(format!("{e:#}")))?;
    Ok(Json(json!({"ok": true})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advises_on_versions() {
        let all = |places: [&'static str; 4]| -> Vec<_> {
            let names = ["Q4_0", "Q4_K_M", "Q8_0", "BF16"].map(String::from);
            names.into_iter().zip(places).collect()
        };
        assert_eq!(best(&all(["card", "card", "ram", "no"])), Some(1));
        assert_eq!(best(&all(["card"; 4])), Some(2));
        assert_eq!(best(&all(["ram", "ram", "ram", "no"])), Some(1));
        assert_eq!(best(&all(["no"; 4])), None);
    }

    #[test]
    fn advises_on_models() {
        let m = |name: &str, billions: u64, downloads: u64, place: &str, created: &str| {
            json!({"name": name, "parameters": billions * 1_000_000_000, "downloads": downloads,
                "place": place, "created": created, "sees": name.contains("9B"),
                "embeds": name.contains("Embedding")})
        };
        let all = [
            m("a/Huge-70B", 70, 900, "no", "2026-10-01"),
            m("a/Old-13B", 11, 800, "card", "2023-10-01"),
            m("a/New-9B", 9, 500, "card", "2026-02-01"),
            m("a/New-4B", 4, 400, "card", "2026-02-01"),
            m("a/New-Coder-30B", 30, 300, "ram", "2025-07-01"),
            m("a/Embedding-1B", 1, 200, "card", "2025-07-01"),
        ];
        let names: Vec<_> = choose(&all, "2026-12-28")
            .iter()
            .map(|m| m["name"].as_str().unwrap().to_string())
            .collect();
        let wanted = ["a/New-9B", "a/New-4B", "a/New-Coder-30B", "a/Embedding-1B"];
        assert_eq!(names, wanted);
        assert!(choose(&[], "2026-12-28").is_empty());
    }
}
