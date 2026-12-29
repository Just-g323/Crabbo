//! Model side: one OpenAI-compatible address in front of many providers.

use crate::{
    App,
    config::{Config, LOCAL, Provider, env_value, header_map},
    engine::Engine,
    logs::{Logs, Timer},
};
use anyhow::{Context, Result, anyhow};
use axum::{
    Json,
    body::{Body, Bytes},
    extract::State,
    http::{HeaderValue, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};
use futures_util::{StreamExt, future::join_all, stream::BoxStream};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

const LIST_TTL: Duration = Duration::from_secs(10);
/// Local models can take minutes to load before the first byte.
const SILENCE_LIMIT: Duration = Duration::from_secs(600);

/// What any backend gives back. HTTP providers fill it from a response; an
/// engine running inside the gateway can fill it from its own token stream.
/// `Models::list_models` and `Models::send` are the two places a new kind of
/// backend plugs in; routing, fallback and logging don't care what is behind them.
pub struct Answer {
    pub status: StatusCode,
    pub content_type: Option<HeaderValue>,
    pub retry_after: Option<HeaderValue>,
    /// Which provider and model it came from. Filled in by `route`.
    pub target: String,
    pub body: BoxStream<'static, Result<Bytes>>,
}

#[derive(Clone, Serialize)]
pub struct ProviderStatus {
    pub name: String,
    pub base_url: String,
    pub online: bool,
    pub problem: Option<String>,
    pub models: Vec<String>,
}

type ListCache = Option<(Instant, Arc<Vec<ProviderStatus>>)>;

pub struct Models {
    http: reqwest::Client,
    engine: Option<Arc<Engine>>,
    cache: Mutex<ListCache>,
}

impl Models {
    pub fn new(engine: Option<Arc<Engine>>) -> Result<Self> {
        Ok(Self {
            engine,
            http: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .read_timeout(SILENCE_LIMIT)
                // A redirect could carry an API key to another host.
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            cache: Mutex::new(None),
        })
    }

    pub async fn providers(&self, app: &App) -> Arc<Vec<ProviderStatus>> {
        let (cfg, port) = (&app.cfg, app.port());
        let mut cache = self.cache.lock().await;
        if let Some((at, list)) = &*cache
            && at.elapsed() < LIST_TTL
        {
            return list.clone();
        }
        let mut list = join_all(cfg.providers.iter().map(|(name, p)| async move {
            let list = match cfg.is_self(name, port) {
                true => Err(anyhow!("this is the gateway's own address now")),
                false => self.list_models(p).await,
            };
            let (online, problem, models) = match list {
                Ok(models) => (true, None, models),
                Err(e) => (false, Some(friendly(&e)), vec![]),
            };
            ProviderStatus {
                name: name.clone(),
                base_url: p.base_url.clone(),
                online,
                problem,
                models,
            }
        }))
        .await;
        if let Some(engine) = &self.engine {
            let models = engine.hub.installed().into_iter().map(|m| m.name);
            list.insert(
                0,
                ProviderStatus {
                    name: LOCAL.into(),
                    base_url: "built-in engine".into(),
                    online: true,
                    problem: None,
                    models: models.collect(),
                },
            );
        }
        let list = Arc::new(list);
        *cache = Some((Instant::now(), list.clone()));
        list
    }

    /// Makes the next listing fresh, after models were added or removed.
    pub async fn forget(&self) {
        *self.cache.lock().await = None;
    }

    async fn list_models(&self, p: &Provider) -> Result<Vec<String>> {
        let req = self
            .request(p, reqwest::Method::GET, "models")?
            .timeout(Duration::from_secs(4));
        if let Some(fixed) = &p.models {
            return Ok(fixed.clone());
        }
        let res = req.send().await?.error_for_status()?;
        let body: Value = res.json().await.context("unexpected model list")?;
        let mut ids: Vec<String> = body["data"]
            .as_array()
            .context("unexpected model list")?
            .iter()
            .filter_map(|m| m["id"].as_str().map(String::from))
            .collect();
        ids.sort();
        Ok(ids)
    }

    /// What is under `engine` in the body only goes to the built-in engine.
    async fn send(&self, cfg: &Config, name: &str, path: &str, body: &Value) -> Result<Answer> {
        let mut body = body.clone();
        let extra = body.as_object_mut().and_then(|b| b.shift_remove("engine"));
        if let (LOCAL, Some(Value::Object(extra))) = (name, extra) {
            for (k, v) in extra {
                body[k] = v;
            }
        }
        let body = &body;
        if let (LOCAL, Some(engine)) = (name, &self.engine) {
            return engine.answer(path, body).await;
        }
        let p = cfg.providers.get(name).context("unknown provider")?;
        let res = self
            .request(p, reqwest::Method::POST, path)?
            .json(body)
            .send()
            .await?;
        let get = |name| res.headers().get(name).cloned();
        Ok(Answer {
            status: res.status(),
            content_type: get(header::CONTENT_TYPE),
            retry_after: get(header::RETRY_AFTER),
            target: String::new(),
            body: res.bytes_stream().map(|c| Ok(c?)).boxed(),
        })
    }

    fn request(
        &self,
        p: &Provider,
        method: reqwest::Method,
        path: &str,
    ) -> Result<reqwest::RequestBuilder> {
        let url = format!("{}/{path}", p.base_url.trim_end_matches('/'));
        let mut req = self
            .http
            .request(method, url)
            .headers(header_map(&p.headers)?);
        if let Some(var) = &p.api_key_env {
            req = req.bearer_auth(env_value(var)?);
        }
        Ok(req)
    }
}

fn friendly(e: &anyhow::Error) -> String {
    match e.downcast_ref::<reqwest::Error>() {
        Some(r) if r.is_connect() => "not running or not reachable".into(),
        Some(r) if r.is_timeout() => "timed out".into(),
        Some(r) if r.status().is_some() => format!("answered {}", r.status().unwrap()),
        Some(_) => "connection failed".into(),
        None => format!("{e:#}"),
    }
}

/// Turns a requested name into (provider, model) pairs to try in order.
/// `known` maps bare model names to the provider that has them, and `port` is the
/// gateway's own.
pub fn resolve(
    cfg: &Config,
    port: u16,
    known: &HashMap<String, String>,
    asked: &str,
) -> Vec<(String, String)> {
    let split = |s: &str| {
        s.split_once('/')
            .filter(|(p, m)| cfg.has_provider(p) && !m.is_empty())
            .map(|(p, m)| match cfg.is_self(p, port) {
                // The gateway sits where Ollama was, so its engine takes over.
                true => (LOCAL.to_string(), format!("ollama/{m}")),
                false => (p.to_string(), m.to_string()),
            })
    };
    if let Some(alias) = cfg.aliases.get(asked) {
        return alias.to_vec().iter().filter_map(|t| split(t)).collect();
    }
    if let Some(hit) = split(asked) {
        return vec![hit];
    }
    known
        .get(asked)
        .map(|p| vec![(p.clone(), asked.to_string())])
        .unwrap_or_default()
}

pub fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let body = json!({"error": {
        "message": message.into(), "type": "gateway_error", "code": status.as_u16()
    }});
    (status, Json(body)).into_response()
}

/// GET /v1/models
pub async fn list(State(app): State<Arc<App>>) -> Json<Value> {
    let mut data: Vec<Value> = app
        .cfg
        .aliases
        .keys()
        .map(|a| json!({"id": a, "object": "model", "created": 0, "owned_by": "gateway-alias"}))
        .collect();
    for p in app.models.providers(&app).await.iter() {
        for m in &p.models {
            data.push(json!({
                "id": format!("{}/{m}", p.name), "object": "model", "created": 0, "owned_by": p.name
            }));
        }
    }
    Json(json!({"object": "list", "data": data}))
}

/// Where a model can be had, in the order to try.
pub async fn find(app: &App, asked: &str) -> Vec<(String, String)> {
    let port = app.port();
    let direct = resolve(&app.cfg, port, &HashMap::new(), asked);
    if !direct.is_empty() {
        return direct;
    }
    // A bare name such as "llama3.1:8b": find out who has it.
    let mut known = HashMap::new();
    for p in app.models.providers(app).await.iter() {
        for m in &p.models {
            known.entry(m.clone()).or_insert_with(|| p.name.clone());
        }
    }
    resolve(&app.cfg, port, &known, asked)
}

/// POST /v1/chat/completions, /completions, /embeddings and /responses
pub async fn proxy(State(app): State<Arc<App>>, uri: Uri, body: Bytes) -> Response {
    let Ok(body) = serde_json::from_slice::<Value>(&body) else {
        return error(
            StatusCode::BAD_REQUEST,
            "the request body is not valid JSON",
        );
    };
    let Some(asked) = body["model"].as_str().map(String::from) else {
        return error(StatusCode::BAD_REQUEST, "the request needs a \"model\"");
    };
    let path = uri.path().trim_start_matches("/v1/");
    let candidates = find(&app, &asked).await;
    let Answer {
        status,
        content_type,
        retry_after,
        target,
        body,
    } = match route(&app, path, &asked, candidates, body).await {
        Ok(answer) => answer,
        Err((status, message)) => return error(status, message),
    };
    let mut out = Response::builder().status(status);
    if let Some(v) = content_type {
        out = out.header(header::CONTENT_TYPE, v);
    }
    if let Some(v) = retry_after {
        out = out.header(header::RETRY_AFTER, v);
    }
    if let Ok(v) = HeaderValue::from_str(&target) {
        out = out.header("x-gateway-target", v);
    }
    out.header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(body))
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}

/// Sends a request to the first of the candidates that can take it.
pub async fn route(
    app: &App,
    path: &str,
    asked: &str,
    candidates: Vec<(String, String)>,
    mut body: Value,
) -> Result<Answer, (StatusCode, String)> {
    let mut timer = Timer::new("model", asked);
    if candidates.is_empty() {
        let msg = crate::help::missing(app, asked).await;
        timer.entry.status = 404;
        timer.entry.note = Some("unknown model".into());
        app.logs.push(timer.finish());
        return Err((StatusCode::NOT_FOUND, msg));
    }

    let mut problems: Vec<String> = vec![];
    let last = candidates.len() - 1;
    for (i, (provider, model)) in candidates.iter().enumerate() {
        body["model"] = json!(model);
        timer.entry.target = format!("{provider}/{model}");
        let sent = app.models.send(&app.cfg, provider, path, &body).await;
        match sent {
            Ok(answer) => {
                let status = answer.status.as_u16();
                if i < last && matches!(status, 404 | 429 | 500..=599) {
                    problems.push(format!("{provider}/{model} answered {status}"));
                    continue;
                }
                if !problems.is_empty() {
                    timer.entry.note = Some(format!("fell back: {}", problems.join("; ")));
                }
                return Ok(relay(answer, app.logs.clone(), timer));
            }
            Err(e) => {
                let why = match friendly(&e) {
                    why if provider != LOCAL && why.starts_with("not running") => {
                        format!("{why}. Start {provider} and try again")
                    }
                    why => why,
                };
                problems.push(format!("{provider}/{model}: {why}"));
            }
        }
    }
    let msg = problems.join("; ");
    timer.entry.status = 502;
    timer.entry.note = Some(msg.clone());
    app.logs.push(timer.finish());
    Err((StatusCode::BAD_GATEWAY, msg))
}

/// Streams the provider's answer through untouched, noting timing and usage.
fn relay(mut answer: Answer, logs: Arc<Logs>, mut timer: Timer) -> Answer {
    timer.entry.status = answer.status.as_u16();
    answer.target = timer.entry.target.clone();
    let mut upstream = answer.body;

    let mut watch = Watch {
        logs,
        timer,
        tail: vec![],
        complete: false,
    };
    let stream = futures_util::stream::poll_fn(move |cx| {
        let next = upstream.poll_next_unpin(cx);
        if let std::task::Poll::Ready(item) = &next {
            match item {
                Some(Ok(chunk)) => watch.see(chunk),
                Some(Err(_)) => watch.timer.entry.note = Some("provider connection broke".into()),
                None => watch.complete = true,
            }
        }
        next
    });
    answer.body = stream.boxed();
    answer
}

/// Writes the log entry when the response ends, including when the client hangs up.
struct Watch {
    logs: Arc<Logs>,
    timer: Timer,
    tail: Vec<u8>,
    complete: bool,
}

const TAIL: usize = 16 * 1024;

impl Watch {
    fn see(&mut self, chunk: &[u8]) {
        self.timer.first_byte();
        self.tail.extend_from_slice(chunk);
        if self.tail.len() > TAIL * 2 {
            self.tail.drain(..self.tail.len() - TAIL);
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let e = &mut self.timer.entry;
        (e.tokens_in, e.tokens_out) = usage(&self.tail);
        e.ok = self.complete && e.status < 400;
        if !self.complete && e.note.is_none() {
            e.note = Some("client disconnected".into());
        }
        self.logs.push(self.timer.finish());
    }
}

/// Finds the last `"usage": {...}` object in the end of a JSON or SSE body.
fn usage(tail: &[u8]) -> (Option<u64>, Option<u64>) {
    let text = String::from_utf8_lossy(tail);
    for (at, key) in text.rmatch_indices("\"usage\"") {
        let rest = text[at + key.len()..].trim_start();
        let Some(rest) = rest.strip_prefix(':') else {
            continue;
        };
        let parsed = serde_json::Deserializer::from_str(rest)
            .into_iter::<Value>()
            .next();
        if let Some(Ok(Value::Object(u))) = parsed {
            let get = |a: &str, b: &str| u.get(a).or(u.get(b)).and_then(Value::as_u64);
            return (
                get("prompt_tokens", "input_tokens"),
                get("completion_tokens", "output_tokens"),
            );
        }
    }
    (None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_names() {
        let cfg = Config::parse(
            r#"
            [providers.ollama]
            base_url = "http://localhost:1/v1"
            [providers.cloud]
            base_url = "http://localhost:2/v1"
            [aliases]
            chat = ["ollama/a:1", "cloud/org/b"]
            "#,
        )
        .unwrap();
        let known = HashMap::from([("hf.co/x/y:Q4".to_string(), "ollama".to_string())]);
        let go = |n: &str| {
            resolve(&cfg, 8787, &known, n)
                .into_iter()
                .map(|(p, m)| format!("{p}|{m}"))
                .collect::<Vec<_>>()
        };
        assert_eq!(go("chat"), ["ollama|a:1", "cloud|org/b"]);
        assert_eq!(go("ollama/hf.co/x/y:Q4"), ["ollama|hf.co/x/y:Q4"]);
        assert_eq!(go("hf.co/x/y:Q4"), ["ollama|hf.co/x/y:Q4"]);
        assert!(go("nothing").is_empty());
        assert!(go("ollama/").is_empty());
        let taken = resolve(&cfg, 1, &known, "ollama/a:1");
        assert_eq!(taken, [("local".to_string(), "ollama/a:1".to_string())]);
    }

    #[test]
    fn reads_usage_from_json_and_streams() {
        let json = br#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4}}"#;
        assert_eq!(usage(json), (Some(3), Some(4)));
        let sse = b"data: {\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":8}}\n\ndata: {\"usage\":null}\n\ndata: [DONE]\n\n";
        assert_eq!(usage(sse), (Some(9), Some(8)));
        assert_eq!(usage(b"nothing here"), (None, None));
    }
}
