//! Crabbo: one local address for AI models and MCP servers.

mod chats;
mod cli;
mod config;
mod engine;
mod files;
mod guard;
mod help;
mod logs;
mod mcp;
mod models;
mod ollama_api;
mod read;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, anyhow, bail};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path as UrlPath, State},
    http::{HeaderMap, StatusCode, header},
    middleware,
    response::{Html, IntoResponse, Response},
    routing::{any, delete, get, post},
};
use mcp::client::Upstream;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};
use tokio::{
    net::TcpListener,
    sync::{Notify, mpsc, oneshot},
};

pub struct App {
    pub cfg: config::Config,
    pub key: Option<String>,
    pub logs: Arc<logs::Logs>,
    pub chats: chats::Chats,
    pub files: Arc<files::Files>,
    pub models: models::Models,
    pub engine: Option<Arc<engine::Engine>>,
    pub mcp: BTreeMap<String, Arc<Upstream>>,
    /// Where it can be reached now.
    pub listen: Mutex<SocketAddr>,
    /// The settings file, and where to send a new listener.
    pub moving: OnceLock<(PathBuf, mpsc::Sender<TcpListener>)>,
    /// Someone asked to turn it off.
    pub off: Notify,
}

impl App {
    /// `base` is the folder that paths in the config start from.
    pub fn new(cfg: config::Config, logs: logs::Logs, base: &Path) -> Result<Arc<Self>> {
        let engine = match cfg.engine.enabled {
            true => Some(engine::Engine::new(&cfg.engine, base)?),
            false => None,
        };
        let key = match &cfg.server.api_key_env {
            Some(name) => Some(config::env_value(name)?),
            None => None,
        };
        let mcp = cfg
            .mcp
            .iter()
            .map(|(n, c)| (n.clone(), Upstream::new(n.clone(), c.clone())))
            .collect();
        Ok(Arc::new(Self {
            key,
            logs: Arc::new(logs),
            chats: chats::Chats(
                Some(&cfg.server.chats_dir)
                    .filter(|d| !d.is_empty())
                    .map(|d| base.join(d)),
            ),
            files: Arc::new(files::Files::new(base, &cfg.server.files_dir)),
            models: models::Models::new(engine.clone())?,
            engine,
            mcp,
            listen: Mutex::new(cfg.server.listen),
            moving: OnceLock::new(),
            off: Notify::new(),
            cfg,
        }))
    }

    pub fn port(&self) -> u16 {
        self.listen.lock().unwrap().port()
    }

    /// Moves the gateway to another address, and saves it in the settings file.
    /// Nothing changes unless all of it works.
    async fn move_to(&self, to: &str) -> Result<SocketAddr> {
        let to: SocketAddr = to
            .trim()
            .trim_start_matches("http://")
            .trim_end_matches('/')
            .replace("localhost", "127.0.0.1")
            .parse()
            .ok()
            .filter(|a: &SocketAddr| a.port() > 0)
            .context("write the address as host:port, such as 127.0.0.1:11434")?;
        if to == *self.listen.lock().unwrap() {
            return Ok(to);
        }
        if !to.ip().is_loopback() && self.key.is_none() {
            bail!(
                "with {to}, other devices could use the gateway. Set api_key_env under [server] in gateway.toml first, and restart"
            );
        }
        let (settings, moves) = self.moving.get().context("the address can't be changed")?;
        // Windows lets two programs share a port in some cases, so ask first.
        let near = match to.ip().is_unspecified() {
            true => SocketAddr::from(([127, 0, 0, 1], to.port())),
            false => to,
        };
        let taken = "is in use by another program. If that's Ollama, close it first (also its icon next to the clock)";
        let look = tokio::net::TcpStream::connect(near);
        let look = tokio::time::timeout(Duration::from_millis(500), look).await;
        if to.port() != self.port() && matches!(look, Ok(Ok(_))) {
            bail!("{to} {taken}");
        }
        let listener = TcpListener::bind(to).await.map_err(|e| match e.kind() {
            std::io::ErrorKind::AddrInUse => anyhow!("{to} {taken}"),
            std::io::ErrorKind::AddrNotAvailable => {
                anyhow!("this PC doesn't have the address {}", to.ip())
            }
            _ => anyhow!("can't use {to}: {e}"),
        })?;
        config::save(settings, "server", "listen", &format!("\"{to}\""))?;
        *self.listen.lock().unwrap() = to;
        moves.send(listener).await?;
        self.models.forget().await;
        Ok(to)
    }

    /// Reads what is new in the user's folders, without holding anything up.
    pub fn look_at_files(&self) {
        let (files, engine) = (self.files.clone(), self.engine.clone());
        tokio::spawn(async move { files.sync(engine).await });
    }

    /// Starts connecting to MCP servers without holding anything up.
    pub fn connect_all(&self) {
        for u in self.mcp.values().filter(|u| u.cfg.enabled).cloned() {
            tokio::spawn(async move { u.refresh().await.map(drop) });
        }
    }
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/models", get(models::list))
        .route("/v1/chat/completions", post(models::proxy))
        .route("/v1/completions", post(models::proxy))
        .route("/v1/embeddings", post(models::proxy))
        .route("/v1/responses", post(models::proxy))
        .route("/mcp", post(mcp::server::handle))
        .route("/api/status", get(status))
        .route("/api/mcp/{name}/reconnect", post(reconnect))
        .route("/api/engine/pull", post(engine::api::pull))
        .route("/api/engine/search", get(engine::api::search))
        .route("/api/engine/versions", get(engine::api::versions))
        .route("/api/engine/advice", get(engine::api::advice))
        .route("/api/engine/folders", post(engine::api::folders))
        .route("/api/files", post(files::change))
        .route("/api/files/search", post(files::search))
        .route("/api/chats", get(chats::list))
        .route(
            "/api/chats/{id}",
            get(chats::get).post(chats::save).delete(chats::remove),
        )
        .route("/api/engine/cancel", post(engine::api::cancel))
        .route("/api/engine/remove", post(engine::api::remove))
        .route("/api/engine/context", post(engine::api::context))
        .route("/api/engine/offload", post(engine::api::offload))
        .route("/api/engine/photo_detail", post(engine::api::photo_detail))
        .route("/api/address", post(address))
        .route("/api/off", post(off))
        .route("/api/version", get(ollama_api::version))
        .route("/api/tags", get(ollama_api::tags))
        .route("/api/ps", get(ollama_api::ps))
        .route("/api/show", post(ollama_api::show))
        .route("/api/chat", post(ollama_api::chat))
        .route("/api/generate", post(ollama_api::generate))
        .route("/api/embed", post(ollama_api::embed))
        .route("/api/embeddings", post(ollama_api::embeddings))
        .route("/api/pull", post(ollama_api::pull))
        .route("/api/delete", delete(ollama_api::delete))
        .route("/api/create", post(ollama_api::create))
        .route("/api/copy", post(ollama_api::copy))
        .route("/api/push", any(ollama_api::unsupported))
        .route("/api/blobs/{digest}", any(ollama_api::unsupported))
        .layer(middleware::from_fn_with_state(
            app.clone(),
            guard::require_key,
        ))
        .route("/", get(dashboard))
        .route("/crab.svg", get(crab))
        // Images inside chat messages can be large.
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            app.clone(),
            guard::check_origin,
        ))
        .with_state(app)
}

/// The dashboard for browsers. Programs get what Ollama says here, because that
/// is how many of them check that it's running.
async fn dashboard(headers: HeaderMap) -> Response {
    let accept = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok());
    if !accept.is_some_and(|a| a.contains("text/html")) {
        return "Ollama is running".into_response();
    }
    let headers = [
        (
            header::CONTENT_SECURITY_POLICY,
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; media-src data:; frame-ancestors 'none'",
        ),
        (header::CACHE_CONTROL, "no-cache"),
    ];
    (headers, Html(include_str!("dashboard.html"))).into_response()
}

/// The logo.
async fn crab() -> Response {
    let headers = [
        (header::CONTENT_TYPE, "image/svg+xml"),
        (header::CACHE_CONTROL, "max-age=3600"),
    ];
    (headers, include_str!("crab.svg")).into_response()
}

/// Changes where the gateway listens: `{"address": "127.0.0.1:11434"}`.
async fn address(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    match app
        .move_to(body["address"].as_str().unwrap_or_default())
        .await
    {
        Ok(to) => Json(json!({"ok": true, "address": to.to_string()})).into_response(),
        Err(e) => models::error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

/// Turns the gateway off, once this has been answered.
async fn off(State(app): State<Arc<App>>) -> Json<Value> {
    app.off.notify_one();
    // So that whoever asked can wait until it's gone.
    Json(json!({"ok": true, "process": std::process::id()}))
}

async fn status(State(app): State<Arc<App>>) -> Json<Value> {
    let providers = app.models.providers(&app).await;
    let (totals, recent) = app.logs.recent(100);
    let mcp: Vec<Value> = app
        .mcp
        .values()
        .map(|u| {
            let view = u.view();
            let tools: Vec<Value> = view
                .tools
                .iter()
                .map(|t| json!({"name": t["name"], "description": t["description"]}))
                .collect();
            json!({"name": u.name, "view": view, "tools": tools})
        })
        .collect();
    let aliases: BTreeMap<_, _> = app
        .cfg
        .aliases
        .iter()
        .map(|(k, v)| (k, v.to_vec()))
        .collect();
    let engine = app.engine.as_ref().map(|e| {
        let pulls = e.hub.pulls.lock().unwrap().clone();
        json!({"status": e.status(), "installed": e.hub.installed(), "pulls": pulls,
            "folders": e.hub.folders.folders()})
    });
    Json(json!({
        "engine": engine, "address": app.listen.lock().unwrap().to_string(), "version": env!("CARGO_PKG_VERSION"),
        "providers": *providers, "aliases": aliases, "mcp": mcp,
        "totals": totals, "recent": recent, "files": app.files.view(app.engine.as_deref()),
    }))
}

async fn reconnect(State(app): State<Arc<App>>, UrlPath(name): UrlPath<String>) -> Response {
    let Some(u) = app.mcp.get(&name) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    u.disconnect().await;
    match u.refresh().await {
        Ok(_) => Json(json!({"ok": true})).into_response(),
        Err(e) => Json(json!({"ok": false, "problem": format!("{e:#}")})).into_response(),
    }
}

fn find_config(given: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = given {
        return Ok(p);
    }
    let beside_exe = std::env::current_exe()?.with_file_name("gateway.toml");
    // The one beside the program comes first, so that commands mean the same gateway
    // in every folder.
    [beside_exe, PathBuf::from("gateway.toml")]
        .into_iter()
        .find(|p| p.is_file())
        .context(
            "no gateway.toml here. Run this from the folder of the gateway, or add --config <file>",
        )
}

const HELP: &str = "Crabbo

  crabbo on                turn the gateway on, with a crab next to the clock
  crabbo off               turn it off
  crabbo                   run it in this window instead
  crabbo run <model>       chat with an installed model here
  crabbo run <model> <question>
                           answer one question, also about text from a pipe.
                           Add --verbose for speeds, --think=false for no
                           thinking, --format json, or --keepalive 10m
  crabbo list              show installed models
  crabbo ps                show the loaded model
  crabbo stop              unload it, to free the graphics card
  crabbo pull <model>      install a model from Hugging Face,
                           such as Qwen/Qwen3-4B-GGUF:Q4_K_M
  crabbo rm <model>        delete an installed model
  crabbo show <model>      what a model is and can do. With --modelfile, how it is made
  crabbo cp <model> <new>  the same model under another name
  crabbo create <name> -f <file>
                           make a model of your own from a Modelfile
  crabbo demo-mcp          run the small demo MCP server (stdio)

Add --config <file> at the end to use another settings file.";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut config = None;
    if let [.., "--config", file] = args[..] {
        config = Some(PathBuf::from(file));
        args.truncate(args.len() - 2);
    }
    match args[..] {
        ["demo-mcp"] => return mcp::demo::run(),
        ["--help" | "-h" | "help"] => {
            println!("{HELP}");
            return Ok(());
        }
        [] | ["serve" | "on" | "off" | "list" | "ls" | "ps" | "stop"] => {}
        ["pull" | "rm" | "stop" | "show" | "create", _] | ["run", _, ..] => {}
        ["cp", _, _] | ["show", _, "--modelfile"] | ["create", _, "-f" | "--file", _] => {}
        _ => bail!("unknown options\n\n{HELP}"),
    }
    let runtime = tokio::runtime::Runtime::new()?;
    if matches!(args[..], [] | ["serve"]) {
        return runtime.block_on(serve(config));
    }
    let usual = config.is_none();
    let path = find_config(config)?;
    let cfg = config::Config::load(&path)?;
    if args == ["on"] {
        return runtime.block_on(cli::on(cfg, &path, usual));
    }
    runtime.block_on(cli::run(cfg, folder(&path), &args))
}

fn folder(config: &Path) -> &Path {
    config.parent().unwrap_or("".as_ref())
}
async fn serve(config: Option<PathBuf>) -> Result<()> {
    let path = find_config(config)?;
    let cfg = config::Config::load(&path)?;
    let log_file = Some(cfg.server.log_file.as_str())
        .filter(|f| !f.is_empty())
        .map(|f| folder(&path).join(f));
    let logs = logs::Logs::new(log_file.as_deref()).context("can't open the log file")?;
    let listen = cfg.server.listen;
    let app = App::new(cfg, logs, folder(&path))?;
    if let Some(engine) = &app.engine {
        let _ = engine.settings.set(path.clone());
    }
    let (moves, mut moved) = mpsc::channel(1);
    let _ = app.moving.set((path, moves));
    let listener = TcpListener::bind(listen)
        .await
        .with_context(|| format!("can't listen on {listen}. Is the gateway already running?"))?;
    app.connect_all();
    app.look_at_files();

    println!("Crabbo is running. Press Ctrl+C to stop.");
    println!("  Dashboard   http://{listen}/");
    println!("  Models      http://{listen}/v1");
    println!("  MCP         http://{listen}/mcp");

    let (stopped, mut problems) = mpsc::channel(1);
    let start = |listener: TcpListener| {
        let (stop, wait) = oneshot::channel::<()>();
        let server = axum::serve(listener, router(app.clone()));
        let server = server.with_graceful_shutdown(async { drop(wait.await) });
        let stopped = stopped.clone();
        let ended = tokio::spawn(async move {
            if let Err(e) = server.await {
                let _ = stopped.send(e).await;
            }
        });
        (stop, ended)
    };
    let mut running = start(listener);
    loop {
        tokio::select! {
            Some(listener) = moved.recv() => {
                // Answers that are under way are finished at the old address.
                let old = std::mem::replace(&mut running, start(listener));
                let _ = old.0.send(());
                println!("Moved to http://{}/", app.listen.lock().unwrap());
            }
            Some(e) = problems.recv() => return Err(e.into()),
            _ = tokio::signal::ctrl_c() => break,
            _ = app.off.notified() => break,
        }
    }
    println!("Stopping.");
    // Takes nothing new, and ends the engine's replies. Those from elsewhere get a
    // moment to finish.
    if let Some(engine) = &app.engine {
        engine.end();
    }
    let (stop, ended) = running;
    let _ = stop.send(());
    let _ = tokio::time::timeout(Duration::from_secs(10), ended).await;
    // Lets stdio servers see their input close before they are ended.
    for u in app.mcp.values() {
        let _ = tokio::time::timeout(Duration::from_secs(1), u.disconnect()).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    // Whatever is still at work ends here. Windows frees the graphics card, and
    // downloads carry on from where they were the next time.
    std::process::exit(0)
}
