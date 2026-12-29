//! Connections to the user's MCP servers, over stdio or HTTP.

use super::{wire::*, *};
use crate::config::{McpServer, expand, header_map};
use anyhow::{Context, Result, anyhow, bail};
use futures_util::StreamExt;
use reqwest::{StatusCode, header};
use serde::Serialize;
use std::{
    collections::{HashMap, VecDeque},
    process::Stdio as Pipe,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, Command},
    sync::{mpsc, oneshot},
};

/// Generous, because `npx` may download a server the first time.
const CONNECT_LIMIT: Duration = Duration::from_secs(90);
const PROBE_LIMIT: Duration = Duration::from_secs(8);
const LIST_LIMIT: Duration = Duration::from_secs(20);
const TOOLS_TTL: Duration = Duration::from_secs(60);
const RETRY_PAUSE: Duration = Duration::from_secs(5);

/// Why a request got no result.
#[derive(Debug)]
pub enum Fail {
    /// The server answered with a JSON-RPC error.
    Rpc(Value),
    /// The HTTP session expired. The request was not carried out.
    SessionGone,
    Transport(anyhow::Error),
}

impl<E: Into<anyhow::Error>> From<E> for Fail {
    fn from(e: E) -> Self {
        Self::Transport(e.into())
    }
}

impl Fail {
    pub fn text(&self) -> String {
        match self {
            Self::Rpc(e) => e["message"].as_str().unwrap_or("unknown error").into(),
            Self::SessionGone => "the session expired".into(),
            Self::Transport(e) => format!("{e:#}"),
        }
    }
}

type Reply = std::result::Result<Value, Fail>;

// ---- One server, as the rest of the gateway sees it ----

#[derive(Clone, Serialize)]
pub struct View {
    /// "off", "connecting", "ready" or "failed".
    pub state: &'static str,
    pub problem: Option<String>,
    pub protocol: Option<String>,
    #[serde(skip)]
    pub tools: Arc<Vec<Value>>,
    #[serde(skip)]
    fetched: Option<Instant>,
    #[serde(skip)]
    failed_at: Option<Instant>,
}

pub struct Upstream {
    pub name: String,
    pub cfg: McpServer,
    slot: tokio::sync::Mutex<Option<Arc<Conn>>>,
    view: RwLock<View>,
}

impl Upstream {
    pub fn new(name: String, cfg: McpServer) -> Arc<Self> {
        let state = if cfg.enabled { "connecting" } else { "off" };
        Arc::new(Self {
            name,
            cfg,
            slot: Default::default(),
            view: RwLock::new(View {
                state,
                problem: None,
                protocol: None,
                tools: Default::default(),
                fetched: None,
                failed_at: None,
            }),
        })
    }

    pub fn view(&self) -> View {
        self.view.read().unwrap().clone()
    }

    fn set(&self, change: impl FnOnce(&mut View)) {
        change(&mut self.view.write().unwrap());
    }

    pub async fn disconnect(&self) {
        *self.slot.lock().await = None;
        self.set(|v| {
            v.failed_at = None;
            v.fetched = None;
        });
    }

    /// Connects if needed and brings the tool list up to date. Runs as its own
    /// task, so a caller that gives up waiting doesn't abort a slow start.
    pub async fn refresh(self: &Arc<Self>) -> Result<Arc<Conn>> {
        let me = self.clone();
        tokio::spawn(async move { me.refresh_inner().await }).await?
    }

    async fn refresh_inner(&self) -> Result<Arc<Conn>> {
        if !self.cfg.enabled {
            bail!("MCP server \"{}\" is turned off", self.name);
        }
        let mut slot = self.slot.lock().await;
        if let Some(conn) = &*slot
            && conn.alive()
        {
            let fresh = self.view().fetched.is_some_and(|t| t.elapsed() < TOOLS_TTL);
            if fresh && !conn.stale.load(Relaxed) {
                return Ok(conn.clone());
            }
            if let Ok(tools) = conn.list_tools(&self.cfg).await {
                self.set(|v| {
                    v.tools = Arc::new(tools);
                    v.fetched = Some(Instant::now());
                });
                return Ok(conn.clone());
            }
            // Listing failed: assume the connection is bad and start over.
        }
        *slot = None;
        let before = self.view();
        if before.failed_at.is_some_and(|t| t.elapsed() < RETRY_PAUSE) {
            bail!("{}", before.problem.unwrap_or_default());
        }
        self.set(|v| v.state = "connecting");
        let opened = match tokio::time::timeout(CONNECT_LIMIT, open(&self.cfg)).await {
            Ok(r) => r,
            Err(_) => Err(anyhow!(
                "no answer after {} seconds",
                CONNECT_LIMIT.as_secs()
            )),
        };
        match opened {
            Ok((conn, tools)) => {
                let conn = Arc::new(conn);
                self.set(|v| {
                    v.state = "ready";
                    v.problem = None;
                    v.protocol = Some(conn.version.clone());
                    v.tools = Arc::new(tools);
                    v.fetched = Some(Instant::now());
                    v.failed_at = None;
                });
                *slot = Some(conn.clone());
                Ok(conn)
            }
            Err(e) => {
                let problem = format!("{e:#}");
                eprintln!("MCP server \"{}\": {problem}", self.name);
                self.set(|v| {
                    v.state = "failed";
                    v.problem = Some(problem);
                    v.tools = Default::default();
                    v.failed_at = Some(Instant::now());
                });
                Err(e)
            }
        }
    }

    /// `params` is a complete tools/call params object with the server's own tool name.
    pub async fn call(self: &Arc<Self>, params: Value) -> Reply {
        let limit = Duration::from_secs(self.cfg.timeout_secs);
        let mut retried = false;
        loop {
            let conn = self.refresh().await?;
            let name = params["name"].as_str().unwrap_or_default();
            let tools = self.view().tools;
            let Some(tool) = tools.iter().find(|t| t["name"] == name) else {
                return Err(Fail::Rpc(
                    json!({"code": -32602, "message": "Unknown tool"}),
                ));
            };
            let extra = match conn.link {
                Link::Http(_) => param_headers(&tool["inputSchema"], &params["arguments"]),
                Link::Stdio(_) => vec![],
            };
            match conn
                .request("tools/call", params.clone(), &extra, limit)
                .await
            {
                Err(Fail::SessionGone) if !retried => {
                    retried = true;
                    self.disconnect().await;
                }
                other => return other,
            }
        }
    }
}

// ---- One live connection ----

pub struct Conn {
    link: Link,
    modern: bool,
    version: String,
    stale: Arc<AtomicBool>,
}

enum Link {
    Stdio(Stdio),
    Http(Http),
}

async fn open(cfg: &McpServer) -> Result<(Conn, Vec<Value>)> {
    let conn = match connect(cfg, true).await {
        // Some old servers quit when they see an unknown first message.
        Err(_) if cfg.command.is_some() => connect(cfg, false).await?,
        other => other?,
    };
    let tools = conn
        .list_tools(cfg)
        .await
        .map_err(|f| anyhow!("can't list its tools: {}", f.text()))?;
    Ok((conn, tools))
}

async fn connect(cfg: &McpServer, probe: bool) -> Result<Conn> {
    let stale = Arc::new(AtomicBool::new(false));
    let link = match (&cfg.command, &cfg.url) {
        (Some(command), _) => Link::Stdio(Stdio::start(command, cfg, stale.clone())?),
        (_, Some(url)) => Link::Http(Http::new(url, cfg)?),
        _ => bail!("no command or url"),
    };
    let mut conn = Conn {
        link,
        modern: true,
        version: MODERN.into(),
        stale,
    };
    if probe {
        match conn
            .request("server/discover", json!({}), &[], PROBE_LIMIT)
            .await
        {
            Ok(r) => {
                let speaks = |v: &str| {
                    r["supportedVersions"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|x| x == v))
                };
                if speaks(MODERN) {
                    return Ok(conn);
                }
                if !LEGACY.into_iter().any(speaks) {
                    bail!("it only speaks MCP versions this gateway doesn't know");
                }
            }
            Err(Fail::Transport(e)) if e.is::<AuthNeeded>() => return Err(e),
            Err(Fail::Transport(e))
                if e.downcast_ref::<reqwest::Error>()
                    .is_some_and(|e| e.is_connect()) =>
            {
                bail!("not running or not reachable");
            }
            Err(_) => {}
        }
        if !conn.alive() {
            bail!("the program stopped right away{}", conn.stderr_tail());
        }
    }

    // Handshake used by MCP versions before 2026-07-28.
    conn.modern = false;
    conn.version = LEGACY[0].into();
    let hello = json!({"protocolVersion": LEGACY[0], "capabilities": {}, "clientInfo": identity()});
    let hello = conn
        .request("initialize", hello, &[], CONNECT_LIMIT)
        .await
        .map_err(|f| match f {
            Fail::Transport(e) if e.is::<AuthNeeded>() => e,
            f => anyhow!("{}{}", f.text(), conn.stderr_tail()),
        })?;
    let version = hello["protocolVersion"].as_str().unwrap_or_default();
    if !LEGACY.contains(&version) {
        bail!("it chose an unknown MCP version \"{version}\"");
    }
    conn.version = version.into();
    conn.notify("notifications/initialized").await?;
    Ok(conn)
}

impl Conn {
    pub fn alive(&self) -> bool {
        match &self.link {
            Link::Stdio(s) => s.alive.load(Relaxed),
            Link::Http(_) => true,
        }
    }

    fn stderr_tail(&self) -> String {
        match &self.link {
            Link::Stdio(s) => {
                let lines = s.stderr.lock().unwrap();
                match lines.is_empty() {
                    true => String::new(),
                    false => format!(
                        ". It said: {}",
                        Vec::from_iter(lines.iter().cloned()).join(" | ")
                    ),
                }
            }
            Link::Http(_) => String::new(),
        }
    }

    pub async fn request(
        &self,
        method: &str,
        mut params: Value,
        extra: &[(String, String)],
        limit: Duration,
    ) -> Reply {
        self.fit_meta(&mut params);
        let work = async {
            match &self.link {
                Link::Stdio(s) => s.request(method, params).await,
                Link::Http(h) => h.request(self, method, params, extra).await,
            }
        };
        match tokio::time::timeout(limit, work).await {
            Ok(reply) => reply,
            Err(_) => Err(anyhow!("no answer after {} seconds", limit.as_secs()).into()),
        }
    }

    /// Rewrites `_meta` for the MCP version this server speaks.
    fn fit_meta(&self, params: &mut Value) {
        let Some(params) = params.as_object_mut() else {
            return;
        };
        let mut meta = match params.shift_remove("_meta") {
            Some(Value::Object(m)) => m,
            _ => Default::default(),
        };
        // Progress messages aren't passed on, so don't ask for them.
        meta.shift_remove("progressToken");
        if self.modern {
            meta.insert(META_VERSION.into(), json!(self.version));
            meta.entry(META_CLIENT).or_insert_with(identity);
            meta.entry(META_CAPS).or_insert(json!({}));
        } else {
            meta.retain(|k, _| !k.starts_with(META_PREFIX));
        }
        if !meta.is_empty() {
            params.insert("_meta".into(), meta.into());
        }
    }

    async fn notify(&self, method: &str) -> Result<()> {
        let msg = json!({"jsonrpc": "2.0", "method": method});
        match &self.link {
            Link::Stdio(s) => s.send(&msg),
            Link::Http(h) => {
                let sent = h.post(self, method, &msg, &[]).await;
                sent.map_err(|f| anyhow!("{}", f.text()))?;
                Ok(())
            }
        }
    }

    async fn list_tools(&self, cfg: &McpServer) -> std::result::Result<Vec<Value>, Fail> {
        self.stale.store(false, Relaxed);
        let mut tools = vec![];
        let mut cursor = Value::Null;
        for _ in 0..50 {
            let params = match &cursor {
                Value::Null => json!({}),
                c => json!({"cursor": c}),
            };
            let mut page = self.request("tools/list", params, &[], LIST_LIMIT).await?;
            if let Some(list) = page["tools"].as_array_mut() {
                tools.append(list);
            }
            cursor = page["nextCursor"].take();
            if cursor.is_null() {
                break;
            }
        }
        tools.retain(|t| {
            let Some(name) = t["name"].as_str() else {
                return false;
            };
            if let Link::Http(_) = self.link
                && let Err(e) = mirrored_params(&t["inputSchema"])
            {
                eprintln!("ignoring tool \"{name}\": {e}");
                return false;
            }
            cfg.allow_tools
                .as_ref()
                .is_none_or(|allowed| allowed.iter().any(|a| a == name))
        });
        Ok(tools)
    }
}

// ---- stdio ----

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>;

struct Stdio {
    tx: mpsc::UnboundedSender<String>,
    pending: Pending,
    next: AtomicU64,
    alive: Arc<AtomicBool>,
    stderr: Arc<Mutex<VecDeque<String>>>,
}

impl Stdio {
    fn start(command: &str, cfg: &McpServer, stale: Arc<AtomicBool>) -> Result<Self> {
        let mut cmd = Command::new(find_program(command)?);
        cmd.args(&cfg.args)
            .stdin(Pipe::piped())
            .stdout(Pipe::piped())
            .stderr(Pipe::piped())
            .kill_on_drop(true);
        for (k, v) in &cfg.env {
            cmd.env(k, expand(v)?);
        }
        if let Some(dir) = &cfg.cwd {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let mut child = cmd
            .spawn()
            .with_context(|| format!("can't start \"{command}\""))?;
        let leash = Leash::new(&child)?;
        let mut stdin = child.stdin.take().context("no stdin")?;
        let mut stdout = BufReader::new(child.stdout.take().context("no stdout")?);
        let mut errors = BufReader::new(child.stderr.take().context("no stderr")?);

        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let pending = Pending::default();
        let alive = Arc::new(AtomicBool::new(true));
        let stderr = Arc::new(Mutex::new(VecDeque::new()));

        // Writes until the connection is dropped, then lets the program exit.
        tokio::spawn(async move {
            while let Some(line) = rx.recv().await {
                if stdin.write_all(line.as_bytes()).await.is_err() || stdin.flush().await.is_err() {
                    break;
                }
            }
            drop(stdin);
            finish(child, leash).await;
        });

        let (waiting, up, reply_tx) = (pending.clone(), alive.clone(), tx.downgrade());
        tokio::spawn(async move {
            let mut line = vec![];
            while matches!(stdout.read_until(b'\n', &mut line).await, Ok(n) if n > 0) {
                if let Ok(msg) = serde_json::from_slice::<Value>(&line) {
                    receive(msg, &waiting, &stale, &reply_tx);
                }
                line.clear();
            }
            up.store(false, Relaxed);
            waiting.lock().unwrap().clear(); // wakes everyone still waiting
        });

        let tail = stderr.clone();
        tokio::spawn(async move {
            let mut line = vec![];
            while matches!(errors.read_until(b'\n', &mut line).await, Ok(n) if n > 0) {
                let text = String::from_utf8_lossy(&line).trim().to_string();
                line.clear();
                if !text.is_empty() {
                    let mut tail = tail.lock().unwrap();
                    tail.push_back(text.chars().take(300).collect());
                    if tail.len() > 4 {
                        tail.pop_front();
                    }
                }
            }
        });

        Ok(Self {
            tx,
            pending,
            next: AtomicU64::new(1),
            alive,
            stderr,
        })
    }

    fn send(&self, msg: &Value) -> Result<()> {
        self.tx
            .send(format!("{msg}\n"))
            .map_err(|_| anyhow!("the program stopped"))
    }

    async fn request(&self, method: &str, params: Value) -> Reply {
        let id = self.next.fetch_add(1, Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        let _guard = CancelOnDrop { link: self, id };
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        if !self.alive.load(Relaxed) {
            return Err(anyhow!("the program stopped").into());
        }
        let msg = rx.await.map_err(|_| anyhow!("the program stopped"))?;
        unpack(msg)
    }
}

/// Tells the server to stop when nobody is waiting for the answer any more.
struct CancelOnDrop<'a> {
    link: &'a Stdio,
    id: u64,
}

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        if self.link.pending.lock().unwrap().remove(&self.id).is_some() {
            let _ = self.link.send(&json!({
                "jsonrpc": "2.0", "method": "notifications/cancelled",
                "params": {"requestId": self.id, "reason": "no longer needed"}
            }));
        }
    }
}

fn receive(
    msg: Value,
    pending: &Pending,
    stale: &AtomicBool,
    tx: &mpsc::WeakUnboundedSender<String>,
) {
    match (msg["method"].as_str(), msg.get("id")) {
        (None, Some(id)) => {
            let waiter = id
                .as_u64()
                .and_then(|id| pending.lock().unwrap().remove(&id));
            if let Some(w) = waiter {
                let _ = w.send(msg);
            }
        }
        // Older servers may ask the client things. Only ping is supported.
        (Some(method), Some(id)) => {
            let reply = match method {
                "ping" => ok(id, json!({})),
                _ => err(id, -32601, "Method not found"),
            };
            if let Some(tx) = tx.upgrade() {
                let _ = tx.send(format!("{reply}\n"));
            }
        }
        (Some("notifications/tools/list_changed"), None) => stale.store(true, Relaxed),
        _ => {}
    }
}

async fn finish(mut child: Child, leash: Leash) {
    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
    drop(leash);
}

fn unpack(mut msg: Value) -> Reply {
    if msg["error"].is_object() {
        return Err(Fail::Rpc(msg["error"].take()));
    }
    match msg.get_mut("result") {
        Some(r) => Ok(r.take()),
        None => Err(anyhow!("the answer was not valid MCP").into()),
    }
}

// ---- HTTP ----

#[derive(Debug)]
struct AuthNeeded(u16);

impl std::fmt::Display for AuthNeeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "it refused access ({}). Check the token in its headers",
            self.0
        )
    }
}
impl std::error::Error for AuthNeeded {}

struct Http {
    client: reqwest::Client,
    url: String,
    session: Mutex<Option<String>>,
    next: AtomicU64,
}

impl Http {
    fn new(url: &str, cfg: &McpServer) -> Result<Self> {
        Ok(Self {
            client: reqwest::Client::builder()
                .default_headers(header_map(&cfg.headers)?)
                .connect_timeout(Duration::from_secs(10))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            url: expand(url)?,
            session: Mutex::new(None),
            next: AtomicU64::new(1),
        })
    }

    async fn post(
        &self,
        conn: &Conn,
        method: &str,
        msg: &Value,
        extra: &[(String, String)],
    ) -> std::result::Result<reqwest::Response, Fail> {
        let mut req = self
            .client
            .post(&self.url)
            .header(header::ACCEPT, "application/json, text/event-stream")
            .json(msg);
        if method != "initialize" {
            req = req.header("MCP-Protocol-Version", &conn.version);
        }
        if conn.modern {
            req = req.header("Mcp-Method", method);
            if let Some(name) = msg["params"]["name"].as_str() {
                req = req.header("Mcp-Name", encode_header(name));
            }
            for (k, v) in extra {
                req = req.header(k, v);
            }
        }
        let session = self.session.lock().unwrap().clone();
        if let Some(s) = &session {
            req = req.header("Mcp-Session-Id", s);
        }
        let res = req.send().await.map_err(|e| e.without_url())?;
        match res.status() {
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                Err(AuthNeeded(res.status().as_u16()).into())
            }
            StatusCode::NOT_FOUND if session.is_some() => Err(Fail::SessionGone),
            _ => Ok(res),
        }
    }

    async fn request(
        &self,
        conn: &Conn,
        method: &str,
        params: Value,
        extra: &[(String, String)],
    ) -> Reply {
        let id = self.next.fetch_add(1, Relaxed);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let res = self.post(conn, method, &msg, extra).await?;
        if method == "initialize"
            && let Some(s) = res.headers().get("mcp-session-id")
        {
            *self.session.lock().unwrap() = s.to_str().ok().map(String::from);
        }
        let status = res.status();
        let is_sse = res
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream"));
        if is_sse && status.is_success() {
            let mut sse = Sse::default();
            let mut body = res.bytes_stream();
            while let Some(chunk) = body.next().await {
                for event in sse.feed(&chunk.map_err(|e| e.without_url())?) {
                    if let Ok(msg) = serde_json::from_str::<Value>(&event)
                        && msg["id"] == id
                        && msg["method"].is_null()
                    {
                        return unpack(msg);
                    }
                }
            }
            return Err(anyhow!("the stream ended without an answer").into());
        }
        let body = res.bytes().await.map_err(|e| e.without_url())?;
        match serde_json::from_slice::<Value>(&body) {
            Ok(msg) if status.is_success() || msg["error"]["code"].is_i64() => unpack(msg),
            _ => Err(anyhow!("it answered {status}, which isn't valid MCP").into()),
        }
    }
}
