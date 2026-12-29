//! Talks to the gateway in the background. What comes back waits in `news` until the
//! window is drawn again.

use crate::{
    pictures::{self, Data},
    place,
};
use eframe::egui::Context;
use futures_util::StreamExt;
use reqwest::{Client, Method};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{Receiver, Sender, channel},
    },
    time::Duration,
};
use tokio::{runtime::Runtime, sync::Notify, task::AbortHandle};

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Status {
    pub address: String,
    pub engine: Option<EngineInfo>,
    pub providers: Vec<Provider>,
    pub aliases: BTreeMap<String, Value>,
    pub mcp: Vec<Mcp>,
    /// Nothing if asking about files is turned off.
    pub files: Option<Files>,
}

/// The user's folders with documents.
#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Files {
    pub folders: Vec<Documents>,
    /// Files done and in all, while some are being read.
    pub work: Option<[u64; 2]>,
    /// The model that finds passages by meaning.
    pub meaning: Option<String>,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Documents {
    /// As the gateway calls it, and as people do.
    pub path: String,
    pub shown: String,
    pub files: u64,
    pub others: u64,
    /// Names, each with why it can't be read.
    pub unread: Vec<[String; 2]>,
    pub missing: bool,
}

/// Where an answer comes from.
#[derive(Default, Debug, Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Source {
    pub file: String,
    pub path: String,
    pub page: u64,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Passage {
    #[serde(flatten)]
    source: Source,
    text: String,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct EngineInfo {
    pub installed: Vec<Installed>,
    pub pulls: BTreeMap<String, Pull>,
    pub folders: Vec<Folder>,
    pub status: Engine,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Installed {
    pub name: String,
    pub bytes: u64,
    pub from_ollama: bool,
    pub from_folder: bool,
    /// It can look at pictures.
    pub sees: bool,
    /// It understands sound.
    pub hears: bool,
    /// The user made it out of another one.
    pub made: Option<Made>,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Made {
    pub from: String,
    pub extras: Extras,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Extras {
    pub system: Option<String>,
    pub settings: BTreeMap<String, Value>,
}

/// A folder of the user's with model files.
#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Folder {
    pub path: String,
    pub models: usize,
    /// Model files that can't be used.
    pub others: usize,
    pub missing: bool,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Pull {
    pub done: u64,
    pub total: u64,
    pub state: String,
    pub problem: Option<String>,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Engine {
    pub card: Option<String>,
    pub memory: Option<Memory>,
    pub loaded: Option<String>,
    pub context: Option<u64>,
    pub context_setting: Option<u64>,
    pub offload: bool,
    pub sharp: bool,
    pub layers: Option<[u64; 2]>,
    pub in_ram: Option<u64>,
    pub tokens_per_second: Option<f64>,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Memory {
    pub used: u64,
    pub free: u64,
    pub total: u64,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Provider {
    pub name: String,
    pub online: bool,
    pub problem: Option<String>,
    pub models: Vec<String>,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Mcp {
    pub name: String,
    pub view: McpView,
    pub tools: Vec<Value>,
}

#[derive(Default, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct McpView {
    pub state: String,
    pub problem: Option<String>,
}

#[derive(Default, Deserialize, Clone)]
#[serde(default)]
pub struct Saved {
    pub on: bool,
    pub chats: Vec<Title>,
}

#[derive(Default, Deserialize, Clone)]
#[serde(default)]
pub struct Title {
    pub id: String,
    pub title: Option<String>,
    pub model: Option<String>,
}

#[derive(Default, Deserialize, Clone)]
#[serde(default)]
pub struct Found {
    pub name: String,
    pub downloads: u64,
    pub parameters: u64,
    pub embeds: bool,
    /// "card", "ram", "no" or "" if it isn't known.
    pub place: String,
    // Only with advice.
    pub title: String,
    pub why: String,
}

#[derive(Default, Deserialize, Clone)]
#[serde(default)]
pub struct Version {
    pub name: String,
    pub version: String,
    pub bytes: u64,
    pub place: String,
    /// The one to take.
    pub best: bool,
    pub meaning: String,
}

/// How a reply ended.
#[derive(Default, Clone, Debug)]
pub struct End {
    pub tokens: u64,
    /// Tokens the chat takes up, and how many there is room for. 0 if not known.
    pub used: u64,
    pub room: u64,
    /// It ended because there was no more room, or at its limit.
    pub cut: bool,
}

/// Which line of the window an answer belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Spot {
    Chats,
    Install,
    Make,
    Folders,
    Files,
    /// A folder with files is no longer used.
    Forget,
    Settings,
    Address,
}

pub enum News {
    Status(Result<Box<Status>, String>),
    Chats(Saved),
    Opened(String, Value),
    Piece {
        run: u64,
        text: String,
        thinking: String,
    },
    /// What the model gets to read for a reply.
    Sources(u64, Vec<Source>),
    End(u64, Result<End, String>),
    Found(Result<Vec<Found>, String>),
    Advice(Result<Vec<Found>, String>),
    Versions(String, Result<Vec<Version>, String>),
    Picture(Result<Data, String>),
    /// What is on the screen.
    Screen(Result<Data, String>),
    /// Something the user asked for worked, or not.
    Said(Spot, Result<String, String>),
}

/// Sends a request to wherever the gateway is now.
#[derive(Clone)]
struct Line {
    http: Client,
    fixed: Option<String>,
}

impl Line {
    fn request(&self, method: Method, path: &str) -> Result<reqwest::RequestBuilder, String> {
        let (base, key) = match &self.fixed {
            Some(base) => (base.clone(), None),
            None => {
                let found = place::place();
                let (at, key) = found.ok_or("gateway.toml is missing or can't be read")?;
                (format!("http://{at}"), key)
            }
        };
        let request = self.http.request(method, base + path);
        Ok(match key {
            Some(key) => request.bearer_auth(key),
            None => request,
        })
    }

    async fn send(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<reqwest::Response, String> {
        let mut request = self.request(method, path)?;
        if let Some(body) = body {
            request = request.json(body);
        }
        let sent = request.send().await;
        let answer = sent.map_err(|_| "Crabbo isn't answering. Is it still on?".to_string())?;
        if answer.status().is_success() {
            return Ok(answer);
        }
        let status = answer.status();
        let body: Value = answer.json().await.unwrap_or_default();
        let why = body["error"]["message"].as_str().or(body["error"].as_str());
        Err(why.map_or(format!("Crabbo answered {status}"), String::from))
    }

    async fn call<T: serde::de::DeserializeOwned>(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<T, String> {
        let answer = self.send(method, path, body.as_ref()).await?;
        answer
            .json()
            .await
            .map_err(|_| "Crabbo gave an answer this app doesn't understand".into())
    }
}

pub struct Net {
    work: Runtime,
    line: Line,
    ctx: Context,
    post: Sender<News>,
    pub news: Receiver<News>,
    again: Arc<Notify>,
    /// The window is in use, so it should be up to date.
    pub watched: Arc<AtomicBool>,
}

impl Net {
    /// `fixed` is an address to use instead of the one in gateway.toml.
    pub fn new(ctx: &Context, fixed: Option<String>) -> Self {
        let mut work = tokio::runtime::Builder::new_multi_thread();
        let work = work.worker_threads(1).enable_all().build();
        let http = Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .build();
        let (post, news) = channel();
        let net = Self {
            work: work.expect("can't start the background work"),
            line: Line {
                http: http.expect("can't set up connections"),
                fixed,
            },
            ctx: ctx.clone(),
            post,
            news,
            again: Arc::default(),
            watched: Arc::new(AtomicBool::new(true)),
        };
        net.watch();
        net
    }

    /// Asks how things are every few seconds, and draws only when something changed.
    fn watch(&self) {
        let (line, post, ctx) = (self.line.clone(), self.post.clone(), self.ctx.clone());
        let (again, watched) = (self.again.clone(), self.watched.clone());
        self.work.spawn(async move {
            let mut last = None;
            loop {
                let now: Result<Status, _> = line.call(Method::GET, "/api/status", None).await;
                if last.as_ref() != Some(&now) {
                    last = Some(now.clone());
                    if post.send(News::Status(now.map(Box::new))).is_err() {
                        return;
                    }
                    ctx.request_repaint();
                }
                let wait = if watched.load(Relaxed) { 3 } else { 15 };
                let _ = tokio::time::timeout(Duration::from_secs(wait), again.notified()).await;
            }
        });
    }

    /// Looks at the gateway's state right away.
    pub fn refresh(&self) {
        self.again.notify_one();
    }

    fn ask<T, F>(&self, method: Method, path: String, body: Option<Value>, news: F)
    where
        T: serde::de::DeserializeOwned + Send + 'static,
        F: FnOnce(Result<T, String>) -> News + Send + 'static,
    {
        let (line, post, ctx) = (self.line.clone(), self.post.clone(), self.ctx.clone());
        let again = self.again.clone();
        self.work.spawn(async move {
            let result = line.call(method, &path, body).await;
            let _ = post.send(news(result));
            again.notify_one();
            ctx.request_repaint();
        });
    }

    /// Changes something, and says `done` in its place when it worked.
    pub fn change(&self, spot: Spot, path: &str, body: Value, done: &str) {
        let done = done.to_string();
        self.ask(
            Method::POST,
            path.into(),
            Some(body),
            move |r: Result<Value, _>| News::Said(spot, r.map(|_| done)),
        );
    }

    pub fn chats(&self) {
        self.ask(Method::GET, "/api/chats".into(), None, |r| match r {
            Ok(saved) => News::Chats(saved),
            Err(e) => News::Said(Spot::Chats, Err(e)),
        });
    }

    pub fn open(&self, id: &str) {
        let path = format!("/api/chats/{id}");
        let id = id.to_string();
        self.ask(Method::GET, path, None, move |r| match r {
            Ok(chat) => News::Opened(id, chat),
            Err(e) => News::Said(Spot::Chats, Err(e)),
        });
    }

    /// Saves a chat, or deletes it without `chat`, and lists them again.
    pub fn keep(&self, id: &str, chat: Option<Value>) {
        let (line, post, ctx) = (self.line.clone(), self.post.clone(), self.ctx.clone());
        let path = format!("/api/chats/{id}");
        let how = match chat {
            Some(_) => Method::POST,
            None => Method::DELETE,
        };
        self.work.spawn(async move {
            let done: Result<Value, _> = line.call(how, &path, chat).await;
            if let Err(e) = done {
                let _ = post.send(News::Said(Spot::Chats, Err(e)));
            }
            if let Ok(saved) = line.call(Method::GET, "/api/chats", None).await {
                let _ = post.send(News::Chats(saved));
            }
            ctx.request_repaint();
        });
    }

    pub fn find(&self, words: &str) {
        let path = format!("/api/engine/search?q={}", encode(words));
        self.ask(Method::GET, path, None, |r: Result<Value, _>| {
            News::Found(r.map(|v| serde_json::from_value(v["models"].clone()).unwrap_or_default()))
        });
    }

    pub fn advice(&self) {
        let path = "/api/engine/advice".into();
        self.ask(Method::GET, path, None, |r: Result<Value, _>| {
            News::Advice(r.map(|v| serde_json::from_value(v["models"].clone()).unwrap_or_default()))
        });
    }

    /// Lets the user choose a folder with models, and uses it.
    pub fn choose_folder(&self) {
        let (line, post, ctx) = (self.line.clone(), self.post.clone(), self.ctx.clone());
        let again = self.again.clone();
        self.work.spawn(async move {
            let ask = || {
                rfd::FileDialog::new()
                    .set_title("Folder with models")
                    .pick_folder()
            };
            let Ok(Some(path)) = tokio::task::spawn_blocking(ask).await else {
                return;
            };
            add_folder(&line, &post, &path.to_string_lossy()).await;
            again.notify_one();
            ctx.request_repaint();
        });
    }

    /// Lets the user choose a folder with documents.
    pub fn choose_documents(&self) {
        let (line, post, ctx) = (self.line.clone(), self.post.clone(), self.ctx.clone());
        let again = self.again.clone();
        self.work.spawn(async move {
            let ask = || {
                rfd::FileDialog::new()
                    .set_title("Folder with your files")
                    .pick_folder()
            };
            let Ok(Some(path)) = tokio::task::spawn_blocking(ask).await else {
                return;
            };
            let body = Some(json!({"add": path.to_string_lossy()}));
            let done: Result<Value, _> = line.call(Method::POST, "/api/files", body).await;
            let said = done.map(|_| "Added. Turn on \"My files\" below a chat to use it.".into());
            let _ = post.send(News::Said(Spot::Files, said));
            again.notify_one();
            ctx.request_repaint();
        });
    }

    pub fn add_folder(&self, path: String) {
        let (line, post, ctx) = (self.line.clone(), self.post.clone(), self.ctx.clone());
        let again = self.again.clone();
        self.work.spawn(async move {
            add_folder(&line, &post, &path).await;
            again.notify_one();
            ctx.request_repaint();
        });
    }

    /// Gets pictures and sounds ready in the background, which takes a moment for large ones.
    pub fn pictures(&self, make: impl FnOnce() -> Vec<Result<Data, String>> + Send + 'static) {
        let (post, ctx) = (self.post.clone(), self.ctx.clone());
        self.work.spawn_blocking(move || {
            for picture in make() {
                let _ = post.send(News::Picture(picture));
            }
            ctx.request_repaint();
        });
    }

    /// Takes a picture of the screen, without the small window on it.
    #[cfg(windows)]
    pub fn look(&self, screen: crate::screen::Screen) {
        let (post, ctx) = (self.post.clone(), self.ctx.clone());
        self.work.spawn_blocking(move || {
            let _ = post.send(News::Screen(screen.take(crate::ask::TITLE)));
            ctx.request_repaint();
        });
    }

    pub fn choose_pictures(&self) {
        self.pictures(|| {
            let ask = rfd::FileDialog::new()
                .set_title("Pictures and sounds")
                .add_filter(
                    "Pictures and sounds",
                    &[&pictures::KINDS[..], &pictures::SOUNDS].concat(),
                );
            let files = ask.pick_files().unwrap_or_default();
            files.iter().map(|f| pictures::open(f)).collect()
        });
    }

    pub fn versions(&self, name: &str) {
        let path = format!("/api/engine/versions?q={}", encode(name));
        let name = name.to_string();
        self.ask(Method::GET, path, None, move |r: Result<Value, _>| {
            let list = r.map(|v| serde_json::from_value(v["versions"].clone()).unwrap_or_default());
            News::Versions(name, list)
        });
    }

    /// Turns the gateway on or off, as the crab next to the clock does.
    pub fn turn(&self, on: bool) {
        let (post, ctx, again) = (self.post.clone(), self.ctx.clone(), self.again.clone());
        self.work.spawn_blocking(move || {
            let ran = place::crabbo(if on { "on" } else { "off" }).output();
            let result = match ran {
                Ok(o) if o.status.success() => Ok(String::new()),
                Ok(o) => {
                    let said = String::from_utf8_lossy(&o.stderr).trim().to_string();
                    Err(match said.is_empty() {
                        true => "That didn't work. Double-click start.bat to see why.".into(),
                        false => said,
                    })
                }
                Err(_) => Err("crabbo.exe isn't in the same folder as this app".into()),
            };
            let _ = post.send(News::Said(Spot::Settings, result));
            again.notify_one();
            ctx.request_repaint();
        });
    }

    /// Asks a model. The reply arrives as pieces with this `run`; stopping the task
    /// stops the model too. With `files` it gets to read what fits in the user's files.
    /// That and a `quick` answer come without thinking about it at length first.
    pub fn say(
        &self,
        run: u64,
        model: &str,
        messages: Vec<Value>,
        files: bool,
        quick: bool,
    ) -> AbortHandle {
        let (line, post, ctx) = (self.line.clone(), self.post.clone(), self.ctx.clone());
        let mut body = json!({"model": model, "messages": messages, "stream": true,
            "stream_options": {"include_usage": true}});
        // Models elsewhere may not know the word.
        if (quick || files) && model.starts_with("local/") {
            body["think"] = json!(false);
        }
        let task = self.work.spawn(async move {
            let piece = |text: &str, thinking: &str| {
                let _ = post.send(News::Piece {
                    run,
                    text: text.into(),
                    thinking: thinking.into(),
                });
                ctx.request_repaint();
            };
            let work = async {
                if files {
                    let found = look_up(&line, &mut body).await?;
                    let _ = post.send(News::Sources(run, found));
                }
                reply(&line, &body, piece).await
            };
            let end = work.await;
            let _ = post.send(News::End(run, end));
            ctx.request_repaint();
        });
        task.abort_handle()
    }
}

async fn add_folder(line: &Line, post: &Sender<News>, path: &str) {
    let body = Some(json!({"add": path}));
    let done: Result<Value, _> = line.call(Method::POST, "/api/engine/folders", body).await;
    let said = done.map(|v| {
        let count = |k: &str| v["folder"][k].as_u64().unwrap_or(0);
        match (count("models"), count("others")) {
            (0, 0) => "Added, but there are no model files (.gguf) in it yet.".into(),
            (0, n) => format!("Added, but Crabbo can't run any of the {n} model files in it yet."),
            (n, 0) => format!("Added. {n} models are ready to use."),
            (n, m) => {
                format!("Added. {n} models are ready to use. Crabbo can't run {m} others yet.")
            }
        }
    });
    let _ = post.send(News::Said(Spot::Folders, said));
}

/// The text of a message, which may have pictures and sounds as well.
fn text_of(m: &Value) -> String {
    let parts = m["content"].as_array().into_iter().flatten();
    let parts: Vec<&str> = parts.filter_map(|p| p["text"].as_str()).collect();
    match m["content"].as_str() {
        Some(text) => text.into(),
        None => parts.join("\n"),
    }
}

/// Puts passages from the user's files with the last question.
async fn look_up(line: &Line, body: &mut Value) -> Result<Vec<Source>, String> {
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let mut asked = messages.iter().rev().filter(|m| m["role"] == "user");
    let last = asked.next().cloned().unwrap_or_default();
    let before = asked.next().map(text_of).unwrap_or_default();
    let mut question = text_of(&last);
    let sounds = last["content"].as_array().into_iter().flatten();
    let sounds: Vec<&Value> = sounds.filter(|p| p["type"] == "input_audio").collect();
    if question.is_empty() && !sounds.is_empty() {
        // What was spoken has to be written down before it can be looked for.
        let ask = "Write down exactly what is said here. Nothing else.";
        let ask = json!({"type": "text", "text": ask});
        let parts: Vec<Value> = sounds.into_iter().cloned().chain([ask]).collect();
        let body = json!({"model": body["model"], "think": false, "max_tokens": 300,
            "messages": [{"role": "user", "content": parts}]});
        let path = "/v1/chat/completions";
        let heard: Value = line.call(Method::POST, path, Some(body)).await?;
        question = text_of(&heard["choices"][0]["message"]);
    }
    let ask = json!({"question": question, "before": before});
    let found: Value = line
        .call(Method::POST, "/api/files/search", Some(ask))
        .await?;
    let found: Vec<Passage> = serde_json::from_value(found["passages"].clone()).unwrap_or_default();
    let text = with_passages(&question, &found);
    let last = body["messages"].as_array_mut().and_then(|m| m.last_mut());
    if let Some(content) = last.map(|m| &mut m["content"]) {
        match content.as_array_mut() {
            Some(parts) => {
                parts.retain(|p| p["type"] != "text");
                parts.push(json!({"type": "text", "text": text}));
            }
            None => *content = json!(text),
        }
    }
    Ok(found.into_iter().map(|p| p.source).collect())
}

/// What the model gets instead of the bare question.
fn with_passages(question: &str, found: &[Passage]) -> String {
    if found.is_empty() {
        return format!(
            "{question}\n\n(Nothing in my files fits this question. Say so in one sentence, then answer as well as you can.)"
        );
    }
    let mut text = "These passages from my files may help with my question.\n".to_string();
    for (i, p) in found.iter().enumerate() {
        let page = match p.source.page {
            0 => String::new(),
            n => format!(", page {n}"),
        };
        text += &format!("\n[{}] {}{page}:\n{}\n", i + 1, p.source.file, p.text);
    }
    text + &format!(
        "\nMy question: {question}\n\nAnswer from the passages where they fit. After each sentence that uses one, put its number, such as [1]. If the answer isn't in them, say that you didn't find it in my files."
    )
}

/// Reads a reply while it is written.
async fn reply(line: &Line, body: &Value, piece: impl Fn(&str, &str)) -> Result<End, String> {
    let answer = line.send(Method::POST, "/v1/chat/completions", Some(body));
    let mut stream = answer.await?.bytes_stream();
    let (mut buffer, mut end) = (vec![], End::default());
    while let Some(bytes) = stream.next().await {
        buffer.extend(bytes.map_err(|_| "The reply broke off. Is Crabbo still on?")?);
        while let Some(n) = buffer.iter().position(|b| *b == b'\n') {
            let row: Vec<u8> = buffer.drain(..=n).collect();
            read(&row, &mut end, &piece)?;
        }
    }
    Ok(end)
}

/// One line of a reply.
fn read(row: &[u8], end: &mut End, piece: &impl Fn(&str, &str)) -> Result<(), String> {
    let row = String::from_utf8_lossy(row);
    let Some(data) = row.trim().strip_prefix("data:") else {
        return Ok(());
    };
    let Ok(v) = serde_json::from_str::<Value>(data) else {
        return Ok(()); // [DONE]
    };
    if !v["error"].is_null() {
        let why = v["error"]["message"].as_str();
        return Err(why.unwrap_or("The model failed").into());
    }
    let usage = &v["usage"];
    if usage.is_object() {
        let count = |k: &str| usage[k].as_u64().unwrap_or(0);
        end.tokens = count("completion_tokens");
        end.used = count("prompt_tokens") + end.tokens;
        end.room = count("context_length");
    }
    let choice = &v["choices"][0];
    end.cut |= choice["finish_reason"] == "length";
    let part = |k: &str| choice["delta"][k].as_str().unwrap_or("");
    let thought = match part("reasoning") {
        "" => part("reasoning_content"),
        t => t,
    };
    if !part("content").is_empty() || !thought.is_empty() {
        piece(part("content"), thought);
    }
    Ok(())
}

fn encode(text: &str) -> String {
    let safe = |b: u8| b.is_ascii_alphanumeric() || b"-._~".contains(&b);
    let one = |b: u8| match safe(b) {
        true => (b as char).to_string(),
        false => format!("%{b:02X}"),
    };
    text.trim().bytes().map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn reads_replies() {
        let (seen, mut end) = (RefCell::new(vec![]), End::default());
        let piece = |t: &str, h: &str| seen.borrow_mut().push(format!("{t}|{h}"));
        for row in [
            r#"data: {"choices":[{"delta":{"role":"assistant","content":""}}]}"#,
            r#"data: {"choices":[{"delta":{"reasoning":"hm"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"context_length":600}}"#,
            "data: [DONE]",
            "",
        ] {
            read(row.as_bytes(), &mut end, &piece).unwrap();
        }
        assert_eq!(*seen.borrow(), ["|hm", "Hi|"]);
        let all = (end.tokens, end.used, end.room, end.cut);
        assert_eq!(all, (2, 7, 600, true));
        let broken = br#"data: {"error":{"message":"no"}}"#;
        assert_eq!(read(broken, &mut end, &piece), Err("no".into()));
    }

    #[test]
    fn puts_passages_with_a_question() {
        let one = json!({"file": "a.pdf", "path": "D:/a.pdf", "page": 3, "text": "Crabs."});
        let found: Vec<Passage> = serde_json::from_value(json!([one])).unwrap();
        assert_eq!(found[0].source.page, 3);
        let text = with_passages("Why?", &found);
        assert!(text.contains("[1] a.pdf, page 3:\nCrabs.\n") && text.contains("question: Why?"));
        assert!(with_passages("Why?", &[]).starts_with("Why?"));
        let parts = json!({"content": [{"type": "image_url"}, {"type": "text", "text": "Hi"}]});
        assert_eq!(text_of(&parts), "Hi");
        assert_eq!(text_of(&json!({"content": "Ho"})), "Ho");
    }

    #[test]
    fn encodes_words() {
        assert_eq!(encode(" a/b c&d "), "a%2Fb%20c%26d");
    }
}
