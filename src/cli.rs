//! The commands for a terminal, such as on, off, run, list and pull.
//!
//! They talk to the gateway that is already running, so a model isn't loaded twice.
//! When there is none, a private one starts inside the command and ends with it.

use crate::{
    App, config,
    engine::custom::{read_modelfile, value},
    logs::Logs,
    router,
};
use anyhow::{Context, Result, bail};
use base64::prelude::*;
use reqwest::Method;
use serde_json::{Map, Value, json};
use std::{
    io::{BufRead, IsTerminal, Read, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Gateway {
    http: reqwest::Client,
    address: SocketAddr,
    key: Option<String>,
}

impl Gateway {
    fn new(address: SocketAddr, cfg: &config::Config) -> Result<Self> {
        let key = cfg.server.api_key_env.as_deref().map(config::env_value);
        Ok(Self {
            http: reqwest::Client::builder()
                .no_proxy()
                // It's on this PC. Windows would try for two seconds.
                .connect_timeout(Duration::from_millis(500))
                .build()?,
            address,
            key: key.transpose()?,
        })
    }

    /// The one that is running, if it is.
    async fn running(cfg: &config::Config) -> Result<Option<Self>> {
        let mut address = cfg.server.listen;
        if address.ip().is_unspecified() {
            address.set_ip(IpAddr::V4(Ipv4Addr::LOCALHOST));
        }
        let it = Self::new(address, cfg)?;
        // Something else may be at that address, such as Ollama itself.
        let about = it.call(Method::GET, "version", None);
        let about = tokio::time::timeout(Duration::from_secs(3), async {
            anyhow::Ok(about.await?.json::<Value>().await?)
        });
        let ours = matches!(about.await, Ok(Ok(v)) if v["rust_gateway"].is_string());
        Ok(ours.then_some(it))
    }

    /// One only for this command.
    async fn private(mut cfg: config::Config, base: &Path) -> Result<Self> {
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let address = listener.local_addr()?;
        cfg.server.listen = address;
        let it = Self::new(address, &cfg)?;
        let app = App::new(cfg, Logs::new(None)?, base)?;
        tokio::spawn(async move { axum::serve(listener, router(app)).await });
        Ok(it)
    }

    async fn call(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<reqwest::Response> {
        let url = format!("http://{}/api/{path}", self.address);
        let mut request = self.http.request(method, url);
        if let Some(key) = &self.key {
            request = request.bearer_auth(key);
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        let answer = request.send().await?;
        if answer.status().is_success() {
            return Ok(answer);
        }
        let status = answer.status();
        let body: Value = answer.json().await.unwrap_or_default();
        let why = &body["error"];
        match why.as_str().or(why["message"].as_str()) {
            Some(why) => bail!("{why}"),
            None => bail!("the gateway answered {status}"),
        }
    }

    /// Hands over each line of an answer as it arrives.
    async fn stream(
        &self,
        path: &str,
        body: Value,
        mut each: impl FnMut(&Value) -> Result<()>,
    ) -> Result<()> {
        let mut answer = self.call(Method::POST, path, Some(body)).await?;
        let mut held: Vec<u8> = vec![];
        while let Some(part) = answer.chunk().await? {
            held.extend_from_slice(&part);
            while let Some(end) = held.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = held.drain(..=end).collect();
                let line: Value = serde_json::from_slice(&line)?;
                if let Some(why) = line["error"].as_str() {
                    bail!("{why}");
                }
                each(&line)?;
            }
        }
        Ok(())
    }

    async fn models(&self, path: &str) -> Result<Vec<Value>> {
        let mut all: Value = self.call(Method::GET, path, None).await?.json().await?;
        Ok(all["models"]
            .as_array_mut()
            .map(std::mem::take)
            .unwrap_or_default())
    }
}

fn gb(v: &Value) -> String {
    match v.as_u64() {
        None | Some(0) => "-".into(),
        Some(n) => format!("{:.2} GB", n as f64 / 1e9),
    }
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

/// Whether someone who types `asked` means the model `name`.
fn means(asked: &str, name: &str) -> bool {
    let bare = |n: &str| {
        let n = n.strip_prefix("local/").unwrap_or(n);
        let n = n.strip_prefix("ollama/").unwrap_or(n);
        n.strip_suffix(":latest").unwrap_or(n).to_lowercase()
    };
    bare(asked) == bare(name)
}

/// Lines up columns, like Ollama does.
fn table(rows: &[Vec<String>]) {
    let columns = rows.first().map_or(0, Vec::len);
    let wide: Vec<usize> = (0..columns)
        .map(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0))
        .collect();
    for row in rows {
        let cells = row.iter().zip(&wide).map(|(v, w)| format!("{v:<w$}"));
        println!("{}", cells.collect::<Vec<_>>().join("    ").trim_end());
    }
}

/// Starts the gateway without a window, so that it outlives this terminal.
pub async fn on(cfg: config::Config, settings: &Path, usual: bool) -> Result<()> {
    let program = std::env::current_exe()?;
    if Gateway::running(&cfg).await?.is_some() {
        println!("Crabbo is on already.");
    } else {
        let settings = std::path::absolute(settings)?;
        let mut run = hidden(&program);
        run.arg("serve").arg("--config").arg(&settings);
        if let Some(folder) = settings.parent() {
            run.current_dir(folder);
        }
        let mut child = run.spawn().context("can't start the gateway")?;
        let start = Instant::now();
        while Gateway::running(&cfg).await?.is_none() {
            if child.try_wait()?.is_some() || start.elapsed() > Duration::from_secs(20) {
                bail!("the gateway didn't start. Run `crabbo` without anything else to see why");
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        println!("Crabbo is on. Dashboard: http://{}/", cfg.server.listen);
    }
    // The crab next to the clock, unless that is what asked for this. It shows once
    // only, and knows only the usual settings.
    let switch = program.with_file_name("crabbo-switch.exe");
    if usual && switch.is_file() && std::env::var_os("CRABBO_SWITCH").is_none() {
        let _ = hidden(&switch).spawn();
    }
    Ok(())
}

/// A program that has no window and nothing to do with this one's terminal.
fn hidden(program: &Path) -> std::process::Command {
    let mut run = std::process::Command::new(program);
    run.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::{
            Foundation::{HANDLE_FLAG_INHERIT, SetHandleInformation},
            System::{
                Console::{GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE},
                Threading::{CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW},
            },
        };
        run.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
        // Otherwise it would hold on to them, and whoever reads what this command
        // prints would wait for as long as the gateway runs.
        for which in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
            unsafe { SetHandleInformation(GetStdHandle(which), HANDLE_FLAG_INHERIT, 0) };
        }
    }
    run
}

/// Whether a program is still there.
#[cfg(windows)]
fn alive(process: u32) -> bool {
    use windows_sys::Win32::{
        Foundation::{CloseHandle, WAIT_TIMEOUT},
        System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject},
    };
    unsafe {
        let it = OpenProcess(PROCESS_SYNCHRONIZE, 0, process);
        if it.is_null() {
            return false;
        }
        let alive = WaitForSingleObject(it, 0) == WAIT_TIMEOUT;
        CloseHandle(it);
        alive
    }
}
#[cfg(not(windows))]
fn alive(_: u32) -> bool {
    false
}

async fn off(gateway: &Gateway, cfg: &config::Config) -> Result<()> {
    let answer = gateway.call(Method::POST, "off", None).await?;
    let answer: Value = answer.json().await?;
    let process = answer["process"].as_u64().unwrap_or(0) as u32;
    let start = Instant::now();
    // Its memory, and the card's, is only free once it has ended.
    while alive(process) || Gateway::running(cfg).await?.is_some() {
        if start.elapsed() > Duration::from_secs(20) {
            bail!("the gateway is still running");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    println!("Crabbo is off. Turn it on again with: crabbo on");
    Ok(())
}

/// `args` are the command and what follows it, `base` the folder of the settings.
pub async fn run(cfg: config::Config, base: &Path, args: &[&str]) -> Result<()> {
    let running = Gateway::running(&cfg).await?;
    let (command, rest) = args.split_first().context("no command")?;
    let gateway = match (running, *command) {
        (Some(g), "off") => return off(&g, &cfg).await,
        (Some(g), _) => g,
        (None, "off") => {
            println!("Crabbo is off already.");
            return Ok(());
        }
        (None, "ps" | "stop") => {
            println!("The gateway isn't running, so no model is loaded.");
            return Ok(());
        }
        (None, _) => Gateway::private(cfg, base).await?,
    };
    let mut own = Own::default();
    let words = match *command {
        "run" => own.flags(rest)?,
        _ => rest.to_vec(),
    };
    let rest = &words[..];
    let model = rest.first().copied().unwrap_or_default();
    match *command {
        "run" if model.is_empty() => bail!("which model? Such as: crabbo run qwen3.5:4b"),
        "list" | "ls" => list(&gateway).await,
        "ps" => ps(&gateway).await,
        "stop" => stop(&gateway, model).await,
        "pull" => pull(&gateway, model).await,
        "rm" => {
            let body = json!({"model": model});
            gateway.call(Method::DELETE, "delete", Some(body)).await?;
            println!("Deleted {model}");
            Ok(())
        }
        "cp" => {
            let to = rest.get(1).copied().unwrap_or_default();
            let body = json!({"source": model, "destination": to});
            gateway.call(Method::POST, "copy", Some(body)).await?;
            println!("Copied {model} to {to}. It uses the same file, so it takes no more room.");
            Ok(())
        }
        "create" => create(&gateway, model, rest.get(2).unwrap_or(&"Modelfile")).await,
        "show" => show(&gateway, model, rest.len() > 1).await,
        "run" => chat(&gateway, model, &rest[1..].join(" "), own).await,
        _ => bail!("unknown command"),
    }
}

async fn list(gateway: &Gateway) -> Result<()> {
    let all = gateway.models("tags").await?;
    if all.is_empty() {
        println!("No models yet. Try: crabbo pull Qwen/Qwen3-4B-GGUF:Q4_K_M");
        return Ok(());
    }
    let mut rows = vec![["NAME", "SIZE", "ADDED"].map(String::from).to_vec()];
    rows.extend(all.iter().map(|m| {
        let here = m["size"] != 0;
        // Others are short names, or belong to another program.
        let day = text(&m["modified_at"]).get(..10).filter(|_| here);
        let name = text(&m["name"]).to_string();
        vec![name, gb(&m["size"]), day.unwrap_or("-").into()]
    }));
    table(&rows);
    Ok(())
}

async fn ps(gateway: &Gateway) -> Result<()> {
    let all = gateway.models("ps").await?;
    if all.is_empty() {
        println!("No model is loaded.");
        return Ok(());
    }
    let status = gateway.call(Method::GET, "status", None).await?;
    let status: Value = status.json().await?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    // Always, or for longer than anyone would wait.
    let left = status["engine"]["status"]["until"].as_u64();
    let left = left.map(|t| t.saturating_sub(now)).filter(|s| *s < 86_400);
    let stays = match left {
        None => "until stopped".to_string(),
        Some(s) if s < 60 => format!("{s} seconds"),
        Some(s) => format!("{} min", s.div_ceil(60)),
    };
    let titles = ["NAME", "SIZE", "ON THE CARD", "CONTEXT", "STAYS FOR"];
    let mut rows = vec![titles.map(String::from).to_vec()];
    rows.extend(all.iter().map(|m| {
        let (all, card) = (m["size"].as_u64(), m["size_vram"].as_u64());
        let share = card.unwrap_or(0) as f64 / all.unwrap_or(0).max(1) as f64;
        vec![
            text(&m["name"]).into(),
            gb(&m["size"]),
            format!("{:.0}%", share * 100.0),
            m["context_length"].to_string(),
            stays.clone(),
        ]
    }));
    table(&rows);
    Ok(())
}

/// Frees the memory of a model, or of whichever is loaded.
async fn stop(gateway: &Gateway, asked: &str) -> Result<()> {
    let loaded = gateway.models("ps").await?;
    let mut names = loaded.iter().map(|m| text(&m["name"]));
    let Some(name) = names.find(|n| asked.is_empty() || means(asked, n)) else {
        match asked {
            "" => println!("No model is loaded."),
            asked => println!("{asked} isn't loaded."),
        }
        return Ok(());
    };
    let body = json!({"model": name, "messages": [], "keep_alive": 0, "stream": false});
    gateway.call(Method::POST, "chat", Some(body)).await?;
    println!("Stopped {name}");
    Ok(())
}

async fn pull(gateway: &Gateway, model: &str) -> Result<()> {
    let mut wide = 0;
    let result = gateway
        .stream("pull", json!({"model": model}), |v| {
            let line = match v["total"].as_u64() {
                Some(_) => format!("{} of {}", gb(&v["completed"]), gb(&v["total"])),
                None => text(&v["status"]).to_string(),
            };
            // Spaces cover what is left of a longer line before.
            print!("\r{line:<wide$}");
            wide = line.len();
            Ok(std::io::stdout().flush()?)
        })
        .await;
    println!();
    result?;
    println!("Installed {model}");
    Ok(())
}

/// Makes a model from a Modelfile.
async fn create(gateway: &Gateway, name: &str, file: &str) -> Result<()> {
    let text = std::fs::read(file).with_context(|| format!("can't read {file}"))?;
    let mut body = read_modelfile(&String::from_utf8_lossy(&text))?;
    // A model file is given from where the Modelfile is.
    let from = body["from"].as_str().unwrap_or_default();
    let near = Path::new(file).parent().unwrap_or("".as_ref()).join(from);
    if near.is_file() {
        body["from"] = json!(std::path::absolute(near)?);
    }
    make(gateway, name, body).await?;
    println!("Made {name}. Chat with it: crabbo run {name}");
    Ok(())
}

async fn make(gateway: &Gateway, name: &str, mut body: Value) -> Result<()> {
    body["model"] = json!(name);
    gateway
        .stream("create", body, |v| {
            if let Some(left) = text(&v["status"]).strip_prefix("left out: ") {
                println!("Left out {left}");
            }
            Ok(())
        })
        .await
}

async fn show(gateway: &Gateway, model: &str, as_file: bool) -> Result<()> {
    let body = json!({"model": model});
    let answer = gateway.call(Method::POST, "show", Some(body)).await?;
    let v: Value = answer.json().await?;
    if as_file {
        print!("{}", text(&v["modelfile"]));
        return Ok(());
    }
    let d = &v["details"];
    let can: Vec<&str> = v["capabilities"]
        .as_array()
        .map_or(vec![], |a| a.iter().map(text).collect());
    let mut rows = vec![
        ("Made from", text(&d["parent_model"]).to_string()),
        ("Kind", text(&d["family"]).into()),
        ("Weights", text(&d["parameter_size"]).into()),
        ("Version", text(&d["quantization_level"]).into()),
        ("Longest chat", format!("{} tokens", d["context_length"])),
        ("Can do", can.join(", ")),
        ("Instructions", text(&v["system"]).into()),
    ];
    let settings = text(&v["parameters"]).lines();
    let settings = settings.map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "));
    rows.push(("Settings", settings.collect::<Vec<_>>().join(", ")));
    rows.retain(|(_, v)| !v.is_empty() && v != "0" && !v.starts_with("0 ") && v != "null tokens");
    let rows: Vec<Vec<String>> = rows.into_iter().map(|(k, v)| vec![k.into(), v]).collect();
    table(&rows);
    Ok(())
}

/// Finds the pictures and sounds that a question names by their paths, and returns it
/// without them. Paths may have spaces, with quotes or without.
fn files_in(question: &str) -> (String, Vec<PathBuf>) {
    const KINDS: [&str; 14] = [
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".wav", ".mp3", ".m4a", ".flac", ".ogg",
        ".opus", ".webm", ".aiff",
    ];
    let (mut out, mut files) = (question.to_string(), vec![]);
    let mut from = 0;
    // Lowering only plain letters keeps every place where it is.
    while let Some(end) = {
        let low = out.to_ascii_lowercase();
        let ends = KINDS.iter().flat_map(|k| {
            let all = low[from..].match_indices(k);
            all.map(|(at, k)| from + at + k.len()).collect::<Vec<_>>()
        });
        let whole = |e: &usize| !low[*e..].starts_with(|c: char| c.is_alphanumeric());
        ends.filter(whole).min()
    } {
        let line = out[..end].rfind('\n').map_or(0, |at| at + 1);
        let gaps = out[line..end].match_indices([' ', '"', '\'', '(']);
        let starts = [line].into_iter().chain(gaps.map(|(at, _)| line + at + 1));
        let found = starts
            .filter(|s| *s >= line)
            .find(|s| Path::new(&out[*s..end]).is_file());
        let Some(mut start) = found else {
            from = end;
            continue;
        };
        files.push(PathBuf::from(&out[start..end]));
        let mut end = end;
        let quote = out[..start].chars().next_back();
        if quote.is_some_and(|q| matches!(q, '"' | '\'') && out[end..].starts_with(q)) {
            (start, end) = (start - 1, end + 1);
        }
        out.replace_range(start..end, "");
        from = start;
    }
    (out.trim().to_string(), files)
}

/// A question with the files it names.
fn question(text: &str) -> Result<Value> {
    let (words, files) = files_in(text);
    if files.is_empty() {
        return Ok(json!({"role": "user", "content": text}));
    }
    let mut data = vec![];
    for f in &files {
        let bytes = std::fs::read(f).with_context(|| format!("can't read {}", f.display()))?;
        let name = f.file_name().unwrap_or_default().to_string_lossy();
        println!("(with {name})");
        data.push(BASE64_STANDARD.encode(bytes));
    }
    Ok(json!({"role": "user", "content": words, "images": data}))
}

/// What a chat was told with /set, or when it was started.
#[derive(Default)]
struct Own {
    system: Option<String>,
    settings: Map<String, Value>,
    think: Value,
    format: Value,
    keep: Value,
    /// Shows how fast it was after each reply.
    verbose: bool,
}

impl Own {
    /// Takes the options out of the words after `run`.
    fn flags<'a>(&mut self, words: &[&'a str]) -> Result<Vec<&'a str>> {
        let mut out = vec![];
        let mut words = words.iter().copied();
        while let Some(word) = words.next() {
            let (name, with) = match word.split_once('=') {
                Some((name, v)) => (name, Some(v)),
                None => (word, None),
            };
            let mut value = || {
                let v = with.or_else(|| words.next());
                v.with_context(|| format!("{name} needs a value"))
            };
            match name {
                "--verbose" => self.verbose = true,
                // Ollama takes a value for this only after an equals sign.
                "--think" => self.think(with.unwrap_or("true"))?,
                "--format" => self.format(value()?)?,
                "--keepalive" => self.keep = json!(value()?),
                _ if name.starts_with("--") && !name.contains(' ') => {
                    bail!("there is no option {name}. See: crabbo help")
                }
                _ => out.push(word),
            }
        }
        Ok(out)
    }

    fn think(&mut self, how: &str) -> Result<()> {
        self.think = match how {
            "true" => json!(true),
            "false" => json!(false),
            "low" | "medium" | "high" => json!(how),
            _ => bail!("think can be true, false, low, medium or high"),
        };
        Ok(())
    }

    fn format(&mut self, what: &str) -> Result<()> {
        self.format = match what {
            "json" => json!("json"),
            _ => serde_json::from_str(what)
                .ok()
                .filter(Value::is_object)
                .context("format can be json, or a JSON schema")?,
        };
        Ok(())
    }

    /// Reads what comes after /set, and says what it did.
    fn set(&mut self, words: &str) -> Result<String> {
        let (what, rest) = words.split_once(' ').unwrap_or((words, ""));
        let rest = rest.trim();
        match (what, rest) {
            ("system", _) => {
                self.system = Some(rest.trim_matches('"').into());
                Ok("Set the instructions.".into())
            }
            ("parameter", _) if rest.contains(' ') => {
                let (key, v) = rest.split_once(' ').unwrap_or_default();
                let v = value(key, v);
                // Checked the way a Modelfile is.
                let body = json!({"parameters": {key: v}});
                let (_, left) = crate::engine::custom::wishes(&body)?;
                if !left.is_empty() {
                    bail!("Crabbo has no setting \"{key}\"");
                }
                self.settings.insert(key.into(), v);
                Ok(format!("Set {key}."))
            }
            ("verbose", _) => {
                self.verbose = true;
                Ok("Speeds show after each reply.".into())
            }
            ("quiet", _) => {
                self.verbose = false;
                Ok("Speeds no longer show.".into())
            }
            ("think", _) => {
                self.think(if rest.is_empty() { "true" } else { rest })?;
                Ok("Set thinking.".into())
            }
            ("nothink", _) => {
                self.think("false")?;
                Ok("It answers without thinking, if the model can.".into())
            }
            ("format", _) => {
                self.format(rest)?;
                Ok("Set the format of the replies.".into())
            }
            ("noformat", _) => {
                self.format = Value::Null;
                Ok("Replies can have any form again.".into())
            }
            _ => bail!(
                "write /set system <instructions>, or /set parameter <name> <value>, such as /set parameter temperature 0.3"
            ),
        }
    }
}

/// How much of the model's memory a chat takes up.
#[derive(Clone, Copy, Default)]
struct Full {
    used: u64,
    /// 0 if it isn't known, for models of other programs.
    room: u64,
    /// The reply ended because there was no room left, or at its limit.
    cut: bool,
}

impl Full {
    fn percent(&self) -> u64 {
        (self.used * 100).checked_div(self.room).unwrap_or(0)
    }

    fn line(&self) -> String {
        let bar = (self.percent() as usize).min(100) / 5;
        let bar = format!("{}{}", "#".repeat(bar), "-".repeat(20 - bar));
        let (used, room) = (self.used, self.room);
        format!(
            "Memory [{bar}] {}%, {used} of {room} tokens",
            self.percent()
        )
    }

    /// What to say after a reply, if anything.
    fn warning(&self) -> Option<String> {
        let ways = "/forget drops the oldest messages, /clear starts over.";
        match self.percent() {
            _ if self.room == 0 => None,
            99.. if self.cut => Some(format!(
                "{}\nThe reply stopped because the chat's memory is full. {ways}",
                self.line()
            )),
            80.. => Some(format!(
                "{}\nAlmost full. Nothing gets cut, but soon there is no room for a reply. {ways}",
                self.line()
            )),
            _ => None,
        }
    }
}

/// Drops the older half of a chat, which starts with a question again.
fn forget(messages: &mut Vec<Value>) -> usize {
    let half = messages.len().div_ceil(2);
    let starts = |m: &Value| m["role"] == "user";
    let next = messages.iter().skip(half).position(starts);
    let drop = next.map_or(messages.len(), |n| half + n);
    messages.drain(..drop).count()
}

async fn chat(gateway: &Gateway, model: &str, prompt: &str, mut own: Own) -> Result<()> {
    // Files are only looked for in what was typed, not in what came through a pipe.
    let mut message = question(prompt)?;
    let typed = std::io::stdin().is_terminal();
    if !typed {
        // As in: type notes.txt | crabbo run <model> "Sum this up"
        let mut piped = vec![];
        std::io::stdin().read_to_end(&mut piped)?;
        let piped = String::from_utf8_lossy(&piped);
        let piped = piped.trim_start_matches('\u{feff}').trim();
        let asked = text(&message["content"]);
        message["content"] = json!(format!("{asked}\n\n{piped}").trim());
    }
    if !typed || !prompt.is_empty() {
        if text(&message["content"]).is_empty() && message["images"].is_null() {
            bail!("there is nothing to answer");
        }
        return answer(gateway, model, &[message], &own).await.map(drop);
    }

    // Also shows right away when there is no such model.
    println!("Loading {model}...");
    let load = json!({"model": model, "messages": [], "stream": false, "keep_alive": own.keep});
    gateway.call(Method::POST, "chat", Some(load)).await?;
    println!("Ready. Type /? to see what else you can do, and /bye or Ctrl+C to stop.");
    let mut messages: Vec<Value> = vec![];
    let mut full = Full::default();
    loop {
        print!("\n> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        // Three quotes start a message of several lines.
        if let Some(first) = line.trim_start().strip_prefix("\"\"\"") {
            let mut long = first.to_string();
            while !long.trim_end().ends_with("\"\"\"") {
                print!(". ");
                std::io::stdout().flush()?;
                if std::io::stdin().lock().read_line(&mut long)? == 0 {
                    return Ok(());
                }
            }
            line = long.trim_end().trim_end_matches('"').trim().to_string();
        }
        match line.trim() {
            "" => continue,
            "/?" | "/help" => {
                println!("{CHAT_HELP}");
                continue;
            }
            "/bye" => return Ok(()),
            "/clear" => {
                messages.clear();
                full = Full::default();
                println!("Started over.");
                continue;
            }
            "/memory" => {
                match full.room {
                    0 => println!("That shows after the first reply, for Crabbo's own models."),
                    _ => println!("{}", full.line()),
                }
                continue;
            }
            "/forget" => {
                match forget(&mut messages) {
                    0 => println!("There is nothing to forget."),
                    n => println!(
                        "Forgot the oldest {n} messages. {} are left.",
                        messages.len()
                    ),
                }
                continue;
            }
            line if line.starts_with("/set") => {
                match own.set(line[4..].trim()) {
                    Ok(done) => println!("{done}"),
                    Err(e) => println!("Error: {e:#}"),
                }
                continue;
            }
            line if line.starts_with("/save") => {
                let name = line[5..].trim();
                let body = json!({"from": model, "system": own.system, "parameters": own.settings});
                match name {
                    "" => println!("Give it a name: /save my-helper"),
                    _ => match make(gateway, name, body).await {
                        Ok(()) => println!("Saved. Chat with it: crabbo run {name}"),
                        Err(e) => println!("Error: {e:#}"),
                    },
                }
                continue;
            }
            // Paths start with a slash too, on other systems.
            line if line.starts_with('/') && !line[1..].contains(['/', '.', ' ']) => {
                println!("There is no {line}. Type /? to see what there is.");
                continue;
            }
            line => match question(line) {
                Ok(m) => messages.push(m),
                Err(e) => {
                    println!("Error: {e:#}");
                    continue;
                }
            },
        }
        match answer(gateway, model, &messages, &own).await {
            Ok((reply, now)) => {
                messages.push(json!({"role": "assistant", "content": reply}));
                full = now;
                if let Some(warning) = full.warning() {
                    println!("\n{warning}");
                }
            }
            Err(e) => {
                // The chat goes on without what couldn't be answered.
                messages.pop();
                println!("\nError: {e:#}");
                if messages.len() > 1 && e.to_string().contains("room for") {
                    println!("Type /forget to drop the oldest messages, then ask again.");
                }
            }
        }
    }
}

const CHAT_HELP: &str = "  /set system <text>       tell the model who it is or how to answer
  /set parameter <k> <v>   change a setting, such as temperature 0.3
  /set nothink             answer without thinking first. /set think undoes it
  /set format json         answer in JSON. /set noformat undoes it
  /set verbose             show speeds. /set quiet hides them
  /save <name>             keep the instructions and settings as a
                           model of your own
  /memory                  how full the chat is
  /forget                  drop the oldest messages
  /clear                   start over
  /bye                     leave
  \"\"\"                      start and end a message of several lines

For a picture or a sound, write or drop its file into your question.";

/// Prints a reply while it is written, and returns it without the thinking.
async fn answer(
    gateway: &Gateway,
    model: &str,
    messages: &[Value],
    own: &Own,
) -> Result<(String, Full)> {
    let mut full = Full::default();
    let (mut reply, mut thinking) = (String::new(), false);
    let system = own.system.iter();
    let system = system.map(|s| json!({"role": "system", "content": s}));
    let messages: Vec<Value> = system.chain(messages.iter().cloned()).collect();
    let mut body = json!({"model": model, "messages": messages, "options": own.settings});
    for (key, v) in [
        ("think", &own.think),
        ("format", &own.format),
        ("keep_alive", &own.keep),
    ] {
        if !v.is_null() {
            body[key] = v.clone();
        }
    }
    let mut speeds = String::new();
    gateway
        .stream("chat", body, |v| {
            let m = &v["message"];
            let thought = text(&m["thinking"]);
            if !thought.is_empty() {
                if !std::mem::replace(&mut thinking, true) {
                    print!("(thinking) ");
                }
                print!("{thought}");
            }
            let said = text(&m["content"]);
            if !said.is_empty() {
                if std::mem::take(&mut thinking) {
                    println!("\n");
                }
                print!("{said}");
                reply += said;
            }
            if v["done"] == true {
                let count = |k: &str| v[k].as_u64().unwrap_or(0);
                full = Full {
                    used: count("prompt_eval_count") + count("eval_count"),
                    room: count("context_length"),
                    cut: v["done_reason"] == "length",
                };
                let part = |what: &str, k: &str| {
                    let (n, secs) = (
                        count(&format!("{k}_count")),
                        count(&format!("{k}_duration")) as f64 / 1e9,
                    );
                    let pace = if secs > 0.0 { n as f64 / secs } else { 0.0 };
                    format!("{what} {n} tokens at {pace:.0} a second")
                };
                speeds = format!(
                    "{}, {}, {:.1} seconds in all",
                    part("Read", "prompt_eval"),
                    part("wrote", "eval"),
                    count("total_duration") as f64 / 1e9
                );
            }
            Ok(std::io::stdout().flush()?)
        })
        .await?;
    println!();
    if own.verbose {
        println!("\n{speeds}");
    }
    Ok((reply, full))
}

#[cfg(test)]
mod tests {
    use super::{Full, Own, files_in, forget, means};
    use serde_json::json;

    #[test]
    fn finds_files_in_a_question() {
        let dir = std::env::temp_dir().join(format!("crabbo files {}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let [a, b] = ["my crab.PNG", "clip.wav"].map(|n| dir.join(n));
        std::fs::write(&a, "x").unwrap();
        std::fs::write(&b, "x").unwrap();
        let (one, two) = (a.display(), b.display());
        let (text, files) = files_in(&format!("What is on {one} and in \"{two}\"?"));
        assert_eq!((text.as_str(), files), ("What is on  and in ?", vec![a, b]));
        let plain = "Is été.png or notes.pngx a picture?";
        assert_eq!(files_in(plain), (plain.to_string(), vec![]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reads_options() {
        let mut own = Own::default();
        let words = [
            "--verbose",
            "m",
            "--think=false",
            "a -- b",
            "--format",
            "json",
        ];
        assert_eq!(own.flags(&words).unwrap(), ["m", "a -- b"]);
        assert!(own.verbose && own.think == false && own.format == "json");
        for wrong in ["--dance", "--think=much", "--format", "--format=xml"] {
            assert!(own.flags(&["m", wrong]).is_err(), "{wrong}");
        }
    }

    #[test]
    fn changes_a_chat() {
        let mut own = Own::default();
        own.set("system You are a crab.").unwrap();
        own.set("parameter temperature 0.2").unwrap();
        assert_eq!(own.system.as_deref(), Some("You are a crab."));
        assert_eq!(own.settings["temperature"], 0.2);
        for wrong in [
            "",
            "parameter x",
            "parameter dance 1",
            "parameter top_k much",
        ] {
            assert!(own.set(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn says_when_a_chat_gets_full() {
        let full = |used, cut| Full {
            used,
            room: 1000,
            cut,
        };
        assert!(full(799, true).warning().is_none());
        assert!(full(800, false).warning().unwrap().contains("Almost full"));
        assert!(full(999, true).warning().unwrap().contains("stopped"));
        assert!(
            full(500, false)
                .line()
                .contains("[##########----------] 50%")
        );
        // Unknown for models of other programs.
        assert!(
            Full {
                used: 9,
                room: 0,
                cut: true
            }
            .warning()
            .is_none()
        );
    }

    #[test]
    fn forgets_the_older_half() {
        let chat = |n: usize| -> Vec<_> {
            let roles = ["user", "assistant"].iter().cycle().take(n);
            roles.map(|r| json!({"role": r})).collect()
        };
        for (n, left) in [(0, 0), (2, 0), (4, 2), (6, 2), (8, 4), (10, 4)] {
            let mut messages = chat(n);
            forget(&mut messages);
            assert_eq!(messages.len(), left, "of {n}");
            assert!(messages.first().is_none_or(|m| m["role"] == "user"));
        }
    }

    #[test]
    fn knows_models_by_their_names() {
        for asked in ["phi:latest", "phi", "ollama/phi", "local/ollama/Phi:latest"] {
            assert!(means(asked, "phi:latest"), "{asked}");
        }
        assert!(means("Qwen/Qwen3-4B-GGUF:Q8_0", "Qwen/Qwen3-4B-GGUF:Q8_0"));
        assert!(!means("qwen3", "qwen3:8b") && !means("", "phi"));
    }
}
