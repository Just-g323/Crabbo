//! Loading and checking `gateway.toml`.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, net::SocketAddr, path::Path};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: Server,
    #[serde(default)]
    pub engine: Engine,
    #[serde(default)]
    pub providers: BTreeMap<String, Provider>,
    #[serde(default)]
    pub aliases: BTreeMap<String, OneOrMany>,
    #[serde(default)]
    pub mcp: BTreeMap<String, McpServer>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Server {
    pub listen: SocketAddr,
    /// Name of an environment variable holding a key that clients must send.
    pub api_key_env: Option<String>,
    /// Extra browser origins (besides the gateway's own) allowed to call it.
    pub allowed_origins: Vec<String>,
    /// JSONL request log, relative to the config file. Empty turns it off.
    pub log_file: String,
    /// Folder for chats from the dashboard, in the same way.
    pub chats_dir: String,
    /// Folder for what was read in the user's documents, in the same way.
    pub files_dir: String,
}

impl Default for Server {
    fn default() -> Self {
        Self {
            listen: ([127, 0, 0, 1], 8787).into(),
            api_key_env: None,
            allowed_origins: vec![],
            log_file: "logs/requests.jsonl".into(),
            chats_dir: "chats".into(),
            files_dir: "files".into(),
        }
    }
}

/// The name the built-in engine goes by, as in `local/owner/repo:Q4_K_M`.
pub const LOCAL: &str = "local";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Engine {
    pub enabled: bool,
    /// Relative to the config file.
    pub models_dir: String,
    /// Ollama's models folder. Its models are offered too, and only ever read.
    pub ollama_dir: String,
    /// Other folders with model files, which are only ever read.
    pub folders: Vec<String>,
    /// Longest conversation, in tokens, or 0 ("auto") for the most that fits on
    /// the graphics card.
    #[serde(deserialize_with = "context")]
    pub context: usize,
    /// How long an unused model stays loaded.
    pub keep_alive_minutes: u64,
    /// Part of the name of the graphics card to use. Empty picks one.
    pub card: String,
    /// Keep the part of a model that doesn't fit on the card in normal memory.
    pub offload: bool,
    /// How closely Gemma models look at pictures.
    pub photo_detail: Detail,
    /// How many chats a model works on at the same time.
    pub at_once: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Detail {
    Normal,
    /// Four times as many tokens, which takes longer.
    High,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            enabled: true,
            models_dir: "models".into(),
            ollama_dir: String::new(),
            folders: vec![],
            context: 0,
            keep_alive_minutes: 5,
            card: String::new(),
            offload: true,
            photo_detail: Detail::Normal,
            at_once: 4,
        }
    }
}

/// The largest conversation that can be asked for.
pub const MOST: usize = 1 << 17;

/// `"auto"` or a number of tokens.
pub fn context_size(v: &serde_json::Value) -> Result<usize> {
    match (v.as_str(), v.as_u64()) {
        (Some("auto"), _) => Ok(0),
        (_, Some(n)) if (256..=MOST as u64).contains(&n) => Ok(n as usize),
        _ => bail!("context must be \"auto\" or a number from 256 to {MOST}"),
    }
}

fn context<'de, D: serde::Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    context_size(&serde_json::Value::deserialize(d)?).map_err(serde::de::Error::custom)
}

/// Changes one setting of a settings file, and nothing else.
pub fn save(path: &Path, table: &str, key: &str, value: &str) -> Result<()> {
    let text = std::fs::read_to_string(path)?;
    let text = with_setting(&text, table, key, value);
    Config::parse(&text)?;
    std::fs::write(path, text).context("can't save the settings file")
}

/// The text of a settings file with one setting under `[table]` changed.
fn with_setting(text: &str, table: &str, key: &str, value: &str) -> String {
    let title = format!("[{table}]");
    let mut lines: Vec<String> = text.lines().map(String::from).collect();
    let is_table = |l: &str| l.trim_start().starts_with('[');
    let Some(start) = lines.iter().position(|l| {
        let l = l.split('#').next().unwrap_or_default();
        l.trim() == title
    }) else {
        lines.extend(["".into(), title, format!("{key} = {value}")]);
        return lines.join("\n") + "\n";
    };
    let end = lines[start + 1..]
        .iter()
        .position(|l| is_table(l))
        .map_or(lines.len(), |i| start + 1 + i);
    let found = (start + 1..end).find(|&i| {
        lines[i]
            .split_once('=')
            .is_some_and(|(k, _)| k.trim() == key)
    });
    match found {
        Some(i) => {
            let note = lines[i].find('#').map(|at| lines[i][at..].to_string());
            lines[i] = match note {
                Some(note) => format!("{:<26}{note}", format!("{key} = {value} ")),
                None => format!("{key} = {value}"),
            };
        }
        None => lines.insert(start + 1, format!("{key} = {value}")),
    }
    lines.join("\n") + "\n"
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    /// OpenAI-compatible base address, including `/v1`.
    pub base_url: String,
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Fixed model list. When absent, the provider is asked for its models.
    pub models: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    pub fn to_vec(&self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s.clone()],
            Self::Many(v) => v.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServer {
    /// Program to start (stdio server). `@self` means the gateway's own exe.
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub cwd: Option<String>,
    /// Address of an HTTP server, instead of `command`.
    pub url: Option<String>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    /// When set, only these tools are offered to clients.
    pub allow_tools: Option<Vec<String>>,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
}

fn yes() -> bool {
    true
}
fn default_timeout() -> u64 {
    120
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("can't read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("problem in {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let cfg: Self = toml::from_str(text)?;
        cfg.check()?;
        Ok(cfg)
    }

    /// Whether a provider is this gateway itself, as when it took over Ollama's
    /// address. Asking it would go round in circles.
    pub fn is_self(&self, name: &str, port: u16) -> bool {
        let url = self.providers.get(name).map(|p| p.base_url.as_str());
        let Some(url) = url.and_then(|u| reqwest::Url::parse(u).ok()) else {
            return false;
        };
        let here = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
        here && url.port_or_known_default() == Some(port)
    }

    pub fn has_provider(&self, name: &str) -> bool {
        self.providers.contains_key(name) || (self.engine.enabled && name == LOCAL)
    }

    fn check(&self) -> Result<()> {
        if self.engine.enabled && self.providers.contains_key(LOCAL) {
            bail!("the name \"{LOCAL}\" belongs to the built-in engine. Rename that provider");
        }
        for name in self.providers.keys().chain(self.mcp.keys()) {
            let ok = !name.is_empty()
                && name.len() <= 32
                && !name.contains("__")
                && !name.ends_with('_')
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
            if !ok {
                bail!(
                    "\"{name}\" is not a usable name: use up to 32 letters, digits, '-' or single '_'"
                );
            }
        }
        for (name, p) in &self.providers {
            reqwest::Url::parse(&p.base_url)
                .with_context(|| format!("provider \"{name}\" has a bad base_url"))?;
        }
        for (name, targets) in &self.aliases {
            let targets = targets.to_vec();
            if targets.is_empty() {
                bail!("alias \"{name}\" has no models");
            }
            for t in targets {
                match t.split_once('/') {
                    Some((p, m)) if self.has_provider(p) && !m.is_empty() => {}
                    _ => bail!(
                        "alias \"{name}\" points to \"{t}\", which must look like provider/model with a provider from this file"
                    ),
                }
            }
        }
        for (name, m) in &self.mcp {
            if m.command.is_some() == m.url.is_some() {
                bail!("MCP server \"{name}\" needs either command or url, not both or neither");
            }
        }
        if !self.server.listen.ip().is_loopback() && self.server.api_key_env.is_none() {
            bail!(
                "listening on {} would open the gateway to your network. Set server.api_key_env first",
                self.server.listen
            );
        }
        Ok(())
    }
}

/// Reads an environment variable, treating blank as missing.
pub fn env_value(name: &str) -> Result<String> {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => Ok(v.trim().to_string()),
        _ => bail!("environment variable {name} is not set"),
    }
}

/// Replaces `${NAME}` with environment variables, so secrets stay out of the file.
pub fn expand(text: &str) -> Result<String> {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        let Some(len) = rest[start..].find('}') else {
            break;
        };
        out.push_str(&rest[..start]);
        out.push_str(&env_value(&rest[start + 2..start + len])?);
        rest = &rest[start + len + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

pub fn header_map(headers: &BTreeMap<String, String>) -> Result<reqwest::header::HeaderMap> {
    use reqwest::header::{HeaderName, HeaderValue};
    let mut map = reqwest::header::HeaderMap::new();
    for (k, v) in headers {
        let name: HeaderName = k.parse().with_context(|| format!("bad header name {k}"))?;
        let mut value = HeaderValue::from_str(&expand(v)?)
            .with_context(|| format!("bad value for header {k}"))?;
        value.set_sensitive(true);
        map.insert(name, value);
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_config_is_valid() {
        Config::parse(include_str!("../gateway.toml")).unwrap();
    }

    #[test]
    fn changes_only_one_setting() {
        let shipped = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/gateway.toml"));
        let changed = with_setting(shipped, "engine", "context", "8192");
        assert_eq!(Config::parse(&changed).unwrap().engine.context, 8192);
        let differ = shipped.lines().zip(changed.lines()).filter(|(a, b)| a != b);
        assert_eq!(differ.count(), 1);
        assert_eq!(shipped.lines().count(), changed.lines().count());
        for text in [
            "",
            "[engine]\nenabled = true",
            "[engine] # x\n[aliases]\ncontext = \"a/b\"",
        ] {
            let out = with_setting(text, "engine", "context", "\"auto\"");
            assert!(out.contains("[engine]"), "{out}");
            assert!(out.contains("context = \"auto\""), "{out}");
        }
        let changed = with_setting(shipped, "engine", "offload", "false");
        assert!(!Config::parse(&changed).unwrap().engine.offload);
        assert_eq!(
            Config::parse("").unwrap().engine.photo_detail,
            Detail::Normal
        );
        let changed = with_setting(shipped, "engine", "photo_detail", "\"high\"");
        let c = Config::parse(&changed).unwrap();
        assert_eq!(c.engine.photo_detail, Detail::High);
        assert!(Config::parse("[engine]\nphoto_detail = \"huge\"").is_err());
        let changed = with_setting(shipped, "server", "listen", "\"127.0.0.1:11434\"");
        let c = Config::parse(&changed).unwrap();
        assert_eq!(c.server.listen.port(), 11434);
        assert!(c.is_self("ollama", 11434) && !c.is_self("ollama", 8787));
        assert!(!c.is_self("lmstudio", 11434) && !c.is_self("nobody", 11434));
        let open = with_setting(shipped, "server", "listen", "\"0.0.0.0:8787\"");
        assert!(Config::parse(&open).is_err(), "needs a key");
        assert!(Config::parse("[engine]\ncontext = 5").is_err());
        assert!(Config::parse("[engine]\ncontext = \"lots\"").is_err());
    }

    #[test]
    fn rejects_unsafe_or_broken_configs() {
        for (text, expect) in [
            ("[server]\nlisten = \"0.0.0.0:8787\"", "open the gateway"),
            ("[mcp.a]\nenabled = true", "either command or url"),
            ("[mcp.a__b]\ncommand = \"x\"", "usable name"),
            ("[aliases]\nfast = \"nope/model\"", "provider/model"),
            ("[server]\nlissten = 1", "unknown field"),
        ] {
            let err = format!("{:#}", Config::parse(text).unwrap_err());
            assert!(err.contains(expect), "{text} gave: {err}");
        }
    }

    #[test]
    fn expands_environment_variables() {
        let path = std::env::var("PATH").unwrap();
        assert_eq!(
            expand("a ${PATH} b").unwrap(),
            format!("a {} b", path.trim())
        );
        assert_eq!(expand("plain $5 {x}").unwrap(), "plain $5 {x}");
        assert!(expand("${SURELY_NOT_SET_12345}").is_err());
    }
}
