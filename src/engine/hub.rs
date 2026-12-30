//! Finds, downloads and lists models. Files live in `models/<owner>/<repo>/`.

use super::{
    chat::{Template, template_of},
    custom::{self, Custom, Recipe},
    folders::{Folders, runs},
    gguf::{self, Gguf, Meta},
    model::SUPPORTED,
    ollama::{Extras, Ollama},
};
use crate::help;
use anyhow::{Context, Result, anyhow, bail, ensure};
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const SITE: &str = "https://huggingface.co";
const DEFAULT_QUANT: &str = "Q4_K_M";
const ARCHITECTURES: [&str; 16] = [
    "llama",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "qwen3vl",
    "qwen35",
    "qwen35moe",
    "gemma2",
    "gemma3",
    "gemma4",
    "glm4",
    "gpt-oss",
    "lfm2",
    "lfm2moe",
    "lfm3",
    "phi3",
];

/// Whether the engine can use models of this kind.
pub fn can(architecture: &str) -> bool {
    ARCHITECTURES.contains(&architecture) || super::embed::can(architecture)
}

#[derive(Debug, Clone, Serialize)]
pub struct Installed {
    /// `owner/repo:QUANT`
    pub name: String,
    pub bytes: u64,
    #[serde(skip)]
    pub path: PathBuf,
    /// The file with the part that looks at pictures. It may listen, too.
    #[serde(skip)]
    pub eyes: Option<PathBuf>,
    /// It can look at pictures.
    pub sees: bool,
    /// It understands sound.
    pub hears: bool,
    /// It belongs to Ollama: the engine may read it, never delete it.
    pub from_ollama: bool,
    /// It is in a folder of the user's, which is only read as well.
    pub from_folder: bool,
    /// The user made it out of another one.
    pub made: Option<Recipe>,
    #[serde(skip)]
    pub extras: Extras,
    /// Tells versions of a model apart.
    #[serde(skip)]
    pub digest: String,
    #[serde(skip)]
    pub modified: SystemTime,
}

/// What a model file says about itself.
#[derive(Debug, Default)]
pub struct About {
    pub family: String,
    pub parameters: u64,
    pub quant: String,
    pub context: usize,
    pub width: usize,
    pub template: String,
    pub tools: bool,
    pub thinks: bool,
    /// It can look at pictures.
    pub sees: bool,
    /// It understands sound.
    pub hears: bool,
    /// It can fill in the middle of a text.
    pub fills: bool,
    /// It makes embeddings, and doesn't talk.
    pub embeds: bool,
    /// All of it, without the long lists.
    pub info: Map<String, Value>,
}

impl About {
    fn read(path: &Path, eyes: Option<&Path>) -> Result<Self> {
        let g = Gguf::open(path)?;
        let family = g.text("general.architecture").unwrap_or_default();
        let int = |k: &str| g.int(&format!("{family}.{k}")).unwrap_or(0);
        let template = template_of(&g).unwrap_or_default();
        let (tools, thinks) = match Template::of(&g) {
            Ok(Some(t)) => (t.tools, t.thinks),
            _ => (false, false),
        };
        // Parts for pictures and sound aren't used.
        let own = |n: &str| !["v.", "a.", "mm."].iter().any(|p| n.starts_with(p));
        let sizes = g.tensors.iter().filter(|(n, _)| own(n));
        let parameters = sizes.map(|(_, t)| t.dims.iter().product::<usize>() as u64);
        let parameters = parameters.sum();
        let mut info = Map::new();
        for (k, v) in &g.meta {
            let v = match v {
                _ if k == "tokenizer.chat_template" => continue,
                Meta::Int(v) => json!(v),
                Meta::Float(v) => json!(v),
                Meta::Bool(v) => json!(v),
                Meta::Text(v) => json!(v),
                Meta::List(_) => Value::Null,
            };
            info.insert(k.clone(), v);
        }
        info.insert("general.parameter_count".into(), json!(parameters));
        info.sort_keys();
        let quant = match g.int("general.file_type") {
            Some(0) => "F32",
            Some(1) => "F16",
            Some(2) => "Q4_0",
            Some(7) => "Q8_0",
            Some(14) => "Q4_K_S",
            Some(15) => "Q4_K_M",
            Some(16) => "Q5_K_S",
            Some(17) => "Q5_K_M",
            Some(18) => "Q6_K",
            Some(32) => "BF16",
            _ => "unknown",
        };
        Ok(Self {
            parameters,
            quant: quant.into(),
            context: int("context_length"),
            width: int("embedding_length"),
            tools,
            thinks,
            sees: eyes.is_some_and(super::vision::supported),
            hears: eyes.is_some_and(super::hearing::supported),
            fills: g.list("tokenizer.ggml.tokens").is_some_and(|all| {
                all.iter()
                    .any(|t| matches!(t, Meta::Text(t) if &t[..] == "<|fim_middle|>"))
            }),
            embeds: super::embed::makes(&g),
            info,
            family: family.into(),
            template,
        })
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Pull {
    pub done: u64,
    pub total: u64,
    /// "looking", "downloading", "checking", "finished", "failed" or "stopped".
    pub state: &'static str,
    pub problem: Option<String>,
    #[serde(skip)]
    cancel: Arc<AtomicBool>,
}

pub struct Hub {
    pub dir: PathBuf,
    ollama: Option<Ollama>,
    pub folders: Folders,
    pub custom: Custom,
    site: String,
    http: reqwest::Client,
    pub pulls: Mutex<BTreeMap<String, Pull>>,
    about: Mutex<HashMap<PathBuf, (SystemTime, Arc<About>)>>,
}

/// Splits `owner/repo[:quant]`, accepting pasted Hugging Face links too.
pub fn parse_name(text: &str) -> Result<(String, Option<String>)> {
    let mut t = text.trim();
    for start in ["https://", "http://", "huggingface.co/", "hf.co/"] {
        t = t.strip_prefix(start).unwrap_or(t);
    }
    let (repo, quant) = match t.trim_end_matches('/').split_once(':') {
        Some((r, q)) => (r, Some(q)),
        None => (t.trim_end_matches('/'), None),
    };
    let safe = |s: &str| {
        !s.is_empty()
            && !s.starts_with('.')
            && !s.ends_with('.')
            && s.len() <= 120
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
    };
    let parts: Vec<&str> = repo.split('/').collect();
    ensure!(
        parts.len() == 2 && parts.iter().all(|p| safe(p)) && quant.is_none_or(safe),
        "\"{text}\" isn't a model name. Use owner/repo or owner/repo:quant, such as Qwen/Qwen3-4B-GGUF:Q4_K_M"
    );
    Ok((repo.into(), quant.map(str::to_uppercase)))
}

/// Finds the quantisation in a file name, such as Q4_K_M.
pub fn quant_of(file: &str) -> String {
    let stem = file.rsplit('/').next().unwrap_or(file);
    let stem = stem.strip_suffix(".gguf").unwrap_or(stem);
    let upper = stem.to_uppercase();
    let is_quant = |s: &str| {
        let digits = s.strip_prefix("IQ").or(s.strip_prefix('Q'));
        digits.is_some_and(|d| d.starts_with(|c: char| c.is_ascii_digit()))
            || matches!(s, "F16" | "BF16" | "F32")
    };
    upper
        .split(['-', '.'])
        .rev()
        .find(|p| is_quant(p))
        .map_or(stem.to_string(), String::from)
}

/// Whether a file is the part of a model that looks at pictures.
pub fn is_eyes(file: &str) -> bool {
    let file = file.to_lowercase();
    file.ends_with(".gguf") && file.contains("mmproj")
}

/// Whether a file is a whole model, and not something that comes along with one.
pub fn is_model(file: &str) -> bool {
    let file = file.to_lowercase();
    let name = file.rsplit('/').next().unwrap_or(&file);
    let extra = ["mmproj", "imatrix"].iter().any(|w| file.contains(w)) || name.starts_with("mtp-");
    name.ends_with(".gguf") && !extra
}

/// Whether the engine reads weights stored this way.
fn reads(quant: &str) -> bool {
    let kinds = [
        "Q4_0", "Q4_1", "Q4_K", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0", "F16", "BF16", "MXFP4",
    ];
    kinds.iter().any(|k| quant.starts_with(k))
}

/// How many weights a model has. Some files say it wrong, but most have it in their
/// name, such as 27B.
fn weights(name: &str, said: u64) -> u64 {
    let named = name.split(['-', '_', '/']).filter_map(|p| {
        let n = p.strip_suffix(['B', 'b'])?.trim_start_matches(['E', 'e']);
        n.parse::<f64>().ok().filter(|n| *n < 2000.0)
    });
    let named = named.fold(0.0, f64::max) * 1e9;
    match said as f64 {
        s if named > 0.0 && !(named * 0.5..named * 3.0).contains(&s) => named as u64,
        _ => said,
    }
}

struct Remote {
    file: String,
    size: u64,
    sha256: Option<String>,
}

/// Picks the files to download from a repository listing. Mostly it is one, but large
/// models can be split over several.
fn choose(listing: &Value, quant: Option<&str>) -> Result<Vec<Remote>> {
    let files: Vec<&Value> = listing
        .as_array()
        .context("Hugging Face sent an unexpected answer")?
        .iter()
        .filter(|f| f["path"].as_str().is_some_and(leads))
        .collect();
    ensure!(
        !files.is_empty(),
        "that repository has no GGUF files. Look for one whose name ends in -GGUF"
    );
    let path = |f: &Value| f["path"].as_str().unwrap_or_default().to_string();
    let find = |q: &str| files.iter().find(|f| quant_of(&path(f)) == q);
    let hit = match quant {
        Some(q) => find(q),
        None => find(DEFAULT_QUANT).or((files.len() == 1).then(|| &files[0])),
    };
    let Some(f) = hit else {
        let mut have: Vec<_> = files.iter().map(|f| quant_of(&path(f))).collect();
        have.sort();
        have.dedup();
        bail!(
            "there is no {} version. Available: {}",
            quant.unwrap_or(DEFAULT_QUANT),
            have.join(", ")
        );
    };
    all_parts(listing, remote(f)).context("that version is missing some of its files")
}

/// Whether a file is a model, or the first of several files with one.
fn leads(file: &str) -> bool {
    is_model(file) && gguf::files(Path::new(file)).is_some()
}

/// All files of a model by its first one, if none is missing.
fn all_parts(listing: &Value, first: Remote) -> Option<Vec<Remote>> {
    let (folder, name) = match first.file.rsplit_once('/') {
        Some((folder, name)) => (format!("{folder}/"), name),
        None => (String::new(), &first.file[..]),
    };
    let Some((names, _)) = gguf::parts(name) else {
        return Some(vec![first]);
    };
    let find = |n: String| {
        let path = folder.clone() + &n;
        let mut files = listing.as_array()?.iter();
        files.find(|f| f["path"] == path.as_str()).map(remote)
    };
    names.into_iter().map(find).collect()
}

fn remote(f: &Value) -> Remote {
    Remote {
        size: f["size"].as_u64().unwrap_or(0),
        sha256: f["lfs"]["oid"].as_str().map(String::from),
        file: f["path"].as_str().unwrap_or_default().into(),
    }
}

/// Whether the engine can use the part for pictures that comes with this model.
/// It can't yet for LFM 2.5, and that part is up to 1 GB.
fn uses_eyes(repo: &str) -> bool {
    let repo = repo.to_lowercase();
    !repo.contains("lfm") || repo.contains("lfm3")
}

/// The file for pictures that comes with a model, if there is one. They are
/// small, so the most exact one that isn't needlessly large is best.
fn choose_eyes(listing: &Value) -> Option<Remote> {
    let all = listing.as_array()?.iter().map(remote);
    let all: Vec<Remote> = all.filter(|r| is_eyes(&r.file)).collect();
    let rank = |r: &Remote| match quant_of(&r.file).as_str() {
        "F16" => 0,
        "BF16" => 1,
        q if q.starts_with("Q8") => 2,
        "F32" => 3,
        _ => 4,
    };
    all.into_iter().min_by_key(rank)
}

/// The file name alone, if it is safe to use.
fn file_name(path: &str) -> Result<&str> {
    let file = path.rsplit('/').next().unwrap_or_default();
    ensure!(
        !file.is_empty() && !file.contains(['\\', ':']) && !file.starts_with('.'),
        "that file has an unusable name"
    );
    Ok(file)
}

#[cfg(windows)]
fn free_space(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0u64;
    // SAFETY: a zero-terminated path and a valid place for the answer.
    let ok = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free)
}

#[cfg(not(windows))]
fn free_space(_: &Path) -> Option<u64> {
    None
}

impl Hub {
    pub fn new(dir: PathBuf, ollama: Option<PathBuf>, folders: Folders) -> Result<Self> {
        Ok(Self {
            custom: Custom::new(&dir),
            dir,
            ollama: ollama.map(Ollama::new),
            folders,
            site: SITE.into(),
            http: reqwest::Client::builder()
                .user_agent("crabbo")
                .connect_timeout(Duration::from_secs(15))
                .read_timeout(Duration::from_secs(60))
                .build()?,
            pulls: Mutex::default(),
            about: Mutex::default(),
        })
    }

    /// What a model's file says about itself. Read once.
    pub fn about(&self, m: &Installed) -> Arc<About> {
        let known = self.about.lock().unwrap().get(&m.path).cloned();
        if let Some((at, about)) = known
            && at == m.modified
        {
            return about;
        }
        let about = Arc::new(About::read(&m.path, m.eyes.as_deref()).unwrap_or_default());
        let entry = (m.modified, about.clone());
        self.about.lock().unwrap().insert(m.path.clone(), entry);
        about
    }

    pub fn installed(&self) -> Vec<Installed> {
        let dirs = |p: &Path| -> Vec<PathBuf> {
            let entries = std::fs::read_dir(p).into_iter().flatten().flatten();
            entries.map(|e| e.path()).collect()
        };
        let name = |p: &Path| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        let mut out = vec![];
        for owner in dirs(&self.dir) {
            for repo in dirs(&owner) {
                let files = dirs(&repo);
                let eyes = files.iter().find(|p| is_eyes(&name(p))).cloned();
                for path in files {
                    let model = path.extension().is_some_and(|e| e == "gguf");
                    // Models in several files count once, and only when all are there.
                    if model
                        && !is_eyes(&name(&path))
                        && let Some(bytes) = gguf::size(&path)
                    {
                        let modified = path.metadata().and_then(|m| m.modified()).ok();
                        let quant = quant_of(&name(&path));
                        let name = format!("{}/{}:{quant}", name(&owner), name(&repo));
                        out.push(Installed {
                            digest: hex(&Sha256::digest(format!("{name} {bytes}"))),
                            modified: modified.unwrap_or(UNIX_EPOCH),
                            name,
                            bytes,
                            path,
                            eyes: eyes.clone(),
                            sees: false,
                            hears: false,
                            from_ollama: false,
                            from_folder: false,
                            made: None,
                            extras: Extras::default(),
                        });
                    }
                }
            }
        }
        out.extend(self.ollama.iter().flat_map(Ollama::models));
        out.extend(self.folders.models());
        for m in &mut out {
            m.sees = m.eyes.as_deref().is_some_and(super::vision::supported);
            m.hears = m.eyes.as_deref().is_some_and(super::hearing::supported);
        }
        out.extend(self.custom.models(&out));
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Accepts the full name, or the repository alone if only one version is there.
    pub fn find(&self, name: &str) -> Option<Installed> {
        let mut hits = self.installed();
        if let Some(i) = hits.iter().position(|m| m.name.eq_ignore_ascii_case(name)) {
            return Some(hits.swap_remove(i));
        }
        let latest = format!("{name}:latest");
        let mine = |m: &Installed| m.made.is_some() && m.name.eq_ignore_ascii_case(&latest);
        if let Some(i) = hits.iter().position(mine) {
            return Some(hits.swap_remove(i));
        }
        let (repo, quant) = parse_name(name).ok()?;
        hits.retain(|m| match (&quant, m.name.rsplit_once(':')) {
            (Some(q), Some((r, mq))) => r.eq_ignore_ascii_case(&repo) && mq.eq_ignore_ascii_case(q),
            (None, Some((r, _))) => r.eq_ignore_ascii_case(&repo),
            _ => false,
        });
        (hits.len() == 1).then(|| hits.remove(0))
    }

    fn update(&self, name: &str, f: impl FnOnce(&mut Pull)) {
        if let Some(p) = self.pulls.lock().unwrap().get_mut(name) {
            f(p);
        }
    }

    /// The folders whose models are used anyway.
    pub fn own(&self) -> Vec<PathBuf> {
        let ollama = self.ollama.iter().map(|o| o.dir.clone());
        ollama.chain([self.dir.clone()]).collect()
    }

    /// Looks for models on Hugging Face that the engine can run, the most downloaded
    /// first.
    pub async fn search(&self, words: &str) -> Result<Vec<Value>> {
        self.list(&[("search", words.trim())], "150").await
    }

    async fn list(&self, ways: &[(&str, &str)], most: &str) -> Result<Vec<Value>> {
        let mut ask = vec![
            ("filter", "gguf"),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", most),
        ];
        let facts = ["gguf", "downloads", "gated", "createdAt", "pipeline_tag"];
        ask.extend(facts.map(|f| ("expand[]", f)));
        ask.extend(ways.iter().filter(|(_, v)| !v.is_empty()));
        let url = reqwest::Url::parse_with_params(&format!("{}/api/models", self.site), &ask)?;
        let req = self.get(url.as_str()).await?;
        let res = req.send().await;
        let res = res.context(help::NO_INTERNET)?;
        let status = res.status();
        ensure!(status.is_success(), help::hugging_face(status.as_u16()));
        let list: Vec<Value> = res.json().await?;
        let fits = |m: &Value| {
            let kind = m["gguf"]["architecture"].as_str()?;
            let name = m["id"].as_str().filter(|n| parse_name(n).is_ok())?;
            let open = m["gated"].as_bool() == Some(false);
            (can(kind) && open).then(|| {
                let parameters = weights(name, m["gguf"]["total"].as_u64().unwrap_or(0));
                json!({"name": name, "downloads": m["downloads"], "parameters": parameters,
                    "created": m["createdAt"], "sees": m["pipeline_tag"] == "image-text-to-text",
                    "embeds": super::embed::can(kind) || name.to_lowercase().contains("embed")})
            })
        };
        Ok(list.iter().filter_map(fits).collect())
    }

    /// Popular models to choose the advice from. All come from publishers that many
    /// people use, because anyone can upload a model.
    pub async fn popular(&self) -> Result<Vec<Value>> {
        let chats = [("author", "unsloth")];
        let search = [("author", "Qwen"), ("search", "embedding")];
        let (chats, search) = tokio::join!(self.list(&chats, "150"), self.list(&search, "20"));
        let mut all = chats?;
        all.extend(search.unwrap_or_default());
        Ok(all)
    }

    /// The versions of a model that the engine can run, the smallest first, with the
    /// size of the model and that of its part for pictures.
    pub async fn versions(&self, name: &str) -> Result<Vec<(String, u64, u64)>> {
        let (repo, _) = parse_name(name)?;
        let url = format!("{}/api/models/{repo}/tree/main?recursive=true", self.site);
        let listing = self.json(&url).await?;
        let eyes = choose_eyes(&listing)
            .filter(|_| uses_eyes(&repo))
            .map_or(0, |e| e.size);
        let mut out: Vec<(String, u64, u64)> = vec![];
        for f in listing.as_array().into_iter().flatten().map(remote) {
            let quant = quant_of(&f.file);
            let new = !out.iter().any(|(q, ..)| *q == quant);
            if leads(&f.file)
                && reads(&quant)
                && new
                && let Some(parts) = all_parts(&listing, f)
            {
                out.push((quant, parts.iter().map(|p| p.size).sum(), eyes));
            }
        }
        out.sort_by_key(|(_, size, _)| *size);
        Ok(out)
    }

    pub fn cancel(&self, name: &str) {
        self.update(name, |p| p.cancel.store(true, Relaxed));
    }

    /// Downloads a model. Progress is in `pulls` under the same `name`.
    pub async fn pull(&self, name: &str) -> Result<String> {
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut pulls = self.pulls.lock().unwrap();
            let busy = |p: &Pull| matches!(p.state, "looking" | "downloading" | "checking");
            if pulls.get(name).is_some_and(busy) {
                bail!("that model is already being downloaded");
            }
            let start = Pull {
                state: "looking",
                cancel: cancel.clone(),
                ..Default::default()
            };
            pulls.insert(name.into(), start);
        }
        let result = self.pull_inner(name, &cancel).await;
        self.update(name, |p| match &result {
            Ok(_) => p.state = "finished",
            Err(_) if cancel.load(Relaxed) => p.state = "stopped",
            Err(e) => {
                p.state = "failed";
                p.problem = Some(format!("{e:#}"));
            }
        });
        result
    }

    async fn get(&self, url: &str) -> Result<reqwest::RequestBuilder> {
        let mut req = self.http.get(url);
        // Only needed for private models. Dropped automatically on redirects
        // to other hosts.
        if let Ok(token) = crate::config::env_value("HF_TOKEN") {
            req = req.bearer_auth(token);
        }
        Ok(req)
    }

    async fn json(&self, url: &str) -> Result<Value> {
        let res = self.get(url).await?.send().await;
        let res = res.context(help::NO_INTERNET)?;
        match res.status().as_u16() {
            200 => Ok(res.json().await?),
            s => bail!(help::hugging_face(s)),
        }
    }

    async fn pull_inner(&self, name: &str, cancel: &AtomicBool) -> Result<String> {
        let (repo, quant) = parse_name(name)?;
        let site = &self.site;
        let info = self.json(&format!("{site}/api/models/{repo}")).await?;
        if let Some(arch) = info["gguf"]["architecture"].as_str() {
            ensure!(
                can(arch),
                "models of type \"{arch}\" aren't supported by the built-in engine yet. {SUPPORTED} are, and many embedding models. The search on the Models page only shows models that work"
            );
        }
        let listing = self
            .json(&format!(
                "{site}/api/models/{repo}/tree/main?recursive=true"
            ))
            .await?;
        let parts = choose(&listing, quant.as_deref())?;
        let installed = format!("{repo}:{}", quant_of(file_name(&parts[0].file)?));
        let dir = self.dir.join(&repo);
        // The part for pictures comes first, and the first file of several comes last: once
        // that is there, the model is complete.
        let has_eyes = |e: std::fs::DirEntry| is_eyes(&e.file_name().to_string_lossy());
        let known = std::fs::read_dir(&dir).is_ok_and(|mut d| d.any(|e| e.is_ok_and(has_eyes)));
        let eyes = choose_eyes(&listing).filter(|_| !known && uses_eyes(&repo));
        let all = || eyes.iter().chain(parts.iter().rev());
        let total = all().map(|r| r.size).sum();
        let mut before = 0;
        for r in all() {
            self.fetch(name, &repo, r, [before, total], cancel).await?;
            before += r.size;
        }
        Ok(installed)
    }

    /// Downloads one file. `before` bytes of `total` are already done.
    async fn fetch(
        &self,
        name: &str,
        repo: &str,
        remote: &Remote,
        [before, total]: [u64; 2],
        cancel: &AtomicBool,
    ) -> Result<()> {
        let (site, dir) = (&self.site, self.dir.join(repo));
        let file = file_name(&remote.file)?;
        let target = dir.join(file);
        if target.is_file() {
            return Ok(());
        }
        std::fs::create_dir_all(&dir)?;
        let part = dir.join(format!("{file}.part"));

        // Carry on with an earlier, interrupted download.
        let mut hasher = Sha256::new();
        let mut done = 0u64;
        if let Ok(mut old) = std::fs::File::open(&part) {
            (hasher, done) = tokio::task::spawn_blocking(move || -> Result<_> {
                let mut hasher = Sha256::new();
                let (mut buf, mut done) = (vec![0; 1 << 20], 0u64);
                loop {
                    match old.read(&mut buf)? {
                        0 => return Ok((hasher, done)),
                        n => {
                            hasher.update(&buf[..n]);
                            done += n as u64;
                        }
                    }
                }
            })
            .await??;
        }
        if let Some(free) = free_space(&dir) {
            let need = (total - before).saturating_sub(done);
            ensure!(
                free > need + (1 << 30),
                "not enough disk space: it needs {:.1} GB and {:.1} GB is free",
                need as f64 / 1e9,
                free as f64 / 1e9
            );
        }
        self.update(name, |p| {
            p.state = "downloading";
            p.total = total;
            p.done = before + done;
        });
        if done < remote.size || remote.size == 0 {
            let mut req = self
                .get(&format!("{site}/{repo}/resolve/main/{}", remote.file))
                .await?;
            if done > 0 {
                req = req.header("range", format!("bytes={done}-"));
            }
            let res = req.send().await?.error_for_status()?;
            if done > 0 && res.status().as_u16() != 206 {
                (hasher, done) = (Sha256::new(), 0);
            }
            let mut out = std::fs::File::options()
                .create(true)
                .write(true)
                .append(done > 0)
                .truncate(done == 0)
                .open(&part)?;
            let mut body = res.bytes_stream();
            while let Some(chunk) = body.next().await {
                ensure!(!cancel.load(Relaxed), "stopped");
                let chunk =
                    chunk.context("the download was interrupted. Install it again to carry on")?;
                out.write_all(&chunk)?;
                hasher.update(&chunk);
                done += chunk.len() as u64;
                self.update(name, |p| p.done = before + done);
            }
            out.sync_all()?;
        }
        self.update(name, |p| p.state = "checking");
        let hash = hex(&hasher.finalize());
        if remote.sha256.as_ref().is_some_and(|want| *want != hash) {
            std::fs::remove_file(&part)?;
            bail!("the download was damaged and has been removed. Please try again");
        }
        std::fs::rename(&part, &target)?;
        Ok(())
    }

    /// Makes a model out of another, or changes one that was made. Without a `base`,
    /// `file` is a model file on this PC to use.
    pub fn make(
        &self,
        name: &str,
        base: Option<&Installed>,
        file: &Path,
        extras: Extras,
    ) -> Result<String> {
        let name = custom::full_name(name)?;
        let bare = name.strip_suffix(":latest").unwrap_or(&name);
        let ollama = [format!("ollama/{name}"), format!("ollama/{bare}")];
        for n in [&name, bare, &ollama[0], &ollama[1]] {
            ensure!(
                self.find(n).is_none_or(|m| m.made.is_some()),
                "there is a model named {bare} already. Choose another name"
            );
        }
        match base {
            Some(base) => self.custom.save(name.clone(), base, extras)?,
            None => {
                let own = file.file_name().unwrap_or_default().to_string_lossy();
                ensure!(
                    file.is_file() && is_model(&own) && runs(file),
                    "Crabbo can't run the file {}",
                    file.display()
                );
                self.custom.save_file(name.clone(), file, extras)?;
            }
        }
        Ok(name)
    }

    /// Deletes one installed model file.
    pub fn remove(&self, name: &str) -> Result<()> {
        let m = self
            .find(name)
            .ok_or(anyhow!("\"{name}\" isn't installed"))?;
        if m.made.is_some() {
            return self.custom.remove(&m.name);
        }
        let on = self.custom.on(&m.name);
        ensure!(
            on.is_empty(),
            "other models are made from this one: {}. Delete those first",
            on.join(", ")
        );
        ensure!(
            !m.from_ollama,
            "that model belongs to Ollama. Delete it there with: ollama rm"
        );
        ensure!(
            !m.from_folder,
            "that file isn't Crabbo's, so it stays. Delete it yourself, or remove its folder from Crabbo: {}",
            m.path.display()
        );
        for file in gguf::files(&m.path).unwrap_or_default() {
            std::fs::remove_file(file).context("can't delete the model file")?;
        }
        // The part for pictures goes with the last model that used it.
        let shared = |o: &Installed| o.eyes == m.eyes;
        if let Some(eyes) = &m.eyes
            && !self.installed().iter().any(shared)
        {
            std::fs::remove_file(eyes).context("can't delete the part for pictures")?;
        }
        // Only succeeds when the folders are empty, which is what we want.
        for dir in m.path.ancestors().skip(1).take(2) {
            let _ = std::fs::remove_dir(dir);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_model_names() {
        for (text, repo, quant) in [
            ("Qwen/Qwen3-4B-GGUF", "Qwen/Qwen3-4B-GGUF", None),
            ("hf.co/a/b:q4_k_m", "a/b", Some("Q4_K_M")),
            ("https://huggingface.co/a/b/", "a/b", None),
        ] {
            assert_eq!(
                parse_name(text).unwrap(),
                (repo.into(), quant.map(String::from))
            );
        }
        for bad in ["llama3", "../..", "a/..", "a/b/c", "a/b:../x", "a\\b/c", ""] {
            assert!(parse_name(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn finds_the_right_file() {
        assert_eq!(quant_of("x/Qwen3-0.6B-Q8_0.gguf"), "Q8_0");
        assert_eq!(quant_of("Llama-3.2-1B-Instruct.IQ4_XS.gguf"), "IQ4_XS");
        assert_eq!(quant_of("model.gguf"), "model");
        let l = json!([
            {"path": "README.md", "size": 1},
            {"path": "m-mmproj-Q4_K_M.gguf", "size": 1},
            {"path": "m-Q4_K_M.gguf", "size": 7, "lfs": {"oid": "ab"}},
            {"path": "m-Q8_0.gguf", "size": 9},
            {"path": "big/m-F16-00001-of-00002.gguf", "size": 9},
            {"path": "big/m-F16-00002-of-00002.gguf", "size": 4},
            {"path": "big/m-Q6_K-00001-of-00002.gguf", "size": 9}
        ]);
        let names = |r: Vec<Remote>| r.into_iter().map(|r| r.file).collect::<Vec<_>>();
        let two = [
            "big/m-F16-00001-of-00002.gguf",
            "big/m-F16-00002-of-00002.gguf",
        ];
        assert_eq!(names(choose(&l, Some("F16")).unwrap()), two);
        let err = choose(&l, Some("Q6_K")).err().unwrap().to_string();
        assert!(err.contains("missing"), "{err}");
        let r = choose(&l, None).unwrap().remove(0);
        assert_eq!(
            (r.file.as_str(), r.size, r.sha256.as_deref()),
            ("m-Q4_K_M.gguf", 7, Some("ab"))
        );
        assert_eq!(choose(&l, Some("Q8_0")).unwrap()[0].size, 9);
        let err = choose(&l, Some("Q2_K")).err().unwrap().to_string();
        assert!(err.contains("Q4_K_M") && err.contains("Q8_0"), "{err}");
        assert!(choose(&json!([{"path": "a.txt"}]), None).is_err());
        assert_eq!(choose_eyes(&l).unwrap().file, "m-mmproj-Q4_K_M.gguf");
        let l =
            json!([{"path": "mmproj-F32.gguf"}, {"path": "mmproj-F16.gguf"}, {"path": "F16.gguf"}]);
        assert_eq!(choose_eyes(&l).unwrap().file, "mmproj-F16.gguf");
        assert!(choose_eyes(&json!([{"path": "m.gguf"}])).is_none());
        assert!(
            uses_eyes("unsloth/gemma-4-E4B-it-GGUF")
                && !uses_eyes("LiquidAI/LFM2.5-VL-3B-GGUF")
                && uses_eyes("LiquidAI/LFM3-Omni-2B-GGUF")
        );
    }

    #[tokio::test]
    async fn installs_resumes_and_checks_downloads() {
        use axum::{Router, http::HeaderMap, response::IntoResponse, routing::get};
        let data: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let hash: String = Sha256::digest(&data)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let listing = json!([
            {"path": "m-Q4_K_M.gguf", "size": data.len(), "lfs": {"oid": hash}},
            {"path": "mmproj-F16.gguf", "size": data.len(), "lfs": {"oid": hash}},
            {"path": "m-Q8_0.gguf", "size": data.len(), "lfs": {"oid": "00"}},
            {"path": "x/m-F16-00001-of-00002.gguf", "size": data.len(), "lfs": {"oid": hash}},
            {"path": "x/m-F16-00002-of-00002.gguf", "size": data.len(), "lfs": {"oid": hash}}
        ]);
        let arch = |a: &'static str| {
            get(move || async move { axum::Json(json!({"gguf": {"architecture": a}})) })
        };
        let file = move |h: HeaderMap| {
            let data = data.clone();
            async move {
                let from = h.get("range").and_then(|r| {
                    let r = r.to_str().ok()?.strip_prefix("bytes=")?;
                    r.strip_suffix('-')?.parse::<usize>().ok()
                });
                match from {
                    Some(n) => (axum::http::StatusCode::PARTIAL_CONTENT, data[n..].to_vec())
                        .into_response(),
                    None => data.into_response(),
                }
            }
        };
        let app = Router::new()
            .route("/api/models/a/b", arch("qwen3"))
            .route("/api/models/a/odd", arch("mamba"))
            .route(
                "/api/models/a/b/tree/main",
                get(move || async move { axum::Json(listing) }),
            )
            .route("/a/b/resolve/main/{file}", get(file.clone()))
            .route("/a/b/resolve/main/x/{file}", get(file));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });

        let dir = std::env::temp_dir().join(format!("crabbo-hub-{}", std::process::id()));
        let mut hub = Hub::new(dir.clone(), None, Folders::new(&dir, vec![])).unwrap();
        hub.site = format!("http://{addr}");
        // An interrupted download is finished, not started over.
        std::fs::create_dir_all(dir.join("a/b")).unwrap();
        let start: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(dir.join("a/b/m-Q4_K_M.gguf.part"), start).unwrap();
        assert_eq!(hub.pull("a/b").await.unwrap(), "a/b:Q4_K_M");
        let pull = hub.pulls.lock().unwrap()["a/b"].clone();
        assert_eq!(
            (pull.state, pull.done, pull.total),
            ("finished", 600_000, 600_000)
        );
        let m = hub.find("a/b").unwrap();
        assert_eq!(m.bytes, 300_000);
        assert!(m.eyes.as_ref().unwrap().ends_with("mmproj-F16.gguf"));

        // Models made out of it, and out of each other, stand on the same file.
        let extras = |system: &str| Extras {
            system: Some(system.into()),
            ..Extras::default()
        };
        let none = Path::new("");
        hub.make("crab", Some(&m), none, extras("one")).unwrap();
        let crab = hub.find("crab").unwrap();
        assert_eq!((&crab.name[..], &crab.path), ("crab:latest", &m.path));
        hub.make("me/other:v2", Some(&crab), none, Extras::default())
            .unwrap();
        hub.make("Crab", Some(&crab), none, extras("two")).unwrap();
        let system = |name: &str| hub.find(name).unwrap().extras.system.unwrap();
        assert_eq!(system("crab") + &system("me/other:v2"), "twoone");
        assert_eq!(hub.installed().len(), 3);
        assert!(hub.make("a/b", Some(&crab), none, extras("")).is_err());
        let gone = dir.join("none.gguf");
        assert!(hub.make("x", None, &gone, extras("")).is_err());
        let err = hub.remove("a/b:Q4_K_M").unwrap_err().to_string();
        assert!(
            err.contains("rab:latest") && err.contains("me/other:v2"),
            "{err}"
        );
        hub.remove("crab").unwrap();
        hub.remove("me/other:v2").unwrap();

        let err = hub.pull("a/b:Q8_0").await.unwrap_err().to_string();
        assert!(err.contains("damaged"), "{err}");
        assert_eq!(hub.installed().len(), 1);
        let err = hub.pull("a/odd").await.unwrap_err().to_string();
        assert!(err.contains("mamba"), "{err}");
        assert!(hub.pull("a/none").await.is_err());

        // One model in two files
        assert_eq!(hub.pull("a/b:F16").await.unwrap(), "a/b:F16");
        let split = hub.find("a/b:F16").unwrap();
        assert!(split.bytes == 600_000 && split.path.ends_with("m-F16-00001-of-00002.gguf"));
        assert_eq!(hub.installed().len(), 2);
        let second = dir.join("a/b/m-F16-00002-of-00002.gguf");
        std::fs::rename(&second, dir.join("aside")).unwrap();
        assert!(hub.find("a/b:F16").is_none());
        std::fs::rename(dir.join("aside"), &second).unwrap();
        hub.remove("a/b:F16").unwrap();
        assert!(!second.exists());

        hub.remove("a/b:Q4_K_M").unwrap();
        assert!(hub.installed().is_empty());
        assert!(!dir.join("a/b/mmproj-F16.gguf").exists());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn reads_ollamas_folder_without_touching_it() {
        let dir = std::env::temp_dir().join(format!("gateway-ollama-{}", std::process::id()));
        let (tags, blobs) = (
            dir.join("manifests/registry.ollama.ai/library/tiny"),
            dir.join("blobs"),
        );
        std::fs::create_dir_all(&tags).unwrap();
        std::fs::create_dir_all(&blobs).unwrap();
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let file = |arch: &str| {
            let mut f = b"GGUF\x03\0\0\0".to_vec();
            f.extend([0u64, 3].iter().flat_map(|n| n.to_le_bytes()));
            for (k, v) in [
                ("general.architecture", arch),
                ("tokenizer.ggml.model", "gpt2"),
                ("tokenizer.ggml.pre", "qwen2"),
            ] {
                f.extend([text(k), 8u32.to_le_bytes().to_vec(), text(v)].concat());
            }
            f
        };
        let add = |tag: &str, letter: &str, arch: &str| {
            let hash = letter.repeat(64);
            let blob = blobs.join(format!("sha256-{hash}"));
            std::fs::write(&blob, file(arch)).unwrap();
            let manifest = serde_json::json!({"layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": format!("sha256:{hash}"),
            }]});
            std::fs::write(tags.join(tag), manifest.to_string()).unwrap();
            blob
        };
        let blob = add("1b", "a", "qwen3");
        add("other", "b", "unknown");

        // A newer Ollama keeps its records elsewhere. One is in both places.
        let newer = dir.join("manifests-v2/ollama.com/library/tiny");
        std::fs::create_dir_all(&newer).unwrap();
        std::fs::copy(tags.join("1b"), newer.join("1b")).unwrap();
        std::fs::copy(tags.join("1b"), newer.join("2b")).unwrap();

        let hub = Hub::new(
            dir.join("own"),
            Some(dir.clone()),
            Folders::new(&dir, vec![]),
        )
        .unwrap();
        let names: Vec<_> = hub.installed().into_iter().map(|m| m.name).collect();
        assert_eq!(names, ["ollama/tiny:1b", "ollama/tiny:2b"]);
        let err = hub.remove("ollama/tiny:1b").unwrap_err().to_string();
        assert!(err.contains("ollama rm"), "{err}");
        assert!(blob.is_file());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn knows_what_can_be_installed() {
        assert!(is_model("UD/Qwen3.5-9B-Q4_K_M.gguf"));
        for no in ["MTP/mtp-gemma-Q4_0.gguf", "mmproj-F16.gguf", "a.md"] {
            assert!(!is_model(no), "{no}");
        }
        assert!(reads("Q4_K_XL") && reads("BF16") && !reads("Q3_K_M") && !reads("IQ4_XS"));
        assert_eq!(weights("a/Qwen4-35B-A3B-GGUF", 26_000_000), 35_000_000_000);
        assert_eq!(weights("a/Qwen3-8B-GGUF", 8_190_000_000), 8_190_000_000);
        assert_eq!(weights("a/gemma-4-E4B-it", 7_518_000_000), 7_518_000_000);
        assert_eq!(weights("a/nomic-embed", 137_000_000), 137_000_000);
    }
}
