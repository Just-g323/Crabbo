//! Finds passages in the user's own files, for questions about them. The files are only
//! read. What was read is kept in a folder beside the settings, so that asking is quick.

use crate::{App, engine::Engine, engine::folders::way, models::error, read::read};
use anyhow::{Context, Result, ensure};
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant, UNIX_EPOCH},
};

/// More files than this in all are too many for one PC to look through each time.
const MANY: usize = 5_000;
const DEEP: usize = 12;
const LARGEST: u64 = 100_000_000;
/// Letters in one passage, and how many of them the next one starts with.
const PART: usize = 1000;
const AGAIN: usize = 150;
/// How many passages a question gets, and one about a whole file.
const GIVEN: usize = 7;
const WHOLE: usize = 18;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Part {
    /// From 1, or 0 for files without pages.
    page: usize,
    text: String,
    #[serde(with = "packed", default)]
    vector: Vec<i8>,
}

/// Vectors as short texts.
mod packed {
    use super::{Deserialize, Result};
    use base64::prelude::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[i8], to: S) -> Result<S::Ok, S::Error> {
        let bytes: Vec<u8> = v.iter().map(|n| *n as u8).collect();
        to.serialize_str(&BASE64_STANDARD.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<i8>, D::Error> {
        let text = String::deserialize(from)?;
        let bytes = BASE64_STANDARD.decode(text);
        let bytes = bytes.map_err(serde::de::Error::custom)?;
        Ok(bytes.into_iter().map(|b| b as i8).collect())
    }
}

/// A file that was read.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
struct Doc {
    /// The way to it from the folder of the settings.
    path: String,
    changed: u64,
    bytes: u64,
    /// Why it can't be used.
    problem: Option<String>,
    /// The model that made the vectors.
    model: Option<String>,
    parts: Vec<Part>,
}

#[derive(Default)]
struct Known {
    folders: Vec<String>,
    docs: HashMap<String, Arc<Doc>>,
    /// Files done and in all, while some are being read.
    work: Option<(usize, usize)>,
    looked: Option<Instant>,
}

pub struct Files {
    base: PathBuf,
    /// Nothing if this is turned off.
    dir: Option<PathBuf>,
    known: Mutex<Known>,
    /// Only one at a time looks for changes.
    turn: tokio::sync::Mutex<()>,
}

/// A file as it is on the disk now.
struct Seen {
    full: PathBuf,
    path: String,
    changed: u64,
    bytes: u64,
}

/// What a question gets to see.
#[derive(Debug, Serialize, PartialEq)]
pub struct Passage {
    file: String,
    path: String,
    page: usize,
    text: String,
}

fn collect(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if out.len() >= MANY {
            return;
        }
        let name = entry.file_name().to_string_lossy().to_lowercase();
        let skip = name.starts_with(['.', '~', '$'])
            || matches!(name.as_str(), "node_modules" | "target" | "__pycache__");
        // Links aren't followed, so this always comes to an end.
        match entry.file_type() {
            _ if skip => {}
            Ok(t) if t.is_dir() && depth < DEEP => collect(&entry.path(), depth + 1, out),
            Ok(t) if t.is_file() && crate::read::can(&entry.path()) => out.push(entry.path()),
            _ => {}
        }
    }
}

/// Cuts a page into passages that end where a paragraph, line or sentence does.
fn cut(text: &str) -> Vec<&str> {
    let mut out = vec![];
    let mut rest = text.trim();
    let near = |s: &str, n: usize| (0..=n.min(s.len())).rev().find(|i| s.is_char_boundary(*i));
    while rest.len() > PART + PART / 4 {
        let most = near(rest, PART).unwrap_or(rest.len());
        let least = near(rest, PART / 2).unwrap_or(0);
        let part = &rest[least..most];
        let end = ["\n\n", "\n", ". ", " "]
            .iter()
            .find_map(|s| part.rfind(s).map(|i| least + i + s.len()))
            .unwrap_or(most);
        out.push(rest[..end].trim());
        // The next one starts a little earlier, at a word.
        let back = near(rest, end - AGAIN.min(end / 2)).unwrap_or(end);
        let start = rest[back..end].find([' ', '\n']).map_or(end, |i| back + i);
        rest = rest[start..].trim_start();
    }
    out.push(rest);
    out.retain(|p| !p.is_empty());
    out
}

/// Words in small letters, without the most usual English endings.
fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    let all = text.split(|c: char| !c.is_alphanumeric());
    all.filter(|w| !w.is_empty()).map(|w| {
        let w = w.to_lowercase();
        let ends = ["ing", "ies", "ed", "es", "s"];
        let short = ends.iter().find_map(|e| w.strip_suffix(e));
        match short {
            Some(short) if short.chars().count() >= 3 => short.to_string(),
            _ => w,
        }
    })
}

/// Words that say nothing about what is asked.
const EMPTY: &str = "a an and are as at be by can did do does for from had has have how i in is it its me my of on or our said say show tell that the their there these this to was we were what when where which who why will with you your about please file files document documents";

fn smaller(v: &[f32]) -> Vec<i8> {
    let most = v.iter().fold(1e-9f32, |m, x| m.max(x.abs()));
    v.iter().map(|x| (x / most * 127.0).round() as i8).collect()
}

fn alike(a: &[i8], b: &[i8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return -1.0;
    }
    let dot = |a: &[i8], b: &[i8]| -> f32 {
        let all = a.iter().zip(b);
        all.map(|(a, b)| i32::from(*a) * i32::from(*b)).sum::<i32>() as f32
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(1e-9)
}

fn name_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// How well each passage fits the words of a question (BM25). `before` holds what was
/// asked earlier, which counts less.
fn by_words(parts: &[(&Doc, &Part)], question: &str, before: &str) -> Vec<f32> {
    let empty: HashSet<&str> = EMPTY.split(' ').collect();
    let mut wanted: HashMap<String, f32> = HashMap::new();
    for (text, weight) in [(before, 0.3), (question, 1.0)] {
        let useful = text.to_lowercase();
        let useful: Vec<&str> = useful
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !empty.contains(w))
            .collect();
        for w in words(&useful.join(" ")) {
            wanted.insert(w, weight);
        }
    }
    let wanted: Vec<(String, f32)> = wanted.into_iter().collect();
    // How often each word is in each passage, and the length of that.
    let counts: Vec<(Vec<f32>, f32)> = parts
        .par_iter()
        .map(|(doc, part)| {
            let (mut found, mut length) = (vec![0.0; wanted.len()], 0.0);
            // The file's name says what it is about.
            for w in words(&part.text).chain(words(name_of(&doc.path))) {
                length += 1.0;
                if let Some(i) = wanted.iter().position(|(word, _)| *word == w) {
                    found[i] += 1.0;
                }
            }
            (found, length)
        })
        .collect();
    let all = counts.len().max(1) as f32;
    let usual = counts.iter().map(|c| c.1).sum::<f32>() / all;
    let rare: Vec<f32> = (0..wanted.len())
        .map(|i| {
            let with = counts.iter().filter(|c| c.0[i] > 0.0).count() as f32;
            ((all - with + 0.5) / (with + 0.5) + 1.0).ln() * wanted[i].1
        })
        .collect();
    let score = |(found, length): &(Vec<f32>, f32)| {
        let even = 1.2 * (0.25 + 0.75 * length / usual.max(1.0));
        let each = found.iter().zip(&rare);
        each.map(|(n, rare)| rare * n * 2.2 / (n + even)).sum()
    };
    counts.iter().map(score).collect()
}

/// The best of two ways to look: by words, and by meaning.
fn best(words: &[f32], meaning: &[f32]) -> Vec<usize> {
    let mut sum = vec![0.0f32; words.len()];
    for (scores, least, part) in [(words, 1e-6, 0.2), (meaning, 0.1, 0.65)] {
        // Far behind the best one means that it is about something else.
        let top = scores.iter().fold(0f32, |m, s| m.max(*s));
        let least = (top * part).max(least);
        let mut order: Vec<usize> = (0..scores.len()).filter(|i| scores[*i] > least).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        for (rank, i) in order.into_iter().take(60).enumerate() {
            sum[i] += 1.0 / (30.0 + rank as f32);
        }
    }
    let mut order: Vec<usize> = (0..sum.len()).filter(|i| sum[*i] > 0.0).collect();
    order.sort_by(|a, b| sum[*b].total_cmp(&sum[*a]));
    order
}

/// Whether a question names a file, as in "summarise budget 2024".
fn names(question: &str, path: &str) -> bool {
    let plain = |s: &str| {
        let all = s.split(|c: char| !c.is_alphanumeric());
        let all: Vec<String> = all
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect();
        format!(" {} ", all.join(" "))
    };
    let name = name_of(path);
    let stem = plain(name.rsplit_once('.').map_or(name, |(s, _)| s));
    let whole = question.to_lowercase().contains(&name.to_lowercase());
    // One usual word, such as "notes", may not mean the file.
    whole || (stem.trim().contains(' ') && plain(question).contains(&stem))
}

impl Files {
    pub fn new(base: &Path, dir: &str) -> Self {
        let base = std::path::absolute(base).unwrap_or(base.into());
        let dir = (!dir.is_empty()).then(|| base.join(dir));
        let mut known = Known::default();
        if let Some(dir) = &dir {
            let read = |p: PathBuf| std::fs::read(p).ok();
            let folders = read(dir.join("folders.json"));
            let folders = folders.and_then(|b| serde_json::from_slice(&b).ok());
            known.folders = folders.unwrap_or_default();
            for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                let doc = read(f.path()).and_then(|b| serde_json::from_slice::<Doc>(&b).ok());
                if let Some(doc) = doc.filter(|d| !d.path.is_empty()) {
                    known.docs.insert(doc.path.clone(), Arc::new(doc));
                }
            }
        }
        Self {
            base,
            dir,
            known: Mutex::new(known),
            turn: Default::default(),
        }
    }

    fn dir(&self) -> Result<&Path> {
        let dir = self.dir.as_deref();
        dir.context("asking about files is turned off (files_dir in gateway.toml)")
    }

    fn save(&self, name: &str, what: &impl Serialize) -> Result<()> {
        let dir = self.dir()?;
        std::fs::create_dir_all(dir)?;
        // Writing it elsewhere first keeps the old one whole if the PC stops now.
        let part = dir.join(format!("{name}.part"));
        std::fs::write(&part, serde_json::to_vec(what)?)?;
        std::fs::rename(&part, dir.join(format!("{name}.json")))?;
        Ok(())
    }

    fn file(path: &str) -> String {
        let hash = Sha256::digest(path);
        hash[..16].iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Whether a file is in one of the folders. Both are ways from the same place.
    fn inside(&self, path: &str, folder: &str) -> bool {
        self.base.join(path).starts_with(self.base.join(folder))
    }

    /// Keeps a file that was read, unless its folder is no longer wanted.
    fn put(&self, doc: Doc) -> Result<()> {
        let mut known = self.known.lock().unwrap();
        if !known.folders.iter().any(|f| self.inside(&doc.path, f)) {
            return Ok(());
        }
        self.save(&Self::file(&doc.path), &doc)
            .context("can't save what was read")?;
        known.docs.insert(doc.path.clone(), Arc::new(doc));
        Ok(())
    }

    fn forget(&self, known: &mut Known, gone: impl Fn(&str) -> bool) {
        let paths: Vec<String> = known.docs.keys().filter(|p| gone(p)).cloned().collect();
        for path in paths {
            known.docs.remove(&path);
            if let Some(dir) = &self.dir {
                let _ = std::fs::remove_file(dir.join(Self::file(&path) + ".json"));
            }
        }
    }

    pub fn add(&self, path: &str) -> Result<()> {
        self.dir()?;
        let path = Path::new(path.trim().trim_matches('"'));
        ensure!(
            path.is_absolute(),
            "write the whole path, such as D:/Documents"
        );
        ensure!(path.is_dir(), "there is no folder {}", path.display());
        ensure!(
            path.parent().is_some(),
            "choose a folder with documents, not a whole drive"
        );
        let new = way(&self.base, &std::path::absolute(path)?);
        let mut known = self.known.lock().unwrap();
        let there = known.folders.iter().any(|f| self.inside(&new, f));
        ensure!(!there, "Crabbo already uses the files in that folder");
        let mut folders = known.folders.clone();
        // Folders inside the new one come with it.
        folders.retain(|f| !self.inside(f, &new));
        folders.push(new);
        self.save("folders", &folders)?;
        known.folders = folders;
        Ok(())
    }

    /// Stops using a folder, and forgets what was read there. The files stay.
    pub fn remove(&self, path: &str) -> Result<()> {
        let mut known = self.known.lock().unwrap();
        let mut folders = known.folders.clone();
        folders.retain(|f| f != path);
        ensure!(
            folders.len() < known.folders.len(),
            "Crabbo doesn't use a folder {path}"
        );
        self.save("folders", &folders)?;
        known.folders = folders;
        let kept = known.folders.clone();
        self.forget(&mut known, |p| !kept.iter().any(|f| self.inside(p, f)));
        Ok(())
    }

    /// For the app: the folders, and how far the reading is.
    pub fn view(&self, engine: Option<&Engine>) -> Value {
        if self.dir.is_none() {
            return Value::Null;
        }
        let known = self.known.lock().unwrap();
        let folders: Vec<Value> = known
            .folders
            .iter()
            .map(|f| {
                let docs = known.docs.values().filter(|d| self.inside(&d.path, f));
                let (bad, good): (Vec<_>, Vec<_>) = docs.partition(|d| d.problem.is_some());
                let mut unread: Vec<(String, &String)> = bad
                    .iter()
                    .filter_map(|d| Some((name_of(&d.path).to_string(), d.problem.as_ref()?)))
                    .collect();
                unread.sort();
                let more = unread.len();
                unread.truncate(50);
                let full = crate::read::tidy_path(&self.base.join(f));
                json!({"path": f, "shown": full, "files": good.len(), "others": more,
                    "unread": unread, "missing": !self.base.join(f).is_dir()})
            })
            .collect();
        let meaning = match folders.is_empty() {
            true => None,
            false => engine.and_then(|e| e.embedder()),
        };
        json!({"folders": folders, "work": known.work, "meaning": meaning})
    }

    fn look(&self) -> (Vec<Seen>, Vec<String>) {
        let folders = self.known.lock().unwrap().folders.clone();
        let (here, away): (Vec<_>, Vec<_>) = folders
            .into_iter()
            .partition(|f| self.base.join(f).is_dir());
        let mut files = vec![];
        for f in here {
            // Without ".." in the middle, as the way to a file starts from here again.
            let full = crate::read::tidy(&self.base.join(f));
            collect(&full, 0, &mut files);
        }
        let seen = |full: PathBuf| {
            let info = full.metadata().ok()?;
            let changed = info.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
            Some(Seen {
                path: way(&self.base, &full),
                full,
                changed: changed.as_millis() as u64,
                bytes: info.len(),
            })
        };
        (files.into_iter().filter_map(seen).collect(), away)
    }

    /// Reads what is new or changed, and forgets what is gone.
    pub async fn sync(self: &Arc<Self>, engine: Option<Arc<Engine>>) {
        if self.known.lock().unwrap().folders.is_empty() {
            return;
        }
        let _turn = self.turn.lock().await;
        let me = self.clone();
        let Ok((seen, away)) = tokio::task::spawn_blocking(move || me.look()).await else {
            return;
        };
        let new: Vec<Seen> = {
            let mut known = self.known.lock().unwrap();
            let there: HashSet<&str> = seen.iter().map(|s| s.path.as_str()).collect();
            // A drive that isn't connected now may come back.
            self.forget(&mut known, |p| {
                !there.contains(p) && !away.iter().any(|f| self.inside(p, f))
            });
            let same = |s: &Seen| {
                let doc = known.docs.get(&s.path);
                doc.is_some_and(|d| (d.changed, d.bytes) == (s.changed, s.bytes))
            };
            seen.into_iter().filter(|s| !same(s)).collect()
        };
        let all = new.len();
        for (i, s) in new.into_iter().enumerate() {
            self.known.lock().unwrap().work = Some((i, all));
            let (full, large) = (s.full, s.bytes > LARGEST);
            let work = tokio::task::spawn_blocking(move || match large {
                true => Err("larger than 100 MB".into()),
                false => read(&full),
            });
            // One odd file must not hold up the others.
            let done = tokio::time::timeout(Duration::from_secs(120), work).await;
            let pages = match done {
                Ok(Ok(pages)) => pages,
                Ok(Err(_)) => Err("damaged".into()),
                Err(_) => Err("took too long to read".into()),
            };
            let mut doc = Doc {
                path: s.path,
                changed: s.changed,
                bytes: s.bytes,
                ..Default::default()
            };
            match pages {
                Ok(pages) => {
                    for (page, text) in pages {
                        doc.parts.extend(cut(&text).into_iter().map(|t| Part {
                            page,
                            text: t.into(),
                            vector: vec![],
                        }));
                    }
                }
                Err(why) => doc.problem = Some(why),
            }
            if let Err(e) = self.put(doc) {
                eprintln!("{e:#}");
            }
        }
        if let Some(engine) = engine
            && let Err(e) = self.understand(&engine).await
        {
            // Looking by words still works.
            eprintln!("can't look through files by meaning: {e:#}");
        }
        let mut known = self.known.lock().unwrap();
        (known.work, known.looked) = (None, Some(Instant::now()));
    }

    /// Makes the vectors that are missing.
    async fn understand(&self, engine: &Engine) -> Result<()> {
        let Some(model) = engine.embedder() else {
            return Ok(());
        };
        let todo: Vec<Arc<Doc>> = {
            let known = self.known.lock().unwrap();
            let docs = known.docs.values().filter(|d| !d.parts.is_empty());
            let docs = docs.filter(|d| d.model.as_ref() != Some(&model));
            docs.cloned().collect()
        };
        let all = todo.len();
        for (i, doc) in todo.into_iter().enumerate() {
            self.known.lock().unwrap().work = Some((i, all));
            let mut doc = (*doc).clone();
            let name = name_of(&doc.path).to_string();
            for parts in doc.parts.chunks_mut(16) {
                let texts = parts.iter().map(|p| format!("{name}\n{}", p.text));
                let vectors = engine.numbers(&model, texts.collect(), false).await?;
                for (p, v) in parts.iter_mut().zip(vectors) {
                    p.vector = smaller(&v);
                }
            }
            doc.model = Some(model.clone());
            self.put(doc)?;
        }
        Ok(())
    }

    /// The passages that fit a question best.
    pub async fn search(
        self: &Arc<Self>,
        engine: Option<Arc<Engine>>,
        question: &str,
        before: &str,
    ) -> Vec<Passage> {
        let recent = |t: Instant| t.elapsed() < Duration::from_secs(10);
        if !self.known.lock().unwrap().looked.is_some_and(recent) {
            // A file that was just saved should be found. Many new ones go on being
            // read while this answers.
            let (me, engine) = (self.clone(), engine.clone());
            let work = tokio::spawn(async move { me.sync(engine).await });
            let _ = tokio::time::timeout(Duration::from_secs(5), work).await;
        }
        let docs: Vec<Arc<Doc>> = {
            let known = self.known.lock().unwrap();
            let mut docs: Vec<_> = known.docs.values().cloned().collect();
            docs.sort_by(|a, b| a.path.cmp(&b.path));
            docs
        };
        let mut vector = vec![];
        let model = engine.as_ref().and_then(|e| e.embedder());
        if let (Some(engine), Some(model)) = (&engine, &model)
            && docs.iter().any(|d| d.model.as_ref() == Some(model))
        {
            let ask = match before.is_empty() {
                true => question.to_string(),
                false => format!("{before}\n{question}"),
            };
            if let Ok(v) = engine.numbers(model, vec![ask], true).await {
                vector = v
                    .into_iter()
                    .next()
                    .map(|v| smaller(&v))
                    .unwrap_or_default();
            }
        }
        let (me, question, before) = (self.clone(), question.to_string(), before.to_string());
        let work = move || me.choose(&docs, &question, &before, &vector, model.as_deref());
        tokio::task::spawn_blocking(work).await.unwrap_or_default()
    }

    fn choose(
        &self,
        docs: &[Arc<Doc>],
        question: &str,
        before: &str,
        vector: &[i8],
        model: Option<&str>,
    ) -> Vec<Passage> {
        let named: Vec<&Arc<Doc>> = docs.iter().filter(|d| names(question, &d.path)).collect();
        let docs: Vec<&Doc> = match named.is_empty() {
            true => docs.iter().map(|d| &**d).collect(),
            false => named.iter().map(|d| &***d).collect(),
        };
        let parts: Vec<(&Doc, &Part)> = docs
            .iter()
            .flat_map(|d| d.parts.iter().map(|p| (*d, p)))
            .collect();
        let chosen: Vec<usize> = match named.is_empty() {
            false if parts.len() <= WHOLE => (0..parts.len()).collect(),
            _ => {
                let words = by_words(&parts, question, before);
                let meaning = |(d, p): &(&Doc, &Part)| match d.model.as_deref() == model {
                    true => alike(&p.vector, vector),
                    false => -1.0,
                };
                let meaning: Vec<f32> = parts.par_iter().map(meaning).collect();
                let mut order = best(&words, &meaning);
                order.truncate(GIVEN);
                if !named.is_empty() {
                    // How a file starts says most about what it is.
                    order.extend(0..3);
                }
                // As they are in the files, which reads better.
                order.sort();
                order.dedup();
                order
            }
        };
        let passage = |i: usize| {
            let (doc, part) = parts[i];
            let full = crate::read::tidy_path(&self.base.join(&doc.path));
            Passage {
                file: name_of(&doc.path).into(),
                path: full,
                page: part.page,
                text: part.text.clone(),
            }
        };
        chosen.into_iter().map(passage).collect()
    }
}

/// `{"add": folder}` or `{"remove": folder}`.
pub async fn change(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let done = match (body["add"].as_str(), body["remove"].as_str()) {
        (Some(path), _) => app.files.add(path),
        (_, Some(path)) => app.files.remove(path),
        _ => Err(anyhow::anyhow!("say which folder to add or remove")),
    };
    if let Err(e) = done {
        return error(StatusCode::BAD_REQUEST, format!("{e:#}"));
    }
    app.look_at_files();
    Json(json!({"ok": true})).into_response()
}

/// `{"question": "...", "before": "what was asked earlier"}`
pub async fn search(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let Some(question) = body["question"].as_str() else {
        return error(StatusCode::BAD_REQUEST, "\"question\" must be a text");
    };
    let before = body["before"].as_str().unwrap_or_default();
    let found = app.files.search(app.engine.clone(), question, before).await;
    Json(json!({"passages": found})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_texts() {
        assert_eq!(cut("  short  "), ["short"]);
        assert!(cut(" \n ").is_empty());
        let text = "Crabs é walk sideways. ".repeat(200);
        let parts = cut(&text);
        assert!(parts.len() > 4 && parts.iter().all(|p| p.len() <= PART + PART / 4));
        assert!(parts[..parts.len() - 1].iter().all(|p| p.ends_with('.')));
        // Nothing gets lost, also without a place to cut.
        let text = "é".repeat(3000);
        let sum: usize = cut(&text).iter().map(|p| p.len()).sum();
        assert!(sum >= text.len());
    }

    #[test]
    fn knows_when_a_file_is_meant() {
        assert!(names(
            "Summarise budget 2024 for me",
            "../x/Budget_2024.pdf"
        ));
        assert!(names("what is in notes.txt?", "notes.txt"));
        assert!(!names("take notes about crabs", "notes.txt"));
    }

    #[tokio::test]
    async fn finds_passages() {
        let dir = std::env::temp_dir().join(format!("crabbo files {}", std::process::id()));
        let docs = dir.join("docs");
        std::fs::create_dir_all(docs.join("more")).unwrap();
        std::fs::create_dir_all(dir.join("app")).unwrap();
        let write = |name: &str, text: &str| std::fs::write(docs.join(name), text).unwrap();
        write(
            "boiler.txt",
            "The boiler was serviced in March. It cost 120 euros.",
        );
        write("more/trip.md", "# Trip\nWe take the night train to Vienna.");
        write("picture.png", "not a document");
        write("empty.txt", " ");
        let files = Arc::new(Files::new(&dir.join("app"), "files"));
        for wrong in ["docs", "/", dir.join("none").to_str().unwrap()] {
            assert!(files.add(wrong).is_err(), "{wrong}");
        }
        files.add(docs.to_str().unwrap()).unwrap();
        assert!(files.add(docs.join("more").to_str().unwrap()).is_err());
        files.sync(None).await;
        let view = files.view(None);
        assert_eq!(view["folders"][0]["files"], 2, "{view}");
        assert_eq!(view["folders"][0]["others"], 1);
        let ask = async |f: &Arc<Files>, q: &str| {
            let found = f.search(None, q, "").await;
            found.first().map(|p| p.file.clone()).unwrap_or_default()
        };
        assert_eq!(
            ask(&files, "What did the boiler service cost?").await,
            "boiler.txt"
        );
        assert_eq!(ask(&files, "Which trains do we take?").await, "trip.md");
        // It is remembered, and changes are seen.
        let again = Arc::new(Files::new(&dir.join("app"), "files"));
        assert_eq!(again.known.lock().unwrap().docs.len(), 3);
        write(
            "boiler.txt",
            "The boiler was replaced by a heat pump, at last.",
        );
        std::fs::remove_file(docs.join("more/trip.md")).unwrap();
        assert_eq!(ask(&again, "heat pump").await, "boiler.txt");
        assert_eq!(ask(&again, "night train").await, "");
        again.remove("../docs").unwrap();
        assert!(again.known.lock().unwrap().docs.is_empty());
        assert!(docs.join("boiler.txt").is_file());
        assert_eq!(std::fs::read_dir(dir.join("app/files")).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn joins_words_and_meaning() {
        // The second is good in both ways.
        assert_eq!(best(&[3.0, 2.0, 0.0], &[-1.0, 0.8, 0.9])[0], 1);
        assert!(best(&[0.0], &[0.05]).is_empty());
        assert!(alike(&smaller(&[1.0, 2.0]), &smaller(&[2.0, 4.0])) > 0.99);
    }
}
