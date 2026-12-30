//! Model files that are on this PC already, such as those of LM Studio. They are used
//! where they are, and only ever read.

use super::{
    gguf,
    hub::{self, Installed, hex, is_eyes, is_model, quant_of},
    ollama::Extras,
    tokenizer,
};
use anyhow::{Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::{Component, Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// How deep to look. LM Studio keeps files in `owner/repo/`.
const DEEP: usize = 4;
/// Folders with more in them than this aren't for models.
const MANY: usize = 20_000;

/// One of the folders, for the dashboard and the app.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Folder {
    /// As it is in the settings.
    pub path: String,
    pub models: usize,
    /// Model files that the engine can't run.
    pub others: usize,
    /// It isn't there, for example because its drive isn't connected.
    pub missing: bool,
}

#[derive(Default)]
struct Seen {
    /// Whether the engine can run a file, by its path and when it changed.
    files: HashMap<PathBuf, (Option<SystemTime>, bool)>,
    /// What was found the last time.
    last: Option<(Instant, Vec<Installed>, Vec<Folder>)>,
}

pub struct Folders {
    /// Paths in the settings are relative to this.
    base: PathBuf,
    list: Mutex<Vec<String>>,
    seen: Mutex<Seen>,
}

/// The files in a folder and the folders in it.
fn collect(dir: &Path, depth: usize, left: &mut usize, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if *left == 0 {
            return;
        }
        *left -= 1;
        // Links aren't followed, so this always comes to an end.
        match entry.file_type() {
            Ok(t) if t.is_dir() && depth < DEEP => collect(&entry.path(), depth + 1, left, out),
            Ok(t) if t.is_file() => out.push(entry.path()),
            _ => {}
        }
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// `Some Model-Q4_K_M.gguf` as `mine/Some-Model:Q4_K_M`.
fn name(file: &str) -> String {
    let stem = &file[..file.len() - ".gguf".len()];
    let quant = quant_of(file);
    let at = stem.to_uppercase().rfind(&quant);
    // Without a version in its name, the whole name is what `quant_of` gives.
    let own = match at.filter(|at| *at > 0 && stem.is_char_boundary(*at)) {
        Some(at) => stem[..at].trim_end_matches(['-', '.', '_', ' ']),
        None => stem,
    };
    let safe = |c: char| match c {
        c if c.is_ascii_alphanumeric() || "._-".contains(c) => c,
        _ => '-',
    };
    let own: String = own.chars().map(safe).collect();
    let own = own.trim_matches(['.', '-']);
    match at {
        Some(at) if at > 0 => format!("mine/{own}:{quant}"),
        _ => format!("mine/{own}"),
    }
}

/// The way from one folder to another on the same drive, or all of `to`. A drive may
/// get another letter on another PC.
pub fn way(base: &Path, to: &Path) -> String {
    let (base, all): (Vec<_>, Vec<_>) = (base.components().collect(), to.components().collect());
    let same = base.iter().zip(&all).take_while(|(a, b)| a == b).count();
    let plain = |p: &Path| p.to_string_lossy().replace('\\', "/");
    // On Windows the drive and its root count as two.
    let root = all
        .iter()
        .take_while(|c| matches!(c, Component::Prefix(_) | Component::RootDir))
        .count();
    if same < root {
        return plain(to);
    }
    let up = base[same..].iter().map(|_| Component::ParentDir);
    let way: PathBuf = up.chain(all[same..].iter().copied()).collect();
    match plain(&way) {
        way if way.is_empty() => ".".into(),
        way => way,
    }
}

impl Folders {
    pub fn new(base: &Path, list: Vec<String>) -> Self {
        Self {
            base: std::path::absolute(base).unwrap_or(base.into()),
            list: Mutex::new(list),
            seen: Mutex::default(),
        }
    }

    fn look(&self) -> (Vec<Installed>, Vec<Folder>) {
        let list = self.list.lock().unwrap().clone();
        let mut seen = self.seen.lock().unwrap();
        if let Some((at, models, folders)) = &seen.last
            && at.elapsed() < Duration::from_secs(5)
        {
            return (models.clone(), folders.clone());
        }
        let (mut models, mut folders, mut known) = (vec![], vec![], HashMap::new());
        for path in list {
            let full = self.base.join(&path);
            let mut files = vec![];
            collect(&full, 0, &mut MANY.clone(), &mut files);
            files.sort();
            let mut folder = Folder {
                missing: !full.is_dir(),
                path,
                ..Default::default()
            };
            for file in &files {
                let own = file_name(file);
                // Of a model in several files, only the first counts.
                if !is_model(&own) || gguf::files(file).is_none() {
                    continue;
                }
                let Some(bytes) = gguf::size(file) else {
                    folder.others += 1;
                    continue;
                };
                let info = file.metadata().ok();
                let changed = info.as_ref().and_then(|m| m.modified().ok());
                let runs = match seen.files.get(file).filter(|(at, _)| *at == changed) {
                    Some((_, runs)) => *runs,
                    None => runs(file),
                };
                known.insert(file.clone(), (changed, runs));
                if !runs {
                    folder.others += 1;
                    continue;
                }
                folder.models += 1;
                let mut name = name(&own);
                let taken = |name: &str| models.iter().any(|m: &Installed| m.name == name);
                let first = name.clone();
                for n in 2.. {
                    if !taken(&name) {
                        break;
                    }
                    let (own, quant) = first.split_once(':').unwrap_or((&first, ""));
                    let quant = if quant.is_empty() {
                        ""
                    } else {
                        &first[own.len()..]
                    };
                    name = format!("{own}-{n}{quant}");
                }
                models.push(Installed {
                    digest: hex(&Sha256::digest(format!("{name} {bytes}"))),
                    modified: changed.unwrap_or(UNIX_EPOCH),
                    name,
                    bytes,
                    eyes: eyes(file, &files),
                    sees: false,
                    hears: false,
                    path: file.clone(),
                    from_ollama: false,
                    from_folder: true,
                    made: None,
                    extras: Extras::default(),
                });
            }
            folders.push(folder);
        }
        seen.files = known;
        seen.last = Some((Instant::now(), models.clone(), folders.clone()));
        (models, folders)
    }

    pub fn models(&self) -> Vec<Installed> {
        self.look().0
    }

    pub fn folders(&self) -> Vec<Folder> {
        self.look().1
    }

    /// The setting with one more folder. `used` are those that Crabbo reads anyway.
    pub fn with(&self, path: &str, used: &[PathBuf]) -> Result<Vec<String>> {
        let path = Path::new(path.trim().trim_matches('"'));
        ensure!(
            path.is_absolute(),
            "write the whole path, such as D:/Models"
        );
        // A model file stands for the folder it is in.
        let path = match path.is_file() {
            true => path.parent().unwrap_or(path),
            false => path,
        };
        ensure!(path.is_dir(), "there is no folder {}", path.display());
        ensure!(
            path.parent().is_some(),
            "choose the folder with the models, not a whole drive"
        );
        let full = std::path::absolute(path)?;
        let real = |p: &Path| p.canonicalize().ok();
        let new = real(&full).unwrap_or(full.clone());
        let mut list = self.list.lock().unwrap().clone();
        let there = list.iter().map(|p| self.base.join(p));
        let mut there = there.chain(used.iter().cloned()).filter_map(|p| real(&p));
        ensure!(
            !there.any(|p| new.starts_with(p)),
            "Crabbo already uses the models in that folder"
        );
        // Folders inside the new one come with it.
        list.retain(|p| !real(&self.base.join(p)).is_some_and(|p| p.starts_with(&new)));
        list.push(way(&self.base, &full));
        Ok(list)
    }

    /// The setting without one of the folders. Its files stay as they are.
    pub fn without(&self, path: &str) -> Vec<String> {
        let mut list = self.list.lock().unwrap().clone();
        list.retain(|p| p != path);
        list
    }

    pub fn set(&self, list: Vec<String>) {
        *self.list.lock().unwrap() = list;
        self.seen.lock().unwrap().last = None;
    }
}

/// One file as a model.
pub fn single(file: &Path) -> Option<Installed> {
    let info = file.metadata().ok().filter(|m| m.is_file())?;
    let beside = std::fs::read_dir(file.parent()?).ok()?.flatten();
    let beside: Vec<PathBuf> = beside.map(|e| e.path()).collect();
    let eyes = eyes(file, &beside);
    Some(Installed {
        name: file_name(file),
        bytes: gguf::size(file)?,
        sees: eyes.as_deref().is_some_and(super::vision::supported),
        hears: eyes.as_deref().is_some_and(super::hearing::supported),
        eyes,
        path: file.into(),
        from_ollama: false,
        from_folder: true,
        made: None,
        extras: Extras::default(),
        digest: String::new(),
        modified: info.modified().ok()?,
    })
}

/// Whether the engine can run a file.
pub fn runs(file: &Path) -> bool {
    // All of its files have to be there.
    gguf::size(file).is_some()
        && gguf::kind(file)
            .is_ok_and(|k| hub::can(&k.architecture) && tokenizer::known(&k.tokenizer, &k.words))
}

/// The part for pictures that lies beside a model, if it can only belong to that one.
fn eyes(model: &Path, files: &[PathBuf]) -> Option<PathBuf> {
    let beside = || files.iter().filter(|f| f.parent() == model.parent());
    let own = |f: &Path| {
        let name = name(&file_name(f));
        name.split(':').next().unwrap_or_default().to_string()
    };
    let alone = beside()
        .filter(|f| is_model(&file_name(f)))
        .all(|f| own(f) == own(model));
    let eyes = beside().find(|f| is_eyes(&file_name(f)));
    eyes.filter(|_| alone).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_files() {
        for (file, wanted) in [
            ("Qwen3-4B-Q4_K_M.gguf", "mine/Qwen3-4B:Q4_K_M"),
            ("my model.q8_0.gguf", "mine/my-model:Q8_0"),
            ("tinyllama.gguf", "mine/tinyllama"),
        ] {
            assert_eq!(name(file), wanted);
        }
    }

    #[test]
    fn finds_the_way() {
        let p = |s: &str| PathBuf::from(s);
        let base = p("/a/b/app");
        assert_eq!(way(&base, &p("/a/models")), "../../models");
        assert_eq!(way(&base, &p("/a/b/app/x")), "x");
        #[cfg(windows)]
        {
            let base = p(r"E:\Things\App");
            assert_eq!(way(&base, &p(r"E:\Models\x")), "../../Models/x");
            assert_eq!(way(&base, &p(r"D:\Models\x")), "D:/Models/x");
        }
    }

    #[test]
    fn uses_folders_as_they_are() {
        let dir = std::env::temp_dir().join(format!("crabbo folders {}", std::process::id()));
        let models = dir.join("lm").join("owner").join("repo");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::create_dir_all(dir.join("app")).unwrap();
        std::fs::write(models.join("broken-Q4_0.gguf"), b"GGUF nothing").unwrap();
        std::fs::write(models.join("notes.txt"), b"hi").unwrap();
        let f = Folders::new(&dir.join("app"), vec![]);
        let lm = dir.join("lm");
        let list = f.with(lm.to_str().unwrap(), &[]).unwrap();
        assert_eq!(list, ["../lm"]);
        f.set(f.with(models.to_str().unwrap(), &[]).unwrap());
        // It takes the place of the one inside it.
        assert_eq!(f.with(lm.to_str().unwrap(), &[]).unwrap(), list);
        f.set(list);
        assert!(f.with(models.to_str().unwrap(), &[]).is_err());
        let folder = Folder {
            path: "../lm".into(),
            others: 1,
            ..Default::default()
        };
        assert_eq!((f.models().len(), f.folders()), (0, vec![folder]));
        for wrong in ["lm", "/", dir.join("none").to_str().unwrap()] {
            assert!(f.with(wrong, &[]).is_err(), "{wrong}");
        }
        assert!(f.with(lm.to_str().unwrap(), &[]).is_err());
        assert!(f.with(models.to_str().unwrap(), &[lm.clone()]).is_err());
        f.set(f.without("../lm"));
        assert!(f.folders().is_empty() && models.join("broken-Q4_0.gguf").is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
