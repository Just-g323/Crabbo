//! Finds models that Ollama has downloaded. Nothing in its folder is ever changed.

use super::{gguf, hub, hub::Installed, tokenizer};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Mutex,
    time::SystemTime,
};

/// Settings that Ollama keeps with a model and the engine understands.
pub const SETTINGS: [&str; 8] = [
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "stop",
];

/// What the makers of an Ollama model added to it, or the user to a model of their own.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Extras {
    /// Instructions. Empty ones take away those of the model below.
    pub system: Option<String>,
    pub settings: Map<String, Value>,
    /// How every chat starts.
    pub messages: Vec<Value>,
}

impl Extras {
    /// These with the changes of a model made from it.
    pub fn with(&self, more: &Self) -> Self {
        let mut out = self.clone();
        out.settings.extend(more.settings.clone());
        // Nothing takes a setting away again.
        out.settings.retain(|_, v| !v.is_null());
        if more.system.is_some() {
            out.system = more.system.clone();
        }
        if !more.messages.is_empty() {
            out.messages = more.messages.clone();
        }
        out
    }

    /// Fills in what the request leaves open.
    pub fn apply(&self, body: &mut Value) {
        for (k, v) in &self.settings {
            if k == "num_predict" {
                let free = body["max_tokens"].is_null() && body["max_completion_tokens"].is_null();
                // Below zero means no limit.
                if free && v.as_i64().is_some_and(|n| n > 0) {
                    body["max_tokens"] = v.clone();
                }
            } else if body[k].is_null() {
                body[k] = v.clone();
            }
        }
        let Some(messages) = body["messages"].as_array_mut() else {
            return;
        };
        let own = |m: &Value| m["role"] == "system" || m["role"] == "developer";
        let system = self.system.as_ref().filter(|s| !s.is_empty());
        if let Some(system) = system.filter(|_| !messages.iter().any(own)) {
            messages.insert(0, json!({"role": "system", "content": system}));
        }
        let at = messages.first().is_some_and(own) as usize;
        messages.splice(at..at, self.messages.iter().cloned());
    }
}

type Seen = HashMap<PathBuf, (Option<SystemTime>, Option<Installed>)>;

pub struct Ollama {
    pub dir: PathBuf,
    /// Manifests already read, so that listing stays quick.
    seen: Mutex<Seen>,
}

impl Ollama {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            seen: Mutex::default(),
        }
    }

    /// The models the engine can run.
    pub fn models(&self) -> Vec<Installed> {
        // Newer versions of Ollama write to the first one, and still read the other.
        let mut files = vec![];
        for root in ["manifests-v2", "manifests"].map(|r| self.dir.join(r)) {
            let mut found = vec![];
            collect(&root, 0, &mut found);
            files.extend(found.into_iter().map(|f| (root.clone(), f)));
        }
        let mut seen = self.seen.lock().unwrap();
        seen.retain(|path, _| files.iter().any(|(_, f)| f == path));
        let mut out: Vec<Installed> = vec![];
        for (root, path) in files {
            let changed = path.metadata().and_then(|m| m.modified()).ok();
            let known = seen.get(&path).filter(|(at, _)| *at == changed);
            let model = match known {
                Some((_, m)) => m.clone(),
                None => {
                    let m = self.read(&root, &path).ok();
                    seen.insert(path, (changed, m.clone()));
                    m
                }
            };
            let is_new = |m: &Installed| out.iter().all(|o| o.name != m.name);
            let model = model.filter(|m| m.path.is_file() && is_new(m));
            out.extend(model);
        }
        out
    }

    fn read(&self, root: &Path, path: &Path) -> Result<Installed> {
        let text = std::fs::read(path)?;
        let manifest: Value = serde_json::from_slice(&text)?;
        let layers = manifest["layers"].as_array().context("no layers")?;
        let layer = |kind: &str| {
            layers.iter().find(|l| {
                let t = l["mediaType"].as_str().unwrap_or_default();
                t.strip_prefix("application/vnd.ollama.image.") == Some(kind)
            })
        };
        ensure!(layer("adapter").is_none(), "adapters aren't supported");
        let blob = |l: &Value| -> Result<PathBuf> {
            let hash = l["digest"].as_str().and_then(|d| d.strip_prefix("sha256:"));
            let hash = hash.context("no digest")?;
            ensure!(
                hash.len() == 64 && hash.chars().all(|c| c.is_ascii_hexdigit()),
                "bad digest"
            );
            Ok(self.dir.join("blobs").join(format!("sha256-{hash}")))
        };
        let model = blob(layer("model").context("no model")?)?;
        let kind = gguf::kind(&model)?;
        ensure!(
            hub::can(&kind.architecture) && tokenizer::known(&kind.tokenizer, &kind.words),
            "not supported"
        );

        let mut extras = Extras::default();
        if let Some(l) = layer("system") {
            let text = std::fs::read_to_string(blob(l)?)?;
            extras.system = Some(text).filter(|t| !t.trim().is_empty());
        }
        if let Some(l) = layer("params") {
            let params: Value = serde_json::from_slice(&std::fs::read(blob(l)?)?)?;
            for k in SETTINGS {
                if !params[k].is_null() {
                    extras.settings.insert(k.into(), params[k].clone());
                }
            }
        }
        let parts: Vec<String> = path
            .strip_prefix(root)?
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        Ok(Installed {
            name: name(&parts).context("odd manifest path")?,
            bytes: model.metadata()?.len(),
            path: model,
            eyes: layer("projector").map(blob).transpose()?,
            sees: false,
            hears: false,
            from_ollama: true,
            from_folder: false,
            made: None,
            digest: super::hub::hex(&Sha256::digest(&text)),
            modified: path.metadata()?.modified()?,
            extras,
        })
    }
}

fn collect(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        match e.file_type() {
            Ok(t) if t.is_dir() && depth < 6 => collect(&e.path(), depth + 1, out),
            Ok(t) if t.is_file() => out.push(e.path()),
            _ => {}
        }
    }
}

/// `registry.ollama.ai/library/qwen3/8b` is what Ollama shows as `qwen3:8b`.
fn name(parts: &[String]) -> Option<String> {
    let (tag, path) = parts.split_last()?;
    let own = |site: &str| matches!(site, "registry.ollama.ai" | "ollama.com");
    let path = match path {
        [site, library, rest @ ..] if own(site) && library == "library" => rest,
        [site, rest @ ..] if own(site) => rest,
        all => all,
    };
    (!path.is_empty()).then(|| format!("ollama/{}:{tag}", path.join("/")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_models_like_ollama() {
        let of = |p: &str| name(&p.split('/').map(String::from).collect::<Vec<_>>());
        for (path, want) in [
            ("registry.ollama.ai/library/qwen3/8b", "ollama/qwen3:8b"),
            ("registry.ollama.ai/me/bot/latest", "ollama/me/bot:latest"),
            ("ollama.com/library/qwen3/8b", "ollama/qwen3:8b"),
            ("hf.co/a/b/Q4_K_M", "ollama/hf.co/a/b:Q4_K_M"),
        ] {
            assert_eq!(of(path).as_deref(), Some(want));
        }
        assert_eq!(of("stray"), None);
    }

    #[test]
    fn fills_in_only_what_is_missing() {
        let e = Extras {
            system: Some("Be kind.".into()),
            settings: json!({"temperature": 0.7, "top_k": 20})
                .as_object()
                .unwrap()
                .clone(),
            ..Extras::default()
        };
        let user = json!({"role": "user", "content": "hi"});
        let mut body = json!({"messages": [user], "temperature": 0});
        e.apply(&mut body);
        assert_eq!(
            (&body["temperature"], &body["top_k"]),
            (&json!(0), &json!(20))
        );
        assert_eq!(body["messages"][0]["content"], "Be kind.");
        let mut own = json!({"messages": [{"role": "system", "content": "x"}, user]});
        e.apply(&mut own);
        assert_eq!(own["messages"].as_array().unwrap().len(), 2);

        let mine = Extras {
            system: Some("".into()),
            settings: json!({"top_k": 5, "num_predict": 9, "min_p": null})
                .as_object()
                .unwrap()
                .clone(),
            messages: vec![json!({"role": "user", "content": "first"})],
        };
        let mut body = json!({"messages": [user]});
        e.with(&mine).apply(&mut body);
        assert_eq!(body["messages"][0]["content"], "first");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(
            (&body["max_tokens"], &body["top_k"], &body["temperature"]),
            (&json!(9), &json!(5), &json!(0.7))
        );
    }
}
