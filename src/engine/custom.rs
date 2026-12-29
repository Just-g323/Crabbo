//! Models that users make out of others: the same file with other instructions and
//! settings. Each is a small text file in `models/.custom/`, so it takes no room.

use super::{
    folders::{single, way},
    hub::{Installed, hex},
    ollama::{Extras, SETTINGS},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// How a model is made.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub name: String,
    /// The engine's name for the model below, or the way to a file from the models
    /// folder.
    pub from: String,
    /// `from` is a file.
    #[serde(default)]
    pub file: bool,
    #[serde(default)]
    pub extras: Extras,
}

pub struct Custom {
    models: PathBuf,
    dir: PathBuf,
}

/// The whole name, such as `crab:latest` for `crab`.
pub fn full_name(text: &str) -> Result<String> {
    let text = text.trim();
    let text = text.strip_prefix("local/").unwrap_or(text);
    let (name, tag) = text.split_once(':').unwrap_or((text, "latest"));
    let safe = |s: &str| {
        !s.is_empty()
            && !s.starts_with('.')
            && !s.ends_with('.')
            && s.len() <= 80
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
    };
    let parts: Vec<&str> = name.split('/').collect();
    ensure!(
        parts.len() <= 2 && parts.iter().all(|p| safe(p)) && safe(tag),
        "\"{text}\" can't be a model's name. Use letters, digits, dots and dashes, such as my-helper"
    );
    ensure!(
        parts.len() == 1 || !matches!(parts[0], "ollama" | "mine"),
        "names that start with {}/ belong to models from elsewhere. Choose another",
        parts[0]
    );
    Ok(format!("{name}:{tag}"))
}

impl Custom {
    pub fn new(models: &Path) -> Self {
        Self {
            models: models.into(),
            dir: models.join(".custom"),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        // Neither sign can be in a name.
        let file = name.to_lowercase().replace('/', "+").replace(':', "=");
        self.dir.join(file + ".json")
    }

    fn recipes(&self) -> Vec<(PathBuf, Vec<u8>, Recipe)> {
        let files = std::fs::read_dir(&self.dir).into_iter().flatten().flatten();
        let read = |path: PathBuf| {
            let text = std::fs::read(&path).ok()?;
            let recipe: Recipe = serde_json::from_slice(&text).ok()?;
            // A name that was changed by hand would lead to another file.
            (self.path(&recipe.name) == path).then_some((path, text, recipe))
        };
        files.filter_map(|f| read(f.path())).collect()
    }

    /// Those whose model below is among the `others`, or still a file.
    pub fn models(&self, others: &[Installed]) -> Vec<Installed> {
        let make = |(path, text, recipe): (PathBuf, Vec<u8>, Recipe)| {
            let base = match recipe.file {
                true => single(&self.models.join(&recipe.from))?,
                false => others.iter().find(|m| m.name == recipe.from)?.clone(),
            };
            Some(Installed {
                name: recipe.name.clone(),
                extras: base.extras.with(&recipe.extras),
                digest: hex(&Sha256::digest(&text)),
                modified: path.metadata().and_then(|m| m.modified()).ok()?,
                from_ollama: false,
                from_folder: false,
                made: Some(recipe),
                ..base
            })
        };
        self.recipes().into_iter().filter_map(make).collect()
    }

    /// Saves a model made out of `base`, or changes it.
    pub fn save(&self, name: String, base: &Installed, extras: Extras) -> Result<()> {
        let recipe = match &base.made {
            // All of them stand on a real model, never on each other.
            Some(made) => Recipe {
                name,
                extras: made.extras.with(&extras),
                ..made.clone()
            },
            None => Recipe {
                name,
                from: base.name.clone(),
                file: false,
                extras,
            },
        };
        self.write(&recipe)
    }

    /// The same for a model file somewhere on this PC.
    pub fn save_file(&self, name: String, file: &Path, extras: Extras) -> Result<()> {
        let recipe = Recipe {
            name,
            from: way(&std::path::absolute(&self.models)?, file),
            file: true,
            extras,
        };
        self.write(&recipe)
    }

    fn write(&self, recipe: &Recipe) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let path = self.path(&recipe.name);
        let part = path.with_extension("part");
        std::fs::write(&part, serde_json::to_string_pretty(recipe)?)?;
        std::fs::rename(&part, &path).context("can't save the model")
    }

    pub fn remove(&self, name: &str) -> Result<()> {
        std::fs::remove_file(self.path(name)).context("can't delete the model")
    }

    /// The models that need this one.
    pub fn on(&self, name: &str) -> Vec<String> {
        let all = self.recipes().into_iter().map(|(.., r)| r);
        let on = all.filter(|r| !r.file && r.from == name);
        on.map(|r| r.name).collect()
    }
}

/// Reads what an app asks to change, as Ollama's `create` has it. Returns that and
/// what was left out.
pub fn wishes(body: &Value) -> Result<(Extras, Vec<String>)> {
    for (key, why) in [
        (
            "files",
            "Crabbo can't take over model files this way. Give the path of the file on this PC as \"from\", or add its folder on the Models page",
        ),
        ("adapters", "Crabbo can't use adapters (LoRA)"),
        ("quantize", "Crabbo can't make smaller versions of a model"),
    ] {
        let empty = match &body[key] {
            Value::Null => true,
            Value::String(s) => s.is_empty(),
            Value::Object(m) => m.is_empty(),
            _ => false,
        };
        ensure!(empty, "{why}");
    }
    let mut left = vec![];
    let mut extras = Extras {
        system: body["system"].as_str().map(String::from),
        ..Extras::default()
    };
    if body["template"].as_str().is_some_and(|t| !t.is_empty()) {
        left.push("TEMPLATE (Crabbo always uses the model's own)".to_string());
    }
    for m in body["messages"].as_array().into_iter().flatten() {
        let role = m["role"].as_str().unwrap_or_default();
        ensure!(
            matches!(role, "system" | "user" | "assistant"),
            "a message must be from system, user or assistant, not \"{role}\""
        );
        let text = m["content"].as_str().context("a message has no text")?;
        extras.messages.push(json!({"role": role, "content": text}));
    }
    for (k, v) in body["parameters"].as_object().into_iter().flatten() {
        let known = SETTINGS.contains(&k.as_str())
            || matches!(k.as_str(), "num_ctx" | "num_predict" | "seed");
        if !known {
            left.push(format!("PARAMETER {k} (Crabbo has no such setting)"));
            continue;
        }
        let right = match k.as_str() {
            _ if v.is_null() => true,
            "stop" => {
                v.is_string() || (v.as_array()).is_some_and(|a| a.iter().all(Value::is_string))
            }
            "num_ctx" | "top_k" => v.is_u64(),
            "num_predict" | "seed" => v.is_i64(),
            _ => v.is_number(),
        };
        ensure!(right, "{v} isn't a value for {k}");
        extras.settings.insert(k.clone(), v.clone());
    }
    Ok((extras, left))
}

/// The value of a setting that was written as text.
pub fn value(key: &str, text: &str) -> Value {
    let text = text.trim();
    let bare = text.strip_prefix('"').and_then(|t| t.strip_suffix('"'));
    match serde_json::from_str::<Value>(text) {
        Ok(v) if key != "stop" && v.is_number() => v,
        _ => json!(bare.unwrap_or(text)),
    }
}

/// Turns the text of a Modelfile into what `create` takes.
pub fn read_modelfile(text: &str) -> Result<Value> {
    let mut out = json!({});
    let mut settings = Map::new();
    let mut messages = vec![];
    let mut rest = text.trim_start_matches('\u{feff}');
    while !rest.is_empty() {
        let (line, after) = rest.split_once('\n').unwrap_or((rest, ""));
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            rest = after;
            continue;
        }
        let word = line.split(char::is_whitespace).next().unwrap_or_default();
        let command = word.to_uppercase();
        // What comes after the command, over several lines between three quotes.
        let mut args = rest.trim_start()[word.len()..].trim_start_matches([' ', '\t']);
        let mut first = "";
        if matches!(command.as_str(), "PARAMETER" | "MESSAGE") {
            let end = args.find(char::is_whitespace).unwrap_or(args.len());
            (first, args) = args.split_at(end);
            args = args.trim_start_matches([' ', '\t']);
        }
        let given = match args.strip_prefix("\"\"\"") {
            Some(long) => {
                let (inside, after) = long.split_once("\"\"\"").with_context(|| {
                    format!("{command} starts with \"\"\" but never ends with it")
                })?;
                rest = after.split_once('\n').map_or("", |(_, after)| after);
                inside.to_string()
            }
            None => {
                let (line, after) = args.split_once('\n').unwrap_or((args, ""));
                rest = after;
                let line = line.trim();
                let bare = line.strip_prefix('"').and_then(|l| l.strip_suffix('"'));
                bare.unwrap_or(line).to_string()
            }
        };
        match command.as_str() {
            "FROM" => {
                ensure!(
                    out["from"].is_null(),
                    "there are two FROM lines. Crabbo takes one model"
                );
                out["from"] = json!(given);
            }
            "SYSTEM" => out["system"] = json!(given),
            "TEMPLATE" => out["template"] = json!(given),
            "PARAMETER" => {
                let key = first.to_lowercase();
                let v = value(&key, &given);
                match (key.as_str(), settings.get_mut(&key)) {
                    ("stop", Some(Value::Array(all))) => all.push(v),
                    ("stop", _) => drop(settings.insert(key, json!([v]))),
                    _ => drop(settings.insert(key, v)),
                }
            }
            "MESSAGE" => messages.push(json!({"role": first.to_lowercase(), "content": given})),
            "ADAPTER" => bail!("Crabbo can't use adapters (LoRA)"),
            "LICENSE" | "REQUIRES" | "PARSER" | "RENDERER" => {}
            other => bail!("\"{other}\" isn't something a Modelfile can say"),
        }
    }
    ensure!(
        out["from"].as_str().is_some_and(|f| !f.is_empty()),
        "the Modelfile needs a line such as: FROM qwen3.5:4b"
    );
    out["parameters"] = Value::Object(settings);
    out["messages"] = json!(messages);
    Ok(out)
}

/// The other way around.
pub fn write_modelfile(from: &str, extras: &Extras) -> String {
    let mut out = format!("FROM {from}\n");
    for (k, v) in &extras.settings {
        let list = match v {
            Value::Array(a) => a.clone(),
            v => vec![v.clone()],
        };
        list.iter()
            .for_each(|v| out += &format!("PARAMETER {k} {v}\n"));
    }
    if let Some(system) = extras.system.as_ref().filter(|s| !s.is_empty()) {
        out += &format!("SYSTEM \"\"\"{system}\"\"\"\n");
    }
    for m in &extras.messages {
        let text = |k: &str| m[k].as_str().unwrap_or_default();
        out += &format!("MESSAGE {} \"\"\"{}\"\"\"\n", text("role"), text("content"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_writes_modelfiles() {
        let text = "# Mine\r\nfrom qwen3.5:4b\r\nPARAMETER temperature 0.3\nPARAMETER stop \"<a>\"\nPARAMETER stop 7\nPARAMETER num_ctx 8192\nSYSTEM \"\"\"You are a crab.\nBe \"kind\".\"\"\"\n\nMESSAGE user Hi there\nMESSAGE assistant \"\"\"Hello!\"\"\"";
        let v = read_modelfile(text).unwrap();
        assert_eq!(v["from"], "qwen3.5:4b");
        assert_eq!(v["system"], "You are a crab.\nBe \"kind\".");
        let settings = json!({"temperature": 0.3, "stop": ["<a>", "7"], "num_ctx": 8192});
        assert_eq!(v["parameters"], settings);
        assert_eq!(v["messages"][0]["content"], "Hi there");
        let (extras, left) = wishes(&v).unwrap();
        assert!(left.is_empty());
        let again = read_modelfile(&write_modelfile("qwen3.5:4b", &extras)).unwrap();
        assert_eq!(v, again);
        for wrong in ["", "SYSTEM hi", "FROM a\nDANCE", "FROM a\nSYSTEM \"\"\"x"] {
            assert!(read_modelfile(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn says_what_it_leaves_out() {
        let body = json!({"template": "x", "parameters": {"mirostat": 1, "top_k": 4}});
        let (extras, left) = wishes(&body).unwrap();
        assert_eq!((extras.settings.len(), left.len()), (1, 2));
        assert!(wishes(&json!({"parameters": {"temperature": "hot"}})).is_err());
        assert!(wishes(&json!({"adapters": {"a": "b"}})).is_err());
    }

    #[test]
    fn names_models() {
        for (text, want) in [("crab", "crab:latest"), ("local/me/Crab:v2", "me/Crab:v2")] {
            assert_eq!(full_name(text).unwrap(), want);
        }
        for bad in ["", "../x", "a/b/c", "a b", "ollama/x", "a:", "a\\b"] {
            assert!(full_name(bad).is_err(), "{bad}");
        }
    }
}
