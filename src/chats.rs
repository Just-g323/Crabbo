//! Chats from the dashboard, kept as one small file each.

use crate::{App, models::error};
use anyhow::{Context, Result, bail};
use axum::{
    Json,
    extract::{Path as UrlPath, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

pub struct Chats(pub Option<PathBuf>);

impl Chats {
    fn dir(&self) -> Result<&Path> {
        let dir = self.0.as_deref();
        dir.context("saving chats is turned off (chats_dir in gateway.toml)")
    }

    fn file(&self, id: &str) -> Result<PathBuf> {
        let safe = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
        if !(8..=40).contains(&id.len()) || !id.chars().all(safe) {
            bail!("that isn't the number of a chat");
        }
        Ok(self.dir()?.join(format!("{id}.json")))
    }

    fn read(path: &Path) -> Result<Value> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    /// All of them without their messages, the latest first.
    fn list(&self) -> Vec<Value> {
        let Some(dir) = &self.0 else { return vec![] };
        let files = std::fs::read_dir(dir).into_iter().flatten().flatten();
        let mut all: Vec<Value> = files
            .filter_map(|f| {
                let path = f.path();
                let id = path.file_stem()?.to_str()?.to_string();
                self.file(&id).ok().filter(|p| *p == path)?;
                let c = Self::read(&path).ok()?;
                Some(json!({"id": id, "title": c["title"], "model": c["model"], "updated": c["updated"]}))
            })
            .collect();
        all.sort_by_key(|c| std::cmp::Reverse(c["updated"].as_u64()));
        all
    }

    fn save(&self, id: &str, chat: &Value) -> Result<()> {
        let path = self.file(id)?;
        let list = chat["messages"].as_array().filter(|m| !m.is_empty());
        let messages: Vec<Value> = list
            .context("a chat needs messages")?
            .iter()
            .map(|m| {
                let mut kept = json!({"role": m["role"], "content": m["content"]});
                // The user's files that an answer comes from.
                if m["sources"].is_array() {
                    kept["sources"] = m["sources"].clone();
                }
                kept
            })
            .collect();
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
        let all = json!({"title": chat["title"], "model": chat["model"], "updated": now, "messages": messages});
        std::fs::create_dir_all(self.dir()?)?;
        // Writing it elsewhere first keeps the old one whole if the PC stops now.
        let part = path.with_extension("part");
        std::fs::write(&part, serde_json::to_vec(&all)?).context("can't save the chat")?;
        std::fs::rename(&part, &path).context("can't save the chat")
    }
}

type Reply = Result<Json<Value>, Response>;

fn bad(e: anyhow::Error) -> Response {
    error(StatusCode::BAD_REQUEST, format!("{e:#}")).into_response()
}

pub async fn list(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"on": app.chats.0.is_some(), "chats": app.chats.list()}))
}

pub async fn get(State(app): State<Arc<App>>, UrlPath(id): UrlPath<String>) -> Reply {
    let path = app.chats.file(&id).map_err(bad)?;
    let chat = Chats::read(&path);
    chat.map(Json)
        .map_err(|_| error(StatusCode::NOT_FOUND, "that chat is gone").into_response())
}

pub async fn save(
    State(app): State<Arc<App>>,
    UrlPath(id): UrlPath<String>,
    Json(chat): Json<Value>,
) -> Reply {
    app.chats.save(&id, &chat).map_err(bad)?;
    Ok(Json(json!({"ok": true})))
}

pub async fn remove(State(app): State<Arc<App>>, UrlPath(id): UrlPath<String>) -> Reply {
    let path = app.chats.file(&id).map_err(bad)?;
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(bad(e.into())),
        _ => Ok(Json(json!({"ok": true}))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_chats() {
        let dir = std::env::temp_dir().join(format!("gateway-chats-{}", std::process::id()));
        let chats = Chats(Some(dir.clone()));
        let chat = json!({"title": "Hi", "model": "m", "messages": [{"role": "user", "content": "Hi", "x": 1}]});
        for id in ["../../etc", "a", "ABCDEFGHIJ", "abcdefgh.json"] {
            assert!(chats.save(id, &chat).is_err(), "{id}");
        }
        assert!(chats.list().is_empty());
        chats.save("abcdefgh1", &chat).unwrap();
        chats.save("abcdefgh1", &chat).unwrap();
        assert_eq!(chats.list().len(), 1);
        assert_eq!(chats.list()[0]["title"], "Hi");
        let got = Chats::read(&chats.file("abcdefgh1").unwrap()).unwrap();
        assert_eq!(got["messages"], json!([{"role": "user", "content": "Hi"}]));
        assert!(Chats(None).save("abcdefgh1", &chat).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
