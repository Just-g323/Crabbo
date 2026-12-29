//! Request log: the latest entries in memory, plus an optional JSONL file.
//! Only metadata is kept. Prompts, replies and tool arguments are never logged.

use serde::Serialize;
use std::{
    collections::VecDeque,
    fs::File,
    io::Write,
    path::Path,
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const KEEP: usize = 500;

#[derive(Debug, Clone, Serialize, Default)]
pub struct Entry {
    pub id: u64,
    pub time_ms: u64,
    /// "model" or "mcp".
    pub kind: &'static str,
    /// What the client asked for: a model name, or an MCP tool.
    pub asked: String,
    /// Where it went.
    pub target: String,
    pub ok: bool,
    pub status: u16,
    pub duration_ms: u64,
    pub first_byte_ms: Option<u64>,
    pub tokens_in: Option<u64>,
    pub tokens_out: Option<u64>,
    pub note: Option<String>,
}

#[derive(Default, Serialize, Clone)]
pub struct Totals {
    pub requests: u64,
    pub failed: u64,
    pub tokens_in: u64,
    pub tokens_out: u64,
}

#[derive(Default)]
struct Inner {
    entries: VecDeque<Entry>,
    totals: Totals,
    file: Option<File>,
}

#[derive(Default)]
pub struct Logs(Mutex<Inner>);

impl Logs {
    pub fn new(path: Option<&Path>) -> anyhow::Result<Self> {
        let file = match path {
            Some(p) => {
                if let Some(dir) = p.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                Some(File::options().create(true).append(true).open(p)?)
            }
            None => None,
        };
        Ok(Self(Mutex::new(Inner {
            file,
            ..Default::default()
        })))
    }

    pub fn push(&self, mut e: Entry) {
        let mut inner = self.0.lock().unwrap();
        inner.totals.requests += 1;
        inner.totals.failed += u64::from(!e.ok);
        inner.totals.tokens_in += e.tokens_in.unwrap_or(0);
        inner.totals.tokens_out += e.tokens_out.unwrap_or(0);
        e.id = inner.totals.requests;
        if let (Some(f), Ok(line)) = (&mut inner.file, serde_json::to_string(&e)) {
            let _ = writeln!(f, "{line}");
        }
        inner.entries.push_front(e);
        inner.entries.truncate(KEEP);
    }

    pub fn recent(&self, limit: usize) -> (Totals, Vec<Entry>) {
        let inner = self.0.lock().unwrap();
        (
            inner.totals.clone(),
            inner.entries.iter().take(limit).cloned().collect(),
        )
    }
}

/// Measures one request.
pub struct Timer {
    start: Instant,
    pub entry: Entry,
}

impl Timer {
    pub fn new(kind: &'static str, asked: &str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        Self {
            start: Instant::now(),
            entry: Entry {
                kind,
                asked: asked.chars().take(200).collect(),
                time_ms: now.map(|d| d.as_millis() as u64).unwrap_or(0),
                ..Default::default()
            },
        }
    }

    pub fn first_byte(&mut self) {
        if self.entry.first_byte_ms.is_none() {
            self.entry.first_byte_ms = Some(self.elapsed());
        }
    }

    pub fn finish(&mut self) -> Entry {
        self.entry.duration_ms = self.elapsed();
        self.entry.clone()
    }

    fn elapsed(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}
