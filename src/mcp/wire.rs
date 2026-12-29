//! Wire details: header encoding, mirrored parameters, SSE parsing, and
//! starting child processes so that none are left behind.

use anyhow::{Context, Result, bail};
use base64::{Engine, prelude::BASE64_STANDARD};
use serde_json::Value;
use std::path::PathBuf;

/// Encodes a value for `Mcp-Name` and `Mcp-Param-*` headers.
pub fn encode_header(v: &str) -> String {
    let plain = v.bytes().all(|b| (0x20..0x7f).contains(&b) || b == b'\t')
        && v.trim() == v
        && !(v.starts_with("=?base64?") && v.ends_with("?="));
    if plain {
        v.to_string()
    } else {
        format!("=?base64?{}?=", BASE64_STANDARD.encode(v))
    }
}

pub fn decode_header(v: &str) -> Option<String> {
    match v
        .strip_prefix("=?base64?")
        .and_then(|r| r.strip_suffix("?="))
    {
        Some(b) => String::from_utf8(BASE64_STANDARD.decode(b).ok()?).ok(),
        None => Some(v.to_string()),
    }
}

const MIRROR: &str = "x-mcp-header";

/// Finds parameters a tool wants copied into HTTP headers, as (path, header).
/// An invalid annotation makes the whole tool unusable, per the MCP spec.
pub fn mirrored_params(schema: &Value) -> Result<Vec<(Vec<String>, String)>> {
    fn count(v: &Value) -> usize {
        match v {
            Value::Object(m) => {
                usize::from(m.get(MIRROR).is_some_and(Value::is_string))
                    + m.values().map(count).sum::<usize>()
            }
            Value::Array(a) => a.iter().map(count).sum(),
            _ => 0,
        }
    }
    fn walk(v: &Value, path: &mut Vec<String>, out: &mut Vec<(Vec<String>, String)>) -> Result<()> {
        let Some(props) = v["properties"].as_object() else {
            return Ok(());
        };
        for (key, prop) in props {
            path.push(key.clone());
            if let Some(name) = prop.get(MIRROR) {
                let name = name.as_str().unwrap_or_default();
                let token = !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b));
                let kind = prop["type"].as_str().unwrap_or_default();
                if !token || !matches!(kind, "string" | "integer" | "boolean") {
                    bail!("bad {MIRROR} on \"{key}\"");
                }
                if out.iter().any(|(_, n)| n.eq_ignore_ascii_case(name)) {
                    bail!("{MIRROR} \"{name}\" is used twice");
                }
                out.push((path.clone(), name.to_string()));
            }
            walk(prop, path, out)?;
            path.pop();
        }
        Ok(())
    }
    let mut out = vec![];
    walk(schema, &mut vec![], &mut out)?;
    if out.len() != count(schema) {
        bail!("{MIRROR} is used somewhere it isn't allowed");
    }
    Ok(out)
}

/// Removes the annotations: the gateway adds those headers itself.
pub fn strip_mirrors(v: &mut Value) {
    match v {
        Value::Object(m) => {
            if m.get(MIRROR).is_some_and(Value::is_string) {
                m.shift_remove(MIRROR);
            }
            m.values_mut().for_each(strip_mirrors);
        }
        Value::Array(a) => a.iter_mut().for_each(strip_mirrors),
        _ => {}
    }
}

pub fn param_headers(schema: &Value, args: &Value) -> Vec<(String, String)> {
    let mirrors = mirrored_params(schema).unwrap_or_default();
    mirrors
        .into_iter()
        .filter_map(|(path, name)| {
            let v = path.iter().try_fold(args, |v, k| v.get(k))?;
            let text = match v {
                Value::String(s) => s.clone(),
                Value::Bool(_) | Value::Number(_) => v.to_string(),
                _ => return None,
            };
            Some((format!("Mcp-Param-{name}"), encode_header(&text)))
        })
        .collect()
}

/// Collects `data:` payloads from a server-sent event stream.
#[derive(Default)]
pub struct Sse {
    buf: Vec<u8>,
    data: String,
}

impl Sse {
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(chunk);
        let mut events = vec![];
        while let Some(end) = self.buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if !self.data.is_empty() {
                    events.push(std::mem::take(&mut self.data));
                }
            } else if let Some(d) = line.strip_prefix("data:") {
                if !self.data.is_empty() {
                    self.data.push('\n');
                }
                self.data.push_str(d.strip_prefix(' ').unwrap_or(d));
            }
        }
        events
    }
}

/// Finds a program the way a Windows terminal does, so "npx" finds "npx.cmd".
pub fn find_program(name: &str) -> Result<PathBuf> {
    if name == "@self" {
        return Ok(std::env::current_exe()?);
    }
    let given = PathBuf::from(name);
    let endings: &[&str] = if cfg!(windows) && given.extension().is_none() {
        &[".exe", ".cmd", ".bat"]
    } else {
        &[""]
    };
    let dirs: Vec<PathBuf> = if given.components().count() > 1 {
        vec![PathBuf::new()]
    } else {
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).collect()
    };
    dirs.iter()
        .flat_map(|d| endings.iter().map(move |e| d.join(format!("{name}{e}"))))
        .find(|p| p.is_file())
        .with_context(|| format!("can't find the program \"{name}\""))
}

/// Ties a child and everything it starts to the gateway. Windows ends them all
/// when this is dropped, even if the gateway itself is killed.
#[cfg(windows)]
pub struct Leash(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
// A job handle may be used and closed from any thread.
unsafe impl Send for Leash {}
#[cfg(windows)]
unsafe impl Sync for Leash {}

#[cfg(windows)]
impl Leash {
    pub fn new(child: &tokio::process::Child) -> Result<Self> {
        use windows_sys::Win32::System::JobObjects::*;
        let process = child.raw_handle().context("the program already exited")?;
        // SAFETY: plain Win32 calls with valid handles and a correctly sized struct.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                bail!("can't create a job object");
            }
            let leash = Self(job);
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let set = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                size_of_val(&info) as u32,
            );
            if set == 0 || AssignProcessToJobObject(job, process as _) == 0 {
                bail!("can't attach the program to a job object");
            }
            Ok(leash)
        }
    }
}

#[cfg(windows)]
impl Drop for Leash {
    fn drop(&mut self) {
        // SAFETY: the handle is owned by this value and closed once.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

#[cfg(not(windows))]
pub struct Leash;

#[cfg(not(windows))]
impl Leash {
    pub fn new(_: &tokio::process::Child) -> Result<Self> {
        Ok(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn header_values_match_the_spec_examples() {
        for (raw, encoded) in [
            ("us-west1", "us-west1"),
            (" padded ", "=?base64?IHBhZGRlZCA=?="),
            ("line1\nline2", "=?base64?bGluZTEKbGluZTI=?="),
            ("=?base64?literal?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="),
        ] {
            assert_eq!(encode_header(raw), encoded);
            assert_eq!(decode_header(encoded).unwrap(), raw);
        }
    }

    #[test]
    fn mirrors_parameters() {
        let schema = json!({"type": "object", "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "deep": {"type": "object", "properties": {"n": {"type": "integer", "x-mcp-header": "N"}}}
        }});
        let got = param_headers(&schema, &json!({"region": "eu", "deep": {"n": 5}}));
        assert_eq!(
            got,
            [
                ("Mcp-Param-Region".to_string(), "eu".to_string()),
                ("Mcp-Param-N".to_string(), "5".to_string())
            ]
        );
        assert!(param_headers(&schema, &json!({"region": null})).is_empty());

        let mut clean = schema.clone();
        strip_mirrors(&mut clean);
        assert!(!clean.to_string().contains("x-mcp-header"));

        let misplaced = json!({"properties": {"a": {"type": "array",
            "items": {"type": "string", "x-mcp-header": "A"}}}});
        assert!(mirrored_params(&misplaced).is_err());
    }

    #[test]
    fn parses_events_split_across_chunks() {
        let mut sse = Sse::default();
        assert!(
            sse.feed(b": hi\r\nevent: message\r\ndata: {\"a\"")
                .is_empty()
        );
        assert_eq!(
            sse.feed(b":1}\r\n\r\ndata: x\ndata: y\n\n"),
            ["{\"a\":1}", "x\ny"]
        );
    }
}
