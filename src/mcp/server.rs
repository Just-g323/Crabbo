//! The gateway's own MCP endpoint: every upstream tool, as `server__tool`.

use super::{
    client::{Fail, Upstream},
    wire::{decode_header, strip_mirrors},
    *,
};
use crate::{App, logs::Timer};
use axum::{
    Json,
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use futures_util::future::join_all;
use std::{sync::Arc, time::Duration};

/// How long tools/list waits for servers that are still starting.
const LIST_WAIT: Duration = Duration::from_secs(20);

fn reply(status: StatusCode, body: Value) -> Response {
    (status, Json(body)).into_response()
}

/// POST /mcp
pub async fn handle(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    let bad = StatusCode::BAD_REQUEST;
    let Ok(msg) = serde_json::from_slice::<Value>(&body) else {
        return reply(bad, err(&Value::Null, -32700, "Parse error"));
    };
    let Some(method) = msg["method"].as_str() else {
        return reply(
            bad,
            err(&Value::Null, -32600, "Expected one JSON-RPC request"),
        );
    };
    let id = match msg.get("id") {
        None => return StatusCode::ACCEPTED.into_response(),
        Some(id) if id.is_string() || id.is_i64() || id.is_u64() => id,
        Some(_) => return reply(bad, err(&Value::Null, -32600, "Invalid id")),
    };
    let params = &msg["params"];
    let modern = match check_version(&headers, id, method, params) {
        Ok(modern) => modern,
        Err(body) => return reply(bad, body),
    };

    let result = match (method, modern) {
        ("initialize", false) => json!({
            "protocolVersion": negotiate(params),
            "capabilities": {"tools": {}},
            "serverInfo": identity(),
        }),
        ("ping", false) => json!({}),
        ("server/discover", true) => json!({
            "supportedVersions": [MODERN],
            "capabilities": {"tools": {}},
            "_meta": {META_SERVER: identity()},
            "ttlMs": 60000, "cacheScope": "private",
        }),
        ("tools/list", _) => {
            let mut r = json!({"tools": all_tools(&app).await});
            if modern {
                r["ttlMs"] = json!(30000);
                r["cacheScope"] = json!("private");
            }
            r
        }
        ("tools/call", _) => match call(&app, params, modern).await {
            Ok(r) => r,
            Err(e) => {
                let mut body = err(id, 0, "");
                body["error"] = e;
                return reply(StatusCode::OK, body);
            }
        },
        _ => {
            // Older clients expect protocol errors inside a normal answer.
            let status = if modern {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::OK
            };
            return reply(status, err(id, -32601, "Method not found"));
        }
    };
    let mut result = result;
    if let Some(r) = result.as_object_mut() {
        if modern {
            r.entry("resultType").or_insert(json!("complete"));
        } else {
            r.shift_remove("resultType");
        }
    }
    reply(StatusCode::OK, ok(id, result))
}

/// Works out which generation of MCP a request uses: `Ok(true)` for modern.
fn check_version(
    headers: &HeaderMap,
    id: &Value,
    method: &str,
    params: &Value,
) -> Result<bool, Value> {
    let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let in_header = header("mcp-protocol-version");
    let Some(version) = params["_meta"][META_VERSION].as_str() else {
        return match in_header {
            _ if method == "initialize" => Ok(false),
            None => Ok(false),
            Some(v) if LEGACY.contains(&v) => Ok(false),
            Some(MODERN) => Err(err(
                id,
                -32602,
                format!("params._meta needs {META_VERSION}"),
            )),
            Some(v) => Err(unsupported(id, v)),
        };
    };
    let mismatch = |what: &str| {
        let text = format!("Header mismatch: {what} is missing or differs from the body");
        Err(err(id, HEADER_MISMATCH, text))
    };
    if in_header != Some(version) {
        return mismatch("MCP-Protocol-Version");
    }
    if version != MODERN {
        return Err(unsupported(id, version));
    }
    if header("mcp-method") != Some(method) {
        return mismatch("Mcp-Method");
    }
    if method == "tools/call"
        && header("mcp-name").and_then(decode_header).as_deref() != params["name"].as_str()
    {
        return mismatch("Mcp-Name");
    }
    Ok(true)
}

async fn all_tools(app: &App) -> Vec<Value> {
    let active = app.mcp.values().filter(|u| u.cfg.enabled);
    join_all(active.map(|u| async move {
        let _ = tokio::time::timeout(LIST_WAIT, u.refresh()).await;
        let offered: Vec<Value> = u.view().tools.iter().map(|t| public_tool(u, t)).collect();
        offered
    }))
    .await
    .concat()
}

fn public_tool(u: &Upstream, tool: &Value) -> Value {
    let mut t = tool.clone();
    let name = t["name"].as_str().unwrap_or_default();
    t["name"] = json!(format!("{}__{name}", u.name));
    strip_mirrors(&mut t["inputSchema"]);
    t
}

/// Runs a tool. `Err` holds a JSON-RPC error object.
async fn call(app: &App, params: &Value, modern: bool) -> Result<Value, Value> {
    let full = params["name"].as_str().unwrap_or_default();
    let found = full
        .split_once("__")
        .and_then(|(server, tool)| Some((app.mcp.get(server)?, tool)))
        .filter(|(u, _)| u.cfg.enabled);
    let Some((upstream, tool)) = found else {
        return Err(json!({"code": -32602, "message": format!("Unknown tool: {full}")}));
    };

    let mut inner = params.clone();
    inner["name"] = json!(tool);
    if inner["arguments"].is_null() {
        inner["arguments"] = json!({});
    }

    // Logs even if the client hangs up before the answer.
    let mut entry = LogOnDrop {
        app,
        timer: Timer::new("mcp", full),
    };
    entry.timer.entry.target = upstream.name.clone();
    entry.timer.entry.note = Some("client disconnected".into());

    let outcome = upstream.call(inner).await;
    let e = &mut entry.timer.entry;
    e.status = 200;
    e.note = None;
    match outcome {
        Ok(r) if !modern && r["resultType"] == "input_required" => {
            e.note = Some("needs input the client can't give".into());
            Ok(failure(
                "This tool needs to ask you something, which needs a newer MCP client.",
            ))
        }
        Ok(r) => {
            e.ok = r["isError"] != true;
            if !e.ok {
                e.note = Some("the tool reported an error".into());
            }
            Ok(r)
        }
        Err(Fail::Rpc(error)) => {
            e.note = error["message"]
                .as_str()
                .map(|m| m.chars().take(200).collect());
            Err(error)
        }
        // Shown to the model as a failed tool, so it can react.
        Err(f) => {
            e.status = 502;
            e.note = Some(f.text());
            Ok(failure(&format!("{}: {}", upstream.name, f.text())))
        }
    }
}

fn failure(text: &str) -> Value {
    json!({"isError": true, "content": [{"type": "text", "text": text}]})
}

struct LogOnDrop<'a> {
    app: &'a App,
    timer: Timer,
}

impl Drop for LogOnDrop<'_> {
    fn drop(&mut self) {
        self.app.logs.push(self.timer.finish());
    }
}
