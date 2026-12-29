//! `crabbo demo-mcp`: a small MCP server over stdio, for trying the gateway.

use super::*;
use std::io::{BufRead, Write};

pub fn run() -> anyhow::Result<()> {
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let Ok(msg) = serde_json::from_str::<Value>(&line?) else {
            continue;
        };
        if let Some(reply) = answer(&msg) {
            writeln!(out, "{reply}")?;
            out.flush()?;
        }
    }
    Ok(())
}

fn answer(msg: &Value) -> Option<Value> {
    let id = msg.get("id")?;
    let params = &msg["params"];
    let method = msg["method"].as_str()?;
    if let Some(v) = params["_meta"][META_VERSION].as_str()
        && v != MODERN
    {
        return Some(unsupported(id, v));
    }
    let info = json!({"name": "gateway-demo", "version": env!("CARGO_PKG_VERSION")});
    Some(match method {
        "server/discover" => ok(
            id,
            json!({
                "resultType": "complete", "supportedVersions": [MODERN],
                "capabilities": {"tools": {}}, "_meta": {META_SERVER: info},
                "ttlMs": 3600000, "cacheScope": "public"
            }),
        ),
        "initialize" => ok(
            id,
            json!({"protocolVersion": negotiate(params), "capabilities": {"tools": {}}, "serverInfo": info}),
        ),
        "ping" => ok(id, json!({})),
        "tools/list" => ok(
            id,
            json!({
                "resultType": "complete", "ttlMs": 3600000, "cacheScope": "public",
                "tools": [
                    {
                        "name": "add", "description": "Add two numbers.",
                        "inputSchema": {"type": "object", "required": ["a", "b"],
                            "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}
                    },
                    {
                        "name": "system_info",
                        "description": "Operating system, CPU type and CPU thread count of this PC.",
                        "inputSchema": {"type": "object", "additionalProperties": false}
                    }
                ]
            }),
        ),
        "tools/call" => {
            let args = &params["arguments"];
            let (text, failed) = match params["name"].as_str() {
                Some("add") => match (args["a"].as_f64(), args["b"].as_f64()) {
                    (Some(a), Some(b)) => ((a + b).to_string(), false),
                    _ => ("a and b must be numbers".into(), true),
                },
                Some("system_info") => (
                    format!(
                        "OS: {}, CPU: {}, threads: {}",
                        std::env::consts::OS,
                        std::env::consts::ARCH,
                        std::thread::available_parallelism().map_or(0, |n| n.get())
                    ),
                    false,
                ),
                _ => return Some(err(id, -32602, "Unknown tool")),
            };
            ok(
                id,
                json!({"resultType": "complete", "isError": failed,
                    "content": [{"type": "text", "text": text}]}),
            )
        }
        _ => err(id, -32601, "Method not found"),
    })
}
