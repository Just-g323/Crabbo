//! MCP side. `client` talks to the user's MCP servers, `server` presents all of
//! their tools as one MCP server, `demo` is a tiny server to try things with.
//!
//! MCP changed shape in revision 2026-07-28: older versions open with an
//! `initialize` handshake, newer ones describe themselves on every request.
//! Both ends here speak both.

pub mod client;
pub mod demo;
pub mod server;
pub mod wire;

use serde_json::{Value, json};

pub const MODERN: &str = "2026-07-28";
/// Handshake-based versions, newest first.
pub const LEGACY: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

pub const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
pub const META_CLIENT: &str = "io.modelcontextprotocol/clientInfo";
pub const META_CAPS: &str = "io.modelcontextprotocol/clientCapabilities";
pub const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";
pub const META_PREFIX: &str = "io.modelcontextprotocol/";

pub const HEADER_MISMATCH: i64 = -32020;
pub const UNSUPPORTED_VERSION: i64 = -32022;

pub fn identity() -> Value {
    json!({"name": "crabbo", "version": env!("CARGO_PKG_VERSION")})
}

pub fn ok(id: &Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

pub fn err(id: &Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

pub fn unsupported(id: &Value, requested: &str) -> Value {
    let mut supported = vec![MODERN];
    supported.extend(LEGACY);
    json!({"jsonrpc": "2.0", "id": id, "error": {
        "code": UNSUPPORTED_VERSION, "message": "Unsupported protocol version",
        "data": {"supported": supported, "requested": requested}
    }})
}

/// The version to answer an `initialize` with.
pub fn negotiate(params: &Value) -> &'static str {
    let asked = params["protocolVersion"].as_str().unwrap_or_default();
    LEGACY
        .into_iter()
        .find(|v| *v == asked)
        .unwrap_or(LEGACY[0])
}
