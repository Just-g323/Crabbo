//! Keeps other websites, and strangers on the network, out of the gateway.
//!
//! A local server is reachable from any web page open in the browser, so
//! requests must name this machine as their host and must not come from a
//! foreign origin.

use crate::App;
use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::sync::Arc;

fn is_local(authority: &str) -> bool {
    let host = match authority.rsplit_once(':') {
        Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => authority,
    };
    // The last is what programs in Docker call this PC.
    matches!(
        host,
        "localhost" | "127.0.0.1" | "[::1]" | "host.docker.internal"
    )
}

pub async fn check_origin(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    req: Request<Body>,
    next: Next,
) -> Response {
    let get = |name| {
        headers
            .get(name)
            .and_then(|v: &HeaderValue| v.to_str().ok())
    };
    let host = get(header::HOST).unwrap_or_default();
    // Beyond this PC a key is mandatory (see Config::check), which does this job.
    if app.listen.lock().unwrap().ip().is_loopback() && !is_local(host) {
        return refuse("this address is only for programs on this PC");
    }

    let mut allowed = None;
    if headers.contains_key(header::ORIGIN) {
        let origin = get(header::ORIGIN).unwrap_or("null");
        let own = origin.strip_prefix("http://") == Some(host);
        let listed = app.cfg.server.allowed_origins.iter().any(|o| o == origin);
        if !own && !listed {
            return refuse("this web page is not in allowed_origins");
        }
        allowed = HeaderValue::from_str(origin).ok();
    }

    let preflight = req.method() == Method::OPTIONS;
    let mut res = if preflight && allowed.is_some() {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    if let Some(origin) = allowed {
        let h = res.headers_mut();
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        h.insert(header::VARY, HeaderValue::from_static("Origin"));
        if preflight {
            h.insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, DELETE"),
            );
            h.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static(
                    "authorization, content-type, accept, mcp-protocol-version, mcp-method, mcp-name",
                ),
            );
        }
    }
    res
}

fn refuse(why: &str) -> Response {
    crate::models::error(StatusCode::FORBIDDEN, why)
}

pub async fn require_key(State(app): State<Arc<App>>, req: Request<Body>, next: Next) -> Response {
    if let Some(key) = &app.key {
        let given = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .unwrap_or_default();
        if !same(given.as_bytes(), key.as_bytes()) {
            return crate::models::error(StatusCode::UNAUTHORIZED, "wrong or missing gateway key");
        }
    }
    next.run(req).await
}

/// Compares without revealing, through timing, how much of a guess was right.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    #[test]
    fn knows_local_hosts() {
        for h in ["localhost:8787", "127.0.0.1", "[::1]:8787", "[::1]"] {
            assert!(super::is_local(h), "{h}");
        }
        for h in [
            "evil.com:8787",
            "localhost.evil.com",
            "127.0.0.1.evil.com",
            "",
        ] {
            assert!(!super::is_local(h), "{h}");
        }
    }
}
