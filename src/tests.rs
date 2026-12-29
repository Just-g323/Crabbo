//! Whole-gateway tests against pretend providers and MCP servers.

use crate::{App, config::Config, logs::Logs, mcp::*, router};
use axum::{
    Json, Router,
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{net::SocketAddr, sync::Arc};

async fn start(router: Router) -> SocketAddr {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, router).await });
    addr
}

async fn gateway(config: &str) -> (String, Arc<App>) {
    let app = App::new(
        Config::parse(config).unwrap(),
        Logs::default(),
        "no-such-folder".as_ref(),
    )
    .unwrap();
    let addr = start(router(app.clone())).await;
    (format!("http://{addr}"), app)
}

async fn provider() -> SocketAddr {
    let chat = |Json(b): Json<Value>| async move {
        if b["model"] == "broken" {
            return (StatusCode::SERVICE_UNAVAILABLE, "down").into_response();
        }
        if b["stream"] == true {
            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
            return ([("content-type", "text/event-stream")], sse).into_response();
        }
        Json(json!({"model": b["model"], "usage": {"prompt_tokens": 5, "completion_tokens": 7}}))
            .into_response()
    };
    start(
        Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({"data": [{"id": "org/good"}]})) }),
            )
            .route("/v1/chat/completions", post(chat)),
    )
    .await
}

async fn ask(base: &str, body: Value) -> reqwest::Response {
    let url = format!("{base}/v1/chat/completions");
    reqwest::Client::new()
        .post(url)
        .json(&body)
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn routes_models_and_falls_back() {
    let p = provider().await;
    let (base, app) = gateway(&format!(
        r#"
        [providers.good]
        base_url = "http://{p}/v1"
        [providers.dead]
        base_url = "http://127.0.0.1:9/v1"
        [aliases]
        chat = ["dead/x", "good/broken", "good/org/good"]
        "#
    ))
    .await;

    let list: Value = reqwest::get(format!("{base}/v1/models"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<_> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["chat", "good/org/good"]);

    for name in ["chat", "good/org/good", "org/good"] {
        let r = ask(&base, json!({"model": name})).await;
        assert_eq!(r.headers()["x-gateway-target"], "good/org/good");
        assert_eq!(
            r.json::<Value>().await.unwrap()["model"],
            "org/good",
            "{name}"
        );
    }
    assert_eq!(ask(&base, json!({"model": "nope"})).await.status(), 404);
    assert_eq!(ask(&base, json!({"model": "dead/x"})).await.status(), 502);

    let text = ask(&base, json!({"model": "org/good", "stream": true}))
        .await
        .text()
        .await
        .unwrap();
    assert!(text.ends_with("data: [DONE]\n\n"));

    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let (totals, log) = app.logs.recent(10);
    assert_eq!((totals.requests, totals.failed), (6, 2));
    assert_eq!((log[0].tokens_in, log[0].tokens_out), (Some(2), Some(1)));
    assert!(log[5].note.as_deref().unwrap().contains("fell back"));
}

async fn ollama(base: &str, path: &str, body: Value) -> (u16, String) {
    let r = reqwest::Client::new().post(format!("{base}/api/{path}"));
    let r = r.json(&body).send().await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

#[tokio::test]
async fn speaks_ollamas_language() {
    let p = provider().await;
    let (base, app) = gateway(&format!(
        "[providers.good]\nbase_url = \"http://{p}/v1\"\n[aliases]\nfast = \"good/org/good\""
    ))
    .await;
    let get = async |path: &str| reqwest::get(format!("{base}{path}")).await.unwrap();
    assert_eq!(get("/").await.text().await.unwrap(), "Ollama is running");
    let v: Value = get("/api/version").await.json().await.unwrap();
    assert!(v["version"].is_string());
    let v: Value = get("/api/tags").await.json().await.unwrap();
    assert_eq!(v["models"][0]["name"], "fast:latest");
    assert_eq!(v["models"][1]["model"], "good/org/good");
    let v: Value = get("/api/ps").await.json().await.unwrap();
    assert_eq!(v, json!({"models": []}));

    let user = json!([{"role": "user", "content": "hi"}]);
    // The pretend provider never says why it stopped, which counts as broken.
    let (status, text) = ollama(
        &base,
        "chat",
        json!({"model": "fast:latest", "messages": user}),
    )
    .await;
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!((status, lines.len()), (200, 2));
    assert_eq!(lines[0]["message"]["content"], "hi");
    assert!(lines[1]["error"].is_string());

    let (status, text) = ollama(&base, "chat", json!({"model": "nope", "messages": user})).await;
    // Apps look for the first words. What to do comes after them.
    assert_eq!(status, 404);
    assert!(text.starts_with("{\"error\":\"model 'nope' not found. "));
    let (status, text) = ollama(
        &base,
        "chat",
        json!({"model": "good/broken", "messages": user}),
    )
    .await;
    assert_eq!((status, text.as_str()), (503, "{\"error\":\"down\"}"));
    let (status, text) = ollama(&base, "generate", json!({"model": "fast"})).await;
    assert!(
        status == 200 && text.contains("\"done_reason\":\"load\""),
        "{text}"
    );
    assert_eq!(ollama(&base, "generate", json!({})).await.0, 400);
    assert_eq!(ollama(&base, "show", json!({"model": "nope"})).await.0, 404);
    assert_eq!(
        ollama(&base, "show", json!({"model": "", "name": "fast"}))
            .await
            .0,
        200
    );
    assert_eq!(
        ollama(&base, "pull", json!({"model": "llama3"})).await.0,
        400
    );
    assert_eq!(ollama(&base, "copy", json!({})).await.0, 400);
    assert_eq!(ollama(&base, "push", json!({})).await.0, 501);
    let make = json!({"model": "crab", "from": "nope"});
    assert_eq!(ollama(&base, "create", make).await.0, 404);
    assert_eq!(app.logs.recent(9).0.requests, 2);
}

#[tokio::test]
async fn moves_to_another_address() {
    let (base, app) = gateway("").await;
    let file = std::env::temp_dir().join(format!("gateway-move-{}.toml", std::process::id()));
    std::fs::write(&file, "# mine\n[server]\nlog_file = \"\"\n").unwrap();
    let (moves, mut moved) = tokio::sync::mpsc::channel(1);
    app.moving.set((file.clone(), moves)).unwrap();
    let free = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let to = free.local_addr().unwrap().to_string();
    let go = |to: String| {
        let base = base.clone();
        async move { ollama(&base, "address", json!({"address": to})).await }
    };
    for (bad, why) in [
        (to.clone(), "in use"),
        ("0.0.0.0:9000".into(), "api_key_env"),
        ("somewhere".into(), "host:port"),
        ("127.0.0.1:0".into(), "host:port"),
    ] {
        let (status, text) = go(bad).await;
        assert!(status == 400 && text.contains(why), "{text}");
    }
    let before = std::fs::read_to_string(&file).unwrap();
    assert!(
        !before.contains("listen"),
        "a refused move must not be saved"
    );
    drop(free);
    assert_eq!(go(to.replace("127.0.0.1", "http://localhost")).await.0, 200);
    let listener = moved.recv().await.unwrap();
    assert_eq!(listener.local_addr().unwrap().to_string(), to);
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.contains(&format!("listen = \"{to}\"")) && text.contains("# mine"));
    std::fs::remove_file(file).unwrap();
}

#[tokio::test]
async fn keeps_other_websites_out() {
    let (base, _) = gateway("[server]\nallowed_origins = [\"http://ok.test\"]").await;
    let send = |k: &'static str, v: String| {
        let req = reqwest::Client::new()
            .get(format!("{base}/v1/models"))
            .header(k, v);
        async move { req.send().await.unwrap().status().as_u16() }
    };
    assert_eq!(send("origin", "https://evil.example".into()).await, 403);
    assert_eq!(send("origin", "null".into()).await, 403);
    assert_eq!(send("host", "evil.example:8787".into()).await, 403);
    assert_eq!(send("origin", "http://ok.test".into()).await, 200);
    assert_eq!(send("origin", base.clone()).await, 200);
}

#[tokio::test]
async fn asks_for_the_key_when_one_is_set() {
    // PATH is simply a variable that is always set.
    let (base, app) = gateway("[server]\napi_key_env = \"PATH\"").await;
    let url = format!("{base}/v1/models");
    assert_eq!(reqwest::get(&url).await.unwrap().status(), 401);
    let key = app.key.clone().unwrap();
    let r = reqwest::Client::new()
        .get(&url)
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
}

/// An older server: needs initialize, uses a session, answers with SSE.
async fn old_mcp(headers: HeaderMap, Json(m): Json<Value>) -> axum::response::Response {
    let id = &m["id"];
    let method = m["method"].as_str().unwrap();
    if method == "initialize" {
        let r = json!({"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "old", "version": "1"}});
        return ([("mcp-session-id", "s1")], Json(ok(id, r))).into_response();
    }
    if headers.get("mcp-session-id").is_none() {
        return (StatusCode::BAD_REQUEST, "no session").into_response();
    }
    assert_eq!(headers["mcp-protocol-version"], "2025-06-18");
    if id.is_null() {
        return StatusCode::ACCEPTED.into_response();
    }
    let r = match method {
        "tools/list" => json!({"tools": [
            {"name": "say", "inputSchema": {"type": "object"}},
            {"name": "hidden", "inputSchema": {"type": "object"}}]}),
        _ => {
            assert!(
                m["params"].get("_meta").is_none(),
                "old servers get no modern metadata"
            );
            json!({"content": [{"type": "text", "text": m["params"]["arguments"]["x"]}]})
        }
    };
    let note = json!({"jsonrpc": "2.0", "method": "notifications/message", "params": {}});
    let body = format!("data: {note}\n\ndata: {}\n\n", ok(id, r));
    ([("content-type", "text/event-stream")], body).into_response()
}

/// A 2026-07-28 server that mirrors a parameter into a header.
async fn new_mcp(headers: HeaderMap, Json(m): Json<Value>) -> axum::response::Response {
    let id = &m["id"];
    let method = m["method"].as_str().unwrap();
    assert_eq!(headers["mcp-method"], method);
    assert_eq!(headers["mcp-protocol-version"], MODERN);
    assert_eq!(m["params"]["_meta"][META_VERSION], MODERN);
    let r = match method {
        "server/discover" => {
            json!({"resultType": "complete", "supportedVersions": [MODERN], "capabilities": {"tools": {}}})
        }
        "tools/list" => json!({"resultType": "complete", "tools": [
            {"name": "q", "inputSchema": {"type": "object", "properties": {"region": {"type": "string", "x-mcp-header": "Region"}}}},
            {"name": "bad", "inputSchema": {"type": "object", "properties": {"r": {"type": "number", "x-mcp-header": "R"}}}}]}),
        _ => {
            assert_eq!(headers["mcp-name"], "q");
            assert_eq!(headers["mcp-param-region"], "eu");
            json!({"resultType": "complete", "content": [], "structuredContent": {"seen": true}})
        }
    };
    Json(ok(id, r)).into_response()
}

async fn old_client(base: &str, method: &str, params: Value) -> Value {
    let r = reqwest::Client::new()
        .post(format!("{base}/mcp"))
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}));
    r.send().await.unwrap().json().await.unwrap()
}

async fn new_client(base: &str, method: &str, mut params: Value) -> (u16, Value) {
    params["_meta"] =
        json!({META_VERSION: MODERN, META_CLIENT: {"name": "t", "version": "1"}, META_CAPS: {}});
    let mut r = reqwest::Client::new()
        .post(format!("{base}/mcp"))
        .header("mcp-protocol-version", MODERN)
        .header("mcp-method", method);
    if let Some(n) = params["name"].as_str() {
        r = r.header("mcp-name", n);
    }
    let r = r.json(&json!({"jsonrpc": "2.0", "id": "a", "method": method, "params": params}));
    let r = r.send().await.unwrap();
    (r.status().as_u16(), r.json().await.unwrap())
}

#[tokio::test]
async fn joins_old_and_new_mcp_servers_for_old_and_new_clients() {
    let up = start(
        Router::new()
            .route("/old", post(old_mcp))
            .route("/new", post(new_mcp)),
    )
    .await;
    let (base, app) = gateway(&format!(
        r#"
        [mcp.old]
        url = "http://{up}/old"
        allow_tools = ["say"]
        [mcp.new]
        url = "http://{up}/new"
        [mcp.gone]
        url = "http://127.0.0.1:9/mcp"
        "#
    ))
    .await;

    let hello = old_client(
        &base,
        "initialize",
        json!({"protocolVersion": "2025-06-18"}),
    )
    .await;
    assert_eq!(hello["result"]["protocolVersion"], "2025-06-18");

    let list = old_client(&base, "tools/list", json!({})).await;
    let names: Vec<_> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["new__q", "old__say"],
        "one dead server must not hide the others"
    );
    assert!(!list.to_string().contains("x-mcp-header"));
    assert_eq!(app.mcp["gone"].view().state, "failed");

    let r = old_client(
        &base,
        "tools/call",
        json!({"name": "new__q", "arguments": {"region": "eu"}}),
    )
    .await;
    assert_eq!(r["result"]["structuredContent"]["seen"], true, "{r}");
    assert!(r["result"].get("resultType").is_none());

    let (status, r) = new_client(
        &base,
        "tools/call",
        json!({"name": "old__say", "arguments": {"x": "yo"}}),
    )
    .await;
    assert_eq!(
        (status, &r["result"]["content"][0]["text"]),
        (200, &json!("yo")),
        "{r}"
    );
    assert_eq!(r["result"]["resultType"], "complete");

    let (_, r) = new_client(&base, "tools/call", json!({"name": "old__hidden"})).await;
    assert_eq!(
        r["error"]["code"], -32602,
        "tools outside allow_tools can't be called"
    );

    let (_, r) = new_client(&base, "server/discover", json!({})).await;
    assert_eq!(r["result"]["supportedVersions"][0], MODERN);
    let (status, r) = new_client(&base, "no/such", json!({})).await;
    assert_eq!((status, &r["error"]["code"]), (404, &json!(-32601)));

    let r = reqwest::Client::new()
        .post(format!("{base}/mcp"))
        .header("mcp-protocol-version", MODERN)
        .header("mcp-method", "tools/list")
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x", "_meta": {META_VERSION: MODERN}}}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
    assert_eq!(
        r.json::<Value>().await.unwrap()["error"]["code"],
        HEADER_MISMATCH
    );
}
