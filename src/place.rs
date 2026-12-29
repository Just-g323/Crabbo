//! Where the gateway is. Shared by the crab next to the clock and the app, which are
//! programs of their own.

use std::{net::SocketAddr, path::PathBuf, process::Command};

pub fn beside(name: &str) -> PathBuf {
    std::env::current_exe()
        .unwrap_or_default()
        .with_file_name(name)
}

/// The gateway's address and key. The dashboard can change the address, so this is
/// read again each time.
pub fn place() -> Option<(SocketAddr, Option<String>)> {
    let text = std::fs::read_to_string(beside("gateway.toml")).ok()?;
    let all: toml::Table = text.parse().ok()?;
    let server = all.get("server").and_then(|s| s.as_table());
    let get = |key: &str| server?.get(key)?.as_str();
    let mut at: SocketAddr = get("listen").unwrap_or("127.0.0.1:8787").parse().ok()?;
    if at.ip().is_unspecified() {
        at.set_ip([127, 0, 0, 1].into());
    }
    let key = get("api_key_env").and_then(|name| std::env::var(name).ok());
    Some((at, key.map(|k| k.trim().to_string())))
}

/// Something the app remembers, such as the shortcut.
#[allow(dead_code)]
pub fn note(key: &str) -> Option<String> {
    let text = std::fs::read_to_string(beside("crabbo-app.toml")).ok()?;
    let all: toml::Table = text.parse().ok()?;
    all.get(key)?.as_str().map(String::from)
}

#[allow(dead_code)]
pub fn set_note(key: &str, value: &str) -> std::io::Result<()> {
    let file = beside("crabbo-app.toml");
    let text = std::fs::read_to_string(&file).unwrap_or_default();
    let mut all: toml::Table = text.parse().unwrap_or_default();
    all.insert(key.into(), value.into());
    std::fs::write(file, format!("# Written by the Crabbo app.\n{all}"))
}

/// Opens a document with the program for it. Anything that could run is only shown in
/// its folder.
#[allow(dead_code)]
pub fn open_file(path: &std::path::Path) {
    let end = path.extension().unwrap_or_default().to_string_lossy();
    let safe = ["pdf", "txt", "md", "docx", "pptx", "odt", "epub", "csv"];
    let mut run = Command::new("explorer.exe");
    if !safe.iter().any(|k| end.eq_ignore_ascii_case(k)) {
        run.arg("/select,");
    }
    let _ = run.arg(path).spawn();
}

/// A command of the gateway, such as `on`, that shows no window.
pub fn crabbo(command: &str) -> Command {
    let mut run = Command::new(beside("crabbo.exe"));
    run.arg(command).arg("--config").arg(beside("gateway.toml"));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        run.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    run
}
