//! Crabbo's switch: a crab next to the clock that turns the gateway on and off.
//!
//! It is a program of its own, so that "off" ends all of the gateway while the crab
//! stays to turn it on again. The work is done by `crabbo on` and `crabbo off`.
#![windows_subsystem = "windows"]

#[cfg(windows)]
mod keys;
#[cfg(windows)]
mod place;

#[cfg(not(windows))]
fn main() {}

#[cfg(windows)]
fn main() {
    tray::main();
}

#[cfg(windows)]
mod tray {
    use crate::{keys, place};
    use std::{
        io::{Read, Write},
        net::TcpStream,
        process::Command,
        ptr::{null, null_mut},
        sync::atomic::{AtomicIsize, AtomicU8, AtomicU32, Ordering::Relaxed},
        time::Duration,
    };
    use windows_sys::Win32::{
        Foundation::{ERROR_ALREADY_EXISTS, GetLastError, HWND, LPARAM, LRESULT, POINT, WPARAM},
        System::{
            LibraryLoader::GetModuleHandleW,
            Registry::{
                HKEY_CURRENT_USER, REG_SZ, RRF_RT_REG_SZ, RegDeleteKeyValueW, RegGetValueW,
                RegSetKeyValueW,
            },
            Threading::CreateMutexW,
        },
        UI::{
            HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext},
            Input::KeyboardAndMouse::{RegisterHotKey, UnregisterHotKey},
            Shell::{
                NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_WARNING, NIM_ADD, NIM_DELETE,
                NIM_MODIFY, NOTIFYICONDATAW, Shell_NotifyIconW,
            },
            WindowsAndMessaging::*,
        },
    };

    /// What Windows starts when the user signs in.
    const RUN: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";

    // Messages to the window.
    const CLICKED: u32 = WM_APP;
    const CHANGED: u32 = WM_APP + 1;
    const FAILED: u32 = WM_APP + 2;

    // Lines of the menu.
    const FLIP: usize = 1;
    const OPEN: usize = 2;
    const START: usize = 3;
    const QUIT: usize = 4;
    const APP: usize = 5;
    const ASK: usize = 6;

    const OFF: u8 = 0;
    const ON: u8 = 1;
    const BUSY: u8 = 2;
    static STATE: AtomicU8 = AtomicU8::new(OFF);
    static WINDOW: AtomicIsize = AtomicIsize::new(0);
    /// Windows sends this when its taskbar starts again and has forgotten the crab.
    static TASKBAR: AtomicU32 = AtomicU32::new(0);

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    /// Whether the gateway answers. Another program may use the same address.
    fn answers() -> bool {
        let ask = || -> Option<bool> {
            let (at, key) = place::place()?;
            let wait = Duration::from_secs(1);
            let mut line = TcpStream::connect_timeout(&at, wait).ok()?;
            line.set_read_timeout(Some(wait)).ok()?;
            let key = key.map(|k| format!("Authorization: Bearer {k}\r\n"));
            let key = key.unwrap_or_default();
            write!(
                line,
                "GET /api/version HTTP/1.1\r\nHost: {at}\r\n{key}Connection: close\r\n\r\n"
            )
            .ok()?;
            let mut answer = vec![];
            let _ = line.take(4096).read_to_end(&mut answer);
            Some(String::from_utf8_lossy(&answer).contains("rust_gateway"))
        };
        ask().unwrap_or(false)
    }

    /// Runs a command of the gateway without a window. True if it worked.
    fn crabbo(command: &str) -> bool {
        let mut run = place::crabbo(command);
        run.env("CRABBO_SWITCH", "1");
        run.status().is_ok_and(|s| s.success())
    }

    fn tell(message: u32) {
        let window = WINDOW.load(Relaxed) as HWND;
        if !window.is_null() {
            unsafe { PostMessageW(window, message, 0, 0) };
        }
    }

    fn turn(on: bool) {
        if STATE.swap(BUSY, Relaxed) == BUSY {
            return;
        }
        tell(CHANGED);
        std::thread::spawn(move || {
            let done = crabbo(if on { "on" } else { "off" });
            STATE.store(answers() as u8, Relaxed);
            tell(CHANGED);
            if !done {
                tell(FAILED);
            }
        });
    }

    /// The value in the registry that starts the crab, if it is this one.
    pub fn starts(folder: &str) -> bool {
        let mut text = [0u16; 1024];
        let mut size = size_of_val(&text) as u32;
        let result = unsafe {
            RegGetValueW(
                HKEY_CURRENT_USER,
                wide(folder).as_ptr(),
                wide("Crabbo").as_ptr(),
                RRF_RT_REG_SZ,
                null_mut(),
                text.as_mut_ptr().cast(),
                &mut size,
            )
        };
        let text = String::from_utf16_lossy(&text[..(size as usize / 2).min(text.len())]);
        result == 0 && text.trim_end_matches('\0').eq_ignore_ascii_case(&command())
    }

    fn command() -> String {
        let exe = std::env::current_exe().unwrap_or_default();
        format!("\"{}\"", exe.display())
    }

    pub fn set_starts(folder: &str, on: bool) {
        let (folder, name, command) = (wide(folder), wide("Crabbo"), wide(&command()));
        unsafe {
            if on {
                let size = (command.len() * 2) as u32;
                let text = command.as_ptr().cast();
                RegSetKeyValueW(
                    HKEY_CURRENT_USER,
                    folder.as_ptr(),
                    name.as_ptr(),
                    REG_SZ,
                    text,
                    size,
                );
            } else {
                RegDeleteKeyValueW(HKEY_CURRENT_USER, folder.as_ptr(), name.as_ptr());
            }
        }
    }

    fn put(to: &mut [u16], text: &str) {
        let text = wide(text);
        let n = text.len().min(to.len());
        to[..n].copy_from_slice(&text[..n]);
        to[n - 1] = 0;
    }

    /// Shows the crab as it is now: in colour when on, grey when off.
    fn show(window: HWND, how: u32, warning: Option<&str>) {
        let state = STATE.load(Relaxed);
        unsafe {
            let mut icon: NOTIFYICONDATAW = std::mem::zeroed();
            icon.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
            icon.hWnd = window;
            icon.uID = 1;
            icon.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
            icon.uCallbackMessage = CLICKED;
            let size = GetSystemMetrics(SM_CXSMICON);
            let picture = if state == ON { 1 } else { 2 };
            let program = GetModuleHandleW(null());
            let name = picture as usize as *const u16;
            icon.hIcon =
                LoadImageW(program, name, IMAGE_ICON, size, size, LR_DEFAULTCOLOR) as HICON;
            let tip = match state {
                ON => "Crabbo is on",
                OFF => "Crabbo is off",
                _ => "Crabbo: one moment",
            };
            put(&mut icon.szTip, tip);
            if let Some(text) = warning {
                icon.uFlags |= NIF_INFO;
                icon.dwInfoFlags = NIIF_WARNING;
                put(&mut icon.szInfoTitle, "Crabbo");
                put(&mut icon.szInfo, text);
            }
            Shell_NotifyIconW(how, &icon);
            DestroyIcon(icon.hIcon);
        }
    }

    fn menu(window: HWND) {
        let state = STATE.load(Relaxed);
        unsafe {
            let menu = CreatePopupMenu();
            let line = |flags: u32, id: usize, text: &str| {
                AppendMenuW(menu, MF_STRING | flags, id, wide(text).as_ptr());
            };
            match state {
                ON => line(0, FLIP, "Turn off"),
                OFF => line(0, FLIP, "Turn on"),
                _ => line(MF_GRAYED, FLIP, "One moment..."),
            }
            let only_on = if state == ON { 0 } else { MF_GRAYED };
            line(0, APP, "Open Crabbo");
            line(0, ASK, &format!("Quick question{}", shortcut()));
            line(only_on, OPEN, "Open dashboard in browser");
            AppendMenuW(menu, MF_SEPARATOR, 0, null());
            let tick = if starts(RUN) { MF_CHECKED } else { 0 };
            line(tick, START, "Start with Windows");
            AppendMenuW(menu, MF_SEPARATOR, 0, null());
            line(0, QUIT, "Turn off and close this crab");
            let mut at = POINT { x: 0, y: 0 };
            GetCursorPos(&mut at);
            // Without this the menu stays open when the user clicks elsewhere.
            SetForegroundWindow(window);
            TrackPopupMenu(menu, TPM_RIGHTBUTTON, at.x, at.y, 0, window, null());
            PostMessageW(window, WM_NULL, 0, 0);
            DestroyMenu(menu);
        }
    }

    /// The shortcut as menus show it.
    fn shortcut() -> String {
        let which = keys::chosen();
        match keys::keys(which) {
            Some(_) => format!("\t{}", keys::ALL[which].0),
            None => String::new(),
        }
    }

    /// Listens for the shortcut. Fails if another program has it.
    fn listen(window: HWND) -> bool {
        unsafe { UnregisterHotKey(window, 1) };
        match keys::keys(keys::chosen()) {
            Some((with, key)) => (unsafe { RegisterHotKey(window, 1, with, key) }) != 0,
            None => true,
        }
    }

    fn app(words: &[&str]) {
        // Without this the new window would open behind the others.
        unsafe { AllowSetForegroundWindow(ASFW_ANY) };
        let run = Command::new(place::beside("crabbo-app.exe"))
            .args(words)
            .spawn();
        if run.is_err() {
            tell(FAILED);
        }
    }

    fn chosen(window: HWND, line: usize) {
        match line {
            APP => app(&[]),
            ASK => app(&["--ask"]),
            FLIP => turn(STATE.load(Relaxed) == OFF),
            OPEN => {
                if let Some((at, _)) = place::place() {
                    let page = format!("http://{at}/");
                    let mut run = Command::new("rundll32.exe");
                    let _ = run.args(["url.dll,FileProtocolHandler", &page]).spawn();
                }
            }
            START => set_starts(RUN, !starts(RUN)),
            QUIT => {
                STATE.store(BUSY, Relaxed);
                show(window, NIM_MODIFY, None);
                std::thread::spawn(|| {
                    crabbo("off");
                    tell(WM_CLOSE);
                });
            }
            _ => {}
        }
    }

    unsafe extern "system" fn handle(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        match message {
            CLICKED if matches!(l as u32, WM_LBUTTONUP | WM_RBUTTONUP) => menu(window),
            CHANGED => show(window, NIM_MODIFY, None),
            WM_HOTKEY => app(&["--ask"]),
            keys::CHANGED if !listen(window) => {
                let text =
                    "Another program uses that shortcut. Choose another one in Crabbo's settings.";
                show(window, NIM_MODIFY, Some(text));
            }
            FAILED => {
                let text = "That didn't work. Double-click start.bat to see why.";
                show(window, NIM_MODIFY, Some(text));
            }
            WM_COMMAND => chosen(window, w & 0xffff),
            WM_DESTROY => {
                show(window, NIM_DELETE, None);
                unsafe { PostQuitMessage(0) };
            }
            m if m != 0 && m == TASKBAR.load(Relaxed) => show(window, NIM_ADD, None),
            _ => return unsafe { DefWindowProcW(window, message, w, l) },
        }
        0
    }

    pub fn main() {
        // Opening it always turns the gateway on, also when the crab is there already.
        let on = answers();
        unsafe {
            CreateMutexW(null(), 0, wide("Crabbo switch").as_ptr());
            if GetLastError() == ERROR_ALREADY_EXISTS {
                if !on {
                    crabbo("on");
                }
                return;
            }
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            let program = GetModuleHandleW(null());
            let name = wide("CrabboSwitch");
            let mut class: WNDCLASSW = std::mem::zeroed();
            class.lpfnWndProc = Some(handle);
            class.hInstance = program;
            class.lpszClassName = name.as_ptr();
            RegisterClassW(&class);
            let (x, y, title) = (0, 0, wide("Crabbo"));
            let window = CreateWindowExW(
                0,
                name.as_ptr(),
                title.as_ptr(),
                0, // never shown
                x,
                y,
                0,
                0,
                null_mut(),
                null_mut(),
                program,
                null(),
            );
            WINDOW.store(window as isize, Relaxed);
            TASKBAR.store(
                RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()),
                Relaxed,
            );
            STATE.store(on as u8, Relaxed);
            show(window, NIM_ADD, None);
            PostMessageW(window, keys::CHANGED, 0, 0);
            if !on {
                turn(true);
            }
            // It can also be turned on or off in a terminal, or on the dashboard.
            std::thread::spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(2));
                    let was = STATE.load(Relaxed);
                    if was == BUSY {
                        continue;
                    }
                    let now = answers() as u8;
                    let changed =
                        now != was && STATE.compare_exchange(was, now, Relaxed, Relaxed).is_ok();
                    if changed {
                        tell(CHANGED);
                    }
                }
            });
            let mut message: MSG = std::mem::zeroed();
            while GetMessageW(&mut message, null_mut(), 0, 0) > 0 {
                DispatchMessageW(&message);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn starts_with_windows_only_when_asked() {
            // Not the real place, which would change what Windows starts.
            let folder = format!(r"Software\Crabbo test {}", std::process::id());
            assert!(!super::starts(&folder));
            super::set_starts(&folder, true);
            assert!(super::starts(&folder));
            super::set_starts(&folder, false);
            assert!(!super::starts(&folder));
            let folder = super::wide(&folder);
            use windows_sys::Win32::System::Registry as r;
            unsafe { r::RegDeleteKeyW(r::HKEY_CURRENT_USER, folder.as_ptr()) };
        }
    }
}
