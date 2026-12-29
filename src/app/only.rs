//! One window of each kind: starting the app again shows the one that is open.

use std::ptr::null;
use windows_sys::Win32::{
    Foundation::{ERROR_ALREADY_EXISTS, GetLastError},
    System::Threading::CreateMutexW,
    UI::WindowsAndMessaging::{
        FindWindowW, IsIconic, PostMessageW, SW_RESTORE, SetForegroundWindow, ShowWindow,
    },
};

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// False if a window with this title is open already, which then comes to the front.
pub fn first(title: &str) -> bool {
    let name = wide(&format!("{title} window"));
    unsafe {
        // Windows lets go of it when the program ends.
        CreateMutexW(null(), 0, name.as_ptr());
        if GetLastError() != ERROR_ALREADY_EXISTS {
            return true;
        }
        // The class that all windows of the library have. The crab's is another.
        let window = FindWindowW(wide("Window Class").as_ptr(), wide(title).as_ptr());
        if !window.is_null() {
            if IsIconic(window) != 0 {
                ShowWindow(window, SW_RESTORE);
            }
            SetForegroundWindow(window);
        }
        false
    }
}

/// Sends a message to the crab next to the clock, if it is there.
pub fn tell_crab(message: u32) {
    unsafe {
        let window = FindWindowW(wide("CrabboSwitch").as_ptr(), null());
        if !window.is_null() {
            PostMessageW(window, message, 0, 0);
        }
    }
}
