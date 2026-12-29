//! The shortcut for a quick question. The app sets it, and the crab next to the clock
//! listens for it.
// Each of the two uses only its half.
#![allow(dead_code)]

use crate::place;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, VK_SPACE,
};

/// What the user can choose from. The first is used when nothing is chosen.
pub const ALL: [(&str, u32, u32); 4] = [
    (
        "Ctrl + Shift + Space",
        MOD_CONTROL | MOD_SHIFT,
        VK_SPACE as u32,
    ),
    ("Alt + Shift + Space", MOD_ALT | MOD_SHIFT, VK_SPACE as u32),
    ("Ctrl + Alt + Q", MOD_CONTROL | MOD_ALT, b'Q' as u32),
    ("Off", 0, 0),
];

/// The message that tells the crab to look again.
pub const CHANGED: u32 = windows_sys::Win32::UI::WindowsAndMessaging::WM_APP + 3;

fn read(name: Option<&str>) -> usize {
    ALL.iter().position(|k| Some(k.0) == name).unwrap_or(0)
}

/// Which of `ALL` is chosen.
pub fn chosen() -> usize {
    read(place::note("shortcut").as_deref())
}

pub fn choose(which: usize) -> std::io::Result<()> {
    place::set_note("shortcut", ALL[which].0)
}

/// The keys as Windows wants them, or nothing when it's off.
pub fn keys(which: usize) -> Option<(u32, u32)> {
    let (_, with, key) = ALL[which];
    (key != 0).then_some((with | MOD_NOREPEAT, key))
}

#[cfg(test)]
mod tests {
    #[test]
    fn reads_the_shortcut() {
        assert_eq!(super::read(Some("Off")), 3);
        assert_eq!(super::read(Some("else")), 0);
        assert_eq!(super::read(None), 0);
        assert!(super::keys(0).is_some() && super::keys(3).is_none());
    }
}
