//! Takes a picture of the screen. Only a click of the user does that, and the picture
//! goes nowhere until they send it.

use crate::pictures::{self, Data};
use image::RgbaImage;
use std::{ptr::null_mut, time::Duration};
use windows_sys::Win32::{
    Foundation::HWND,
    Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CAPTUREBLT, CreateCompatibleBitmap,
        CreateCompatibleDC, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits,
        GetMonitorInfoW, HMONITOR, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromWindow,
        ReleaseDC, SRCCOPY, SelectObject,
    },
    UI::WindowsAndMessaging::{
        FindWindowW, GetForegroundWindow, SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE,
        WDA_NONE,
    },
};

/// One of the user's screens.
#[derive(Clone, Copy)]
pub struct Screen(isize);

impl Screen {
    /// The one with the window that is in front now.
    pub fn in_use() -> Self {
        let monitor = unsafe { MonitorFromWindow(GetForegroundWindow(), MONITOR_DEFAULTTOPRIMARY) };
        Self(monitor as isize)
    }

    /// Takes a picture of all of it, but without our window with this title.
    pub fn take(self, without: &str) -> Result<Data, String> {
        let (class, title) = (wide("Window Class"), wide(without));
        let own = unsafe { FindWindowW(class.as_ptr(), title.as_ptr()) };
        // Other apps that record the screen see the window again right after.
        let hide = |how| !own.is_null() && unsafe { SetWindowDisplayAffinity(own, how) } != 0;
        if hide(WDA_EXCLUDEFROMCAPTURE) {
            // Windows needs a moment to draw the screen without it.
            std::thread::sleep(Duration::from_millis(120));
        }
        let picture = self.copy();
        hide(WDA_NONE);
        pictures::packed(picture.ok_or("Windows didn't let Crabbo see the screen.")?)
    }

    fn copy(self) -> Option<RgbaImage> {
        unsafe {
            let mut info: MONITORINFO = std::mem::zeroed();
            info.cbSize = size_of::<MONITORINFO>() as u32;
            if GetMonitorInfoW(self.0 as HMONITOR, &mut info) == 0 {
                return None;
            }
            let r = info.rcMonitor;
            let (w, h) = (r.right - r.left, r.bottom - r.top);
            let nobody: HWND = null_mut();
            let screen = GetDC(nobody);
            let copy = CreateCompatibleDC(screen);
            let map = CreateCompatibleBitmap(screen, w, h);
            let before = SelectObject(copy, map);
            let how = SRCCOPY | CAPTUREBLT;
            let drawn = BitBlt(copy, 0, 0, w, h, screen, r.left, r.top, how) != 0;
            SelectObject(copy, before);
            let mut shape: BITMAPINFO = std::mem::zeroed();
            shape.bmiHeader = BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // the first row is the top one
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..std::mem::zeroed()
            };
            let mut dots = vec![0u8; w as usize * h as usize * 4];
            let to = dots.as_mut_ptr().cast();
            let rows = GetDIBits(copy, map, 0, h as u32, to, &mut shape, DIB_RGB_COLORS);
            DeleteObject(map);
            DeleteDC(copy);
            ReleaseDC(nobody, screen);
            if !drawn || rows != h {
                return None;
            }
            for dot in dots.chunks_exact_mut(4) {
                dot.swap(0, 2);
                dot[3] = 255;
            }
            RgbaImage::from_raw(w as u32, h as u32, dots)
        }
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

#[cfg(test)]
mod tests {
    /// Only looks at whether there is something, and keeps nothing.
    #[test]
    #[ignore = "needs a screen"]
    fn sees_the_screen() {
        let picture = super::Screen::in_use().copy().unwrap();
        let first = picture.get_pixel(0, 0);
        assert!(picture.width() >= 640 && picture.pixels().any(|p| p != first));
    }

    /// Shows a small pink window for a moment, without taking the keys.
    #[test]
    #[ignore = "needs a screen"]
    fn leaves_our_window_out() {
        use super::*;
        use windows_sys::Win32::{Graphics::Gdi::*, UI::WindowsAndMessaging::*};
        let (class, title) = (wide("Window Class"), wide("Crabbo test"));
        let pink = |p: &RgbaImage| p.pixels().filter(|p| p.0 == [255, 0, 200, 255]).count();
        unsafe {
            let mut kind: WNDCLASSW = std::mem::zeroed();
            kind.lpfnWndProc = Some(DefWindowProcW);
            kind.lpszClassName = class.as_ptr();
            kind.hbrBackground = CreateSolidBrush(0x00c8_00ff);
            RegisterClassW(&kind);
            let window = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                class.as_ptr(),
                title.as_ptr(),
                WS_POPUP,
                4,
                4,
                40,
                40,
                null_mut(),
                null_mut(),
                null_mut(),
                std::ptr::null(),
            );
            ShowWindow(window, SW_SHOWNOACTIVATE);
            let drain = || {
                for _ in 0..20 {
                    let mut m: MSG = std::mem::zeroed();
                    while PeekMessageW(&mut m, null_mut(), 0, 0, PM_REMOVE) != 0 {
                        DispatchMessageW(&m);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            };
            drain();
            let primary = MonitorFromWindow(null_mut(), MONITOR_DEFAULTTOPRIMARY);
            let screen = Screen(primary as isize);
            let with = pink(&screen.copy().unwrap());
            SetWindowDisplayAffinity(window, WDA_EXCLUDEFROMCAPTURE);
            std::thread::sleep(Duration::from_millis(120));
            let without = pink(&screen.copy().unwrap());
            SetWindowDisplayAffinity(window, WDA_NONE);
            assert!(screen.take("Crabbo test").is_ok());
            drain();
            let after = pink(&screen.copy().unwrap());
            DestroyWindow(window);
            assert_eq!((with, without, after), (1600, 0, 1600));
        }
    }
}
