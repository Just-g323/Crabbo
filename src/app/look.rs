//! Colours, letters and small parts that every page uses.

use eframe::egui::{
    self, Align, Button, Color32, CornerRadius, FontData, FontFamily, Frame, Layout, Margin,
    Response, RichText, Stroke, TextStyle, Theme, Ui, Vec2,
};
use std::sync::Arc;

/// The same colours as the dashboard.
#[derive(Clone, Copy)]
pub struct Colors {
    pub back: Color32,
    pub panel: Color32,
    pub line: Color32,
    pub text: Color32,
    pub dim: Color32,
    pub accent: Color32,
    pub good: Color32,
    pub bad: Color32,
}

const fn rgb(c: u32) -> Color32 {
    Color32::from_rgb((c >> 16) as u8, (c >> 8) as u8, c as u8)
}

const DARK: Colors = Colors {
    back: rgb(0x14191c),
    panel: rgb(0x1c2327),
    line: rgb(0x2f393f),
    text: rgb(0xe2e8ea),
    dim: rgb(0x93a2a9),
    accent: rgb(0xf08a57),
    good: rgb(0x5cc28c),
    bad: rgb(0xf2857c),
};
const LIGHT: Colors = Colors {
    back: rgb(0xf3f5f6),
    panel: rgb(0xffffff),
    line: rgb(0xd8dee1),
    text: rgb(0x1b2529),
    dim: rgb(0x5a686f),
    accent: rgb(0xa8431a),
    good: rgb(0x1c7a4a),
    bad: rgb(0xb3261e),
};

pub fn colors(ui: &Ui) -> Colors {
    if ui.visuals().dark_mode { DARK } else { LIGHT }
}

pub fn bold() -> FontFamily {
    FontFamily::Name("bold".into())
}

/// Sets the letters and colours once, for light and dark.
pub fn dress(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let base = fonts.families[&FontFamily::Proportional].clone();
    fonts.families.insert(bold(), base);
    // Windows' own letters. Without them egui's are used.
    let windows = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".into());
    for (name, file, family) in [
        ("segoe", "segoeui.ttf", FontFamily::Proportional),
        ("segoe bold", "seguisb.ttf", bold()),
        ("consolas", "consola.ttf", FontFamily::Monospace),
    ] {
        if let Ok(data) = std::fs::read(format!(r"{windows}\Fonts\{file}")) {
            fonts
                .font_data
                .insert(name.into(), Arc::new(FontData::from_owned(data)));
            fonts
                .families
                .entry(family)
                .or_default()
                .insert(0, name.into());
        }
    }
    // For signs that models like to use, such as a green tick.
    for (name, file) in [("emoji", "seguiemj.ttf"), ("symbols", "seguisym.ttf")] {
        if let Ok(data) = std::fs::read(format!(r"{windows}\Fonts\{file}")) {
            let data = Arc::new(FontData::from_owned(data));
            fonts.font_data.insert(name.into(), data);
            for family in fonts.families.values_mut() {
                family.push(name.into());
            }
        }
    }
    ctx.set_fonts(fonts);

    for (theme, c) in [(Theme::Dark, DARK), (Theme::Light, LIGHT)] {
        ctx.style_mut_of(theme, |s| {
            for (style, size) in [
                (TextStyle::Body, 15.0),
                (TextStyle::Button, 15.0),
                (TextStyle::Small, 13.0),
                (TextStyle::Monospace, 13.5),
            ] {
                if let Some(f) = s.text_styles.get_mut(&style) {
                    f.size = size;
                }
            }
            s.text_styles
                .insert(TextStyle::Heading, egui::FontId::new(20.0, bold()));
            s.spacing.item_spacing = Vec2::new(8.0, 8.0);
            s.spacing.button_padding = Vec2::new(12.0, 6.0);
            s.spacing.interact_size.y = 30.0;
            s.spacing.combo_height = 420.0;
            s.spacing.icon_width = 18.0;
            s.spacing.icon_width_inner = 10.0;
            let v = &mut s.visuals;
            v.panel_fill = c.back;
            v.window_fill = c.panel;
            v.window_stroke = Stroke::new(1.0, c.line);
            v.extreme_bg_color = c.back;
            v.faint_bg_color = c.panel;
            v.override_text_color = Some(c.text);
            v.weak_text_color = Some(c.dim);
            v.hyperlink_color = c.accent;
            v.code.bg_color = c.line;
            v.code.corner_radius = CornerRadius::same(4);
            v.error_fg_color = c.bad;
            v.selection.bg_fill = c.accent.gamma_multiply(0.35);
            v.selection.stroke = Stroke::new(1.0, c.accent);
            v.window_corner_radius = CornerRadius::same(10);
            v.menu_corner_radius = CornerRadius::same(8);
            let w = &mut v.widgets;
            for (w, line) in [
                (&mut w.noninteractive, c.line),
                (&mut w.inactive, c.line),
                (&mut w.hovered, c.dim),
                (&mut w.active, c.accent),
                (&mut w.open, c.accent),
            ] {
                w.bg_fill = c.back;
                w.weak_bg_fill = c.back;
                w.bg_stroke = Stroke::new(1.0, line);
                w.fg_stroke = Stroke::new(1.0, c.text);
                w.corner_radius = CornerRadius::same(6);
                w.expansion = 0.0;
            }
        });
    }
}

pub fn dim(ui: &Ui, text: impl Into<String>) -> RichText {
    RichText::new(text).small().color(colors(ui).dim)
}

pub fn bad(ui: &Ui, text: impl Into<String>) -> RichText {
    RichText::new(text).small().color(colors(ui).bad)
}

pub fn strong(text: impl Into<String>) -> RichText {
    RichText::new(text).family(bold())
}

/// What a screen reader calls something that has no words of its own.
pub fn named(what: &Response, name: &str) {
    what.ctx
        .accesskit_node_builder(what.id, |node| node.set_label(name));
}

/// The sign at the right end of a button that opens a list.
pub fn triangle(ui: &Ui, button: egui::Rect, up: bool) {
    let at = button.right_center() - Vec2::new(14.0, 0.0);
    let high = if up { -3.0 } else { 3.0 };
    let corner = |x: f32, y: f32| at + Vec2::new(x, y);
    let corners = [corner(-5.0, -high), corner(5.0, -high), corner(0.0, high)];
    let shape = egui::Shape::convex_polygon(corners.to_vec(), colors(ui).dim, Stroke::NONE);
    ui.painter().add(shape);
}

/// The button that a page is about.
pub fn main_button(ui: &mut Ui, on: bool, text: &str) -> Response {
    let c = colors(ui);
    let text = strong(text).color(c.panel);
    ui.add_enabled(on, Button::new(text).fill(c.accent).stroke(Stroke::NONE))
}

/// A box around things that belong together.
pub fn card<R>(ui: &mut Ui, inside: impl FnOnce(&mut Ui) -> R) -> R {
    let c = colors(ui);
    let frame = Frame::new()
        .fill(c.panel)
        .stroke(Stroke::new(1.0, c.line))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(16));
    let shown = frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        inside(ui)
    });
    ui.add_space(8.0);
    shown.inner
}

/// One row that is filled from the right.
pub fn right<R>(ui: &mut Ui, inside: impl FnOnce(&mut Ui) -> R) -> R {
    let size = Vec2::new(ui.available_width(), 32.0);
    let layout = Layout::right_to_left(Align::Center);
    ui.allocate_ui_with_layout(size, layout, inside).inner
}

/// Text is easier to read when it isn't as wide as a large window.
pub fn column<R>(ui: &mut Ui, inside: impl FnOnce(&mut Ui) -> R) -> R {
    let spare = (ui.available_width() - 780.0).max(0.0) / 2.0;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add_space(spare);
        ui.vertical(|ui| {
            ui.set_width(ui.available_width() - spare);
            ui.spacing_mut().item_spacing.x = 8.0;
            inside(ui)
        })
        .inner
    })
    .inner
}

/// A thin bar, filled for `part` of 1.
pub fn bar(ui: &mut Ui, part: f32, color: Color32) {
    let size = Vec2::new(ui.available_width(), 5.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let round = CornerRadius::same(2);
    ui.painter().rect_filled(rect, round, colors(ui).line);
    let mut full = rect;
    full.set_width(rect.width() * part.clamp(0.0, 1.0));
    ui.painter().rect_filled(full, round, color);
}

pub fn gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

/// 32768 as 32,768.
pub fn num(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn writes_numbers() {
        let all = [0, 999, 1000, 32768, 1234567].map(super::num);
        assert_eq!(all, ["0", "999", "1,000", "32,768", "1,234,567"]);
    }
}
