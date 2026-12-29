//! The small window for a quick question, over whatever the user is doing.

use crate::{
    App,
    chat::{short, talks},
    look::{self, colors},
    place,
};
use eframe::egui::{
    self, Align, Button, CornerRadius, Frame, Key, Layout, Margin, ScrollArea, Stroke, TextEdit,
    Ui, Vec2, ViewportBuilder, ViewportCommand,
};

pub const TITLE: &str = "Ask Crabbo";
const WIDE: f32 = 640.0;
/// As it opens. It grows with what is in it.
pub const LOW: f32 = 112.0;
const HIGH: f32 = 480.0;
const EDGE: i8 = 14;

pub fn window() -> ViewportBuilder {
    ViewportBuilder::default()
        .with_title(TITLE)
        .with_inner_size([WIDE, LOW])
        .with_decorations(false)
        .with_resizable(false)
        .with_always_on_top()
        .with_taskbar(false)
}

/// Opens the app with a chat, from the small window.
fn go_on(id: &str) {
    let mut run = std::process::Command::new(place::beside("crabbo-app.exe"));
    let _ = run.args(["--chat", id]).spawn();
}

/// Whether a question is about what is on the screen.
fn about_screen(text: &str) -> bool {
    let text = text.to_lowercase();
    ["screenshot", "my screen", "the screen", "this screen"]
        .iter()
        .any(|w| text.contains(w))
}

impl App {
    pub fn ask_window(&mut self, ui: &mut Ui) {
        self.listen();
        let ctx = ui.ctx().clone();
        let c = colors(ui);
        let asked = !self.chat.talk.is_empty() || self.chat.problem.is_some();
        let close = |ctx: &egui::Context| ctx.send_viewport_cmd(ViewportCommand::Close);
        let focused = ctx.input(|i| i.focused);
        self.was_focused |= focused;
        // Clicking elsewhere closes it, unless there is something to lose.
        let left = self.was_focused && !focused;
        let empty = !asked
            && self.mic.is_none()
            && self.chat.draft.trim().is_empty()
            && self.chat.pictures.is_empty();
        self.pasted(&ctx);
        let escape = ctx.input(|i| i.key_pressed(Key::Escape));
        if escape && (self.choosing || self.mic.is_some()) {
            (self.choosing, self.mic) = (false, None);
        } else if escape || (left && empty) {
            close(&ctx);
        }
        let (mut send, mut go) = (false, false);
        let frame = Frame::new()
            .fill(c.panel)
            .stroke(Stroke::new(1.0, c.accent))
            .inner_margin(Margin::same(EDGE));
        let shown = egui::CentralPanel::default().frame(frame).show(ui, |ui| {
            let top = ui.vertical(|ui| {
                send = self.question(ui);
                self.controls(ui);
                self.added(ui);
                self.blind(ui);
            });
            if self.choosing {
                ui.separator();
                self.choices(ui);
            } else if asked {
                ui.separator();
                go = self.answers(ui);
            }
            top.response.rect.height()
        });
        let high = match asked || self.choosing {
            true => HIGH,
            false => (shown.inner + 2.0 * f32::from(EDGE) + 2.0).max(LOW),
        };
        if (high - self.high).abs() > 1.0 {
            self.high = high;
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(Vec2::new(WIDE, high)));
        }
        if send && self.mic.is_some() {
            self.spoken();
        } else if send {
            self.send();
        }
        if go {
            // Quick questions are only kept when they become a chat.
            let (id, chat) = self.chat.to_save();
            self.going = Some(id.clone());
            self.net.keep(&id, Some(chat));
        }
        let saved = |id: &String| self.saved.chats.iter().any(|c| c.id == *id);
        if self.going.as_ref().is_some_and(saved)
            && let Some(id) = self.going.take()
        {
            go_on(&id);
            close(&ctx);
        }
    }

    /// The box for the question. True if it is asked now.
    fn question(&mut self, ui: &mut Ui) -> bool {
        let mut send = false;
        ui.horizontal(|ui| {
            ui.image((self.crab.id(), Vec2::splat(28.0)));
            let edit = TextEdit::singleline(&mut self.chat.draft)
                .hint_text("Ask Crabbo")
                .font(egui::FontId::proportional(18.0))
                .frame(Frame::NONE)
                .background_color(colors(ui).panel)
                .desired_width(f32::INFINITY);
            let edit = ui.add(edit);
            look::named(&edit, "Question");
            if edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                send = true;
                edit.request_focus();
            }
            if std::mem::take(&mut self.chat.focus) {
                edit.request_focus();
            }
        });
        send
    }

    /// The model on the left, and what can go with the question on the right.
    fn controls(&mut self, ui: &mut Ui) {
        look::right(ui, |ui| {
            if self.mic.is_some() {
                self.listening(ui);
            } else if self.chat.run.is_some() {
                if ui.button("Stop").clicked() {
                    self.chat.stop();
                }
            } else {
                if self.talk_button(ui) {
                    self.speak();
                }
                #[cfg(windows)]
                {
                    let tip = "Takes a picture of your screen now, without this box. It goes to the model with your question.";
                    if ui.button("Add my screen").on_hover_text(tip).clicked() {
                        self.net.look(self.screen);
                    }
                }
                self.files_switch(ui);
            }
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                let none = self.chat.pictures.is_empty();
                let text = match &self.status {
                    Ok(_) if self.chat.model.is_empty() => "No model is installed yet".into(),
                    Ok(_) => {
                        let model = short(&self.chat.model);
                        let button = Button::new(model).right_text("   ").truncate();
                        let most = (ui.available_width() - 135.0).clamp(120.0, 230.0);
                        let button = ui.add_enabled_ui(self.chat.run.is_none(), |ui| {
                            ui.add_sized([most, 30.0], button)
                        });
                        let button = button.inner.on_hover_text("Choose another model");
                        look::named(&button, "Model");
                        look::triangle(ui, button.rect, self.choosing);
                        if button.clicked() {
                            self.choosing = !self.choosing;
                        }
                        match none && about_screen(&self.chat.draft) {
                            true => "Add your screen first",
                            false if self.chat.talk.is_empty() => "Enter asks",
                            false => "",
                        }
                        .into()
                    }
                    Err(_) if self.turning || !self.seen => "Turning Crabbo on".into(),
                    Err(why) => why.clone(),
                };
                ui.add(egui::Label::new(look::dim(ui, text)).truncate());
            });
        });
    }

    /// The models to choose from.
    fn choices(&mut self, ui: &mut Ui) {
        ui.label(look::dim(ui, "This box remembers the model you choose."));
        let engine = self.status.as_ref().ok().and_then(|s| s.engine.as_ref());
        let what = |name: &str| {
            let own = name.strip_prefix("local/")?;
            let m = engine?.installed.iter().find(|m| m.name == own)?;
            Some(match (m.sees, m.hears) {
                (true, true) => "pictures and sound",
                (true, false) => "pictures",
                (false, true) => "sound",
                _ => "",
            })
        };
        let mut wanted = None;
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for name in self.models().into_iter().filter(|m| talks(m)) {
                let c = colors(ui);
                let here = name == self.chat.model;
                let can = look::dim(ui, what(&name).unwrap_or_default());
                let row = Button::new(short(&name))
                    .right_text(can)
                    .truncate()
                    .fill(if here { c.line } else { c.panel })
                    .stroke(Stroke::NONE)
                    .min_size(Vec2::new(ui.available_width(), 30.0));
                if ui.add(row).clicked() {
                    wanted = Some(name);
                }
            }
        });
        if let Some(model) = wanted {
            self.choose(model);
            self.choosing = false;
            self.chat.focus = true;
        }
    }

    /// What was asked and answered. True if it should become a chat in the app.
    fn answers(&mut self, ui: &mut Ui) -> bool {
        let c = colors(ui);
        let mut go = false;
        if let Some(why) = &self.chat.problem {
            ui.label(look::bad(ui, why));
        }
        let done = self.chat.run.is_none() && self.chat.talk.len() > 1;
        let room = ui.available_height() - if done { 40.0 } else { 0.0 };
        ScrollArea::vertical()
            .auto_shrink(false)
            .max_height(room)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                let chat = &mut self.chat;
                let count = chat.talk.len();
                for (i, m) in chat.talk.iter().enumerate() {
                    ui.push_id(i, |ui| {
                        if m.user {
                            Frame::new()
                                .fill(c.line)
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(10, 6))
                                .show(ui, |ui| {
                                    crate::chat::pictures(ui, &m.pictures, 120.0);
                                    if !m.text.is_empty() {
                                        ui.label(&m.text);
                                    }
                                });
                        } else if m.text.is_empty() && chat.run.is_some() {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                if !m.thinking.is_empty() {
                                    ui.label(look::dim(ui, "Thinking"));
                                }
                            });
                        } else {
                            chat.marks.show(ui, i, &m.text);
                            if i + 1 < count || chat.run.is_none() {
                                crate::chat::sources(ui, m);
                            }
                        }
                    });
                    ui.add_space(4.0);
                }
            });
        if done {
            look::right(ui, |ui| {
                go = self.saved.on && ui.button("Go on in Crabbo").clicked();
                if ui.button("Copy").clicked()
                    && let Some(m) = self.chat.talk.last()
                {
                    ui.ctx().copy_text(m.text.clone());
                }
            });
        }
        go
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn knows_questions_about_the_screen() {
        assert!(super::about_screen("What does my Screen say?"));
        assert!(!super::about_screen("A play for the stage"));
    }
}
