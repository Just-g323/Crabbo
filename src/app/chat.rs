//! The page with a chat.

use crate::{
    App,
    look::{self, colors, num},
    mark::Marks,
    mic,
    net::{End, Installed, Source, Spot},
    pictures::{Data, Picture, SHOWN, Shared},
};
use eframe::egui::{
    self, Align, ComboBox, CornerRadius, Frame, Key, KeyboardShortcut, Label, Layout, Margin,
    Modifiers, Panel, ScrollArea, Stroke, TextEdit, Ui, Vec2,
};
use serde_json::{Value, json};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::task::AbortHandle;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Message {
    pub user: bool,
    pub text: String,
    pub pictures: Vec<Shared>,
    /// Not saved, and not sent back to the model.
    pub thinking: String,
    /// The user's files it could read for this answer.
    pub sources: Vec<Source>,
}

pub struct Run {
    number: u64,
    start: Instant,
    task: AbortHandle,
}

#[derive(Default)]
pub struct Chat {
    pub id: Option<String>,
    pub title: Option<String>,
    pub model: String,
    pub talk: Vec<Message>,
    /// The model no longer gets this many of the first messages.
    pub gone: usize,
    pub draft: String,
    /// They go with the next message.
    pub pictures: Vec<Shared>,
    pub run: Option<Run>,
    pub full: Option<End>,
    /// The chat no longer fits.
    pub over: bool,
    pub note: String,
    pub problem: Option<String>,
    /// Put the cursor in the box for the next message.
    pub focus: bool,
    pub marks: Marks,
}

impl Chat {
    pub fn opened(id: String, chat: &Value) -> Self {
        let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
        let messages = chat["messages"].as_array().into_iter().flatten();
        Self {
            id: Some(id),
            title: chat["title"].as_str().map(String::from),
            model: text(&chat["model"]),
            talk: messages
                .map(|m| Message {
                    user: m["role"] == "user",
                    sources: serde_json::from_value(m["sources"].clone()).unwrap_or_default(),
                    ..content(&m["content"])
                })
                .collect(),
            focus: true,
            ..Default::default()
        }
    }

    pub fn to_save(&mut self) -> (String, Value) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let now = now.map_or(0, |d| d.as_nanos());
        let id = self.id.get_or_insert_with(|| format!("{now:020x}")).clone();
        let first = self.talk.first().map_or("", |m| &m.text);
        let words: Vec<&str> = first.split_whitespace().collect();
        let mut short: String = words.join(" ").chars().take(80).collect();
        if short.is_empty() {
            let sound = |m: &Message| m.pictures.iter().any(|p| p.data.sound().is_some());
            short = match self.talk.first().is_some_and(sound) {
                true => "A sound".into(),
                false => "A picture".into(),
            };
        }
        let title = self.title.get_or_insert(short).clone();
        let mut messages = sent(&self.talk);
        for (to, m) in messages.iter_mut().zip(&self.talk) {
            if !m.sources.is_empty() {
                to["sources"] = json!(m.sources);
            }
        }
        (
            id,
            json!({"title": title, "model": self.model, "messages": messages}),
        )
    }

    fn mine(&self, number: u64) -> bool {
        self.run.as_ref().is_some_and(|r| r.number == number)
    }

    pub fn piece(&mut self, number: u64, text: &str, thinking: &str) {
        if self.mine(number)
            && let Some(m) = self.talk.last_mut()
        {
            m.text += text;
            m.thinking += thinking;
        }
    }

    pub fn found(&mut self, number: u64, sources: Vec<Source>) {
        if self.mine(number)
            && let Some(m) = self.talk.last_mut()
        {
            m.sources = sources;
        }
    }

    /// Ends a reply. True if there is something new to save.
    pub fn end(&mut self, number: u64, end: Result<End, String>) -> bool {
        if !self.mine(number) {
            return false;
        }
        let took = self
            .run
            .take()
            .map_or(Duration::ZERO, |r| r.start.elapsed());
        match end {
            Ok(end) => {
                let count = (end.tokens > 0).then(|| format!(", {} tokens", num(end.tokens)));
                self.note = format!("{:.1} s{}", took.as_secs_f64(), count.unwrap_or_default());
                self.full = Some(end);
                true
            }
            Err(why) => {
                self.over = why.contains("there is room for");
                self.problem = Some(why);
                self.take_back()
            }
        }
    }

    /// Puts an unanswered question back into the box. True if part of a reply stays.
    fn take_back(&mut self) -> bool {
        if self
            .talk
            .last()
            .is_some_and(|m| !m.user && !m.text.is_empty())
        {
            return true;
        }
        self.talk.pop();
        if let Some(asked) = self.talk.pop()
            && self.draft.is_empty()
            && self.pictures.is_empty()
        {
            (self.draft, self.pictures) = (asked.text, asked.pictures);
        }
        self.gone = self.gone.min(self.talk.len());
        false
    }

    /// Ends the reply being written, and keeps what is there. True if that is anything.
    pub fn stop(&mut self) -> bool {
        let Some(run) = self.run.take() else {
            return false;
        };
        run.task.abort();
        self.note = "Stopped".into();
        self.take_back()
    }

    /// How full the model's memory is, from 0 to 1, if that is known.
    pub fn part(&self) -> Option<f32> {
        if self.over {
            return Some(1.0);
        }
        let full = self.full.as_ref().filter(|f| f.room > 0)?;
        Some(full.used as f32 / full.room as f32)
    }

    /// The model no longer gets the older half, which ends before a question.
    pub fn forget(&mut self) {
        let half = self.gone + (self.talk.len() - self.gone).div_ceil(2);
        let next = self.talk.iter().skip(half).position(|m| m.user);
        self.gone = next.map_or(self.talk.len(), |n| half + n);
        (self.full, self.over, self.problem) = (None, false, None);
        self.note = "Forgotten. The memory shows again with the next reply.".into();
    }
}

fn sent(talk: &[Message]) -> Vec<Value> {
    let role = |m: &Message| if m.user { "user" } else { "assistant" };
    let content = |m: &Message| {
        if m.pictures.is_empty() {
            return json!(m.text);
        }
        let picture = |p: &Shared| match p.data.sound() {
            Some((kind, sound)) => {
                json!({"type": "input_audio", "input_audio": {"data": sound, "format": kind}})
            }
            None if p.close => {
                json!({"type": "image_url", "image_url": {"url": p.data.0, "detail": "high"}})
            }
            None => json!({"type": "image_url", "image_url": {"url": p.data.0}}),
        };
        let mut parts: Vec<Value> = m.pictures.iter().map(picture).collect();
        if !m.text.is_empty() {
            parts.push(json!({"type": "text", "text": m.text}));
        }
        json!(parts)
    };
    talk.iter()
        .map(|m| json!({"role": role(m), "content": content(m)}))
        .collect()
}

/// Reads what `sent` wrote.
fn content(saved: &Value) -> Message {
    let mut m = Message {
        text: saved.as_str().unwrap_or_default().into(),
        ..Default::default()
    };
    for part in saved.as_array().into_iter().flatten() {
        m.text += part["text"].as_str().unwrap_or_default();
        if let Some(url) = part["image_url"]["url"].as_str() {
            let close = part["image_url"]["detail"] == "high";
            m.pictures.push(Picture::with(Data(url.into()), close));
        }
        let sound = &part["input_audio"];
        if let (Some(data), Some(kind)) = (sound["data"].as_str(), sound["format"].as_str()) {
            m.pictures.push(Picture::new(Data::of_sound(kind, data)));
        }
    }
    m
}

/// Shows pictures and sounds side by side.
pub fn pictures(ui: &mut Ui, all: &[Shared], most: f32) {
    if all.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        for p in all {
            if let Some((kind, sound)) = p.data.sound() {
                let kb = num((sound.len() as u64 * 3 / 4).div_ceil(1000));
                ui.label(format!("Sound ({}, {kb} KB)", kind.to_uppercase()));
                continue;
            }
            match p.view(ui.ctx()) {
                Some(view) => {
                    let size = view.resolution_vec2();
                    let small = (most / size.max_elem()).min(1.0);
                    let shown = egui::Image::new((view.id(), size * small));
                    let shown = shown
                        .corner_radius(CornerRadius::same(6))
                        .alt_text("Picture");
                    ui.add(shown);
                }
                None => drop(ui.label(look::dim(ui, "A picture that can't be shown"))),
            }
        }
    });
}

/// The numbers in an answer, such as [2], in order and once each.
fn cited(text: &str, most: usize) -> Vec<usize> {
    let mut out: Vec<usize> = text
        .split('[')
        .skip(1)
        .filter_map(|t| t.split_once(']'))
        // Some write [1, 3].
        .flat_map(|(n, _)| n.split(','))
        .filter_map(|n| n.trim().parse().ok())
        .filter(|n| (1..=most).contains(n))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The files an answer comes from. A click opens one.
pub fn sources(ui: &mut Ui, m: &Message) {
    if m.sources.is_empty() {
        return;
    }
    let used = cited(&m.text, m.sources.len());
    let (title, mut shown): (_, Vec<(Option<usize>, &Source)>) = match used.is_empty() {
        false => {
            let used = used.iter().map(|n| (Some(*n), &m.sources[n - 1]));
            ("From your files:", used.collect())
        }
        true => {
            let all = m.sources.iter().map(|s| (None, s));
            ("Looked in, without naming one:", all.collect())
        }
    };
    if used.is_empty() {
        shown.dedup_by_key(|(_, s)| s.path.clone());
    }
    ui.label(look::dim(ui, title));
    ui.horizontal_wrapped(|ui| {
        for (n, s) in shown {
            let number = n.map(|n| format!("[{n}] ")).unwrap_or_default();
            let page = match s.page {
                p if p > 0 && n.is_some() => format!(", page {p}"),
                _ => String::new(),
            };
            let button = egui::Button::new(format!("{number}{}{page}", s.file)).small();
            if ui.add(button).on_hover_text(&s.path).clicked() {
                crate::place::open_file(std::path::Path::new(&s.path));
            }
        }
    });
}

/// Whether a model is for chats, by its name. Others turn text into numbers.
pub fn talks(model: &str) -> bool {
    let name = model.to_lowercase();
    !["embed", "bge-", "minilm"].iter().any(|w| name.contains(w))
}

/// A model's name without where it comes from.
pub fn short(model: &str) -> &str {
    let own = model.strip_prefix("local/").unwrap_or(model);
    own.strip_prefix("ollama/").unwrap_or(own)
}

impl App {
    pub fn send(&mut self) {
        let text = self.chat.draft.trim().to_string();
        let ready = self.chat.run.is_none() && !self.chat.model.is_empty();
        let empty = text.is_empty() && self.chat.pictures.is_empty();
        if self.status.is_err() && !empty {
            // It goes out as soon as Crabbo is on.
            self.waiting = self.turning || !self.seen;
        }
        if empty || !ready || self.status.is_err() {
            return;
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let number = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let chat = &mut self.chat;
        chat.draft.clear();
        chat.note.clear();
        (chat.problem, chat.over) = (None, false);
        chat.talk.push(Message {
            user: true,
            text,
            pictures: std::mem::take(&mut chat.pictures),
            ..Default::default()
        });
        let messages = sent(&chat.talk[chat.gone..]);
        chat.talk.push(Message::default());
        let files = self.files
            && self
                .status
                .as_ref()
                .is_ok_and(|s| s.files.as_ref().is_some_and(|f| !f.folders.is_empty()));
        chat.run = Some(Run {
            number,
            start: Instant::now(),
            task: self
                .net
                .say(number, &chat.model, messages, files, self.small),
        });
        chat.focus = true;
    }

    pub fn chat_page(&mut self, ui: &mut Ui) {
        self.which(ui);
        ui.add_space(4.0);
        Panel::bottom("write")
            .frame(Frame::new().inner_margin(Margin::symmetric(0, 8)))
            .show_separator_line(false)
            .show(ui, |ui| look::column(ui, |ui| self.write(ui)));
        if self.chat.talk.is_empty() {
            ui.vertical_centered(|ui| {
                ui.add_space(ui.available_height() * 0.3);
                ui.image((self.crab.id(), Vec2::splat(96.0)));
                ui.heading("What can I help with?");
                if self.chat.model.is_empty() {
                    ui.label(look::dim(ui, "Install a model on the Models page first."));
                }
            });
            return;
        }
        ScrollArea::vertical()
            .auto_shrink(false)
            .stick_to_bottom(true)
            .id_salt(&self.chat.id)
            .show(ui, |ui| look::column(ui, |ui| self.talk(ui)));
    }

    /// The choice of model.
    fn which(&mut self, ui: &mut Ui) {
        let Ok(status) = &self.status else {
            return;
        };
        let busy = self.chat.run.is_some();
        let model = &mut self.chat.model;
        ui.add_enabled_ui(!busy, |ui| {
            let menu = ComboBox::from_id_salt("model")
                .selected_text(short(model).to_string())
                .width(320.0)
                .truncate()
                .show_ui(ui, |ui| {
                    for name in status.aliases.keys() {
                        ui.selectable_value(model, name.clone(), name);
                    }
                    for p in status.providers.iter().filter(|p| p.online) {
                        let from = match p.name.as_str() {
                            "local" => "Crabbo's own engine",
                            other => other,
                        };
                        if !p.models.is_empty() {
                            ui.label(look::dim(ui, from));
                        }
                        for m in &p.models {
                            let name = format!("{}/{m}", p.name);
                            let text = m.strip_prefix("ollama/").unwrap_or(m);
                            ui.selectable_value(model, name, text);
                        }
                    }
                });
            look::named(&menu.response, "Model");
        });
    }

    fn talk(&mut self, ui: &mut Ui) {
        let c = colors(ui);
        let wide = ui.available_width();
        let chat = &mut self.chat;
        let last = chat.talk.len() - 1;
        for (i, m) in chat.talk.iter().enumerate() {
            if i == chat.gone && i > 0 {
                ui.separator();
                let text = "The model has forgotten everything above this line.";
                ui.label(look::dim(ui, text));
            }
            ui.push_id(i, |ui| {
                if m.user {
                    ui.with_layout(Layout::top_down(Align::Max), |ui| {
                        ui.set_max_width(wide);
                        Frame::new()
                            .fill(c.line)
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 8))
                            .show(ui, |ui| {
                                ui.set_max_width(wide * 0.75);
                                pictures(ui, &m.pictures, SHOWN);
                                if !m.text.is_empty() {
                                    ui.add(Label::new(&m.text).halign(Align::Min));
                                }
                            });
                    });
                    return;
                }
                ui.set_max_width(wide);
                let writing = chat.run.is_some() && i == last;
                if !m.thinking.is_empty() {
                    let title = match writing && m.text.is_empty() {
                        true => "Thinking",
                        false => "What it thought",
                    };
                    egui::CollapsingHeader::new(look::dim(ui, title))
                        .id_salt("thinking")
                        .show(ui, |ui| ui.label(look::dim(ui, m.thinking.trim())));
                }
                if writing && m.text.is_empty() {
                    ui.spinner();
                    return;
                }
                chat.marks.show(ui, i, &m.text);
                if !writing {
                    sources(ui, m);
                    let copy = egui::Button::new(look::dim(ui, "Copy")).stroke(Stroke::NONE);
                    if ui.add(copy).clicked() {
                        ui.ctx().copy_text(m.text.clone());
                    }
                }
            });
            ui.add_space(6.0);
        }
        if chat.gone == chat.talk.len() {
            ui.separator();
            let text = "The model has forgotten everything above this line.";
            ui.label(look::dim(ui, text));
        }
    }

    /// The box for the next message, with what goes with it.
    fn write(&mut self, ui: &mut Ui) {
        let c = colors(ui);
        if let Some(Err(why)) = self.said.get(&Spot::Chats) {
            ui.label(look::bad(ui, why));
        }
        if let Some(why) = self.chat.problem.as_ref().filter(|_| !self.chat.over) {
            ui.label(look::bad(ui, why));
        }
        self.memory(ui);
        self.blind(ui);
        let (mut send, mut stop, mut talk) = (false, false, false);
        Frame::new()
            .fill(c.panel)
            .stroke(Stroke::new(1.0, c.line))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                self.added(ui);
                let id = egui::Id::unique("message");
                let key = KeyboardShortcut::new(Modifiers::SHIFT, Key::Enter);
                let lines = self.chat.draft.lines().count().clamp(2, 8);
                ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                    let edit = TextEdit::multiline(&mut self.chat.draft)
                        .id(id)
                        .hint_text("Ask something")
                        .frame(Frame::NONE)
                        .background_color(c.panel)
                        .return_key(key)
                        .desired_rows(lines)
                        .desired_width(f32::INFINITY);
                    let edit = ui.add(edit);
                    look::named(&edit, "Message");
                    if std::mem::take(&mut self.chat.focus) {
                        edit.request_focus();
                    }
                    send = edit.has_focus()
                        && ui.input(|i| i.key_pressed(Key::Enter) && !i.modifiers.shift);
                });
                ui.horizontal(|ui| {
                    let tip = "You can also drop files on the window, or paste a picture";
                    if ui
                        .button("Add picture or sound")
                        .on_hover_text(tip)
                        .clicked()
                    {
                        self.net.choose_pictures();
                    }
                    self.files_switch(ui);
                    ui.label(look::dim(ui, &self.chat.note));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if self.chat.run.is_some() {
                            stop = ui.button("Stop").clicked();
                        } else if self.mic.is_some() {
                            self.listening(ui);
                        } else {
                            let empty =
                                self.chat.draft.trim().is_empty() && self.chat.pictures.is_empty();
                            let ready = self.status.is_ok() && !empty;
                            send |= look::main_button(ui, ready, "Send").clicked();
                            talk = self.talk_button(ui);
                        }
                    });
                });
            });
        if talk {
            self.speak();
        }
        if send && self.mic.is_some() {
            self.spoken();
        } else if send {
            self.send();
        }
        if stop && self.chat.stop() {
            self.keep();
        }
    }

    /// Turns asking about the user's files on and off, if there are any.
    pub fn files_switch(&mut self, ui: &mut Ui) {
        if self.has_files() {
            let mut on = self.files;
            let tip = "Look for the answer in the folders on the Files page";
            let switch = ui.checkbox(&mut on, "My files").on_hover_text(tip);
            if switch.changed() {
                self.use_files(on);
            }
        }
    }

    pub fn talk_button(&self, ui: &mut Ui) -> bool {
        let talk = ui.button("Talk");
        talk.on_hover_text("Speak instead of typing").clicked()
    }

    /// Turns the microphone on, if the model can listen.
    pub fn speak(&mut self) {
        self.deaf = self.lacks(true).is_some();
        if self.deaf {
            return;
        }
        self.chat.problem = None;
        match mic::Recording::start() {
            Ok(mic) => self.mic = Some(mic),
            Err(why) => self.chat.problem = Some(why),
        }
    }

    /// Sends what was said, with what is written.
    pub fn spoken(&mut self) {
        let Some(mic) = self.mic.take() else { return };
        self.add(mic.done(), false);
        if self.chat.problem.is_none() {
            self.send();
        }
    }

    /// What there is to see while the user speaks, from the right.
    pub fn listening(&mut self, ui: &mut Ui) {
        let Some(mic) = &self.mic else { return };
        let c = colors(ui);
        ui.ctx().request_repaint_after(Duration::from_millis(60));
        let (over, took, loud) = (mic.over(), mic.took().as_secs(), mic.loud());
        let send = look::main_button(ui, true, "Send").clicked();
        let cancel = ui.button("Cancel").clicked();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(60.0, 6.0), egui::Sense::hover());
        ui.painter()
            .rect_filled(rect, CornerRadius::same(3), c.line);
        let mut full = rect;
        // Speech is seldom near the loudest there is.
        full.set_width(rect.width() * loud.sqrt().min(1.0));
        ui.painter()
            .rect_filled(full, CornerRadius::same(3), c.accent);
        let text = format!("Listening {}:{:02}", took / 60, took % 60);
        let text = ui.label(look::dim(ui, text));
        text.on_hover_text(mic.name());
        if cancel {
            self.mic = None;
        } else if send || over {
            self.spoken();
        }
    }

    /// The pictures and sounds that go with the next message.
    pub fn added(&mut self, ui: &mut Ui) {
        if self.chat.pictures.is_empty() {
            return;
        }
        let mut gone = None;
        ui.horizontal_wrapped(|ui| {
            for (i, p) in self.chat.pictures.iter().enumerate() {
                ui.vertical(|ui| {
                    pictures(ui, std::slice::from_ref(p), 72.0);
                    if ui.small_button("Remove").clicked() {
                        gone = Some(i);
                    }
                });
            }
        });
        if let Some(i) = gone {
            self.chat.pictures.remove(i);
        }
    }

    /// Nothing if the model can listen (or look at pictures), or if that isn't known.
    /// Otherwise the best one here that can, if there is one.
    pub fn lacks(&self, sound: bool) -> Option<Option<String>> {
        let engine = self.status.as_ref().ok()?.engine.as_ref()?;
        let own = self.chat.model.strip_prefix("local/")?;
        let can = |m: &&Installed| if sound { m.hears } else { m.sees };
        let all = engine.installed.iter();
        if all.clone().any(|m| m.name == own && can(&m)) {
            return None;
        }
        // One that is loaded is there at once. Otherwise the largest that fits on
        // the card well.
        let loaded = engine.status.loaded.as_ref();
        let loaded = all.clone().find(|m| can(m) && Some(&m.name) == loaded);
        let card = engine
            .status
            .memory
            .as_ref()
            .map_or(8_000_000_000, |m| m.total);
        let known = |m: &Installed| {
            let mut names = ["gemma", "qwen", "lfm"].iter();
            names.any(|n| short(&m.name).to_lowercase().contains(n))
        };
        let good = all.clone().filter(|m| can(m) && m.bytes < card / 10 * 7);
        let good = good.max_by_key(|m| (m.bytes, m.made.is_none() && known(m)));
        let best = loaded.or(good).or(all.clone().find(can));
        Some(best.map(|m| format!("local/{}", m.name)))
    }

    /// Says beforehand that the model can't look at the pictures, or can't listen.
    /// True if there was something to say.
    pub fn blind(&mut self, ui: &mut Ui) -> bool {
        let mut said = false;
        for (sound, what, usual) in [
            (
                false,
                "look at pictures",
                "Gemma 3 4B, Gemma 4, Qwen 3.5 or LFM3 Omni",
            ),
            (true, "listen", "Gemma 4 E4B or LFM3 Omni"),
        ] {
            let mut files = self.chat.pictures.iter();
            let needs = files.any(|p| p.data.sound().is_some() == sound) || (sound && self.deaf);
            let Some(other) = self.lacks(sound).filter(|_| needs) else {
                continue;
            };
            said = true;
            ui.horizontal_wrapped(|ui| match other {
                Some(other) => {
                    ui.label(look::bad(ui, format!("This model can't {what}.")));
                    if ui.button(format!("Use {}", short(&other))).clicked() {
                        self.choose(other);
                    }
                }
                None => {
                    let text = format!(
                        "This model can't {what}. Install one that can on the Models page, such as {usual}."
                    );
                    ui.label(look::bad(ui, text));
                }
            });
        }
        said
    }

    /// How full the model's memory is.
    fn memory(&mut self, ui: &mut Ui) {
        let Some(part) = self.chat.part() else { return };
        let c = colors(ui);
        let nearly = part >= 0.8;
        let cut = self.chat.full.as_ref().is_some_and(|f| f.cut);
        let more = match () {
            _ if self.chat.over => {
                "The chat no longer fits in the model's memory. Nothing was cut. Forget the oldest messages, then send again."
            }
            _ if cut && part >= 0.99 => "The reply stopped because the memory is full.",
            _ if nearly => "Almost full. Nothing gets cut, but soon there is no room for a reply.",
            _ => "",
        };
        let count = match &self.chat.full {
            Some(f) if !self.chat.over => {
                let (used, room) = (num(f.used), num(f.room));
                format!(
                    "Chat memory: {used} of {room} tokens ({:.0}%). ",
                    part * 100.0
                )
            }
            _ => String::new(),
        };
        let color = if nearly { c.bad } else { c.accent };
        look::bar(ui, part, color);
        ui.horizontal_wrapped(|ui| {
            let text = format!("{count}{more}");
            ui.label(match nearly {
                true => look::bad(ui, text),
                false => look::dim(ui, text),
            });
            let some = self.chat.talk.len() - self.chat.gone > 1 && self.chat.run.is_none();
            if nearly && some && ui.button("Forget the oldest messages").clicked() {
                self.chat.forget();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn finds_the_numbers_of_sources() {
        let text = "It is [2]. Also [1, 3], [9], [x] and [2](link).";
        assert_eq!(super::cited(text, 3), [1, 2, 3]);
        assert!(super::cited("none [", 3).is_empty());
    }
}
