//! The Crabbo app: a window for chats, models and settings, drawn in Rust.
//!
//! It talks to the gateway as any other app does, so closing it leaves models and
//! other apps alone.
#![windows_subsystem = "windows"]

mod ask;
mod chat;
#[cfg(windows)]
#[path = "../keys.rs"]
mod keys;
mod look;
mod mark;
mod mic;
mod net;
#[cfg(windows)]
mod only;
mod pages;
mod pictures;
#[path = "../place.rs"]
mod place;
#[cfg(windows)]
mod screen;
#[cfg(test)]
mod tests;

use chat::Chat;
use eframe::egui::{
    self, Button, CentralPanel, Context, Frame, IconData, Margin, Panel, RichText, ScrollArea,
    Stroke, Ui, Vec2, ViewportBuilder,
};
use net::{Found, Net, News, Saved, Spot, Status, Version};
use pictures::Picture;
use std::{
    collections::{HashMap, HashSet},
    sync::atomic::Ordering::Relaxed,
};

#[derive(Clone, Copy, PartialEq)]
pub enum Page {
    Chat,
    Models,
    Files,
    Settings,
}

/// Something that is only done after a second click.
pub enum Sure {
    Chat {
        id: String,
        title: String,
    },
    Model {
        name: String,
        bytes: u64,
    },
    /// One that the user made.
    Own(String),
    Off,
}

/// A model of the user's own that is being made or changed.
#[derive(Default)]
pub struct Making {
    pub name: String,
    pub from: String,
    pub system: String,
    pub temperature: Option<f64>,
    /// It is there already.
    pub old: bool,
}

pub struct App {
    net: Net,
    page: Page,
    /// Why there is no status, if the gateway doesn't answer.
    status: Result<Box<Status>, String>,
    /// It has answered since the app opened.
    seen: bool,
    /// It is being turned on or off.
    turning: bool,
    saved: Saved,
    chat: Chat,
    said: HashMap<Spot, Result<String, String>>,
    sure: Option<Sure>,
    // The page with the models.
    making: Option<Making>,
    install: String,
    words: String,
    fitting: bool,
    searching: bool,
    found: Option<Vec<Found>>,
    /// None until it was asked for.
    advice: Option<Result<Vec<Found>, String>>,
    advised: bool,
    versions: HashMap<String, Result<Vec<Version>, String>>,
    asked: HashSet<String>,
    /// The new address being written, on the page with the settings.
    address: Option<String>,
    crab: egui::TextureHandle,
    // The small window for a quick question.
    small: bool,
    /// How high it is.
    high: f32,
    /// The list of models is open in it.
    choosing: bool,
    /// The screen the user was at when it opened.
    #[cfg(windows)]
    screen: screen::Screen,
    was_focused: bool,
    /// The chat to go on with in the app, once it is saved.
    going: Option<String>,
    /// A question that waits for the gateway to be on.
    waiting: bool,
    /// The microphone, while the user speaks.
    mic: Option<mic::Recording>,
    /// All there are and the automatic one, once the settings were opened.
    mics: Option<(Vec<mic::Mic>, Option<mic::Mic>)>,
    /// The user wants to speak, but the model can't listen.
    deaf: bool,
    /// Questions are about the user's files.
    files: bool,
}

const CRAB: &[u8] = include_bytes!("../crab.ico");

/// The largest picture in the icon.
fn crab() -> IconData {
    let picture = image::load_from_memory(CRAB)
        .expect("the icon is whole")
        .to_rgba8();
    IconData {
        width: picture.width(),
        height: picture.height(),
        rgba: picture.into_raw(),
    }
}

impl App {
    pub fn new(ctx: &Context, fixed: Option<String>) -> Self {
        look::dress(ctx);
        let icon = crab();
        let size = [icon.width as usize, icon.height as usize];
        let picture = egui::ColorImage::from_rgba_unmultiplied(size, &icon.rgba);
        let smooth =
            egui::TextureOptions::LINEAR.with_mipmap_mode(Some(egui::TextureFilter::Linear));
        let net = Net::new(ctx, fixed);
        net.chats();
        Self {
            net,
            page: Page::Chat,
            status: Err(String::new()),
            seen: false,
            turning: false,
            saved: Saved::default(),
            chat: Chat::default(),
            said: HashMap::new(),
            sure: None,
            making: None,
            install: String::new(),
            words: String::new(),
            fitting: true,
            searching: false,
            found: None,
            advice: None,
            advised: false,
            versions: HashMap::new(),
            asked: HashSet::new(),
            address: None,
            crab: ctx.load_texture("crab", picture, smooth),
            small: false,
            high: ask::LOW,
            choosing: false,
            #[cfg(windows)]
            screen: screen::Screen::in_use(),
            was_focused: false,
            going: None,
            waiting: false,
            mic: None,
            mics: None,
            deaf: false,
            files: place::note("files").is_some_and(|f| f == "on"),
        }
    }

    fn turn(&mut self, on: bool) {
        self.turning = true;
        self.said.remove(&Spot::Settings);
        self.net.turn(on);
    }

    /// Takes in what arrived since the last time.
    fn listen(&mut self) {
        while let Ok(news) = self.net.news.try_recv() {
            match news {
                News::Status(now) => {
                    let back = now.is_ok() && self.status.is_err();
                    let first = !std::mem::replace(&mut self.seen, true);
                    // Opening the app is a reason to turn the gateway on. When it is
                    // turned off later, that is on purpose.
                    if first && now.is_err() && !cfg!(test) {
                        self.turn(true);
                    }
                    self.status = now;
                    if back {
                        self.net.chats();
                    }
                    self.pick();
                    if self.status.is_ok() && std::mem::take(&mut self.waiting) {
                        self.send();
                    }
                }
                News::Chats(saved) => {
                    self.saved = saved;
                    self.pick();
                }
                News::Opened(id, chat) => {
                    if self.chat.run.is_none() {
                        self.chat = Chat::opened(id, &chat);
                        self.page = Page::Chat;
                        self.pick();
                    }
                }
                News::Piece {
                    run,
                    text,
                    thinking,
                } => self.chat.piece(run, &text, &thinking),
                News::Sources(run, found) => self.chat.found(run, found),
                News::End(run, end) => {
                    if self.chat.end(run, end) && !self.small {
                        self.keep();
                    }
                    self.net.refresh();
                }
                News::Found(found) => {
                    self.searching = false;
                    match found {
                        Ok(found) => {
                            self.found = Some(found);
                            self.said.remove(&Spot::Install);
                        }
                        Err(e) => drop(self.said.insert(Spot::Install, Err(e))),
                    }
                }
                News::Advice(advice) => self.advice = Some(advice),
                News::Versions(name, list) => drop(self.versions.insert(name, list)),
                News::Picture(data) => self.add(data, false),
                News::Screen(data) => self.add(data, true),
                News::Said(spot, said) => {
                    if spot == Spot::Settings {
                        self.turning = false;
                    }
                    if spot == Spot::Files && said.is_ok() {
                        self.use_files(true);
                    }
                    if spot == Spot::Make && said.is_ok() {
                        self.making = None;
                    }
                    self.said.insert(spot, said);
                }
            }
        }
    }

    /// A picture or sound that goes with the next message.
    fn add(&mut self, data: Result<pictures::Data, String>, close: bool) {
        match data {
            Ok(data) => {
                self.chat.problem = None;
                self.chat.pictures.push(Picture::with(data, close));
                self.chat.focus = true;
            }
            Err(why) => self.chat.problem = Some(why),
        }
    }

    /// Every model a chat can use.
    fn models(&self) -> Vec<String> {
        let Ok(s) = &self.status else { return vec![] };
        let theirs = s.providers.iter().filter(|p| p.online);
        let theirs = theirs.flat_map(|p| p.models.iter().map(|m| format!("{}/{m}", p.name)));
        s.aliases.keys().cloned().chain(theirs).collect()
    }

    fn use_files(&mut self, on: bool) {
        self.files = on;
        if !cfg!(test) {
            let _ = place::set_note("files", if on { "on" } else { "off" });
        }
    }

    /// Whether there are files to ask about.
    fn has_files(&self) -> bool {
        let files = self.status.as_ref().ok().and_then(|s| s.files.as_ref());
        files.is_some_and(|f| !f.folders.is_empty())
    }

    /// Uses a model from now on. The small window has a choice of its own.
    fn choose(&mut self, model: String) {
        if self.small && !cfg!(test) {
            let _ = place::set_note("quick_model", &model);
        }
        self.chat.model = model;
        self.deaf = false;
    }

    /// Chooses a model for a new chat: the one used last, or the first there is.
    fn pick(&mut self) {
        let models = self.models();
        if models.is_empty() || models.contains(&self.chat.model) {
            return;
        }
        let there = |m: &String| models.contains(m);
        let own = place::note("quick_model").filter(|_| self.small);
        let last = self.saved.chats.iter().find_map(|c| c.model.clone());
        let last = own.filter(there).or(last.filter(there));
        let first = models.iter().find(|m| chat::talks(m)).cloned();
        self.chat.model = last.or(first).unwrap_or_default();
    }

    fn keep(&mut self) {
        if self.saved.on && !self.chat.talk.is_empty() {
            let (id, chat) = self.chat.to_save();
            self.net.keep(&id, Some(chat));
        }
    }

    fn fresh(&mut self) {
        let model = std::mem::take(&mut self.chat.model);
        self.chat = Chat {
            model,
            focus: true,
            ..Default::default()
        };
        self.page = Page::Chat;
    }

    /// Opens the chat that the small window or another start of the app asked for.
    fn asked_for(&mut self) {
        let note = place::beside("crabbo-app.open");
        if let Ok(id) = std::fs::read_to_string(&note) {
            let _ = std::fs::remove_file(note);
            self.net.chats();
            self.net.open(id.trim());
        }
    }

    /// The left side: chats, and the way to the other pages.
    fn side(&mut self, ui: &mut Ui) {
        let c = look::colors(ui);
        let busy = self.chat.run.is_some();
        ui.horizontal(|ui| {
            ui.image((self.crab.id(), Vec2::splat(28.0)));
            ui.label(look::strong("Crabbo").size(20.0));
        });
        ui.add_space(6.0);
        let wide = Vec2::new(ui.available_width(), 34.0);
        let new = Button::new("New chat").min_size(wide);
        let wait = "Wait for the reply, or stop it first";
        if ui
            .add_enabled(!busy, new)
            .on_disabled_hover_text(wait)
            .clicked()
        {
            self.fresh();
        }
        Panel::bottom("ways")
            .frame(Frame::new().inner_margin(Margin::symmetric(0, 8)))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                for (page, name) in [
                    (Page::Chat, "Chat"),
                    (Page::Models, "Models"),
                    (Page::Files, "Files"),
                    (Page::Settings, "Settings"),
                ] {
                    if self.way(ui, self.page == page, name) {
                        self.page = page;
                    }
                }
                ui.add_space(4.0);
                let state = match &self.status {
                    Ok(_) => RichText::new("Crabbo is on").color(c.good),
                    Err(_) if self.turning || !self.seen => {
                        RichText::new("One moment").color(c.dim)
                    }
                    Err(_) => RichText::new("Crabbo is off").color(c.bad),
                };
                ui.label(state.small());
            });
        ui.add_space(6.0);
        if !self.saved.chats.is_empty() {
            ui.label(look::dim(ui, "Saved chats"));
        }
        ui.spacing_mut().item_spacing.y = 2.0;
        let (mut open, mut delete) = (None, None);
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            for chat in &self.saved.chats {
                let title = chat.title.as_deref().unwrap_or("Chat");
                let here = self.chat.id.as_deref() == Some(&chat.id);
                let shown = here && self.page == Page::Chat;
                let row = Self::row(ui, shown, title, !busy);
                if row.clicked() {
                    open = Some(chat.id.clone());
                }
                row.context_menu(|ui| {
                    if ui.button("Delete chat").clicked() {
                        delete = Some((chat.id.clone(), title.to_string()));
                        ui.close();
                    }
                });
            }
        });
        if let Some(id) = open {
            self.net.open(&id);
        }
        if let Some((id, title)) = delete {
            self.sure = Some(Sure::Chat { id, title });
        }
    }

    fn row(ui: &mut Ui, chosen: bool, text: &str, on: bool) -> egui::Response {
        let c = look::colors(ui);
        let button = Button::new(text)
            .fill(if chosen { c.line } else { c.panel })
            .stroke(Stroke::NONE)
            .truncate()
            .right_text("")
            .min_size(Vec2::new(ui.available_width(), 30.0));
        ui.add_enabled(on, button)
    }

    fn way(&self, ui: &mut Ui, chosen: bool, name: &str) -> bool {
        Self::row(ui, chosen, name, true).clicked()
    }

    /// What there is to see while the gateway is off.
    fn off(&mut self, ui: &mut Ui) {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.3);
            ui.image((self.crab.id(), Vec2::splat(96.0)));
            ui.add_space(8.0);
            if self.turning || !self.seen {
                ui.label("One moment");
                ui.spinner();
                return;
            }
            ui.heading("Crabbo is off");
            if let Some(Err(why)) = self.said.get(&Spot::Settings) {
                ui.label(look::bad(ui, why));
            }
            if look::main_button(ui, true, "Turn on").clicked() {
                self.turn(true);
            }
        });
    }

    /// Asks before something that can't be undone.
    fn ask(&mut self, ctx: &Context) {
        let Some(sure) = &self.sure else { return };
        let (question, yes) = match sure {
            Sure::Chat { title, .. } => (format!("Delete the chat \"{title}\"?"), "Delete"),
            Sure::Model { name, bytes } => {
                let size = look::gb(*bytes);
                let q = format!("Delete {name}? This removes the {size} file from your PC.");
                (q, "Delete")
            }
            Sure::Own(name) => {
                let q = format!(
                    "Delete {name}? Its instructions and settings go. The model it is made from stays."
                );
                (q, "Delete")
            }
            Sure::Off => {
                let q = "Turn Crabbo off? Apps that use it stop getting answers until you turn it on again.";
                (q.to_string(), "Turn off")
            }
        };
        let mut answer = None;
        let frame = Frame::popup(&ctx.global_style()).inner_margin(Margin::same(20));
        let shown = egui::Modal::new(egui::Id::unique("sure"))
            .frame(frame)
            .show(ctx, |ui| {
                ui.set_width(340.0);
                ui.label(question);
                ui.add_space(8.0);
                look::right(ui, |ui| {
                    if look::main_button(ui, true, yes).clicked() {
                        answer = Some(true);
                    }
                    if ui.button("Cancel").clicked() {
                        answer = Some(false);
                    }
                });
            });
        if shown.should_close() {
            answer = answer.or(Some(false));
        }
        let Some(answer) = answer else { return };
        let sure = self.sure.take();
        match sure {
            _ if !answer => {}
            Some(Sure::Chat { id, .. }) => {
                self.net.keep(&id, None);
                if self.chat.id.as_deref() == Some(&id) && self.chat.run.is_none() {
                    self.fresh();
                }
            }
            Some(Sure::Model { name, .. } | Sure::Own(name)) => {
                let body = serde_json::json!({"model": name});
                let done = format!("Deleted {name}");
                self.net
                    .change(Spot::Install, "/api/engine/remove", body, &done);
            }
            Some(Sure::Off) => self.turn(false),
            None => {}
        }
    }

    /// Pictures that were copied go with the next message.
    pub fn pasted(&self, ctx: &Context) {
        let copied: Vec<_> = ctx.input(|i| {
            let events = i.raw.events.iter();
            let picture = |e: &egui::Event| match e {
                egui::Event::PasteImage(p) => Some(p.clone()),
                _ => None,
            };
            events.filter_map(picture).collect()
        });
        for picture in copied {
            self.net.pictures(move || vec![pictures::pasted(&picture)]);
        }
    }

    pub fn show(&mut self, ui: &mut Ui) {
        self.listen();
        let ctx = ui.ctx().clone();
        let focused = ctx.input(|i| i.focused);
        self.net.watched.store(focused, Relaxed);
        if focused && !std::mem::replace(&mut self.was_focused, focused) {
            self.net.refresh();
            // Another may be plugged in by now.
            self.mics = None;
            self.asked_for();
        }
        self.was_focused = focused;
        let c = look::colors(ui);
        Panel::left("side")
            .exact_size(240.0)
            .resizable(false)
            .frame(Frame::new().fill(c.panel).inner_margin(Margin::same(12)))
            .show(ui, |ui| self.side(ui));
        let room = Frame::new().fill(c.back).inner_margin(Margin::same(16));
        CentralPanel::default().frame(room).show(ui, |ui| {
            // An opened chat can still be read while the gateway is off.
            match (self.page, self.status.is_ok()) {
                (_, false) if self.chat.talk.is_empty() || self.page != Page::Chat => self.off(ui),
                (Page::Chat, _) => self.chat_page(ui),
                (Page::Models, _) => self.models_page(ui),
                (Page::Files, _) => self.files_page(ui),
                (Page::Settings, _) => self.settings_page(ui),
            }
        });
        self.ask(&ctx);
        self.dropped(&ctx);
        if self.page == Page::Chat {
            self.pasted(&ctx);
        }
    }

    /// A folder or model file dropped on the window is used from then on. A picture
    /// or sound goes with the next message.
    fn dropped(&mut self, ctx: &Context) {
        let files = ctx.input(|i| i.raw.dropped_files.clone());
        for path in files.into_iter().map(|f| f.path().to_path_buf()) {
            let model = path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if path.is_dir() || model {
                self.net.add_folder(path.to_string_lossy().into_owned());
                self.page = Page::Models;
            } else if pictures::fits(&path) {
                self.net.pictures(move || vec![pictures::open(&path)]);
                self.page = Page::Chat;
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        match self.small {
            true => self.ask_window(ui),
            false => self.show(ui),
        }
    }
}

fn main() -> eframe::Result {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let small = words.first().is_some_and(|w| w == "--ask");
    if let [how, id] = &words[..]
        && how == "--chat"
    {
        let _ = std::fs::write(place::beside("crabbo-app.open"), id);
    }
    let title = if small { ask::TITLE } else { "Crabbo" };
    // Before our own window is the one in front.
    #[cfg(windows)]
    let screen = screen::Screen::in_use();
    #[cfg(windows)]
    if !only::first(title) {
        return Ok(());
    }
    let mut window = match small {
        true => ask::window(),
        false => ViewportBuilder::default()
            .with_title(title)
            .with_inner_size([1080.0, 720.0])
            .with_min_inner_size([680.0, 420.0]),
    };
    // For tests: a real window that nobody sees and that takes no keys.
    let unseen = std::env::var_os("CRABBO_UNSEEN").is_some();
    if unseen {
        window = window
            .with_position([-9000.0, 0.0])
            .with_active(false)
            .with_taskbar(false);
    }
    let options = eframe::NativeOptions {
        viewport: window.with_icon(crab()),
        centered: !unseen,
        ..Default::default()
    };
    let app = move |cc: &eframe::CreationContext| {
        let mut app = App::new(&cc.egui_ctx, None);
        app.small = small;
        #[cfg(windows)]
        (app.screen = screen);
        app.chat.focus = true;
        app.asked_for();
        Ok(Box::new(app) as Box<dyn eframe::App>)
    };
    eframe::run_native(title, options, Box::new(app))
}
