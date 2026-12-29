//! The pages with the models and the settings.

use crate::{
    App, Making, Sure,
    look::{self, card, colors, gb, num},
    mic,
    net::Spot,
    place,
};
use eframe::egui::{
    self, Align, CollapsingHeader, ComboBox, Key, Label, Layout, RichText, ScrollArea, TextEdit, Ui,
};
use serde_json::json;

/// Whether a model fits, in words.
fn fits(ui: &mut Ui, place: &str) {
    let c = colors(ui);
    let (color, text) = match place {
        "card" => (c.good, "Fits on your card"),
        "ram" => (c.dim, "Partly in RAM, slower"),
        "no" => (c.bad, "Too big"),
        _ => return,
    };
    ui.label(RichText::new(text).small().color(color));
}

fn count(n: u64) -> String {
    match n {
        10_000_000_000.. => format!("{:.0}B", n as f64 / 1e9),
        1_000_000_000.. => format!("{:.1}B", n as f64 / 1e9),
        _ => format!("{}M", n / 1_000_000),
    }
}

/// How freely a model chooses its words.
const WAYS: [(&str, Option<f64>); 4] = [
    ("As its makers chose", None),
    ("Exact, for facts and code", Some(0.2)),
    ("Balanced", Some(0.7)),
    ("Creative, for stories", Some(1.0)),
];

fn way(temperature: Option<f64>) -> String {
    let known = WAYS.iter().find(|(_, t)| *t == temperature);
    match (known, temperature) {
        (Some((name, _)), _) => name.to_string(),
        (_, t) => format!("Temperature {}", t.unwrap_or_default()),
    }
}

/// One line with things on the left and on the right.
fn line(ui: &mut Ui, name: &str, right: impl FnOnce(&mut Ui)) {
    look::right(ui, |ui| {
        right(ui);
        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
            ui.add(Label::new(name).truncate());
        });
    });
}

impl App {
    fn told(&self, ui: &mut Ui, spot: Spot) {
        match self.said.get(&spot) {
            Some(Ok(done)) if !done.is_empty() => drop(ui.label(look::dim(ui, done))),
            Some(Err(why)) => drop(ui.label(look::bad(ui, why))),
            _ => {}
        }
    }

    fn pull(&mut self, name: &str) {
        let done = "Progress shows on this page. Downloads carry on if you close the app.";
        let body = json!({"model": name});
        self.net
            .change(Spot::Install, "/api/engine/pull", body, done);
    }

    pub fn models_page(&mut self, ui: &mut Ui) {
        ui.heading("Models");
        let engine = self.status.as_ref().ok().and_then(|s| s.engine.clone());
        let Some(engine) = engine else {
            ui.label("Crabbo's own engine is turned off in gateway.toml.");
            return;
        };
        if !std::mem::replace(&mut self.advised, true) {
            self.net.advice();
        }
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            self.advice(ui);
            card(ui, |ui| {
                ui.label(look::strong("Find a model"));
                self.finder(ui);
            });
            let running = |state: &str| !matches!(state, "finished" | "stopped");
            let pulls: Vec<_> = engine
                .pulls
                .iter()
                .filter(|(_, p)| running(&p.state))
                .collect();
            if !pulls.is_empty() {
                card(ui, |ui| {
                    ui.label(look::strong("Downloads"));
                    for (name, p) in pulls {
                        let moving = p.state == "downloading";
                        line(ui, name, |ui| {
                            if moving && ui.button("Stop").clicked() {
                                let body = json!({"model": name});
                                let path = "/api/engine/cancel";
                                self.net.change(Spot::Install, path, body, "Stopped");
                            }
                            let text = match moving {
                                true => format!("{} of {}", gb(p.done), gb(p.total)),
                                false => p.state.clone(),
                            };
                            ui.label(look::dim(ui, text));
                        });
                        if moving {
                            let part = p.done as f32 / p.total.max(1) as f32;
                            look::bar(ui, part, colors(ui).accent);
                        }
                        if let Some(why) = &p.problem {
                            ui.label(look::bad(ui, why));
                        }
                    }
                });
            }
            card(ui, |ui| {
                ui.label(look::strong("Your own folders"));
                ui.label(look::dim(
                    ui,
                    "Models from LM Studio or other apps can be used where they are, without copying them. Crabbo never changes or deletes these files. You can also drop a folder on this window.",
                ));
                for f in &engine.folders {
                    line(ui, &f.path, |ui| {
                        if ui.button("Stop using").clicked() {
                            let body = json!({"remove": f.path});
                            let done = "Crabbo no longer uses that folder. Its files are still there.";
                            self.net
                                .change(Spot::Folders, "/api/engine/folders", body, done);
                        }
                        let text = match (f.missing, f.others) {
                            (true, _) => "not there now".to_string(),
                            (_, 0) => format!("{} models", f.models),
                            (_, n) => format!("{} models, {n} it can't run", f.models),
                        };
                        ui.label(look::dim(ui, text));
                    });
                }
                if ui.button("Add a folder").clicked() {
                    self.net.choose_folder();
                }
                self.told(ui, Spot::Folders);
            });
            let bases = engine.installed.iter().filter(|m| m.made.is_none());
            let bases: Vec<String> = bases.map(|m| m.name.clone()).collect();
            card(ui, |ui| self.maker(ui, &bases));
            card(ui, |ui| {
                ui.label(look::strong("On this PC"));
                let c = colors(ui);
                for m in &engine.installed {
                    line(ui, &m.name, |ui| {
                        if let Some(made) = &m.made {
                            if ui.button("Delete").clicked() {
                                self.sure = Some(Sure::Own(m.name.clone()));
                            }
                            if ui.button("Change").clicked() {
                                let heat = made.extras.settings.get("temperature");
                                self.said.remove(&Spot::Make);
                                self.making = Some(Making {
                                    name: m.name.clone(),
                                    from: made.from.clone(),
                                    system: made.extras.system.clone().unwrap_or_default(),
                                    temperature: heat.and_then(|t| t.as_f64()),
                                    old: true,
                                });
                            }
                            ui.label(look::dim(ui, "your own"));
                        } else if m.from_ollama {
                            ui.label(look::dim(ui, "from Ollama"));
                        } else if m.from_folder {
                            ui.label(look::dim(ui, "from your folder"));
                        } else if ui.button("Delete").clicked() {
                            self.sure = Some(Sure::Model {
                                name: m.name.clone(),
                                bytes: m.bytes,
                            });
                        }
                        if engine.status.loaded.as_ref() == Some(&m.name) {
                            ui.label(RichText::new("loaded").small().color(c.good));
                        }
                        if m.made.is_none() {
                            ui.label(look::dim(ui, gb(m.bytes)));
                        }
                    });
                }
                if engine.installed.is_empty() {
                    ui.label(look::dim(ui, "None yet. Find one above."));
                }
            });
        });
    }

    /// Makes a model with its own instructions out of one that is there.
    fn maker(&mut self, ui: &mut Ui, bases: &[String]) {
        ui.label(look::strong("Your own models"));
        let Some(new) = &mut self.making else {
            ui.label(look::dim(
                ui,
                "Give a model its own instructions and a name, such as a translator or a coding helper. It uses the same file, so it takes no more room.",
            ));
            let make = ui.add_enabled(!bases.is_empty(), egui::Button::new("Make one"));
            if make.clicked() {
                self.said.remove(&Spot::Make);
                let now = self.chat.model.strip_prefix("local/").unwrap_or_default();
                let now = bases.iter().find(|b| *b == now).or(bases.first());
                self.making = Some(Making {
                    from: now.cloned().unwrap_or_default(),
                    ..Default::default()
                });
            }
            self.told(ui, Spot::Make);
            return;
        };
        let (mut save, mut leave) = (false, false);
        egui::Grid::new("maker")
            .num_columns(2)
            .spacing([12.0, 8.0])
            .show(ui, |ui| {
                ui.label("Name");
                match new.old {
                    true => drop(ui.label(&new.name)),
                    false => {
                        let edit = TextEdit::singleline(&mut new.name)
                            .hint_text("my-helper")
                            .desired_width(300.0);
                        look::named(&ui.add(edit), "Name");
                    }
                }
                ui.end_row();
                ui.label("Made from");
                match new.old {
                    true => drop(ui.label(&new.from)),
                    false => {
                        let menu = ComboBox::from_id_salt("base")
                            .selected_text(&new.from)
                            .width(300.0)
                            .show_ui(ui, |ui| {
                                for b in bases {
                                    ui.selectable_value(&mut new.from, b.clone(), b);
                                }
                            });
                        look::named(&menu.response, "Made from");
                    }
                }
                ui.end_row();
                ui.label("Answers");
                let menu = ComboBox::from_id_salt("way")
                    .selected_text(way(new.temperature))
                    .width(300.0)
                    .show_ui(ui, |ui| {
                        for (name, t) in WAYS {
                            ui.selectable_value(&mut new.temperature, t, name);
                        }
                    });
                look::named(&menu.response, "Answers");
                ui.end_row();
            });
        ui.label("Instructions");
        let edit = TextEdit::multiline(&mut new.system)
            .hint_text(
                "You translate everything I write into French. Answer with the translation only.",
            )
            .desired_rows(4)
            .desired_width(f32::INFINITY);
        look::named(&ui.add(edit), "Instructions");
        ui.horizontal(|ui| {
            let ready = !new.name.trim().is_empty() && !new.from.is_empty();
            save = look::main_button(ui, ready, "Save").clicked();
            leave = ui.button("Cancel").clicked();
        });
        if save {
            // One that is there already is changed from what it is.
            let from = if new.old { &new.name } else { &new.from };
            let body = json!({"model": new.name.trim(), "from": from, "stream": false,
                "system": new.system.trim(), "parameters": {"temperature": new.temperature}});
            let done = "Saved. Choose it above a chat, like any other model.";
            self.said.remove(&Spot::Make);
            self.net.change(Spot::Make, "/api/create", body, done);
        }
        if leave {
            self.making = None;
            self.said.remove(&Spot::Make);
        }
        self.told(ui, Spot::Make);
    }

    /// What to start with on this PC.
    fn advice(&mut self, ui: &mut Ui) {
        let mut get = None;
        card(ui, |ui| {
            ui.label(look::strong("Good choices for your PC"));
            let list = match &self.advice {
                None => return drop(ui.spinner()),
                Some(Err(why)) => return drop(ui.label(look::bad(ui, why))),
                Some(Ok(list)) => list,
            };
            for m in list {
                let name = m.name.split('/').next_back().unwrap_or_default();
                let name = name.trim_end_matches("-GGUF");
                line(ui, &format!("{}: {name}", m.title), |ui| {
                    if self.has_some(&m.name) {
                        ui.label(look::dim(ui, "Installed"));
                    } else if ui.button("Install").clicked() {
                        get = Some(m.name.clone());
                    }
                    let size = m.parameters * 6 / 10;
                    ui.label(look::dim(ui, format!("about {}", gb(size))));
                });
                ui.label(look::dim(ui, &m.why));
            }
            let note = match list.is_empty() {
                true => {
                    "No popular model fits on your card. Try a small one from the search below."
                }
                false => "Chosen from what most people download from Hugging Face now.",
            };
            ui.label(look::dim(ui, note));
        });
        if let Some(name) = get {
            self.pull(&name);
        }
    }

    /// Whether any version of a model is there.
    fn has_some(&self, repo: &str) -> bool {
        let engine = self.status.as_ref().ok().and_then(|s| s.engine.as_ref());
        let own = |name: &str| {
            let own = name.split(':').next().unwrap_or_default();
            // Ollama writes Qwen3.5-9B-GGUF as qwen3.5:9b.
            let model = repo.split('/').next_back().unwrap_or_default();
            let model = model.trim_end_matches("-GGUF");
            let theirs = name.strip_prefix("ollama/").map(|n| n.replace(':', "-"));
            own.eq_ignore_ascii_case(repo) || theirs.is_some_and(|n| n.eq_ignore_ascii_case(model))
        };
        engine.is_some_and(|e| e.installed.iter().any(|m| own(&m.name)))
    }

    fn finder(&mut self, ui: &mut Ui) {
        let mut search = false;
        look::right(ui, |ui| {
            search = look::main_button(ui, !self.searching, "Search").clicked();
            let edit = TextEdit::singleline(&mut self.words)
                .hint_text("Words, such as qwen or coder")
                .align(egui::Align2::LEFT_CENTER)
                .desired_width(f32::INFINITY);
            let edit = ui.add_sized([ui.available_width(), 32.0], edit);
            search |= edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        });
        if search && !self.searching {
            self.searching = true;
            self.net.find(&self.words);
        }
        ui.checkbox(&mut self.fitting, "Only what fits on my card");
        if self.searching {
            ui.spinner();
        }
        self.results(ui);
        ui.collapsing("Install by name", |ui| {
            ui.label(look::dim(
                ui,
                "A GGUF model from Hugging Face, such as Qwen/Qwen3-4B-GGUF:Q4_K_M, or its link.",
            ));
            look::right(ui, |ui| {
                let ready = !self.install.trim().is_empty();
                let go = look::main_button(ui, ready, "Install").clicked();
                let edit = TextEdit::singleline(&mut self.install).align(egui::Align2::LEFT_CENTER);
                ui.add_sized([ui.available_width(), 32.0], edit);
                if go {
                    let name = std::mem::take(&mut self.install);
                    self.pull(name.trim());
                }
            });
        });
        self.told(ui, Spot::Install);
    }

    fn results(&mut self, ui: &mut Ui) {
        let Some(found) = &self.found else { return };
        let shown = |place: &str| !self.fitting || matches!(place, "card" | "");
        let some: Vec<_> = found.iter().filter(|m| shown(&m.place)).cloned().collect();
        let hidden = found.len() - some.len();
        ui.label(look::dim(
            ui,
            match (found.len(), hidden) {
                (0, _) => "Nothing found that Crabbo can run.".into(),
                (_, 0) => format!("{} found. Click one for its versions.", some.len()),
                _ => format!(
                    "{} found, {hidden} more don't fit on your card.",
                    some.len()
                ),
            },
        ));
        let mut get = None;
        ScrollArea::vertical()
            .id_salt("found")
            .max_height(360.0)
            .show(ui, |ui| {
                for m in &some {
                    CollapsingHeader::new(&m.name).show(ui, |ui| {
                        // Asked once, when it is first opened.
                        if self.asked.insert(m.name.clone()) {
                            self.net.versions(&m.name);
                        }
                        ui.horizontal(|ui| {
                            let mut facts = vec![];
                            if m.embeds {
                                facts.push("document search".to_string());
                            }
                            if m.parameters > 0 {
                                facts.push(count(m.parameters) + " parameters");
                            }
                            facts.push(num(m.downloads) + " downloads");
                            ui.label(look::dim(ui, facts.join(", ")));
                            fits(ui, &m.place);
                        });
                        match self.versions.get(&m.name) {
                            None => drop(ui.spinner()),
                            Some(Err(why)) => drop(ui.label(look::bad(ui, why))),
                            Some(Ok(list)) if list.is_empty() => {
                                let none = "It has no version that Crabbo can read.";
                                ui.label(look::dim(ui, none));
                            }
                            Some(Ok(list)) => {
                                for v in list {
                                    let text = match v.meaning.as_str() {
                                        "" => v.version.clone(),
                                        m => format!("{}: {m}", v.version),
                                    };
                                    line(ui, &text, |ui| {
                                        if self.has(&v.name) {
                                            ui.label(look::dim(ui, "Installed"));
                                        } else if ui.button("Install").clicked() {
                                            get = Some(v.name.clone());
                                        }
                                        if v.best {
                                            let c = colors(ui).good;
                                            let text = "Best for your PC";
                                            ui.label(look::strong(text).small().color(c));
                                        } else {
                                            fits(ui, &v.place);
                                        }
                                        ui.label(look::dim(ui, gb(v.bytes)));
                                    });
                                }
                            }
                        }
                    });
                }
            });
        if let Some(name) = get {
            self.pull(&name);
        }
    }

    fn has(&self, name: &str) -> bool {
        let engine = self.status.as_ref().ok().and_then(|s| s.engine.as_ref());
        engine.is_some_and(|e| {
            e.installed
                .iter()
                .any(|m| m.name.eq_ignore_ascii_case(name))
        })
    }

    /// Folders with the user's own documents.
    pub fn files_page(&mut self, ui: &mut Ui) {
        ui.heading("Files");
        let files = self.status.as_ref().ok().and_then(|s| s.files.clone());
        let Some(files) = files else {
            ui.label("Asking about files is turned off in gateway.toml.");
            return;
        };
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            card(ui, |ui| {
                ui.label(look::strong("Ask about your own files"));
                ui.label(look::dim(
                    ui,
                    "Add a folder with PDFs, Word or PowerPoint documents, notes or web pages, then turn on \"My files\" below a chat. The answer shows which files it comes from. Crabbo only reads your files. What it reads is kept beside Crabbo on this PC. With a model in the cloud, the passages that fit your question go there.",
                ));
                for f in &files.folders {
                    line(ui, &f.shown, |ui| {
                        if ui.button("Stop using").clicked() {
                            let body = json!({"remove": f.path});
                            let done = "Crabbo forgot what it read in that folder. The files are still there.";
                            self.net.change(Spot::Forget, "/api/files", body, done);
                            self.said.remove(&Spot::Files);
                        }
                        let text = match f.missing {
                            true => "not there now".to_string(),
                            false => format!("{} files", num(f.files)),
                        };
                        ui.label(look::dim(ui, text));
                    });
                    if f.others > 0 {
                        let title = format!("{} it can't use", num(f.others));
                        CollapsingHeader::new(look::dim(ui, title))
                            .id_salt(&f.path)
                            .show(ui, |ui| {
                                for [name, why] in &f.unread {
                                    ui.label(look::dim(ui, format!("{name}: {why}")));
                                }
                            });
                    }
                }
                if let Some([done, all]) = files.work {
                    look::bar(ui, done as f32 / all.max(1) as f32, colors(ui).accent);
                    let text = format!("Reading your files: {} of {}", num(done), num(all));
                    ui.label(look::dim(ui, text));
                }
                if look::main_button(ui, true, "Add a folder").clicked() {
                    self.said.remove(&Spot::Forget);
                    self.net.choose_documents();
                }
                self.told(ui, Spot::Files);
                self.told(ui, Spot::Forget);
            });
            if files.folders.is_empty() {
                return;
            }
            card(ui, |ui| {
                ui.label(look::strong("How it finds things"));
                let text = match &files.meaning {
                    Some(m) => format!("By words and by meaning, with {}.", crate::chat::short(m)),
                    None => "By words only. Install embeddinggemma on the Models page, and it also finds what is said in other words.".into(),
                };
                ui.label(look::dim(ui, text));
            });
        });
    }

    pub fn settings_page(&mut self, ui: &mut Ui) {
        ui.heading("Settings");
        let Ok(status) = self.status.clone() else {
            return;
        };
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            if let Some(engine) = &status.engine {
                card(ui, |ui| {
                    ui.label(look::strong("Models"));
                    self.engine_settings(ui, &engine.status);
                });
            }
            #[cfg(windows)]
            card(ui, |ui| {
                ui.label(look::strong("Quick question"));
                self.shortcut(ui);
            });
            card(ui, |ui| {
                ui.label(look::strong("Talk"));
                self.microphone(ui);
            });
            card(ui, |ui| {
                ui.label(look::strong("For other apps"));
                ui.label(look::dim(
                    ui,
                    "Apps that work with Ollama or OpenAI can use Crabbo at this address.",
                ));
                ui.horizontal(|ui| {
                    let url = format!("http://{}", status.address);
                    ui.monospace(&url);
                    if ui.button("Copy").clicked() {
                        ui.ctx().copy_text(url);
                    }
                    if self.address.is_none() && ui.button("Change").clicked() {
                        self.said.remove(&Spot::Address);
                        self.address = Some(status.address.clone());
                    }
                });
                self.new_address(ui, &status.address);
                if ui.button("Open the dashboard in my browser").clicked()
                    && let Some((at, _)) = place::place()
                {
                    open(&format!("http://{at}/"));
                }
            });
            card(ui, |ui| {
                ui.label(look::strong("Connected"));
                let c = colors(ui);
                for p in &status.providers {
                    let name = match p.name.as_str() {
                        "local" => "Crabbo's own engine",
                        other => other,
                    };
                    line(ui, name, |ui| {
                        let state = match p.online {
                            true => RichText::new(format!("on, {} models", p.models.len()))
                                .color(c.good),
                            false => {
                                RichText::new(p.problem.as_deref().unwrap_or("off")).color(c.dim)
                            }
                        };
                        ui.label(state.small());
                    });
                }
                for m in &status.mcp {
                    line(ui, &format!("{} (tools)", m.name), |ui| {
                        let state = match m.view.state.as_str() {
                            "ready" => {
                                RichText::new(format!("on, {} tools", m.tools.len())).color(c.good)
                            }
                            "failed" => RichText::new("failed").color(c.bad),
                            other => RichText::new(other).color(c.dim),
                        };
                        ui.label(state.small());
                    });
                    if let Some(why) = &m.view.problem {
                        ui.label(look::bad(ui, why));
                    }
                }
            });
            card(ui, |ui| {
                ui.label(look::strong("Turn Crabbo off"));
                ui.label(look::dim(
                    ui,
                    "Closing this window leaves Crabbo on for your other apps. This turns all of it off.",
                ));
                if ui.button("Turn off").clicked() {
                    self.sure = Some(Sure::Off);
                }
            });
        });
    }

    /// The box for another address.
    fn new_address(&mut self, ui: &mut Ui, now: &str) {
        if matches!(self.said.get(&Spot::Address), Some(Ok(_))) {
            self.address = None;
        }
        if let Some(new) = &mut self.address {
            let (mut change, mut leave) = (false, false);
            ui.horizontal(|ui| {
                let edit = ui.add(TextEdit::singleline(new).desired_width(220.0));
                look::named(&edit, "New address");
                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                let ready = new.trim() != now && !new.trim().is_empty();
                change = look::main_button(ui, ready, "Save").clicked() || (enter && ready);
                leave = ui.button("Cancel").clicked();
            });
            ui.label(look::dim(
                ui,
                "Your other apps then need the new address too. For apps that only look where Ollama is, close Ollama and use 127.0.0.1:11434.",
            ));
            if change {
                self.said.remove(&Spot::Address);
                let body = json!({"address": new.trim()});
                let done = "Changed. Give your other apps the new address.";
                self.net.change(Spot::Address, "/api/address", body, done);
            }
            if leave {
                self.address = None;
                self.said.remove(&Spot::Address);
            }
        }
        self.told(ui, Spot::Address);
    }

    #[cfg(windows)]
    fn shortcut(&mut self, ui: &mut Ui) {
        use crate::keys;
        let now = keys::chosen();
        let mut wanted = now;
        ui.horizontal(|ui| {
            ui.label("Shortcut");
            let menu = ComboBox::from_id_salt("shortcut")
                .selected_text(keys::ALL[now].0)
                .width(220.0)
                .show_ui(ui, |ui| {
                    for (i, key) in keys::ALL.iter().enumerate() {
                        ui.selectable_value(&mut wanted, i, key.0);
                    }
                });
            look::named(&menu.response, "Shortcut");
        });
        ui.label(look::dim(
            ui,
            "Opens a small box over any app, as long as the crab is next to the clock.",
        ));
        if wanted != now {
            match keys::choose(wanted) {
                Ok(()) => crate::only::tell_crab(keys::CHANGED),
                Err(e) => {
                    let why = format!("The shortcut can't be saved: {e}");
                    self.said.insert(Spot::Settings, Err(why));
                }
            }
        }
    }

    pub fn microphone(&mut self, ui: &mut Ui) {
        let look = || (mic::all(), mic::automatic());
        let (all, auto) = self.mics.get_or_insert_with(look);
        let auto = match auto {
            Some(m) => format!("Automatic: {}", m.name),
            None => "None found".into(),
        };
        let now = mic::chosen().filter(|id| all.iter().any(|m| m.id == *id));
        let name = all.iter().find(|m| Some(&m.id) == now.as_ref());
        let name = name.map_or(auto.clone(), |m| m.name.clone());
        let mut wanted = now.clone();
        ui.horizontal(|ui| {
            ui.label("Microphone");
            let menu = ComboBox::from_id_salt("microphone")
                .selected_text(name)
                .width(360.0)
                .truncate()
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut wanted, None, auto);
                    for m in all.iter() {
                        ui.selectable_value(&mut wanted, Some(m.id.clone()), &m.name);
                    }
                });
            look::named(&menu.response, "Microphone");
        });
        ui.label(look::dim(
            ui,
            "Automatic uses the microphone Windows has chosen for calls.",
        ));
        if wanted != now
            && let Err(e) = place::set_note("microphone", &wanted.unwrap_or_default())
        {
            let why = format!("The microphone can't be saved: {e}");
            self.said.insert(Spot::Settings, Err(why));
        }
    }

    fn engine_settings(&mut self, ui: &mut Ui, engine: &crate::net::Engine) {
        let again = "Saved. The model loads again with your next message.";
        let change = |path: &str, body, done: &str| {
            self.net.change(Spot::Settings, path, body, done);
        };
        let now = engine.context_setting.filter(|n| *n > 0);
        let name = |n: Option<u64>| match n {
            None => "Auto (largest that fits)".to_string(),
            Some(n) => num(n) + " tokens",
        };
        let mut wanted = now;
        ui.horizontal(|ui| {
            ui.label("Chat memory");
            let menu = ComboBox::from_id_salt("context")
                .selected_text(name(now))
                .width(220.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut wanted, None, name(None));
                    for n in [4096, 8192, 16384, 32768, 65536, 131072] {
                        ui.selectable_value(&mut wanted, Some(n), name(Some(n)));
                    }
                });
            look::named(&menu.response, "Chat memory");
        });
        ui.label(look::dim(ui, "How much of a chat the model can remember."));
        if wanted != now {
            let value = wanted.map_or(json!("auto"), |n| json!(n));
            change("/api/engine/context", json!({"context": value}), again);
        }
        let mut offload = engine.offload;
        if ui.checkbox(&mut offload, "Offloading").changed() {
            change("/api/engine/offload", json!({"offload": offload}), again);
        }
        ui.label(look::dim(
            ui,
            "Models too big for the graphics card keep the rest in RAM, which is slower. When off, they are refused.",
        ));
        let mut sharp = engine.sharp;
        if ui.checkbox(&mut sharp, "High photo detail").changed() {
            let body = json!({"photo_detail": if sharp { "high" } else { "normal" }});
            change("/api/engine/photo_detail", body, "Saved.");
        }
        ui.label(look::dim(
            ui,
            "For Gemma models. Reads small text in large photos better, but takes several times longer.",
        ));
        if let (Some(card), Some(m)) = (&engine.card, &engine.memory) {
            let (used, free, all) = (gb(m.used), gb(m.free), gb(m.total));
            let text = format!("{card}: {used} used by Crabbo, {free} free, {all} in all.");
            ui.label(look::dim(ui, text));
        }
        self.told(ui, Spot::Settings);
    }
}

/// Opens a page in the user's browser.
fn open(url: &str) {
    let mut run = std::process::Command::new("rundll32.exe");
    let _ = run.args(["url.dll,FileProtocolHandler", url]).spawn();
}
