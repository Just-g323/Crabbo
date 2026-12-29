//! Runs the real window without showing it.

use crate::{
    App, Page,
    chat::{Chat, Message},
    net::End,
    pictures::{Data, Picture},
};
use eframe::egui::{Vec2, accesskit::Role};
use egui_kittest::{Harness, kittest::Queryable};
use std::time::Duration;

fn talk(n: usize) -> Vec<Message> {
    (0..n)
        .map(|i| Message {
            user: i % 2 == 0,
            text: format!("message {i}"),
            ..Default::default()
        })
        .collect()
}

#[test]
fn forgets_the_older_half() {
    for (n, gone) in [(2, 2), (4, 2), (6, 4), (8, 4)] {
        let mut chat = Chat {
            talk: talk(n),
            ..Default::default()
        };
        chat.forget();
        assert_eq!(chat.gone, gone, "of {n}");
    }
}

#[test]
fn keeps_and_opens_chats() {
    let mut chat = Chat {
        talk: talk(4),
        model: "local/a".into(),
        ..Default::default()
    };
    let picture = Picture::new(Data("data:image/png;base64,AAAA".into()));
    chat.talk[2].pictures.push(picture);
    let sound = Picture::new(Data::of_sound("mp3", "AAAA"));
    chat.talk[2].pictures.push(sound);
    let (id, saved) = chat.to_save();
    // The gateway takes only small letters and digits.
    assert!((8..=40).contains(&id.len()) && id.chars().all(|c| c.is_ascii_alphanumeric()));
    assert_eq!(saved["title"], "message 0");
    assert_eq!(saved["messages"][0]["content"], "message 0");
    let again = Chat::opened(id.clone(), &saved);
    assert!(again.talk == chat.talk && again.model == "local/a" && again.id == Some(id));
}

#[test]
fn knows_how_full_a_chat_is() {
    let mut chat = Chat::default();
    assert_eq!(chat.part(), None);
    let end = |room| End {
        used: 300,
        room,
        ..Default::default()
    };
    chat.full = Some(end(600));
    assert_eq!(chat.part(), Some(0.5));
    // Not known for models of other programs.
    chat.full = Some(end(0));
    assert_eq!(chat.part(), None);
    chat.full = Some(end(600));
    chat.over = true;
    assert_eq!(chat.part(), Some(1.0));
}

fn window(size: [f32; 2], base: &str) -> Harness<'static, App> {
    let base = base.to_string();
    let mut window = Harness::builder()
        .with_size(Vec2::from(size))
        // Models like signs that only the real window has letters for.
        .allow_missing_glyphs()
        .build_eframe(|cc| App::new(&cc.egui_ctx, Some(base)));
    window.run_ok();
    window
}

/// Draws until something is so, for at most four minutes.
fn until(window: &mut Harness<App>, so: impl Fn(&App) -> bool) {
    for _ in 0..2400 {
        window.step();
        if so(window.state()) {
            window.run_ok();
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("it never happened");
}

/// Set CRABBO_TEST to the address of a gateway, and CRABBO_SHOTS to a folder.
#[test]
#[ignore = "needs a running gateway with a model"]
fn works_with_a_gateway() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let model = std::env::var("CRABBO_MODEL").unwrap();
    let mut w = window([1080.0, 720.0], &base);
    let shot = |w: &mut Harness<App>, name: &str| {
        w.run_ok();
        let picture = w.render().unwrap();
        picture.save(shots.join(format!("app-{name}.png"))).unwrap();
    };
    until(&mut w, |a| a.status.is_ok());
    shot(&mut w, "start");

    w.state_mut().chat.model = model;
    w.state_mut().chat.draft = "Give me a short list of three fruits, one line of Python in a code block, and a **bold** word.".into();
    w.run_ok();
    w.get_by_label("Send").click();
    w.step();
    assert!(w.state().chat.run.is_some());
    until(&mut w, |a| a.chat.run.is_none());
    let chat = &w.state().chat;
    assert_eq!(chat.problem, None);
    assert!(chat.talk.len() == 2 && !chat.talk[1].text.is_empty());
    assert!(chat.part().is_some_and(|p| p > 0.0));
    until(&mut w, |a| {
        a.saved
            .chats
            .iter()
            .any(|c| Some(&c.id) == a.chat.id.as_ref())
    });
    shot(&mut w, "chat");
    let real = std::mem::replace(
        &mut w.state_mut().chat.talk[1].text,
        include_str!("example.md").into(),
    );
    shot(&mut w, "marks");
    w.set_size(Vec2::new(1500.0, 900.0));
    shot(&mut w, "wide");
    w.set_size(Vec2::new(1080.0, 720.0));
    w.state_mut().chat.talk[1].text = real;

    w.state_mut().chat.draft = "Count from one to five hundred in words.".into();
    w.state_mut().send();
    until(&mut w, |a| {
        a.chat.talk.last().is_some_and(|m| m.text.len() > 40)
    });
    w.get_by_label("Stop").click();
    w.step();
    w.step();
    assert!(w.state().chat.run.is_none() && w.state().chat.talk.len() == 4);

    w.state_mut().page = Page::Models;
    w.run_ok();
    w.state_mut().words = "qwen3 4b".into();
    w.run_ok();
    w.get_by_label("Search").click();
    until(&mut w, |a| a.found.is_some());
    until(&mut w, |a| a.advice.is_some());
    assert!(w.state().advice.as_ref().unwrap().is_ok());
    shot(&mut w, "models");
    w.set_size(Vec2::new(1080.0, 2600.0));
    w.state_mut().asked.clear();
    let first = w.state().found.as_ref().unwrap()[0].name.clone();
    w.get_by_label(&first).click();
    until(&mut w, |a| a.versions.contains_key(&first));
    // The fold opens slowly.
    w.run_steps(30);
    shot(&mut w, "models-all");
    w.set_size(Vec2::new(1080.0, 720.0));
    w.state_mut().page = Page::Settings;
    shot(&mut w, "settings");

    // The chat made here goes again.
    let id = w.state().chat.id.clone().unwrap();
    w.state_mut().sure = Some(crate::Sure::Chat {
        id: id.clone(),
        title: "test".into(),
    });
    shot(&mut w, "sure");
    w.get_by_label("Delete").click();
    until(&mut w, |a| a.saved.chats.iter().all(|c| c.id != id));
}

#[test]
#[ignore = "needs a running gateway with a model"]
fn makes_a_model() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let model = std::env::var("CRABBO_MODEL").unwrap();
    let mut w = window([1080.0, 2400.0], &base);
    let shot = |w: &mut Harness<App>, name: &str| {
        w.run_ok();
        let picture = w.render().unwrap();
        picture.save(shots.join(format!("app-{name}.png"))).unwrap();
    };
    let made = |a: &App| {
        let engine = a.status.as_ref().unwrap().engine.clone().unwrap();
        let mut all = engine.installed.into_iter();
        all.find(|m| m.name == "app-test:latest")
            .and_then(|m| m.made)
    };
    until(&mut w, |a| a.status.is_ok());
    w.state_mut().chat.model = model;
    w.state_mut().page = Page::Models;
    // This arrives later and moves everything below it.
    until(&mut w, |a| a.advice.is_some());
    w.get_by_label("Make one").click();
    w.run_ok();
    let new = w.state_mut().making.as_mut().unwrap();
    new.name = "app-test".into();
    new.system = "Answer with the single word BANANA, whatever is asked.".into();
    new.temperature = Some(0.2);
    shot(&mut w, "making");
    w.get_by_label("Save").click();
    until(&mut w, |a| made(a).is_some());
    assert!(w.state().making.is_none());
    shot(&mut w, "made");

    // Changing it keeps what isn't touched and can take the setting away.
    w.get_by_label("Change").click();
    w.run_ok();
    let new = w.state_mut().making.as_mut().unwrap();
    assert!(new.old && new.temperature == Some(0.2) && new.system.contains("BANANA"));
    new.temperature = None;
    w.run_ok();
    w.get_by_label("Save").click();
    until(&mut w, |a| {
        made(a).is_some_and(|m| m.extras.settings.is_empty())
    });

    w.state_mut().fresh();
    w.state_mut().chat.model = "local/app-test:latest".into();
    w.state_mut().chat.draft = "What is the capital of France?".into();
    w.state_mut().send();
    until(&mut w, |a| a.chat.run.is_none());
    let chat = &w.state().chat;
    assert_eq!(chat.problem, None);
    assert!(chat.talk[1].text.to_uppercase().contains("BANANA"));
    let id = chat.id.clone().unwrap();
    until(&mut w, |a| a.saved.chats.iter().any(|c| c.id == id));
    w.state_mut().net.keep(&id, None);
    w.state_mut().sure = Some(crate::Sure::Own("app-test:latest".into()));
    w.state_mut().page = Page::Settings;
    w.run_ok();
    w.get_by_label("Delete").click();
    until(&mut w, |a| made(a).is_none());
}

/// Two shapes on white, as a copied screenshot.
fn shapes() -> eframe::egui::ColorImage {
    use eframe::egui::{Color32, ColorImage};
    let mut picture = ColorImage::filled([600, 300], Color32::WHITE);
    for y in 0..300_i32 {
        for x in 0..600_i32 {
            let circle = (x - 150).pow(2) + (y - 150).pow(2) < 100 * 100;
            let square = (x - 450).abs() < 90 && (y - 150).abs() < 90;
            let color = match (circle, square) {
                (true, _) => Color32::from_rgb(210, 30, 30),
                (_, true) => Color32::from_rgb(30, 60, 210),
                _ => continue,
            };
            picture[(x as usize, y as usize)] = color;
        }
    }
    picture
}

#[test]
#[ignore = "needs a running gateway with a model"]
fn looks_at_pictures() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let model = std::env::var("CRABBO_MODEL").unwrap();
    let mut w = window([1080.0, 720.0], &base);
    let shot = |w: &mut Harness<App>, name: &str| {
        w.run_ok();
        let picture = w.render().unwrap();
        picture.save(shots.join(format!("app-{name}.png"))).unwrap();
    };
    until(&mut w, |a| a.status.is_ok());
    w.state_mut().chat.model = "local/ollama/llama3.1:8b".into();
    let copied = eframe::egui::Event::PasteImage(std::sync::Arc::new(shapes()));
    w.event(copied);
    until(&mut w, |a| a.chat.pictures.len() == 1);
    shot(&mut w, "blind");
    w.state_mut().chat.model = model;
    w.state_mut().chat.draft = "Which two shapes are there, and in which colors?".into();
    shot(&mut w, "added");
    w.get_by_label("Send").click();
    w.step();
    until(&mut w, |a| a.chat.run.is_none());
    let chat = &w.state().chat;
    assert_eq!(chat.problem, None);
    let said = chat.talk[1].text.to_lowercase();
    let right = ["red", "circle", "blue", "square"].map(|s| said.contains(s));
    assert_eq!(right, [true; 4], "{said}");
    let id = chat.id.clone().unwrap();
    until(&mut w, |a| a.saved.chats.iter().any(|c| c.id == id));
    shot(&mut w, "looked");
    // It is still there after opening the chat again.
    w.state_mut().fresh();
    w.state_mut().net.open(&id);
    until(&mut w, |a| a.chat.talk.len() == 2);
    assert_eq!(w.state().chat.talk[0].pictures.len(), 1);
    w.state_mut().net.keep(&id, None);
    until(&mut w, |a| a.saved.chats.iter().all(|c| c.id != id));

    w.state_mut().page = Page::Settings;
    w.set_size(Vec2::new(1080.0, 1100.0));
    w.run_ok();
    w.get_by_label("Change").click();
    w.run_ok();
    w.state_mut().address = Some("127.0.0.1:99999".into());
    w.run_ok();
    w.get_by_label("Save").click();
    until(&mut w, |a| a.said.contains_key(&crate::Spot::Address));
    assert!(w.state().said[&crate::Spot::Address].is_err());
    shot(&mut w, "address");
    // One that works. The test itself keeps asking at the old one.
    w.state_mut().address = Some("127.0.0.1:8798".into());
    w.run_ok();
    w.get_by_label("Save").click();
    until(&mut w, |a| {
        a.said.get(&crate::Spot::Address).is_some_and(|s| s.is_ok())
    });
}

/// Also needs a sound in CRABBO_SOUND, about a crab.
#[test]
#[ignore = "needs a running gateway with a model"]
fn listens_to_sound() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let sound = std::path::PathBuf::from(std::env::var("CRABBO_SOUND").unwrap());
    let mut w = window([1080.0, 720.0], &base);
    let shot = |w: &mut Harness<App>, name: &str| {
        w.run_ok();
        let picture = w.render().unwrap();
        picture.save(shots.join(format!("app-{name}.png"))).unwrap();
    };
    until(&mut w, |a| a.status.is_ok());
    w.state_mut().chat.model = "local/ollama/llama3.1:8b".into();
    w.state()
        .net
        .pictures(move || vec![crate::pictures::open(&sound)]);
    until(&mut w, |a| a.chat.pictures.len() == 1);
    shot(&mut w, "deaf");
    w.state_mut().chat.model = std::env::var("CRABBO_MODEL").unwrap();
    w.state_mut().chat.draft = "Which animal is this about?".into();
    w.run_ok();
    w.get_by_label("Send").click();
    w.step();
    until(&mut w, |a| a.chat.run.is_none());
    let chat = &w.state().chat;
    assert_eq!(chat.problem, None);
    let said = chat.talk[1].text.to_lowercase();
    assert!(said.contains("crab"), "{said}");
    let id = chat.id.clone().unwrap();
    until(&mut w, |a| a.saved.chats.iter().any(|c| c.id == id));
    shot(&mut w, "heard");
    w.state_mut().net.keep(&id, None);
    until(&mut w, |a| a.saved.chats.iter().all(|c| c.id != id));
}

#[test]
#[ignore = "needs a running gateway with a model"]
fn answers_quick_questions() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let mut w = window([640.0, 112.0], &base);
    w.state_mut().small = true;
    w.state_mut().chat.focus = true;
    // Asked before it is known whether the gateway is on.
    w.state_mut().chat.model = std::env::var("CRABBO_MODEL").unwrap();
    w.run_ok();
    w.render().unwrap().save(shots.join("app-ask.png")).unwrap();
    w.get_by_label("Question")
        .type_text("Name two crabs, with one fact about each.");
    w.run_ok();
    w.key_press(eframe::egui::Key::Enter);
    until(&mut w, |a| a.chat.talk.len() == 2 && a.chat.run.is_none());
    assert_eq!(w.state().chat.problem, None);
    assert!(w.state().high > 400.0);
    w.set_size(Vec2::new(640.0, 460.0));
    w.run_ok();
    w.render()
        .unwrap()
        .save(shots.join("app-answer.png"))
        .unwrap();
    // Quick questions don't fill the list of chats.
    assert!(w.state().chat.id.is_none());
}

/// The gateway needs the folder with the test documents (house.pdf, trip.md).
#[test]
#[ignore = "needs a running gateway with a model"]
fn asks_about_files() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let spoken = std::path::PathBuf::from(std::env::var("CRABBO_SPOKEN").unwrap());
    let mut w = window([1080.0, 720.0], &base);
    let shot = |w: &mut Harness<App>, name: &str| {
        w.run_ok();
        let picture = w.render().unwrap();
        picture.save(shots.join(format!("app-{name}.png"))).unwrap();
    };
    until(&mut w, |a| a.status.is_ok());
    w.state_mut().page = Page::Files;
    shot(&mut w, "files");
    w.state_mut().page = Page::Chat;
    w.state_mut().chat.model = std::env::var("CRABBO_MODEL").unwrap();
    w.run_ok();
    w.get_by_label("My files").click();
    w.run_ok();
    assert!(w.state().files);
    for (asked, wanted, file) in [
        (
            "Who insures the house, and what does it cost a year?",
            "412",
            "house.pdf",
        ),
        ("What is the policy number?", "4471", "house.pdf"),
        (
            "What do I do if the heating loses pressure?",
            "blue",
            "house.pdf",
        ),
        ("", "21:47", "trip.md"),
    ] {
        if asked.is_empty() && w.state().lacks(true).is_some() {
            continue;
        }
        w.state_mut().chat.draft = asked.into();
        if asked.is_empty() {
            let sound = spoken.clone();
            let open = move || vec![crate::pictures::open(&sound)];
            w.state().net.pictures(open);
            until(&mut w, |a| a.chat.pictures.len() == 1);
        }
        let start = std::time::Instant::now();
        w.state_mut().send();
        until(&mut w, |a| a.chat.run.is_none());
        let chat = &w.state().chat;
        assert_eq!(chat.problem, None);
        let last = chat.talk.last().unwrap();
        println!("{asked} {:.1?}\n{}\n", start.elapsed(), last.text);
        assert!(last.text.contains(wanted));
        assert!(last.sources.iter().any(|s| s.file == file));
    }
    shot(&mut w, "sources");
    let id = w.state().chat.id.clone().unwrap();
    until(&mut w, |a| a.saved.chats.iter().any(|c| c.id == id));
    let sources = w.state().chat.talk[1].sources.clone();
    w.state_mut().fresh();
    w.state_mut().net.open(&id);
    until(&mut w, |a| a.chat.talk.len() >= 6);
    assert!(!sources.is_empty() && w.state().chat.talk[1].sources == sources);
    w.state_mut().net.keep(&id, None);
    until(&mut w, |a| a.saved.chats.iter().all(|c| c.id != id));
}

/// The small window with a screen and a spoken question, which are files here so that
/// nobody's screen and microphone are used.
#[test]
#[ignore = "needs a running gateway with a model"]
fn helps_with_the_screen() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let screen = std::path::PathBuf::from(std::env::var("CRABBO_SCREEN").unwrap());
    let sound = std::path::PathBuf::from(std::env::var("CRABBO_QUESTION").unwrap());
    let mut w = window([640.0, 112.0], &base);
    w.state_mut().small = true;
    let shot = |w: &mut Harness<App>, name: &str| {
        w.run_ok();
        let high = w.state().high;
        w.set_size(Vec2::new(640.0, high));
        w.run_ok();
        let picture = w.render().unwrap();
        picture.save(shots.join(format!("box-{name}.png"))).unwrap();
    };
    until(&mut w, |a| a.status.is_ok() && !a.chat.model.is_empty());
    w.state_mut().chat.model = "local/ollama/llama3.1:8b".into();
    w.state_mut().chat.draft = "What does this message on my screen mean?".into();
    shot(&mut w, "empty");
    w.get_by_label("Talk").click();
    w.run_ok();
    assert!(w.state().deaf && w.state().mic.is_none());
    shot(&mut w, "deaf");
    w.get_by_label("Model").click();
    shot(&mut w, "models");
    let model = std::env::var("CRABBO_MODEL").unwrap();
    let name = crate::chat::short(&model).to_string();
    w.state_mut().choose(model.clone());
    w.state_mut().choosing = false;
    let _ = name;
    let data = crate::pictures::open(&screen);
    w.state_mut().add(data, true);
    shot(&mut w, "screen");
    let start = std::time::Instant::now();
    w.state_mut().send();
    until(&mut w, |a| a.chat.run.is_none());
    let chat = &w.state().chat;
    assert_eq!(chat.problem, None);
    let said = &chat.talk[1].text;
    println!("{:.1?}\n{said}\n", start.elapsed());
    assert!(said.contains("space"), "{said}");
    shot(&mut w, "helped");
    w.state_mut().chat.draft =
        "Which customer still has to pay, how much, and what is the order number?".into();
    w.state_mut().send();
    until(&mut w, |a| a.chat.run.is_none());
    println!("{}\n", w.state().chat.talk[3].text);
    w.state_mut().chat = Chat {
        model,
        ..Default::default()
    };
    w.state_mut().add(crate::pictures::open(&sound), false);
    if w.state().lacks(true).is_some() {
        return;
    }
    w.state_mut().send();
    until(&mut w, |a| a.chat.run.is_none());
    println!("{}", w.state().chat.talk[1].text);
    assert!(w.state().chat.talk[1].text.contains("Paris"));
    shot(&mut w, "spoken");
}

/// Without listening to any of them.
#[test]
#[ignore = "needs a microphone"]
fn chooses_a_microphone() {
    let _ = crate::place::set_note("microphone", "");
    let mut w = Harness::builder()
        .with_size(Vec2::new(700.0, 320.0))
        .build_ui_state(
            |ui, app: &mut Option<App>| {
                let ctx = ui.ctx().clone();
                let new = || App::new(&ctx, Some("127.0.0.1:1".into()));
                app.get_or_insert_with(new).microphone(ui);
            },
            None,
        );
    w.run_ok();
    let shot = |w: &mut Harness<Option<App>>, name: &str| {
        if let Some(to) = std::env::var_os("CRABBO_SHOTS") {
            let to = std::path::PathBuf::from(to).join(format!("app-{name}.png"));
            w.render().unwrap().save(to).unwrap();
        }
    };
    let last = crate::mic::all().pop().unwrap();
    w.get_by_role_and_label(Role::ComboBox, "Microphone")
        .click();
    w.run_ok();
    shot(&mut w, "microphones");
    w.get_by_label(&last.name).click();
    w.run_ok();
    assert_eq!(crate::mic::chosen(), Some(last.id));
    shot(&mut w, "microphone");
    // One that isn't there any more is as good as none.
    crate::place::set_note("microphone", "gone").unwrap();
    w.run_ok();
    let _ = crate::place::set_note("microphone", "");
}

/// The pictures in the README, with chats made up for them. The gateway needs the
/// folder with the test documents, and CRABBO_SCREEN is a picture of a made-up screen.
#[test]
#[ignore = "needs a running gateway with a model"]
fn takes_pictures_for_the_readme() {
    let base = std::env::var("CRABBO_TEST").unwrap();
    let shots = std::path::PathBuf::from(std::env::var("CRABBO_SHOTS").unwrap());
    let screen = std::path::PathBuf::from(std::env::var("CRABBO_SCREEN").unwrap());
    let model = std::env::var("CRABBO_MODEL").unwrap();
    let open = |size: [f32; 2]| {
        let base = base.clone();
        let mut w = Harness::builder()
            .with_size(Vec2::from(size))
            .with_pixels_per_point(2.0)
            .allow_missing_glyphs()
            .build_eframe(|cc| App::new(&cc.egui_ctx, Some(base)));
        w.run_ok();
        until(&mut w, |a| a.status.is_ok());
        w.state_mut().chat.model = model.clone();
        w.state_mut().files = false;
        w
    };
    let shot = |w: &mut Harness<App>, name: &str| {
        w.run_ok();
        let picture = w.render().unwrap();
        picture.save(shots.join(format!("{name}.png"))).unwrap();
    };
    let ask = |w: &mut Harness<App>, text: &str| {
        w.state_mut().chat.draft = text.into();
        w.state_mut().send();
        until(w, |a| a.chat.run.is_none());
        assert_eq!(w.state().chat.problem, None);
        w.run_steps(10);
    };
    let mut w = open([1080.0, 720.0]);
    for text in [
        "Ideas for a rainy weekend, in three short lines",
        "Why is the sky blue? Two sentences.",
        "Rename this list of files, please: a1, a2, a3",
    ] {
        w.state_mut().fresh();
        ask(&mut w, text);
    }
    w.state_mut().fresh();
    w.state_mut().files = true;
    ask(
        &mut w,
        "Who insures the house, and what does it cost a year?",
    );
    ask(&mut w, "When does our train to Vienna leave?");
    shot(&mut w, "files");
    w.state_mut().fresh();
    w.state_mut().files = false;
    ask(
        &mut w,
        "Write a short Python function that tells whether a year is a leap year. Only the code and one sentence.",
    );
    shot(&mut w, "chat");
    w.state_mut().page = Page::Models;
    until(&mut w, |a| a.advice.is_some());
    shot(&mut w, "models");

    let mut w = open([640.0, 112.0]);
    w.state_mut().small = true;
    w.state_mut().add(crate::pictures::open(&screen), true);
    w.run_ok();
    ask(
        &mut w,
        "What does the error on my screen mean, and what can I do? Two sentences.",
    );
    let high = w.state().high;
    w.set_size(Vec2::new(640.0, high));
    shot(&mut w, "quick");
}
