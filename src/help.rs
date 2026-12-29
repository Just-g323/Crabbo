//! Says what went wrong in plain words, and what to do about it.

use crate::App;

/// How many letters to change, add or leave out to get from one name to another.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut corner = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let change = corner + (x != *y) as usize;
            corner = row[j + 1];
            row[j + 1] = change.min(corner + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}

/// The name without where the model comes from.
fn short(name: &str) -> &str {
    let name = name.strip_prefix("local/").unwrap_or(name);
    name.strip_prefix("ollama/").unwrap_or(name)
}

/// The name that was probably meant, if one is close.
pub fn near<'a>(asked: &str, names: impl Iterator<Item = &'a str>) -> Option<String> {
    let asked = short(asked).to_lowercase();
    if asked.len() < 3 {
        return None;
    }
    let far = |name: &str| {
        let name = short(name).to_lowercase();
        // Such as "qwen3" for "qwen3:8b", or a name without its owner.
        let part = name.starts_with(&asked) || name.split(['/', ':']).any(|p| p == asked);
        if part { 1 } else { distance(&asked, &name) }
    };
    let best = names.map(|n| (far(n), n)).min_by_key(|(far, _)| *far)?;
    (best.0 <= 1 + asked.len() / 6).then(|| short(best.1).to_string())
}

/// Why a model can't be had, and what to do.
pub async fn missing(app: &App, asked: &str) -> String {
    let providers = app.models.providers(app).await;
    let start = asked.split('/').next().unwrap_or_default();
    if let Some(p) = providers.iter().find(|p| p.name == start && !p.online) {
        let why = p.problem.as_deref().unwrap_or("not running");
        return format!(
            "model '{asked}' not found: {start} can't be used now ({why}, at {}). Start {start} and try again, or choose another model",
            p.base_url
        );
    }
    let names = providers.iter().flat_map(|p| &p.models).map(String::as_str);
    match near(asked, names) {
        Some(name) => format!("model '{asked}' not found. Did you mean {name}?"),
        None => format!(
            "model '{asked}' not found. See the models you have with: crabbo list. Find new ones on the Models page of the app"
        ),
    }
}

/// Adds the way out to a problem of the engine.
pub fn engine(problem: &str, model: &str) -> String {
    let has = |words: &[&str]| words.iter().any(|w| problem.contains(w));
    // The messages about parts of a file that don't add up.
    let damaged = [
        "ends early",
        "is cut off",
        "wrong size",
        "bad tensor",
        "isn't a GGUF file",
        "is missing ",
        "output is broken",
    ];
    if has(&damaged) {
        return format!(
            "the file of {model} is damaged or incomplete. Delete the model and install it again ({problem})"
        );
    }
    let fix = match () {
        _ if has(&["the engine crashed"]) => {
            "Send it again. If it happens again, start a new chat or choose a smaller chat memory in the settings"
        }
        _ if has(&[
            "graphics card stopped answering",
            "read from the graphics card",
        ]) =>
        {
            "Close games and other programs that use the graphics card, then try again"
        }
        _ => return problem.into(),
    };
    format!("{problem}. {fix}")
}

/// What to do when Hugging Face doesn't give what was asked.
pub fn hugging_face(status: u16) -> String {
    match status {
        401 | 403 | 404 => {
            "Hugging Face has no such model. Check the spelling, or look for it on the Models page. For a private model, set HF_TOKEN".into()
        }
        429 => "Hugging Face gets too many requests from here right now. Try again in a few minutes".into(),
        500..=599 => format!(
            "Hugging Face has a problem of its own right now ({status}). Try again later"
        ),
        _ => format!("Hugging Face answered {status}"),
    }
}

pub const NO_INTERNET: &str =
    "can't reach Hugging Face. Check your internet connection, then try again";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_what_was_meant() {
        let names = [
            "ollama/gemma4:e4b-it-qat",
            "ollama/qwen3:8b",
            "Qwen/Qwen3-4B-GGUF:Q8_0",
            "ollama/all-minilm:latest",
        ];
        let near = |asked| near(asked, names.into_iter());
        for (asked, wanted) in [
            ("gemma4:e4b-it-qatt", Some("gemma4:e4b-it-qat")),
            ("local/ollama/gema4:e4b-it-qat", Some("gemma4:e4b-it-qat")),
            ("qwen3", Some("qwen3:8b")),
            ("all-minilm", Some("all-minilm:latest")),
            ("Qwen/Qwen3-4B-GUF:Q8_0", Some("Qwen/Qwen3-4B-GGUF:Q8_0")),
            ("mistral", None),
            ("a", None),
        ] {
            assert_eq!(near(asked).as_deref(), wanted, "{asked}");
        }
    }

    #[test]
    fn tells_what_to_do() {
        let cut = engine("the file is incomplete: x is cut off", "a/b");
        assert!(cut.starts_with("the file of a/b is damaged") && cut.contains("x is cut off"));
        assert_eq!(engine("the prompt is empty", "a/b"), "the prompt is empty");
        assert!(hugging_face(503).contains("Try again later"));
    }
}
