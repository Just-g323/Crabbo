//! Gets the text out of documents.

use std::{
    io::{Cursor, Read},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Component, Path, PathBuf},
};

/// Pages with their numbers, from 1. Files without pages have one with the number 0.
pub type Pages = Vec<(usize, String)>;

/// Files that are text already.
const PLAIN: [&str; 38] = [
    "txt", "md", "markdown", "csv", "tsv", "log", "json", "yaml", "yml", "toml", "ini", "xml",
    "rst", "tex", "srt", "vtt", "rs", "py", "js", "ts", "tsx", "jsx", "c", "cpp", "h", "hpp", "cs",
    "java", "kt", "go", "rb", "php", "sh", "ps1", "bat", "sql", "css", "lua",
];
const MARKED: [&str; 6] = ["html", "htm", "docx", "pptx", "odt", "epub"];
/// The most text from one file, against broken ones that unpack without end.
const MOST: usize = 20_000_000;

fn ending(path: &Path) -> String {
    let end = path.extension().unwrap_or_default();
    end.to_string_lossy().to_lowercase()
}

pub fn can(path: &Path) -> bool {
    let end = ending(path);
    end == "pdf" || PLAIN.iter().chain(&MARKED).any(|k| *k == end)
}

/// A path without ".." in it.
pub fn tidy(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir => drop(out.pop()),
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

pub fn tidy_path(path: &Path) -> String {
    let text = tidy(path).to_string_lossy().into_owned();
    if cfg!(windows) {
        return text.replace('/', "\\");
    }
    text
}

/// Text in the way older Windows programs, Notepad and everything else write it.
fn decode(bytes: &[u8]) -> String {
    let wide = |rest: &[u8], order: fn([u8; 2]) -> u16| {
        let all: Vec<u16> = rest.chunks_exact(2).map(|b| order([b[0], b[1]])).collect();
        String::from_utf16_lossy(&all)
    };
    match bytes {
        [0xff, 0xfe, rest @ ..] => wide(rest, u16::from_le_bytes),
        [0xfe, 0xff, rest @ ..] => wide(rest, u16::from_be_bytes),
        [0xef, 0xbb, 0xbf, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        _ => match std::str::from_utf8(bytes) {
            Ok(text) => text.into(),
            Err(_) => bytes.iter().map(|b| *b as char).collect(),
        },
    }
}

fn entity(name: &str) -> Option<char> {
    Some(match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => ' ',
        _ => {
            let code = name.strip_prefix('#')?;
            let code = match code.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => code.parse().ok()?,
            };
            char::from_u32(code)?
        }
    })
}

/// The text between the marks of HTML or XML.
fn unmark(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find('<') {
        words(&rest[..at], &mut out);
        rest = &rest[at..];
        if let Some(note) = rest.strip_prefix("<!--") {
            rest = note.find("-->").map_or("", |i| &note[i + 3..]);
            continue;
        }
        let Some(end) = rest.find('>') else {
            return out;
        };
        let mark = &rest[1..end];
        rest = &rest[end + 1..];
        let closes = mark.starts_with('/');
        let whole = mark.ends_with('/');
        let name = mark.trim_matches('/').split([' ', '\t', '\r', '\n']).next();
        let name = name.unwrap_or_default().to_lowercase();
        // Word's hidden commands, and what browsers don't show.
        let hidden = matches!(
            name.as_str(),
            "script" | "style" | "head" | "w:instrtext" | "w:deltext"
        );
        if hidden && !closes && !whole {
            let lower = rest.to_ascii_lowercase();
            let end = lower.find(&format!("</{name}"));
            rest = end.map_or("", |i| &rest[i..]);
            continue;
        }
        let local = name.rsplit(':').next().unwrap_or_default();
        match local {
            "br" | "cr" | "line-break" => out.push('\n'),
            "tab" => out.push(' '),
            "td" | "th" | "tc" | "table-cell" if closes => out.push_str(" | "),
            "p" | "h" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "li" | "tr" | "div" | "title"
            | "table-row" | "section" | "pre"
                if closes =>
            {
                out.push('\n');
            }
            _ => {}
        }
    }
    words(rest, &mut out);
    out
}

/// Text with its `&amp;` and the like read.
fn words(text: &str, out: &mut String) {
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.bytes().take(12).position(|b| b == b';');
        match end.and_then(|e| Some((e, entity(&rest[1..e])?))) {
            Some((end, c)) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
}

/// Without needless spaces and empty lines, which only take up room.
fn tidy_text(text: &str) -> String {
    let mut out = String::new();
    let mut empty = 0;
    for line in text.lines() {
        // Those in front show how code and lists belong together.
        let line = line.trim_end();
        let from = line.len() - line.trim_start().len();
        let front: String = line[..from].chars().take(12).collect();
        let line: Vec<&str> = line.split_whitespace().collect();
        if line.is_empty() {
            empty += 1;
            continue;
        }
        if !out.is_empty() {
            out.push_str(if empty > 0 { "\n\n" } else { "\n" });
        }
        empty = 0;
        out.push_str(&front);
        out.push_str(&line.join(" "));
    }
    out.retain(|c| c == '\n' || !c.is_control());
    out
}

/// The parts of a zipped document that hold text, in order.
fn unzip(bytes: &[u8], kind: &str) -> Result<Pages, String> {
    let odd = |_| "damaged, or locked with a password".to_string();
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(odd)?;
    let number = |name: &str| -> usize {
        let digits: String = name.chars().filter(|c| c.is_ascii_digit()).collect();
        digits.parse().unwrap_or(0)
    };
    let names = zip.file_names().map(|n| n.map(String::from));
    let mut names: Vec<String> = names.collect::<Result<_, _>>().map_err(odd)?;
    names.retain(|n| match kind {
        "docx" => n == "word/document.xml" || n == "word/footnotes.xml" || n == "word/endnotes.xml",
        "odt" => n == "content.xml",
        "pptx" => {
            let slide = n.strip_prefix("ppt/slides/slide");
            slide.is_some_and(|s| s.ends_with(".xml"))
        }
        _ => n.ends_with(".xhtml") || n.ends_with(".html") || n.ends_with(".htm"),
    });
    names.sort_by_key(|n| (number(n), n.clone()));
    let (mut out, mut left) = (vec![], MOST as u64);
    for name in names {
        let file = zip.by_name(&name).map_err(odd)?;
        let mut bytes = vec![];
        file.take(left)
            .read_to_end(&mut bytes)
            .map_err(|_| "damaged")?;
        left -= bytes.len() as u64;
        let page = if kind == "pptx" { number(&name) } else { 0 };
        out.push((page, unmark(&decode(&bytes))));
    }
    Ok(out)
}

fn pdf(bytes: Vec<u8>) -> Result<Pages, String> {
    let odd = |_| "damaged".to_string();
    let doc = pdf_oxide::PdfDocument::from_bytes(bytes).map_err(odd)?;
    if doc.is_encrypted() && !doc.is_authenticated() && !doc.authenticate(b"").unwrap_or(false) {
        return Err("locked with a password".into());
    }
    let mut out = vec![];
    let mut size = 0;
    for page in 0..doc.page_count().map_err(odd)? {
        // A page that can't be read leaves the others.
        let text = catch_unwind(AssertUnwindSafe(|| doc.extract_text(page)));
        if let Ok(Ok(text)) = text {
            size += text.len();
            out.push((page + 1, text));
        }
        if size > MOST {
            break;
        }
    }
    Ok(out)
}

/// Reads a document, or says in a few words why that doesn't work.
pub fn read(path: &Path) -> Result<Pages, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("can't be opened: {e}"))?;
    let kind = ending(path);
    let work = || match kind.as_str() {
        "pdf" => pdf(bytes),
        "html" | "htm" => Ok(vec![(0, unmark(&decode(&bytes)))]),
        k if MARKED.contains(&k) => unzip(&bytes, k),
        _ => Ok(vec![(0, decode(&bytes[..bytes.len().min(MOST)]))]),
    };
    let pages = catch_unwind(AssertUnwindSafe(work)).unwrap_or(Err("damaged".into()))?;
    let pages = pages.into_iter().map(|(n, t)| (n, tidy_text(&t)));
    let pages: Pages = pages.filter(|(_, t)| !t.is_empty()).collect();
    match pages.is_empty() {
        true if kind == "pdf" => Err("only pictures of pages, without text".into()),
        true => Err("empty".into()),
        false => Ok(pages),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reads_marked_texts() {
        let html = "<head><title>x</title></head><p>Fish &amp; chips&nbsp;&#8364;5 & more</p><script>if (a < b) {}</script><!-- no --><ul><li>one</li><li>two</li></ul>";
        assert_eq!(tidy_text(&unmark(html)), "Fish & chips €5 & more\none\ntwo");
        assert_eq!(unmark("a < b"), "a ");
        assert_eq!(unmark("<w:t>Hi</w:t><w:instrText>PAGE</w:instrText>"), "Hi");
        assert_eq!(tidy_text("a\n\n\n  b   c \r\n"), "a\n\n  b c");
        assert_eq!(decode(b"\xff\xfeh\0i\0"), "hi");
        assert_eq!(decode(b"caf\xe9"), "café");
    }

    #[test]
    fn reads_zipped_documents() {
        let mut zip = zip::ZipWriter::new(Cursor::new(vec![]));
        let how = zip::write::SimpleFileOptions::default();
        for (name, text) in [
            ("ppt/slides/slide10.xml", "<a:p><a:t>Last</a:t></a:p>"),
            (
                "ppt/slides/slide2.xml",
                "<a:p><a:t>Fir</a:t><a:t>st</a:t></a:p>",
            ),
            ("ppt/other.xml", "<a:p>no</a:p>"),
        ] {
            zip.start_file(name, how).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        let bytes = zip.finish().unwrap().into_inner();
        let pages = unzip(&bytes, "pptx").unwrap();
        assert_eq!(pages, [(2, "First\n".into()), (10, "Last\n".into())]);
        assert!(unzip(b"nothing", "docx").is_err());
    }

    /// The smallest PDF with a line of text on each of two pages.
    #[test]
    fn reads_pdfs() {
        let mut out = String::from("%PDF-1.4\n");
        let mut places = vec![];
        let page = |n: usize| {
            format!(
                "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {n} 0 R/Resources<</Font<</F1 7 0 R>>>>>>"
            )
        };
        let text = |t: &str| {
            let t = format!("BT /F1 24 Tf 72 700 Td ({t}) Tj ET");
            format!("<</Length {}>>stream\n{t}\nendstream", t.len())
        };
        for (i, object) in [
            "<</Type/Catalog/Pages 2 0 R>>".into(),
            "<</Type/Pages/Kids[3 0 R 4 0 R]/Count 2>>".into(),
            page(5),
            page(6),
            text("Crabs walk"),
            text("sideways"),
            "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_string(),
        ]
        .iter()
        .enumerate()
        {
            places.push(out.len());
            out += &format!("{} 0 obj\n{object}\nendobj\n", i + 1);
        }
        let start = out.len();
        out += "xref\n0 8\n0000000000 65535 f \n";
        for p in places {
            out += &format!("{p:010} 00000 n \n");
        }
        out += &format!("trailer\n<</Size 8/Root 1 0 R>>\nstartxref\n{start}\n%%EOF");
        let pages = pdf(out.into_bytes()).unwrap();
        assert_eq!(pages.len(), 2);
        assert!(
            pages[0].0 == 1 && pages[0].1.trim() == "Crabs walk",
            "{pages:?}"
        );
        assert!(pdf(b"nothing".to_vec()).is_err());
    }
}
