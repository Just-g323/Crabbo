//! Shows the Markdown that models write.

use crate::look::{bold, colors, dim};
use eframe::egui::{
    self, Align, CornerRadius, Frame, Grid, Label, Layout, Margin, RichText, ScrollArea, Stroke,
    Ui, Vec2,
};
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use std::collections::HashMap;

#[derive(Clone, Debug, Default, PartialEq)]
struct Span {
    text: String,
    bold: bool,
    italic: bool,
    strike: bool,
    code: bool,
    link: Option<String>,
}

#[derive(Debug, PartialEq)]
enum Block {
    Text {
        /// How many lists it is in.
        depth: usize,
        /// The dot or number in front of it.
        marker: Option<String>,
        /// 1 to 6 for headings, 0 for other text.
        level: usize,
        quote: bool,
        spans: Vec<Span>,
    },
    Code {
        depth: usize,
        language: String,
        text: String,
    },
    /// Rows of cells, the first being the head.
    Table(Vec<Vec<Vec<Span>>>),
    Rule,
}

/// Collects text until it is a whole block.
#[derive(Default)]
struct Reader {
    blocks: Vec<Block>,
    spans: Vec<Span>,
    now: Span,
    /// The next number of each list the text is in, or none for dots.
    lists: Vec<Option<u64>>,
    marker: Option<String>,
    level: usize,
    quotes: usize,
    code: Option<(String, String)>,
    table: Vec<Vec<Vec<Span>>>,
}

impl Reader {
    fn put(&mut self, text: &str) {
        match &mut self.code {
            Some((_, code)) => *code += text,
            None => self.spans.push(Span {
                text: text.into(),
                ..self.now.clone()
            }),
        }
    }

    fn flush(&mut self) {
        if self.spans.is_empty() && self.marker.is_none() {
            return;
        }
        self.blocks.push(Block::Text {
            depth: self.lists.len(),
            marker: self.marker.take(),
            level: self.level,
            quote: self.quotes > 0,
            spans: std::mem::take(&mut self.spans),
        });
    }

    fn start(&mut self, tag: Tag) {
        match tag {
            Tag::Paragraph if !self.spans.is_empty() => self.flush(),
            Tag::Heading { level, .. } => {
                self.flush();
                self.level = level as usize;
            }
            Tag::BlockQuote(_) => {
                self.flush();
                self.quotes += 1;
            }
            Tag::CodeBlock(kind) => {
                self.flush();
                let language = match kind {
                    CodeBlockKind::Fenced(l) => l.split_whitespace().next().unwrap_or("").into(),
                    CodeBlockKind::Indented => String::new(),
                };
                self.code = Some((language, String::new()));
            }
            Tag::List(first) => {
                self.flush();
                self.lists.push(first);
            }
            Tag::Item => {
                self.flush();
                self.marker = Some(match self.lists.last_mut() {
                    Some(Some(n)) => {
                        *n += 1;
                        format!("{}.", *n - 1)
                    }
                    _ => "•".into(),
                });
            }
            Tag::Table(_) => {
                self.flush();
                self.table.clear();
            }
            Tag::TableHead | Tag::TableRow => self.table.push(vec![]),
            Tag::Strong => self.now.bold = true,
            Tag::Emphasis => self.now.italic = true,
            Tag::Strikethrough => self.now.strike = true,
            Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. } => {
                // Models can write anything here, so only pages open.
                let page = ["https://", "http://", "mailto:"];
                let page = page.iter().any(|p| dest_url.starts_with(p));
                self.now.link = page.then(|| dest_url.to_string());
            }
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph | TagEnd::Item => self.flush(),
            TagEnd::Heading(_) => {
                self.flush();
                self.level = 0;
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                self.quotes -= 1;
            }
            TagEnd::CodeBlock => {
                if let Some((language, text)) = self.code.take() {
                    self.blocks.push(Block::Code {
                        depth: self.lists.len(),
                        language,
                        text: text.trim_end().into(),
                    });
                }
            }
            TagEnd::List(_) => {
                self.flush();
                self.lists.pop();
            }
            TagEnd::TableCell => {
                let cell = std::mem::take(&mut self.spans);
                if let Some(row) = self.table.last_mut() {
                    row.push(cell);
                }
            }
            TagEnd::Table => {
                let rows = std::mem::take(&mut self.table);
                self.blocks.push(Block::Table(rows));
            }
            TagEnd::Strong => self.now.bold = false,
            TagEnd::Emphasis => self.now.italic = false,
            TagEnd::Strikethrough => self.now.strike = false,
            TagEnd::Link | TagEnd::Image => self.now.link = None,
            _ => {}
        }
    }
}

fn read(text: &str) -> Vec<Block> {
    let mut r = Reader::default();
    let extras = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    for event in Parser::new_ext(text, extras) {
        match event {
            Event::Start(tag) => r.start(tag),
            Event::End(tag) => r.end(tag),
            Event::Code(t) => {
                r.now.code = true;
                r.put(&t);
                r.now.code = false;
            }
            Event::SoftBreak => r.put(" "),
            Event::HardBreak => r.put("\n"),
            Event::Rule => {
                r.flush();
                r.blocks.push(Block::Rule);
            }
            Event::TaskListMarker(done) => r.put(if done { "[x] " } else { "[ ] " }),
            Event::Text(t) | Event::Html(t) | Event::InlineHtml(t) => r.put(&t),
            Event::InlineMath(t) | Event::DisplayMath(t) => r.put(&t),
            Event::FootnoteReference(t) => r.put(&t),
        }
    }
    r.flush();
    r.blocks
}

fn spans(ui: &mut Ui, all: &[Span], size: f32, strong: bool) {
    ui.spacing_mut().item_spacing.x = 0.0;
    for s in all {
        if s.text == "\n" {
            ui.end_row();
            continue;
        }
        let mut text = RichText::new(&s.text).size(size);
        if s.code {
            text = text.code().size(size * 0.9);
        } else if s.bold || strong {
            text = text.family(bold());
        }
        if s.italic {
            text = text.italics();
        }
        if s.strike {
            text = text.strikethrough();
        }
        match &s.link {
            Some(url) => {
                let text = text.color(colors(ui).accent);
                ui.hyperlink_to(text, url).on_hover_text(url);
            }
            None => drop(ui.label(text)),
        }
    }
}

fn code(ui: &mut Ui, language: &str, text: &str) {
    let c = colors(ui);
    Frame::new()
        .fill(c.panel)
        .stroke(Stroke::new(1.0, c.line))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 6))
        .show(ui, |ui| {
            let size = Vec2::new(ui.available_width(), 26.0);
            ui.allocate_ui_with_layout(size, Layout::right_to_left(Align::Center), |ui| {
                let copy = egui::Button::new(dim(ui, "Copy code")).stroke(Stroke::NONE);
                if ui.add(copy.fill(c.panel)).clicked() {
                    ui.ctx().copy_text(text.into());
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.label(dim(ui, language));
                });
            });
            ScrollArea::horizontal().show(ui, |ui| {
                ui.add(Label::new(RichText::new(text).monospace()).extend());
                ui.add_space(4.0);
            });
        });
}

fn show(ui: &mut Ui, block: &Block) {
    let indent = |depth: usize| depth.saturating_sub(1) as f32 * 20.0;
    match block {
        Block::Rule => drop(ui.separator()),
        Block::Code {
            depth,
            language,
            text,
        } => {
            ui.horizontal_top(|ui| {
                ui.add_space(*depth as f32 * 20.0);
                ui.vertical(|ui| code(ui, language, text));
            });
        }
        Block::Table(rows) => {
            ScrollArea::horizontal().show(ui, |ui| {
                Grid::new("table")
                    .striped(true)
                    .spacing([20.0, 6.0])
                    .show(ui, |ui| {
                        for (i, row) in rows.iter().enumerate() {
                            for cell in row {
                                ui.horizontal(|ui| spans(ui, cell, 14.0, i == 0));
                            }
                            ui.end_row();
                        }
                    });
            });
        }
        Block::Text {
            depth,
            marker,
            level,
            quote,
            spans: all,
        } => {
            let size = match level {
                1 => 21.0,
                2 => 19.0,
                3 => 17.0,
                _ => 15.0,
            };
            if *level > 0 {
                ui.add_space(4.0);
            }
            let row = ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(indent(*depth) + if *quote { 12.0 } else { 0.0 });
                if *depth > 0 {
                    let wide = if marker.as_ref().is_some_and(|m| m.len() > 3) {
                        28.0
                    } else {
                        20.0
                    };
                    let place = Vec2::new(wide, 0.0);
                    ui.allocate_ui_with_layout(place, Layout::left_to_right(Align::Min), |ui| {
                        ui.set_min_width(wide);
                        if let Some(m) = marker {
                            ui.label(RichText::new(m).size(size));
                        }
                    });
                }
                ui.horizontal_wrapped(|ui| spans(ui, all, size, *level > 0));
            });
            if *quote {
                let r = row.response.rect;
                let line = Stroke::new(3.0, colors(ui).line);
                ui.painter().vline(r.left() + 2.0, r.y_range(), line);
            }
        }
    }
}

/// Remembers what was read, so that drawing again is quick.
#[derive(Default)]
pub struct Marks(HashMap<usize, (String, Vec<Block>)>);

impl Marks {
    pub fn show(&mut self, ui: &mut Ui, message: usize, text: &str) {
        let known = self.0.entry(message).or_default();
        if known.0 != text {
            *known = (text.into(), read(text));
        }
        ui.spacing_mut().item_spacing.y = 6.0;
        // Lines of text are lower than buttons.
        ui.spacing_mut().interact_size.y = 20.0;
        for (i, block) in known.1.iter().enumerate() {
            ui.push_id(i, |ui| show(ui, block));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Block, read};

    /// Blocks in short: markers and levels, with * around bold and ` around code.
    fn short(text: &str) -> Vec<String> {
        let line = |spans: &[super::Span]| -> String {
            spans
                .iter()
                .map(|s| match (s.bold, s.code, &s.link) {
                    (_, _, Some(l)) => format!("<{} {l}>", s.text),
                    (true, ..) => format!("*{}*", s.text),
                    (_, true, _) => format!("`{}`", s.text),
                    _ => s.text.clone(),
                })
                .collect()
        };
        let one = |b: &Block| match b {
            Block::Rule => "---".to_string(),
            Block::Code { language, text, .. } => format!("{language}|{text}"),
            Block::Table(rows) => {
                let row = |r: &Vec<Vec<super::Span>>| {
                    r.iter().map(|c| line(c)).collect::<Vec<_>>().join(",")
                };
                rows.iter().map(row).collect::<Vec<_>>().join("/")
            }
            Block::Text {
                depth,
                marker,
                level,
                quote,
                spans,
            } => {
                let marker = marker.as_deref().unwrap_or("");
                let quote = if *quote { ">" } else { "" };
                format!("{quote}{depth}{level}{marker} {}", line(spans))
            }
        };
        read(text).iter().map(one).collect()
    }

    #[test]
    fn reads_markdown() {
        assert_eq!(
            short("## Hi\n\nSome **bold** and `code`.\n\n---\n> quoted"),
            ["02 Hi", "00 Some *bold* and `code`.", "---", ">00 quoted"]
        );
        assert_eq!(
            short("3. a\n4. b\n   - c\n\n     more\n5. d"),
            ["103. a", "104. b", "20• c", "20 more", "105. d"]
        );
        assert_eq!(short("```rust x\nfn a() {}\n```"), ["rust|fn a() {}"]);
        // A code block that is still being written.
        assert_eq!(short("a\n```\nb"), ["00 a", "|b"]);
        assert_eq!(short("|a|b|\n|-|-|\n|**1**|2|"), ["a,b/*1*,2"]);
        assert_eq!(
            short("[x](https://a.b) [y](file:///c:/z.exe)"),
            ["00 <x https://a.b> y"]
        );
    }
}
