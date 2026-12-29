//! Holds a reply to JSON, or to a JSON schema: tells which bytes may come next.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{collections::HashMap, rc::Rc};

#[derive(Debug, Clone)]
enum Sym {
    /// One byte out of a set.
    Byte([u64; 4]),
    Rule(usize),
    End,
}

/// Rules that are made of bytes and other rules.
#[derive(Debug, Clone)]
pub struct Grammar {
    syms: Vec<Sym>,
    /// Where each way to write a rule starts in `syms`.
    rules: Vec<Vec<usize>>,
    root: usize,
}

/// Places in `syms` that are still to come, the nearest first.
type Stack = Option<Rc<(usize, Todo)>>;
#[derive(Debug, Clone, PartialEq)]
struct Todo(Stack);

/// Every way the text so far can be read.
#[derive(Clone)]
pub struct State<'a> {
    grammar: &'a Grammar,
    stacks: Vec<Stack>,
    untouched: bool,
}

/// Longer lists and texts than this aren't counted.
const MOST: u64 = 512;

fn set(bytes: impl IntoIterator<Item = u8>) -> Sym {
    let mut out = [0u64; 4];
    for b in bytes {
        out[usize::from(b / 64)] |= 1 << (b % 64);
    }
    Sym::Byte(out)
}

fn text(t: &str) -> Vec<Sym> {
    t.bytes().map(|b| set([b])).collect()
}

impl Grammar {
    fn empty() -> Self {
        Self {
            syms: vec![],
            rules: vec![],
            root: 0,
        }
    }

    /// Any JSON object.
    pub fn any_object() -> Self {
        Self::from_schema(&json!({"type": "object"})).expect("a plain schema")
    }

    /// JSON that fits a schema. Limits on numbers, patterns and other fine print
    /// are left to the model.
    pub fn from_schema(schema: &Value) -> Result<Self> {
        ensure!(
            schema.is_object() || schema.is_boolean(),
            "the JSON schema must be an object"
        );
        let mut b = Builder {
            g: Self::empty(),
            whole: schema,
            named: HashMap::new(),
            plain: HashMap::new(),
        };
        let value = b.visit(schema, 0)?;
        let space = b.space();
        b.g.root = b.g.rule(vec![vec![Sym::Rule(space), Sym::Rule(value)]]);
        Ok(b.g)
    }

    fn rule(&mut self, ways: Vec<Vec<Sym>>) -> usize {
        self.rules.push(vec![]);
        self.fill(self.rules.len() - 1, ways)
    }

    fn fill(&mut self, rule: usize, ways: Vec<Vec<Sym>>) -> usize {
        for way in ways {
            self.rules[rule].push(self.syms.len());
            self.syms.extend(way);
            self.syms.push(Sym::End);
        }
        rule
    }

    pub fn start(&self) -> State<'_> {
        let mut stacks = vec![];
        for way in &self.rules[self.root] {
            self.settle(Some(Rc::new((*way, Todo(None)))), &mut stacks);
        }
        State {
            grammar: self,
            stacks,
            untouched: true,
        }
    }

    /// Follows rules until a byte is next, or nothing.
    fn settle(&self, stack: Stack, out: &mut Vec<Stack>) {
        let Some(top) = &stack else {
            if !out.contains(&None) {
                out.push(None);
            }
            return;
        };
        let (at, rest) = (top.0, &top.1);
        match &self.syms[at] {
            Sym::End => self.settle(rest.0.clone(), out),
            Sym::Byte(_) => {
                if !out.contains(&stack) {
                    out.push(stack);
                }
            }
            Sym::Rule(r) => {
                // Nothing left here: no need to come back.
                let after = match self.syms[at + 1] {
                    Sym::End => rest.0.clone(),
                    _ => Some(Rc::new((at + 1, rest.clone()))),
                };
                for way in &self.rules[*r] {
                    self.settle(Some(Rc::new((*way, Todo(after.clone())))), out);
                }
            }
        }
    }

    fn step(&self, stacks: &[Stack], byte: u8) -> Vec<Stack> {
        let mut out = vec![];
        for top in stacks.iter().flatten() {
            if let Sym::Byte(set) = &self.syms[top.0]
                && set[usize::from(byte / 64)] >> (byte % 64) & 1 == 1
            {
                self.settle(Some(Rc::new((top.0 + 1, top.1.clone()))), &mut out);
            }
        }
        out
    }

    fn follow(&self, stacks: &[Stack], text: &[u8]) -> Vec<Stack> {
        let mut now = self.step(stacks, text[0]);
        for b in &text[1..] {
            if now.is_empty() {
                break;
            }
            now = self.step(&now, *b);
        }
        now
    }
}

impl State<'_> {
    pub fn fits(&self, text: &[u8]) -> bool {
        !text.is_empty() && !self.grammar.follow(&self.stacks, text).is_empty()
    }

    pub fn write(&mut self, text: &[u8]) {
        if !text.is_empty() {
            self.stacks = self.grammar.follow(&self.stacks, text);
            self.untouched = false;
        }
    }

    pub fn untouched(&self) -> bool {
        self.untouched
    }

    /// The text is whole, though more may follow.
    pub fn can_end(&self) -> bool {
        self.stacks.contains(&None)
    }

    /// Nothing can follow.
    pub fn finished(&self) -> bool {
        self.stacks.iter().all(Option::is_none)
    }
}

struct Builder<'a> {
    g: Grammar,
    whole: &'a Value,
    /// Parts of the schema that others point to.
    named: HashMap<String, usize>,
    plain: HashMap<&'static str, usize>,
}

impl Builder<'_> {
    /// A rule that is the same in every grammar.
    fn once(&mut self, name: &'static str, ways: impl FnOnce(&mut Self) -> Vec<Vec<Sym>>) -> usize {
        if let Some(r) = self.plain.get(name) {
            return *r;
        }
        // Known before it is filled in, because some contain themselves.
        let r = self.g.rule(vec![]);
        self.plain.insert(name, r);
        let ways = ways(self);
        self.g.fill(r, ways)
    }

    /// From `least` to `most` times `item`, with `between` in between.
    fn times(&mut self, item: usize, between: &[Sym], least: u64, most: Option<u64>) -> usize {
        let least = least.min(MOST);
        let more = |rest: usize| [between, &[Sym::Rule(item), Sym::Rule(rest)]].concat();
        // What may follow once enough are there, and one at least.
        let mut rest = match most.filter(|m| *m <= MOST) {
            None => {
                let r = self.g.rule(vec![]);
                self.g.fill(r, vec![more(r), vec![]])
            }
            Some(most) => {
                let mut r = self.g.rule(vec![vec![]]);
                for _ in least.max(1)..most {
                    r = self.g.rule(vec![more(r), vec![]]);
                }
                r
            }
        };
        for _ in 1..least {
            rest = self.g.rule(vec![more(rest)]);
        }
        let mut ways = vec![];
        if most != Some(0) {
            ways.push(vec![Sym::Rule(item), Sym::Rule(rest)]);
        }
        if least == 0 || most == Some(0) {
            ways.push(vec![]);
        }
        self.g.rule(ways)
    }

    /// Optional white space, but not without end.
    fn space(&mut self) -> usize {
        self.once("space", |b| {
            let blank = b.g.rule(vec![vec![set(*b" \t")]]);
            let indent = b.times(blank, &[], 0, Some(20));
            vec![
                vec![],
                vec![set([b' '])],
                vec![set([b'\n']), Sym::Rule(indent)],
            ]
        })
    }

    fn comma(&mut self) -> Vec<Sym> {
        let s = Sym::Rule(self.space());
        vec![s.clone(), set([b',']), s]
    }

    fn colon(&mut self) -> Vec<Sym> {
        let s = Sym::Rule(self.space());
        vec![s.clone(), set([b':']), s]
    }

    fn letter(&mut self) -> usize {
        self.once("letter", |_| {
            let hex = || set(*b"0123456789abcdefABCDEF");
            let slash = || set([b'\\']);
            // Bytes of longer characters come in the right order by themselves.
            let plain = (0x20..=0xff).filter(|b| !matches!(b, b'"' | b'\\' | 0x7f));
            vec![
                vec![set(plain)],
                vec![slash(), set(*b"\"\\/bfnrt")],
                vec![slash(), set([b'u']), hex(), hex(), hex(), hex()],
            ]
        })
    }

    fn string(&mut self) -> usize {
        self.once("string", |b| {
            let letter = b.letter();
            let letters = b.times(letter, &[], 0, None);
            vec![vec![set([b'"']), Sym::Rule(letters), set([b'"'])]]
        })
    }

    fn integer(&mut self) -> usize {
        self.once("integer", |b| {
            let digit = b.g.rule(vec![vec![set(b'0'..=b'9')]]);
            let more = b.times(digit, &[], 0, Some(17));
            let whole = b.g.rule(vec![
                vec![set([b'0'])],
                vec![set(b'1'..=b'9'), Sym::Rule(more)],
            ]);
            vec![vec![Sym::Rule(whole)], vec![set([b'-']), Sym::Rule(whole)]]
        })
    }

    fn number(&mut self) -> usize {
        self.once("number", |b| {
            let whole = Sym::Rule(b.integer());
            let digit = b.g.rule(vec![vec![set(b'0'..=b'9')]]);
            let part = Sym::Rule(b.times(digit, &[], 1, Some(17)));
            let power = Sym::Rule(b.times(digit, &[], 1, Some(3)));
            let sign = Sym::Rule(b.g.rule(vec![vec![], vec![set(*b"+-")]]));
            let end = b.g.rule(vec![vec![], vec![set(*b"eE"), sign, power]]);
            vec![
                vec![whole.clone(), Sym::Rule(end)],
                vec![whole, set([b'.']), part, Sym::Rule(end)],
            ]
        })
    }

    fn any(&mut self) -> usize {
        self.once("any", |b| {
            let (string, number) = (b.string(), b.number());
            let object = b.map("any object", None);
            let any = b.plain["any"];
            let array = b.array(any, 0, None);
            vec![
                vec![Sym::Rule(object)],
                vec![Sym::Rule(array)],
                vec![Sym::Rule(string)],
                vec![Sym::Rule(number)],
                text("true"),
                text("false"),
                text("null"),
            ]
        })
    }

    /// An object with any names, and values of one kind, or of any kind.
    fn map(&mut self, name: &'static str, value: Option<usize>) -> usize {
        if let (None, Some(r)) = (value, self.plain.get(name)) {
            return *r;
        }
        let r = self.g.rule(vec![]);
        if value.is_none() {
            self.plain.insert(name, r);
        }
        let value = value.unwrap_or_else(|| self.any());
        let entry = [
            vec![Sym::Rule(self.string())],
            self.colon(),
            vec![Sym::Rule(value)],
        ]
        .concat();
        let entry = self.g.rule(vec![entry]);
        let comma = self.comma();
        let entries = self.times(entry, &comma, 0, None);
        let way = self.within(b'{', entries, b'}');
        self.g.fill(r, vec![way])
    }

    fn array(&mut self, item: usize, least: u64, most: Option<u64>) -> usize {
        let comma = self.comma();
        let items = self.times(item, &comma, least, most);
        let way = self.within(b'[', items, b']');
        self.g.rule(vec![way])
    }

    fn within(&mut self, open: u8, inner: usize, close: u8) -> Vec<Sym> {
        let s = Sym::Rule(self.space());
        vec![set([open]), s.clone(), Sym::Rule(inner), s, set([close])]
    }

    fn visit(&mut self, s: &Value, depth: u32) -> Result<usize> {
        ensure!(depth < 64, "the JSON schema is nested too deeply");
        ensure!(
            self.g.syms.len() < 1 << 20,
            "the JSON schema is too large for the built-in engine"
        );
        let next = depth + 1;
        if let Some(at) = s["$ref"].as_str() {
            if let Some(r) = self.named.get(at) {
                return Ok(*r);
            }
            let path = at.strip_prefix('#');
            let part = path.and_then(|p| self.whole.pointer(p)).cloned();
            let part = part.with_context(|| format!("the JSON schema has no \"{at}\""))?;
            let r = self.g.rule(vec![]);
            self.named.insert(at.into(), r);
            let inner = self.visit(&part, next)?;
            ensure!(inner != r, "the JSON schema points to itself");
            return Ok(self.g.fill(r, vec![vec![Sym::Rule(inner)]]));
        }
        if !s["const"].is_null() {
            return Ok(self.g.rule(vec![text(&s["const"].to_string())]));
        }
        if let Some(values) = s["enum"].as_array().filter(|v| !v.is_empty()) {
            let ways = values.iter().map(|v| text(&v.to_string())).collect();
            return Ok(self.g.rule(ways));
        }
        if let Some(kinds) = s["anyOf"].as_array().or(s["oneOf"].as_array()) {
            let ways = kinds
                .iter()
                .map(|k| Ok(vec![Sym::Rule(self.visit(k, next)?)]));
            let ways = ways.collect::<Result<_>>()?;
            return Ok(self.g.rule(ways));
        }
        if let Some(parts) = s["allOf"].as_array() {
            return match &parts[..] {
                [one] => self.visit(one, next),
                _ => bail!("the built-in engine doesn't support \"allOf\" with several parts"),
            };
        }
        if let Some(kinds) = s["type"].as_array() {
            let mut ways = vec![];
            for k in kinds {
                let mut one = s.clone();
                one["type"] = k.clone();
                ways.push(vec![Sym::Rule(self.visit(&one, next)?)]);
            }
            return Ok(self.g.rule(ways));
        }
        let count = |k: &str| s[k].as_u64();
        let kind = match s["type"].as_str() {
            None if s["properties"].is_object() => Some("object"),
            None if !s["items"].is_null() => Some("array"),
            k => k,
        };
        Ok(match kind {
            None => self.any(),
            Some("object") => {
                if let Some(p) = s["properties"].as_object().filter(|p| !p.is_empty()) {
                    return self.object(p, &s["required"], next);
                }
                match &s["additionalProperties"] {
                    v @ Value::Object(_) => {
                        let value = self.visit(v, next)?;
                        self.map("", Some(value))
                    }
                    _ => self.map("any object", None),
                }
            }
            Some("array") => {
                if let Some(items) = s["prefixItems"].as_array().filter(|i| !i.is_empty()) {
                    let mut way = vec![];
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            way.extend(self.comma());
                        }
                        way.push(Sym::Rule(self.visit(item, next)?));
                    }
                    let inner = self.g.rule(vec![way]);
                    let way = self.within(b'[', inner, b']');
                    return Ok(self.g.rule(vec![way]));
                }
                let item = match &s["items"] {
                    Value::Null => self.any(),
                    item => self.visit(item, next)?,
                };
                self.array(item, count("minItems").unwrap_or(0), count("maxItems"))
            }
            Some("string") => match (count("minLength"), count("maxLength")) {
                (None, None) => self.string(),
                (least, most) => {
                    let letter = self.letter();
                    let letters = self.times(letter, &[], least.unwrap_or(0), most);
                    let quote = set([b'"']);
                    self.g
                        .rule(vec![vec![quote.clone(), Sym::Rule(letters), quote]])
                }
            },
            Some("integer") => self.integer(),
            Some("number") => self.number(),
            Some("boolean") => self.g.rule(vec![text("true"), text("false")]),
            Some("null") => self.g.rule(vec![text("null")]),
            Some(k) => bail!("the JSON schema has an unknown type \"{k}\""),
        })
    }

    /// The named entries, in the order of the schema. Optional ones may be left out.
    fn object(
        &mut self,
        entries: &serde_json::Map<String, Value>,
        required: &Value,
        depth: u32,
    ) -> Result<usize> {
        let must = |k: &str| {
            required
                .as_array()
                .is_some_and(|r| r.iter().any(|v| v == k))
        };
        // What can still come: as the first entry, and after another.
        let end = self.g.rule(vec![vec![]]);
        let (mut first, mut later) = (end, end);
        for (name, schema) in entries.iter().rev() {
            let mut entry = text(&json!(name).to_string());
            entry.extend(self.colon());
            entry.push(Sym::Rule(self.visit(schema, depth)?));
            entry.push(Sym::Rule(later));
            let mut ways = vec![entry.clone()];
            let mut ways_later = vec![[self.comma(), entry].concat()];
            if !must(name) {
                ways.push(vec![Sym::Rule(first)]);
                ways_later.push(vec![Sym::Rule(later)]);
            }
            (first, later) = (self.g.rule(ways), self.g.rule(ways_later));
        }
        let way = self.within(b'{', first, b'}');
        Ok(self.g.rule(vec![way]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "whole", "part" or "wrong".
    fn read(g: &Grammar, text: &str) -> &'static str {
        let mut s = g.start();
        s.write(text.as_bytes());
        match (s.stacks.is_empty(), s.can_end()) {
            (true, _) => "wrong",
            (_, true) => "whole",
            _ => "part",
        }
    }

    #[test]
    fn knows_json() {
        let g = Grammar::any_object();
        for (text, want) in [
            ("{}", "whole"),
            (
                "{\"a\": [1, -2.5e+3, true, null, \"x\\n\\u00e9 é\"], \"b\":{\"c\":{}}}",
                "whole",
            ),
            ("{\n  \"a\": 1\n}", "whole"),
            ("{\"a\": [1, 2", "part"),
            ("", "part"),
            ("[1]", "wrong"),
            ("{\"a\": 01", "wrong"),
            ("{\"a\": 1,}", "wrong"),
            ("{\"a\" 1", "wrong"),
            ("{} x", "wrong"),
            ("Sure", "wrong"),
        ] {
            let got = match text {
                "" => "part",
                t => read(&g, t),
            };
            assert_eq!(got, want, "{text}");
        }
        let mut s = g.start();
        assert!(s.untouched() && !s.can_end() && s.fits(b"{\"") && !s.fits(b"}"));
        s.write(b"{}");
        assert!(s.finished());
    }

    #[test]
    fn follows_schemas() {
        let g = Grammar::from_schema(&json!({
            "$defs": {"tree": {"type": "object", "properties": {
                "name": {"type": "string", "maxLength": 3},
                "kids": {"type": "array", "items": {"$ref": "#/$defs/tree"}, "maxItems": 2}},
                "required": ["name"]}},
            "type": "object",
            "properties": {
                "kind": {"enum": ["a", "b c"]},
                "n": {"type": ["integer", "null"]},
                "more": {"type": "boolean"},
                "tree": {"$ref": "#/$defs/tree"}
            },
            "required": ["n", "tree"]
        }))
        .unwrap();
        for (text, want) in [
            (
                r#"{"kind": "b c", "n": 5, "more": true, "tree": {"name": "x"}}"#,
                "whole",
            ),
            (
                r#"{"n":null,"tree":{"name":"abc","kids":[{"name":""},{"name":"z","kids":[]}]}}"#,
                "whole",
            ),
            (r#"{"n": 5}"#, "wrong"),
            (r#"{"n": 5."#, "wrong"),
            (r#"{"kind": "c"#, "wrong"),
            (r#"{"tree": "#, "wrong"),
            (r#"{"n": 1, "tree": {"name": "abcd"#, "wrong"),
            (
                r#"{"n": 1, "tree": {"name": "", "kids": [{"name":""},{"name":""},"#,
                "wrong",
            ),
            (r#"{"other": 1"#, "wrong"),
        ] {
            assert_eq!(read(&g, text), want, "{text}");
        }
        let list =
            json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 3});
        let g = Grammar::from_schema(&list).unwrap();
        for (text, want) in [
            ("[1]", "wrong"),
            ("[1, 2.5]", "whole"),
            ("[1,2,3]", "whole"),
            ("[1,2,3,", "wrong"),
        ] {
            assert_eq!(read(&g, text), want, "{text}");
        }
        for bad in [
            json!("x"),
            json!({"$ref": "#/nope"}),
            json!({"type": "thing"}),
        ] {
            assert!(Grammar::from_schema(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn stays_quick_in_long_texts() {
        let g = Grammar::any_object();
        let mut s = g.start();
        s.write(b"{\"text\": \"");
        for _ in 0..20_000 {
            s.write(b"word ");
        }
        assert!(s.stacks.len() < 8, "{}", s.stacks.len());
        assert!(s.fits(b"\"}"));
    }
}
