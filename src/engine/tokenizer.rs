//! Turns text into tokens and back: byte-level BPE, as Llama 3 and Qwen use, and
//! Gemma 4's kind, which joins whole characters and doesn't split text into words.
//! Older Mistral and Llama 2 models, and Gemma 2 and 3, have a list of scores instead of pairs to join.

use super::gguf::{Gguf, Meta};
use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

pub struct Tokenizer {
    /// The bytes each token stands for.
    pieces: Vec<Vec<u8>>,
    special: HashMap<String, u32>,
    special_pattern: Option<Regex>,
    words: Regex,
    ids: HashMap<Vec<u8>, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Instead of merges: any pair that makes a token may join, lowest number first.
    ranks: Vec<u32>,
    /// Text gets a space in front if it has none.
    spaced: bool,
    /// Tokens for single bytes, where those differ from single characters.
    bytes: HashMap<u8, u32>,
    /// Text starts out as characters, not bytes.
    whole: bool,
    pub stop: Vec<u32>,
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub add_bos: bool,
}

const ENDINGS: [&str; 16] = [
    "<|return|>",
    "<|call|>",
    "<turn|>",
    "<end_of_turn>",
    "<|tool_response>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "</s>",
    // GLM ends by giving someone else the word.
    "<|user|>",
    "<|observation|>",
    // After filling in the middle of a text, Qwen goes on to another file.
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
];
/// Marks the gateway needs to see in the output, even if flagged as control.
const VISIBLE: [&str; 16] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    // LFM's
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    // Mistral's
    "[TOOL_CALLS]",
    "[CALL_ID]",
    "[ARGS]",
    "[THINK]",
    "[/THINK]",
];

/// The same for gpt-oss, whose messages are made up of these.
const HARMONY: [&str; 5] = [
    "<|start|>",
    "<|channel|>",
    "<|message|>",
    "<|constrain|>",
    "<|end|>",
];

/// GPT-2's trick for writing any byte as a visible character, reversed.
fn char_bytes() -> HashMap<char, u8> {
    let printable = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut extra = 256;
    (0..256u32)
        .map(|b| {
            let c = if printable(b) {
                b
            } else {
                extra += 1;
                extra - 1
            };
            (char::from_u32(c).unwrap(), b as u8)
        })
        .collect()
}

fn word_pattern(pre: &str) -> Result<String> {
    let common = |digits: &str| {
        format!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{{L}}\p{{N}}]?\p{{L}}+|{digits}| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
    };
    Ok(match pre {
        "qwen2" | "deepseek-r1-qwen" => common(r"\p{N}"),
        // As before, but accents that are written on their own stay with the word.
        "qwen35" => r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+".into(),
        "llama-bpe" | "llama3" | "llama-v3" | "smaug-bpe" | "lfm2" | "glm4" | "chatglm-bpe" => common(r"\p{N}{1,3}"),
        "tekken" => r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+".into(),
        "gpt-4o" => {
            let end = "(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
            let (upper, lower) = (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]");
            format!(
                r"[^\r\n\p{{L}}\p{{N}}]?{upper}*{lower}+{end}|[^\r\n\p{{L}}\p{{N}}]?{upper}+{lower}*{end}|\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            )
        }
        _ => bail!("its tokenizer (\"{pre}\") isn't supported yet"),
    })
}

/// Whether a kind of tokenizer, and its way of splitting words, is supported.
pub fn known(family: &str, pre: &str) -> bool {
    matches!(family, "gemma4" | "bert" | "llama" | "t5")
        || (family == "gpt2" && word_pattern(pre).is_ok())
}

/// The order in which tokens may be made: the highest score first.
fn ranks(scores: &[Meta], count: usize) -> Result<Vec<u32>> {
    let score = |i: usize| match scores.get(i) {
        Some(Meta::Float(s)) => *s as f32,
        _ => 0.0,
    };
    if scores.len() != count {
        bail!("the token list is damaged");
    }
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|a, b| score(*b).total_cmp(&score(*a)));
    let mut out = vec![0; count];
    let mut rank = 0;
    for (n, i) in order.iter().enumerate() {
        if n > 0 && score(order[n - 1]) != score(*i) {
            rank += 1;
        }
        out[*i] = rank;
    }
    Ok(out)
}

impl Tokenizer {
    pub fn new(g: &Gguf) -> Result<Self> {
        let family = g.text("tokenizer.ggml.model").unwrap_or("none");
        let whole = match family {
            "gpt2" => false,
            "gemma4" | "llama" => true,
            _ => bail!("its tokenizer type (\"{family}\") isn't supported yet"),
        };
        let scored = family == "llama";
        let words = Regex::new(&match whole {
            true if scored => r"(?s).+".into(),
            true => r"[^\n]+|\n+".into(),
            false => word_pattern(g.text("tokenizer.ggml.pre").unwrap_or("default"))?,
        })?;
        let tokens = g
            .list("tokenizer.ggml.tokens")
            .context("the model has no token list")?;
        let kinds = g.list("tokenizer.ggml.token_type").unwrap_or(&[]);
        let bytes_of = char_bytes();
        let plain = |s: &str| -> Option<Vec<u8>> {
            match whole {
                true => Some(s.replace('▁', " ").into_bytes()),
                false => s.chars().map(|c| bytes_of.get(&c).copied()).collect(),
            }
        };

        let (mut pieces, mut special, mut ids) = (vec![], HashMap::new(), HashMap::new());
        let harmony = g.text("general.architecture") == Some("gpt-oss");
        let (mut names, mut bytes) = (vec![], HashMap::new());
        for (id, token) in tokens.iter().enumerate() {
            let Meta::Text(text) = token else {
                bail!("the token list is damaged");
            };
            names.push(text.as_str());
            // 3 is a control token, 4 one that was added by the model's maker.
            let kind = match kinds.get(id) {
                Some(Meta::Int(k)) => *k,
                _ => 1,
            };
            if matches!(kind, 3 | 4) && !text.is_empty() {
                special.insert(text.clone(), id as u32);
                let show = kind == 4
                    || VISIBLE.contains(&text.as_str())
                    || (harmony && HARMONY.contains(&text.as_str()));
                pieces.push(if show {
                    if whole {
                        text.replace('▁', " ").into_bytes()
                    } else {
                        text.clone().into_bytes()
                    }
                } else {
                    vec![]
                });
            } else if kind == 6 {
                // A single byte, written as <0x41>.
                let hex = text.strip_prefix("<0x").and_then(|t| t.strip_suffix('>'));
                let byte = hex.and_then(|h| u8::from_str_radix(h, 16).ok());
                let byte = byte.context("the token list is damaged")?;
                bytes.insert(byte, id as u32);
                pieces.push(vec![byte]);
            } else {
                let bytes = plain(text).unwrap_or_else(|| text.clone().into_bytes());
                // 2 stands for anything unknown.
                if kind != 2 {
                    ids.insert(bytes.clone(), id as u32);
                }
                pieces.push(bytes);
            }
        }

        let ranks = match scored {
            true => ranks(g.list("tokenizer.ggml.scores").unwrap_or(&[]), names.len())?,
            false => vec![],
        };
        let mut merges = HashMap::new();
        for (rank, m) in g
            .list("tokenizer.ggml.merges")
            .or(scored.then_some(&[][..]))
            .context("the model has no merge list")?
            .iter()
            .enumerate()
        {
            let Meta::Text(m) = m else { continue };
            let Some((a, b)) = m.split_once(' ') else {
                continue;
            };
            let (Some(a), Some(b)) = (plain(a), plain(b)) else {
                continue;
            };
            let joined = [a.as_slice(), &b].concat();
            if let (Some(a), Some(b), Some(j)) = (ids.get(&a), ids.get(&b), ids.get(&joined)) {
                merges.entry((*a, *b)).or_insert((rank as u32, *j));
            }
        }

        let mut by_length: Vec<&String> = special.keys().collect();
        by_length.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let alternatives: Vec<_> = by_length.iter().map(|s| fancy_regex::escape(s)).collect();
        let special_pattern = match alternatives.is_empty() {
            true => None,
            false => Some(Regex::new(&alternatives.join("|"))?),
        };

        let named = |key: &str| g.int(&format!("tokenizer.ggml.{key}_token_id"));
        let mut stop: Vec<u32> = ENDINGS
            .iter()
            .filter_map(|e| special.get(*e).copied())
            .collect();
        stop.extend(
            ["eos", "eot", "eom"]
                .iter()
                .filter_map(|k| named(k))
                .map(|i| i as u32),
        );
        let name_of = |key: &str| named(key).and_then(|i| names.get(i)).map(|s| s.to_string());
        Ok(Self {
            bos: name_of("bos"),
            eos: name_of("eos"),
            add_bos: g.flag("tokenizer.ggml.add_bos_token").unwrap_or(false) || whole,
            pieces,
            special_pattern,
            special,
            words,
            ids,
            merges,
            bytes,
            whole,
            ranks,
            spaced: scored && g.flag("tokenizer.ggml.add_space_prefix").unwrap_or(true),
            stop,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = vec![];
        if self.add_bos
            && let Some(bos) = &self.bos
            && !text.starts_with(bos.as_str())
        {
            out.extend(self.special.get(bos));
        }
        let mut at = 0;
        if let Some(p) = &self.special_pattern {
            for m in p.find_iter(text) {
                let m = m?;
                self.encode_plain(&text[at..m.start()], &mut out)?;
                out.push(self.special[m.as_str()]);
                at = m.end();
            }
        }
        self.encode_plain(&text[at..], &mut out)?;
        Ok(out)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let spaced;
        let text = match self.spaced && !text.is_empty() && !text.starts_with(' ') {
            true => {
                spaced = format!(" {text}");
                &spaced
            }
            false => text,
        };
        for word in self.words.find_iter(text) {
            let word = word?.as_str();
            // Without word splitting, only runs of new lines are looked up whole.
            if (!self.whole || word.starts_with('\n'))
                && let Some(id) = self.ids.get(word.as_bytes())
            {
                out.push(*id);
                continue;
            }
            let mut parts = vec![];
            for c in word.chars() {
                let mut buf = [0; 4];
                let c = c.encode_utf8(&mut buf).as_bytes();
                match self.ids.get(c).filter(|_| self.whole) {
                    Some(id) => parts.push(*id),
                    None => {
                        for b in c {
                            let id = self.bytes.get(b).or_else(|| self.ids.get(&[*b][..]));
                            parts.push(*id.context("the tokenizer is missing a byte")?);
                        }
                    }
                }
            }
            self.join(parts, out);
        }
        Ok(())
    }

    /// Joins the best-ranked pair, the leftmost if equal, until none is left.
    fn join(&self, mut parts: Vec<u32>, out: &mut Vec<u32>) {
        const GONE: u32 = u32::MAX;
        let n = parts.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut before: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut queue = BinaryHeap::new();
        let look = |parts: &[u32], a: usize, b: usize| {
            let pair = (parts[a], parts[b]);
            let (rank, joined) = match self.ranks.is_empty() {
                true => *self.merges.get(&pair)?,
                false => {
                    let joined = [self.piece(pair.0), self.piece(pair.1)].concat();
                    let id = *self.ids.get(&joined)?;
                    (self.ranks[id as usize], id)
                }
            };
            Some(Reverse((rank, a, b, pair, joined)))
        };
        queue.extend((1..n).filter_map(|i| look(&parts, i - 1, i)));
        while let Some(Reverse((_, a, b, pair, joined))) = queue.pop() {
            // Skip pairs that changed after they were queued.
            if (parts[a], parts[b]) != pair || next[a] != b {
                continue;
            }
            parts[a] = joined;
            parts[b] = GONE;
            next[a] = next[b];
            if next[a] < n {
                before[next[a]] = a;
                queue.extend(look(&parts, a, next[a]));
            }
            if before[a] < n {
                queue.extend(look(&parts, before[a], a));
            }
        }
        out.extend(parts.into_iter().filter(|p| *p != GONE));
    }

    /// The number of a control token.
    pub fn special(&self, name: &str) -> Option<u32> {
        self.special.get(name).copied()
    }

    pub fn piece(&self, id: u32) -> &[u8] {
        self.pieces.get(id as usize).map_or(&[], Vec::as_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_words_like_the_original_tokenizers() {
        let split = |pre: &str, text: &str| -> Vec<String> {
            let r = Regex::new(&word_pattern(pre).unwrap()).unwrap();
            r.find_iter(text)
                .map(|m| m.unwrap().as_str().to_string())
                .collect()
        };
        assert_eq!(
            split("qwen2", "I'm 123  ok!\n\nyes"),
            ["I", "'m", " ", "1", "2", "3", " ", " ok", "!\n\n", "yes"]
        );
        assert_eq!(split("llama-bpe", "in 12345"), ["in", " ", "123", "45"]);
        assert_eq!(split("tekken", "helloWorld"), ["hello", "World"]);
        assert_eq!(
            split("gpt-4o", "I'm HTTPServer's 1234 a/b//\n"),
            ["I'm", " HTTPServer's", " ", "123", "4", " a", "/b", "//\n"]
        );
    }

    #[test]
    fn maps_every_byte_once() {
        let m = char_bytes();
        assert_eq!(m.len(), 256);
        assert_eq!((m[&'A'], m[&'Ġ'], m[&'Ċ']), (b'A', b' ', b'\n'));
    }

    #[test]
    fn joins_the_best_pairs_first() {
        let names = [
            "h", "e", "l", "o", " ", "ll", "he", "hell", "lo", "\n\n", "\n",
        ];
        let id = |s: &str| names.iter().position(|n| *n == s).unwrap() as u32;
        let pairs = [
            ("l", "l", "ll"),
            ("h", "e", "he"),
            ("l", "o", "lo"),
            ("he", "ll", "hell"),
        ];
        let t = Tokenizer {
            pieces: vec![],
            special: HashMap::new(),
            special_pattern: None,
            words: Regex::new(r"[^\n]+|\n+").unwrap(),
            ids: names
                .iter()
                .map(|n| (n.as_bytes().to_vec(), id(n)))
                .collect(),
            merges: (0..)
                .zip(pairs)
                .map(|(rank, (a, b, j))| ((id(a), id(b)), (rank, id(j))))
                .collect(),
            bytes: [(0xc3, 100), (0xa9, 101)].into(),
            whole: true,
            ranks: vec![],
            spaced: false,
            stop: vec![],
            bos: None,
            eos: None,
            add_bos: false,
        };
        let got = t.encode("hello lo\n\né").unwrap();
        let mut want: Vec<u32> = ["hell", "o", " ", "lo", "\n\n"].map(id).to_vec();
        want.extend([100, 101]);
        assert_eq!(got, want);
    }

    #[test]
    fn joins_what_scores_highest() {
        let names = ["h", "i", " ", "hi", " h", " hi", "ih", "\n"];
        let scores = [0.0, 0.0, 0.0, -2.0, -1.0, -3.0, -0.5, 0.0].map(Meta::Float);
        let t = Tokenizer {
            pieces: names.map(|n| n.as_bytes().to_vec()).to_vec(),
            special: [("[X]".to_string(), 50)].into(),
            special_pattern: Some(Regex::new(r"\[X\]").unwrap()),
            words: Regex::new("(?s).+").unwrap(),
            ids: (0..)
                .zip(names)
                .map(|(i, n)| (n.as_bytes().to_vec(), i))
                .collect(),
            merges: HashMap::new(),
            bytes: HashMap::new(),
            whole: true,
            ranks: ranks(&scores, names.len()).unwrap(),
            spaced: true,
            stop: vec![],
            bos: None,
            eos: None,
            add_bos: false,
        };
        // " h" goes before "hi", so " hi" is made from " h" and "i".
        assert_eq!(t.encode("hi[X] hi\nhi").unwrap(), [5, 50, 5, 7, 3]);
        assert_eq!(t.encode("hih").unwrap(), [4, 6]);
    }
}
