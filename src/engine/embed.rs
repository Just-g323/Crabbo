//! Turns text into one vector each, for searching documents by meaning. This is a
//! small model of its own kind, which reads a text as a whole instead of word by word:
//! BERT and its relatives, EmbeddingGemma, and Qwen 3 made for embeddings.

use super::{
    gguf::{Gguf, Meta, Work},
    gpu::{Gpu, Rotate, Shader, WIDE},
    model::{AHEAD, ALL, At, BOTH, Builder, CHUNK, Heads, Op, plan, run_ops},
    tokenizer::Tokenizer,
    vision::{layer_norm, line},
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use fancy_regex::Regex;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
use unicode_normalization::UnicodeNormalization;
use wgpu::Buffer;

/// The architectures this can run.
pub const ARCHITECTURES: [&str; 3] = ["nomic-bert", "bert", "gemma-embedding"];

pub fn can(architecture: &str) -> bool {
    ARCHITECTURES.contains(&architecture)
}

/// Whether a model file is for embeddings. Some look like one that talks otherwise.
pub fn makes(g: &Gguf) -> bool {
    let kind = g.text("general.architecture").unwrap_or_default();
    can(kind) || (kind == "qwen3" && g.int("qwen3.pooling_type").is_some_and(|p| p > 0))
}

/// Models for finding texts, the best first: part of the name, and what their makers
/// put before a question and before a text.
pub const WAYS: [(&str, &str, &str); 6] = [
    (
        "embeddinggemma",
        "task: search result | query: ",
        "title: none | text: ",
    ),
    ("bge-m3", "", ""),
    (
        "qwen3-embedding",
        "Instruct: Given a question, retrieve passages that answer it\nQuery:",
        "",
    ),
    ("nomic-embed", "search_query: ", "search_document: "),
    (
        "mxbai-embed",
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    ("minilm", "", ""),
];

/// Rows of results collected on the card before they are fetched.
const SHELF: usize = 8192;

/// What a request asks for.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Ask {
    pub texts: Vec<String>,
    /// Cut texts that are too long instead of refusing them.
    pub cut: bool,
    /// Leave the vectors at the length the model gives them.
    pub raw: bool,
    /// Keep only the first few numbers of each vector.
    pub size: Option<usize>,
}

/// Vectors, and how many tokens were read for them.
pub type Vectors = (Vec<Vec<f32>>, usize);

/// BERT's way of splitting text: whole words without accents and capitals, then the
/// longest known pieces of those.
struct Words {
    ids: HashMap<String, u32>,
    longest: usize,
    /// What is dropped, and what counts as a word.
    noise: Regex,
    word: Regex,
    unknown: u32,
}

impl Words {
    fn new(g: &Gguf) -> Result<Self> {
        let family = g.text("tokenizer.ggml.model").unwrap_or("none");
        ensure!(
            family == "bert",
            "its tokenizer type (\"{family}\") isn't supported yet"
        );
        let list = g.list("tokenizer.ggml.tokens");
        let list = list.context("the model has no token list")?;
        let text = |(i, t): (usize, &Meta)| match t {
            Meta::Text(t) => Some((t.clone(), i as u32)),
            _ => None,
        };
        let ids: HashMap<String, u32> = list.iter().enumerate().filter_map(text).collect();
        let unknown = g.int("tokenizer.ggml.unknown_token_id").unwrap_or(100);
        Self::build(ids, unknown as u32)
    }

    fn build(ids: HashMap<String, u32>, unknown: u32) -> Result<Self> {
        let han = r"\x{4E00}-\x{9FFF}\x{3400}-\x{4DBF}\x{20000}-\x{2A6DF}\x{2A700}-\x{2B73F}\x{2B740}-\x{2B81F}\x{2B920}-\x{2CEAF}\x{F900}-\x{FAFF}\x{2F800}-\x{2FA1F}";
        // Signs and Chinese characters are words of their own.
        let alone = format!(r"\p{{P}}$+<=>\^`|~{han}");
        Ok(Self {
            longest: ids.keys().map(|k| k.chars().count()).max().unwrap_or(1),
            ids,
            noise: Regex::new(r"[[\p{M}\p{C}\x{FFFD}]&&[^\s]]")?,
            word: Regex::new(&format!(r"[{alone}]|[^\s{alone}]+"))?,
            unknown,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let plain: String = text.nfd().flat_map(char::to_lowercase).collect();
        let plain = self.noise.replace_all(&plain, "");
        let mut out = vec![];
        for word in self.word.find_iter(&*plain) {
            // The vocabulary marks where a word starts.
            let word: Vec<char> = ['\u{2581}']
                .into_iter()
                .chain(word?.as_str().chars())
                .collect();
            let (start, mut at) = (out.len(), 0);
            while at < word.len() {
                let ends = (at + 1..=word.len().min(at + self.longest)).rev();
                let hit = ends
                    .map(|end| (end, word[at..end].iter().collect::<String>()))
                    .find_map(|(end, piece)| Some((end, *self.ids.get(&piece)?)));
                let Some((end, id)) = hit else {
                    out.truncate(start);
                    out.push(self.unknown);
                    break;
                };
                out.push(id);
                at = end;
            }
        }
        Ok(out)
    }
}

/// The way of XLM-RoBERTa (BGE-M3): of all ways to split a text into known pieces,
/// the one whose scores add up to the most.
struct Pieces {
    ids: HashMap<Vec<u8>, (u32, f32)>,
    longest: usize,
    unknown: (u32, f32),
    /// Replaces characters by simpler ones: a search tree, and the replacements.
    tree: Vec<u32>,
    plain: Vec<u8>,
}

impl Pieces {
    fn new(g: &Gguf) -> Result<Self> {
        let list = |k: &str| g.list(&format!("tokenizer.ggml.{k}")).unwrap_or(&[]);
        let (tokens, scores, kinds) = (list("tokens"), list("scores"), list("token_type"));
        ensure!(
            !tokens.is_empty() && tokens.len() == scores.len(),
            "the token list is damaged"
        );
        let mut ids = HashMap::new();
        let mut least = 0f32;
        for (i, (t, s)) in tokens.iter().zip(scores).enumerate() {
            let normal = matches!(kinds.get(i), None | Some(Meta::Int(1)));
            if let (true, Meta::Text(t), Meta::Float(s)) = (normal, t, s) {
                least = least.min(*s as f32);
                ids.insert(t.clone().into_bytes(), (i as u32, *s as f32));
            }
        }
        let map: Vec<u8> = list("precompiled_charsmap")
            .iter()
            .map(|b| match b {
                Meta::Int(b) => *b as u8,
                _ => 0,
            })
            .collect();
        let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let (tree, plain) = match map.len() {
            0..4 => (vec![], vec![]),
            n => {
                let end = 4 + word(&map) as usize;
                ensure!(end <= n, "the tokenizer's character list is damaged");
                let tree = map[4..end].chunks_exact(4).map(word).collect();
                (tree, map[end..].to_vec())
            }
        };
        let unknown = g.int("tokenizer.ggml.unknown_token_id").unwrap_or(3) as u32;
        Ok(Self {
            longest: ids.keys().map(Vec::len).max().unwrap_or(1),
            ids,
            unknown: (unknown, least - 10.0),
            tree,
            plain,
        })
    }

    /// The longest start of a text that gets replaced, and by what.
    fn simpler(&self, text: &[u8]) -> Option<(usize, &[u8])> {
        let node = |i: u32| self.tree.get(i as usize).copied();
        let base = |n: u32| (n >> 10) << ((n & (1 << 9)) >> 6);
        let mut at = base(node(0)?);
        let mut found = None;
        for (i, c) in text.iter().enumerate() {
            at ^= u32::from(*c);
            let Some(n) = node(at).filter(|n| n & (1 << 31 | 0xff) == u32::from(*c)) else {
                break;
            };
            at ^= base(n);
            if n >> 8 & 1 == 1 {
                found = Some((i + 1, node(at)? & !(1 << 31)));
            }
        }
        let (length, from) = found?;
        let rest = self.plain.get(from as usize..)?;
        Some((length, rest.split(|b| *b == 0).next()?))
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut simple = vec![];
        let mut at = 0;
        while let Some(c) = text[at..].chars().next() {
            let (length, new) = self
                .simpler(&text.as_bytes()[at..])
                .filter(|(n, _)| text.is_char_boundary(at + n))
                .unwrap_or((c.len_utf8(), &text.as_bytes()[at..at + c.len_utf8()]));
            simple.extend_from_slice(new);
            at += length;
        }
        let simple = String::from_utf8_lossy(&simple);
        let words: Vec<&str> = simple.split(' ').filter(|w| !w.is_empty()).collect();
        if words.is_empty() {
            return vec![];
        }
        let text = format!("\u{2581}{}", words.join("\u{2581}"));
        let bytes = text.as_bytes();
        // The best way to reach each byte: its score, and the last piece.
        let mut best = vec![(f32::MIN, 0, 0u32); bytes.len() + 1];
        best[0].0 = 0.0;
        for (at, c) in text.char_indices() {
            let so_far = best[at].0;
            let mut reach = |end: usize, id: u32, score: f32| {
                if so_far + score > best[end].0 {
                    best[end] = (so_far + score, at, id);
                }
            };
            for end in at + 1..=bytes.len().min(at + self.longest) {
                if let Some((id, score)) = self.ids.get(&bytes[at..end]) {
                    reach(end, *id, *score);
                }
            }
            let end = at + c.len_utf8();
            if !self.ids.contains_key(&bytes[at..end]) {
                reach(end, self.unknown.0, self.unknown.1);
            }
        }
        let mut out = vec![];
        let mut end = bytes.len();
        while end > 0 {
            let (_, from, id) = best[end];
            // Unknown pieces in a row count as one.
            if id != self.unknown.0 || out.last() != Some(&id) {
                out.push(id);
            }
            end = from;
        }
        out.reverse();
        out
    }
}

enum Reader {
    Words(Words),
    Pieces(Pieces),
    /// The same as models that talk use.
    Usual(Box<Tokenizer>),
}

impl Reader {
    fn new(g: &Gguf) -> Result<Self> {
        Ok(match g.text("tokenizer.ggml.model") {
            Some("bert") => Self::Words(Words::new(g)?),
            Some("t5") => Self::Pieces(Pieces::new(g)?),
            _ => Self::Usual(Box::new(Tokenizer::new(g)?)),
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Words(w) => w.encode(text),
            Self::Pieces(p) => Ok(p.encode(text)),
            Self::Usual(t) => t.encode(text),
        }
    }
}

/// What makes one vector out of those of all tokens.
#[derive(Clone, Copy, PartialEq)]
enum Pool {
    Mean,
    First,
    Last,
}

/// One layer. All tokens store their keys and values first, because all of them see
/// each other.
struct Block {
    fill: Vec<Op>,
    rest: Vec<Op>,
}

pub struct Embedder {
    pub path: PathBuf,
    g: Gguf,
    words: Reader,
    /// The marks before and after a text.
    ends: [Option<u32>; 2],
    context: usize,
    width: usize,
    /// Word vectors are multiplied by this.
    scale: f32,
    /// Added to every word vector.
    kind: Vec<f32>,
    /// Added at each position.
    positions: Vec<f32>,
    /// For the word vectors, or nothing.
    norm: Option<[Vec<f32>; 2]>,
    /// For the finished ones, or nothing.
    last: Vec<f32>,
    pool: Pool,
    /// Vectors have length 1 even when asked for raw ones, as in Ollama.
    even: bool,
    /// Matrices for the vector of a whole text (EmbeddingGemma).
    dense: Vec<Vec<f32>>,
    eps: f32,
    tile: usize,
    blocks: Vec<Block>,
    /// All tokens, all queries, and those being worked on.
    all: Buffer,
    queries: Buffer,
    x: Buffer,
    q2: Buffer,
    shelf: Buffer,
}

impl Embedder {
    pub fn load(gpu: &mut Gpu, path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let memory = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let invalid = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = Self::build(gpu, g, path);
        let invalid = pollster::block_on(invalid.pop());
        ensure!(
            pollster::block_on(memory.pop()).is_none(),
            "the graphics card has no memory left for the embedding model"
        );
        if let Some(e) = invalid {
            return Err(anyhow!("the graphics card refused the model: {e}"));
        }
        out
    }

    fn build(gpu: &mut Gpu, g: Gguf, path: &Path) -> Result<Self> {
        ensure!(makes(&g), "this model can't make embeddings here");
        let arch = g.text("general.architecture").unwrap_or_default();
        let key = |k: &str| format!("{arch}.{k}");
        let int = |k: &str| {
            g.int(&key(k))
                .with_context(|| format!("the model is missing {k}"))
        };
        let pool = match g.int(&key("pooling_type")).unwrap_or(1) {
            1 => Some(Pool::Mean),
            2 => Some(Pool::First),
            3 => Some(Pool::Last),
            _ => None,
        };
        let pool = pool.filter(|_| g.int(&key("expert_count")).is_none());
        let pool = pool.context("this kind of embedding model isn't supported yet")?;
        g.read_ahead(&["blk.", "token"]);
        let has = |n: &str| g.tensors.contains_key(n);
        let (is_gemma, is_qwen) = (arch == "gemma-embedding", arch == "qwen3");
        // Newer ones norm what goes into a step, older ones what comes out.
        let newer = is_gemma || is_qwen;
        let (width, inner) = (int("embedding_length")?, int("feed_forward_length")?);
        let (count, heads) = (int("block_count")?, int("attention.head_count")?.max(1));
        let kv_heads = g.int(&key("attention.head_count_kv")).unwrap_or(heads);
        let kv_heads = kv_heads.max(1);
        let context = int("context_length")?.min(8192);
        let head = g.int(&key("attention.key_length"));
        let head = head.unwrap_or(width / heads);
        ensure!(
            (1..=128).contains(&count)
                && (32..=8192).contains(&width)
                && (32..=1 << 15).contains(&inner)
                && context >= 8
                && (8..=1024).contains(&head)
                && heads <= 256
                && (newer || heads * head == width)
                && heads % kv_heads == 0
                && head % 8 == 0
                && [width, inner, heads * head, kv_heads * head]
                    .iter()
                    .all(|n| n % 32 == 0),
            "the model has an unusual shape that isn't supported"
        );
        let words = Reader::new(&g)?;
        let mark = |k: &str| g.int(&format!("tokenizer.ggml.{k}_token_id"));
        let ends = match &words {
            Reader::Words(_) => [
                mark("bos").or(mark("cls")).or(Some(101)),
                mark("seperator").or(Some(102)),
            ],
            Reader::Pieces(_) => [mark("bos"), mark("eos")],
            // It puts the first one there itself.
            Reader::Usual(_) => {
                let ends = g.flag("tokenizer.ggml.add_eos_token").unwrap_or(is_qwen);
                [None, mark("eos").filter(|_| ends)]
            }
        };
        let ends = ends.map(|e| e.map(|id| id as u32));
        let table = g.tensor("token_embd.weight")?;
        let known = g.list("tokenizer.ggml.tokens").map_or(0, |t| t.len());
        ensure!(
            table.cols() == width && known <= table.rows(),
            "token_embd has the wrong size"
        );
        let floats = |n: &str, len: usize| -> Result<Vec<f32>> {
            if !has(n) {
                return Ok(vec![]);
            }
            let mut all = g.floats(g.tensor(n)?)?;
            ensure!(all.len() >= len, "{n} has the wrong size");
            all.truncate(len);
            Ok(all)
        };
        let kind = floats("token_types.weight", width)?;
        let positions = floats("position_embd.weight", width * context)?;
        let norm = match has("token_embd_norm.weight") {
            true => Some([
                floats("token_embd_norm.weight", width)?,
                floats("token_embd_norm.bias", width)?,
            ]),
            false => None,
        };
        let mut dense = vec![];
        for n in ["dense_2.weight", "dense_3.weight"] {
            if has(n) {
                dense.push(g.floats(g.tensor(n)?)?);
            }
        }
        ensure!(
            dense.is_empty()
                || (dense.len() == 2
                    && dense[0].len() % width == 0
                    && dense[1].len() == dense[0].len()),
            "the last matrices have the wrong size"
        );
        let eps = g.float(&key("attention.layer_norm_epsilon"));
        let eps = eps.or(g.float(&key("attention.layer_norm_rms_epsilon")));
        let eps = eps.unwrap_or(1e-12);

        let slots = (context + WIDE).next_multiple_of(4 * CHUNK);
        // Without room for scores there can be more at once.
        let (at_once, tile) = match gpu.attends(head / 4) {
            true => (1, 4 * CHUNK),
            false => (CHUNK, CHUNK),
        };
        let (all_heads, kv_width) = (heads * head, kv_heads * head);
        let widest = width.max(inner).max(all_heads);
        let size = |n: usize| gpu.buffer(tile * n * 4);
        let [x, h, h2] = std::array::from_fn(|_| size(width));
        let [q, q2, k, v, out] = std::array::from_fn(|_| size(all_heads));
        let [up, gate, gated] = std::array::from_fn(|_| size(inner));
        let scores = gpu.buffer(at_once * heads * slots * 4);
        let caches = [(); 2].map(|_| gpu.buffer(kv_width * slots * 2));
        let [all, queries] = [width, all_heads].map(|w| gpu.buffer(slots * w * 4));
        let half = head / 2;
        let turns = |k: &str, usual: f32| {
            let base = g.float(&key(k)).unwrap_or(usual);
            let turns = (0..half).map(|i| base.powf(-(i as f32) / half as f32));
            gpu.upload_floats(&turns.collect::<Vec<f32>>())
        };
        let far_turns = turns("rope.freq_base", 10000.0);
        let near_turns = turns("rope.freq_base_swa", 10000.0);
        let ones = gpu.upload_floats(&vec![1.0; tile * inner]);
        let unused = gpu.buffer(16);
        let small = (
            gpu.buffer(tile * widest),
            gpu.buffer(tile * widest / 32 * 8),
        );
        let near = match is_gemma {
            true => g.int(&key("attention.sliding_window")).unwrap_or(0),
            false => 0,
        };
        // Older ones that don't know about turning have a list of positions.
        let rotate = match positions.is_empty() {
            true => Rotate::Halves,
            false => Rotate::None,
        };
        let mut b = Builder {
            aside: false,
            places: vec![],
            fetches: vec![],
            hosts: HashMap::new(),
            work: Work::default(),
            gpu,
            g: &g,
            small,
            fine: false,
        };

        let (n4, slots4, half4) = ((head / 4) as u32, slots as u32, (half / 4) as u32);
        let head_plan = |count: usize| {
            let count = count as u32;
            plan(move |t, At { pos, .. }| {
                (
                    [n4, count, pos as u32, slots4, eps.to_bits(), half4, 0, 0],
                    [t as u32, count, 1],
                )
            })
        };
        let scale = 1.0 / (head as f32).sqrt();
        let (heads4, share) = (heads as u32, (heads / kv_heads) as u32);
        let norm_op = |b: &mut Builder, name: &str, [from, to]: [&Buffer; 2]| {
            let w = b.vector(&format!("{name}.weight"), width)?;
            if newer {
                return anyhow::Ok(b.norm(false, [from, &w, to], width, eps));
            }
            let bias = b.vector(&format!("{name}.bias"), width)?;
            let n4 = (width / 4) as u32;
            anyhow::Ok(b.op(
                Shader::LayerNorm { spread: false },
                &[from, &w, &bias, to],
                plan(move |t, _| ([n4, eps.to_bits(), 0, 0, 0, 0, 0, 0], [t as u32, 1, 1])),
            ))
        };

        let mut blocks = vec![];
        for i in 0..count {
            let name = |n: &str| format!("blk.{i}.{n}");
            // Every sixth of Gemma's layers sees the whole text.
            let near = near > 0 && i % 6 != 5;
            let turns = if near { &near_turns } else { &far_turns };
            let window = match (near, is_qwen) {
                (true, _) => {
                    (g.int(&key("attention.sliding_window")).unwrap_or(0) / 2 + 1) as u32
                        | AHEAD
                        | BOTH
                }
                (_, true) => ALL,
                _ => ALL | AHEAD,
            };
            let begin = |b: &mut Builder, name: &str, from: &Buffer| -> Result<Op> {
                if !newer {
                    return Ok(b.each(Shader::Spread, &[from, &h], width, [0, 0]));
                }
                let w = b.vector(&format!("{name}.weight"), width)?;
                Ok(b.norm(true, [&x, &w, &h], width, eps))
            };
            let mut fill = vec![begin(&mut b, &name("attn_norm"), &x)?];
            let joined = has(&name("attn_qkv.weight"));
            for (part, (letter, to, rows)) in [
                ("q", &q, all_heads),
                ("k", &k, kv_width),
                ("v", &v, kv_width),
            ]
            .into_iter()
            .enumerate()
            {
                let (tensor, part) = match joined {
                    true => (name("attn_qkv"), Some(part)),
                    false => (name(&format!("attn_{letter}")), None),
                };
                line(&mut b, &mut fill, &tensor, [width, rows], [&h, to], part)?;
            }
            for (letter, from, to, count) in [
                ("q", &q, &q2, heads),
                ("k", &k, &caches[0], kv_heads),
                ("v", &v, &caches[1], kv_heads),
            ] {
                let shader = Shader::Heads {
                    rotate: if letter == "v" { Rotate::None } else { rotate },
                    norm: newer && letter != "v",
                    cache: letter != "q",
                    grid: false,
                };
                let w = match newer && letter != "v" {
                    true => b.vector(&name(&format!("attn_{letter}_norm.weight")), head)?,
                    false => unused.clone(),
                };
                fill.push(b.op(shader, &[from, turns, &w, to], head_plan(count)));
            }

            let parts = Heads {
                q: &q2,
                caches: [&caches[0], &caches[1]],
                scores: &scores,
                sinks: None,
                out: &out,
                n4,
                heads: heads4,
                soft: 0,
            };
            let mut rest = b.attend(parts, move |t, at| {
                let end = at.end.unwrap_or(at.pos + t) as u32;
                [
                    n4,
                    heads4,
                    at.pos as u32,
                    slots4,
                    end,
                    share,
                    scale.to_bits(),
                    window,
                ]
            });
            line(
                &mut b,
                &mut rest,
                &name("attn_output"),
                [all_heads, width],
                [&out, &h],
                None,
            )?;
            // Adds a step's result, with the norm in the place where the model has it.
            // Older ones have what comes next in h2 or x then.
            let settle = |b: &mut Builder, rest: &mut Vec<Op>, second: bool| -> Result<()> {
                if newer {
                    let mut from = &h;
                    if is_gemma {
                        let after = if second {
                            "post_ffw_norm"
                        } else {
                            "post_attention_norm"
                        };
                        rest.push(norm_op(b, &name(after), [&h, &h2])?);
                        from = &h2;
                    }
                    rest.push(b.add(&x, from, width, 1.0));
                } else if second {
                    rest.push(b.add(&h2, &h, width, 1.0));
                    rest.push(norm_op(b, &name("layer_output_norm"), [&h2, &x])?);
                } else {
                    rest.push(b.add(&x, &h, width, 1.0));
                    rest.push(norm_op(b, &name("attn_output_norm"), [&x, &h2])?);
                }
                Ok(())
            };
            settle(&mut b, &mut rest, false)?;

            rest.push(begin(&mut b, &name("ffn_norm"), &h2)?);
            let gates = has(&name("ffn_gate.weight"));
            let mut parts = vec![("ffn_up", &up)];
            parts.extend(gates.then_some(("ffn_gate", &gate)));
            for (part, to) in parts {
                line(
                    &mut b,
                    &mut rest,
                    &name(part),
                    [width, inner],
                    [&h, to],
                    None,
                )?;
            }
            let act = Shader::Gate {
                gelu: is_gemma || !gates,
            };
            let pair = if gates { [&gate, &up] } else { [&up, &ones] };
            rest.push(b.each(act, &[pair[0], pair[1], &gated], inner, [0, 0]));
            line(
                &mut b,
                &mut rest,
                &name("ffn_down"),
                [inner, width],
                [&gated, &h],
                None,
            )?;
            settle(&mut b, &mut rest, true)?;
            blocks.push(Block { fill, rest });
        }
        gpu.sent()?;
        let scale = if is_gemma { (width as f32).sqrt() } else { 1.0 };
        let last = floats("output_norm.weight", width)?;
        let even = arch != "nomic-bert" && !matches!(words, Reader::Pieces(_));
        Ok(Self {
            path: path.into(),
            words,
            ends,
            context,
            width,
            scale,
            kind,
            positions,
            norm,
            last,
            pool,
            even,
            dense,
            eps,
            tile,
            blocks,
            all,
            queries,
            x,
            q2,
            shelf: gpu.buffer(SHELF.max(slots) * width * 4),
            g,
        })
    }

    /// The tokens of a text, or nothing if it is too long.
    fn tokens(&self, text: &str, cut: bool) -> Result<Option<Vec<u32>>> {
        let mut tokens = self.words.encode(text)?;
        let room = self.context - self.ends.iter().flatten().count();
        if tokens.len() > room {
            if !cut {
                return Ok(None);
            }
            tokens.truncate(room);
        }
        if let Some(id) = self.ends[0] {
            tokens.insert(0, id);
        }
        tokens.extend(self.ends[1]);
        // Nothing at all still needs an answer.
        if tokens.is_empty() {
            tokens.push(0);
        }
        Ok(Some(tokens))
    }

    /// Sends one text through the model. Its vectors go on the shelf from `at` on.
    fn read(&self, gpu: &Gpu, tokens: &[u32], at: usize) -> Result<()> {
        let (n, w) = (tokens.len(), self.width);
        let table = self.g.tensor("token_embd.weight")?;
        let mut first = vec![0.0; n * w];
        let mut places = self.positions.chunks_exact(w);
        for (row, t) in first.chunks_exact_mut(w).zip(tokens) {
            self.g.row(table, *t as usize, row)?;
            row.iter_mut().for_each(|v| *v *= self.scale);
            for add in [&self.kind[..], places.next().unwrap_or(&[])] {
                row.iter_mut().zip(add).for_each(|(v, k)| *v += k);
            }
            if let Some(norm) = &self.norm {
                layer_norm(row, norm, self.eps);
            }
        }
        gpu.queue
            .write_buffer(&self.all, 0, bytemuck::cast_slice(&first));
        let row = (w * 4) as u64;
        // Heads may be wider in all than the vectors.
        let q_row = row * self.queries.size() / self.all.size();
        let tiles: Vec<_> = (0..n)
            .step_by(self.tile)
            .map(|pos| {
                let real = self.tile.min(n - pos);
                let here = At { pos, end: Some(n) };
                let sizes = [real.next_multiple_of(WIDE), real];
                (pos as u64 * row, real as u64 * row, sizes, here)
            })
            .collect();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for block in &self.blocks {
            for (at, bytes, sizes, here) in &tiles {
                enc.copy_buffer_to_buffer(&self.all, *at, &self.x, 0, *bytes);
                run_ops(&mut enc, block.fill.iter(), *sizes, *here);
                let [at, bytes] = [at, bytes].map(|n| n / row * q_row);
                enc.copy_buffer_to_buffer(&self.q2, 0, &self.queries, at, bytes);
            }
            for (at, bytes, sizes, here) in &tiles {
                enc.copy_buffer_to_buffer(&self.all, *at, &self.x, 0, *bytes);
                let [from, size] = [at, bytes].map(|n| n / row * q_row);
                enc.copy_buffer_to_buffer(&self.queries, from, &self.q2, 0, size);
                run_ops(&mut enc, block.rest.iter(), *sizes, *here);
                enc.copy_buffer_to_buffer(&self.x, 0, &self.all, *at, *bytes);
            }
        }
        enc.copy_buffer_to_buffer(&self.all, 0, &self.shelf, at as u64 * row, n as u64 * row);
        gpu.queue.submit([enc.finish()]);
        Ok(())
    }

    /// Takes the finished vectors from the shelf, and makes one for each text.
    fn collect(&self, gpu: &Gpu, counts: &mut Vec<usize>, out: &mut Vec<Vec<f32>>) -> Result<()> {
        let rows: usize = counts.iter().sum();
        if rows == 0 {
            return Ok(());
        }
        let bytes = rows * self.width * 4;
        let reader = gpu.reader(bytes);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.shelf, 0, &reader, 0, bytes as u64);
        gpu.queue.submit([enc.finish()]);
        let got = gpu.read(&reader)?;
        let mut rows = got.chunks_exact(self.width);
        for n in counts.drain(..) {
            let mut mean = vec![0.0; self.width];
            for (i, row) in rows.by_ref().take(n).enumerate() {
                let part = match self.pool {
                    Pool::Mean => 1.0 / n as f32,
                    Pool::First if i == 0 => 1.0,
                    Pool::Last if i == n - 1 => 1.0,
                    _ => continue,
                };
                if self.last.is_empty() {
                    mean.iter_mut().zip(row).for_each(|(m, v)| *m += v * part);
                    continue;
                }
                let square = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
                let k = part / (square + self.eps).sqrt();
                let row = row.iter().zip(&self.last);
                mean.iter_mut()
                    .zip(row)
                    .for_each(|(m, (v, w))| *m += v * w * k);
            }
            for w in &self.dense {
                let rows = w.chunks_exact(mean.len());
                mean = rows
                    .map(|w| w.iter().zip(&mean).map(|(a, b)| a * b).sum())
                    .collect();
            }
            ensure!(
                mean.iter().all(|v| v.is_finite()),
                "the model's output is broken (not a number)"
            );
            out.push(mean);
        }
        Ok(())
    }

    /// Works out the vectors. The inner error is one the request itself caused.
    pub fn run(&self, gpu: &Gpu, ask: &Ask) -> Result<Result<Vectors, String>> {
        let mut all = vec![];
        for text in &ask.texts {
            match self.tokens(text, ask.cut)? {
                Some(t) => all.push(t),
                None => return Ok(Err("the input length exceeds the context length".into())),
            }
        }
        if let Some(n) = ask.size.filter(|n| !(1..=self.width).contains(n)) {
            let most = self.width;
            return Ok(Err(format!(
                "the model can't give {n} dimensions, only 1 to {most}"
            )));
        }
        let (mut out, mut waiting, mut used) = (vec![], vec![], 0);
        for tokens in &all {
            if used + tokens.len() > SHELF {
                self.collect(gpu, &mut waiting, &mut out)?;
                used = 0;
            }
            self.read(gpu, tokens, used)?;
            waiting.push(tokens.len());
            used += tokens.len();
        }
        self.collect(gpu, &mut waiting, &mut out)?;
        for v in &mut out {
            v.truncate(ask.size.unwrap_or(self.width));
            if !ask.raw || self.even {
                let length = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                v.iter_mut().for_each(|x| *x /= length);
            }
        }
        Ok(Ok((out, all.iter().map(Vec::len).sum())))
    }
}

impl Ask {
    /// Reads an OpenAI-style request.
    pub fn parse(body: &serde_json::Value) -> Result<Self> {
        let words = "\"input\" must be a text or a list of texts";
        let input = &body["input"];
        let texts = match (input.as_str(), input.as_array()) {
            (Some(t), _) => vec![t.to_string()],
            (_, Some(list)) => {
                let texts = list.iter().map(|t| t.as_str().map(String::from));
                texts.collect::<Option<_>>().context(words)?
            }
            _ => bail!(words),
        };
        let size = &body["dimensions"];
        Ok(Self {
            texts,
            cut: body["truncate"].as_bool().unwrap_or(true),
            raw: body["raw"].as_bool().unwrap_or(false),
            // Ollama's apps send 0 for all of them.
            size: match size.as_u64() {
                _ if size.is_null() => None,
                Some(0) => None,
                Some(n) => Some(n as usize),
                None => bail!("\"dimensions\" must be a whole number"),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn splits_words_like_bert() {
        let list = ["▁hello", "▁wor", "ld", "▁cafe", "▁+", "▁京", "▁a", "b"];
        let ids = list.iter().zip(1..).map(|(t, i)| (t.to_string(), i));
        let w = Words::build(ids.collect(), 100).unwrap();
        let read = |t: &str| w.encode(t).unwrap();
        assert_eq!(read(" Hello,\tWORLD "), [1, 100, 2, 3]);
        assert_eq!(read("Café+京京\u{200b}"), [4, 5, 6, 6]);
        // One unknown piece makes the whole word unknown.
        assert_eq!(read("abx ab"), [100, 7, 8]);
        assert!(read(" \n ").is_empty());
    }

    #[test]
    fn reads_requests() {
        let ask = Ask::parse(&json!({"input": "a", "dimensions": 64})).unwrap();
        assert_eq!((ask.texts.len(), ask.size, ask.cut), (1, Some(64), true));
        let ask = Ask::parse(&json!({"input": ["a", "b"], "truncate": false}));
        assert_eq!(ask.unwrap().texts, ["a", "b"]);
        for bad in [json!({}), json!({"input": [1, 2]}), json!({"input": 3})] {
            assert!(Ask::parse(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn splits_text_by_score() {
        let list = [
            ("\u{2581}hel", -1.0),
            ("lo", -1.0),
            ("\u{2581}hello", -3.0),
            ("\u{2581}", -2.0),
            ("a", -1.0),
        ];
        let ids = list
            .iter()
            .zip(10..)
            .map(|((t, s), i)| (t.as_bytes().to_vec(), (i, *s)));
        let p = Pieces {
            ids: ids.collect(),
            longest: 8,
            unknown: (3, -13.0),
            tree: vec![],
            plain: vec![],
        };
        assert_eq!(p.encode("  hello  a "), [10, 11, 13, 14]);
        // Unknown ones in a row become one.
        assert_eq!(p.encode("xyza"), [13, 3, 14]);
        assert!(p.encode("  ").is_empty());
    }
}
