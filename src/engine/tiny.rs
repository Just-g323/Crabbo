//! Tiny made-up models of the newer kinds, checked against plain sums. That needs
//! no downloads, and finds what real models would only answer a bit worse for.
use super::{cpu, gguf::Gguf, gpu::Gpu, model};
use std::path::PathBuf;

const WIDTH: usize = 64;
const HEADS: usize = 2;
const HEAD: usize = 32;
const INNER: usize = 96;
const VOCAB: usize = 64;
const EXPERTS: usize = 8;
const USED: usize = 4;
const EPS: f32 = 1e-5;
/// It looks back over so many tokens in the layer for nearby text.
const NEAR: usize = 5;
/// Gemma 2 squeezes scores to stay within this.
const LIMIT: f32 = 2.0;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Lfm2,
    Lfm2Moe,
    Lfm3,
    Phi,
    Gemma2,
    Gemma3,
    Glm4,
    Mixtral,
}
use Kind::*;

struct Toy {
    kind: Kind,
    seed: u32,
    meta: Vec<u8>,
    metas: u64,
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
}

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl Toy {
    fn noise(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.seed >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
    fn arch(&self) -> &'static str {
        match self.kind {
            Lfm2 => "lfm2",
            Lfm2Moe => "lfm2moe",
            Lfm3 => "lfm3",
            Phi => "phi3",
            Gemma2 => "gemma2",
            Gemma3 => "gemma3",
            Glm4 => "glm4",
            Mixtral => "llama",
        }
    }
    fn key(&mut self, name: &str, kind: u32, value: &[u8]) {
        let name = match name.contains("general") {
            true => name.to_string(),
            false => format!("{}.{name}", self.arch()),
        };
        text(&mut self.meta, &name);
        self.meta.extend(kind.to_le_bytes());
        self.meta.extend(value);
        self.metas += 1;
    }
    fn int(&mut self, name: &str, v: usize) {
        self.key(name, 4, &(v as u32).to_le_bytes());
    }
    fn float(&mut self, name: &str, v: f32) {
        self.key(name, 6, &v.to_le_bytes());
    }
    fn list(&mut self, name: &str, kind: u32, v: &[u32]) {
        let mut out = kind.to_le_bytes().to_vec();
        out.extend((v.len() as u64).to_le_bytes());
        for v in v {
            match kind {
                7 => out.push(*v as u8),
                _ => out.extend(v.to_le_bytes()),
            }
        }
        self.key(name, 9, &out);
    }
    /// Weights that signed bytes hold exactly.
    fn matrix(&mut self, name: &str, dims: &[usize], scale: f32) {
        let count = dims.iter().product();
        let mut w: Vec<f32> = (0..count)
            .map(|_| (self.noise() * 127.0).round() / 127.0 * scale)
            .collect();
        w.iter_mut().step_by(32).for_each(|v| *v = scale);
        self.tensors.push((name.into(), dims.to_vec(), w));
    }
    /// Numbers around 1.
    fn vector(&mut self, name: &str, dims: &[usize]) {
        let count = dims.iter().product();
        let w = (0..count).map(|_| 1.0 + self.noise() * 0.5).collect();
        self.tensors.push((name.into(), dims.to_vec(), w));
    }
    fn w(&self, name: &str) -> &[f32] {
        &self.tensors.iter().find(|t| t.0 == name).expect(name).2
    }
    fn has(&self, name: &str) -> bool {
        self.tensors.iter().any(|t| t.0 == name)
    }

    fn new(kind: Kind) -> Self {
        let mut t = Self {
            kind,
            // With 11, two of Mixtral's experts are nearly tied for the last place, and
            // rounding decides.
            seed: if kind == Mixtral { 12 } else { 11 },
            meta: vec![],
            metas: 0,
            tensors: vec![],
        };
        let mut arch = vec![];
        text(&mut arch, t.arch());
        t.key("general.architecture", 8, &arch);
        let layers = t.layers();
        t.int("block_count", layers);
        t.int("context_length", 4096);
        t.int("embedding_length", WIDTH);
        t.int("feed_forward_length", INNER);
        t.int("attention.head_count", HEADS);
        t.float("attention.layer_norm_rms_epsilon", EPS);
        t.float("rope.freq_base", t.base());
        if kind == Phi {
            t.int("attention.head_count_kv", 1);
            t.int("rope.dimension_count", 24);
            t.int("rope.scaling.original_context_length", 64);
            t.float("rope.scaling.attn_factor", 1.19);
            t.vector("rope_factors_long.weight", &[12]);
            t.vector("rope_factors_short.weight", &[12]);
        } else if matches!(kind, Gemma2 | Gemma3 | Glm4 | Mixtral) {
            t.int("attention.head_count_kv", 1);
            t.int("attention.key_length", HEAD);
        } else {
            t.list("attention.head_count_kv", 5, &[0, 1, 0, 1]);
            t.int("shortconv.l_cache", t.kept() + 1);
        }
        if kind == Glm4 {
            t.int("rope.dimension_count", 24);
        }
        if kind == Gemma2 {
            t.int("attention.sliding_window", NEAR);
            // Low enough to matter here
            t.float("attn_logit_softcapping", LIMIT);
            t.float("final_logit_softcapping", LIMIT);
        }
        if kind == Gemma3 {
            t.int("attention.sliding_window", NEAR);
            let mut name = vec![];
            text(&mut name, "linear");
            t.key("rope.scaling.type", 8, &name);
            t.float("rope.scaling.factor", 8.0);
        }
        if kind == Lfm3 {
            t.int("attention.sliding_window", NEAR);
            t.list("attention.sliding_window_pattern", 7, &[0, 1, 0, 0]);
            t.float("rope.freq_base_swa", 500.0);
            t.vector("rope_freqs.weight", &[HEAD / 2]);
        }
        if kind == Mixtral {
            t.int("expert_count", EXPERTS);
            t.int("expert_used_count", USED);
        }
        if kind == Lfm2Moe {
            t.int("expert_count", EXPERTS);
            t.int("expert_used_count", USED);
            t.int("expert_feed_forward_length", 32);
            t.int("expert_gating_func", 2);
        }
        t.matrix("token_embd.weight", &[WIDTH, VOCAB], 1.0);
        let end = match kind {
            Lfm2 | Lfm2Moe => "token_embd_norm.weight",
            _ => "output_norm.weight",
        };
        t.vector(end, &[WIDTH]);
        for i in 0..layers {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            t.vector(&n("attn_norm"), &[WIDTH]);
            t.vector(&n("ffn_norm"), &[WIDTH]);
            if matches!(kind, Lfm3 | Gemma2 | Gemma3 | Glm4) {
                t.vector(&n("post_attention_norm"), &[WIDTH]);
                t.vector(&n("post_ffw_norm"), &[WIDTH]);
            }
            let s = 0.15;
            if kind == Phi {
                t.matrix(&n("attn_qkv"), &[WIDTH, 4 * HEAD], s);
                t.matrix(&n("attn_output"), &[WIDTH, WIDTH], s);
            } else if i % 2 == 0 && t.mixes() {
                t.matrix(&n("shortconv.in_proj"), &[WIDTH, 3 * WIDTH], s);
                t.matrix(&n("shortconv.out_proj"), &[WIDTH, WIDTH], s);
                t.vector(&n("shortconv.conv"), &[t.kept() + 1, WIDTH]);
            } else {
                t.matrix(&n("attn_q"), &[WIDTH, 2 * HEAD], s);
                t.matrix(&n("attn_k"), &[WIDTH, HEAD], s);
                t.matrix(&n("attn_v"), &[WIDTH, HEAD], s);
                if kind == Glm4 {
                    for (part, rows) in [("q", 2 * HEAD), ("k", HEAD), ("v", HEAD)] {
                        t.vector(&format!("blk.{i}.attn_{part}.bias"), &[rows]);
                    }
                } else if !matches!(kind, Gemma2 | Mixtral) {
                    t.vector(&n("attn_q_norm"), &[HEAD]);
                    t.vector(&n("attn_k_norm"), &[HEAD]);
                }
                t.matrix(&n("attn_output"), &[WIDTH, WIDTH], s);
                if kind == Lfm3 {
                    t.matrix(&n("attn_gate"), &[WIDTH, HEADS], s);
                }
            }
            if (kind == Lfm2Moe && i > 0) || kind == Mixtral {
                let inner = t.expert_inner();
                t.matrix(&n("ffn_gate_inp"), &[WIDTH, EXPERTS], s);
                if kind == Lfm2Moe {
                    t.vector(&format!("blk.{i}.exp_probs_b.bias"), &[EXPERTS]);
                }
                t.matrix(&n("ffn_gate_exps"), &[WIDTH, inner, EXPERTS], s);
                t.matrix(&n("ffn_up_exps"), &[WIDTH, inner, EXPERTS], s);
                t.matrix(&n("ffn_down_exps"), &[inner, WIDTH, EXPERTS], s);
            } else if matches!(kind, Phi | Glm4) {
                t.matrix(&n("ffn_up"), &[WIDTH, 2 * INNER], s);
                t.matrix(&n("ffn_down"), &[INNER, WIDTH], s);
            } else {
                t.matrix(&n("ffn_gate"), &[WIDTH, INNER], s);
                t.matrix(&n("ffn_up"), &[WIDTH, INNER], s);
                t.matrix(&n("ffn_down"), &[INNER, WIDTH], s);
            }
        }
        t
    }

    fn expert_inner(&self) -> usize {
        if self.kind == Mixtral { INNER } else { 32 }
    }

    fn layers(&self) -> usize {
        // Every sixth layer of Gemma is another kind.
        if self.kind == Gemma3 { 6 } else { 4 }
    }

    /// Whether every other layer only mixes neighbours.
    fn mixes(&self) -> bool {
        matches!(self.kind, Lfm2 | Lfm2Moe | Lfm3)
    }

    fn base(&self) -> f32 {
        if self.kind == Gemma3 { 1e6 } else { 1e4 }
    }

    fn kept(&self) -> usize {
        if self.kind == Lfm3 { 6 } else { 2 }
    }

    fn write(&self) -> PathBuf {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend(self.metas.to_le_bytes());
        out.extend(&self.meta);
        let mut at = 0u64;
        for (name, dims, w) in &self.tensors {
            text(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            dims.iter()
                .for_each(|d| out.extend((*d as u64).to_le_bytes()));
            out.extend(0u32.to_le_bytes());
            out.extend(at.to_le_bytes());
            at += (w.len() as u64 * 4).next_multiple_of(32);
        }
        for (_, _, w) in &self.tensors {
            out.resize(out.len().next_multiple_of(32), 0);
            w.iter().for_each(|v| out.extend(v.to_le_bytes()));
        }
        out.resize(out.len().next_multiple_of(32), 0);
        let name = format!("crabbo-tiny-{}-{:?}.gguf", std::process::id(), self.kind);
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, out).unwrap();
        path
    }

    /// The scores after the last token, the slow and simple way.
    fn scores(&self, tokens: &[u32], context: usize) -> Vec<f32> {
        let embed = self.w("token_embd.weight");
        let mut x: Vec<Vec<f32>> = tokens
            .iter()
            .map(|t| embed[*t as usize * WIDTH..][..WIDTH].to_vec())
            .collect();
        let gelu = matches!(self.kind, Gemma2 | Gemma3);
        if gelu {
            let k = (WIDTH as f32).sqrt();
            x.iter_mut().flatten().for_each(|v| *v *= k);
        }
        for i in 0..self.layers() {
            let w = |s: &str| self.w(&format!("blk.{i}.{s}.weight"));
            let has = |s: &str| self.has(&format!("blk.{i}.{s}.weight"));
            let h: Vec<_> = x.iter().map(|x| norm(x, w("attn_norm"))).collect();
            let seen = match has("shortconv.conv") {
                true => self.short(&h, i),
                false => self.attend(&h, i, context),
            };
            for (x, mut y) in x.iter_mut().zip(seen) {
                if has("post_attention_norm") {
                    y = norm(&y, w("post_attention_norm"));
                }
                add(x, &y, 1.0);
                let h = norm(x, w("ffn_norm"));
                let mut y = match has("ffn_gate_inp") {
                    true => self.experts(&h, i),
                    false if has("ffn_gate") => {
                        let up = times(w("ffn_up"), &h);
                        times(w("ffn_down"), &gated(&times(w("ffn_gate"), &h), &up, gelu))
                    }
                    false => {
                        let both = times(w("ffn_up"), &h);
                        times(w("ffn_down"), &gated(&both[..INNER], &both[INNER..], gelu))
                    }
                };
                if has("post_ffw_norm") {
                    y = norm(&y, w("post_ffw_norm"));
                }
                add(x, &y, 1.0);
            }
        }
        let end = match self.has("output_norm.weight") {
            true => "output_norm.weight",
            false => "token_embd_norm.weight",
        };
        let out = times(embed, &norm(x.last().unwrap(), self.w(end)));
        out.into_iter().map(|v| self.squeezed(v)).collect()
    }

    fn squeezed(&self, v: f32) -> f32 {
        match self.kind {
            Gemma2 => (v / LIMIT).tanh() * LIMIT,
            _ => v,
        }
    }

    fn short(&self, h: &[Vec<f32>], i: usize) -> Vec<Vec<f32>> {
        let w = |s: &str| self.w(&format!("blk.{i}.shortconv.{s}.weight"));
        let n = self.kept() + 1;
        let parts: Vec<_> = h.iter().map(|h| times(w("in_proj"), h)).collect();
        let one = |t: usize| {
            let y: Vec<f32> = (0..WIDTH)
                .map(|c| {
                    let mut sum = 0.0;
                    for back in 0..n.min(t + 1) {
                        let p = &parts[t - back];
                        sum += w("conv")[c * n + n - 1 - back] * p[c] * p[2 * WIDTH + c];
                    }
                    sum * parts[t][WIDTH + c]
                })
                .collect();
            times(w("out_proj"), &y)
        };
        (0..h.len()).map(one).collect()
    }

    fn attend(&self, h: &[Vec<f32>], i: usize, context: usize) -> Vec<Vec<f32>> {
        let w = |s: &str| self.w(&format!("blk.{i}.{s}.weight"));
        let near = match self.kind {
            Lfm3 => i == 1,
            Gemma2 => i % 2 == 0,
            Gemma3 => i < 5,
            _ => false,
        };
        let turned = if matches!(self.kind, Phi | Glm4) {
            12
        } else {
            HEAD / 2
        };
        let (ones, eights) = ([1.0; HEAD], [8.0; HEAD]);
        let factors = match self.kind {
            Phi if context > 64 => self.w("rope_factors_long.weight"),
            Phi => self.w("rope_factors_short.weight"),
            Lfm3 if !near => self.w("rope_freqs.weight"),
            Gemma3 if !near => &eights,
            _ => &ones,
        };
        let base = match near {
            true if self.kind == Lfm3 => 500.0,
            true => 10000.0,
            false => self.base(),
        };
        let tall = if self.kind == Phi { 1.19 } else { 1.0 };
        let turn = |v: &[f32], pos: usize| {
            let mut out = v.to_vec();
            for j in 0..turned {
                let a = pos as f32 * base.powf(-(j as f32) / turned as f32) / factors[j];
                // Two that turn together are neighbours, or half of them apart.
                let (j, k) = match self.kind {
                    Glm4 | Mixtral => (2 * j, 2 * j + 1),
                    _ => (j, j + turned),
                };
                let (x, y) = (v[j], v[k]);
                out[j] = (x * a.cos() - y * a.sin()) * tall;
                out[k] = (x * a.sin() + y * a.cos()) * tall;
            }
            out
        };
        let mut all = vec![];
        for (pos, h) in h.iter().enumerate() {
            let (mut q, mut k, mut v) = match self.kind {
                Phi => {
                    let all = times(w("attn_qkv"), h);
                    let part = |n: usize, len: usize| all[n * HEAD..][..len * HEAD].to_vec();
                    (part(0, 2), part(2, 1), part(3, 1))
                }
                _ => (
                    times(w("attn_q"), h),
                    times(w("attn_k"), h),
                    times(w("attn_v"), h),
                ),
            };
            if self.kind == Glm4 {
                for (part, v) in [("q", &mut q), ("k", &mut k), ("v", &mut v)] {
                    add(v, self.w(&format!("blk.{i}.attn_{part}.bias")), 1.0);
                }
            }
            let mut q = [q[..HEAD].to_vec(), q[HEAD..].to_vec()];
            if !matches!(self.kind, Phi | Gemma2 | Glm4 | Mixtral) {
                q = q.map(|q| norm(&q, w("attn_q_norm")));
                k = norm(&k, w("attn_k_norm"));
            }
            all.push((q.map(|q| turn(&q, pos)), turn(&k, pos), v));
        }
        let one = |t: usize| {
            let first = if near {
                (t + 1).saturating_sub(NEAR)
            } else {
                0
            };
            let mut out = vec![];
            for q in &all[t].0 {
                let score = |k: &[f32]| self.squeezed(dot(q, k) / (HEAD as f32).sqrt()).exp();
                let scores: Vec<f32> = all[first..=t].iter().map(|a| score(&a.1)).collect();
                let sum: f32 = scores.iter().sum();
                let mut y = vec![0.0; HEAD];
                for (a, s) in all[first..=t].iter().zip(scores) {
                    add(&mut y, &a.2, s / sum);
                }
                out.extend(y);
            }
            if self.kind == Lfm3 {
                let gate = times(w("attn_gate"), &h[t]);
                for (y, g) in out.chunks_mut(HEAD).zip(gate) {
                    y.iter_mut().for_each(|y| *y *= sigmoid(g));
                }
            }
            times(w("attn_output"), &out)
        };
        (0..h.len()).map(one).collect()
    }

    fn experts(&self, h: &[f32], i: usize) -> Vec<f32> {
        let w = |s: &str| self.w(&format!("blk.{i}.{s}.weight"));
        let alone = self.kind == Lfm2Moe;
        // Mixtral compares the experts, which comes to the same once they add up to 1.
        let odds: Vec<f32> = times(w("ffn_gate_inp"), h)
            .into_iter()
            .map(|v| if alone { sigmoid(v) } else { v.exp() })
            .collect();
        let lean = match alone {
            true => self.w(&format!("blk.{i}.exp_probs_b.bias")),
            false => &[0.0; EXPERTS],
        };
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|a, b| (odds[*b] + lean[*b]).total_cmp(&(odds[*a] + lean[*a])));
        let picks = &order[..USED];
        let sum: f32 = picks.iter().map(|e| odds[*e]).sum();
        let mut out = vec![0.0; WIDTH];
        for e in picks {
            let part = |s: &str| {
                let size = self.expert_inner() * WIDTH;
                &w(s)[e * size..][..size]
            };
            let up = times(part("ffn_up_exps"), h);
            let y = gated(&times(part("ffn_gate_exps"), h), &up, false);
            add(&mut out, &times(part("ffn_down_exps"), &y), odds[*e] / sum);
        }
        out
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn times(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks(x.len()).map(|w| dot(w, x)).collect()
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let k = 1.0 / (dot(x, x) / x.len() as f32 + EPS).sqrt();
    x.iter().zip(w).map(|(x, w)| x * k * w).collect()
}
fn add(x: &mut [f32], y: &[f32], k: f32) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y * k);
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn gated(gate: &[f32], up: &[f32], gelu: bool) -> Vec<f32> {
    let k = (2.0 / std::f32::consts::PI).sqrt();
    let curve = |g: f32| match gelu {
        true => g * 0.5 * (1.0 + (k * (g + 0.044715 * g.powi(3))).tanh()),
        false => g * sigmoid(g),
    };
    let each = gate.iter().zip(up);
    each.map(|(g, u)| curve(*g) * u).collect()
}

/// How far off the scores are, compared with how much they differ among themselves.
fn off(got: &[f32], want: &[f32]) -> f32 {
    let wrong: f32 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum();
    (wrong / dot(want, want)).sqrt()
}

#[test]
fn newer_kinds_match_plain_sums() {
    let Ok(mut gpu) = Gpu::new("") else {
        eprintln!("skipped: no Vulkan graphics card");
        return;
    };
    let tokens: Vec<u32> = (0..90).map(|i| i * 29 % 61).collect();
    for kind in [Lfm2, Lfm2Moe, Lfm3, Phi, Gemma2, Gemma3, Glm4, Mixtral] {
        let toy = Toy::new(kind);
        let path = toy.write();
        // All on the card, then half and all of it with the processor.
        let all = toy.layers();
        for on_card in [all, all / 2, 0] {
            if on_card < all && !cpu::able() {
                continue;
            }
            // Phi turns differently in long conversations. With 64, what is remembered
            // is as large as some weights, and shares a place on the card with them.
            for context in [64, 256] {
                model::ON_CARD.set(Some(on_card));
                let g = Gguf::open(&path).unwrap();
                let m = model::Model::load(&mut gpu, g, context, 0, true);
                let mut m = m.unwrap_or_else(|e| panic!("{kind:?}: {e:#}"));
                model::ON_CARD.set(None);
                assert_eq!(m.layers(), [on_card, all]);
                // A long piece, single tokens, and a short piece.
                let (mut at, mut worst) = (0, 0f32);
                for n in [37, 1, 1, 1, 9, 1] {
                    let part = &tokens[at..at + n];
                    let got = m.run(&gpu, part, at, true).unwrap().unwrap();
                    at += n;
                    worst = worst.max(off(&got, &toy.scores(&tokens[..at], context)));
                }
                eprintln!("{kind:?}, {on_card} on the card, {context}: {worst:.4}");
                assert!(worst < 0.05, "{kind:?} with {on_card} on the card: {worst}");
                m.clear_memory(&gpu);
                let again = m.run(&gpu, &tokens[..5], 0, true).unwrap().unwrap();
                assert!(off(&again, &toy.scores(&tokens[..5], context)) < 0.05);
            }
        }
        std::fs::remove_file(path).unwrap();
    }
}
