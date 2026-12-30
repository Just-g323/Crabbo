//! Turns sound into vectors that a language model reads like words, for models that
//! come with a part for it. That part is small, so the processor does it, and the
//! graphics card has its memory for the rest.

use super::{
    cpu::{dot, tile},
    gguf::{Gguf, TensorInfo, decode},
    gpu::free_ram,
    vision::{Marks, PICTURE, layer_norm},
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    f32::consts::PI,
    io::Cursor,
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

/// Samples per second that models want.
const RATE: usize = 16_000;
/// The longest sound, in seconds.
const LONGEST: usize = 3600;
/// What the small ones of Gemma 4 listen to in one go.
const SEGMENT: usize = 30 * RATE;

// How they cut a sound up: a look every 10 ms, at 20 ms of it.
const HOP: usize = 160;
const WINDOW: usize = 320;
const FFT: usize = 512;
const BANDS: usize = 128;
/// LFM3 looks at 25 ms.
const LONG_WINDOW: usize = 400;
/// How many moments a moment is compared with: itself and those before it.
const PAST: usize = 12;
const EPS: f32 = 1e-6;

/// Whether a file is a sound, by how it starts.
pub fn is_sound(file: &[u8]) -> bool {
    let at = |from: usize, what: &[u8]| file.get(from..from + what.len()) == Some(what);
    match file {
        [0xff, b, ..] if b & 0xe0 == 0xe0 => true, // MP3 and AAC
        _ if at(0, b"RIFF") => at(8, b"WAVE"),
        _ if at(0, b"FORM") => at(8, b"AIF"),
        // Phones use the same box for photos.
        _ if at(4, b"ftyp") => ![&b"hei"[..], b"hev", b"avi", b"mif", b"msf"]
            .iter()
            .any(|b| at(8, b)),
        _ => [&b"ID3"[..], b"fLaC", b"OggS", &[0x1a, 0x45, 0xdf, 0xa3]]
            .iter()
            .any(|b| at(0, b)),
    }
}

/// Kinds of listening parts, by the name in the file.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Gemma 4, the small ones
    Gemma,
    /// Gemma 4 12B: the sound goes in nearly as it is.
    Flat,
    /// LFM3: hears a sound in one go, each moment knowing only what came before.
    Lfm,
}

fn kind(g: &Gguf) -> Option<Kind> {
    match g.text("clip.audio.projector_type")? {
        "gemma4a" => Some(Kind::Gemma),
        "gemma4ua" => Some(Kind::Flat),
        "lfm3a" => Some(Kind::Lfm),
        _ => None,
    }
}

/// Whether the engine can use this file for sound. Files don't change, so it looks
/// only once.
pub fn supported(path: &Path) -> bool {
    static KNOWN: Mutex<Option<HashMap<PathBuf, bool>>> = Mutex::new(None);
    let known = |k: &mut Option<HashMap<PathBuf, bool>>| {
        let k = k.get_or_insert_default();
        k.get(path).copied()
    };
    if let Some(yes) = known(&mut KNOWN.lock().unwrap()) {
        return yes;
    }
    // Not remembered if the disk is away.
    let Ok(g) = Gguf::open(path) else {
        return false;
    };
    let yes = kind(&g).is_some();
    let mut all = KNOWN.lock().unwrap();
    all.get_or_insert_default().insert(path.into(), yes);
    yes
}

/// A sound the way models want it.
pub struct Clip {
    samples: Vec<f32>,
    pub count: usize,
    /// Its first token.
    code: u32,
}

impl Clip {
    pub fn tokens(&self) -> impl Iterator<Item = u32> {
        let code = self.code;
        (0..self.count as u32).map(move |i| PICTURE | code.wrapping_add(i))
    }
}

/// The part of a model that listens.
pub struct Hearing {
    kind: Kind,
    file: Gguf,
    /// Weights as they are in the file, once they were needed.
    held: Mutex<HashMap<String, Arc<Vec<u8>>>>,
    layers: usize,
    heads: usize,
    width: usize,
    /// LFM3: heads that hold keys and values, and how many moments they look at.
    kv_heads: usize,
    window: usize,
    eps: f32,
    /// Width of the vectors.
    pub out: usize,
}

/// Work on a sound, one step at a time so that others can have their turn.
pub struct Listening {
    clip: Arc<Clip>,
    /// Where the next segment starts.
    at: usize,
    /// The present one, and the layer it needs next.
    x: Vec<f32>,
    layer: usize,
    out: Vec<f32>,
}

impl Hearing {
    pub fn load(path: &Path) -> Result<Self> {
        let file = Gguf::open(path)?;
        let kind = kind(&file).context("its way of listening isn't supported yet")?;
        let int = |k: &str| {
            file.int(&format!("clip.audio.{k}"))
                .with_context(|| format!("the listening part is missing {k}"))
        };
        let last = file.tensor(match kind {
            Kind::Lfm => "mm.a.mlp.3.weight",
            _ => "mm.a.input_projection.weight",
        })?;
        let (cols, out) = (last.cols(), last.rows());
        let (layers, heads, width) = match kind {
            Kind::Gemma | Kind::Lfm => (
                int("block_count")?,
                int("attention.head_count")?,
                int("embedding_length")?,
            ),
            Kind::Flat => (0, 1, cols),
        };
        let kv_heads = int("attention.head_count_kv").unwrap_or(heads);
        let window = int("window_size").unwrap_or(PAST);
        ensure!(
            layers <= 128
                && kv_heads > 0
                && window > 0
                && heads > 0
                && (32..=8192).contains(&width)
                && width % heads == 0
                && heads % kv_heads == 0
                && (kind == Kind::Flat || int("num_mel_bins")? == BANDS),
            "the listening part has an unusual shape"
        );
        if kind == Kind::Gemma {
            file.read_ahead(&["a.", "mm.a."]);
        }
        let eps = file.float("clip.audio.attention.layer_norm_epsilon");
        Ok(Self {
            kind,
            kv_heads,
            window,
            eps: eps.filter(|_| kind == Kind::Lfm).unwrap_or(EPS),
            file,
            held: Mutex::default(),
            layers,
            heads,
            width,
            out,
        })
    }

    pub fn marks(&self) -> Marks {
        Marks {
            marker: "<|audio|>",
            around: match self.kind {
                Kind::Lfm => [&[], &[]],
                _ => [&["<|audio>"], &["<audio|>"]],
            },
        }
    }

    /// Opens a sound file.
    pub fn prepare(&self, file: &[u8]) -> Result<Clip> {
        let (sound, rate) = open(file)?;
        let mut samples = resample(&sound, rate, RATE);
        ensure!(!samples.is_empty(), "a sound is empty");
        // Too short to notice, but too short for the first step, too.
        samples.resize(samples.len().max(RATE / 10), 0.0);
        let count = match self.kind {
            Kind::Gemma => samples.chunks(SEGMENT).map(|s| moments(s.len())).sum(),
            Kind::Flat => samples.len().div_ceil(self.width),
            Kind::Lfm => {
                // Zeros at the end, so that the last look sees the last of it.
                let more = samples.len().max(LONG_WINDOW) - LONG_WINDOW;
                samples.resize(more.next_multiple_of(HOP) + LONG_WINDOW, 0.0);
                (more.div_ceil(HOP) + 1).div_ceil(8)
            }
        };
        use sha2::{Digest, Sha256};
        let hash = Sha256::digest(file);
        Ok(Clip {
            samples,
            count,
            code: u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]),
        })
    }

    pub fn listen(clip: Arc<Clip>) -> Listening {
        Listening {
            clip,
            at: 0,
            x: vec![],
            layer: 0,
            out: vec![],
        }
    }

    /// Goes on with a sound. Returns the vectors of all its tokens once it is done.
    pub fn step(&self, l: &mut Listening) -> Result<Option<Vec<f32>>> {
        if self.kind == Kind::Flat {
            let mut x = l.clip.samples.clone();
            x.resize(l.clip.count * self.width, 0.0);
            return Ok(Some(self.finish(x, self.width)?));
        }
        if l.x.is_empty() {
            let rest = &l.clip.samples[l.at..];
            if self.kind == Kind::Lfm {
                l.at += rest.len();
                l.x = self.shorten_by_eight(fine_bands(rest))?;
            } else {
                let part = &rest[..rest.len().min(SEGMENT)];
                l.at += part.len();
                l.x = self.shorten(bands(part))?;
            }
            l.layer = 0;
        } else if l.layer < self.layers {
            match self.kind {
                Kind::Lfm => self.short_layer(l.layer, &mut l.x)?,
                _ => self.layer(l.layer, &mut l.x)?,
            }
            l.layer += 1;
        } else {
            let mut x = std::mem::take(&mut l.x);
            if self.kind == Kind::Lfm {
                self.norm("a.post_ln.weight", &mut x)?;
                let part = |p: &str| self.floats(&format!("mm.a.mlp.0.{p}"));
                let scale = [part("weight")?, part("bias")?];
                x.par_chunks_exact_mut(self.width)
                    .for_each(|x| layer_norm(x, &scale, 1e-5));
                let mut y = self.with_bias("mm.a.mlp.1", &x, self.width)?;
                y.par_chunks_mut(4096)
                    .for_each(|y| y.iter_mut().for_each(|y| *y = gelu(*y)));
                let inner = y.len() / (x.len() / self.width);
                l.out = self.with_bias("mm.a.mlp.3", &y, inner)?;
            } else {
                let x = self.with_bias("a.pre_encode.out", &x, self.width)?;
                let to = self
                    .file
                    .tensor("a.pre_encode.out.bias")?
                    .dims
                    .iter()
                    .product();
                l.out.extend(self.finish(x, to)?);
            }
            if l.at == l.clip.samples.len() {
                let out = std::mem::take(&mut l.out);
                ensure!(
                    out.len() == l.clip.count * self.out && out.iter().all(|v| v.is_finite()),
                    "the sound came out broken"
                );
                return Ok(Some(out));
            }
        }
        Ok(None)
    }

    fn weights(&self, name: &str) -> Result<(&TensorInfo, Arc<Vec<u8>>)> {
        let t = self.file.tensor(name)?;
        if let Some(w) = self.held.lock().unwrap().get(name) {
            return Ok((t, w.clone()));
        }
        let w = Arc::new(self.file.raw(t)?);
        // Without much memory left, they come from the file each time.
        if free_ram().is_none_or(|f| f > 2 << 30) {
            self.held.lock().unwrap().insert(name.into(), w.clone());
        }
        Ok((t, w))
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let (t, raw) = self.weights(name)?;
        let mut out = vec![0.0; t.dims.iter().product()];
        decode(t.kind, &raw, &mut out);
        Ok(out)
    }

    /// A matrix product for many vectors.
    fn product(&self, name: &str, x: &[f32], cols: usize) -> Result<Vec<f32>> {
        let (t, raw) = self.weights(name)?;
        ensure!(
            t.cols() == cols && x.len().is_multiple_of(cols),
            "{name} has the wrong size"
        );
        let bytes = raw.len() / t.rows();
        Ok(product(x, [cols, t.rows()], |rows, out| {
            decode(t.kind, &raw[rows.start * bytes..rows.end * bytes], out)
        }))
    }

    /// The last step, into the language model's own space.
    fn finish(&self, mut x: Vec<f32>, width: usize) -> Result<Vec<f32>> {
        even_out(&mut x, width, &[], EPS);
        self.line("mm.a.input_projection", &x, width)
    }

    /// A matrix product for all moments. Many of these have limits for what goes in
    /// and comes out.
    fn line(&self, name: &str, x: &[f32], cols: usize) -> Result<Vec<f32>> {
        let limit = |end: &str| -> Result<Option<f32>> {
            let name = format!("{name}.{end}");
            match self.file.tensors.contains_key(&name) {
                true => Ok(self.floats(&name)?.first().copied()),
                false => Ok(None),
            }
        };
        let keep = |x: &mut [f32], side: &str| -> Result<()> {
            let (low, high) = (
                limit(&format!("{side}_min"))?,
                limit(&format!("{side}_max"))?,
            );
            if let Some((low, high)) = low.zip(high) {
                // Not `clamp`: that panics if a broken file has them the wrong way.
                x.iter_mut().for_each(|x| *x = x.max(low).min(high));
            }
            Ok(())
        };
        let mut x = x.to_vec();
        keep(&mut x, "input")?;
        let mut y = self.product(&format!("{name}.weight"), &x, cols)?;
        keep(&mut y, "output")?;
        Ok(y)
    }

    fn norm(&self, name: &str, x: &mut [f32]) -> Result<()> {
        let w = self.floats(name)?;
        ensure!(w.len() == self.width, "{name} has the wrong size");
        even_out(x, self.width, &w, self.eps);
        Ok(())
    }

    /// A matrix product for all moments, and a bias.
    fn with_bias(&self, name: &str, x: &[f32], cols: usize) -> Result<Vec<f32>> {
        let mut y = self.line(name, x, cols)?;
        let bias = self.floats(&format!("{name}.bias"))?;
        ensure!(
            !bias.is_empty() && y.len() / bias.len() == x.len() / cols,
            "{name} has the wrong size"
        );
        plus(&mut y, &bias);
        Ok(y)
    }

    /// LFM3: three steps that each make a sound half as long.
    fn shorten_by_eight(&self, bands: Vec<f32>) -> Result<Vec<f32>> {
        let get = |i: usize| -> Result<[Vec<f32>; 2]> {
            let part = |p: &str| self.floats(&format!("a.conv1d.{i}.{p}"));
            Ok([part("weight")?, part("bias")?])
        };
        let [w, bias] = get(0)?;
        let to = bias.len();
        ensure!(
            to > 0 && w.len() == 9 * to,
            "the listening part has an unusual shape"
        );
        let mut x = halve_each(&bands, [BANDS, 1], &w, to);
        plus(&mut x, &bias);
        swish(&mut x);
        for (i, wide) in [(2, BANDS / 2), (5, BANDS / 4)] {
            let ([own, own_bias], [w, bias]) = (get(i)?, get(i + 1)?);
            ensure!(
                own.len() == 9 * to
                    && w.len() == to * to
                    && [own_bias.len(), bias.len()] == [to; 2],
                "the listening part has an unusual shape"
            );
            x = halve_each(&x, [wide, to], &own, to);
            plus(&mut x, &own_bias);
            x = product(&x, [to, to], |rows, out| {
                out.copy_from_slice(&w[rows.start * to..rows.end * to])
            });
            plus(&mut x, &bias);
            swish(&mut x);
        }
        // All bands of the first channel come first.
        let wide = BANDS / 8;
        let mut y = vec![0.0; x.len()];
        y.par_chunks_exact_mut(wide * to)
            .zip(x.par_chunks_exact(wide * to))
            .for_each(|(y, x)| {
                for (i, y) in y.iter_mut().enumerate() {
                    *y = x[i % wide * to + i / wide];
                }
            });
        self.with_bias("a.pre_encode.out", &y, wide * to)
    }

    /// A layer of LFM3's kind.
    fn short_layer(&self, i: usize, x: &mut [f32]) -> Result<()> {
        let name = |n: &str| format!("a.blk.{i}.{n}");
        let width = self.width;
        let mut y = x.to_vec();
        self.norm(&name("ln1.weight"), &mut y)?;
        let y = if self.file.tensors.contains_key(&name("conv_dw.weight")) {
            let parts = self.line(&name("conv_pw1"), &y, width)?;
            ensure!(parts.len() == 3 * x.len(), "a layer has an unusual shape");
            // The product of the first and last third gets mixed with what came
            // before, and the one in the middle decides how much of it counts.
            for (y, p) in y.chunks_exact_mut(width).zip(parts.chunks_exact(3 * width)) {
                for (i, y) in y.iter_mut().enumerate() {
                    *y = p[i] * p[2 * width + i];
                }
            }
            let mut y = smear(&y, &self.floats(&name("conv_dw.weight"))?, width)?;
            for (y, p) in y.chunks_exact_mut(width).zip(parts.chunks_exact(3 * width)) {
                y.iter_mut().zip(&p[width..]).for_each(|(y, c)| *y *= c);
            }
            self.line(&name("conv_pw2"), &y, width)?
        } else {
            self.look_far_back(&name, &y)?
        };
        add(x, &y, 1.0)?;

        let mut y = x.to_vec();
        self.norm(&name("ln2.weight"), &mut y)?;
        let mut gate = self.line(&name("ffn_gate"), &y, width)?;
        swish(&mut gate);
        let up = self.line(&name("ffn_up"), &y, width)?;
        ensure!(gate.len() == up.len(), "a layer has an unusual shape");
        gate.iter_mut().zip(&up).for_each(|(g, u)| *g *= u);
        let inner = up.len() / (x.len() / width);
        add(x, &self.line(&name("ffn_down"), &gate, inner)?, 1.0)
    }

    /// Lets each moment look at the last few seconds.
    fn look_far_back(&self, name: &impl Fn(&str) -> String, x: &[f32]) -> Result<Vec<f32>> {
        let (width, head) = (self.width, self.width / self.heads);
        let (kv, share) = (self.kv_heads * head, self.heads / self.kv_heads);
        let count = x.len() / width;
        let mut q = self.line(&name("attn_q"), x, width)?;
        let mut k = self.line(&name("attn_k"), x, width)?;
        let v = self.line(&name("attn_v"), x, width)?;
        ensure!(
            [q.len(), k.len(), v.len()] == [count * width, count * kv, count * kv],
            "a layer has an unusual shape"
        );
        for (x, part, row) in [(&mut q, "q", width), (&mut k, "k", kv)] {
            let w = self.floats(&name(&format!("attn_{part}_norm.weight")))?;
            ensure!(w.len() == head, "a layer has an unusual shape");
            even_out(x, head, &w, self.eps);
            x.par_chunks_exact_mut(row)
                .enumerate()
                .for_each(|(t, x)| x.chunks_exact_mut(head).for_each(|x| turn(x, t)));
        }
        let scale = 1.0 / (head as f32).sqrt();
        let mut y = vec![0.0; x.len()];
        y.par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(t, y)| {
                let first = (t + 1).saturating_sub(self.window);
                for (h, y) in y.chunks_exact_mut(head).enumerate() {
                    let q = &q[t * width + h * head..][..head];
                    let own =
                        |s: usize| s * kv + h / share * head..(s * kv + h / share * head) + head;
                    let mut scores: Vec<f32> =
                        (first..=t).map(|s| dot(q, &k[own(s)]) * scale).collect();
                    let top = scores.iter().copied().fold(f32::MIN, f32::max);
                    scores.iter_mut().for_each(|s| *s = (*s - top).exp());
                    let sum: f32 = scores.iter().sum();
                    for (s, score) in (first..=t).zip(scores) {
                        let part = score / sum;
                        y.iter_mut()
                            .zip(&v[own(s)])
                            .for_each(|(y, v)| *y += v * part);
                    }
                }
            });
        self.line(&name("attn_out"), &y, width)
    }

    /// Two steps that each make a sound half as long, from its bands to vectors.
    fn shorten(&self, bands: Vec<f32>) -> Result<Vec<f32>> {
        let (mut x, mut wide, mut channels) = (bands, BANDS, 1);
        for i in 0..2 {
            let w = self.floats(&format!("a.conv1d.{i}.weight"))?;
            let scale = self.floats(&format!("a.conv1d.{i}.norm.weight"))?;
            let to = scale.len();
            ensure!(
                w.len() == 9 * channels * to,
                "the listening part has an unusual shape"
            );
            x = halve(&x, [wide, channels], &w, &scale);
            (wide, channels) = (wide.div_ceil(2), to);
        }
        ensure!(
            wide * channels == self.width,
            "the listening part has an unusual shape"
        );
        self.line("a.input_projection", &x, self.width)
    }

    fn layer(&self, i: usize, x: &mut [f32]) -> Result<()> {
        let name = |n: &str| format!("a.blk.{i}.{n}");
        let half = |x: &mut [f32], end: &str| -> Result<()> {
            let mut y = x.to_vec();
            self.norm(&name(&format!("ffn_norm{end}.weight")), &mut y)?;
            let mut y = self.line(&name(&format!("ffn_up{end}")), &y, self.width)?;
            let inner = y.len() / (x.len() / self.width);
            swish(&mut y);
            let mut y = self.line(&name(&format!("ffn_down{end}")), &y, inner)?;
            self.norm(&name(&format!("ffn_post_norm{end}.weight")), &mut y)?;
            add(x, &y, 0.5)
        };
        half(x, "")?;

        let mut y = x.to_vec();
        self.norm(&name("attn_pre_norm.weight"), &mut y)?;
        let mut y = self.look_back(&name, &y)?;
        self.norm(&name("attn_post_norm.weight"), &mut y)?;
        add(x, &y, 1.0)?;

        let mut y = x.to_vec();
        // In these files the names of the two norms here are the wrong way round.
        self.norm(&name("conv_norm.weight"), &mut y)?;
        let y = self.line(&name("conv_pw1"), &y, self.width)?;
        ensure!(y.len() == 2 * x.len(), "a layer has an unusual shape");
        let y: Vec<f32> = y
            .chunks_exact(2 * self.width)
            .flat_map(|y| {
                let (y, gate) = y.split_at(self.width);
                y.iter().zip(gate).map(|(y, g)| y / (1.0 + (-g).exp()))
            })
            .collect();
        let mut y = smear(&y, &self.floats(&name("conv_dw.weight"))?, self.width)?;
        self.norm(&name("norm_conv.weight"), &mut y)?;
        swish(&mut y);
        add(x, &self.line(&name("conv_pw2"), &y, self.width)?, 1.0)?;

        half(x, "_1")?;
        self.norm(&name("ln2.weight"), x)
    }

    /// Lets each moment look at the ones just before it.
    fn look_back(&self, name: &impl Fn(&str) -> String, x: &[f32]) -> Result<Vec<f32>> {
        let (width, heads) = (self.width, self.heads);
        let head = width / heads;
        let [mut q, mut k, v] = {
            let get = |n: &str| self.line(&name(n), x, width);
            [get("attn_q")?, get("attn_k")?, get("attn_v")?]
        };
        let scale = self.floats(&name("per_dim_scale.weight"))?;
        ensure!(
            scale.len() == head && [&q, &k, &v].iter().all(|a| a.len() == x.len()),
            "a layer has an unusual shape"
        );
        let two = 2f32.ln();
        let base = 1.0 / (head as f32).sqrt() / two;
        for q in q.chunks_exact_mut(head) {
            q.iter_mut().zip(&scale).for_each(|(q, s)| *q *= s * base);
        }
        let base = (1.0 + 1f32.exp()).ln() / two;
        k.iter_mut().for_each(|k| *k *= base);
        // What it means to be so far back.
        let far: Vec<f32> = (0..PAST).flat_map(|d| distance(d, width)).collect();
        let far = self.product(&name("attn_k_rel.weight"), &far, width)?;
        ensure!(far.len() == PAST * width, "a layer has an unusual shape");

        let mut y = vec![0.0; x.len()];
        y.par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(t, y)| {
                for (h, y) in y.chunks_exact_mut(head).enumerate() {
                    // What belongs to this head at one moment.
                    let own = |t: usize| t * width + h * head..(t * width + h * head) + head;
                    let q = &q[own(t)];
                    let first = (t + 1).saturating_sub(PAST);
                    let mut scores: Vec<f32> = (first..=t)
                        .map(|s| {
                            let score = dot(q, &k[own(s)]) + dot(q, &far[own(t - s)]);
                            (score / 50.0).tanh() * 50.0
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f32::MIN, f32::max);
                    scores.iter_mut().for_each(|s| *s = (*s - top).exp());
                    let sum: f32 = scores.iter().sum();
                    for (s, score) in (first..=t).zip(scores) {
                        let share = score / sum;
                        y.iter_mut()
                            .zip(&v[own(s)])
                            .for_each(|(y, v)| *y += v * share);
                    }
                }
            });
        self.line(&name("attn_out"), &y, width)
    }
}

/// Tokens for so many samples: a look every 10 ms, and four of those in one.
fn moments(samples: usize) -> usize {
    looks(samples).div_ceil(2).div_ceil(2)
}

fn looks(samples: usize) -> usize {
    ((samples + WINDOW / 2).saturating_sub(WINDOW + 1)) / HOP + 1
}

fn add(x: &mut [f32], y: &[f32], k: f32) -> Result<()> {
    ensure!(x.len() == y.len(), "a layer has an unusual shape");
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y * k);
    Ok(())
}

fn swish(x: &mut [f32]) {
    x.par_chunks_mut(4096)
        .for_each(|x| x.iter_mut().for_each(|x| *x /= 1.0 + (-*x).exp()));
}

/// Divides each vector by the root of its mean square, and multiplies by `w` or
/// nothing.
fn even_out(x: &mut [f32], width: usize, w: &[f32], eps: f32) {
    x.par_chunks_exact_mut(width).for_each(|x| {
        let k = 1.0 / (dot(x, x) / width as f32 + eps).sqrt();
        x.iter_mut().for_each(|x| *x *= k);
        x.iter_mut().zip(w).for_each(|(x, w)| *x *= w);
    });
}

/// Adds the same to each vector.
fn plus(x: &mut [f32], bias: &[f32]) {
    x.par_chunks_exact_mut(bias.len())
        .for_each(|x| x.iter_mut().zip(bias).for_each(|(x, b)| *x += b));
}

/// The exact form, with a formula for the error function that is right to six places.
fn gelu(x: f32) -> f32 {
    let z = x.abs() / std::f32::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let sum = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = (1.0 - sum * (-z * z).exp()).copysign(x);
    0.5 * x * (1.0 + erf)
}

/// Turns the pairs in a head by where it is. The halves of a head form pairs.
fn turn(x: &mut [f32], t: usize) {
    let half = x.len() / 2;
    let (a, b) = x.split_at_mut(half);
    for (i, (a, b)) in a.iter_mut().zip(b).enumerate() {
        let angle = t as f32 * 1e6f32.powf(-(i as f32) / half as f32);
        let (sin, cos) = angle.sin_cos();
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}

/// A matrix product for many vectors. A few rows at a time, which `unpack` writes,
/// stay close to the processor while all vectors pass by.
fn product(
    x: &[f32],
    [cols, rows]: [usize; 2],
    unpack: impl Fn(Range<usize>, &mut [f32]) + Sync,
) -> Vec<f32> {
    const ROWS: usize = 16;
    let count = x.len() / cols;
    let parts: Vec<Vec<f32>> = (0..rows.div_ceil(ROWS))
        .into_par_iter()
        .map(|i| {
            let rows = i * ROWS..((i + 1) * ROWS).min(rows);
            let n = rows.len();
            let mut w = vec![0.0; n * cols];
            unpack(rows, &mut w);
            let mut out = vec![0.0; n * count];
            for (x, out) in x.chunks(3 * cols).zip(out.chunks_mut(3 * n)) {
                for (r, w) in w.chunks(4 * cols).enumerate() {
                    if x.len() == 3 * cols && w.len() == 4 * cols {
                        for (i, v) in tile(w, x, cols).into_iter().enumerate() {
                            out[i / 4 * n + 4 * r + i % 4] = v;
                        }
                        continue;
                    }
                    for (x, out) in x.chunks_exact(cols).zip(out.chunks_exact_mut(n)) {
                        for (w, out) in w.chunks_exact(cols).zip(&mut out[4 * r..]) {
                            *out = dot(w, x);
                        }
                    }
                }
            }
            out
        })
        .collect();
    let mut out = vec![0.0; rows * count];
    out.par_chunks_exact_mut(rows.max(1))
        .enumerate()
        .for_each(|(i, out)| {
            for (out, part) in out.chunks_mut(ROWS).zip(&parts) {
                out.copy_from_slice(&part[i * out.len()..][..out.len()]);
            }
        });
    out
}

/// The vector for a distance: waves of many lengths.
fn distance(d: usize, width: usize) -> impl Iterator<Item = f32> {
    let half = width / 2;
    let step = 10_000f32.ln() / (half.max(2) - 1) as f32;
    let angle = move |i: usize| d as f32 * (-(i as f32) * step).exp();
    let sines = (0..half).map(move |i| angle(i).sin());
    sines.chain((0..half).map(move |i| angle(i).cos()))
}

/// Mixes each value with the four before it, each channel in its own way.
fn smear(x: &[f32], w: &[f32], width: usize) -> Result<Vec<f32>> {
    let long = w.len() / width;
    ensure!(
        w.len() == long * width && (1..=64).contains(&long),
        "a layer has an unusual shape"
    );
    let mut y = vec![0.0; x.len()];
    y.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(t, y)| {
            for i in 0..long {
                let Some(from) = (t + i + 1).checked_sub(long) else {
                    continue;
                };
                let x = &x[from * width..][..width];
                for (c, (y, x)) in y.iter_mut().zip(x).enumerate() {
                    *y += x * w[c * long + i];
                }
            }
        });
    Ok(y)
}

/// Looks at three by three values at every second place, in both directions. `x`
/// has all channels of the first band, then those of the next, and so on.
fn halve(x: &[f32], [wide, channels]: [usize; 2], w: &[f32], scale: &[f32]) -> Vec<f32> {
    let row = wide * channels;
    let long = x.len() / row;
    let (to_wide, to) = (wide.div_ceil(2), scale.len());
    // The weights of all nine places together, in the order the values will have.
    let mut near = vec![0.0; w.len()];
    for (i, w) in w.iter().enumerate() {
        let (o, c, place) = (i / 9 / channels, i / 9 % channels, i % 9);
        near[(o * 9 + place) * channels + c] = *w;
    }
    let mut out = vec![0.0; long.div_ceil(2) * to_wide * to];
    out.par_chunks_exact_mut(to_wide * to)
        .enumerate()
        .for_each(|(t, out)| {
            let mut around = vec![0.0; 9 * channels];
            for (f, out) in out.chunks_exact_mut(to).enumerate() {
                for (i, around) in around.chunks_exact_mut(channels).enumerate() {
                    // One row of zeros surrounds it all.
                    let (y, b) = (2 * t + i / 3, 2 * f + i % 3);
                    match (1..=long).contains(&y) && (1..=wide).contains(&b) {
                        true => {
                            let at = (y - 1) * row + (b - 1) * channels;
                            around.copy_from_slice(&x[at..][..channels]);
                        }
                        false => around.fill(0.0),
                    }
                }
                for (out, w) in out.iter_mut().zip(near.chunks_exact(9 * channels)) {
                    *out = dot(&around, w);
                }
                let mean = out.iter().sum::<f32>() / to as f32;
                out.iter_mut().for_each(|v| *v -= mean);
                let k = 1.0 / (out.iter().map(|v| v * v).sum::<f32>() / to as f32 + EPS).sqrt();
                for (v, s) in out.iter_mut().zip(scale) {
                    *v = (*v * k * s).max(0.0);
                }
            }
        });
    out
}

/// The same without mixing channels. With a single one before, each new one has its
/// own look at it. Time is what changes fastest in these weights.
fn halve_each(x: &[f32], [wide, channels]: [usize; 2], w: &[f32], to: usize) -> Vec<f32> {
    let row = wide * channels;
    let long = x.len() / row;
    let to_wide = wide.div_ceil(2);
    let mut out = vec![0.0; long.div_ceil(2) * to_wide * to];
    out.par_chunks_exact_mut(to_wide * to)
        .enumerate()
        .for_each(|(t, out)| {
            for (f, out) in out.chunks_exact_mut(to).enumerate() {
                for place in 0..9 {
                    let (y, b) = (2 * t + place % 3, 2 * f + place / 3);
                    if !(1..=long).contains(&y) || !(1..=wide).contains(&b) {
                        continue;
                    }
                    let x = &x[(y - 1) * row + (b - 1) * channels..][..channels];
                    for (c, out) in out.iter_mut().enumerate() {
                        *out += x[c % channels] * w[c * 9 + place];
                    }
                }
            }
        });
    out
}

/// How much of each frequency goes into a band, for bands between these edges.
fn filters(edges: &[f64], fft: usize, even: bool) -> Vec<(usize, Vec<f32>)> {
    let one = |e: &[f64]| {
        let weight = |k: usize| {
            let f = (k * RATE) as f64 / fft as f64;
            let w = match f {
                _ if f < e[0] || f > e[2] => 0.0,
                _ if f <= e[1] => (f - e[0]) / (e[1] - e[0]).max(1e-30),
                _ => (e[2] - f) / (e[2] - e[1]).max(1e-30),
            };
            // Wide bands count as much as narrow ones.
            w * if even {
                2.0 / (e[2] - e[0]).max(1e-30)
            } else {
                1.0
            }
        };
        let all: Vec<f32> = (0..=fft / 2).map(|k| weight(k) as f32).collect();
        let first = all.iter().position(|w| *w > 0.0).unwrap_or(0);
        let end = all.iter().rposition(|w| *w > 0.0).map_or(first, |i| i + 1);
        (first, all[first..end].to_vec())
    };
    edges.windows(3).map(one).collect()
}

fn window(size: usize) -> Vec<f32> {
    let wave = |i: usize| (2.0 * PI * i as f32 / size as f32).cos();
    (0..size).map(|i| 0.5 - 0.5 * wave(i)).collect()
}

/// How loud each of 128 bands is, every 10 ms, the way LFM3 wants it.
fn fine_bands(samples: &[f32]) -> Vec<f32> {
    const N: usize = LONG_WINDOW;
    // Straight up to 1000 Hz, and then in even ratios.
    let step = 6.4f64.ln() / 27.0;
    let top = 15.0 + (RATE as f64 / 2000.0).ln() / step;
    let hz = |mel: f64| match mel < 15.0 {
        true => mel * 200.0 / 3.0,
        false => 1000.0 * ((mel - 15.0) * step).exp(),
    };
    let edges: Vec<f64> = (0..BANDS + 2)
        .map(|i| hz(top * i as f64 / (BANDS + 1) as f64))
        .collect();
    let (filters, window) = (filters(&edges, N, true), window(N));
    let wave = |f: fn(f64) -> f64| -> Vec<f32> {
        let angle = |i: usize| std::f64::consts::TAU * i as f64 / N as f64;
        (0..N).map(|i| f(angle(i)) as f32).collect()
    };
    // 400 isn't a power of two, so each frequency is worked out by itself.
    let (cos, sin) = (wave(f64::cos), wave(f64::sin));
    let tables: Vec<[Vec<f32>; 2]> = (0..=N / 2)
        .map(|k| [&cos, &sin].map(|w| (0..N).map(|i| w[k * i % N]).collect()))
        .collect();
    let count = (samples.len() - N) / HOP + 1;
    let mut out = vec![0.0; count * BANDS];
    out.par_chunks_exact_mut(BANDS)
        .enumerate()
        .for_each(|(t, out)| {
            let x: Vec<f32> = samples[t * HOP..][..N]
                .iter()
                .zip(&window)
                .map(|(s, w)| s * w)
                .collect();
            let power: Vec<f32> = tables
                .iter()
                .map(|[c, s]| dot(&x, c).powi(2) + dot(&x, s).powi(2))
                .collect();
            for (out, (first, w)) in out.iter_mut().zip(&filters) {
                let sum: f32 = power[*first..].iter().zip(w).map(|(p, w)| p * w).sum();
                *out = (sum.max(1e-12).log10() + 4.0) / 4.0;
            }
        });
    out
}

/// How loud each of 128 bands is, every 10 ms.
fn bands(samples: &[f32]) -> Vec<f32> {
    // Edges at even distances for the ear.
    let mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let hz = |mel: f64| 700.0 * (10f64.powf(mel / 2595.0) - 1.0);
    let top = mel(RATE as f64 / 2.0);
    let edges: Vec<f64> = (0..BANDS + 2)
        .map(|i| hz(top * i as f64 / (BANDS + 1) as f64))
        .collect();
    let (filters, window) = (filters(&edges, FFT, false), window(WINDOW));
    let mut out = vec![0.0; looks(samples.len()) * BANDS];
    out.par_chunks_exact_mut(BANDS)
        .enumerate()
        .for_each(|(t, out)| {
            let mut wave = [[0f32; 2]; FFT];
            for (i, (to, w)) in wave.iter_mut().zip(&window).enumerate() {
                let at = (t * HOP + i).checked_sub(WINDOW / 2);
                to[0] = at.and_then(|i| samples.get(i)).map_or(0.0, |s| s * w);
            }
            fft(&mut wave);
            for (out, (first, weights)) in out.iter_mut().zip(&filters) {
                let sum: f32 = wave[*first..]
                    .iter()
                    .zip(weights)
                    .map(|([a, b], w)| a.hypot(*b) * w)
                    .sum();
                *out = sum.max(0.001).ln();
            }
        });
    out
}

/// Splits a wave into its frequencies, in place.
fn fft(x: &mut [[f32; 2]]) {
    let n = x.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            x.swap(i, j);
        }
    }
    let mut size = 2;
    while size <= n {
        let half = size / 2;
        for i in 0..half {
            let (sin, cos) = (-2.0 * PI * i as f32 / size as f32).sin_cos();
            for start in (i..n).step_by(size) {
                let ([ar, ai], [br, bi]) = (x[start], x[start + half]);
                let (r, im) = (br * cos - bi * sin, br * sin + bi * cos);
                x[start] = [ar + r, ai + im];
                x[start + half] = [ar - r, ai - im];
            }
        }
        size *= 2;
    }
}

/// Opens a sound file: its samples as one channel, and how many there are for a
/// second.
fn open(file: &[u8]) -> Result<(Vec<f32>, usize)> {
    use symphonia::core::{
        codecs::{audio::AudioDecoderOptions, registry::CodecRegistry},
        common::Tier,
        errors::Error,
        formats::{FormatOptions, TrackType, probe::Hint},
        io::MediaSourceStream,
        meta::MetadataOptions,
    };
    let bad = |e: Error| {
        anyhow!("a sound can't be read ({e}). WAV, MP3, M4A, FLAC, OGG and voice messages work")
    };
    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Fallback);

    let source = MediaSourceStream::new(Box::new(Cursor::new(file.to_vec())), Default::default());
    let mut reader = symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(bad)?;
    let track = reader
        .default_track(TrackType::Audio)
        .context("a file has no sound in it")?;
    let id = track.id;
    let codec = track.codec_params.as_ref().and_then(|p| p.audio());
    let codec = codec.context("a file has no sound in it")?;
    let mut decoder = codecs
        .make_audio_decoder(codec, &AudioDecoderOptions::default())
        .map_err(bad)?;
    let (mut out, mut piece, mut rate) = (vec![], vec![], 0);
    loop {
        let packet = match reader.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            // Recordings that were cut off are fine up to there.
            Err(Error::IoError(_)) if !out.is_empty() => break,
            Err(e) => return Err(bad(e)),
        };
        if packet.track_id != id {
            continue;
        }
        let sound = match decoder.decode(&packet) {
            Ok(s) => s,
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(bad(e)),
        };
        let channels = sound.spec().channels().count().max(1);
        let now = sound.spec().rate() as usize;
        ensure!(
            (4_000..=768_000).contains(&now) && (rate == 0 || rate == now),
            "a sound has an unusual number of samples per second"
        );
        rate = now;
        piece.resize(sound.samples_interleaved(), 0f32);
        sound.copy_to_slice_interleaved(&mut piece);
        out.extend(
            piece
                .chunks_exact(channels)
                .map(|c| c.iter().sum::<f32>() / channels as f32),
        );
        if out.len() > rate * LONGEST {
            bail!("a sound is longer than an hour");
        }
    }
    ensure!(!out.is_empty(), "a sound is empty");
    Ok((out, rate))
}

/// Changes how many samples there are for a second. Tones too high for the new
/// number go away, instead of coming back as wrong ones.
fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let gcd = {
        let (mut a, mut b) = (from, to);
        while b > 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (from, to) = (from / gcd, to / gcd);
    // Places between two old samples repeat after `to` new ones, so there is a set
    // of weights for each.
    let keep = (to as f64 / from as f64).min(1.0) * 0.95;
    let reach = (24.0 / keep).ceil();
    let weights: Vec<Vec<f32>> = (0..to)
        .map(|i| {
            let part = (i * from % to) as f64 / to as f64;
            let all = (0..2 * reach as usize).map(|k| {
                let d = k as f64 - reach + 1.0 - part;
                let wave = match d * keep {
                    0.0 => 1.0,
                    d => (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d),
                };
                let fade = (std::f64::consts::FRAC_PI_2 * d / reach).cos().max(0.0);
                wave * fade * fade
            });
            let all: Vec<f64> = all.collect();
            let sum: f64 = all.iter().sum();
            all.into_iter().map(|w| (w / sum) as f32).collect()
        })
        .collect();
    let count = (x.len() * to).div_ceil(from);
    (0..count)
        .into_par_iter()
        .map(|i| {
            let first = (i * from / to) as i64 - reach as i64 + 1;
            let w = &weights[i % to];
            let get = |k: usize| x.get(usize::try_from(first + k as i64).ok()?);
            w.iter()
                .enumerate()
                .filter_map(|(k, w)| get(k).map(|x| x * w))
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, rate: usize, seconds: f32) -> Vec<f32> {
        (0..(rate as f32 * seconds) as usize)
            .map(|i| (2.0 * PI * hz * i as f32 / rate as f32).sin() * 0.5)
            .collect()
    }

    /// A WAV file of whole numbers, with the same sound in all channels.
    pub fn wav(samples: &[f32], rate: usize, channels: usize) -> Vec<u8> {
        let mut out = b"RIFF".to_vec();
        let size = samples.len() * channels * 2;
        out.extend((36 + size as u32).to_le_bytes());
        out.extend(b"WAVEfmt \x10\0\0\0\x01\0");
        out.extend((channels as u16).to_le_bytes());
        out.extend((rate as u32).to_le_bytes());
        out.extend(((rate * channels * 2) as u32).to_le_bytes());
        out.extend((channels as u16 * 2).to_le_bytes());
        out.extend(b"\x10\0data");
        out.extend((size as u32).to_le_bytes());
        for s in samples {
            let s = (s * 32767.0) as i16;
            (0..channels).for_each(|_| out.extend(s.to_le_bytes()));
        }
        out
    }

    #[test]
    fn tells_sounds_from_pictures() {
        assert!(is_sound(&wav(&[0.0; 8], 8000, 1)));
        assert!(is_sound(b"ID3\x04") && is_sound(b"OggS") && is_sound(&[0xff, 0xfb, 0x90]));
        assert!(is_sound(b"\0\0\0\x20ftypM4A "));
        for picture in [
            &b"RIFF\0\0\0\0WEBPVP8 "[..],
            b"\x89PNG\r\n",
            &[0xff, 0xd8, 0xff, 0xe0],
            b"\0\0\0\x20ftypheic",
            b"GIF89a",
            b"",
        ] {
            assert!(!is_sound(picture));
        }
    }

    #[test]
    fn opens_and_resamples() {
        let (x, rate) = open(&wav(&tone(440.0, 44_100, 1.0), 44_100, 2)).unwrap();
        assert_eq!((x.len(), rate), (44_100, 44_100));
        let y = resample(&x, rate, RATE);
        assert_eq!(y.len(), RATE);
        let off = |(a, b): (&f32, f32)| (a - b).abs();
        let middle = 200..RATE - 200;
        let want = tone(440.0, RATE, 1.0);
        let worst = middle.clone().map(|i| off((&y[i], want[i])));
        assert!(worst.fold(0.0, f32::max) < 0.002);
        // One that is too high for the new rate is gone.
        let high = resample(&tone(12_000.0, 48_000, 1.0), 48_000, RATE);
        assert!(high[middle].iter().all(|v| v.abs() < 0.002));
        assert!(open(b"RIFF\x10\0\0\0WAVEnonsense").is_err());
    }

    #[test]
    fn finds_the_right_band() {
        let x = bands(&tone(1000.0, RATE, 0.5));
        assert_eq!(x.len() / BANDS, looks(RATE / 2));
        let loudest = |x: &[f32]| (0..BANDS).max_by(|a, b| x[*a].total_cmp(&x[*b])).unwrap();
        // 1000 Hz is 1000 mel, and the bands end at 2840.
        assert_eq!(loudest(&x[20 * BANDS..][..BANDS]), 44);
        assert!((bands(&[0.0; 1600])[0] - 0.001f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn finds_the_right_band_for_lfm() {
        let x = fine_bands(&tone(1000.0, RATE, 0.5));
        let loudest = |x: &[f32]| (0..BANDS).max_by(|a, b| x[*a].total_cmp(&x[*b])).unwrap();
        // 1000 Hz is 15 of about 45.2, and there are 129 steps.
        assert_eq!(loudest(&x[20 * BANDS..][..BANDS]), 42);
        assert_eq!(fine_bands(&[0.0; 560]), [-2.0; 2 * BANDS]);
    }

    #[test]
    fn bends_like_the_exact_gelu() {
        for (x, want) in [
            (0.0, 0.0),
            (1.0, 0.841_345),
            (-1.0, -0.158_655),
            (3.0, 2.995_95),
        ] {
            assert!((gelu(x) - want).abs() < 1e-5, "{x}: {}", gelu(x));
        }
    }

    #[test]
    fn halves_each_channel() {
        // Four moments of two bands, one channel, and weights that pick the middle or
        // the moment after it.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut w = [0.0; 18];
        (w[4], w[9 + 5]) = (1.0, 1.0);
        assert_eq!(halve_each(&x, [2, 1], &w, 2), [1.0, 3.0, 5.0, 7.0]);
    }

    #[test]
    fn counts_tokens() {
        assert_eq!(moments(SEGMENT), 750);
        assert_eq!(moments(RATE), 25);
        assert_eq!(moments(RATE / 10), 3);
    }

    #[test]
    fn multiplies() {
        let w: Vec<f32> = (0..40 * 3).map(|i| i as f32).collect();
        let x = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0];
        let y = product(&x, [3, 40], |r, out| {
            out.copy_from_slice(&w[r.start * 3..r.end * 3])
        });
        assert_eq!((y[0], y[39], y[40], y[79]), (4.0, 355.0, 1.0, 118.0));
        // In every size, it's what plain multiplying gives.
        let some = |n: usize, k: f32| (0..n).map(|i| (i as f32 * k).sin()).collect::<Vec<_>>();
        for (rows, cols, count) in [(16, 8, 3), (21, 16, 7), (4, 24, 1)] {
            let (w, x) = (some(rows * cols, 0.7), some(count * cols, 1.3));
            let y = product(&x, [cols, rows], |r, out| {
                out.copy_from_slice(&w[r.start * cols..r.end * cols])
            });
            for (i, y) in y.iter().enumerate() {
                let (x, w) = (&x[i / rows * cols..], &w[i % rows * cols..][..cols]);
                let want: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
                assert!((y - want).abs() < 1e-4);
            }
        }
        let y = smear(&[1.0, 10.0, 2.0, 20.0], &[0.5, 1.0, 0.0, 1.0], 2).unwrap();
        assert_eq!(y, [1.0, 10.0, 2.5, 20.0]);
    }

    /// Where the time goes, for the listening part in CRABBO_EARS and the sound in
    /// CRABBO_SOUND.
    #[test]
    #[ignore]
    fn takes_its_time() {
        let path = |k: &str| std::env::var(k).unwrap();
        let h = Hearing::load(Path::new(&path("CRABBO_EARS"))).unwrap();
        let clip = Arc::new(
            h.prepare(&std::fs::read(path("CRABBO_SOUND")).unwrap())
                .unwrap(),
        );
        for round in 0..2 {
            let mut l = Hearing::listen(clip.clone());
            let all = std::time::Instant::now();
            let mut times = vec![];
            loop {
                let now = std::time::Instant::now();
                let done = h.step(&mut l).unwrap();
                times.push(now.elapsed().as_millis());
                if done.is_some() {
                    break;
                }
            }
            println!(
                "round {round}: {:?} for {} tokens, {times:?}",
                all.elapsed(),
                clip.count
            );
        }
        let x = vec![0.5; 750 * 4096];
        for (name, cols) in [("ffn_up", 1024), ("ffn_down", 4096)] {
            let now = std::time::Instant::now();
            h.product(&format!("a.blk.0.{name}.weight"), &x[..750 * cols], cols)
                .unwrap();
            println!("{name}: {:?}", now.elapsed());
        }
        let now = std::time::Instant::now();
        swish(&mut x.clone());
        println!("swish: {:?}", now.elapsed());
    }
}
