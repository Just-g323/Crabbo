//! Runs layers that don't fit on the graphics card on the processor instead.
//! The weights stay where they are, in normal memory, so nothing has to be
//! copied to the card for each new token.

use super::{
    gguf::Format,
    gpu::{Gpu, Rotate},
};
use anyhow::{Result, anyhow};
use half::f16;
use rayon::prelude::*;
use wgpu::{Buffer, BufferView};

/// Whether this processor has the instructions the code below needs. Nearly
/// every one made since 2013 does.
pub fn able() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The sum of all products. Works in any case, though faster where ble.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    match able() && a.len() == b.len() && a.len().is_multiple_of(8) {
        true => fast::dot(a, b),
        false => a.iter().zip(b).map(|(a, b)| a * b).sum(),
    }
}

/// All products of three vectors with four rows of weights: those of the first
/// vector, then those of the next. Much faster than one by one.
pub fn tile(w: &[f32], x: &[f32], cols: usize) -> [f32; 12] {
    assert!(w.len() == 4 * cols && x.len() == 3 * cols);
    match able() && cols.is_multiple_of(8) {
        true => fast::tile(w, x, cols),
        false => std::array::from_fn(|i| {
            let w = &w[i % 4 * cols..][..cols];
            w.iter().zip(&x[i / 4 * cols..]).map(|(a, b)| a * b).sum()
        }),
    }
}

/// A weight matrix in normal memory, packed the way the shaders read it.
#[derive(Clone)]
pub struct Host {
    pub main: Buffer,
    pub side: Buffer,
    pub format: Format,
    pub rows: usize,
    pub blocks: usize,
    /// How many experts share it.
    pub parts: usize,
}

/// The parts of a layer that looks back over the conversation.
pub struct Attention {
    pub q: Host,
    /// Qwen 3.5: decides how much of each head gets through.
    pub sift: Option<Host>,
    /// LFM3: the same with one number for each head.
    pub ease: Option<Host>,
    pub k: Host,
    /// Without it, the keys are the values, too (some layers of Gemma).
    pub v: Option<Host>,
    /// Added to q, k and v, or empty.
    pub bias: [Vec<f32>; 3],
    /// Norms for each head's q and k, or empty.
    pub norms: [Vec<f32>; 2],
    /// One more score for each head, that leads nowhere, or empty.
    pub sinks: Vec<f32>,
    /// How many positions it looks back over.
    pub window: usize,
    /// Turns by the table for layers that see only nearby text.
    pub near: bool,
    /// Gemma: values get a norm, too.
    pub even: bool,
    /// What scores are multiplied by.
    pub scale: f32,
    /// They are squeezed to stay within this, or 0.
    pub soft: f32,
    /// How much longer turning makes values.
    pub tall: f32,
}

/// For layers where each token goes to a few of many experts.
pub struct Experts {
    pub router: Host,
    pub router_bias: Vec<f32>,
    /// LFM: each expert is weighed by itself, with a number for each that only
    /// matters for the choice.
    pub lean: Option<Vec<f32>>,
    pub used: usize,
    /// Added to what gate, up and down give, a row for each expert, or empty.
    pub bias: [Vec<f32>; 3],
    /// Uses gpt-oss's curve.
    pub swish: bool,
    /// Gate and up are one matrix, with the rows of each expert's gate first.
    pub joined: bool,
    /// Multiplies what each expert gives, or empty.
    pub scales: Vec<f32>,
    pub beside: Option<Beside>,
}

/// What every token goes through besides its experts.
pub struct Beside {
    pub gate: Host,
    pub up: Host,
    pub down: Host,
    /// Qwen 3.5: decides how much of it counts, or empty.
    pub lead: Vec<f32>,
    /// Gemma: for the choice of experts, for their input, and for what this and
    /// the experts give.
    pub norms: Option<[Vec<f32>; 4]>,
}

/// What Gemma and LFM3 do with the results of a layer.
pub struct Gemma {
    /// Norms for what attention gives, and for what the rest gives.
    pub after: [Vec<f32>; 2],
    pub scale: f32,
    /// Uses Gemma's curve.
    pub gelu: bool,
}

/// The parts of a layer with a running memory (Qwen 3.5).
pub struct Running {
    pub mixed: Host,
    pub gate: Host,
    pub fade: Host,
    pub fix: Host,
    /// Four rows, one for each of the last four tokens.
    pub conv: Vec<f32>,
    pub rates: Vec<f32>,
    pub norm: Vec<f32>,
}

/// The parts of a layer that mixes each token with a few before it (LFM).
pub struct Short {
    pub mixed: Host,
    /// A row for each of those tokens, oldest first.
    pub conv: Vec<f32>,
}

pub enum Look {
    Back(Attention),
    Memory(Running),
    Short(Short),
}

pub struct Layer {
    pub look: Look,
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub before: Vec<f32>,
    pub out: Host,
    /// Added to what `out` gives, or empty.
    pub out_bias: Vec<f32>,
    pub middle: Vec<f32>,
    pub gemma: Option<Gemma>,
    /// If any, the last three hold a matrix for each.
    pub experts: Option<Experts>,
    pub gate: Host,
    pub up: Option<Host>,
    pub down: Host,
    /// Keys and values as half floats, or the running memory and the last three
    /// rows. Laid out as on the card, which borrows them to read prompts.
    pub state: [Vec<u32>; 2],
    /// A copy to go back to, for running memories.
    pub saved: [Vec<u32>; 2],
}

pub struct Cpu {
    pub layers: Vec<Layer>,
    pub rotate: Rotate,
    /// With a grid, a table for each number of a place. The second is for layers
    /// that see only nearby text.
    pub turns: [Vec<f32>; 2],
    pub grid: bool,
    pub eps: f32,
    /// Positions the cache has room for.
    pub slots: usize,
    pool: rayon::ThreadPool,
    /// Weights that can be read right now. The card can't touch them meanwhile.
    open: Vec<[BufferView; 2]>,
}

/// The input of a product as signed bytes, in blocks of 32.
struct Small {
    /// In the order 4-bit weights are stored: low nibbles, then high ones.
    nibbles: Vec<i8>,
    plain: Vec<i8>,
    /// Scale, and minus the scaled sum, of each block.
    scales: Vec<[f32; 2]>,
    /// The scaled sum of each half block.
    halves: Vec<[f32; 2]>,
}

fn shrink(x: &[f32]) -> Small {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn quick(x: &[f32]) -> Small {
        shrink_plainly(x)
    }
    #[cfg(target_arch = "x86_64")]
    if able() {
        // SAFETY: just checked.
        return unsafe { quick(x) };
    }
    shrink_plainly(x)
}

#[inline(always)]
fn shrink_plainly(x: &[f32]) -> Small {
    let blocks = x.len() / 32;
    let mut s = Small {
        nibbles: vec![0; x.len()],
        plain: vec![0; x.len()],
        scales: vec![[0.0; 2]; blocks],
        halves: vec![[0.0; 2]; blocks],
    };
    for (b, x) in x.chunks_exact(32).enumerate() {
        let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = top / 127.0;
        let k = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let mut sums = [0i32; 2];
        let q: [i8; 32] = std::array::from_fn(|i| (x[i] * k).round_ties_even() as i8);
        for (i, q) in q.iter().enumerate() {
            sums[i / 16] += i32::from(*q);
            s.nibbles[b * 32 + i / 8 * 4 + i % 4 + i / 4 % 2 * 16] = *q;
        }
        s.plain[b * 32..][..32].copy_from_slice(&q);
        s.halves[b] = sums.map(|v| v as f32 * scale);
        s.scales[b] = [scale, -(s.halves[b][0] + s.halves[b][1])];
    }
    s
}

impl Cpu {
    pub fn new(
        layers: Vec<Layer>,
        rotate: Rotate,
        turns: [Vec<f32>; 2],
        grid: bool,
        eps: f32,
        slots: usize,
    ) -> Result<Self> {
        let threads = std::env::var("ENGINE_THREADS").ok();
        let threads = threads.and_then(|n| n.parse().ok()).unwrap_or(0);
        Ok(Self {
            layers,
            rotate,
            turns,
            grid,
            eps,
            slots,
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("engine {i}"))
                .build()?,
            open: vec![],
        })
    }

    /// Makes the weights readable here.
    fn open(&mut self, gpu: &Gpu) -> Result<()> {
        if !self.open.is_empty() {
            return Ok(());
        }
        for h in self.layers.iter().flat_map(Layer::hosts) {
            for b in [&h.main, &h.side] {
                b.map_async(wgpu::MapMode::Read, .., |_| {});
            }
        }
        gpu.wait()?;
        let view = |b: &Buffer| {
            b.get_mapped_range(..)
                .map_err(|e| anyhow!("can't read the model from memory: {e}"))
        };
        let hosts = self.layers.iter().flat_map(Layer::hosts);
        let views = hosts.map(|h| Ok([view(&h.main)?, view(&h.side)?]));
        self.open = views.collect::<Result<_>>()?;
        Ok(())
    }

    /// Lets the card fetch the weights again.
    pub fn close(&mut self) {
        if self.open.is_empty() {
            return;
        }
        self.open.clear();
        for h in self.layers.iter().flat_map(Layer::hosts) {
            h.main.unmap();
            h.side.unmap();
        }
    }

    /// Runs one token through all the layers. `spot` is its place, as time, row
    /// and column.
    pub fn step(&mut self, gpu: &Gpu, x: &mut [f32], pos: usize, spot: [f32; 3]) -> Result<()> {
        self.open(gpu)?;
        let mut views = self.open.iter();
        let place = Place {
            pos,
            spot,
            grid: self.grid,
            slots: self.slots,
            eps: self.eps,
            rotate: self.rotate,
            turns: &self.turns,
        };
        let layers = &mut self.layers;
        self.pool.install(|| {
            for l in layers {
                let weights = l.hosts().len();
                let views: Vec<_> = views.by_ref().take(weights).collect();
                l.step(&views, x, &place);
            }
        });
        Ok(())
    }
}

/// What a layer needs to know besides its input.
struct Place<'a> {
    pos: usize,
    spot: [f32; 3],
    grid: bool,
    slots: usize,
    eps: f32,
    rotate: Rotate,
    turns: &'a [Vec<f32>; 2],
}

/// y = W x
fn product(h: &Host, view: &[BufferView; 2], x: &Small) -> Vec<f32> {
    let mut y = vec![0.0; h.rows];
    let each = (h.rows / (rayon::current_num_threads() * 4)).max(16);
    let (main, side) = (&view[0][..], &view[1][..]);
    y.par_chunks_mut(each).enumerate().for_each(|(i, y)| {
        fast::rows(h.format, main, side, h.blocks, i * each, x, y);
    });
    y
}

/// The same for the rows of some experts, each with an input of its own.
fn picked(h: &Host, view: &[BufferView; 2], picks: &[usize], x: &[&Small]) -> Vec<f32> {
    let rows = h.rows / h.parts;
    let mut y = vec![0.0; rows * picks.len()];
    let each = (y.len() / (rayon::current_num_threads() * 4)).clamp(16, rows);
    let (main, side) = (&view[0][..], &view[1][..]);
    y.par_chunks_mut(rows)
        .zip(picks)
        .zip(x)
        .for_each(|((y, e), x)| {
            y.par_chunks_mut(each).enumerate().for_each(|(i, y)| {
                fast::rows(h.format, main, side, h.blocks, e * rows + i * each, x, y);
            });
        });
    y
}

/// Adds the rows of the picked experts, if there are any.
fn add_picked(y: &mut [f32], bias: &[f32], picks: &[usize]) {
    if !bias.is_empty() {
        let n = y.len() / picks.len();
        for (y, e) in y.chunks_mut(n).zip(picks) {
            y.iter_mut().zip(&bias[e * n..]).for_each(|(y, b)| *y += b);
        }
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let k = 1.0 / (fast::dot(x, x) / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(x, w)| x * w * k).collect()
}

/// x = x / (1 + e^-x) * y
fn gate(x: &mut [f32], y: &[f32]) {
    let mut e: Vec<f32> = x.iter().map(|v| -v).collect();
    fast::exp(&mut e);
    for ((x, e), y) in x.iter_mut().zip(e).zip(y) {
        *x *= y / (1.0 + e);
    }
}

/// Gemma's version, in the tanh form.
fn gelu(x: &mut [f32], y: &[f32]) {
    // 0.5 + 0.5 * tanh(t) = 1 / (1 + e^-2t)
    let mut e: Vec<f32> = x
        .iter()
        .map(|v| -2.0 * 0.797_884_6 * (v + 0.044715 * v * v * v))
        .collect();
    fast::exp(&mut e);
    for ((x, e), y) in x.iter_mut().zip(e).zip(y) {
        *x *= y / (1.0 + e);
    }
}

/// gpt-oss's version, with limits.
fn swish(x: &mut [f32], y: &[f32]) {
    let mut e: Vec<f32> = x.iter().map(|v| -1.702 * v.min(7.0)).collect();
    fast::exp(&mut e);
    for ((x, e), y) in x.iter_mut().zip(e).zip(y) {
        *x = x.min(7.0) / (1.0 + e) * (1.0 + y.clamp(-7.0, 7.0));
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rotate(v: &mut [f32], p: &Place, near: bool) {
    let tables = if p.grid { 3 } else { 1 };
    let turns = &p.turns[usize::from(near)];
    let n = turns.len() / tables;
    for i in 0..n {
        let (a, b) = match p.rotate {
            Rotate::None => return,
            Rotate::Pairs => (2 * i, 2 * i + 1),
            Rotate::Halves => (i, i + n),
            Rotate::Quarters => unreachable!("only for pictures, on the card"),
        };
        let turn: f32 = (0..tables).map(|a| p.spot[a] * turns[a * n + i]).sum();
        let (s, c) = turn.sin_cos();
        (v[a], v[b]) = (v[a] * c - v[b] * s, v[a] * s + v[b] * c);
    }
}

impl Layer {
    /// All its weight matrices, always in the same order.
    fn hosts(&self) -> Vec<&Host> {
        let mut all = match &self.look {
            Look::Back(a) => {
                let sides = [a.sift.as_ref(), a.ease.as_ref()];
                let all = [Some(&a.q), sides[0], sides[1], Some(&a.k), a.v.as_ref()];
                all.into_iter().flatten().collect()
            }
            Look::Short(s) => vec![&s.mixed],
            Look::Memory(r) => vec![&r.mixed, &r.gate, &r.fade, &r.fix],
        };
        all.push(&self.out);
        if let Some(e) = &self.experts {
            let beside = e.beside.as_ref();
            all.extend(beside.into_iter().flat_map(|b| [&b.gate, &b.up, &b.down]));
            all.push(&e.router);
        }
        all.push(&self.gate);
        all.extend(&self.up);
        all.push(&self.down);
        all
    }

    fn step(&mut self, views: &[&[BufferView; 2]], x: &mut [f32], p: &Place) {
        let mut views = views.iter();
        let mut run = |h: &Host, x: &Small| product(h, views.next().expect("one per matrix"), x);
        let small = shrink(&rms_norm(x, &self.before, p.eps));
        let sizes = (self.heads, self.kv_heads, self.head);
        let seen = match &self.look {
            Look::Back(a) => {
                let q = run(&a.q, &small);
                let sift = a.sift.as_ref().map(|h| run(h, &small));
                let ease = a.ease.as_ref().map(|h| run(h, &small));
                let k = run(&a.k, &small);
                let v = a.v.as_ref().map_or_else(|| k.clone(), |h| run(h, &small));
                let mut qkv = [q, k, v];
                for (y, b) in qkv.iter_mut().zip(&a.bias) {
                    y.iter_mut().zip(b).for_each(|(y, b)| *y += b);
                }
                let mut seen = attend(a, sizes, &mut self.state, qkv, p);
                if let Some(s) = sift {
                    seen.iter_mut().zip(s).for_each(|(y, s)| *y *= sigmoid(s));
                }
                for (part, s) in seen.chunks_mut(self.head).zip(ease.unwrap_or_default()) {
                    part.iter_mut().for_each(|y| *y *= sigmoid(s));
                }
                seen
            }
            Look::Short(s) => {
                let mixed = run(&s.mixed, &small);
                let rows = bytemuck::cast_slice_mut(&mut self.state[0]);
                short(&s.conv, rows, &mixed)
            }
            Look::Memory(r) => {
                let mixed = run(&r.mixed, &small);
                let mut g = run(&r.gate, &small);
                let (fade, fix) = (run(&r.fade, &small), run(&r.fix, &small));
                gate(
                    &mut g,
                    &remember(r, sizes, &mut self.state, mixed, [&fade, &fix], p.eps),
                );
                g
            }
        };
        let mut y = run(&self.out, &shrink(&seen));
        y.iter_mut().zip(&self.out_bias).for_each(|(y, b)| *y += b);
        let act: fn(&mut [f32], &[f32]) = match self.gemma.as_ref().is_some_and(|g| g.gelu) {
            true => gelu,
            false => gate,
        };
        // Adds what a part gives, which Gemma norms first.
        let settle = |x: &mut [f32], y: Vec<f32>, second: usize| match &self.gemma {
            Some(g) => {
                let scale = if second == 1 { g.scale } else { 1.0 };
                let y = rms_norm(&y, &g.after[second], p.eps);
                x.iter_mut().zip(y).for_each(|(x, y)| *x = (*x + y) * scale);
            }
            None => x.iter_mut().zip(y).for_each(|(x, y)| *x += y),
        };
        settle(x, y, 0);

        let middle = rms_norm(x, &self.middle, p.eps);
        let mut small = shrink(&middle);
        let Some(e) = &self.experts else {
            let mut g = run(&self.gate, &small);
            act(&mut g, &run(self.up.as_ref().expect("no experts"), &small));
            settle(x, run(&self.down, &shrink(&g)), 1);
            return;
        };
        let mut sum = vec![0.0; x.len()];
        if let Some(b) = &e.beside {
            let mut g = run(&b.gate, &small);
            act(&mut g, &run(&b.up, &small));
            sum = run(&b.down, &shrink(&g));
            if !b.lead.is_empty() {
                let k = sigmoid(fast::dot(&middle, &b.lead));
                sum.iter_mut().for_each(|v| *v *= k);
            }
            if let Some([choice, _, after, _]) = &b.norms {
                sum = rms_norm(&sum, after, p.eps);
                small = shrink(&rms_norm(x, choice, p.eps));
            }
        }
        let mut scores = run(&e.router, &small);
        scores
            .iter_mut()
            .zip(&e.router_bias)
            .for_each(|(s, b)| *s += b);
        let mut ranks = scores.clone();
        if let Some(lean) = &e.lean {
            scores.iter_mut().for_each(|s| *s = sigmoid(*s));
            ranks = scores.iter().zip(lean).map(|(s, l)| s + l).collect();
        }
        let mut picks: Vec<usize> = (0..scores.len()).collect();
        picks.sort_by(|a, b| ranks[*b].total_cmp(&ranks[*a]));
        picks.truncate(e.used);
        let top = scores[picks[0]];
        let weigh = |i: &usize| match e.lean {
            Some(_) => scores[*i],
            None => (scores[*i] - top).exp(),
        };
        let mut share: Vec<f32> = picks.iter().map(weigh).collect();
        let all: f32 = share.iter().sum();
        for (s, i) in share.iter_mut().zip(&picks) {
            *s *= e.scales.get(*i).unwrap_or(&1.0) / all;
        }
        let norms = e.beside.as_ref().and_then(|b| b.norms.as_ref());
        if let Some([_, before, ..]) = norms {
            small = shrink(&rms_norm(x, before, p.eps));
        }

        let mut run = |h: &Host, x: &[&Small], bias: &[f32]| {
            let mut y = picked(h, views.next().expect("one per matrix"), &picks, x);
            add_picked(&mut y, bias, &picks);
            y
        };
        let same = vec![&small; picks.len()];
        let mut g = run(&self.gate, &same, &e.bias[0]);
        let up = self.up.as_ref().map(|h| run(h, &same, &e.bias[1]));
        let n = g.len() / picks.len();
        let each = g.par_chunks_mut(n).enumerate().map(|(i, g)| {
            let (g, up) = match &up {
                Some(up) => (g, &up[i * n..][..n]),
                None => {
                    let (g, up) = g.split_at_mut(n / 2);
                    (g, &*up)
                }
            };
            match e.swish {
                true => swish(g, up),
                false => act(g, up),
            }
            shrink(g)
        });
        let each: Vec<Small> = each.collect();
        let y = run(&self.down, &each.iter().collect::<Vec<_>>(), &e.bias[2]);
        let mut said = vec![0.0; x.len()];
        for (y, share) in y.chunks(x.len()).zip(share) {
            said.iter_mut().zip(y).for_each(|(s, y)| *s += y * share);
        }
        if let Some([.., after]) = norms {
            said = rms_norm(&said, after, p.eps);
        }
        sum.iter_mut().zip(said).for_each(|(s, v)| *s += v);
        settle(x, sum, 1);
    }
}

/// Stores this token's keys and values, and looks up what its queries match.
fn attend(
    a: &Attention,
    (heads, kv_heads, head): (usize, usize, usize),
    state: &mut [Vec<u32>; 2],
    [mut q, mut k, mut v]: [Vec<f32>; 3],
    p: &Place,
) -> Vec<f32> {
    for ((x, w), turn) in [(&mut q, &a.norms[0]), (&mut k, &a.norms[1])]
        .into_iter()
        .zip([true, true])
    {
        for x in x.chunks_mut(head) {
            if !w.is_empty() {
                x.copy_from_slice(&rms_norm(x, w, p.eps));
            }
            if turn {
                rotate(x, p, a.near);
                if a.tall != 1.0 {
                    let turned = 2 * p.turns[usize::from(a.near)].len();
                    x[..turned].iter_mut().for_each(|v| *v *= a.tall);
                }
            }
        }
    }
    if a.even {
        let ones = vec![1.0; head];
        for x in v.chunks_mut(head) {
            x.copy_from_slice(&rms_norm(x, &ones, p.eps));
        }
    }
    // The cache keeps 32 positions side by side, four values of each at a time.
    for (cache, x) in state.iter_mut().zip([&k, &v]) {
        let cache: &mut [f16] = bytemuck::cast_slice_mut(cache);
        for (h, x) in x.chunks(head).enumerate() {
            let at = (h * p.slots + p.pos / 32 * 32) * head + p.pos % 32 * 4;
            for (i, x) in x.chunks(4).enumerate() {
                for (to, x) in cache[at + i * 128..].iter_mut().zip(x) {
                    *to = f16::from_f32(*x);
                }
            }
        }
    }
    let [keys, values] = &*state;
    let (keys, values): (&[f16], &[f16]) =
        (bytemuck::cast_slice(keys), bytemuck::cast_slice(values));
    let share = heads / kv_heads;
    // It starts at the first group of 32 with something in sight.
    let hidden = (p.pos + 1).saturating_sub(a.window);
    let first = hidden / 32 * 32;
    let (hidden, all) = (hidden - first, p.pos + 1 - first);
    let mut out = vec![0.0; heads * head];
    out.par_chunks_mut(head)
        .zip(q.par_chunks(head))
        .enumerate()
        .for_each(|(h, (out, q))| {
            let at = (h / share * p.slots + first) * head;
            let mut scores = vec![0.0; all.next_multiple_of(32)];
            fast::scores(&keys[at..], q, &mut scores);
            if a.soft > 0.0 {
                let (k, back) = (a.scale / a.soft, a.soft / a.scale);
                scores.iter_mut().for_each(|s| *s = (*s * k).tanh() * back);
            }
            let sink = a.sinks.get(h).map_or(f32::MIN, |s| s / a.scale);
            let top = scores[hidden..all].iter().copied().fold(sink, f32::max);
            scores[..all]
                .iter_mut()
                .for_each(|s| *s = (*s - top) * a.scale);
            fast::exp(&mut scores[..all]);
            scores[..hidden].fill(0.0);
            let sum: f32 = scores[..all].iter().sum();
            let sum = sum + ((sink - top) * a.scale).exp();
            scores[..all].iter_mut().for_each(|s| *s /= sum);
            scores[all..].fill(0.0);
            fast::blend(&values[at..], &scores, out);
        });
    out
}

/// LFM: mixes the product of two parts of a row with that of the rows before, and
/// multiplies it by the third part. `rows` are the ones before, oldest first.
fn short(conv: &[f32], rows: &mut [f32], mixed: &[f32]) -> Vec<f32> {
    let n = mixed.len() / 3;
    let now: Vec<f32> = (0..n).map(|i| mixed[i] * mixed[2 * n + i]).collect();
    let old = rows.len() / n;
    let out = (0..n).map(|i| {
        let before: f32 = (0..old).map(|t| conv[t * n + i] * rows[t * n + i]).sum();
        mixed[n + i] * (before + conv[old * n + i] * now[i])
    });
    let out = out.collect();
    rows.copy_within(n.., 0);
    rows[(old - 1) * n..].copy_from_slice(&now);
    out
}

/// Qwen 3.5: fades, corrects and reads the running memory.
fn remember(
    r: &Running,
    (heads, kv_heads, head): (usize, usize, usize),
    state: &mut [Vec<u32>; 2],
    mixed: Vec<f32>,
    [fade, fix]: [&[f32]; 2],
    eps: f32,
) -> Vec<f32> {
    let [memory, rows] = state;
    let (memory, rows): (&mut [f32], &mut [f32]) = (
        bytemuck::cast_slice_mut(memory),
        bytemuck::cast_slice_mut(rows),
    );
    // Each value is mixed with the three before it.
    let n = mixed.len();
    let mut x = vec![0.0; n];
    for (i, x) in x.iter_mut().enumerate() {
        let old = [rows[i], rows[n + i], rows[2 * n + i], mixed[i]];
        *x = (0..4).map(|t| r.conv[t * n + i] * old[t]).sum();
    }
    let ones = vec![1.0; n];
    gate(&mut x, &ones);
    rows.copy_within(n.., 0);
    rows[2 * n..].copy_from_slice(&mixed);

    let shrink = 1.0 / (head as f32).sqrt();
    let (qk, values) = x.split_at_mut(2 * kv_heads * head);
    for (i, x) in qk.chunks_mut(head).enumerate() {
        let k = 1.0 / (fast::dot(x, x) + eps).sqrt() * if i < kv_heads { shrink } else { 1.0 };
        x.iter_mut().for_each(|v| *v *= k);
    }
    let (q, k) = qk.split_at(kv_heads * head);
    let mut out = vec![0.0; heads * head];
    out.par_chunks_mut(head)
        .zip(memory.par_chunks_mut(head * head))
        .enumerate()
        .for_each(|(h, (out, memory))| {
            let part = |x| -> &[f32] {
                let x: &[f32] = x;
                &x[h % kv_heads * head..][..head]
            };
            let (q, k, value) = (part(q), part(k), &values[h * head..][..head]);
            let s = fade[h] + r.rates[heads + h];
            let fade = ((s.max(0.0) + (-s.abs()).exp().ln_1p()) * r.rates[h]).exp();
            let fix = sigmoid(fix[h]);
            for ((out, row), v) in out.iter_mut().zip(memory.chunks_mut(head)).zip(value) {
                let fix = (v - fast::dot(row, k) * fade) * fix;
                row.iter_mut()
                    .zip(k)
                    .for_each(|(m, k)| *m = *m * fade + k * fix);
                *out = fast::dot(row, q);
            }
            let normed = rms_norm(out, &r.norm, eps);
            out.copy_from_slice(&normed);
        });
    out
}

/// The loops that do nearly all the work. Only used when `able` says so.
#[cfg(target_arch = "x86_64")]
mod fast {
    use super::{super::gguf::STEPS, Format, Small, f16};
    use std::arch::x86_64::*;

    /// Rows of a product, from `first` on.
    pub fn rows(
        format: Format,
        main: &[u8],
        side: &[u8],
        blocks: usize,
        first: usize,
        x: &Small,
        y: &mut [f32],
    ) {
        let (big, (unit, words)) = (format.main() * 4, format.side());
        assert!(blocks % unit == 0);
        assert!(x.scales.len() == blocks && x.halves.len() == blocks);
        assert!(x.plain.len() == blocks * 32 && x.nibbles.len() == blocks * 32);
        for (i, y) in y.iter_mut().enumerate() {
            let at = (first + i) * blocks;
            let main = &main[at * big..][..blocks * big];
            let side = &side[at / unit * words * 4..][..blocks / unit * words * 4];
            // SAFETY: the instructions were checked by `able`, the sizes just now.
            *y = unsafe {
                match format {
                    Format::Q4 => row4::<false>(main, side, blocks, x),
                    Format::Mx => row4::<true>(main, side, blocks, x),
                    Format::Q4K => row4k(main, side, blocks, x),
                    Format::Q6 => row6(main, side, blocks, x),
                    Format::Q8 => row8(main, side, blocks, x),
                }
            };
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn sum(v: __m256) -> f32 {
        let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)))
    }

    /// Two half floats and two zeros.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn pair(from: *const u8) -> __m128 {
        unsafe { _mm_cvtph_ps(_mm_cvtsi32_si128(from.cast::<i32>().read_unaligned())) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn two(from: &[f32; 2]) -> __m128 {
        unsafe { _mm_castpd_ps(_mm_load_sd(from.as_ptr().cast())) }
    }

    /// Low nibbles, then high ones.
    #[target_feature(enable = "avx2")]
    unsafe fn nibbles(from: *const u8) -> __m256i {
        unsafe {
            let m = _mm_loadu_si128(from.cast());
            let all =
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(m), _mm_srli_epi16::<4>(m));
            _mm256_and_si256(all, _mm256_set1_epi8(15))
        }
    }

    /// The sums of the products in a block, in eight parts. With `LOOK` the values
    /// stand for others, which are looked up with 12 added.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn block4<const LOOK: bool>(main: &[u8], x: &Small, b: usize) -> __m256 {
        unsafe {
            let mut w = nibbles(main.as_ptr().add(b * 16));
            if LOOK {
                let table: [u8; 16] = const {
                    let mut table = [0; 16];
                    let mut i = 0;
                    while i < 16 {
                        table[i] = (STEPS[i] + 12) as u8;
                        i += 1;
                    }
                    table
                };
                let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast()));
                w = _mm256_shuffle_epi8(table, w);
            }
            let x8 = _mm256_loadu_si256(x.nibbles.as_ptr().add(b * 32).cast());
            let s = _mm256_maddubs_epi16(w, x8);
            _mm256_cvtepi32_ps(_mm256_madd_epi16(s, _mm256_set1_epi16(1)))
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn row4<const LOOK: bool>(main: &[u8], side: &[u8], blocks: usize, x: &Small) -> f32 {
        unsafe {
            // Two sums, because each step has to wait for the one before it.
            let (mut a, mut b) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut low = _mm_setzero_ps();
            for u in 0..blocks / 2 {
                let s = _mm_cvtsi32_si128(side.as_ptr().add(u * 4).cast::<i32>().read_unaligned());
                let s = _mm_cvtph_ps(s);
                // Scale times scale, and minus the scale times the sum, for both.
                let k = _mm_loadu_ps(x.scales.as_ptr().add(u * 2).cast());
                let k = _mm_mul_ps(_mm_unpacklo_ps(s, s), k);
                a = _mm256_fmadd_ps(block4::<LOOK>(main, x, u * 2), _mm256_broadcastss_ps(k), a);
                let next = _mm256_broadcastss_ps(_mm_movehl_ps(k, k));
                b = _mm256_fmadd_ps(block4::<LOOK>(main, x, u * 2 + 1), next, b);
                low = _mm_add_ps(low, k);
            }
            let low = _mm_movehdup_ps(low);
            let low = _mm_add_ss(low, _mm_movehl_ps(low, low));
            let middle = if LOOK { 12.0 } else { 8.0 };
            sum(_mm256_add_ps(a, b)) + middle * _mm_cvtss_f32(low)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn row4k(main: &[u8], side: &[u8], blocks: usize, x: &Small) -> f32 {
        unsafe {
            let (mut a, mut b) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut low = _mm256_setzero_ps();
            for u in 0..blocks / 8 {
                let side = side.as_ptr().add(u * 20);
                let shared = pair(side.add(16));
                let shared = _mm256_broadcast_ps(&_mm_movelh_ps(shared, shared));
                for h in 0..2 {
                    let steps = _mm_loadl_epi64(side.add(h * 8).cast());
                    let steps = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(steps));
                    let at = u * 8 + h * 4;
                    let k = _mm256_loadu_ps(x.scales.as_ptr().add(at).cast());
                    let k = _mm256_mul_ps(_mm256_mul_ps(steps, shared), k);
                    low = _mm256_add_ps(low, k);
                    let one = _mm256_permute2f128_ps::<0x00>(k, k);
                    let two = _mm256_permute2f128_ps::<0x11>(k, k);
                    let s = block4::<false>(main, x, at);
                    a = _mm256_fmadd_ps(s, _mm256_permute_ps::<0x00>(one), a);
                    let s = block4::<false>(main, x, at + 1);
                    b = _mm256_fmadd_ps(s, _mm256_permute_ps::<0xaa>(one), b);
                    let s = block4::<false>(main, x, at + 2);
                    a = _mm256_fmadd_ps(s, _mm256_permute_ps::<0x00>(two), a);
                    let s = block4::<false>(main, x, at + 3);
                    b = _mm256_fmadd_ps(s, _mm256_permute_ps::<0xaa>(two), b);
                }
            }
            let low = _mm256_blend_ps::<0b1010_1010>(_mm256_setzero_ps(), low);
            sum(low) + sum(_mm256_add_ps(a, b))
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn row6(main: &[u8], side: &[u8], blocks: usize, x: &Small) -> f32 {
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let shifts = _mm256_setr_epi32(0, 4, 0, 4, 2, 6, 2, 6);
            let (mut all, mut low) = (_mm256_setzero_ps(), _mm_setzero_ps());
            for b in 0..blocks {
                let side = side.as_ptr().add(b * 12);
                let high = _mm_loadl_epi64(side.cast());
                let high = _mm256_broadcastsi128_si256(_mm_shuffle_epi32::<0b01_01_00_00>(high));
                let high = _mm256_and_si256(_mm256_srlv_epi32(high, shifts), _mm256_set1_epi8(3));
                let w = _mm256_or_si256(
                    nibbles(main.as_ptr().add(b * 16)),
                    _mm256_slli_epi16::<4>(high),
                );
                let x8 = _mm256_loadu_si256(x.nibbles.as_ptr().add(b * 32).cast());
                let s = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x8), ones);
                let k = pair(side.add(8));
                // The weights were stored with 32 added.
                low = _mm_fmadd_ps(k, two(x.halves.get_unchecked(b)), low);
                let k = _mm_mul_ps(k, _mm_set1_ps(x.scales.get_unchecked(b)[0]));
                all = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), halves(k), all);
            }
            sum(all) - 32.0 * (_mm_cvtss_f32(low) + _mm_cvtss_f32(_mm_movehdup_ps(low)))
        }
    }

    /// a, a, b, b, twice.
    #[target_feature(enable = "avx2")]
    fn halves(k: __m128) -> __m256 {
        _mm256_broadcast_ps(&_mm_unpacklo_ps(k, k))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn row8(main: &[u8], side: &[u8], blocks: usize, x: &Small) -> f32 {
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut all = _mm256_setzero_ps();
            for b in 0..blocks {
                let w = _mm256_loadu_si256(main.as_ptr().add(b * 32).cast());
                let x8 = _mm256_loadu_si256(x.plain.as_ptr().add(b * 32).cast());
                let s = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x8, w));
                let s = _mm256_madd_epi16(s, ones);
                let k = _mm_mul_ps(
                    pair(side.as_ptr().add(b * 4)),
                    _mm_set1_ps(x.scales.get_unchecked(b)[0]),
                );
                // The first half block, then the second.
                let k = _mm256_set_m128(_mm_movehdup_ps(k), _mm_moveldup_ps(k));
                let k = _mm256_permute_ps::<0>(k);
                all = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), k, all);
            }
            sum(all)
        }
    }

    /// Both must be as long, and a multiple of eight.
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        assert!(a.len() == b.len() && a.len() % 8 == 0);
        #[target_feature(enable = "avx2,fma")]
        unsafe fn go(a: &[f32], b: &[f32]) -> f32 {
            let mut all = [_mm256_setzero_ps(); 4];
            for i in (0..a.len()).step_by(8) {
                let s = &mut all[i / 8 % 4];
                // SAFETY: both have a multiple of eight values.
                unsafe {
                    let (a, b) = (a.as_ptr().add(i), b.as_ptr().add(i));
                    *s = _mm256_fmadd_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b), *s);
                }
            }
            let [a, b, c, d] = all;
            sum(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)))
        }
        // SAFETY: `able` checked the instructions.
        unsafe { go(a, b) }
    }

    /// For `cols` that are a multiple of eight.
    pub fn tile(w: &[f32], x: &[f32], cols: usize) -> [f32; 12] {
        assert!(w.len() == 4 * cols && x.len() == 3 * cols && cols % 8 == 0);
        #[target_feature(enable = "avx2,fma")]
        unsafe fn go(w: &[f32], x: &[f32], cols: usize) -> [f32; 12] {
            // With three vectors and a row, that is all sixteen registers.
            let mut all = [_mm256_setzero_ps(); 12];
            let (w, x) = (w.as_ptr(), x.as_ptr());
            for i in (0..cols).step_by(8) {
                // SAFETY: there are three vectors and four rows of that length.
                unsafe {
                    let (a, b, c) = (
                        _mm256_loadu_ps(x.add(i)),
                        _mm256_loadu_ps(x.add(cols + i)),
                        _mm256_loadu_ps(x.add(2 * cols + i)),
                    );
                    macro_rules! row {
                        ($r:literal) => {
                            let w = _mm256_loadu_ps(w.add($r * cols + i));
                            all[$r] = _mm256_fmadd_ps(a, w, all[$r]);
                            all[4 + $r] = _mm256_fmadd_ps(b, w, all[4 + $r]);
                            all[8 + $r] = _mm256_fmadd_ps(c, w, all[8 + $r]);
                        };
                    }
                    row!(0);
                    row!(1);
                    row!(2);
                    row!(3);
                }
            }
            all.map(|v| sum(v))
        }
        // SAFETY: `able` checked the instructions.
        unsafe { go(w, x, cols) }
    }

    pub fn exp(x: &mut [f32]) {
        #[target_feature(enable = "avx2,fma")]
        fn eight(x: __m256) -> __m256 {
            let x = _mm256_max_ps(x, _mm256_set1_ps(-87.0));
            let x = _mm256_min_ps(x, _mm256_set1_ps(88.0));
            // e^x = 2^n * e^r, with r small enough for a short series.
            let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
            );
            let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
            let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
            let mut y = _mm256_set1_ps(1.0 / 720.0);
            for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
                y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
            }
            let two = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
            _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(two)))
        }
        for x in x.chunks_mut(8) {
            let mut v = [0.0; 8];
            v[..x.len()].copy_from_slice(x);
            // SAFETY: eight values each way; `able` checked the instructions.
            unsafe { _mm256_storeu_ps(v.as_mut_ptr(), eight(_mm256_loadu_ps(v.as_ptr()))) };
            x.copy_from_slice(&v[..x.len()]);
        }
    }

    /// How well a query matches the key at each position.
    pub fn scores(keys: &[f16], q: &[f32], out: &mut [f32]) {
        assert!(keys.len() >= out.len() * q.len() && q.len() % 4 == 0 && out.len() % 32 == 0);
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn go(keys: *const f16, q: &[f32], out: &mut [f32]) {
            for (e, out) in out.chunks_exact_mut(8).enumerate() {
                let mut all = [_mm256_setzero_ps(); 4];
                // SAFETY: `scores` checked the sizes.
                unsafe {
                    let keys = keys.add(e / 4 * 32 * q.len() + e % 4 * 32);
                    for i in 0..q.len() / 4 {
                        let q = _mm256_broadcast_ps(&*q.as_ptr().add(i * 4).cast());
                        for (a, s) in all.iter_mut().enumerate() {
                            let k = _mm_loadu_si128(keys.add(i * 128 + a * 8).cast());
                            *s = _mm256_fmadd_ps(_mm256_cvtph_ps(k), q, *s);
                        }
                    }
                    let [a, b, c, d] = all;
                    let s = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
                    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                    _mm256_storeu_ps(out.as_mut_ptr(), _mm256_permutevar8x32_ps(s, order));
                }
            }
        }
        // SAFETY: as in `exp`.
        unsafe { go(keys.as_ptr(), q, out) }
    }

    /// Adds up the values at all positions by their scores.
    pub fn blend(values: &[f16], scores: &[f32], out: &mut [f32]) {
        assert!(values.len() >= scores.len() * out.len());
        assert!(out.len() % 4 == 0 && scores.len() % 32 == 0);
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn go(values: *const f16, scores: &[f32], out: &mut [f32]) {
            for (g, scores) in scores.chunks_exact(32).enumerate() {
                let w: [__m256; 16] = std::array::from_fn(|i| {
                    _mm256_set_m128(_mm_set1_ps(scores[2 * i + 1]), _mm_set1_ps(scores[2 * i]))
                });
                // SAFETY: `blend` checked the sizes.
                unsafe {
                    let values = values.add(g * 32 * out.len());
                    for (i, out) in out.chunks_exact_mut(4).enumerate() {
                        let mut all = [_mm256_setzero_ps(); 4];
                        for (a, w) in w.iter().enumerate() {
                            let v = _mm_loadu_si128(values.add(i * 128 + a * 8).cast());
                            all[a % 4] = _mm256_fmadd_ps(_mm256_cvtph_ps(v), *w, all[a % 4]);
                        }
                        let [a, b, c, d] = all;
                        let s = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
                        let s =
                            _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
                        _mm_storeu_ps(out.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(out.as_ptr()), s));
                    }
                }
            }
        }
        // SAFETY: as in `exp`.
        unsafe { go(values.as_ptr(), scores, out) }
    }
}

/// Never reached: `able` says no on other processors.
#[cfg(not(target_arch = "x86_64"))]
mod fast {
    use super::{Format, Small, f16};
    pub fn rows(_: Format, _: &[u8], _: &[u8], _: usize, _: usize, _: &Small, _: &mut [f32]) {
        unreachable!()
    }
    pub fn dot(_: &[f32], _: &[f32]) -> f32 {
        unreachable!()
    }
    pub fn tile(_: &[f32], _: &[f32], _: usize) -> [f32; 12] {
        unreachable!()
    }
    pub fn exp(_: &mut [f32]) {
        unreachable!()
    }
    pub fn scores(_: &[f16], _: &[f32], _: &mut [f32]) {
        unreachable!()
    }
    pub fn blend(_: &[f16], _: &[f32], _: &mut [f32]) {
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "measures speed"]
    fn memory_speed() {
        let gpu = Gpu::new("").unwrap();
        let (rows, blocks) = (16384, 160);
        let data = sample(Format::Q4K, 8 * 20);
        let data: Vec<u32> = data
            .iter()
            .cycle()
            .take(rows * blocks * 5)
            .copied()
            .collect();
        let (main, side) = split(Format::Q4K, &data, rows);
        let x = shrink(&noise(blocks * 32));
        let many: Vec<_> = (0..16).map(|_| (main.clone(), side.clone())).collect();
        let held: Vec<_> = (0..16)
            .map(|_| (gpu.hold(&main).unwrap(), gpu.hold(&side).unwrap()))
            .collect();
        for (a, b) in &held {
            a.map_async(wgpu::MapMode::Read, .., |_| {});
            b.map_async(wgpu::MapMode::Read, .., |_| {});
        }
        gpu.wait().unwrap();
        let views: Vec<_> = held
            .iter()
            .map(|(a, b)| {
                (
                    a.get_mapped_range(..).unwrap(),
                    b.get_mapped_range(..).unwrap(),
                )
            })
            .collect();
        let bytes = ((main.len() + side.len()) * 4 * 16) as f32;
        let small = 64;
        for threads in [1, 2, 3, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let go = |name: &str, list: &[(&[u8], &[u8])], rows: usize, times: usize| {
                    let mut y = vec![0.0; rows];
                    let mut run = || {
                        let t = std::time::Instant::now();
                        for _ in 0..times {
                            for (m, s) in list {
                                let each = rows / threads / 4;
                                y.par_chunks_mut(each).enumerate().for_each(|(i, y)| {
                                    fast::rows(Format::Q4K, m, s, blocks, i * each, &x, y);
                                });
                            }
                        }
                        t.elapsed().as_secs_f32()
                    };
                    run();
                    let part = rows as f32 / 16384.0 * list.len() as f32 / 16.0;
                    println!(
                        "{threads} threads, {name}: {:.1} GB/s",
                        bytes * part * times as f32 / run() / 1e9
                    );
                };
                let a: Vec<(&[u8], &[u8])> = many
                    .iter()
                    .map(|(a, b)| (bytemuck::cast_slice(a), bytemuck::cast_slice(b)))
                    .collect();
                let b: Vec<(&[u8], &[u8])> = views.iter().map(|(a, b)| (&a[..], &b[..])).collect();
                go("own memory", &a, rows, 1);
                go("held memory", &b, rows, 1);
                go("in cache", &a[..1], small * threads, 100);
            });
        }
    }

    use super::{
        super::gguf::{sample, split_all as split, unpack},
        *,
    };

    fn noise(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u32).wrapping_mul(2654435761) >> 16) as f32 / 32768.0 - 1.0)
            .collect()
    }

    #[test]
    fn products_match_plain_sums() {
        if !able() {
            return;
        }
        let (rows, blocks) = (8, 16);
        for format in [Format::Q4, Format::Q4K, Format::Q6, Format::Q8, Format::Mx] {
            let w = sample(format, rows * blocks);
            // Every block has a 1, so that signed bytes hold these exactly.
            let mut x: Vec<f32> = noise(blocks * 32)
                .iter()
                .map(|v| (v * 126.0).round() / 127.0)
                .collect();
            x.iter_mut().step_by(32).for_each(|v| *v = 1.0);
            let (main, side) = split(format, &w, rows);
            let mut y = vec![0.0; rows - 1];
            let (main, side) = (bytemuck::cast_slice(&main), bytemuck::cast_slice(&side));
            fast::rows(format, main, side, blocks, 1, &shrink(&x), &mut y);
            for (y, w) in y.iter().zip(unpack(format, &w).chunks(x.len()).skip(1)) {
                let want: f32 = w.iter().zip(&x).map(|(w, x)| w * x).sum();
                assert!((want - y).abs() < 0.01, "{format:?}: {want} vs {y}");
            }
        }
    }

    #[test]
    fn looks_back_like_plain_sums() {
        if !able() {
            return;
        }
        let (head, slots) = (16, 64);
        let plain = noise(head * slots);
        let mut cache = vec![f16::ZERO; head * slots];
        for (i, v) in plain.iter().enumerate() {
            let (pos, c) = (i / head, i % head);
            cache[pos / 32 * 32 * head + c / 4 * 128 + pos % 32 * 4 + c % 4] = f16::from_f32(*v);
        }
        let (q, mut s) = (&noise(200)[200 - head..], vec![0.0; slots]);
        fast::scores(&cache, q, &mut s);
        for (s, k) in s.iter().zip(plain.chunks(head)) {
            assert!((s - fast::dot(q, k)).abs() < 0.01);
        }
        let mut out = vec![0.0; head];
        fast::blend(&cache, &s, &mut out);
        for (c, out) in out.iter().enumerate() {
            let want: f32 = (0..slots).map(|p| s[p] * plain[p * head + c]).sum();
            assert!((want - out).abs() < 0.02, "{want} vs {out}");
        }
        let mut e = vec![-90.0, -10.0, -1.0, 0.0, 0.3, 1.0, 5.0, 20.0, -0.5];
        let want: Vec<f32> = e.iter().map(|v: &f32| v.exp()).collect();
        fast::exp(&mut e);
        for (e, w) in e.iter().zip(want) {
            assert!((e - w).abs() <= w * 1e-5 + 1e-30, "{e} vs {w}");
        }
    }
}
