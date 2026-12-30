//! Turns pictures into vectors that a language model reads like words. Models that
//! can do this come with a second file: a small model of its own for pictures.

use super::{
    cpu::dot,
    gguf::{Gguf, Meta, Pad, Work},
    gpu::{Gpu, Rotate, Shader, WIDE},
    model::{AHEAD, ALL, At, Builder, CHUNK, Fetch, Heads, Op, plan, run_ops},
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use std::{collections::HashMap, io::Cursor, path::Path, sync::Arc};
use wgpu::Buffer;

/// Most tokens for a picture with Gemma, unless it is to look closely. That is what
/// the model was made to use by default.
const USUAL: usize = 280;

/// Stands for part of a picture or sound in a list of tokens. The rest of the
/// number tells them apart.
pub const PICTURE: u32 = 1 << 31;

pub fn is_picture(token: u32) -> bool {
    token >= PICTURE
}

/// Kinds of picture models, by the name in the file.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Qwen 3-VL and 3.5
    Qwen,
    /// Gemma 4, the small ones
    Gemma,
    /// Gemma 4 12B: patches go in nearly as they are.
    Flat,
    /// LFM3: in half of the layers, patches only see those right next to them.
    Lfm,
    /// Gemma 3: every picture is brought to the same square.
    Square,
}

fn kind(g: &Gguf) -> Result<Kind> {
    let name = g.text("clip.vision.projector_type");
    match name.or(g.text("clip.projector_type")) {
        Some("qwen3vl_merger") => Ok(Kind::Qwen),
        Some("gemma4v") => Ok(Kind::Gemma),
        Some("gemma4uv") => Ok(Kind::Flat),
        Some("lfm3vl") => Ok(Kind::Lfm),
        Some("gemma3") => Ok(Kind::Square),
        n => bail!(
            "its way of looking at pictures (\"{}\") isn't supported yet",
            n.unwrap_or("none")
        ),
    }
}

/// Whether the engine can use this file for pictures.
pub fn supported(path: &Path) -> bool {
    Gguf::open(path).is_ok_and(|g| kind(&g).is_ok())
}

/// A picture or a sound in a conversation.
pub struct Placed {
    /// The position of its first token.
    pub at: usize,
    /// Tokens across and down.
    pub grid: [usize; 2],
    /// Its parts see each other, whatever their order.
    pub open: bool,
    /// For each token its vector, and what to add to the first layers. Empty if
    /// the model has already read it.
    pub vectors: Arc<Vec<f32>>,
}

impl Placed {
    pub fn count(&self) -> usize {
        self.grid[0] * self.grid[1]
    }
    /// All that belongs to the token at `pos`.
    pub fn vector(&self, pos: usize, width: usize) -> Option<&[f32]> {
        let i = pos.checked_sub(self.at).filter(|i| *i < self.count())?;
        let each = self.vectors.len() / self.count();
        self.vectors[i * each..]
            .get(..each)
            .filter(|v| v.len() >= width)
    }
    /// Whether any of `count` tokens from `pos` on is part of it.
    pub fn meets(&self, pos: usize, count: usize) -> bool {
        pos < self.at + self.count() && self.at < pos + count
    }
}

/// A picture at its final size.
pub struct Ready {
    pixels: Vec<u8>,
    /// Pixels across and down.
    size: [usize; 2],
    pub grid: [usize; 2],
    /// Its first token.
    code: u32,
}

impl Ready {
    pub fn tokens(&self) -> impl Iterator<Item = u32> {
        let code = self.code;
        (0..(self.grid[0] * self.grid[1]) as u32).map(move |i| PICTURE | code.wrapping_add(i))
    }
}

/// How a language model marks a picture or a sound in its text.
pub struct Marks {
    /// What the chat template writes for it.
    pub marker: &'static str,
    /// What goes before and after its tokens instead.
    pub around: [&'static [&'static str]; 2],
}

/// One layer. All patches store their keys and values first, because all of them
/// see each other.
struct Block {
    fetches: Vec<Fetch>,
    fill: Vec<Op>,
    rest: Vec<Op>,
}

/// Joins patches and turns them into vectors for the language model.
struct Top {
    /// The layer it comes after.
    after: usize,
    fetches: Vec<Fetch>,
    ops: Vec<Op>,
}

/// What runs on the graphics card.
struct Card {
    blocks: Vec<Block>,
    tops: Vec<Top>,
    /// All patches, all queries, and where the patches are.
    all: Buffer,
    queries: Buffer,
    places: Buffer,
    x: Buffer,
    /// Also holds what a layer without attention needs later.
    q2: Buffer,
    group: Buffer,
    h: Buffer,
    result: Buffer,
    /// Patches there is room for, and how many are done at once.
    slots: usize,
    tile: usize,
    /// Values in all heads of a patch together, with padding.
    inside: usize,
}

pub struct Vision {
    kind: Kind,
    /// Pixels in a patch, and patches that become one token, along each side.
    patch: usize,
    merge: usize,
    /// Fewest and most tokens for a picture.
    limits: [usize; 2],
    mean: Vec<f32>,
    std: Vec<f32>,
    width: usize,
    /// Width of the vectors, and how many there are for each token.
    pub out: usize,
    pub deep: usize,
    pub open: bool,
    /// Turns a patch into a vector, with a bias or nothing.
    embed: Vec<f32>,
    bias: Vec<f32>,
    /// Vectors for places.
    table: Vec<f32>,
    /// Weights and biases of the norms around those (12B only).
    norms: Vec<[Vec<f32>; 2]>,
    /// Brings all channels to the same level, for the larger ones of Gemma: what
    /// to take away, and what to multiply by then.
    level: Option<[Vec<f32>; 2]>,
    /// The last step for Gemma, and for Gemma 3 the norm right before it.
    project: Vec<f32>,
    soft: Vec<f32>,
    eps: f32,
    card: Option<Card>,
}

/// Divides by the root of the mean square.
fn even_out(x: &mut [f32], eps: f32) {
    let k = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= k);
}

pub fn layer_norm(x: &mut [f32], [w, b]: &[Vec<f32>; 2], eps: f32) {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    x.iter_mut().for_each(|v| *v -= mean);
    even_out(x, eps);
    for ((v, w), b) in x.iter_mut().zip(w).zip(b) {
        *v = *v * w + b;
    }
}

/// A matrix product with a bias or nothing.
fn product(w: &[f32], bias: &[f32], x: &[f32]) -> Vec<f32> {
    let mut y: Vec<f32> = w.chunks_exact(x.len()).map(|w| dot(w, x)).collect();
    y.iter_mut().zip(bias).for_each(|(y, b)| *y += b);
    y
}

/// One linear step on the card: `from` must be in the order products read. `part`
/// picks a third of the rows, for tensors that hold q, k and v.
pub fn line(
    b: &mut Builder,
    ops: &mut Vec<Op>,
    name: &str,
    size: [usize; 2],
    buffers: [&Buffer; 2],
    part: Option<usize>,
) -> Result<()> {
    padded_line(b, ops, name, size, buffers, part, None)
}

/// The same with zeros added to the matrix, which has `cols` and `rows` before.
fn padded_line(
    b: &mut Builder,
    ops: &mut Vec<Op>,
    name: &str,
    [cols, rows]: [usize; 2],
    [from, to]: [&Buffer; 2],
    part: Option<usize>,
    pad: Option<Pad>,
) -> Result<()> {
    let limit = |end: &str| -> Result<Option<u32>> {
        match b.g.tensors.get(&format!("{name}.{end}")) {
            Some(t) => Ok(b.g.floats(t)?.first().map(|v| v.to_bits())),
            None => Ok(None),
        }
    };
    let ends = |side: &str| -> Result<Option<[u32; 2]>> {
        let (low, high) = (
            limit(&format!("{side}_min"))?,
            limit(&format!("{side}_max"))?,
        );
        Ok(low.zip(high).map(|(a, b)| [a, b]))
    };
    let (before, after) = (ends("input")?, ends("output")?);
    let weight = format!("{name}.weight");
    let w = match part {
        None => b.weight_padded(&weight, [cols, rows], |_| true, pad)?,
        Some(p) => b.weight_padded(&weight, [cols, rows * 3], |r| r / rows == p, pad)?,
    };
    let bias = format!("{name}.bias");
    let has_bias = b.g.tensors.contains_key(&bias);
    let few = rows;
    let [cols, rows] = pad.map_or([cols, rows], |p| [p.cols(cols), p.rows(rows)]);
    if let Some(ends) = before {
        ops.push(b.each(Shader::Clamp, &[from], cols, ends));
    }
    ops.push(b.shrink(from, cols));
    ops.push(b.matmul(&w, from, to));
    if has_bias {
        let all = b.g.floats(b.g.tensor(&bias)?)?;
        let start = part.unwrap_or(0) * few;
        let own = all.get(start..start + few).context("a bias is too short")?;
        let own = pad.map_or(own.to_vec(), |p| p.list(own));
        let w = b.gpu.upload_floats(&own);
        ops.push(b.each(Shader::Bias, &[to, &w], rows, [0, 0]));
    }
    if let Some(ends) = after {
        ops.push(b.each(Shader::Clamp, &[to], rows, ends));
    }
    Ok(())
}

impl Vision {
    pub fn load(gpu: &mut Gpu, path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        let bytes = path.metadata()?.len();
        if let Some(free) = super::gpu::free_ram() {
            ensure!(
                bytes + (1 << 30) <= free,
                "looking at pictures needs {:.1} GB of normal memory, and only {:.1} GB is free",
                bytes as f64 / 1e9,
                free as f64 / 1e9
            );
        }
        let memory = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let invalid = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = Self::build(gpu, &g);
        let invalid = pollster::block_on(invalid.pop());
        ensure!(
            pollster::block_on(memory.pop()).is_none(),
            "the graphics card has no memory left to look at pictures. Close other models or pick a smaller context"
        );
        if let Some(e) = invalid {
            return Err(anyhow!("the graphics card refused the picture model: {e}"));
        }
        out
    }

    fn build(gpu: &mut Gpu, g: &Gguf) -> Result<Self> {
        let kind = kind(g)?;
        g.read_ahead(&["v.", "mm."]);
        let int = |k: &str| g.int(&format!("clip.vision.{k}"));
        let need = |k: &str| int(k).with_context(|| format!("the picture model is missing {k}"));
        let three = |k: &str, usual: f32| -> Vec<f32> {
            let list = g.list(&format!("clip.vision.{k}")).unwrap_or(&[]);
            let mut out: Vec<f32> = list
                .iter()
                .filter_map(|v| match v {
                    Meta::Float(v) => Some(*v as f32),
                    Meta::Int(v) => Some(*v as f32),
                    _ => None,
                })
                .collect();
            out.resize(3, usual);
            out
        };
        let floats = |n: &str| g.floats(g.tensor(n)?);
        let (width, mut patch) = (need("embedding_length")?, need("patch_size")?);
        let mut merge = match kind {
            Kind::Qwen | Kind::Lfm => int("spatial_merge_size").unwrap_or(2),
            Kind::Square => int("projector.scale_factor").unwrap_or(4),
            _ => int("projector.scale_factor").unwrap_or(3),
        };
        if kind == Kind::Flat {
            (patch, merge) = (patch * merge, 1);
        }
        ensure!(
            (1..=8).contains(&merge) && (4..=256).contains(&patch) && (32..=8192).contains(&width),
            "the picture model has an unusual shape"
        );
        let area = (patch * merge).pow(2);
        let mut limits = match kind {
            Kind::Qwen => [8, 46 * 46],
            Kind::Lfm => [64, 2048],
            Kind::Square => [(need("image_size")? / (patch * merge)).pow(2); 2],
            _ => [70, 1120],
        };
        if let Some(n) = int("image_max_pixels") {
            limits[1] = limits[1].min((n / area).max(1));
        }
        limits[0] = int("image_min_pixels").map_or(limits[0], |n| n / area);
        // Qwen 3-VL misjudges where things are in small pictures, so those grow.
        if g.tensors.keys().any(|n| n.starts_with("v.deepstack.")) {
            limits[0] = limits[0].max(1024);
        }
        limits[0] = limits[0].min(limits[1]);

        let mut embed = floats("v.patch_embd.weight")?;
        // Made for pairs of video frames. A picture counts as both.
        if let Ok(second) = floats("v.patch_embd.weight.1") {
            embed.iter_mut().zip(second).for_each(|(a, b)| *a += b);
        }
        ensure!(
            embed.len() == patch * patch * 3 * width,
            "the picture model has an unusual shape"
        );
        let maybe = |n: &str| match g.tensors.contains_key(n) {
            true => floats(n),
            false => Ok(vec![]),
        };
        let norms = match kind {
            Kind::Flat => (1..4)
                .map(|i| {
                    let part = |p: &str| floats(&format!("v.patch_norm.{i}.{p}"));
                    Ok([part("weight")?, part("bias")?])
                })
                .collect::<Result<_>>()?,
            Kind::Lfm => vec![[floats("v.embedding_norm.weight")?, vec![]]],
            // This one comes after all layers.
            Kind::Square => vec![[floats("v.post_ln.weight")?, floats("v.post_ln.bias")?]],
            _ => vec![],
        };
        let mut v = Self {
            kind,
            patch,
            merge,
            limits,
            mean: three("image_mean", 0.0),
            std: three("image_std", 1.0),
            width,
            out: need("projection_dim")?,
            deep: 0,
            open: false,
            embed,
            bias: maybe("v.patch_embd.bias")?,
            table: match kind {
                Kind::Lfm => vec![],
                _ => floats("v.position_embd.weight")?,
            },
            norms,
            level: match g.tensors.contains_key("v.std_bias") {
                true => Some([floats("v.std_bias")?, floats("v.std_scale")?]),
                false => None,
            },
            project: match kind {
                Kind::Qwen | Kind::Lfm => vec![],
                // Its rows and columns are the other way around in the file.
                Kind::Square => {
                    let w = floats("mm.input_projection.weight")?;
                    let out = w.len() / width;
                    (0..w.len())
                        .map(|i| w[i % width * out + i / width])
                        .collect()
                }
                _ => floats("mm.input_projection.weight")?,
            },
            soft: maybe("mm.soft_emb_norm.weight")?,
            eps: g
                .float("clip.vision.attention.layer_norm_epsilon")
                .unwrap_or(1e-6),
            card: None,
        };
        if !v.project.is_empty() {
            v.out = v.project.len() / width;
            v.open = kind != Kind::Gemma || !matches!(v.out, 1536 | 2560);
        }
        if kind != Kind::Flat {
            v.card = Some(v.set_up(gpu, g)?);
            v.deep = v
                .card
                .as_ref()
                .map_or(0, |c| c.tops.len().saturating_sub(1));
        }
        gpu.sent()?;
        Ok(v)
    }

    /// Prepares everything that runs on the card. The weights stay in normal
    /// memory and visit the card a layer at a time.
    fn set_up(&self, gpu: &mut Gpu, g: &Gguf) -> Result<Card> {
        let int = |k: &str| {
            g.int(&format!("clip.vision.{k}"))
                .with_context(|| format!("the picture model is missing {k}"))
        };
        let (count, heads) = (int("block_count")?, int("attention.head_count")?.max(1));
        let (width, inner, eps) = (self.width, int("feed_forward_length")?, self.eps);
        let is_qwen = self.kind == Kind::Qwen;
        let (is_gemma, is_lfm) = (self.kind == Kind::Gemma, self.kind == Kind::Lfm);
        let is_square = self.kind == Kind::Square;
        // The older design: other norms, and no gates.
        let plain = is_qwen || is_square;
        // Several heads can share keys and values.
        let kv_heads = int("attention.head_count_kv").unwrap_or(heads).max(1);
        // The shaders want round numbers, so other sizes get zeros. Each quarter of
        // a head turns in its own way, so each gets its own zeros.
        let short = width / heads;
        let head = match !is_gemma && short.is_multiple_of(32) {
            true => short,
            false => short.next_power_of_two().max(64),
        };
        let inside = heads * head;
        let thin = inner;
        let inner = inner.next_multiple_of(32);
        let joined = match is_square {
            true => width,
            false => width * self.merge * self.merge,
        };
        ensure!(
            (1..=128).contains(&count)
                && heads * short == width
                && heads % kv_heads == 0
                && (is_lfm || kv_heads == heads)
                && short % 4 == 0
                && width % 32 == 0
                && head % 32 == 0
                && inner % 32 == 0
                && inner <= 1 << 15
                && (is_gemma || is_square || self.merge == 2),
            "the picture model has an unusual shape"
        );
        let slots = (self.limits[1] * self.merge * self.merge).next_multiple_of(32);

        // Without room for scores there can be more at once.
        let (at_once, tile) = match gpu.attends(head / 4) {
            true => (1, 8 * CHUNK),
            false => (CHUNK, CHUNK),
        };
        let floats = |n: usize| gpu.buffer(tile * n * 4);
        let widest = inner.max(joined).max(self.out).max(inside);
        let [x, h2] = std::array::from_fn(|_| floats(width));
        let [q, q2, k, v, out] = std::array::from_fn(|_| floats(inside));
        let [h, up, gate, gated] = std::array::from_fn(|_| floats(widest));
        let group = floats(joined);
        let scores = gpu.buffer(at_once * heads * slots * 4);
        let caches = [(); 2].map(|_| gpu.buffer(inside * slots * 2));
        let (all, queries) = (
            gpu.buffer(slots * width * 4),
            gpu.buffer(slots * inside * 4),
        );
        let places = gpu.buffer(slots * 16);
        let ones = gpu.upload_floats(&vec![1.0; tile * widest]);
        let unused = gpu.buffer(16);
        // Zeros make the mean square of a head smaller. This makes up for it.
        let share = short as f32 / head as f32;
        let spread = |values: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0; head];
            for (to, from) in out.chunks_mut(head / 4).zip(values.chunks(short / 4)) {
                to.iter_mut()
                    .zip(from)
                    .for_each(|(t, f)| *t = f * share.sqrt());
            }
            out
        };
        let even = gpu.upload_floats(&spread(&vec![1.0; short]));
        let (across, down, up_pad, down_pad) = {
            let quarters = [short / 4, head / 4];
            let pad = |cols, rows| Some(Pad { cols, rows });
            (
                pad([1, 1], quarters).filter(|_| head != short),
                pad(quarters, [1, 1]).filter(|_| head != short),
                pad([1, 1], [thin, inner]).filter(|_| inner != thin),
                pad([thin, inner], [1, 1]).filter(|_| inner != thin),
            )
        };

        // Half of the pairs turn with the row, the others with the column.
        let base: f32 = match self.kind {
            Kind::Qwen => 10_000.0,
            Kind::Lfm => 1_000_000.0,
            _ => 100.0,
        };
        let quarter = head / 4;
        let rates = (0..short / 4).map(|i| base.powf(-(i as f32) / (short / 4) as f32));
        let mut rates: Vec<f32> = rates.collect();
        rates.resize(quarter, 0.0);
        let none = vec![0.0; quarter];
        let (first, second) = ([&rates[..], &none].concat(), [&none[..], &rates].concat());
        let tables = match is_gemma {
            false => [first, second, vec![0.0; 2 * quarter]],
            true => [second, first, vec![0.0; 2 * quarter]],
        };
        let turns = gpu.upload_floats(&tables.concat());
        let rotate = match self.kind {
            Kind::Gemma => Rotate::Quarters,
            Kind::Square => Rotate::None,
            _ => Rotate::Halves,
        };
        // For layers that only look at what is next to a patch.
        let row = if is_lfm { width } else { 4 };
        let (thirds, crossed) = (gpu.buffer(tile * 3 * row * 4), gpu.buffer(slots * row * 4));

        let small = (
            gpu.buffer(tile * widest),
            gpu.buffer(tile * widest / 32 * 8),
        );
        let mut b = Builder {
            aside: true,
            places: vec![],
            fetches: vec![],
            hosts: HashMap::new(),
            work: Work::default(),
            gpu,
            g,
            small,
            fine: false,
        };
        let (n4, heads4, slots4) = ((head / 4) as u32, heads as u32, slots as u32);
        let half = (quarter / 2) as u32;
        let share4 = (heads / kv_heads) as u32;
        let head_plan = |heads: usize| {
            let heads4 = heads as u32;
            plan(move |t, At { pos, .. }| {
                (
                    [
                        n4,
                        heads4,
                        pos as u32,
                        slots4,
                        (eps * share).to_bits(),
                        half,
                        0,
                        0,
                    ],
                    [t as u32, heads4, 1],
                )
            })
        };
        let scale: f32 = match is_gemma {
            true => 1.0,
            false => 1.0 / (short as f32).sqrt(),
        };
        let look = move |At { pos, end }: At| {
            let end = end.unwrap_or(pos) as u32;
            let window = ALL | AHEAD;
            [
                n4,
                heads4,
                pos as u32,
                slots4,
                end,
                share4,
                scale.to_bits(),
                window,
            ]
        };
        let norm =
            |b: &mut Builder, name: &str, spread: bool, [from, to]: [&Buffer; 2], n: usize| {
                let w = b.vector(&format!("{name}.weight"), n)?;
                if !plain {
                    return Ok(b.norm(spread, [from, &w, to], n, eps));
                }
                let bias = b.vector(&format!("{name}.bias"), n)?;
                let n4 = (n / 4) as u32;
                anyhow::Ok(b.op(
                    Shader::LayerNorm { spread },
                    &[from, &w, &bias, to],
                    plan(move |t, _| ([n4, eps.to_bits(), 0, 0, 0, 0, 0, 0], [t as u32, 1, 1])),
                ))
            };
        let act = Shader::Gate { gelu: !is_lfm };

        let mut blocks = vec![];
        for i in 0..count {
            let name = |n: &str| format!("v.blk.{i}.{n}");
            b.places.iter_mut().for_each(|(_, used)| *used = false);
            let mut fill = vec![norm(&mut b, &name("ln1"), true, [&x, &h], width)?];
            let square = [width, width];
            let near = is_lfm && g.tensors.contains_key(&name("conv2d_in_proj.weight"));
            if near {
                let size = [width, 3 * width];
                line(
                    &mut b,
                    &mut fill,
                    &name("conv2d_in_proj"),
                    size,
                    [&h, &thirds],
                    None,
                )?;
                let row4 = (width / 4) as u32;
                fill.push(b.op(
                    Shader::Cross,
                    &[&thirds, &crossed, &q2],
                    plan(move |t, At { pos, .. }| {
                        let all = row4 * t as u32;
                        (
                            [all, row4, pos as u32, 0, 0, 0, 0, 0],
                            [all.div_ceil(64), 1, 1],
                        )
                    }),
                ));
            }
            let parts = [("q", &q), ("k", &k), ("v", &v)];
            for (p, (part, to)) in parts.into_iter().enumerate().filter(|_| !near) {
                let (tensor, part) = match is_qwen {
                    true => (name("attn_qkv"), Some(p)),
                    false => (name(&format!("attn_{part}")), None),
                };
                let size = match p {
                    0 => square,
                    _ => [width, kv_heads * short],
                };
                padded_line(&mut b, &mut fill, &tensor, size, [&h, to], part, across)?;
            }
            let parts = [("q", &q, &q2, heads), ("k", &k, &caches[0], kv_heads)];
            for (part, from, to, heads) in parts.into_iter().filter(|_| !near) {
                let w = match plain {
                    true => unused.clone(),
                    false => {
                        let name = name(&format!("attn_{part}_norm.weight"));
                        let w = g.floats(g.tensor(&name)?)?;
                        ensure!(w.len() == short, "{name} has the wrong size");
                        b.gpu.upload_floats(&spread(&w))
                    }
                };
                let shader = Shader::Heads {
                    rotate,
                    norm: !plain,
                    cache: part == "k",
                    grid: !is_square,
                };
                // The last buffer is only for a grid.
                let used = if is_square { 4 } else { 5 };
                let buffers = &[from, &turns, &w, to, &places][..used];
                fill.push(b.op(shader, buffers, head_plan(heads)));
            }
            let shader = Shader::Heads {
                rotate: Rotate::None,
                norm: is_gemma,
                cache: true,
                grid: false,
            };
            if !near {
                let buffers = [&v, &turns, &even, &caches[1]];
                fill.push(b.op(shader, &buffers, head_plan(kv_heads)));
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
            let mut rest = match near {
                false => b.attend(parts, move |_, at| look(at)),
                true => {
                    let w = g.floats(g.tensor(&name("conv2d_spatial.weight"))?)?;
                    ensure!(w.len() == 9 * width, "a layer has an unusual shape");
                    // All channels of the first place, then those of the next.
                    let w: Vec<f32> = (0..9 * width)
                        .map(|i| w[i % width * 9 + i / width])
                        .collect();
                    let w = b.gpu.upload_floats(&w);
                    let row4 = (width / 4) as u32;
                    vec![b.op(
                        Shader::Near,
                        &[&crossed, &w, &q2, &places, &out],
                        plan(move |t, At { pos, end }| {
                            let all = row4 * t as u32;
                            let end = end.unwrap_or(pos) as u32;
                            (
                                [all, row4, pos as u32, end, 0, 0, 0, 0],
                                [all.div_ceil(64), 1, 1],
                            )
                        }),
                    )]
                }
            };
            let last = if near { "conv2d_out_proj" } else { "attn_out" };
            padded_line(
                &mut b,
                &mut rest,
                &name(last),
                square,
                [&out, &h],
                None,
                down,
            )?;
            let settle = |b: &mut Builder, rest: &mut Vec<Op>, after: &str| {
                let mut from = &h;
                if is_gemma {
                    rest.push(norm(b, &name(after), false, [&h, &h2], width)?);
                    from = &h2;
                }
                rest.push(b.add(&x, from, width, 1.0));
                anyhow::Ok(())
            };
            settle(&mut b, &mut rest, "attn_post_norm")?;

            rest.push(norm(&mut b, &name("ln2"), true, [&x, &h], width)?);
            // Older files have the names of these two the wrong way around.
            let first = g.tensors.get(&name("ffn_down.weight"));
            let turned = plain && thin != width && first.is_some_and(|t| t.cols() == width);
            let [up_name, down_name] = match turned {
                true => ["ffn_down", "ffn_up"],
                false => ["ffn_up", "ffn_down"],
            };
            padded_line(
                &mut b,
                &mut rest,
                &name(up_name),
                [width, thin],
                [&h, &up],
                None,
                up_pad,
            )?;
            if plain {
                rest.push(b.each(act, &[&up, &ones, &gated], inner, [0, 0]));
            } else {
                padded_line(
                    &mut b,
                    &mut rest,
                    &name("ffn_gate"),
                    [width, thin],
                    [&h, &gate],
                    None,
                    up_pad,
                )?;
                rest.push(b.each(act, &[&gate, &up, &gated], inner, [0, 0]));
            }
            padded_line(
                &mut b,
                &mut rest,
                &name(down_name),
                [thin, width],
                [&gated, &h],
                None,
                down_pad,
            )?;
            settle(&mut b, &mut rest, "ffn_post_norm")?;
            blocks.push(Block {
                fetches: std::mem::take(&mut b.fetches),
                fill,
                rest,
            });
            b.hosts.clear();
        }

        let mut tops = vec![];
        if !is_gemma && !is_square {
            let deep = (0..count).filter(|i| {
                let name = format!("v.deepstack.{i}.fc1.weight");
                g.tensors.contains_key(&name)
            });
            for after in deep.map(Some).chain([None]) {
                b.places.iter_mut().for_each(|(_, used)| *used = false);
                let (mut ops, names) = match after {
                    Some(i) => {
                        let name = |n: &str| format!("v.deepstack.{i}.{n}");
                        let first = norm(&mut b, &name("norm"), true, [&group, &h], joined)?;
                        (vec![first], [name("fc1"), name("fc2")])
                    }
                    None => {
                        // Each patch on its own, and then side by side.
                        let (name, eps) = match is_lfm {
                            true => ("mm.input_norm", 1e-6f32),
                            false => ("v.post_ln", eps),
                        };
                        let w = b.vector(&format!("{name}.weight"), width)?;
                        let bias = b.vector(&format!("{name}.bias"), width)?;
                        let (n4, each) = ((width / 4) as u32, joined / width);
                        let first = b.op(
                            Shader::LayerNorm { spread: false },
                            &[&group, &w, &bias, &up],
                            plan(move |t, _| {
                                let all = (t * each) as u32;
                                ([n4, eps.to_bits(), 0, 0, 0, 0, 0, 0], [all, 1, 1])
                            }),
                        );
                        let side = b.each(Shader::Spread, &[&up, &h], joined, [0, 0]);
                        (vec![first, side], ["mm.0".into(), "mm.2".into()])
                    }
                };
                line(
                    &mut b,
                    &mut ops,
                    &names[0],
                    [joined, joined],
                    [&h, &up],
                    None,
                )?;
                let act = Shader::Gate { gelu: true };
                ops.push(b.each(act, &[&up, &ones, &gated], joined, [0, 0]));
                line(
                    &mut b,
                    &mut ops,
                    &names[1],
                    [joined, self.out],
                    [&gated, &h],
                    None,
                )?;
                tops.push(Top {
                    after: after.unwrap_or(count - 1),
                    fetches: std::mem::take(&mut b.fetches),
                    ops,
                });
                b.hosts.clear();
            }
        }
        let result = match tops.is_empty() {
            false => self.limits[1] * self.out * tops.len(),
            true => slots * width,
        };
        Ok(Card {
            result: gpu.buffer(result * 4),
            blocks,
            tops,
            all,
            queries,
            places,
            x,
            q2,
            group,
            h,
            slots,
            tile,
            inside,
        })
    }

    pub fn marks(&self) -> Marks {
        match self.kind {
            Kind::Qwen => Marks {
                marker: "<|image_pad|>",
                around: [&[], &[]],
            },
            Kind::Lfm => Marks {
                marker: "<|image|>",
                around: [&[], &[]],
            },
            Kind::Gemma | Kind::Flat => Marks {
                marker: "<|image|>",
                around: [&["<|image>"], &["<image|>"]],
            },
            Kind::Square => Marks {
                marker: "<start_of_image>",
                around: [&["\n\n", "<start_of_image>"], &["<end_of_image>", "\n\n"]],
            },
        }
    }

    /// Opens a picture file and brings it to the size the model wants. `sharp` keeps
    /// more of a large one, with Gemma.
    pub fn prepare(&self, file: &[u8], sharp: bool) -> Result<Ready> {
        use image::{ImageDecoder, ImageReader};
        let open = || -> Result<image::RgbImage> {
            let mut reader = ImageReader::new(Cursor::new(file)).with_guessed_format()?;
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(1 << 15);
            limits.max_image_height = Some(1 << 15);
            reader.limits(limits);
            let mut decoder = reader.into_decoder()?;
            // Phones often store photos lying on their side.
            let turned = decoder.orientation()?;
            let mut picture = image::DynamicImage::from_decoder(decoder)?;
            picture.apply_orientation(turned);
            Ok(picture.into_rgb8())
        };
        let picture = open().map_err(|e| {
            anyhow!("a picture can't be read ({e}). PNG, JPEG, WebP, GIF and BMP work")
        })?;
        let from = [picture.width() as usize, picture.height() as usize];
        ensure!(from[0] > 0 && from[1] > 0, "a picture is empty");
        let unit = self.patch * self.merge;
        let mut limits = self.limits;
        let less = matches!(self.kind, Kind::Gemma | Kind::Flat) && !sharp;
        if less {
            limits[1] = limits[1].min(USUAL).max(limits[0]);
        }
        let pixels = limits.map(|n| n * unit * unit);
        let size = match self.kind {
            Kind::Qwen | Kind::Lfm => qwen_size(from, unit, pixels),
            Kind::Square => [(pixels[1] as f64).sqrt() as usize; 2],
            _ => gemma_size(from, unit, pixels),
        };
        let grid = size.map(|n| n / unit);
        ensure!(
            grid[0] * grid[1] <= limits[1],
            "a picture is too long and thin"
        );
        use sha2::{Digest, Sha256};
        let hash = Sha256::digest(file);
        // The same picture in another size is another picture.
        let hash = &hash[if less { 4 } else { 0 }..];
        Ok(Ready {
            pixels: resize(picture.into_raw(), from, size, self.kind != Kind::Square),
            size,
            grid,
            code: u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]),
        })
    }

    /// Where each patch is, in the order the model wants: row and column.
    fn order(&self, size: [usize; 2]) -> Vec<[usize; 2]> {
        let [across, down] = size.map(|n| n / self.patch);
        let m = if self.kind == Kind::Qwen {
            self.merge
        } else {
            1
        };
        let mut out = vec![];
        for y in (0..down).step_by(m) {
            for x in (0..across).step_by(m) {
                out.extend((0..m * m).map(|i| [y + i / m, x + i % m]));
            }
        }
        out
    }

    /// The first vectors: what is in each patch, and where it is.
    fn embed(&self, r: &Ready, order: &[[usize; 2]]) -> Result<Vec<f32>> {
        let (p, w) = (self.patch, self.width);
        let [across, down] = r.size.map(|n| n / p);
        let places = self.table.len() / w;
        // Gemma has a table for columns and one for rows, Qwen one for a square.
        let half = places / 2;
        let side = (places as f64).sqrt() as usize;
        ensure!(
            match self.kind {
                Kind::Qwen | Kind::Square => side > 0 && side * side == places,
                Kind::Lfm => true,
                _ => across.max(down) <= half,
            },
            "a picture is too large for this model"
        );
        let row = |i: usize| &self.table[i * w..][..w];
        // Between which two rows of the table a patch is, and how far along.
        let between = |i: usize, n: usize| {
            let at = match n {
                1 => 0.0,
                n => i as f32 * (side - 1) as f32 / (n - 1) as f32,
            };
            let low = (at as usize).min(side - 1);
            (low, (low + 1).min(side - 1), at - low as f32)
        };
        let mut out = vec![0.0; order.len() * w];
        out.par_chunks_mut(w).zip(order).for_each(|(out, &[y, x])| {
            let mut patch = vec![0.0; p * p * 3];
            for (i, v) in patch.iter_mut().enumerate() {
                let (c, dy, dx) = (i / (p * p), i / p % p, i % p);
                let at = ((y * p + dy) * r.size[0] + x * p + dx) * 3 + c;
                *v = (f32::from(r.pixels[at]) / 255.0 - self.mean[c]) / self.std[c];
                if self.kind == Kind::Gemma {
                    *v = *v * 2.0 - 1.0;
                }
            }
            if let Some(n) = self.norms.first().filter(|_| self.kind == Kind::Flat) {
                layer_norm(&mut patch, n, 1e-5);
            }
            out.copy_from_slice(&product(&self.embed, &self.bias, &patch));
            if let Some(n) = self.norms.get(1) {
                layer_norm(out, n, 1e-5);
            }
            if self.kind == Kind::Lfm {
                even_out(out, self.eps);
                let w = self.norms.iter().flat_map(|[w, _]| w);
                out.iter_mut().zip(w).for_each(|(o, w)| *o *= w);
            } else if matches!(self.kind, Kind::Qwen | Kind::Square) {
                let ((x0, x1, fx), (y0, y1, fy)) = (between(x, across), between(y, down));
                for (y, x, k) in [
                    (y0, x0, (1.0 - fy) * (1.0 - fx)),
                    (y0, x1, (1.0 - fy) * fx),
                    (y1, x0, fy * (1.0 - fx)),
                    (y1, x1, fy * fx),
                ] {
                    let add = row(y * side + x);
                    out.iter_mut().zip(add).for_each(|(o, v)| *o += v * k);
                }
            } else {
                for add in [row(x), row(half + y)] {
                    out.iter_mut().zip(add).for_each(|(o, v)| *o += v);
                }
            }
            if let Some(n) = self.norms.get(2) {
                layer_norm(out, n, 1e-5);
            }
        });
        Ok(out)
    }

    /// Looks at a picture. Returns the vectors of all its tokens, each followed by
    /// what to add to the first layers.
    pub fn look(&self, gpu: &Gpu, r: &Ready) -> Result<Vec<f32>> {
        let order = self.order(r.size);
        let mut x = self.embed(r, &order)?;
        let Some(c) = &self.card else {
            return Ok(self.project(x));
        };
        let n = order.len();
        ensure!(n <= c.slots, "a picture is too large for this model");
        gpu.queue.write_buffer(&c.all, 0, bytemuck::cast_slice(&x));
        let places: Vec<[f32; 4]> = order
            .iter()
            // How many are side by side is only for layers that look at neighbours.
            .map(|p| {
                [
                    p[0] as f32,
                    p[1] as f32,
                    (r.size[0] / self.patch) as f32,
                    0.0,
                ]
            })
            .collect();
        gpu.queue
            .write_buffer(&c.places, 0, bytemuck::cast_slice(&places));
        let row = (self.width * 4) as u64;
        // Queries are longer than patches when heads are padded.
        let asked = |bytes: u64| bytes / self.width as u64 * c.inside as u64;
        let tiles: Vec<_> = (0..n)
            .step_by(c.tile)
            .map(|at| {
                let real = c.tile.min(n - at);
                let sizes = [real.next_multiple_of(WIDE), real];
                let here = At {
                    pos: at,
                    end: Some(n),
                };
                (at as u64 * row, real as u64 * row, sizes, here)
            })
            .collect();
        let fetch = |enc: &mut wgpu::CommandEncoder, fetches: &[Fetch]| {
            for (held, place) in fetches {
                enc.copy_buffer_to_buffer(held, 0, place, 0, held.size());
            }
        };
        let (tokens, each) = (n / (self.merge * self.merge), (self.out * 4) as u64);
        let mut tops = c.tops.iter().enumerate().peekable();
        for (i, block) in c.blocks.iter().enumerate() {
            // Windows resets a card that is busy for two seconds, so a layer goes
            // over in parts.
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            fetch(&mut enc, &block.fetches);
            for (at, bytes, sizes, here) in &tiles {
                enc.copy_buffer_to_buffer(&c.all, *at, &c.x, 0, *bytes);
                run_ops(&mut enc, block.fill.iter(), *sizes, *here);
                enc.copy_buffer_to_buffer(&c.q2, 0, &c.queries, asked(*at), asked(*bytes));
            }
            gpu.queue.submit([enc.finish()]);
            for tiles in tiles.chunks(32 * CHUNK / c.tile) {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                for (at, bytes, sizes, here) in tiles {
                    enc.copy_buffer_to_buffer(&c.all, *at, &c.x, 0, *bytes);
                    enc.copy_buffer_to_buffer(&c.queries, asked(*at), &c.q2, 0, asked(*bytes));
                    run_ops(&mut enc, block.rest.iter(), *sizes, *here);
                    enc.copy_buffer_to_buffer(&c.x, 0, &c.all, *at, *bytes);
                }
                gpu.queue.submit([enc.finish()]);
            }
            while let Some((k, top)) = tops.next_if(|(_, t)| t.after == i) {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                fetch(&mut enc, &top.fetches);
                let joined = row * (self.merge * self.merge) as u64;
                for at in (0..tokens).step_by(c.tile) {
                    let real = c.tile.min(tokens - at);
                    let bytes = real as u64 * joined;
                    if self.kind == Kind::Lfm {
                        // Its patches are in rows. Two by two go together.
                        let pair = 2 * row;
                        for i in 0..real {
                            let across = r.grid[0];
                            let (y, x) = ((at + i) / across, (at + i) % across);
                            for down in 0..2 {
                                let from = ((2 * y + down) * across + x) as u64 * pair;
                                let to = (2 * i + down) as u64 * pair;
                                enc.copy_buffer_to_buffer(&c.all, from, &c.group, to, pair);
                            }
                        }
                    } else {
                        let from = at as u64 * joined;
                        enc.copy_buffer_to_buffer(&c.all, from, &c.group, 0, bytes);
                    }
                    let sizes = [real.next_multiple_of(WIDE), real];
                    let here = At { pos: 0, end: None };
                    run_ops(&mut enc, top.ops.iter(), sizes, here);
                    let to = (k * tokens + at) as u64 * each;
                    enc.copy_buffer_to_buffer(&c.h, 0, &c.result, to, real as u64 * each);
                }
                gpu.queue.submit([enc.finish()]);
            }
        }
        let (from, bytes) = match self.kind {
            Kind::Qwen | Kind::Lfm => (&c.result, (c.tops.len() * tokens) as u64 * each),
            _ => (&c.all, n as u64 * row),
        };
        let reader = gpu.reader(bytes as usize);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(from, 0, &reader, 0, bytes);
        gpu.queue.submit([enc.finish()]);
        let mut got = gpu.read(&reader)?;
        ensure!(
            got.iter().all(|v| v.is_finite()),
            "the picture came out broken (not a number)"
        );

        if !c.tops.is_empty() {
            // The main vectors come last. Put everything of a token together.
            let parts = c.tops.len();
            let mut out = Vec::with_capacity(got.len());
            for t in 0..tokens {
                for k in [parts - 1].into_iter().chain(0..parts - 1) {
                    out.extend_from_slice(&got[(k * tokens + t) * self.out..][..self.out]);
                }
            }
            return Ok(out);
        }

        // Gemma takes the mean of three by three patches, or of four by four.
        let (w, m, across) = (self.width, self.merge, r.size[0] / self.patch);
        let square = self.kind == Kind::Square;
        if let Some(n) = self.norms.first().filter(|_| square) {
            got.par_chunks_mut(w)
                .for_each(|x| layer_norm(x, n, self.eps));
        }
        let k = if square { 1.0 } else { (w as f32).sqrt() };
        x = vec![0.0; tokens * w];
        for (i, from) in got.chunks_exact(w).enumerate() {
            let to = i / across / m * (across / m) + i % across / m;
            let k = k / (m * m) as f32;
            let to = &mut x[to * w..][..w];
            to.iter_mut().zip(from).for_each(|(t, f)| *t += f * k);
        }
        if let Some([bias, scale]) = &self.level {
            for x in x.chunks_exact_mut(w) {
                for ((x, b), s) in x.iter_mut().zip(bias).zip(scale) {
                    *x = (*x - b) * s;
                }
            }
        }
        Ok(self.project(x))
    }

    /// Gemma's last step.
    fn project(&self, mut x: Vec<f32>) -> Vec<f32> {
        let rows = x.par_chunks_mut(self.width).map(|x| {
            even_out(x, self.eps);
            x.iter_mut().zip(&self.soft).for_each(|(x, w)| *x *= w);
            product(&self.project, &[], x)
        });
        rows.collect::<Vec<_>>().concat()
    }
}

/// Qwen's rule for sizes: multiples of `unit`, with an area between `least` and `most`.
fn qwen_size([w, h]: [usize; 2], unit: usize, [least, most]: [usize; 2]) -> [usize; 2] {
    let (w, h, unit) = (w as f64, h as f64, unit as f64);
    let mut size = [w, h].map(|n| (n / unit).round_ties_even() * unit);
    let area = size[0] * size[1];
    if area > most as f64 {
        let beta = (h * w / most as f64).sqrt();
        size = [w, h].map(|n| (n / beta / unit).floor() * unit);
    } else if area < least as f64 {
        let beta = (least as f64 / (h * w)).sqrt();
        size = [w, h].map(|n| (n * beta / unit).ceil() * unit);
    }
    size.map(|n| n.max(unit) as usize)
}

/// Gemma's, which rounds a little differently.
fn gemma_size([w, h]: [usize; 2], unit: usize, [least, most]: [usize; 2]) -> [usize; 2] {
    let (area, f) = (h as f32 * w as f32, unit as f32);
    let mut size = [w, h].map(|n| ((n as f32 / f).round() * f).max(f));
    if size[0] * size[1] > most as f32 {
        let beta = (area / most as f32).sqrt();
        size = [w, h].map(|n| ((n as f32 / beta / f).floor() * f).max(f));
    } else if size[0] * size[1] < least as f32 {
        let beta = (least as f32 / area).sqrt();
        size = [w, h].map(|n| (n as f32 * beta / f).ceil() * f);
    }
    let mut size = size.map(|n| n as usize);
    if size[0] * size[1] > most {
        let long = usize::from(size[1] >= size[0]);
        size[long] = (most / size[1 - long] / unit * unit).max(unit);
    }
    size
}

/// Bicubic or else bilinear, with whole numbers the way Pillow does it: models were
/// trained on that.
fn resize(pixels: Vec<u8>, from: [usize; 2], to: [usize; 2], cubic: bool) -> Vec<u8> {
    const BITS: u32 = 22;
    let reach = if cubic { 2.0 } else { 1.0 };
    let curve = |x: f64| {
        let x = x.abs();
        match x {
            _ if !cubic => (1.0 - x).max(0.0),
            _ if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
            _ if x < 2.0 => (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5,
            _ => 0.0,
        }
    };
    // For each new pixel, the first old one and the weights from there on.
    let weights = |from: usize, to: usize| -> Vec<(usize, Vec<i32>)> {
        let scale = from as f64 / to as f64;
        let wide = scale.max(1.0);
        (0..to)
            .map(|i| {
                let center = (i as f64 + 0.5) * scale;
                let first = (center - reach * wide + 0.5).max(0.0) as usize;
                let end = ((center + reach * wide + 0.5) as usize).min(from);
                let w: Vec<f64> = (first..end)
                    .map(|x| curve((x as f64 - center + 0.5) / wide))
                    .collect();
                let sum: f64 = w.iter().sum();
                let whole = |w: f64| (w / sum * f64::from(1 << BITS)).round() as i32;
                (first, w.into_iter().map(whole).collect())
            })
            .collect()
    };
    let level = |sum: i32| (sum >> BITS).clamp(0, 255) as u8;
    let half = 1 << (BITS - 1);
    let mut pixels = pixels;
    if from[0] != to[0] {
        let weights = weights(from[0], to[0]);
        let mut out = vec![0; to[0] * from[1] * 3];
        out.par_chunks_mut(to[0] * 3)
            .zip(pixels.par_chunks(from[0] * 3))
            .for_each(|(out, row)| {
                for (out, (first, w)) in out.chunks_mut(3).zip(&weights) {
                    for (c, out) in out.iter_mut().enumerate() {
                        let old = row[first * 3 + c..].iter().step_by(3);
                        let sum: i32 = old.zip(w).map(|(p, w)| i32::from(*p) * w).sum();
                        *out = level(sum + half);
                    }
                }
            });
        pixels = out;
    }
    if from[1] != to[1] {
        let weights = weights(from[1], to[1]);
        let row = to[0] * 3;
        let mut out = vec![0; row * to[1]];
        out.par_chunks_mut(row)
            .zip(&weights)
            .for_each(|(out, (first, w))| {
                let mut sums = vec![half; row];
                for (old, w) in pixels[first * row..].chunks(row).zip(w) {
                    let sums = sums.iter_mut().zip(old);
                    sums.for_each(|(s, p)| *s += i32::from(*p) * w);
                }
                out.iter_mut().zip(sums).for_each(|(o, s)| *o = level(s));
            });
        pixels = out;
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_sizes_like_the_originals() {
        let qwen = |w, h| qwen_size([w, h], 32, [8 * 1024, 2116 * 1024]);
        assert_eq!(qwen(640, 480), [640, 480]);
        assert_eq!(qwen(100, 80), [128, 96]);
        assert_eq!(qwen(20, 20), [96, 96]);
        assert_eq!(qwen(4000, 3000), [1696, 1248]);
        let gemma = |w, h| gemma_size([w, h], 48, [70 * 2304, 280 * 2304]);
        assert_eq!(gemma(640, 480), [624, 480]);
        assert_eq!(gemma(1920, 1080), [1056, 576]);
        assert_eq!(gemma(100, 100), [432, 432]);
        let [w, h] = gemma(10000, 20);
        assert!(w * h <= 280 * 2304, "{w}x{h}");
    }

    #[test]
    fn adds_zeros_in_the_right_places() {
        let pad = Pad {
            cols: [2, 3],
            rows: [1, 1],
        };
        assert_eq!([pad.cols(4), pad.rows(5)], [6, 5]);
        assert_eq!(pad.apply(&[1, 2, 3, 4], 4, 1), [1, 2, 0, 3, 4, 0]);
        let pad = Pad {
            cols: [1, 1],
            rows: [2, 3],
        };
        let (from, to) = (
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0],
        );
        assert_eq!(pad.apply(&from, 1, 2), to);
    }

    #[test]
    fn resizes_without_changing_plain_colors() {
        let (from, to) = ([50, 20], [96, 32]);
        let plain: Vec<u8> = [10, 120, 255].repeat(from[0] * from[1]);
        for cubic in [true, false] {
            let out = resize(plain.clone(), from, to, cubic);
            assert_eq!(out, [10, 120, 255].repeat(to[0] * to[1]));
        }
        // A step stays where it is, and shrinking takes the mean.
        let step: Vec<u8> = (0..64)
            .flat_map(|i| [if i < 32 { 0 } else { 200 }; 3])
            .collect();
        let out = resize(step, [64, 1], [8, 1], true);
        let first: Vec<u8> = out.chunks(3).map(|p| p[0]).collect();
        assert!(first[..3].iter().all(|v| *v < 5) && first[5..].iter().all(|v| *v > 195));
    }

    #[test]
    fn finds_the_vectors_of_a_token() {
        let p = Placed {
            at: 5,
            grid: [2, 1],
            open: false,
            vectors: Arc::new(vec![1.0, 2.0, 3.0, 4.0]),
        };
        assert_eq!(p.vector(6, 2), Some(&[3.0, 4.0][..]));
        assert_eq!((p.vector(4, 2), p.vector(7, 2)), (None, None));
        assert!(p.meets(0, 6) && !p.meets(0, 5) && !p.meets(7, 3));
        let empty = Placed {
            vectors: Arc::default(),
            ..p
        };
        assert_eq!(empty.vector(5, 2), None);
    }

    /// Run by hand to see how long a real picture takes:
    /// `VISION_MODEL=<file> PICTURE=<file> cargo test --release times_a_picture -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a model file"]
    fn times_a_picture() {
        let path = std::env::var("VISION_MODEL").unwrap();
        let mut gpu = Gpu::new("").unwrap();
        let v = Vision::load(&mut gpu, path.as_ref()).unwrap();
        let file = std::fs::read(std::env::var("PICTURE").unwrap()).unwrap();
        for _ in 0..3 {
            let clock = std::time::Instant::now();
            let r = v.prepare(&file, true).unwrap();
            let ready = clock.elapsed();
            let first = v.embed(&r, &v.order(r.size)).unwrap();
            let embedded = clock.elapsed();
            let out = v.look(&gpu, &r).unwrap();
            let sum: f64 = out.iter().map(|v| f64::from(v.abs())).sum();
            println!(
                "{} patches: resize {ready:?}, first vectors {:?}, all of look {:?}, mean {:.6}",
                first.len() / v.width,
                embedded - ready,
                clock.elapsed() - embedded,
                sum / out.len() as f64
            );
        }
    }
    /// Run by hand to see how long each step of a layer takes for a large picture:
    /// `VISION_MODEL=<file> cargo test --release times_a_layer -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a model file"]
    fn times_a_layer() {
        let path = std::env::var("VISION_MODEL").unwrap();
        let mut gpu = Gpu::new("").unwrap();
        let v = Vision::load(&mut gpu, path.as_ref()).unwrap();
        let c = v.card.as_ref().unwrap();
        let n = 5600.min(c.slots);
        let run = |ops: &[Op]| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            for at in (0..n).step_by(c.tile) {
                let real = c.tile.min(n - at);
                let sizes = [real.next_multiple_of(WIDE), real];
                let here = At {
                    pos: at,
                    end: Some(n),
                };
                run_ops(&mut enc, ops.iter(), sizes, here);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait().unwrap();
        };
        let b = &c.blocks[0];
        for (part, ops) in [("fill", &b.fill), ("rest", &b.rest)] {
            for i in 0..ops.len() {
                run(&ops[i..=i]);
                let clock = std::time::Instant::now();
                (0..3).for_each(|_| run(&ops[i..=i]));
                let ms = clock.elapsed().as_secs_f32() * 1000.0 / 3.0;
                println!("{part} {i}: {ms:.1} ms");
            }
        }
    }
}
