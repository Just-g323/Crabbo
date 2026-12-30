//! Loads a model onto the graphics card and works out the next token.
//! Covers the Llama family (with Mistral and Mixtral), Qwen 2 / 2.5, Qwen 3 and 3.5, Gemma 2 to 4,
//! GLM-4, and models made of experts: large ones of Qwen 3, Qwen 3.5 and Gemma 4, and gpt-oss.

use super::{
    cpu::{self, Cpu, Host},
    gguf::{Format, Gguf, Meta, Pad, TensorInfo, Work},
    gpu::{
        COLUMNS, GROUP, Gpu, ROWS, Rotate, Shader, WIDE, attend_tokens, blend_size, free_ram,
        scores_size,
    },
    vision::{Placed, is_picture},
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use std::{collections::HashMap, sync::Arc, time::Instant};
use wgpu::{Buffer, ComputePipeline};

/// What `Builder::attend` works with.
pub struct Heads<'a> {
    pub q: &'a Buffer,
    /// Keys and values that are remembered.
    pub caches: [&'a Buffer; 2],
    /// Room for scores, or nothing with `Gpu::attends`.
    pub scores: &'a Buffer,
    /// One more score for each head, which leads nowhere.
    pub sinks: Option<&'a Buffer>,
    pub out: &'a Buffer,
    /// vec4s in a head.
    pub n4: u32,
    pub heads: u32,
    /// See `Shader::Attend`.
    pub soft: u32,
}

/// The model families the engine knows, for messages.
pub const SUPPORTED: &str = "Llama, Mistral, Mixtral, Qwen 2.5, Qwen 3, Qwen 3-VL, Qwen 3.5, Gemma 2, 3 and 4, GLM-4, LFM 2.5, LFM3, Phi-4 mini and gpt-oss";

/// The longest conversation picked without being asked for. More would take a lot
/// of memory from other programs.
const AUTO_MOST: usize = 32768;

/// Bytes left free on the card for small things, and so that the desktop stays smooth.
const SPARE: usize = 300 << 20;

/// Prompt tokens handled in one go.
pub const CHUNK: usize = 64;

/// The same while the conversation is short enough. More tokens at once share more
/// of the work, but need more room for attention scores.
const MOST: usize = 128;

/// The same for models with experts. The more tokens, the more of them share one.
const MOST_EXPERTS: usize = 256;

/// Prompt tokens read together when some layers have to be fetched from normal
/// memory, so that each is fetched less often.
const BATCH: usize = 2048;

/// A window that covers everything. The highest bit is for looking ahead.
pub const ALL: u32 = (1 << 30) - 1;
pub const AHEAD: u32 = 1 << 31;
/// With `AHEAD`: the window counts for what comes later, too.
pub const BOTH: u32 = 1 << 30;

/// Up to this many tokens the processor runs those layers itself. For more, it
/// is quicker to let the card fetch them.
const FEW: usize = 4;
/// The same for models with experts: fetching takes all of them, a token only a few.
const FEW_EXPERTS: usize = 24;

/// A single token goes to the card in this many parts, so that it can start while
/// the rest is still being written down.
const PARTS: usize = 8;

/// One layer's sizes and habits.
struct Layer {
    /// It keeps a running memory instead of looking back (Qwen 3.5). `heads`
    /// then counts the values and `kv_heads` the queries and keys.
    linear: bool,
    /// It only mixes each token with this many before it (LFM). It counts as
    /// `linear`, because it can't go back either.
    kept: usize,
    heads: usize,
    kv_heads: usize,
    head: usize,
    /// For all experts that a token goes to.
    inner: usize,
    /// Each token goes to a few of many experts.
    split: bool,
    /// Width of a step that every token takes besides the experts, or 0.
    beside: usize,
    /// How many positions it looks back over.
    window: usize,
    /// Gemma mixes layers that see nearby text with ones that see all of it,
    /// and turns positions differently for each.
    near: bool,
    /// The layer whose keys and values it uses: itself, or an earlier one.
    source: usize,
}

/// The experts of a model that has them.
struct Experts {
    count: usize,
    used: usize,
    inner: usize,
    /// Uses gpt-oss's curve.
    swish: bool,
    /// Each expert is weighed by itself (LFM).
    alone: bool,
}

/// What Gemma does differently from the rest.
struct Gemma {
    /// Gemma 4: values get a norm, too, which keeps scores in range.
    even: bool,
    /// Width of the extra word vector each layer gets, or 0.
    extra: usize,
    /// Scores are squeezed to stay within this.
    limit: Option<f32>,
}

pub struct Shape {
    layers: Vec<Layer>,
    width: usize,
    vocab: usize,
    pub context: usize,
    eps: f32,
    rotate: Rotate,
    query_norm: bool,
    /// What each part of a layer adds gets a norm, too.
    after: bool,
    /// How much longer turning makes queries and keys (Phi).
    tall: f32,
    /// Scores are multiplied by this, because of how positions were stretched.
    stretch: f32,
    experts: Option<Experts>,
    gemma: Option<Gemma>,
    /// What a token pays to others is squeezed to stay within this, or 0 (Gemma 2).
    soft: f32,
    /// Which number of a place each pair turns by, for models that give the parts
    /// of a picture a row and a column.
    grid: Option<Vec<usize>>,
    /// What a picture adds to the first layers, besides its vectors.
    deep: usize,
}

impl Layer {
    /// Width of q, k and v together in a layer with a running memory, or of the
    /// three parts that LFM mixes.
    fn mixed(&self) -> usize {
        (2 * self.kv_heads + self.heads) * self.head
    }
    /// Bytes of the running memory and of the last three rows.
    fn memory(&self) -> [usize; 2] {
        if self.kept > 0 {
            return [self.kept * self.heads * self.head * 4, 16];
        }
        [self.heads * self.head * self.head * 4, self.mixed() * 12]
    }
}

impl Shape {
    pub fn read(g: &Gguf, context: usize) -> Result<Self> {
        let arch = g
            .text("general.architecture")
            .context("the model doesn't say what it is")?;
        let rotate = match arch {
            "llama" | "glm4" => Rotate::Pairs,
            "qwen2" | "qwen3" | "qwen3moe" | "qwen3vl" | "qwen35" | "qwen35moe" | "gemma2"
            | "gemma3" | "gemma4" | "gpt-oss" | "lfm2" | "lfm2moe" | "lfm3" | "phi3" => {
                Rotate::Halves
            }
            _ => bail!("models of type \"{arch}\" aren't supported yet. {SUPPORTED} are"),
        };
        let [is_gemma2, is_gemma3, is_gemma4] = ["gemma2", "gemma3", "gemma4"].map(|a| arch == a);
        let is_gemma = is_gemma2 || is_gemma3 || is_gemma4;
        let is_qwen35 = matches!(arch, "qwen35" | "qwen35moe");
        let is_oss = arch == "gpt-oss";
        let is_lfm = matches!(arch, "lfm2" | "lfm2moe" | "lfm3");
        let key = |k: &str| format!("{arch}.{k}");
        let sane = |v: &usize| (1..=1 << 24).contains(v);
        let int = |k: &str| {
            g.int(&key(k))
                .filter(sane)
                .with_context(|| format!("the model is missing {k}"))
        };
        let experts = match g.int(&key("expert_count")).unwrap_or(0) {
            0 => None,
            count => {
                ensure!(
                    matches!(
                        arch,
                        "llama" | "gpt-oss" | "qwen3moe" | "qwen35moe" | "gemma4" | "lfm2moe"
                    ),
                    "mixture-of-experts models of type \"{arch}\" aren't supported yet"
                );
                let e = Experts {
                    count,
                    used: int("expert_used_count")?,
                    // Mixtral only gives the usual size.
                    inner: int("expert_feed_forward_length").or(int("feed_forward_length"))?,
                    swish: is_oss,
                    alone: g.int(&key("expert_gating_func")) == Some(2),
                };
                ensure!(
                    count % 4 == 0 && count <= 256 && e.used <= count.min(16) && e.inner % 32 == 0,
                    "the model has an unusual shape that isn't supported"
                );
                Some(e)
            }
        };
        let scaling = g.text(&key("rope.scaling.type")).unwrap_or("none");
        ensure!(
            matches!(scaling, "none" | "linear" | "yarn")
                || (arch == "phi3" && scaling == "longrope"),
            "its long-context method (\"{scaling}\") isn't supported yet"
        );
        let (width, count) = (int("embedding_length")?, int("block_count")?);
        // Extra layers for guessing ahead come last and aren't used.
        let count = count.saturating_sub(g.int(&key("nextn_predict_layers")).unwrap_or(0));
        ensure!(
            (1..=512).contains(&count),
            "the model has an odd number of layers"
        );
        let linear = |i: usize| {
            is_qwen35
                && match g
                    .list(&key("attention.recurrent_layers"))
                    .and_then(|l| l.get(i))
                {
                    Some(m) => matches!(m, Meta::Bool(true)),
                    None => {
                        (i + 1) % g.int(&key("full_attention_interval")).unwrap_or(4).max(1) != 0
                    }
                }
        };
        ensure!(
            !is_qwen35 || g.int(&key("ssm.conv_kernel")) == Some(4),
            "the model has an unusual shape that isn't supported"
        );
        let kept = match is_lfm {
            true => int("shortconv.l_cache")? - 1,
            false => 0,
        };
        ensure!(
            is_lfm <= ((1..8).contains(&kept) && g.flag(&key("attention.causal")) != Some(false)),
            "the model has an unusual shape that isn't supported"
        );
        let pattern = g.list(&key("attention.sliding_window_pattern"));
        ensure!(
            !(is_gemma4 || arch == "lfm3") || pattern.is_some_and(|p| p.len() >= count),
            "the model doesn't say how far its layers look back"
        );
        let far_sighted = g.int(&key("attention.sliding_window")).filter(sane);
        let far_sighted = far_sighted.or(is_gemma2.then_some(4096));
        // The last layers of some Gemmas borrow the keys and values of the
        // last layer of the same sort that has its own.
        let own = count
            - g.int(&key("attention.shared_kv_layers"))
                .unwrap_or(0)
                .min(count);
        ensure!(own >= 2 || own == count, "the model shares too many layers");
        let mut layers: Vec<Layer> = vec![];
        for i in 0..count {
            let each = |k: &str| g.layer_int(&key(k), i).filter(sane);
            let missing = |k: &str| format!("the model is missing {k}");
            let short = is_lfm && g.layer_int(&key("attention.head_count_kv"), i) == Some(0);
            let linear = linear(i) || short;
            let heads = match linear && !short {
                true => int("ssm.time_step_rank")?,
                false => each("attention.head_count").with_context(|| missing("head_count"))?,
            };
            let near = (is_gemma || is_lfm)
                && !linear
                && match pattern.and_then(|p| p.get(i)) {
                    Some(m) => matches!(m, Meta::Bool(true)),
                    // Every second layer of Gemma 2 sees the whole text, and every sixth
                    // of Gemma 3.
                    None if is_gemma2 => i % 2 == 0,
                    None => is_gemma3 && far_sighted.is_some() && (i + 1) % 6 != 0,
                };
            let head = match near {
                true if is_gemma4 => int("attention.key_length_swa")?,
                _ if short => width / heads,
                _ if linear => int("ssm.state_size")?,
                _ => int("attention.key_length").unwrap_or(width / heads),
            };
            let source = match i < own {
                true => i,
                false => (0..own)
                    .rev()
                    .find(|j| layers[*j].near == near)
                    .context("a layer has no keys to borrow")?,
            };
            let split = g
                .tensors
                .contains_key(&format!("blk.{i}.ffn_gate_inp.weight"));
            let beside = ["ffn_up", "ffn_up_shexp"].map(|n| format!("blk.{i}.{n}.weight"));
            let beside = beside.iter().find_map(|n| g.tensors.get(n));
            let beside = beside.filter(|_| split).map_or(0, |t| t.rows());
            let l = Layer {
                linear,
                kept: if short { kept } else { 0 },
                split,
                beside,
                heads,
                kv_heads: match linear {
                    true if short => heads,
                    true => int("ssm.group_count")?,
                    false => each("attention.head_count_kv").unwrap_or(heads),
                },
                head,
                inner: match experts.as_ref().filter(|_| split) {
                    Some(e) => e.used * e.inner,
                    None => each("feed_forward_length")
                        .with_context(|| missing("feed_forward_length"))?,
                },
                // Every other layer of gpt-oss sees only nearby text.
                window: match near || (is_oss && i % 2 == 0) {
                    true => far_sighted.context("the model is missing attention.sliding_window")?,
                    false if arch == "lfm2" => {
                        int("attention.sliding_window").unwrap_or(ALL as usize)
                    }
                    false => ALL as usize,
                },
                near,
                source,
            };
            let lender = layers.get(source).unwrap_or(&l);
            ensure!(
                l.inner % 32 == 0
                    && l.beside % 32 == 0
                    && l.split <= experts.is_some()
                    && l.heads <= 256
                    && l.heads % l.kv_heads == 0
                    && l.head % 8 == 0
                    && l.head <= 1024
                    && l.heads * l.head % 32 == 0
                    && l.kv_heads * l.head % 4 == 0
                    && (lender.kv_heads, lender.head) == (l.kv_heads, l.head),
                "the model has an unusual shape that isn't supported"
            );
            layers.push(l);
        }
        let extra = g.int(&key("embedding_length_per_layer_input")).unwrap_or(0);
        ensure!(
            width % 32 == 0 && extra % 32 == 0 && extra <= 4096,
            "the model has an unusual shape that isn't supported"
        );
        // Pairs take turns between time, row and column, as long as each has some left.
        let grid = g.list(&key("rope.dimension_sections")).map(|parts| {
            let part = |a: usize| match parts.get(a) {
                Some(Meta::Int(n)) => *n as usize,
                _ => 0,
            };
            let axis = |i: usize| if i < part(i % 3) * 3 { i % 3 } else { 0 };
            (0..512).map(axis).collect()
        });
        Ok(Self {
            grid,
            deep: g.int(&key("n_deepstack_layers")).unwrap_or(0).min(count),
            layers,
            width,
            vocab: g.tensor("token_embd.weight")?.rows(),
            context: context.min(int("context_length").unwrap_or(context)),
            eps: g
                .float(&key("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            rotate,
            // YaRN makes queries and keys longer.
            stretch: match (scaling, g.float(&key("rope.scaling.factor"))) {
                // The largest Gemma 2 and 3 go by the width for each head, not by its size.
                _ if (is_gemma2 && count == 46) || (is_gemma3 && count == 62) => {
                    let (heads, head) =
                        (int("attention.head_count")?, int("attention.key_length")?);
                    (head as f32 / (width / heads) as f32).sqrt()
                }
                ("yarn", Some(f)) if f > 1.0 => (1.0 + 0.1 * f.ln()).powi(2),
                _ => 1.0,
            },
            experts,
            query_norm: matches!(arch, "qwen3" | "qwen3moe" | "qwen3vl")
                || is_qwen35
                || is_gemma3
                || is_gemma4
                || is_lfm,
            after: is_gemma
                || arch == "glm4"
                || (arch == "lfm3" && g.tensors.contains_key("blk.0.post_attention_norm.weight")),
            tall: match arch {
                "phi3" => g.float(&key("rope.scaling.attn_factor")).unwrap_or(1.0),
                _ => 1.0,
            },
            gemma: is_gemma.then(|| Gemma {
                even: is_gemma4,
                extra,
                limit: g
                    .float(&key("final_logit_softcapping"))
                    .or(is_gemma2.then_some(30.0))
                    .filter(|l| *l > 0.0),
            }),
            soft: match is_gemma2 {
                true => g.float(&key("attn_logit_softcapping")).unwrap_or(50.0),
                false => 0.0,
            },
        })
    }

    /// Whether the parts of a picture see each other in this layer, whatever their
    /// order. With Gemma 4, only the layers for nearby text do that.
    fn looks_ahead(&self, l: &Layer) -> bool {
        l.near || self.gemma.as_ref().is_some_and(|g| !g.even)
    }

    /// Bytes of each layer's weights, one number per tensor, and of everything
    /// else that has to be on the card: the output and the conversation. With
    /// `apart`, each layer comes with its own part of the conversation.
    fn sizes(&self, g: &Gguf, slots: usize, apart: bool) -> (Vec<Vec<usize>>, usize) {
        let separate = g.tensors.contains_key("output.weight");
        let (mut layers, mut rest) = (vec![vec![]; self.layers.len()], 0);
        for (name, t) in g.tensors.iter().filter(|(_, t)| t.rows() > 1) {
            let layer = name.strip_prefix("blk.").and_then(|n| n.split('.').next());
            match (layer, name.as_str()) {
                (Some(n), _) => {
                    let layer = n.parse().ok().and_then(|n: usize| layers.get_mut(n));
                    layer.into_iter().for_each(|l| l.push(Gguf::packed_size(t)));
                }
                (_, "per_layer_token_embd.weight") => {}
                (_, "token_embd.weight") if separate => {}
                _ => rest += Gguf::packed_size(t),
            }
        }
        let own = self.layers.iter().enumerate();
        for (i, l) in own.filter(|(i, l)| l.source == *i) {
            let state = match l.linear {
                true => l.memory().repeat(2),
                false => vec![l.kv_heads * l.head * slots * 2; 2],
            };
            match apart {
                true => layers[i].extend(state),
                false => rest += state.iter().sum::<usize>(),
            }
        }
        (layers, rest)
    }

    /// The longest conversation that leaves the whole model on the card. A model
    /// that doesn't fit anyway gets a short one, to keep more of it there.
    /// It has room for `least` tokens in any case.
    fn auto(&self, g: &Gguf, room: Option<usize>, least: usize, at_once: usize) -> usize {
        let fits = |context: &usize| {
            let slots = (context + WIDE).next_multiple_of(32);
            let (layers, rest) = self.sizes(g, slots, false);
            let heads = self.layers.iter().map(|l| l.heads).max().unwrap_or(0);
            let scores = at_once * heads * slots * 4;
            let layers: usize = layers.iter().flatten().sum();
            room.is_some_and(|r| layers + rest + scores + SPARE + (600 << 20) <= r)
        };
        let mut sizes = (2..=AUTO_MOST / 4096).rev().map(|n| n * 4096);
        let best = sizes.find(|n| *n <= self.context && fits(n));
        best.unwrap_or(4096).max(least).min(self.context)
    }

    /// How far each pair of values turns per position. With a grid, that is a
    /// table for each number of a place.
    fn turns(&self, g: &Gguf, near: bool) -> Result<Vec<f32>> {
        let Some(layer) = self.layers.iter().find(|l| l.near == near && !l.linear) else {
            return Ok(vec![0.0; 4]);
        };
        let arch = g.text("general.architecture").unwrap_or_default();
        let key = |k: &str| format!("{arch}.rope.{k}");
        let base = match near {
            true => g.float(&key("freq_base_swa")),
            false if arch == "gemma3" => g.float(&key("freq_base")).or(Some(1e6)),
            false => g.float(&key("freq_base")),
        };
        let scale = match g.text(&key("scaling.type")) {
            Some("linear") if !near => g.float(&key("scaling.factor")).unwrap_or(1.0),
            _ => 1.0,
        };
        // Qwen 3.5, Phi-4 and GLM turn only the first part of each head.
        let n = match arch {
            "qwen35" | "qwen35moe" | "phi3" | "glm4" => {
                g.int(&key("dimension_count"))
                    .unwrap_or(layer.head)
                    .min(layer.head)
                    / 2
            }
            _ => layer.head / 2,
        };
        ensure!(
            n > 0 && n % 4 == 0,
            "the model turns positions in an odd way"
        );
        let mut turns: Vec<f32> = (0..n)
            .map(|i| base.unwrap_or(10000.0).powf(-(i as f32) / n as f32) / scale)
            .collect();
        // YaRN stretches slow turns, leaves fast ones, and mixes the two in between.
        if g.text(&key("scaling.type")) == Some("yarn")
            && let Some(factor) = g.float(&key("scaling.factor")).filter(|f| *f > 1.0)
        {
            let trained = g
                .int(&key("scaling.original_context_length"))
                .or(g.int(&format!("{arch}.context_length")))
                .context("the model doesn't say how long its original context was")?;
            let values = 2.0 * n as f32;
            // Which pair turns this often over the original context.
            let pair = |times: f32| {
                let once = trained as f32 / (times * std::f32::consts::TAU);
                values * once.ln() / (2.0 * base.unwrap_or(10000.0).ln())
            };
            let often = |k: &str, d: f32| g.float(&key(&format!("scaling.{k}"))).unwrap_or(d);
            let low = pair(often("yarn_beta_fast", 32.0)).floor().max(0.0);
            let high = pair(often("yarn_beta_slow", 1.0)).ceil().min(values - 1.0);
            for (i, t) in turns.iter_mut().enumerate() {
                let slow = ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
                *t *= 1.0 - slow + slow / factor;
            }
        }
        // Llama 3.1 and later, and Gemma 4, ship their own stretch factors.
        if !near && let Ok(t) = g.tensor("rope_freqs.weight") {
            let factors = g.floats(t)?;
            ensure!(factors.len() == n, "rope_freqs has the wrong size");
            turns.iter_mut().zip(factors).for_each(|(t, f)| *t /= f);
        }
        // Phi has two sets of them, and the longer one is for long conversations.
        if arch == "phi3" {
            let usual = g.int(&key("scaling.original_context_length"));
            let name = match self.context > usual.unwrap_or(usize::MAX) {
                true => "rope_factors_long.weight",
                false => "rope_factors_short.weight",
            };
            if let Ok(t) = g.tensor(name) {
                let factors = g.floats(t)?;
                ensure!(factors.len() == n, "{name} has the wrong size");
                turns.iter_mut().zip(factors).for_each(|(t, f)| *t /= f);
            }
        }
        // Neighbours turn together here, and those that don't turn at all come last.
        if arch == "glm4" {
            turns.resize(layer.head / 2, 0.0);
        }
        if let Some(axes) = &self.grid {
            let table = |a: usize| {
                turns
                    .iter()
                    .zip(axes)
                    .map(move |(t, x)| if *x == a { *t } else { 0.0 })
            };
            turns = (0..3).flat_map(table).collect();
        }
        Ok(turns)
    }
}

type Plan = ([u32; 8], [u32; 3]);

/// Where a few tokens are.
#[derive(Clone, Copy)]
pub struct At {
    pub pos: usize,
    /// They see everything up to here, even what comes after them.
    pub end: Option<usize>,
}

/// One shader run. The plan gives its parameters and size for a number of
/// tokens starting at a position.
pub struct Op {
    /// For a single token. Nothing means it is skipped.
    one: Option<(Arc<ComputePipeline>, wgpu::BindGroup)>,
    /// For several tokens, when that differs.
    many: Option<(Arc<ComputePipeline>, wgpu::BindGroup)>,
    /// For a single token only.
    lone: bool,
    /// The plan is told the real number of tokens, without the padding.
    exact: bool,
    /// For several tokens, where shaders put the size, and which one it is.
    sizes: Option<(Buffer, u64)>,
    pub plan: Box<dyn Fn(usize, At) -> Plan + Send + Sync>,
    #[cfg(test)]
    name: String,
}

pub struct Model {
    pub shape: Shape,
    gguf: Gguf,
    embed: TensorInfo,
    extra: Option<Extra>,
    /// The pictures of this conversation, in order.
    pub scene: Vec<Placed>,
    /// Where the latest tokens are, for models with a grid.
    places: Buffer,
    /// What pictures add after each of the first layers.
    deep: Vec<(Buffer, Op)>,
    /// How many steps of each layer it takes to store the keys and values.
    fills: Vec<usize>,
    opening: Vec<Op>,
    layers: Vec<Vec<Op>>,
    /// What each layer needs from normal memory first.
    fetches: Vec<Vec<Fetch>>,
    /// Layers that are on the card for good.
    on_card: usize,
    /// Runs the other layers, if this processor can.
    cpu: Option<Cpu>,
    /// Where the card puts what those layers remember while it runs them.
    states: Vec<[Buffer; 2]>,
    /// Vectors on their way between the card and normal memory, and what the
    /// layers remember on its way back.
    between: Buffer,
    vector_reader: Buffer,
    state_reader: Buffer,
    /// How many tokens have room for their attention scores. With one, no more
    /// is needed for several, either.
    at_once: usize,
    /// Tokens that `run` reads in one go at most.
    together: usize,
    /// The latest piece of a prompt that the card was sent.
    sent: Option<wgpu::SubmissionIndex>,
    /// The token that may come after the next one. While the processor works,
    /// the card gets a head start on it.
    pub guess: Option<u32>,
    /// The token and position it started on, with its result in `ahead_reader`.
    ahead: Option<(u32, usize)>,
    ahead_reader: Buffer,
    /// Seconds the card and the processor took for a token.
    pace: [f32; 2],
    /// Bytes of weights in normal memory.
    pub in_ram: u64,
    /// Running memories, each with a copy to go back to.
    memories: Vec<(Buffer, Buffer)>,
    /// Keys and values that stay on the card, with the number and size of the heads.
    kept: Vec<(Buffer, [usize; 2])>,
    ending: Vec<Op>,
    x: Buffer,
    last: Buffer,
    logits: Buffer,
    reader: Buffer,
}

/// What the model remembers of a conversation while another one has the card.
#[derive(Default)]
pub struct Away {
    /// One for each of `Model::kept`, with room for so many positions.
    pages: Vec<Buffer>,
    room: usize,
    /// Up to here they are the same as on the card.
    right: usize,
    memories: Vec<[Buffer; 2]>,
    /// What the processor's layers keep.
    shared: Vec<[[Vec<u32>; 2]; 2]>,
    bytes: usize,
}

impl Away {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// On the card, everything from `pos` on gets written again.
    pub fn changed_from(&mut self, pos: usize) {
        self.right = self.right.min(pos);
    }
}

/// Gemma 4's table of word vectors for each layer. It is too big for the
/// graphics card, so its rows are looked up here and sent along.
struct Extra {
    table: TensorInfo,
    scale: f32,
    words: Buffer,
    /// The normal word vectors, in the order matrix products read.
    x: Buffer,
}

pub struct Weight {
    main: Buffer,
    side: Buffer,
    format: Format,
    pub rows: usize,
    /// Rows per workgroup.
    at_once: usize,
    blocks: usize,
}

/// How many layers stay on the card when only `room` bytes are left there for
/// layers. The others take turns in one shared place, so the card needs room
/// for the largest of them.
fn fit(layers: &[Vec<usize>], room: usize) -> Option<usize> {
    let shared = |rest: &[Vec<usize>]| -> usize {
        let mut most: HashMap<usize, usize> = HashMap::new();
        for layer in rest {
            let mut count: HashMap<usize, usize> = HashMap::new();
            layer
                .iter()
                .for_each(|n| *count.entry(*n).or_default() += 1);
            for (n, c) in count {
                let m = most.entry(n).or_default();
                *m = c.max(*m);
            }
        }
        most.iter().map(|(n, c)| n * c).sum()
    };
    (0..=layers.len()).rev().find(|&n| {
        let own: usize = layers[..n].iter().flatten().sum();
        own + shared(&layers[n..]) <= room
    })
}

/// A buffer in normal memory and the place on the card it is copied to.
pub type Fetch = (Buffer, Buffer);

pub struct Builder<'a> {
    /// Weights stay in normal memory for now.
    pub aside: bool,
    /// Shared places on the card, and whether this layer uses them.
    pub places: Vec<(Buffer, bool)>,
    pub fetches: Vec<Fetch>,
    /// This layer's weights that wait in normal memory.
    pub hosts: HashMap<String, Host>,
    pub work: Work,
    pub gpu: &'a mut Gpu,
    pub g: &'a Gguf,
    /// The input of the next products as signed bytes, and its scales.
    pub small: (Buffer, Buffer),
    /// Products take their input as it is, which is slower.
    pub fine: bool,
}

pub fn plan(
    f: impl Fn(usize, At) -> Plan + Send + Sync + 'static,
) -> Box<dyn Fn(usize, At) -> Plan + Send + Sync> {
    Box::new(f)
}

impl Builder<'_> {
    /// Puts weights on the card, or in normal memory with a place to fetch them to.
    fn put(&mut self, data: &[u32]) -> Result<Buffer> {
        if !self.aside || data.is_empty() {
            let buffer = self.gpu.buffer(data.len() * 4);
            self.gpu.send(&buffer, data)?;
            return Ok(buffer);
        }
        let held = self.gpu.hold(data)?;
        let place = self.place(data.len() * 4);
        self.fetches.push((held, place.clone()));
        Ok(place)
    }

    /// A place on the card that layers share.
    fn place(&mut self, bytes: usize) -> Buffer {
        let size = (bytes as u64).max(16).next_multiple_of(16);
        let mut places = self.places.iter_mut();
        if let Some((b, used)) = places.find(|(b, used)| !used && b.size() == size) {
            *used = true;
            return b.clone();
        }
        let b = self.gpu.buffer(bytes);
        self.places.push((b.clone(), true));
        b
    }

    /// Takes this layer's weights for the processor.
    fn host(&mut self, name: &str) -> Result<Host> {
        self.hosts
            .remove(name)
            .with_context(|| format!("{name} was left out"))
    }

    pub fn weight(&mut self, name: &str, cols: usize, rows: usize) -> Result<Weight> {
        self.weight_part(name, cols, rows, |_| true)
    }

    /// Uses only some of the rows.
    pub fn weight_part(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        keep: impl Fn(usize) -> bool,
    ) -> Result<Weight> {
        self.weight_padded(name, [cols, rows], keep, None)
    }

    /// The same with zeros added.
    pub fn weight_padded(
        &mut self,
        name: &str,
        [cols, rows]: [usize; 2],
        keep: impl Fn(usize) -> bool,
        pad: Option<Pad>,
    ) -> Result<Weight> {
        let t = self.g.tensor(name)?;
        ensure!(
            t.cols() == cols && t.rows() == rows,
            "{name} is {}x{}, expected {cols}x{rows}",
            t.cols(),
            t.rows()
        );
        let mut work = std::mem::take(&mut self.work);
        let (format, rows) = self.g.pack(t, keep, pad, &mut work)?;
        let cols = pad.map_or(cols, |p| p.cols(cols));
        // Cards run at most 65535 workgroups in one direction.
        let at_once = match rows.div_ceil(ROWS) {
            0..=65535 => ROWS,
            _ => ROWS * 2,
        };
        ensure!(
            rows.div_ceil(at_once) <= 65535 && (at_once == ROWS || rows % at_once == 0),
            "{name} is too large"
        );
        let (main, side) = (self.put(&work.main)?, self.put(&work.side)?);
        self.work = work;
        if self.aside
            && let [.., (a, _), (b, _)] = &self.fetches[..]
        {
            // The later parts of a split one get longer names.
            let mut key = name.splitn(3, '.').last().unwrap_or(name).to_string();
            while self.hosts.contains_key(&key) {
                key += "+";
            }
            let host = Host {
                main: a.clone(),
                side: b.clone(),
                format,
                rows,
                blocks: cols / 32,
                parts: 1,
            };
            self.hosts.insert(key, host);
        }
        Ok(Weight {
            main,
            side,
            format,
            rows,
            at_once,
            blocks: cols / 32,
        })
    }

    pub fn vector(&self, name: &str, len: usize) -> Result<Buffer> {
        let t = self.g.tensor(name)?;
        ensure!(
            t.cols() == len && t.rows() == 1,
            "{name} has the wrong size"
        );
        Ok(self.gpu.upload_floats(&self.g.floats(t)?))
    }

    pub fn op(
        &mut self,
        s: Shader,
        buffers: &[&Buffer],
        plan: Box<dyn Fn(usize, At) -> Plan + Send + Sync>,
    ) -> Op {
        let pipe = self.gpu.shader(s);
        let bind = self.gpu.bind(&pipe, buffers);
        Op {
            one: Some((pipe, bind)),
            many: None,
            lone: false,
            exact: false,
            sizes: None,
            plan,
            #[cfg(test)]
            name: format!("{s:?}"),
        }
    }

    /// A shader with one version for a single token and one for `WIDE` tokens.
    pub fn both(
        &mut self,
        s: impl Fn(usize) -> Shader,
        buffers: &[&Buffer],
        plan: Box<dyn Fn(usize, At) -> Plan + Send + Sync>,
    ) -> Op {
        let mut op = self.op(s(1), buffers, plan);
        let wide = self.gpu.shader(s(WIDE));
        let bind = self.gpu.bind(&wide, buffers);
        op.many = Some((wide, bind));
        op
    }

    /// Attention. `look` gives the parameters of `Scores`.
    pub fn attend(
        &mut self,
        h: Heads,
        look: impl Fn(usize, At) -> [u32; 8] + Clone + Send + Sync + 'static,
    ) -> Vec<Op> {
        let (n4, heads, soft) = (h.n4, h.heads, h.soft);
        let quick = h.sinks.is_none() && self.gpu.attends(n4 as usize);
        let mut ops = vec![];
        if quick {
            let look = look.clone();
            let across = attend_tokens(n4 as usize);
            let mut op = self.op(
                Shader::Attend {
                    n4: n4 as usize,
                    soft,
                },
                &[h.q, h.caches[0], h.caches[1], h.out],
                plan(move |t, at| (look(t, at), [t.div_ceil(across) as u32, heads, 1])),
            );
            op.many = op.one.take();
            ops.push(op);
        }
        let first = look.clone();
        ops.push(self.both(
            |tokens| Shader::Scores { tokens, soft },
            &[h.q, h.caches[0], h.scores],
            plan(move |t, at| {
                let p = first(t, at);
                (p, scores_size(t, p[4] as usize, heads))
            }),
        ));
        let mut used = vec![h.scores];
        used.extend(h.sinks);
        let sink = h.sinks.is_some();
        let second = look.clone();
        ops.push(self.op(
            Shader::Softmax { sink },
            &used,
            plan(move |t, at| {
                (
                    [second(t, at)[4], heads, 0, 0, 0, 0, 0, 0],
                    [heads, t as u32, 1],
                )
            }),
        ));
        ops.push(self.both(
            |tokens| Shader::Blend { tokens },
            &[h.scores, h.caches[1], h.out],
            plan(move |t, at| (look(t, at), blend_size(t, n4, heads))),
        ));
        ops.iter_mut()
            .skip(usize::from(quick))
            .for_each(|op| op.lone = quick);
        ops
    }

    pub fn matmul(&mut self, w: &Weight, x: &Buffer, y: &Buffer) -> Op {
        let (rows, blocks) = (w.rows as u32, w.blocks as u32);
        let across = w.rows.div_ceil(w.at_once) as u32;
        let buffers = [&w.main, &w.side, x, y];
        let sweep = self.gpu.sweeps(w.blocks).filter(|_| !self.fine);
        let down = match sweep {
            Some([_, steps]) => w.rows.div_ceil(ROWS * steps) as u32,
            None => across,
        };
        let mut op = self.op(
            Shader::MatMul {
                format: w.format,
                tokens: 1,
                rows: w.at_once,
                pick: false,
            },
            &buffers,
            plan(move |t, _| {
                (
                    [rows, blocks, 0, 0, 0, 0, 0, 0],
                    match t {
                        1 => [across, 1, 1],
                        _ => [t.div_ceil(WIDE) as u32, down, 1],
                    },
                )
            }),
        );
        if self.fine {
            let wide = self.gpu.shader(Shader::MatMul {
                format: w.format,
                tokens: WIDE,
                rows: w.at_once,
                pick: false,
            });
            let bind = self.gpu.bind(&wide, &buffers);
            op.many = Some((wide, bind));
            return op;
        }
        let wide = self.gpu.shader(match sweep {
            Some([wide, steps]) => Shader::Sweep {
                format: w.format,
                tokens: WIDE,
                rows: ROWS,
                wide,
                steps,
                pick: false,
            },
            None => Shader::MatMulSmall {
                format: w.format,
                tokens: WIDE,
                rows: w.at_once,
                pick: false,
            },
        });
        let bind = self
            .gpu
            .bind(&wide, &[&w.main, &w.side, &self.small.0, &self.small.1, y]);
        op.many = Some((wide, bind));
        op
    }

    /// Products with a matrix for each expert, which give `rows` values each. The
    /// input is the same for all `share` experts of a token.
    fn picked(
        &mut self,
        w: &Weight,
        [rows, share]: [usize; 2],
        [x, y]: [&Buffer; 2],
        e: &Picks,
        second: bool,
    ) -> Op {
        let used = e.used as u32;
        let params = [rows as u32, w.blocks as u32, share as u32, 0, 0, 0, 0, 0];
        let mut op = self.op(
            Shader::MatMul {
                format: w.format,
                tokens: 1,
                rows: ROWS,
                pick: true,
            },
            &[&w.main, &w.side, x, y, &e.picks],
            plan(move |t, _| (params, [(rows / ROWS) as u32, t as u32 * used, 1])),
        );
        let wide = self.gpu.shader(match self.gpu.sweeps(w.blocks) {
            Some([wide, steps]) => Shader::Sweep {
                format: w.format,
                tokens: WIDE,
                rows: ROWS,
                wide,
                steps,
                pick: true,
            },
            None => Shader::MatMulSmall {
                format: w.format,
                tokens: WIDE,
                rows: ROWS,
                pick: true,
            },
        });
        let small = &self.small;
        let bind = self
            .gpu
            .bind(&wide, &[&w.main, &w.side, &small.0, &small.1, y, &e.groups]);
        op.many = Some((wide, bind));
        op.sizes = Some((e.sizes.clone(), if second { 12 } else { 0 }));
        op
    }

    /// Gets `x` ready for the products that follow, when there are several tokens.
    pub fn shrink(&mut self, x: &Buffer, width: usize) -> Op {
        let small = self.small.clone();
        let blocks = (width / 32) as u32;
        let mut op = self.op(
            Shader::Shrink,
            &[x, &small.0, &small.1],
            plan(move |t, _| {
                let all = blocks * t as u32;
                ([blocks, all, 0, 0, 0, 0, 0, 0], [all.div_ceil(64), 1, 1])
            }),
        );
        op.many = op.one.take().filter(|_| !self.fine);
        op
    }

    /// RMS norm of `x` into `y`, which must be another buffer.
    pub fn norm(&mut self, spread: bool, buffers: [&Buffer; 3], width: usize, eps: f32) -> Op {
        let n = (width / 4) as u32;
        self.op(
            Shader::Norm { spread },
            &buffers,
            plan(move |t, _| ([n, eps.to_bits(), 0, 0, 0, 0, 0, 0], [t as u32, 1, 1])),
        )
    }

    /// Bias, Gate, Spread or Mix over `width` values per token.
    pub fn each(&mut self, s: Shader, buffers: &[&Buffer], width: usize, more: [u32; 2]) -> Op {
        let n = (width / 4) as u32;
        self.op(
            s,
            buffers,
            plan(move |t, _| {
                let all = n * t as u32;
                (
                    [all, n, more[0], more[1], 0, 0, 0, 0],
                    [all.div_ceil(64), 1, 1],
                )
            }),
        )
    }

    /// x = (x + y) * scale
    pub fn add(&mut self, x: &Buffer, y: &Buffer, width: usize, scale: f32) -> Op {
        self.each(Shader::Add, &[x, y], width, [scale.to_bits(), 0])
    }
}

/// Gemma: what goes into the choice of experts gets a norm with these weights.
fn router_norm(g: &Gguf, layer: usize, width: usize) -> Result<Vec<f32>> {
    let mut w = g.floats(g.tensor(&format!("blk.{layer}.ffn_gate_inp.scale"))?)?;
    ensure!(w.len() == width, "ffn_gate_inp.scale has the wrong size");
    w.iter_mut().for_each(|v| *v /= (width as f32).sqrt());
    Ok(w)
}

/// What each expert's result is multiplied by, or nothing.
fn expert_scales(g: &Gguf, layer: usize, count: usize) -> Result<Vec<f32>> {
    match g.tensors.get(&format!("blk.{layer}.ffn_down_exps.scale")) {
        Some(t) => {
            let w = g.floats(t)?;
            ensure!(w.len() == count, "ffn_down_exps.scale has the wrong size");
            Ok(w)
        }
        None => Ok(vec![]),
    }
}

/// What makes each expert more likely to be chosen, without counting more then.
fn expert_lean(g: &Gguf, layer: usize, count: usize) -> Result<Vec<f32>> {
    let Some(t) = g.tensors.get(&format!("blk.{layer}.exp_probs_b.bias")) else {
        return Ok(vec![0.0; count]);
    };
    let w = g.floats(t)?;
    ensure!(w.len() == count, "exp_probs_b has the wrong size");
    Ok(w)
}

/// Which experts the tokens go to.
struct Picks {
    used: usize,
    /// Scores of all experts.
    scores: Buffer,
    picks: Buffer,
    groups: Buffer,
    sizes: Buffer,
    /// What the experts say.
    out: Buffer,
    /// Their gates and values, when both come from one matrix.
    both: Buffer,
}

/// Runs a step for every expert of each token.
fn times(mut op: Op, used: usize) -> Op {
    let inner = op.plan;
    op.plan = plan(move |t, at| inner(t * used, at));
    op.exact = true;
    op
}

// Keeps only so many layers on the card, for tests.
#[cfg(test)]
thread_local!(pub static ON_CARD: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) });

impl Model {
    /// `context` is the longest conversation, or 0 for the most that fits, but at
    /// least `least`.
    pub fn load(
        gpu: &mut Gpu,
        gguf: Gguf,
        context: usize,
        least: usize,
        offload: bool,
    ) -> Result<Self> {
        let memory = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let invalid = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let model = Self::build(gpu, gguf, context, least, offload);
        let invalid = pollster::block_on(invalid.pop());
        let full = pollster::block_on(memory.pop()).is_some();
        if model.is_err() || full || invalid.is_some() {
            let kept = model.err();
            gpu.settle()?;
            if full {
                bail!(
                    "it doesn't fit in the graphics card's memory. Close other models or pick a smaller one"
                );
            }
            return Err(match (invalid, kept) {
                (Some(e), _) => anyhow!("the graphics card refused the model: {e}"),
                (_, e) => e.unwrap_or(anyhow!("loading failed")),
            });
        }
        model
    }

    fn build(
        gpu: &mut Gpu,
        gguf: Gguf,
        context: usize,
        least: usize,
        offload: bool,
    ) -> Result<Self> {
        let most = if context == 0 { AUTO_MOST } else { context };
        let mut s = Shape::read(&gguf, most.max(least))?;
        let room = gpu.memory().map(|m| m.free as usize);
        // How many tokens need room for their attention scores.
        let quick = |l: &Layer| l.linear || gpu.attends(l.head / 4);
        let sinks = gguf.tensors.contains_key("blk.0.attn_sinks.weight");
        let at_once = match !sinks && s.layers.iter().all(quick) {
            true => 1,
            false => CHUNK,
        };
        if context == 0 {
            s.context = s.auto(&gguf, room, least, at_once);
        }
        gguf.read_ahead(&["blk.", "output", "token_embd", "rope"]);
        // Prompts are padded to a multiple of WIDE, so leave room past the end.
        // The cache is laid out in groups of 32.
        let slots = (s.context + WIDE).next_multiple_of(32);
        let most = |f: fn(&Layer) -> usize| s.layers.iter().map(f).max().unwrap_or(0);
        let q_most = most(|l| l.heads * l.head);
        let kv_most = most(|l| l.kv_heads * l.head);
        let (inner_most, heads_most) = (most(|l| l.inner.max(l.beside)), most(|l| l.heads));
        let extra = s.gemma.as_ref().map_or(0, |g| g.extra);
        let extras = extra * s.layers.len();

        let together = match s.experts.is_some() {
            true => MOST_EXPERTS,
            false => MOST,
        };
        let floats = |n: usize| gpu.buffer(together * n * 4);
        let (x, h, h2, out) = (
            floats(s.width),
            floats(s.width),
            floats(s.width),
            floats(q_most),
        );
        let (q, q2, k, v) = (
            floats(q_most),
            floats(q_most),
            floats(kv_most),
            floats(kv_most),
        );
        let (gate, up, gated) = (floats(inner_most), floats(inner_most), floats(inner_most));
        let scores = gpu.buffer(at_once * heads_most * slots * 4);
        let (extra_raw, extra_x) = (floats(extras), floats(extras));
        // Some files keep the experts' gates and values in one matrix.
        let joined = |i: usize| {
            let name = format!("blk.{i}.ffn_gate_up_exps.weight");
            gguf.tensors.contains_key(&name)
        };
        let any_joined = (0..s.layers.len()).any(joined);
        let mid = floats(s.width);
        let picks = s.experts.as_ref().map(|e| Picks {
            used: e.used,
            both: floats(if any_joined { e.used * e.inner * 2 } else { 4 }),
            scores: floats(e.count),
            picks: floats(e.used * 2),
            groups: floats(e.used * GROUP),
            sizes: gpu.sizes(),
            out: floats(e.used * s.width),
        });
        let last = gpu.buffer(s.width * 4);
        let last_normed = gpu.buffer(s.width * 4);
        let logits = gpu.buffer(s.vocab * 4);
        let reader = gpu.reader(s.vocab * 4);
        let turns = [false, true].map(|near| s.turns(&gguf, near));
        let [far_turns, near_turns] = turns;
        let far_turns = gpu.upload_floats(&far_turns?);
        let near_turns = gpu.upload_floats(&near_turns?);
        let unused = gpu.buffer(16);
        // A ring: tokens use the row of their position in it.
        let grid = s.grid.is_some();
        let places = gpu.buffer(BATCH * 16);
        let ones = gpu.upload_floats(&vec![1.0; most(|l| l.head)]);

        let has = |name: &str| gguf.tensors.contains_key(name);
        let widest = s.width.max(inner_most).max(q_most);
        let small = (
            gpu.buffer(together * widest),
            gpu.buffer(together * widest / 32 * 8),
        );
        let mut b = Builder {
            aside: false,
            places: vec![],
            fetches: vec![],
            hosts: HashMap::new(),
            work: Work::default(),
            gpu,
            g: &gguf,
            small,
            fine: false,
        };
        let (eps, is_gemma) = (s.eps, s.gemma.is_some());
        let even = s.gemma.as_ref().is_some_and(|g| g.even);

        // Gemma 4 gives every layer its own word vector: part from a table, part
        // worked out from the normal one.
        let mut opening = vec![];
        let mut table = None;
        if extra > 0 {
            let t = gguf.tensor("per_layer_token_embd.weight")?.clone();
            ensure!(
                t.cols() == extras && t.rows() == s.vocab,
                "per_layer_token_embd has the wrong size"
            );
            let e = Extra {
                table: t,
                scale: (extra as f32 / 2.0).sqrt(),
                words: b.gpu.buffer(together * extras * 4),
                x: b.gpu.buffer(together * s.width * 4),
            };
            let half = std::f32::consts::FRAC_1_SQRT_2;
            let w = gguf.tensor("per_layer_proj_norm.weight")?;
            ensure!(w.cols() == extra, "per_layer_proj_norm has the wrong size");
            let w: Vec<f32> = gguf.floats(w)?.iter().map(|v| v * half).collect();
            let w = b.gpu.upload_floats(&w);
            opening.push(b.shrink(&e.x, s.width));
            let proj = b.weight("per_layer_model_proj.weight", s.width, extras)?;
            opening.push(b.matmul(&proj, &e.x, &extra_raw));
            let (n, count) = ((extra / 4) as u32, s.layers.len() as u32);
            // The word vectors are scaled by the square root of the width.
            let eps = eps * s.width as f32;
            opening.push(b.op(
                Shader::Norm { spread: false },
                &[&extra_raw, &w, &extra_x],
                plan(move |t, _| {
                    (
                        [n, eps.to_bits(), 0, 0, 0, 0, 0, 0],
                        [t as u32 * count, 1, 1],
                    )
                }),
            ));
            opening.push(b.add(&extra_x, &e.words, extras, 1.0));
            table = Some(e);
        }

        // Qwen 3.5's layers with a running memory
        let mixed_most = match s.layers.iter().any(|l| l.linear) {
            true => most(Layer::mixed),
            false => 4,
        };
        let size = |n: usize| b.gpu.buffer(together * n * 4);
        let (mixed, mixed2) = (size(mixed_most), size(mixed_most));
        let (fade, fix, read) = (size(heads_most), size(heads_most), size(q_most));
        let (mut memories, mut kept) = (vec![], vec![]);

        // Layers that don't fit on the card wait in normal memory.
        // The processor runs them there, except for the small Gemmas, whose layers
        // need more.
        let lends = s.layers.iter().enumerate().any(|(i, l)| l.source != i);
        let able = cpu::able() && extra == 0 && !lends;
        let (sizes, rest) = s.sizes(&gguf, slots, able);
        let mut on_card = s.layers.len();
        if let Some(memory) = b.gpu.memory() {
            let scores = at_once * heads_most * slots * 4;
            let room = (memory.free as usize).saturating_sub(rest + scores + SPARE);
            on_card = fit(&sizes, room).with_context(|| {
                format!(
                    "the {} has too little free memory for it. Close other models or pick a smaller one",
                    b.gpu.name
                )
            })?;
        }
        #[cfg(test)]
        if let Some(n) = ON_CARD.get() {
            on_card = n;
        }
        ensure!(
            offload || on_card == s.layers.len(),
            "it doesn't fit in the free memory of the {}. Close other models, pick a smaller one, or turn on offloading to keep part of it in normal memory",
            b.gpu.name
        );
        let in_ram: usize = sizes[on_card..].iter().flatten().sum();
        if let Some(free) = free_ram() {
            let words = gguf.tensor("token_embd.weight")?;
            if in_ram > 0 && in_ram + words.bytes() + (2 << 30) <= free as usize {
                gguf.keep(words)?;
            }
            let gb = |n: usize| n as f64 / 1e9;
            ensure!(
                in_ram + (1 << 30) <= free as usize,
                "it needs {:.1} GB of normal memory next to the graphics card's, and only {:.1} GB is free. Close other programs or pick a smaller model",
                gb(in_ram),
                gb(free as usize)
            );
        }
        let mut fetches = vec![];

        let (mut cpu_layers, mut states) = (vec![], vec![]);
        let (mut layers, mut fills) = (vec![], vec![]);
        let mut caches: Vec<(Buffer, Buffer)> = vec![];
        for (i, l) in s.layers.iter().enumerate() {
            let name = |n: &str| format!("blk.{i}.{n}");
            b.aside = i >= on_card;
            b.places.iter_mut().for_each(|(_, used)| *used = false);
            let (q_width, kv_width) = (l.heads * l.head, l.kv_heads * l.head);
            let (n4, heads, kv_heads) = ((l.head / 4) as u32, l.heads as u32, l.kv_heads as u32);
            let (slots32, share, window) = (slots as u32, heads / kv_heads, l.window as u32);
            let turns = if l.near { &near_turns } else { &far_turns };
            let half = (turns.size() / 16) as u32 / if grid { 3 } else { 1 };
            // Gemma 4's norms already keep the scores in range.
            let scale = match even {
                true => 1.0f32,
                false => s.stretch / (l.head as f32).sqrt(),
            };
            let tall = s.tall.to_bits();
            let head_plan = move |count: u32| {
                plan(move |t, At { pos, .. }| {
                    (
                        [n4, count, pos as u32, slots32, eps.to_bits(), half, tall, 0],
                        [t as u32, count, 1],
                    )
                })
            };
            let look = move |t: usize, At { pos, end }: At| {
                let ahead = if end.is_some() { AHEAD } else { 0 };
                [
                    n4,
                    heads,
                    pos as u32,
                    slots32,
                    end.unwrap_or(pos + t) as u32,
                    share,
                    scale.to_bits(),
                    window | ahead,
                ]
            };
            let heads_shader = |rotate, norm, cache| Shader::Heads {
                rotate,
                norm,
                cache,
                grid: grid && rotate != Rotate::None,
            };
            let mut ops = vec![];
            let mut fill = 0;

            // Attention
            let w = b.vector(&name("attn_norm.weight"), s.width)?;
            ops.push(b.norm(true, [&x, &w, &h], s.width, eps));
            ops.push(b.shrink(&h, s.width));
            let turn_conv = |part: &str, row: usize, n: usize| {
                // The file has the numbers for each value together.
                let t = gguf.tensor(&name(part))?;
                ensure!(
                    t.cols() == n && t.rows() == row,
                    "{part} has the wrong size"
                );
                let w = gguf.floats(t)?;
                let turned = (0..n * row).map(|i| w[i % row * n + i / row]);
                anyhow::Ok(turned.collect::<Vec<f32>>())
            };
            let fused = !l.linear && has(&name("attn_qkv.weight"));
            let mut state = [unused.clone(), unused.clone()];
            if l.linear {
                let apart = b.aside && able;
                let mut keep = |b: &mut Builder, bytes: usize| {
                    if apart {
                        return b.place(bytes);
                    }
                    let pair = (b.gpu.buffer(bytes), b.gpu.buffer(bytes));
                    memories.push(pair.clone());
                    pair.0
                };
                state = l.memory().map(|n| keep(&mut b, n));
                if apart {
                    states.push(state.clone());
                }
            }
            let [memory, rows] = &state;
            if l.kept > 0 {
                let w = b.weight(&name("shortconv.in_proj.weight"), s.width, 3 * s.width)?;
                ops.push(b.matmul(&w, &h, &mixed));
                let w = turn_conv("shortconv.conv.weight", s.width, l.kept + 1)?;
                let w = b.gpu.upload_floats(&w);
                let (row4, kept) = ((s.width / 4) as u32, l.kept as u32);
                let mut op = b.op(
                    Shader::Short,
                    &[&mixed, &w, memory, &out],
                    plan(move |t, _| {
                        (
                            [row4, t as u32, kept, 0, 0, 0, 0, 0],
                            [row4.div_ceil(64), 1, 1],
                        )
                    }),
                );
                op.exact = true;
                ops.push(op);
                caches.push((unused.clone(), unused.clone()));
            } else if l.linear {
                let row = l.mixed();
                for (part, to, width) in [
                    ("attn_qkv", &mixed, row),
                    ("attn_gate", &q, q_width),
                    ("ssm_alpha", &fade, l.heads),
                    ("ssm_beta", &fix, l.heads),
                ] {
                    let w = b.weight(&name(&format!("{part}.weight")), s.width, width)?;
                    ops.push(b.matmul(&w, &h, to));
                }

                let w = turn_conv("ssm_conv1d.weight", row, 4)?;
                let w = b.gpu.upload_floats(&w);
                let row4 = (row / 4) as u32;
                let mut op = b.op(
                    Shader::Conv,
                    &[&mixed, &w, rows, &mixed2],
                    plan(move |t, _| {
                        (
                            [row4, t as u32, 0, 0, 0, 0, 0, 0],
                            [row4.div_ceil(64), 1, 1],
                        )
                    }),
                );
                op.exact = true;
                ops.push(op);
                let shrink = 1.0 / (l.head as f32).sqrt();
                ops.push(b.op(
                    Shader::Unit,
                    &[&mixed2],
                    plan(move |t, _| {
                        (
                            [n4, row4, kv_heads, eps.to_bits(), shrink.to_bits(), 0, 0, 0],
                            [2 * kv_heads, t as u32, 1],
                        )
                    }),
                ));
                let mut rates = gguf.floats(gguf.tensor(&name("ssm_a"))?)?;
                rates.extend(gguf.floats(gguf.tensor(&name("ssm_dt.bias"))?)?);
                ensure!(rates.len() == 2 * l.heads, "ssm_a has the wrong size");
                let rates = b.gpu.upload_floats(&rates);
                let buffers = [&mixed2, &fade, &fix, &rates, memory, &read];
                let wide = b.gpu.deltas(n4 as usize);
                let mut op = b.op(
                    Shader::Delta,
                    &buffers,
                    plan(move |t, _| {
                        let columns = if wide && t > 1 { COLUMNS as u32 } else { 64 };
                        (
                            [n4, row4, kv_heads, heads, t as u32, 0, 0, 0],
                            [(n4 * 4).div_ceil(columns), heads, 1],
                        )
                    }),
                );
                if wide {
                    let pipe = b.gpu.shader(Shader::DeltaWide);
                    let bind = b.gpu.bind(&pipe, &buffers);
                    op.many = Some((pipe, bind));
                }
                op.exact = true;
                ops.push(op);
                let w = b.vector(&name("ssm_norm.weight"), l.head)?;
                ops.push(b.op(
                    Shader::Norm { spread: false },
                    &[&read, &w, &q2],
                    plan(move |t, _| {
                        (
                            [n4, eps.to_bits(), 0, 0, 0, 0, 0, 0],
                            [t as u32 * heads, 1, 1],
                        )
                    }),
                ));
                let act = Shader::Gate { gelu: false };
                ops.push(b.each(act, &[&q, &q2, &out], q_width, [0, 0]));
                caches.push((unused.clone(), unused.clone()));
            } else {
                let mut parts = vec![("q", &q, q_width)];
                if l.source == i {
                    parts.extend([("k", &k, kv_width), ("v", &v, kv_width)]);
                }
                let doubled = gguf
                    .tensor(&name("attn_q.weight"))
                    .is_ok_and(|t| t.rows() == 2 * q_width);
                for (part, to, width) in parts {
                    if part == "q" && doubled {
                        // Each head's queries are followed by its output gate.
                        let mut half = |second: bool| {
                            let part = move |r: usize| (r / l.head % 2 == 1) == second;
                            b.weight_part(&name("attn_q.weight"), s.width, 2 * q_width, part)
                        };
                        let (queries, gates) = (half(false)?, half(true)?);
                        ops.push(b.matmul(&queries, &h, to));
                        ops.push(b.matmul(&gates, &h, &read));
                        continue;
                    }
                    if part == "v" && !fused && !has(&name("attn_v.weight")) {
                        continue;
                    }
                    let w = if fused {
                        // Phi has all three in one matrix.
                        let first = match part {
                            "q" => 0,
                            "k" => q_width,
                            _ => q_width + kv_width,
                        };
                        let own = move |r: usize| (first..first + width).contains(&r);
                        let all = q_width + 2 * kv_width;
                        b.weight_part(&name("attn_qkv.weight"), s.width, all, own)?
                    } else {
                        b.weight(&name(&format!("attn_{part}.weight")), s.width, width)?
                    };
                    ops.push(b.matmul(&w, &h, to));
                    let bias = name(&format!("attn_{part}.bias"));
                    if has(&bias) {
                        let w = b.vector(&bias, width)?;
                        ops.push(b.each(Shader::Bias, &[to, &w], width, [0, 0]));
                    }
                }
                let head_norm = |b: &Builder, part: &str| match s.query_norm {
                    true => b.vector(&name(&format!("attn_{part}_norm.weight")), l.head),
                    false => Ok(unused.clone()),
                };
                let w = head_norm(&b, "q")?;
                // The last buffer is only for a grid.
                let used = if grid { 5 } else { 4 };
                ops.push(b.op(
                    heads_shader(s.rotate, s.query_norm, false),
                    &[&q, turns, &w, &q2, &places][..used],
                    head_plan(heads),
                ));
                if l.source == i {
                    let apart = b.aside && able;
                    let mut cache = || match apart {
                        true => b.place(kv_width * slots * 2),
                        false => b.gpu.buffer(kv_width * slots * 2),
                    };
                    caches.push((cache(), cache()));
                    let (k_cache, v_cache) = &caches[i];
                    if apart {
                        states.push([k_cache.clone(), v_cache.clone()]);
                    } else {
                        let heads = [l.kv_heads, l.head];
                        kept.extend([k_cache, v_cache].map(|c| (c.clone(), heads)));
                    }
                    let w = head_norm(&b, "k")?;
                    ops.push(b.op(
                        heads_shader(s.rotate, s.query_norm, true),
                        &[&k, turns, &w, k_cache, &places][..used],
                        head_plan(kv_heads),
                    ));
                    let w = if even { &ones } else { &unused };
                    // Some Gemma layers look up the keys themselves.
                    let v = match fused || has(&name("attn_v.weight")) {
                        true => &v,
                        false if is_gemma => &k,
                        false => bail!("the model has no {}", name("attn_v.weight")),
                    };
                    ops.push(b.op(
                        heads_shader(Rotate::None, even, true),
                        &[v, turns, w, v_cache],
                        head_plan(kv_heads),
                    ));
                    fill = ops.len();
                }
                let (k_cache, v_cache) = &caches[l.source];
                let eased = has(&name("attn_gate.weight"));
                if eased {
                    let w = b.weight(&name("attn_gate.weight"), s.width, l.heads)?;
                    ops.push(b.matmul(&w, &h, &fade));
                }
                let sinks = name("attn_sinks.weight");
                let sinks = match has(&sinks) {
                    true => Some(b.vector(&sinks, l.heads)?),
                    false => None,
                };
                let parts = Heads {
                    q: &q2,
                    caches: [k_cache, v_cache],
                    scores: &scores,
                    sinks: sinks.as_ref(),
                    out: &out,
                    n4,
                    heads,
                    soft: s.soft.to_bits(),
                };
                ops.extend(b.attend(parts, look));
                if doubled {
                    ops.push(b.each(Shader::Sift, &[&out, &read], q_width, [0, 0]));
                }
                if eased {
                    ops.push(b.each(Shader::Ease, &[&out, &fade], q_width, [n4, heads]));
                }
            }
            let last_part = match l.linear {
                true if l.kept > 0 => "shortconv.out_proj.weight",
                true => "ssm_out.weight",
                false => "attn_output.weight",
            };
            let w = b.weight(&name(last_part), q_width, s.width)?;
            ops.push(b.shrink(&out, q_width));
            ops.push(b.matmul(&w, &out, &h));
            let out_bias = name("attn_output.bias");
            if has(&out_bias) {
                let w = b.vector(&out_bias, s.width)?;
                ops.push(b.each(Shader::Bias, &[&h, &w], s.width, [0, 0]));
            }
            // Gemma and LFM3 norm what each part adds, too.
            let settle =
                |b: &mut Builder, ops: &mut Vec<Op>, of: &Buffer, norm: &str, scale: f32| {
                    let mut from = of;
                    if s.after {
                        let w = b.vector(&name(norm), s.width)?;
                        ops.push(b.norm(false, [of, &w, &h2], s.width, eps));
                        from = &h2;
                    }
                    ops.push(b.add(&x, from, s.width, scale));
                    anyhow::Ok(())
                };
            settle(&mut b, &mut ops, &h, "post_attention_norm.weight", 1.0)?;

            // Feed-forward
            let layer_scale = match gguf.tensor(&name("layer_output_scale.weight")) {
                Ok(t) if is_gemma => gguf.floats(t)?[0],
                _ => 1.0,
            };
            let before = match has(&name("ffn_norm.weight")) {
                true => "ffn_norm.weight",
                false => "post_attention_norm.weight",
            };
            let w = b.vector(&name(before), s.width)?;
            ops.push(b.norm(true, [&x, &w, &h], s.width, eps));
            ops.push(b.shrink(&h, s.width));
            if let (true, Some(e), Some(picks)) = (l.split, &s.experts, &picks) {
                let joined = joined(i);
                if l.beside > 0 {
                    // What every token goes through, whichever experts it gets.
                    let part = |n: &str| match is_gemma {
                        true => name(&format!("ffn_{n}.weight")),
                        false => name(&format!("ffn_{n}_shexp.weight")),
                    };
                    for (n, to) in [("gate", &gate), ("up", &up)] {
                        let w = b.weight(&part(n), s.width, l.beside)?;
                        ops.push(b.matmul(&w, &h, to));
                    }
                    let act = Shader::Gate { gelu: is_gemma };
                    ops.push(b.each(act, &[&gate, &up, &gated], l.beside, [0, 0]));
                    ops.push(b.shrink(&gated, l.beside));
                    let w = b.weight(&part("down"), l.beside, s.width)?;
                    let to = if is_gemma { &h2 } else { &mid };
                    ops.push(b.matmul(&w, &gated, to));
                    if is_gemma {
                        let w = b.vector(&name("post_ffw_norm_1.weight"), s.width)?;
                        ops.push(b.norm(false, [&h2, &w, &mid], s.width, eps));
                        // The choice of experts has a norm of its own.
                        let w = b.gpu.upload_floats(&router_norm(&gguf, i, s.width)?);
                        ops.push(b.norm(true, [&x, &w, &h], s.width, eps));
                    } else {
                        let w = b.vector(&part("gate_inp"), s.width)?;
                        let n4 = (s.width / 4) as u32;
                        ops.push(b.op(
                            Shader::Lead,
                            &[&h, &w, &mid],
                            plan(move |t, _| ([n4, 0, 0, 0, 0, 0, 0, 0], [t as u32, 1, 1])),
                        ));
                    }
                    ops.push(b.shrink(&h, s.width));
                }
                let w = b.weight(&name("ffn_gate_inp.weight"), s.width, e.count)?;
                ops.push(b.matmul(&w, &h, &picks.scores));
                let bias = name("ffn_gate_inp.bias");
                if has(&bias) {
                    let w = b.vector(&bias, e.count)?;
                    ops.push(b.each(Shader::Bias, &[&picks.scores, &w], e.count, [0, 0]));
                }
                let (used, count) = (e.used, e.count as u32);
                let lean = b.gpu.upload_floats(&expert_lean(&gguf, i, e.count)?);
                let (choice, buffers) = match e.alone {
                    true => (
                        Shader::Choose { used },
                        vec![&picks.scores, &lean, &picks.picks],
                    ),
                    false => (Shader::Pick { used }, vec![&picks.scores, &picks.picks]),
                };
                let mut op = b.op(
                    choice,
                    &buffers,
                    plan(move |t, _| ([count, 0, 0, 0, 0, 0, 0, 0], [t as u32, 1, 1])),
                );
                op.exact = true;
                ops.push(op);
                let scales = expert_scales(&gguf, i, e.count)?;
                if !scales.is_empty() {
                    let w = b.gpu.upload_floats(&scales);
                    let used = used as u32;
                    ops.push(b.op(
                        Shader::Rate,
                        &[&picks.picks, &w],
                        plan(move |t, _| {
                            let all = t as u32 * used;
                            ([all, 0, 0, 0, 0, 0, 0, 0], [all.div_ceil(64), 1, 1])
                        }),
                    ));
                }
                let first = if joined { 2 * e.inner } else { e.inner };
                let groups = [(first, s.width), (s.width, e.inner)].map(|(rows, cols)| {
                    let steps = b.gpu.sweeps(cols / 32).map_or(1, |[_, steps]| steps);
                    rows.div_ceil(ROWS * steps) as u32
                });
                let mut op = b.op(
                    Shader::Group,
                    &[&picks.picks, &picks.groups, &picks.sizes],
                    plan(move |t, _| {
                        let all = (t * used) as u32;
                        ([all, groups[0], groups[1], 0, 0, 0, 0, 0], [1; 3])
                    }),
                );
                op.exact = true;
                op.many = op.one.take();
                ops.push(op);
                if l.beside > 0 && is_gemma {
                    let w = b.vector(&name("pre_ffw_norm_2.weight"), s.width)?;
                    ops.push(b.norm(true, [&x, &w, &h], s.width, eps));
                    ops.push(b.shrink(&h, s.width));
                }
                let mut parts = match joined {
                    true => vec![("gate_up", [s.width, 2 * e.inner], &h, &picks.both)],
                    false => vec![
                        ("gate", [s.width, e.inner], &h, &gate),
                        ("up", [s.width, e.inner], &h, &up),
                    ],
                };
                parts.push(("down", [e.inner, s.width], &gated, &picks.out));
                for (part, [cols, rows], x, y) in parts {
                    let down = part == "down";
                    if down {
                        let gelu = is_gemma;
                        let (act, buffers) = match (e.swish, joined) {
                            (true, _) => (Shader::Swish, vec![&gate, &up, &gated]),
                            (_, true) => (Shader::Halves { gelu }, vec![&picks.both, &gated]),
                            _ => (Shader::Gate { gelu }, vec![&gate, &up, &gated]),
                        };
                        let op = b.each(act, &buffers, e.inner, [0, 0]);
                        ops.push(times(op, used));
                        ops.push(times(b.shrink(&gated, e.inner), used));
                    }
                    let file = name(&format!("ffn_{part}_exps.weight"));
                    let w = b.weight(&file, cols, rows * e.count)?;
                    let share = if down { 1 } else { used };
                    ops.push(b.picked(&w, [rows, share], [x, y], picks, down));
                    let bias = name(&format!("ffn_{part}_exps.bias"));
                    if has(&bias) {
                        let w = b.gpu.upload_floats(&gguf.floats(gguf.tensor(&bias)?)?);
                        ensure!(
                            w.size() == (rows * e.count * 4) as u64,
                            "{bias} has the wrong size"
                        );
                        let op = b.each(Shader::PickBias, &[y, &w, &picks.picks], rows, [0, 0]);
                        ops.push(times(op, used));
                    }
                }
                let merge = Shader::Merge { used };
                ops.push(b.each(merge, &[&picks.out, &picks.picks, &h], s.width, [0, 0]));
                if l.beside > 0 {
                    let mut from = &h;
                    if is_gemma {
                        let w = b.vector(&name("post_ffw_norm_2.weight"), s.width)?;
                        ops.push(b.norm(false, [&h, &w, &h2], s.width, eps));
                        from = &h2;
                    }
                    ops.push(b.add(&mid, from, s.width, 1.0));
                }
            } else {
                for (part, to) in [("gate", &gate), ("up", &up)] {
                    let w = if has(&name("ffn_gate.weight")) {
                        b.weight(&name(&format!("ffn_{part}.weight")), s.width, l.inner)?
                    } else {
                        // Phi has both in one matrix, the gate first.
                        let own = |r: usize| (r < l.inner) == (part == "gate");
                        b.weight_part(&name("ffn_up.weight"), s.width, 2 * l.inner, own)?
                    };
                    ops.push(b.matmul(&w, &h, to));
                }
                let act = Shader::Gate { gelu: is_gemma };
                ops.push(b.each(act, &[&gate, &up, &gated], l.inner, [0, 0]));
                let w = b.weight(&name("ffn_down.weight"), l.inner, s.width)?;
                ops.push(b.shrink(&gated, l.inner));
                ops.push(b.matmul(&w, &gated, &h));
            }
            let now = if extra > 0 { 1.0 } else { layer_scale };
            let from = if l.beside > 0 { &mid } else { &h };
            settle(&mut b, &mut ops, from, "post_ffw_norm.weight", now)?;

            // Gemma 4's word vector for this layer
            if extra > 0 {
                ops.push(b.each(Shader::Spread, &[&x, &h], s.width, [0, 0]));
                ops.push(b.shrink(&h, s.width));
                let w = b.weight(&name("inp_gate.weight"), s.width, extra)?;
                ops.push(b.matmul(&w, &h, &gate));
                let place = [(extras / 4) as u32, (i * extra / 4) as u32];
                ops.push(b.each(Shader::Mix, &[&gate, &extra_x, &gated], extra, place));
                ops.push(b.shrink(&gated, extra));
                let w = b.weight(&name("proj.weight"), extra, s.width)?;
                ops.push(b.matmul(&w, &gated, &h));
                settle(&mut b, &mut ops, &h, "post_norm.weight", layer_scale)?;
            }
            layers.push(ops);
            fills.push(fill);
            fetches.push(std::mem::take(&mut b.fetches));

            if b.aside && able {
                let floats = |n: &str| gguf.floats(gguf.tensor(&name(n))?);
                let maybe = |n: &str| if has(&name(n)) { floats(n) } else { Ok(vec![]) };
                let norm = |n: &str| if s.query_norm { floats(n) } else { Ok(vec![]) };
                let bytes = match l.linear {
                    true => l.memory(),
                    false => [kv_width * slots * 2; 2],
                };
                let look = if l.kept > 0 {
                    cpu::Look::Short(cpu::Short {
                        mixed: b.host("shortconv.in_proj.weight")?,
                        conv: turn_conv("shortconv.conv.weight", s.width, l.kept + 1)?,
                    })
                } else if l.linear {
                    let mut rates = floats("ssm_a")?;
                    rates.extend(floats("ssm_dt.bias")?);
                    cpu::Look::Memory(cpu::Running {
                        mixed: b.host("attn_qkv.weight")?,
                        gate: b.host("attn_gate.weight")?,
                        fade: b.host("ssm_alpha.weight")?,
                        fix: b.host("ssm_beta.weight")?,
                        conv: turn_conv("ssm_conv1d.weight", l.mixed(), 4)?,
                        rates,
                        norm: floats("ssm_norm.weight")?,
                    })
                } else {
                    cpu::Look::Back(cpu::Attention {
                        q: b.host(if fused {
                            "attn_qkv.weight"
                        } else {
                            "attn_q.weight"
                        })?,
                        sift: b.hosts.remove("attn_q.weight+"),
                        ease: b.hosts.remove("attn_gate.weight"),
                        k: b.host(if fused {
                            "attn_qkv.weight+"
                        } else {
                            "attn_k.weight"
                        })?,
                        v: b.hosts.remove(match fused {
                            true => "attn_qkv.weight++",
                            false => "attn_v.weight",
                        }),
                        bias: [
                            maybe("attn_q.bias")?,
                            maybe("attn_k.bias")?,
                            maybe("attn_v.bias")?,
                        ],
                        norms: [norm("attn_q_norm.weight")?, norm("attn_k_norm.weight")?],
                        sinks: maybe("attn_sinks.weight")?,
                        window: l.window,
                        near: l.near,
                        even,
                        scale,
                        soft: s.soft,
                        tall: s.tall,
                    })
                };
                let experts = match s.experts.as_ref().filter(|_| l.split) {
                    None => None,
                    Some(e) => Some(cpu::Experts {
                        router: b.host("ffn_gate_inp.weight")?,
                        router_bias: maybe("ffn_gate_inp.bias")?,
                        lean: match e.alone {
                            true => Some(expert_lean(&gguf, i, e.count)?),
                            false => None,
                        },
                        used: e.used,
                        bias: [
                            maybe("ffn_gate_exps.bias")?,
                            maybe("ffn_up_exps.bias")?,
                            maybe("ffn_down_exps.bias")?,
                        ],
                        swish: e.swish,
                        joined: joined(i),
                        scales: expert_scales(&gguf, i, e.count)?,
                        beside: match (l.beside, is_gemma) {
                            (0, _) => None,
                            (_, true) => Some(cpu::Beside {
                                gate: b.host("ffn_gate.weight")?,
                                up: b.host("ffn_up.weight")?,
                                down: b.host("ffn_down.weight")?,
                                lead: vec![],
                                norms: Some([
                                    router_norm(&gguf, i, s.width)?,
                                    floats("pre_ffw_norm_2.weight")?,
                                    floats("post_ffw_norm_1.weight")?,
                                    floats("post_ffw_norm_2.weight")?,
                                ]),
                            }),
                            _ => Some(cpu::Beside {
                                gate: b.host("ffn_gate_shexp.weight")?,
                                up: b.host("ffn_up_shexp.weight")?,
                                down: b.host("ffn_down_shexp.weight")?,
                                lead: floats("ffn_gate_inp_shexp.weight")?,
                                norms: None,
                            }),
                        },
                    }),
                };
                let both = b.hosts.remove("ffn_up.weight+");
                let mut inner = |part: &str| match (l.split, &s.experts) {
                    (true, Some(e)) => b.host(&format!("ffn_{part}_exps.weight")).map(|h| Host {
                        parts: e.count,
                        ..h
                    }),
                    _ => b.host(&format!("ffn_{part}.weight")),
                };
                let (gate, up) = match experts.as_ref().is_some_and(|e| e.joined) {
                    true => (inner("gate_up")?, None),
                    false if !l.split && !has(&name("ffn_gate.weight")) => (inner("up")?, both),
                    false => (inner("gate")?, Some(inner("up")?)),
                };
                let down = inner("down")?;
                let gemma = match s.after {
                    true => Some(cpu::Gemma {
                        after: [
                            floats("post_attention_norm.weight")?,
                            floats("post_ffw_norm.weight")?,
                        ],
                        scale: layer_scale,
                        gelu: is_gemma,
                    }),
                    false => None,
                };
                cpu_layers.push(cpu::Layer {
                    look,
                    heads: l.heads,
                    kv_heads: l.kv_heads,
                    head: l.head,
                    before: floats("attn_norm.weight")?,
                    out: b.host(last_part)?,
                    out_bias: maybe("attn_output.bias")?,
                    middle: floats(before)?,
                    gemma,
                    experts,
                    gate,
                    up,
                    down,
                    state: bytes.map(|n| vec![0; n / 4]),
                    saved: bytes.map(|n| if l.linear { vec![0; n / 4] } else { vec![] }),
                });
            }
            b.hosts.clear();
        }
        b.aside = false;
        let mut deep = vec![];
        for _ in 0..s.deep {
            let more = b.gpu.buffer(together * s.width * 4);
            let op = b.add(&x, &more, s.width, 1.0);
            deep.push((more, op));
        }

        // LFM 2.5 has another name for it.
        let norm = match has("output_norm.weight") {
            true => "output_norm.weight",
            false => "token_embd_norm.weight",
        };
        let w = b.vector(norm, s.width)?;
        let mut ending = vec![b.norm(true, [&last, &w, &last_normed], s.width, eps)];
        let output = match has("output.weight") {
            true => "output.weight",
            false => "token_embd.weight",
        };
        let w = b.weight(output, s.width, s.vocab)?;
        ending.push(b.matmul(&w, &last_normed, &logits));

        let embed = gguf.tensor("token_embd.weight")?.clone();
        ensure!(embed.cols() == s.width, "token_embd has the wrong size");
        let cpu = match cpu_layers.is_empty() {
            true => None,
            false => {
                let turns = [s.turns(&gguf, false)?, s.turns(&gguf, true)?];
                Some(Cpu::new(cpu_layers, s.rotate, turns, grid, s.eps, slots)?)
            }
        };
        // Room for the groups of positions that one batch can touch.
        let mut largest = 16;
        for l in s.layers[on_card..].iter().filter(|_| cpu.is_some()) {
            let [a, b] = match l.linear {
                true => l.memory(),
                false => [l.kv_heads * l.head * (BATCH + 64) * 2; 2],
            };
            largest = largest.max(a + b);
        }
        let batch = if cpu.is_some() { BATCH } else { 4 };
        gpu.sent()?;
        Ok(Self {
            cpu,
            scene: vec![],
            places,
            deep,
            fills,
            states,
            between: gpu.buffer(batch * s.width * 4),
            vector_reader: gpu.reader(s.width * 4),
            state_reader: gpu.reader(largest),
            at_once,
            together,
            sent: None,
            guess: None,
            ahead: None,
            ahead_reader: gpu.reader(s.width * 4),
            pace: [0.0; 2],
            shape: s,
            embed,
            extra: table,
            gguf,
            opening,
            layers,
            fetches,
            on_card,
            in_ram: in_ram as u64,
            memories,
            kept,
            ending,
            x,
            last,
            logits,
            reader,
        })
    }
    /// How many layers are on the card, and how many there are.
    pub fn layers(&self) -> [usize; 2] {
        [self.on_card, self.layers.len()]
    }

    /// Whether it has running memories, which can't simply go back a few tokens.
    pub fn has_memory(&self) -> bool {
        self.shape.layers.iter().any(|l| l.linear)
    }

    /// How many tokens `run` takes at most.
    pub fn batch(&self) -> usize {
        match self.cpu {
            Some(_) => BATCH,
            None => self.together,
        }
    }

    /// How many tokens fit into one go when attention looks at `end` positions.
    fn piece(&self, end: usize) -> usize {
        #[cfg(test)]
        if let Ok(n) = std::env::var("ENGINE_PIECE") {
            return n.parse().unwrap();
        }
        if self.at_once == 1 {
            return self.together;
        }
        let slots = (self.shape.context + WIDE).next_multiple_of(32);
        let n = CHUNK * slots / end.next_multiple_of(WIDE);
        (n / WIDE * WIDE).clamp(CHUNK, self.together)
    }

    /// The running memories that the processor keeps, each with its saved copy.
    fn running(&mut self) -> impl Iterator<Item = (&mut Vec<u32>, &mut Vec<u32>)> {
        let layers = self.cpu.iter_mut().flat_map(|c| &mut c.layers);
        layers
            .filter(|l| !matches!(l.look, cpu::Look::Back(_)))
            .flat_map(|l| l.state.iter_mut().zip(&mut l.saved))
    }

    fn copy_memory(&self, gpu: &Gpu, f: impl Fn(&mut wgpu::CommandEncoder, &Buffer, &Buffer)) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for (now, saved) in &self.memories {
            f(&mut enc, now, saved);
        }
        gpu.queue.submit([enc.finish()]);
    }
    pub fn save_memory(&mut self, gpu: &Gpu) {
        self.running()
            .for_each(|(now, saved)| saved.copy_from_slice(now));
        self.copy_memory(gpu, |enc, now, saved| {
            enc.copy_buffer_to_buffer(now, 0, saved, 0, now.size())
        });
    }
    pub fn restore_memory(&mut self, gpu: &Gpu) {
        self.running()
            .for_each(|(now, saved)| now.copy_from_slice(saved));
        self.copy_memory(gpu, |enc, now, saved| {
            enc.copy_buffer_to_buffer(saved, 0, now, 0, now.size())
        });
    }
    pub fn clear_memory(&mut self, gpu: &Gpu) {
        self.running().for_each(|(now, _)| now.fill(0));
        self.copy_memory(gpu, |enc, now, _| enc.clear_buffer(now, 0, None));
    }

    /// Whether a new conversation can take over the beginning of another one.
    pub fn shares(&self) -> bool {
        self.cpu.is_none()
    }

    /// Bytes it takes to remember a conversation of this length.
    pub fn remembers(&self, len: usize) -> usize {
        let own = self.shape.layers.iter().enumerate();
        own.filter(|(i, l)| l.source == *i)
            .map(|(_, l)| match l.linear {
                true => l.memory().iter().sum::<usize>() * 2,
                false => l.kv_heads * l.head * 4 * len.next_multiple_of(32),
            })
            .sum()
    }

    /// Copies keys and values of the positions between the card and `away`.
    fn carry(&self, enc: &mut wgpu::CommandEncoder, away: &Away, range: [usize; 2], out: bool) {
        let slots = (self.shape.context + WIDE).next_multiple_of(32);
        let [from, to] = range;
        for ((cache, [heads, head]), page) in self.kept.iter().zip(&away.pages) {
            let each = head * 2;
            for h in 0..*heads {
                let here = ((h * slots + from) * each) as u64;
                let there = ((h * away.room + from) * each) as u64;
                let len = ((to - from) * each) as u64;
                match out {
                    true => enc.copy_buffer_to_buffer(cache, here, page, there, len),
                    false => enc.copy_buffer_to_buffer(page, there, cache, here, len),
                }
            }
        }
        for ((now, saved), theirs) in self.memories.iter().zip(&away.memories) {
            for (here, there) in [now, saved].into_iter().zip(theirs) {
                match out {
                    true => enc.copy_buffer_to_buffer(here, 0, there, 0, here.size()),
                    false => enc.copy_buffer_to_buffer(there, 0, here, 0, here.size()),
                }
            }
        }
    }

    /// Sets aside what it remembers of a conversation of `len` tokens. The card
    /// still holds the same.
    pub fn put_away(&mut self, gpu: &Gpu, away: &mut Away, len: usize) -> Result<()> {
        self.ahead = None;
        self.guess = None;
        let slots = (self.shape.context + WIDE).next_multiple_of(32);
        let to = len.next_multiple_of(32).min(slots);
        let full = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        if to > away.room {
            let room = (to + to / 4).next_multiple_of(256).min(slots);
            let page =
                |(_, [heads, head]): &(Buffer, [usize; 2])| gpu.aside(heads * head * 2 * room);
            away.pages = self.kept.iter().map(page).collect();
            (away.room, away.right) = (room, 0);
        }
        if away.memories.is_empty() {
            let pair = |(now, _): &(Buffer, Buffer)| [0, 1].map(|_| gpu.aside(now.size() as usize));
            away.memories = self.memories.iter().map(pair).collect();
        }
        ensure!(
            pollster::block_on(full.pop()).is_none(),
            "there is too little normal memory free for several chats at once"
        );
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let from = (away.right / 32 * 32).min(to);
        if from < to || !self.memories.is_empty() {
            self.carry(&mut enc, away, [from, to], true);
        }
        gpu.queue.submit([enc.finish()]);
        away.right = len;
        away.bytes = self.remembers(len.max(away.room));
        let layers = self.cpu.iter_mut().flat_map(|c| &mut c.layers);
        away.shared = layers
            .map(|l| [std::mem::take(&mut l.state), std::mem::take(&mut l.saved)])
            .collect();
        Ok(())
    }

    /// Puts what was set aside on the card, and leaves it there too.
    pub fn copy_back(&self, gpu: &Gpu, away: &Away, len: usize) {
        let to = len.next_multiple_of(32).min(away.room);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        if to > 0 || !self.memories.is_empty() {
            self.carry(&mut enc, away, [0, to], false);
        }
        gpu.queue.submit([enc.finish()]);
    }

    pub fn bring_back(&mut self, gpu: &Gpu, away: &mut Away, len: usize) {
        self.ahead = None;
        self.guess = None;
        self.copy_back(gpu, away, len);
        let layers = self.cpu.iter_mut().flat_map(|c| &mut c.layers);
        for (l, [state, saved]) in layers.zip(away.shared.drain(..)) {
            (l.state, l.saved) = (state, saved);
        }
    }

    /// Gives the processor's layers a clean memory after `put_away`.
    pub fn start_empty(&mut self) {
        let slots = (self.shape.context + WIDE).next_multiple_of(32);
        let layers = self.cpu.iter_mut().flat_map(|c| &mut c.layers);
        for (l, own) in layers.zip(&self.shape.layers[self.on_card..]) {
            let sizes = match own.linear {
                true => own.memory(),
                false => [own.kv_heads * own.head * slots * 2; 2],
            };
            l.state = sizes.map(|n| vec![0; n / 4]);
            l.saved = sizes.map(|n| if own.linear { vec![0; n / 4] } else { vec![] });
        }
    }

    /// Runs tokens that start at position `pos`. Returns the scores for the
    /// token after the last one, when asked.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos: usize,
        want: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "bad chunk");
        ensure!(
            pos + tokens.len() <= self.shape.context,
            "the context is full"
        );
        let piece = self.piece(pos + tokens.len());
        if self.scene.iter().any(|p| p.open && p.at == pos) {
            self.run_open(gpu, tokens, pos, want)?;
            return match want {
                true => self.finish(gpu, (tokens.len() - 1) % piece).map(Some),
                false => Ok(None),
            };
        }
        ensure!(tokens.len() <= self.batch(), "bad chunk");
        let few = match self.shape.experts {
            Some(_) => FEW_EXPERTS,
            None => FEW,
        };
        if self.cpu.is_some() && (2..=few).contains(&tokens.len()) {
            let mut scores = None;
            for (i, t) in tokens.iter().enumerate() {
                let want = want && i + 1 == tokens.len();
                scores = self.run(gpu, &[*t], pos + i, want)?;
            }
            return Ok(scores);
        }

        let width = self.shape.width;
        let row = (width * 4) as u64;
        // Whether every token has to pass the first layers before the others start.
        let apart = self.cpu.is_some() && tokens.len() > 1;
        if self.cpu.is_some() && tokens.len() == 1 {
            self.run_shared(gpu, tokens[0], pos)?;
            return if want {
                self.finish(gpu, 0).map(Some)
            } else {
                Ok(None)
            };
        }
        self.ahead = None;
        for (c, part) in tokens.chunks(piece).enumerate() {
            let pos = pos + c * piece;
            let sizes = self.start(gpu, part, pos)?;
            let sent = self.run_layers(gpu, sizes, pos, want || apart);
            if apart {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                let at = (c * piece) as u64 * row;
                enc.copy_buffer_to_buffer(&self.x, 0, &self.between, at, part.len() as u64 * row);
                gpu.queue.submit([enc.finish()]);
            } else if let Some(before) = std::mem::replace(&mut self.sent, sent) {
                // This one can be on its way while the card does the one before.
                gpu.wait_for(before)?;
            }
        }
        if apart {
            self.run_fetched(gpu, tokens.len(), pos, false)?;
        }
        if !want {
            return Ok(None);
        }

        self.finish(gpu, (tokens.len() - 1) % piece).map(Some)
    }

    /// One token: first the layers on the card, then the others on the processor.
    fn run_shared(&mut self, gpu: &Gpu, token: u32, pos: usize) -> Result<()> {
        let row = (self.shape.width * 4) as u64;
        let begin = |m: &Self, token: u32, pos: usize, to: &Buffer| {
            let sizes = m.start(gpu, &[token], pos)?;
            m.run_layers(gpu, sizes, pos, true);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&m.x, 0, to, 0, row);
            gpu.queue.submit([enc.finish()]);
            anyhow::Ok(())
        };
        let clock = Instant::now();
        let mut x = if self.ahead.take() == Some((token, pos)) {
            gpu.read(&self.ahead_reader)?
        } else {
            begin(self, token, pos, &self.vector_reader)?;
            let x = gpu.read(&self.vector_reader)?;
            self.pace[0] = clock.elapsed().as_secs_f32();
            x
        };
        // A wrong guess costs nothing: the right token overwrites what it left.
        // Running memories can't be overwritten, though.
        let quick = self.pace[0] * 1.5 < self.pace[1];
        if let Some(next) = self.guess.take()
            && quick
            && !self.has_memory()
            && pos + 1 < self.shape.context
        {
            begin(self, next, pos + 1, &self.ahead_reader)?;
            self.ahead = Some((next, pos + 1));
        }
        let clock = Instant::now();
        let place = self.place(pos);
        let cpu = self.cpu.as_mut().context("nothing to share")?;
        cpu.step(gpu, &mut x, pos, place)?;
        self.pace[1] = clock.elapsed().as_secs_f32();
        gpu.queue.write_buffer(&self.x, 0, bytemuck::cast_slice(&x));
        Ok(())
    }

    /// The scores for the token after the one at `last` in this chunk.
    fn finish(&self, gpu: &Gpu, last: usize) -> Result<Vec<f32>> {
        let row = (self.shape.width * 4) as u64;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.x, last as u64 * row, &self.last, 0, row);
        run_ops(
            &mut enc,
            self.ending.iter(),
            [1, 1],
            At { pos: 0, end: None },
        );
        enc.copy_buffer_to_buffer(
            &self.logits,
            0,
            &self.reader,
            0,
            self.shape.vocab as u64 * 4,
        );
        gpu.queue.submit([enc.finish()]);
        let mut scores = gpu.read(&self.reader)?;
        if let Some(limit) = self.shape.gemma.as_ref().and_then(|g| g.limit) {
            scores
                .par_chunks_mut(8192)
                .flatten_iter()
                .for_each(|v| *v = (*v / limit).tanh() * limit);
        }
        Ok(scores)
    }

    /// Sends the tokens' word vectors to the card. Returns how many tokens it
    /// will work on, with padding and without.
    fn start(&self, gpu: &Gpu, tokens: &[u32], pos: usize) -> Result<[usize; 2]> {
        let width = self.shape.width;
        let count = match tokens.len() {
            1 => 1,
            // Padding comes last, so no real token ever looks at it. Running
            // memories leave it out.
            n => n.next_multiple_of(WIDE),
        };
        let mut x = vec![0f32; count * width];
        let mut deep = vec![vec![]; self.deep.len()];
        if self.shape.grid.is_some() {
            for (i, _) in tokens.iter().enumerate() {
                let [t, y, x] = self.place(pos + i);
                let at = (pos + i) % BATCH * 16;
                let place = bytemuck::cast_slice(&[t, y, x, 0.0]).to_vec();
                gpu.queue.write_buffer(&self.places, at as u64, &place);
            }
        }
        for (i, (row, &t)) in x.chunks_mut(width).zip(tokens).enumerate() {
            if is_picture(t) {
                let part = self.scene.iter().find_map(|p| p.vector(pos + i, width));
                let part = part.context("a picture is missing")?;
                let mut part = part.chunks(width);
                row.copy_from_slice(part.next().context("a picture is missing")?);
                for (deep, part) in deep.iter_mut().zip(part) {
                    deep.resize(count * width, 0.0);
                    deep[i * width..][..width].copy_from_slice(part);
                }
                continue;
            }
            ensure!((t as usize) < self.shape.vocab, "unknown token {t}");
            self.gguf.row(&self.embed, t as usize, row)?;
            if self.shape.gemma.is_some() {
                let scale = (width as f32).sqrt();
                row.iter_mut().for_each(|v| *v *= scale);
            }
        }
        gpu.queue.write_buffer(&self.x, 0, bytemuck::cast_slice(&x));
        for ((to, _), deep) in self.deep.iter().zip(&deep) {
            gpu.queue.write_buffer(to, 0, bytemuck::cast_slice(deep));
        }

        if let Some(e) = &self.extra {
            let blocks = width / 32;
            let mut spread = vec![0f32; x.len()];
            for (to, from) in spread.chunks_mut(width).zip(x.chunks(width)) {
                for (i, v) in from.chunks(4).enumerate() {
                    let at = (i % 8 * blocks + i / 8) * 4;
                    to[at..at + 4].copy_from_slice(v);
                }
            }
            gpu.queue
                .write_buffer(&e.x, 0, bytemuck::cast_slice(&spread));
            let n = e.table.cols();
            let mut words = vec![0f32; count * n];
            let gguf = &self.gguf;
            let rows = words.par_chunks_mut(n).zip(tokens);
            rows.try_for_each(|(row, &t)| {
                // Pictures have no word of their own here, and use the first.
                let t = if is_picture(t) { 0 } else { t };
                gguf.row(&e.table, t as usize, row)?;
                row.iter_mut().for_each(|v| *v *= e.scale);
                anyhow::Ok(())
            })?;
            gpu.queue
                .write_buffer(&e.words, 0, bytemuck::cast_slice(&words));
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let at = At { pos, end: None };
            run_ops(&mut enc, self.opening.iter(), [count, tokens.len()], at);
            gpu.queue.submit([enc.finish()]);
        }

        Ok([count, tokens.len()])
    }

    /// Runs all layers, or with a processor that helps only those on the card.
    /// Without `want`, only what later tokens need gets done.
    fn run_layers(
        &self,
        gpu: &Gpu,
        sizes: [usize; 2],
        pos: usize,
        want: bool,
    ) -> Option<wgpu::SubmissionIndex> {
        let at = At { pos, end: None };
        let picture = self.scene.iter().any(|p| p.meets(pos, sizes[1]));
        let deep = if picture { &self.deep[..] } else { &[] };
        let ops = |i: usize| {
            let more = deep.get(i).map(|(_, op)| op);
            self.steps(i, want).iter().chain(more)
        };
        // Windows resets a card that is busy for two seconds, so long prompts
        // are handed over a few layers at a time.
        let all = match self.cpu {
            Some(_) => self.on_card,
            None if want => self.layers.len(),
            None => self.needed(),
        };
        let mut sent = None;
        let batch = if sizes[0] == 1 && self.on_card == all {
            all.div_ceil(PARTS).max(1)
        } else {
            (6 * CHUNK / sizes[0].max(CHUNK)).max(1)
        };
        for first in (0..all).step_by(batch) {
            let end = (first + batch).min(all);
            let split = self.on_card.clamp(first, end);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            run_ops(&mut enc, (first..split).flat_map(ops), sizes, at);
            for i in split..end {
                self.fetch(&mut enc, i);
                run_ops(&mut enc, ops(i), sizes, at);
            }
            sent = gpu.queue.submit([enc.finish()]);
        }
        sent
    }

    /// How many layers matter to later tokens. The last ones of some Gemma models
    /// look at what others remember, and keep nothing themselves.
    fn needed(&self) -> usize {
        let layers = self.shape.layers.iter().enumerate();
        layers.filter(|(i, l)| l.source == *i).count()
    }

    /// The steps of a layer. Without `want`, the last one that matters stops once
    /// it has stored its keys and values.
    fn steps(&self, i: usize, want: bool) -> &[Op] {
        match self.fills[i] {
            n if n > 0 && !want && i + 1 == self.needed() => &self.layers[i][..n],
            _ => &self.layers[i],
        }
    }

    /// Reads a whole picture whose parts see each other, whatever their order.
    /// Every layer first stores the keys and values of all of them.
    fn run_open(&mut self, gpu: &Gpu, tokens: &[u32], pos: usize, want: bool) -> Result<()> {
        let row = self.shape.width * 4;
        ensure!(
            self.cpu.is_none() || (tokens.len() * row) as u64 <= self.between.size(),
            "this picture is too large for a model that is partly in normal memory"
        );
        self.ahead = None;
        let piece = self.piece(pos + tokens.len());
        let all = gpu.buffer(tokens.len().next_multiple_of(WIDE) * row);
        let mut chunks = vec![];
        for (c, part) in tokens.chunks(piece).enumerate() {
            let (pos, at) = (pos + c * piece, (c * piece * row) as u64);
            let sizes = self.start(gpu, part, pos)?;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let bytes = (sizes[0] * row) as u64;
            enc.copy_buffer_to_buffer(&self.x, 0, &all, at, bytes);
            gpu.queue.submit([enc.finish()]);
            chunks.push((sizes, pos, at, bytes));
        }
        let end = Some(pos + tokens.len());
        let whole = want || self.cpu.is_some();
        let all_layers = match whole {
            _ if self.cpu.is_some() => self.on_card,
            true => self.layers.len(),
            false => self.needed(),
        };
        for (i, l) in self.shape.layers[..all_layers].iter().enumerate() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            self.fetch(&mut enc, i);
            let end = end.filter(|_| self.shape.looks_ahead(l));
            let fill = if end.is_some() { self.fills[i] } else { 0 };
            for (sizes, pos, at, bytes) in chunks.iter().filter(|_| fill > 0) {
                enc.copy_buffer_to_buffer(&all, *at, &self.x, 0, *bytes);
                let ops = self.layers[i][..fill].iter();
                run_ops(&mut enc, ops, *sizes, At { pos: *pos, end });
            }
            for (sizes, pos, at, bytes) in &chunks {
                enc.copy_buffer_to_buffer(&all, *at, &self.x, 0, *bytes);
                let ops = self.steps(i, whole).iter();
                run_ops(&mut enc, ops, *sizes, At { pos: *pos, end });
                enc.copy_buffer_to_buffer(&self.x, 0, &all, *at, *bytes);
            }
            gpu.queue.submit([enc.finish()]);
        }
        if self.cpu.is_some() {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let bytes = (tokens.len() * row) as u64;
            enc.copy_buffer_to_buffer(&all, 0, &self.between, 0, bytes);
            gpu.queue.submit([enc.finish()]);
            self.run_fetched(gpu, tokens.len(), pos, true)?;
        }
        Ok(())
    }

    /// Whether it can take what this picture part adds: vectors of `width`
    /// values, for so many layers besides the first.
    pub fn takes(&self, width: usize, deep: usize) -> Result<()> {
        ensure!(
            width == self.shape.width && deep == self.shape.deep,
            "the part that looks at pictures belongs to another model"
        );
        ensure!(
            deep == 0 || self.cpu.is_none() || self.on_card >= deep,
            "too little of the model fits on the graphics card for pictures"
        );
        Ok(())
    }

    /// Where a token stands, as time, row and column. After a picture, counting
    /// goes on from its longer side.
    fn place(&self, pos: usize) -> [f32; 3] {
        let mut skipped = 0;
        if self.shape.grid.is_some() {
            for p in self.scene.iter().filter(|p| p.at <= pos) {
                let (start, n) = (p.at - skipped, pos - p.at);
                if n < p.count() {
                    return [start, start + n / p.grid[0], start + n % p.grid[0]].map(|v| v as f32);
                }
                skipped += p.count() - p.grid[0].max(p.grid[1]);
            }
        }
        [(pos - skipped) as f32; 3]
    }

    /// How far to read in one go when `at` is next. Some pictures must be read
    /// as a whole.
    pub fn stretch(&self, at: usize, len: usize) -> usize {
        let end = (at + self.batch()).min(len);
        for p in self.scene.iter().filter(|p| p.open) {
            if p.at == at {
                return at + p.count();
            }
            if p.at > at && p.at < end {
                return p.at;
            }
        }
        end
    }

    fn fetch(&self, enc: &mut wgpu::CommandEncoder, layer: usize) {
        for (held, place) in &self.fetches[layer] {
            enc.copy_buffer_to_buffer(held, 0, place, 0, held.size());
        }
    }

    /// Lets the card run the layers in normal memory, for many tokens at once.
    /// Their vectors are in `between`. With `open`, they see each other whatever
    /// their order, as in `run_open`.
    fn run_fetched(&mut self, gpu: &Gpu, count: usize, pos: usize, open: bool) -> Result<()> {
        let mut cpu = self.cpu.take().context("nothing to fetch")?;
        cpu.close();
        let row = (self.shape.width * 4) as u64;
        let end = (pos + count).next_multiple_of(WIDE).next_multiple_of(32);
        let piece = self.piece(pos + count);
        for (n, layer) in cpu.layers.iter_mut().enumerate() {
            let i = self.on_card + n;
            // The parts of what it remembers, in bytes: those it needs, and those
            // that will change. The cache holds 32 positions together, head by head.
            let parts = |from: usize, to: usize, b: usize| -> Vec<(usize, usize)> {
                if !matches!(layer.look, cpu::Look::Back(_)) {
                    return vec![(0, layer.state[b].len() * 4)];
                }
                let to = to.min(cpu.slots);
                let each = layer.head * 2;
                (0..layer.kv_heads)
                    .map(|h| ((h * cpu.slots + from) * each, (to - from) * each))
                    .filter(|(_, len)| *len > 0)
                    .collect()
            };
            for b in 0..2 {
                let bytes: &[u8] = bytemuck::cast_slice(&layer.state[b]);
                // The place still holds something of another layer. All of that gets
                // overwritten, except at the end of the last group of 32.
                let right = pos.next_multiple_of(32);
                let mut needed = parts(0, right, b);
                if matches!(layer.look, cpu::Look::Back(_)) {
                    needed.extend(parts(right.max(end - 32), end, b));
                }
                for (at, len) in needed {
                    gpu.queue
                        .write_buffer(&self.states[n][b], at as u64, &bytes[at..][..len]);
                }
            }
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            self.fetch(&mut enc, i);
            let look =
                Some(pos + count).filter(|_| open && self.shape.looks_ahead(&self.shape.layers[i]));
            let pieces = count.div_ceil(piece);
            // First the keys and values of all, when they look ahead.
            let fills = if look.is_some() { pieces } else { 0 };
            for step in 0..fills + pieces {
                let c = step % pieces;
                let at = (c * piece) as u64 * row;
                let real = (count - c * piece).min(piece);
                let bytes = real as u64 * row;
                enc.copy_buffer_to_buffer(&self.between, at, &self.x, 0, bytes);
                let sizes = [real.next_multiple_of(WIDE), real];
                let here = At {
                    pos: pos + c * piece,
                    end: look,
                };
                if step < fills {
                    let ops = self.layers[i][..self.fills[i]].iter();
                    run_ops(&mut enc, ops, sizes, here);
                    continue;
                }
                run_ops(&mut enc, self.layers[i].iter(), sizes, here);
                enc.copy_buffer_to_buffer(&self.x, 0, &self.between, at, bytes);
                // As in `run_layers`, so that the card is never busy for too long.
                if (c + 1) % (8 * CHUNK / piece) == 0 {
                    gpu.queue.submit([enc.finish()]);
                    enc = gpu.device.create_command_encoder(&Default::default());
                }
            }
            let changed = [0, 1].map(|b| parts(pos / 32 * 32, end, b));
            let mut to = 0;
            for (b, parts) in changed.iter().enumerate() {
                for (at, len) in parts {
                    let (from, len) = (&self.states[n][b], *len as u64);
                    enc.copy_buffer_to_buffer(from, *at as u64, &self.state_reader, to, len);
                    to += len;
                }
            }
            gpu.queue.submit([enc.finish()]);
            let new = gpu.read(&self.state_reader)?;
            let mut new: &[u8] = bytemuck::cast_slice(&new);
            for (state, parts) in layer.state.iter_mut().zip(&changed) {
                let state: &mut [u8] = bytemuck::cast_slice_mut(state);
                for (at, len) in parts {
                    let (now, rest) = new.split_at(*len);
                    state[*at..][..*len].copy_from_slice(now);
                    new = rest;
                }
            }
        }
        self.cpu = Some(cpu);
        Ok(())
    }
}

pub fn run_ops<'a>(
    enc: &mut wgpu::CommandEncoder,
    ops: impl Iterator<Item = &'a Op>,
    [count, real]: [usize; 2],
    at: At,
) {
    #[cfg(test)]
    let ops = {
        let ops: Vec<_> = ops.collect();
        if timing::record(enc, &ops, count, real, at) {
            return;
        }
        ops.into_iter()
    };
    let mut pass = enc.begin_compute_pass(&Default::default());
    for op in ops {
        if op.lone && count > 1 {
            continue;
        }
        let many = op.many.as_ref().filter(|_| count > 1);
        let Some((pipe, bind)) = many.or(op.one.as_ref()) else {
            continue;
        };
        let (params, [a, b, c]) = (op.plan)(if op.exact { real } else { count }, at);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bind, &[]);
        pass.set_immediates(0, bytemuck::cast_slice(&params));
        match op.sizes.as_ref().filter(|_| count > 1) {
            Some((sizes, at)) => pass.dispatch_workgroups_indirect(sizes, *at),
            None => pass.dispatch_workgroups(a, b, c),
        }
    }
}

/// Measures how long the card takes for each step.
#[cfg(test)]
pub mod timing {
    use super::*;
    use std::cell::RefCell;

    thread_local!(static CLOCK: RefCell<Option<Clock>> = const { RefCell::new(None) });

    struct Clock {
        set: wgpu::QuerySet,
        names: Vec<String>,
    }
    const MOST: u32 = 4096;

    pub fn start(gpu: &Gpu) {
        let set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: MOST,
        });
        CLOCK.set(Some(Clock { set, names: vec![] }));
    }

    pub fn record(
        enc: &mut wgpu::CommandEncoder,
        ops: &[&Op],
        n: usize,
        real: usize,
        at: At,
    ) -> bool {
        CLOCK.with_borrow_mut(|clock| {
            let Some(clock) = clock else { return false };
            for op in ops {
                if op.lone && n > 1 {
                    continue;
                }
                let many = op.many.as_ref().filter(|_| n > 1);
                let Some((pipe, bind)) = many.or(op.one.as_ref()) else {
                    continue;
                };
                let (params, [a, b, c]) = (op.plan)(if op.exact { real } else { n }, at);
                let i = clock.names.len() as u32 * 2;
                let writes = wgpu::ComputePassTimestampWrites {
                    query_set: &clock.set,
                    beginning_of_pass_write_index: Some(i),
                    end_of_pass_write_index: Some(i + 1),
                };
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: (i + 1 < MOST).then_some(writes),
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bind, &[]);
                pass.set_immediates(0, bytemuck::cast_slice(&params));
                match op.sizes.as_ref().filter(|_| n > 1) {
                    Some((sizes, at)) => pass.dispatch_workgroups_indirect(sizes, *at),
                    None => pass.dispatch_workgroups(a, b, c),
                }
                let size = match op.name.starts_with("MatMul") {
                    true => format!(" {}x{}", params[0], params[1] * 32),
                    false => String::new(),
                };
                clock.names.push(op.name.clone() + &size);
            }
            true
        })
    }

    /// Milliseconds for each kind of step, the slowest first.
    pub fn stop(gpu: &Gpu) -> Vec<(String, f32, usize)> {
        use wgpu::BufferUsages as U;
        let clock = CLOCK.take().unwrap();
        let n = (clock.names.len() as u32 * 2).min(MOST);
        let size = n as u64 * 8;
        let out = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: U::QUERY_RESOLVE | U::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = gpu.reader(size as usize);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&clock.set, 0..n, &out, 0);
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        gpu.queue.submit([enc.finish()]);
        let times: Vec<u64> = bytemuck::pod_collect_to_vec(&gpu.read(&read).unwrap());
        let mut all: HashMap<String, (f32, usize)> = HashMap::new();
        for (name, t) in clock.names.into_iter().zip(times.chunks(2)) {
            let e = all.entry(name).or_default();
            e.0 += t[1].saturating_sub(t[0]) as f32 * gpu.queue.get_timestamp_period() / 1e6;
            e.1 += 1;
        }
        let mut all: Vec<_> = all.into_iter().map(|(n, (t, c))| (n, t, c)).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_the_card_between_layers() {
        let layers = [vec![10, 5], vec![10, 5], vec![12, 5]];
        assert_eq!(fit(&layers, 47), Some(3));
        assert_eq!(fit(&layers, 46), Some(1)); // two on the card would need 47 too
        assert_eq!(fit(&layers, 42), Some(1));
        assert_eq!(fit(&layers, 41), Some(0));
        assert_eq!(fit(&layers, 27), Some(0));
        assert_eq!(fit(&layers, 26), None);
    }
}
