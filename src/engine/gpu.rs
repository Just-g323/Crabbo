//! The graphics card: device set-up and the compute shaders.
//!
//! Every shader that adds things up runs 32 invocations per workgroup and joins
//! their partial sums at the end, with subgroups where the card has them.

use super::gguf::Format;
use anyhow::{Context, Result, anyhow, bail};
use std::{cell::RefCell, collections::HashMap, sync::Arc};

/// Words in a group of tokens that go to the same expert: which one, how many
/// tokens, and their places.
pub const GROUP: usize = WIDE + 2;

/// Tokens handled together when reading a prompt.
pub const WIDE: usize = 8;

/// The card's own memory, in bytes.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Memory {
    pub total: u64,
    /// What this program uses.
    pub used: u64,
    /// What it can still take, counting what other programs use.
    pub free: u64,
}

fn memory(adapter: &wgpu::Adapter) -> Option<Memory> {
    use ash::vk;
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut all = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: the handles are only used to ask for the sizes, while the adapter lives.
    unsafe {
        let raw = adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
        raw.shared_instance()
            .raw_instance()
            .get_physical_device_memory_properties2(raw.raw_physical_device(), &mut all);
    }
    let found = all.memory_properties;
    let heaps = &found.memory_heaps[..found.memory_heap_count as usize];
    let own = heaps
        .iter()
        .enumerate()
        .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
    let (i, heap) = own.max_by_key(|(_, h)| h.size)?;
    let used = budget.heap_usage[i];
    Some(Memory {
        total: heap.size,
        used,
        free: match budget.heap_budget[i] {
            // The driver doesn't say, so leave some for the rest of the PC.
            0 => heap.size / 10 * 8,
            n => n.min(heap.size).saturating_sub(used),
        },
    })
}

/// Bytes of normal memory that are free.
pub fn free_ram() -> Option<u64> {
    ram().map(|[free, _]| free)
}

/// Bytes of normal memory: free, and in all.
pub fn ram() -> Option<[u64; 2]> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::*;
        // SAFETY: plain numbers, and the size is filled in as Windows asks.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: `m` is a valid place to write to.
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return Some([m.ullAvailPhys, m.ullTotalPhys]);
        }
    }
    None
}

/// Bytes sent to the card in one go.
const PIECE: u64 = 32 << 20;

/// Data on its way to the card.
#[derive(Default)]
struct Mail {
    /// The first one is being filled. The others may still be on their way.
    pieces: Vec<(wgpu::Buffer, Option<wgpu::SubmissionIndex>)>,
    at: u64,
    /// Where to, from where in the piece, where in the buffer, and how much.
    copies: Vec<(wgpu::Buffer, u64, u64, u64)>,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    /// Set for cards with memory of their own.
    adapter: Option<wgpu::Adapter>,
    subgroups: bool,
    /// Subgroups are always exactly 32 wide.
    exact: bool,
    shaders: HashMap<Shader, Arc<wgpu::ComputePipeline>>,
    mail: RefCell<Mail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rotate {
    None,
    /// Neighbouring values form pairs (Llama).
    Pairs,
    /// The first and second half of a head form pairs (Qwen).
    Halves,
    /// The same within each half of a head (Gemma's pictures).
    Quarters,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shader {
    /// y = W x for a few tokens at a time. Each workgroup works out a few
    /// rows, a multiple of 4, so that they share the reads of x.
    MatMul {
        format: Format,
        tokens: usize,
        rows: usize,
        /// The matrix holds one for each expert, and tokens pick theirs.
        pick: bool,
    },
    /// The same with x shrunk to 8 bits by `Shrink`, which is much faster for
    /// several tokens: cards multiply and add four small numbers in one step.
    MatMulSmall {
        format: Format,
        tokens: usize,
        rows: usize,
        /// The matrix holds one for each expert, and tokens pick theirs.
        pick: bool,
    },
    /// The same again for cards with subgroups of 32. Every invocation keeps one
    /// block of x at hand while it goes over many rows, so x is read just once.
    Sweep {
        format: Format,
        tokens: usize,
        rows: usize,
        /// Subgroups per workgroup, enough for all blocks of a row.
        wide: usize,
        /// How many times each invocation goes on to the next rows.
        steps: usize,
        /// The matrix holds one for each expert, and tokens pick theirs.
        pick: bool,
    },
    /// Turns every 32 values into signed bytes with a scale and a sum.
    Shrink,
    /// RMS norm with weights. `spread` stores it ready for a matrix product.
    Norm {
        spread: bool,
    },
    /// Takes off the mean and divides by the spread, then weights and a bias.
    LayerNorm {
        spread: bool,
    },
    /// Keeps values between two limits.
    Clamp,
    /// Copies plain values into the order matrix products read.
    Spread,
    /// Prepares queries, keys and values: optional norm, optional rotation,
    /// and storing into the cache as half floats.
    Heads {
        rotate: Rotate,
        norm: bool,
        cache: bool,
        /// Each token's place is looked up, and has up to three numbers.
        grid: bool,
    },
    /// The three after this in one, for cards with subgroups of 32. Scores never
    /// leave the workgroup. `n4` is the number of vec4s in a head. `soft` holds the bits
    /// of a number that scores are squeezed to stay within, or 0 (Gemma 2).
    Attend {
        n4: usize,
        soft: u32,
    },
    /// How well queries match the keys, for a few tokens at a time.
    Scores {
        tokens: usize,
        /// See `Attend`.
        soft: u32,
    },
    /// With `sink`, each head has one more score that leads nowhere (gpt-oss).
    Softmax {
        sink: bool,
    },
    /// Adds up values by their scores, for a few tokens at a time.
    Blend {
        tokens: usize,
    },
    Add,
    Bias,
    Gate {
        gelu: bool,
    },
    /// The same when both come in one buffer, each row's gate before its values.
    Halves {
        gelu: bool,
    },
    /// gpt-oss: the same with limits and another curve.
    Swish,
    /// Picks the best experts for each token, and how much each one counts.
    Pick {
        used: usize,
    },
    /// The same when each expert is weighed by itself (LFM), with a number for each
    /// that only matters for the choice.
    Choose {
        used: usize,
    },
    /// Puts tokens that go to the same expert together.
    Group,
    /// Adds what belongs to the picked expert.
    PickBias,
    /// Makes each picked expert count more or less, by a number of its own.
    Rate,
    /// Qwen 3.5: a number for each token decides how much of its row stays.
    Lead,
    /// Adds up what the experts of each token say.
    Merge {
        used: usize,
    },
    /// Multiplies attention output by a sigmoid gate.
    Sift,
    /// LFM3: the same with one number for each head.
    Ease,
    /// LFM: mixes the product of two parts of a row with that of a few rows before,
    /// and multiplies it by the third part.
    Short,
    /// LFM3's pictures: stores the product of two parts of a row, and the third part.
    Cross,
    /// Mixes that product with those of the eight patches around, and multiplies it by
    /// the third part.
    Near,
    /// Qwen 3.5: mixes each value with the three before it.
    Conv,
    /// Qwen 3.5: scales the q and k part of each row to length 1.
    Unit,
    /// Qwen 3.5: fades, corrects and reads the running memory, token by token.
    Delta,
    /// The same for `WIDE` tokens at a time, with heads of 32 vec4s.
    DeltaWide,
    /// Gemma 4: a gated value times this layer's own word vector.
    Mix,
}

impl Shader {
    /// Bindings in order: r = read, w = read and write.
    fn bindings(self) -> &'static str {
        match self {
            Self::Norm { .. }
            | Self::Scores { .. }
            | Self::Blend { .. }
            | Self::Gate { .. }
            | Self::Swish
            | Self::Merge { .. }
            | Self::Mix => "rrw",
            Self::Pick { .. } | Self::Halves { .. } => "rw",
            Self::Rate => "wr",
            Self::Lead | Self::Choose { .. } => "rrw",
            Self::Group => "rww",
            Self::PickBias => "wrr",
            Self::MatMul { pick: true, .. } => "rrrwr",
            Self::MatMulSmall { pick: true, .. } | Self::Sweep { pick: true, .. } => "rrrrwr",
            Self::Softmax { sink: true } => "wr",
            Self::Spread => "rw",
            Self::Heads { grid: true, .. } => "rrrwr",
            Self::MatMul { .. }
            | Self::Heads { .. }
            | Self::LayerNorm { .. }
            | Self::Attend { .. } => "rrrw",
            Self::MatMulSmall { .. } | Self::Sweep { .. } => "rrrrw",
            Self::Shrink => "rww",
            Self::Softmax { .. } | Self::Unit | Self::Clamp => "w",
            Self::Add | Self::Bias | Self::Sift | Self::Ease => "wr",
            Self::Conv | Self::Short => "rrww",
            Self::Cross => "rww",
            Self::Near => "rrrrw",
            Self::Delta | Self::DeltaWide => "rrrrww",
        }
    }
}

/// The memory of the card that would be used, without using it.
pub fn look(card: &str) -> Option<Memory> {
    memory(&pick(card).ok()?)
}

/// `card` is part of the name of the card to use, or empty for the first proper
/// graphics card.
fn pick(card: &str) -> Result<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        // Nothing outside this program decides the sizes that shaders work out,
        // so they needn't be checked each time.
        flags: wgpu::InstanceFlags::empty(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let needed = wgpu::Features::IMMEDIATES;
    let mut adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    adapters.retain(|a| {
        a.features().contains(needed) && a.get_info().device_type != wgpu::DeviceType::Cpu
    });
    if !card.is_empty() {
        let names: Vec<_> = adapters.iter().map(|a| a.get_info().name).collect();
        let wanted = card.to_lowercase();
        adapters.retain(|a| a.get_info().name.to_lowercase().contains(&wanted));
        if adapters.is_empty() {
            bail!(
                "no graphics card is called \"{card}\". This PC has: {}",
                names.join(", ")
            );
        }
    }
    adapters
        .into_iter()
        .min_by_key(|a| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            _ => 2,
        })
        .context("no graphics card with Vulkan was found")
}

impl Gpu {
    /// See `pick`.
    pub fn new(card: &str) -> Result<Self> {
        let adapter = pick(card)?;
        let needed = wgpu::Features::IMMEDIATES;
        let info = adapter.get_info();
        let subgroups =
            adapter.features().contains(wgpu::Features::SUBGROUP) && info.subgroup_min_size >= 32;
        let discrete = info.device_type == wgpu::DeviceType::DiscreteGpu;
        let mut features = needed | (adapter.features() & wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        if subgroups {
            features |= wgpu::Features::SUBGROUP;
        }
        #[cfg(test)]
        {
            features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("engine"),
                required_features: features,
                required_limits: adapter.limits(),
                // Weights get memory of exactly their size. Sharing larger pieces
                // left gaps that added up to hundreds of megabytes.
                memory_hints: wgpu::MemoryHints::Manual {
                    suballocated_device_memory_block_size: 8 << 20..8 << 20,
                },
                ..Default::default()
            }))?;
        Ok(Self {
            device,
            queue,
            name: info.name,
            adapter: discrete.then_some(adapter),
            subgroups,
            exact: subgroups && info.subgroup_max_size == 32,
            shaders: HashMap::new(),
            mail: RefCell::default(),
        })
    }

    pub fn shader(&mut self, s: Shader) -> Arc<wgpu::ComputePipeline> {
        if let Some(p) = self.shaders.get(&s) {
            return p.clone();
        }
        let source = source(s, self.subgroups, self.exact);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let desc = wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        };
        // SAFETY: model shapes are checked when loading, and every index in the
        // shaders is derived from those shapes. All loops are counted.
        let module = unsafe {
            self.device
                .create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked())
        };
        if pollster::block_on(scope.pop()).is_some() {
            let info = pollster::block_on(module.get_compilation_info());
            panic!("shader {s:?} is broken: {:?}", info.messages);
        }
        let entries: Vec<_> = s
            .bindings()
            .chars()
            .enumerate()
            .map(|(i, c)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: c == 'r',
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let group = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&group)],
                immediate_size: 32,
            });
        let p = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{s:?}")),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
        let p = Arc::new(p);
        self.shaders.insert(s, p.clone());
        p
    }

    /// Subgroups per workgroup and steps for `Sweep` with so many blocks in a row, or
    /// nothing when `MatMulSmall` suits them better.
    pub fn sweeps(&self, blocks: usize) -> Option<[usize; 2]> {
        let limits = self.device.limits();
        let most = limits
            .max_compute_invocations_per_workgroup
            .min(limits.max_compute_workgroup_size_x) as usize;
        let wide = blocks.div_ceil(32);
        // The sums of all steps have to fit in the memory that a workgroup shares.
        let room = limits.max_compute_workgroup_storage_size as usize / (wide.max(1) * 32 * 4);
        let steps = room.min(if wide > 8 { 32 } else { 16 });
        let fits = blocks > 16 && wide <= 32 && wide * 32 <= most && steps > 0;
        (self.exact && fits).then_some([wide, steps])
    }

    /// Whether `Attend` can do heads of so many vec4s.
    pub fn attends(&self, n4: usize) -> bool {
        self.exact && [16, 32, 64, 128].contains(&n4)
    }

    /// Whether `DeltaWide` can do heads of so many vec4s.
    pub fn deltas(&self, n4: usize) -> bool {
        self.exact && n4 == 32
    }

    pub fn bind(
        &self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    pub fn buffer(&self, bytes: usize) -> wgpu::Buffer {
        use wgpu::BufferUsages as U;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes as u64).max(16).next_multiple_of(16),
            usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// For sizes that shaders work out themselves.
    pub fn sizes(&self) -> wgpu::Buffer {
        use wgpu::BufferUsages as U;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            usage: U::STORAGE | U::INDIRECT,
            mapped_at_creation: false,
        })
    }

    /// Sends data to a buffer, by way of a few pieces of memory that are used in
    /// turn. It is on its way once `flush` was called.
    pub fn send(&self, to: &wgpu::Buffer, data: &[u32]) -> Result<()> {
        let mut data: &[u8] = bytemuck::cast_slice(data);
        let mut done = 0;
        while !data.is_empty() {
            let mut mail = self.mail.borrow_mut();
            if mail.pieces.is_empty() {
                mail.pieces = (0..3).map(|_| (self.piece(), None)).collect();
            }
            let n = data.len().min((PIECE - mail.at) as usize);
            let (piece, at) = (mail.pieces[0].0.clone(), mail.at);
            piece
                .get_mapped_range_mut(at..at + n as u64)
                .map_err(|e| anyhow!("can't send to the graphics card: {e}"))?
                .copy_from_slice(&data[..n]);
            mail.copies.push((to.clone(), at, done, n as u64));
            mail.at += (n as u64).next_multiple_of(16);
            done += n as u64;
            data = &data[n..];
            let full = mail.at >= PIECE;
            drop(mail);
            if full {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn piece(&self) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: PIECE,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        })
    }

    /// Sends off what `send` has collected.
    pub fn flush(&self) -> Result<()> {
        let mut mail = self.mail.borrow_mut();
        if mail.copies.is_empty() {
            return Ok(());
        }
        let (piece, _) = mail.pieces.remove(0);
        piece.unmap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (to, from, at, n) in mail.copies.drain(..) {
            enc.copy_buffer_to_buffer(&piece, from, &to, at, n);
        }
        let sent = self.queue.submit([enc.finish()]);
        piece.map_async(wgpu::MapMode::Write, .., |_| {});
        mail.pieces.push((piece, sent));
        mail.at = 0;
        // The next piece may still be on its way from last time.
        if let Some(sent) = mail.pieces[0].1.take() {
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(sent),
                    timeout: None,
                })
                .map_err(|e| anyhow!("the graphics card stopped answering: {e}"))?;
        }
        Ok(())
    }

    /// Sends off the rest and gives the memory for it back.
    pub fn sent(&self) -> Result<()> {
        self.flush()?;
        self.wait()?;
        *self.mail.borrow_mut() = Mail::default();
        Ok(())
    }

    #[cfg(test)]
    pub fn upload(&self, data: &[u32]) -> Result<wgpu::Buffer> {
        let buffer = self.buffer(data.len() * 4);
        self.send(&buffer, data)?;
        self.flush()?;
        Ok(buffer)
    }

    /// For a card with memory of its own.
    pub fn memory(&self) -> Option<Memory> {
        memory(self.adapter.as_ref()?)
    }

    /// Keeps data in normal memory, where the card can fetch it.
    pub fn hold(&self, data: &[u32]) -> Result<wgpu::Buffer> {
        use wgpu::BufferUsages as U;
        // Memory that can be read back is never the card's own.
        let mappable = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
        let kind = match self.device.features().contains(mappable) {
            true => U::MAP_READ,
            false => U::MAP_WRITE,
        };
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(16).next_multiple_of(16),
            usage: kind | U::COPY_SRC,
            mapped_at_creation: true,
        });
        let mut view = buffer
            .get_mapped_range_mut(..bytes.len() as u64)
            .map_err(|e| anyhow!("can't set memory aside: {e}"))?;
        view.copy_from_slice(bytes);
        drop(view);
        buffer.unmap();
        // Until this is sent off, a second copy takes up as much memory again.
        if bytes.len() > 1 << 20 {
            self.settle()?;
        }
        Ok(buffer)
    }

    /// Room in normal memory that the card can copy to and from.
    pub fn aside(&self, bytes: usize) -> wgpu::Buffer {
        use wgpu::BufferUsages as U;
        let mappable = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
        // Memory that can be read back is never the card's own.
        let kind = match self.device.features().contains(mappable) {
            true => U::MAP_READ,
            false => U::empty(),
        };
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes as u64).max(16).next_multiple_of(16),
            usage: kind | U::COPY_SRC | U::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Finishes what is under way and gives back memory that is no longer used.
    pub fn settle(&self) -> Result<()> {
        self.queue.submit([]);
        self.wait()
    }

    pub fn upload_floats(&self, data: &[f32]) -> wgpu::Buffer {
        let buffer = self.buffer(data.len() * 4);
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    }

    /// Waits until the card has done this piece of work.
    pub fn wait_for(&self, work: wgpu::SubmissionIndex) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(work),
                timeout: None,
            })
            .map(drop)
            .map_err(|e| anyhow!("the graphics card stopped answering: {e}"))
    }

    pub fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(drop)
            .map_err(|e| anyhow!("the graphics card stopped answering: {e}"))
    }

    /// Reads a buffer made with `reader`. Call after submitting the copy into it.
    pub fn read(&self, buffer: &wgpu::Buffer) -> Result<Vec<f32>> {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()?.context("can't read from the graphics card")?;
        let view = buffer
            .get_mapped_range(..)
            .map_err(|e| anyhow!("can't read from the graphics card: {e}"))?;
        let out = bytemuck::pod_collect_to_vec(&view[..]);
        drop(view);
        buffer.unmap();
        Ok(out)
    }

    pub fn reader(&self, bytes: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
}

/// WGSL that joins the partial results of a workgroup, so all of it knows the total.
fn reducers(subgroups: bool) -> String {
    let mut out = String::new();
    for (name, ty, op, sub) in [
        ("total", "f32", "r = r + part[i];", "subgroupAdd"),
        ("total4", "vec4<f32>", "r = r + part4[i];", "subgroupAdd"),
        ("highest", "f32", "r = max(r, part[i]);", "subgroupMax"),
    ] {
        out += &if subgroups {
            format!("fn {name}(v: {ty}, lid: u32) -> {ty} {{ return {sub}(v); }}\n")
        } else {
            let store = if ty == "f32" { "part" } else { "part4" };
            format!(
                "fn {name}(v: {ty}, lid: u32) -> {ty} {{
                    workgroupBarrier(); {store}[lid] = v; workgroupBarrier();
                    var r = {store}[0];
                    for (var i = 1u; i < 32u; i++) {{ {op} }}
                    return r;
                }}\n"
            )
        };
    }
    if !subgroups {
        out +=
            "var<workgroup> part: array<f32, 32>;\nvar<workgroup> part4: array<vec4<f32>, 32>;\n";
    }
    out
}

fn source(s: Shader, subgroups: bool, exact: bool) -> String {
    let types: &[&str] = match s {
        Shader::MatMul { tokens: 1, .. } => &["vec4<u32>", "u32", "vec4<f32>", "f32", "vec2<u32>"],
        Shader::MatMul { .. } => &["vec4<u32>", "u32", "vec4<f32>", "f32", "u32"],
        Shader::MatMulSmall { .. } | Shader::Sweep { .. } => {
            &["vec4<u32>", "u32", "vec4<u32>", "vec2<f32>", "f32", "u32"]
        }
        Shader::Swish => &["vec4<f32>"; 3],
        Shader::Pick { .. } => &["f32", "vec2<u32>"],
        Shader::Choose { .. } => &["f32", "f32", "vec2<u32>"],
        Shader::Ease => &["vec4<f32>", "f32"],
        Shader::Halves { .. } => &["vec4<f32>"; 2],
        Shader::Rate => &["vec2<u32>", "f32"],
        Shader::Lead => &["vec4<f32>"; 3],
        Shader::Group => &["vec2<u32>", "u32", "u32"],
        Shader::PickBias => &["vec4<f32>", "vec4<f32>", "vec2<u32>"],
        Shader::Merge { .. } => &["vec4<f32>", "vec2<u32>", "vec4<f32>"],
        Shader::Shrink => &["vec4<f32>", "vec4<u32>", "vec2<f32>"],
        Shader::Norm { .. } | Shader::Gate { .. } | Shader::Mix => &["vec4<f32>"; 3],
        Shader::Heads { cache: true, .. } => &[
            "vec4<f32>",
            "vec4<f32>",
            "vec4<f32>",
            "vec2<u32>",
            "vec4<f32>",
        ],
        Shader::Heads { .. } => &["vec4<f32>"; 5],
        Shader::LayerNorm { .. } => &["vec4<f32>"; 4],
        Shader::Scores { .. } => &["vec4<f32>", "vec2<u32>", "f32"],
        Shader::Attend { .. } => &["vec4<f32>", "vec2<u32>", "vec2<u32>", "vec4<f32>"],
        Shader::Softmax { .. } => &["f32"; 2],
        Shader::Blend { .. } => &["f32", "vec2<u32>", "vec4<f32>"],
        Shader::Add | Shader::Bias | Shader::Spread | Shader::Sift => &["vec4<f32>"; 2],
        Shader::Unit | Shader::Clamp => &["vec4<f32>"],
        Shader::Conv | Shader::Short => &["vec4<f32>"; 4],
        Shader::Cross => &["vec4<f32>"; 3],
        Shader::Near => &["vec4<f32>"; 5],
        Shader::Delta | Shader::DeltaWide => {
            &["vec4<f32>", "f32", "f32", "f32", "vec4<f32>", "f32"]
        }
    };
    let mut out = String::new();
    out += "struct P { a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32 }\nvar<immediate> p: P;\n";
    for (i, (access, ty)) in s.bindings().chars().zip(types).enumerate() {
        let access = if access == 'r' { "read" } else { "read_write" };
        out += &format!("@group(0) @binding({i}) var<storage, {access}> b{i}: array<{ty}>;\n");
    }
    let simple = matches!(
        s,
        Shader::Scores { .. }
            | Shader::Add
            | Shader::Clamp
            | Shader::Bias
            | Shader::Gate { .. }
            | Shader::Halves { .. }
            | Shader::Rate
            | Shader::Swish
            | Shader::Group
            | Shader::PickBias
            | Shader::Merge { .. }
            | Shader::Shrink
            | Shader::Spread
            | Shader::Mix
            | Shader::Sift
            | Shader::Ease
            | Shader::Short
            | Shader::Cross
            | Shader::Near
            | Shader::Conv
            | Shader::Delta
    );
    if !simple {
        out += &reducers(subgroups);
    }
    let size = match s {
        Shader::Sweep { wide, steps, .. } => {
            let room = steps * wide * 32;
            out += &format!("var<workgroup> part: array<f32, {room}>;\n");
            wide * 32
        }
        _ if simple => 64,
        _ => 32,
    };
    // What a matrix product reads is stored in this order, so that neighbouring
    // invocations read neighbouring values. n: vec4s in a row
    out += "fn spread(i: u32, n: u32) -> u32 { return (i % 8u) * (n / 8u) + i / 8u; }\n";
    // The tanh form. Limited, because tanh of a large number breaks on some cards.
    out += "fn gelu(v: vec4<f32>) -> vec4<f32> {
        let t = clamp(0.7978846 * (v + 0.044715 * v * v * v), vec4<f32>(-15.0), vec4<f32>(15.0));
        return 0.5 * v * (1.0 + tanh(t)); }\n";
    // What 4-bit values stand for in `Format::Mx`, plus 12, for four at a time.
    out += "fn steps(n: u32) -> u32 {
        let one = n & 0x01010101u;
        let far = ((n >> 1u) & 0x01010101u) * 255u;
        let big = ((n >> 2u) & 0x01010101u) * 255u;
        let minus = ((n >> 3u) & 0x01010101u) * 255u;
        let two = (one << 1u) + 0x04040404u;
        let size = ((n & 0x03030303u) & ~big) | ((two + (two & far)) & big);
        return 0x0c0c0c0cu + (size & ~minus) - (size & minus); }\n";
    out += "fn load(v: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)); }\n";
    out += &format!(
        "@compute @workgroup_size({size})
        fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32,
                @builtin(global_invocation_id) gid: vec3<u32>{}) {{\n{}\n}}\n",
        if subgroups {
            ", @builtin(subgroup_invocation_id) sid: u32, @builtin(subgroup_id) sg: u32"
        } else {
            ""
        },
        body(s, exact)
    );
    out
}

fn body(s: Shader, exact: bool) -> String {
    match s {
        // a: rows, b: 32-value blocks in a row
        Shader::MatMul {
            format,
            tokens,
            rows,
            pick,
        } => matmul(format, tokens, rows, pick),
        Shader::MatMulSmall {
            format,
            tokens,
            rows,
            pick,
        } => matmul_small(format, tokens, rows, exact, pick),
        Shader::Sweep {
            format,
            tokens,
            rows,
            wide,
            steps,
            pick,
        } => sweep(format, tokens, rows, [wide, steps], pick),
        // a: 32-value blocks in a row, b: blocks in all
        Shader::Shrink => "
            let n = wid.x * 64u + lid;
            if (n >= p.b) { return; }
            let at = n / p.a * 8u * p.a + n % p.a;
            var top = vec4<f32>(0.0);
            for (var v = 0u; v < 8u; v++) { top = max(top, abs(b0[at + v * p.a])); }
            let s = max(max(top.x, top.y), max(top.z, top.w)) / 127.0;
            let k = select(0.0, 1.0 / s, s > 0.0);
            var sum = vec4<i32>(0);
            for (var h = 0u; h < 2u; h++) {
                var out: vec4<u32>;
                for (var v = 0u; v < 4u; v++) {
                    let q = vec4<i32>(round(b0[at + (h * 4u + v) * p.a] * k));
                    sum += q;
                    out[v] = pack4xI8(q);
                }
                b1[(n / p.a * 2u + h) * p.a + n % p.a] = out;
            }
            b2[n] = vec2<f32>(s, s * f32(sum.x + sum.y + sum.z + sum.w));"
            .into(),
        // a: vec4s in a row, b: epsilon
        Shader::Norm { spread } => format!(
            "let at = wid.x * p.a;
            var sum = 0.0;
            for (var i = lid; i < p.a; i += 32u) {{ sum += dot(b0[at + i], b0[at + i]); }}
            let k = inverseSqrt(total(sum, lid) / f32(p.a * 4u) + bitcast<f32>(p.b));
            for (var i = lid; i < p.a; i += 32u) {{ b2[at + {}] = b0[at + i] * b1[i] * k; }}",
            if spread { "spread(i, p.a)" } else { "i" }
        ),
        // a: vec4s in a row, b: epsilon
        Shader::LayerNorm { spread } => format!(
            "let at = wid.x * p.a; let n = f32(p.a * 4u);
            var sum = 0.0;
            for (var i = lid; i < p.a; i += 32u) {{ sum += dot(b0[at + i], vec4<f32>(1.0)); }}
            let mean = total(sum, lid) / n;
            sum = 0.0;
            for (var i = lid; i < p.a; i += 32u) {{ let v = b0[at + i] - mean; sum += dot(v, v); }}
            let k = inverseSqrt(total(sum, lid) / n + bitcast<f32>(p.b));
            for (var i = lid; i < p.a; i += 32u) {{
                b3[at + {}] = (b0[at + i] - mean) * k * b1[i] + b2[i];
            }}",
            if spread { "spread(i, p.a)" } else { "i" }
        ),
        // a: vec4s in all, c: lowest, d: highest
        Shader::Clamp => "let i = wid.x * 64u + lid;
            if (i < p.a) {
                b0[i] = clamp(b0[i], vec4<f32>(bitcast<f32>(p.c)), vec4<f32>(bitcast<f32>(p.d)));
            }"
        .into(),
        // a: vec4s in all, b: vec4s in a row
        Shader::Spread => "let i = wid.x * 64u + lid;
            if (i < p.a) { b1[i / p.b * p.b + spread(i % p.b, p.b)] = b0[i]; }"
            .into(),
        // a: vec4s in all, b: vec4s in a row, c: vec4s in a row of b1, d: where to start in it
        Shader::Mix => "let i = wid.x * 64u + lid;
            if (i < p.a) {
                let row = i / p.b; let j = i % p.b;
                b2[row * p.b + spread(j, p.b)] = gelu(b0[i]) * b1[row * p.c + p.d + j];
            }"
        .into(),
        // a: vec4s in all, b: vec4s in a row
        Shader::Sift => {
            "let i = wid.x * 64u + lid;
            if (i < p.a) { b0[i / p.b * p.b + spread(i % p.b, p.b)] *= 1.0 / (1.0 + exp(-b1[i])); }"
                .into()
        }
        // a: vec4s in all, b: vec4s in a row, c: vec4s in a head, d: heads
        Shader::Ease => "let i = wid.x * 64u + lid;
            if (i < p.a) {
                let row = i / p.b; let j = i % p.b;
                b0[row * p.b + spread(j, p.b)] *= 1.0 / (1.0 + exp(-b1[row * p.d + j / p.c]));
            }"
        .into(),
        // a: vec4s in a part of a row, b: tokens, c: rows in the state, oldest first
        Shader::Short => "let i = wid.x * 64u + lid;
            if (i >= p.a) { return; }
            var old: array<vec4<f32>, 8>;
            for (var j = 0u; j < p.c; j++) { old[j] = b2[j * p.a + i]; }
            for (var t = 0u; t < p.b; t++) {
                let at = t * 3u * p.a + i;
                old[p.c] = b0[at] * b0[at + 2u * p.a];
                var sum = vec4<f32>(0.0);
                for (var j = 0u; j <= p.c; j++) {
                    sum += b1[j * p.a + i] * old[j];
                    if (j > 0u) { old[j - 1u] = old[j]; }
                }
                b3[t * p.a + spread(i, p.a)] = b0[at + p.a] * sum;
            }
            for (var j = 0u; j < p.c; j++) { b2[j * p.a + i] = old[j]; }"
            .into(),
        // a: vec4s in all, b: vec4s in a part of a row, c: first position
        Shader::Cross => "let i = wid.x * 64u + lid;
            if (i < p.a) {
                let at = i / p.b * 3u * p.b + i % p.b;
                b1[p.c * p.b + i] = b0[at] * b0[at + 2u * p.b];
                b2[i] = b0[at + p.b];
            }"
        .into(),
        // a: vec4s in all, b: vec4s in a row, c: first position, d: positions. A place
        // holds its row, its column, and how many columns there are.
        Shader::Near => "let i = wid.x * 64u + lid;
            let t = i / p.b; let j = i % p.b;
            let pos = p.c + t;
            if (i >= p.a || pos >= p.d) { return; }
            let place = b3[pos];
            let x = u32(place.y); let across = u32(place.z);
            var sum = vec4<f32>(0.0);
            for (var k = 0u; k < 9u; k++) {
                let to = pos + k / 3u * across + k % 3u;
                let side = x + k % 3u;
                if (side < 1u || side > across || to < across + 1u) { continue; }
                let there = to - across - 1u;
                if (there < p.d) { sum += b1[k * p.b + j] * b0[there * p.b + j]; }
            }
            b4[t * p.b + spread(j, p.b)] = b2[i] * sum;"
            .into(),
        // a: vec4s in a row, b: tokens. The state holds the last three rows, oldest first.
        Shader::Conv => "let i = wid.x * 64u + lid;
            if (i >= p.a) { return; }
            var x = b2[i]; var y = b2[p.a + i]; var z = b2[2u * p.a + i];
            for (var t = 0u; t < p.b; t++) {
                let now = b0[t * p.a + i];
                let v = b1[i] * x + b1[p.a + i] * y + b1[2u * p.a + i] * z + b1[3u * p.a + i] * now;
                b3[t * p.a + i] = v / (1.0 + exp(-v));
                x = y; y = z; z = now;
            }
            b2[i] = x; b2[p.a + i] = y; b2[2u * p.a + i] = z;"
            .into(),
        // a: vec4s in a head, b: vec4s in a row, c: q heads, d: epsilon, e: scale for q
        Shader::Unit => "let at = wid.y * p.b + wid.x * p.a;
            var sum = 0.0;
            for (var i = lid; i < p.a; i += 32u) { sum += dot(b0[at + i], b0[at + i]); }
            let k = inverseSqrt(total(sum, lid) + bitcast<f32>(p.d))
                * select(1.0, bitcast<f32>(p.e), wid.x < p.c);
            for (var i = lid; i < p.a; i += 32u) { b0[at + i] *= k; }"
            .into(),
        // a: vec4s in a head, b: vec4s in a row, c: heads of q and k, d: heads of v, e: tokens
        // Each invocation looks after one column of the memory, so none waits for another.
        Shader::Delta => "let v = wid.x * 64u + lid; let h = wid.y;
            if (v >= p.a * 4u) { return; }
            let at = (h * p.a * 4u + v) * p.a;
            let q = h % p.c * p.a; let k = q + p.c * p.a;
            let value = 2u * p.c * p.a + h * p.a + v / 4u;
            var seen = 0.0;
            for (var i = 0u; i < p.a; i++) { seen += dot(b4[at + i], b0[k + i]); }
            for (var t = 0u; t < p.e; t++) {
                let x = b1[t * p.d + h] + b3[p.d + h];
                let fade = exp((max(x, 0.0) + log(1.0 + exp(-abs(x)))) * b3[h]);
                let row = t * p.b; let next = min(t + 1u, p.e - 1u) * p.b;
                let fix = (b0[row + value][v % 4u] - seen * fade) / (1.0 + exp(-b2[t * p.d + h]));
                seen = 0.0;
                var out = 0.0;
                for (var i = 0u; i < p.a; i++) {
                    let m = b4[at + i] * fade + b0[row + k + i] * fix;
                    b4[at + i] = m;
                    out += dot(m, b0[row + q + i]);
                    seen += dot(m, b0[next + k + i]);
                }
                b5[(t * p.d + h) * p.a * 4u + v] = out;
            }"
        .into(),
        // same as Delta
        Shader::DeltaWide => delta_wide(),
        // a: vec4s in a head, b: heads, c: first position, d: cache length, e: epsilon,
        // f: vec4s in each half that turns, g: how much longer turning makes them, or 0
        Shader::Heads {
            rotate,
            norm,
            cache,
            grid,
        } => {
            let (weigh, prepare) = if norm {
                (
                    " * b2[I] * k",
                    "var sum = 0.0;
                    for (var i = lid; i < p.a; i += 32u) { sum += dot(b0[at + i], b0[at + i]); }
                    let k = inverseSqrt(total(sum, lid) / f32(p.a * 4u) + bitcast<f32>(p.e));",
                )
            } else {
                ("", "")
            };
            let val = |i: &str| format!("(b0[at + {i}]{})", weigh.replace('I', i));
            let put = |i: &str, v: &str| {
                if cache {
                    format!(
                        "{{ let v = {v}; b3[to + {i} * 32u] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw)); }}"
                    )
                } else {
                    format!("b3[to + {i}] = {v};")
                }
            };
            // With a grid, one table for each of the place's numbers.
            let turn = |i: &str, n: &str| {
                if grid {
                    format!(
                        "(place.x * b1[{i}] + place.y * b1[{n} + {i}] + place.z * b1[2u * {n} + {i}])"
                    )
                } else {
                    format!("f32(pos) * b1[{i}]")
                }
            };
            let place = match grid {
                true => "let place = b4[pos % arrayLength(&b4)];",
                false => "",
            };
            let to = if cache {
                // The cache keeps 32 positions side by side, so that neighbouring
                // invocations read neighbouring values.
                "(wid.y * p.d + pos / 32u * 32u) * p.a + pos % 32u"
            } else {
                "at"
            };
            let work = match rotate {
                Rotate::None => format!(
                    "for (var i = lid; i < p.a; i += 32u) {{ {} }}",
                    put("i", &val("i"))
                ),
                Rotate::Pairs => format!(
                    "for (var i = lid; i < p.a; i += 32u) {{
                        let f = b1[i / 2u];
                        let t = f32(pos) * select(f.xy, f.zw, (i & 1u) == 1u);
                        let c = cos(t); let s = sin(t); let v = {};
                        let r = vec4<f32>(v.x * c.x - v.y * s.x, v.x * s.x + v.y * c.x,
                                          v.z * c.y - v.w * s.y, v.z * s.y + v.w * c.y);
                        {}
                    }}",
                    val("i"),
                    put("i", "r")
                ),
                Rotate::Halves => format!(
                    "let n = p.f;
                    let tall = select(bitcast<f32>(p.g), 1.0, p.g == 0u);
                    for (var i = 2u * n + lid; i < p.a; i += 32u) {{ {} }}
                    for (var i = lid; i < n; i += 32u) {{
                        let j = i + n;
                        let t = {};
                        let c = cos(t) * tall; let s = sin(t) * tall; let x = {}; let y = {};
                        {} {}
                    }}",
                    put("i", &val("i")),
                    turn("i", "n"),
                    val("i"),
                    val("j"),
                    put("i", "(x * c - y * s)"),
                    put("j", "(x * s + y * c)")
                ),
                Rotate::Quarters => format!(
                    "let n = p.f / 2u;
                    for (var r = lid; r < p.f; r += 32u) {{
                        let i = r + r / n * n; let j = i + n;
                        let t = {};
                        let c = cos(t); let s = sin(t); let x = {}; let y = {};
                        {} {}
                    }}",
                    turn("r", "p.f"),
                    val("i"),
                    val("j"),
                    put("i", "(x * c - y * s)"),
                    put("j", "(x * s + y * c)")
                ),
            };
            format!(
                "let at = (wid.x * p.b + wid.y) * p.a;
                let pos = p.c + wid.x;
                let to = {to};
                {place}
                {prepare}
                {work}"
            )
        }
        // a: vec4s in a head, b: heads, c: first position, d: cache length,
        // e: positions, f: heads that share a key, g: scale, h: how far back to look, plus
        // 1 << 31 to look ahead, too
        Shader::Scores { tokens, soft } => {
            let each = |f: &dyn Fn(usize) -> String| (0..tokens).map(f).collect::<String>();
            format!(
                "let at = (wid.y * 64u + lid) * {KEYS}u;
                if (at >= p.e) {{ return; }}
                let first = wid.x * {tokens}u;
                let k = (wid.z / p.f * p.d + at / 32u * 32u) * p.a + at % 32u;
                {}
                for (var i = 0u; i < p.a; i++) {{
                    let n = k + i * 32u;
                    let keys = mat4x4<f32>(load(b1[n]), load(b1[n + 1u]), load(b1[n + 2u]), load(b1[n + 3u]));
                    {}
                }}
                let scale = bitcast<f32>(p.g);
                {}",
                each(&|t| format!("var s{t} = vec4<f32>(0.0);\n")),
                each(&|t| format!(
                    "s{t} += b0[((first + {t}u) * p.b + wid.z) * p.a + i] * keys;\n"
                )),
                each(&|t| format!(
                    "{{ let now = p.c + first + {t}u;
                    for (var j = 0u; j < min({KEYS}u, p.e - at); j++) {{
                        b2[((first + {t}u) * p.b + wid.z) * p.e + at + j] =
                            select(-1e30, {}, select(
                                p.h >> 31u == 1u && (p.h >> 30u == 2u || at + j - now < (p.h & 0x3fffffffu)),
                                now - at - j < (p.h & 0x3fffffffu), at + j <= now));
                    }} }}\n",
                    squeezed(&format!("s{t}[j] * scale"), soft)
                )),
            )
        }
        // same as Scores
        Shader::Attend { n4, soft } => attend(n4, soft),
        // a: positions, b: heads
        Shader::Softmax { sink } => format!(
            "
            let at = (wid.y * p.b + wid.x) * p.a;
            var top = -1e30;
            for (var i = lid; i < p.a; i += 32u) {{ top = max(top, b0[at + i]); }}
            top = highest(top, lid);
            var sum = 0.0;
            {}
            for (var i = lid; i < p.a; i += 32u) {{
                sum += exp(b0[at + i] - top);
            }}
            let k = 1.0 / total(sum, lid);
            for (var i = lid; i < p.a; i += 32u) {{ b0[at + i] = exp(b0[at + i] - top) * k; }}",
            if sink {
                "top = max(top, b1[wid.x]); if (lid == 0u) { sum = exp(b1[wid.x] - top); }"
            } else {
                ""
            }
        ),
        // same as Scores
        Shader::Blend { tokens } => {
            let each = |f: &dyn Fn(usize) -> String| (0..tokens).map(f).collect::<String>();
            format!(
                "let first = wid.x * {tokens}u;
                let n = p.a * p.b;
                let v = wid.z / p.f * p.d * p.a + wid.y * {VALUES}u * 32u + lid;
                {}
                for (var i = lid; i < p.e; i += 32u) {{
                    let c = v + (i - lid) * p.a;
                    let value0 = load(b1[c]); let value1 = load(b1[c + 32u]);
                    {}
                }}
                {}
                if (lid == 0u) {{ {} }}",
                each(&|t| format!("var s{t} = vec4<f32>(0.0); var z{t} = vec4<f32>(0.0);\n")),
                each(&|t| format!(
                    "{{ let k = b0[((first + {t}u) * p.b + wid.z) * p.e + i]; s{t} += k * value0; z{t} += k * value1; }}\n"
                )),
                each(&|t| format!("let r{t} = total4(s{t}, lid); let y{t} = total4(z{t}, lid);\n")),
                each(&|t| format!(
                    "{{ let i = wid.z * p.a + wid.y * {VALUES}u; let at = (first + {t}u) * n;
                    b2[at + spread(i, n)] = r{t}; b2[at + spread(i + 1u, n)] = y{t}; }}\n"
                )),
            )
        }
        // a: vec4s in all, b: vec4s in a row
        Shader::Swish => "let i = wid.x * 64u + lid;
            if (i < p.a) {
                let g = min(b0[i], vec4<f32>(7.0));
                b2[i / p.b * p.b + spread(i % p.b, p.b)] = g / (1.0 + exp(-1.702 * g))
                    * (1.0 + clamp(b1[i], vec4<f32>(-7.0), vec4<f32>(7.0)));
            }"
        .into(),
        // a: experts. Each one's rank is the number of better ones.
        Shader::Pick { used } => format!(
            "let at = wid.x * p.a;
            var top = -1e30;
            for (var i = lid; i < p.a; i += 32u) {{ top = max(top, b0[at + i]); }}
            top = highest(top, lid);
            var rank: array<u32, 8>;
            var sum = 0.0;
            for (var i = lid; i < p.a; i += 32u) {{
                let v = b0[at + i];
                var n = 0u;
                for (var j = 0u; j < p.a; j++) {{
                    let w = b0[at + j];
                    n += u32(w > v || (w == v && j < i));
                }}
                rank[i / 32u] = n;
                if (n < {used}u) {{ sum += exp(v - top); }}
            }}
            let k = 1.0 / total(sum, lid);
            for (var i = lid; i < p.a; i += 32u) {{
                let n = rank[i / 32u];
                if (n < {used}u) {{
                    b1[wid.x * {used}u + n] = vec2<u32>(i, bitcast<u32>(exp(b0[at + i] - top) * k));
                }}
            }}"
        ),
        // a: experts
        Shader::Choose { used } => format!(
            "let at = wid.x * p.a;
            var rank: array<u32, 8>;
            var sum = 0.0;
            for (var i = lid; i < p.a; i += 32u) {{
                let k = 1.0 / (1.0 + exp(-b0[at + i]));
                let v = k + b1[i];
                var n = 0u;
                for (var j = 0u; j < p.a; j++) {{
                    let w = 1.0 / (1.0 + exp(-b0[at + j])) + b1[j];
                    n += u32(w > v || (w == v && j < i));
                }}
                rank[i / 32u] = n;
                if (n < {used}u) {{ sum += k; }}
            }}
            let all = 1.0 / total(sum, lid);
            for (var i = lid; i < p.a; i += 32u) {{
                let n = rank[i / 32u];
                if (n < {used}u) {{
                    let k = 1.0 / (1.0 + exp(-b0[at + i]));
                    b2[wid.x * {used}u + n] = vec2<u32>(i, bitcast<u32>(k * all));
                }}
            }}"
        ),
        // a: picks in all, b and c: workgroups for the rows of an expert, for its
        // two sizes. One invocation does it all, which is quick enough.
        Shader::Group => format!(
            "if (lid != 0u) {{ return; }}
            var open: array<u32, 256>;
            for (var i = 0u; i < 256u; i++) {{ open[i] = 0u; }}
            var groups = 0u;
            for (var i = 0u; i < p.a; i++) {{
                let e = b0[i].x;
                // The number of its group and how many are in it, so that nothing
                // has to be read back.
                var g = open[e];
                if (g == 0u) {{
                    groups += 1u;
                    g = groups * 16u;
                    b1[(groups - 1u) * {GROUP}u] = e;
                }}
                let at = (g / 16u - 1u) * {GROUP}u;
                let n = g % 16u;
                b1[at + 2u + n] = i;
                b1[at + 1u] = n + 1u;
                open[e] = select(g + 1u, 0u, n + 1u == {WIDE}u);
            }}
            b2[0] = p.b; b2[1] = groups; b2[2] = 1u;
            b2[3] = p.c; b2[4] = groups; b2[5] = 1u;"
        ),
        // a: vec4s in all, b: vec4s in a row
        Shader::Halves { gelu } => format!(
            "let i = wid.x * 64u + lid;
            if (i < p.a) {{
                let at = i / p.b * p.b;
                let g = b0[at + i];
                b1[at + spread(i % p.b, p.b)] = {} * b0[at + i + p.b];
            }}",
            if gelu {
                "gelu(g)"
            } else {
                "g / (1.0 + exp(-g))"
            }
        ),
        // a: picks in all
        Shader::Rate => "let i = wid.x * 64u + lid;
            if (i < p.a) { b0[i].y = bitcast<u32>(bitcast<f32>(b0[i].y) * b1[b0[i].x]); }"
            .into(),
        // a: vec4s in a row. b0 is in the order matrix products read.
        Shader::Lead => "let at = wid.x * p.a;
            var sum = 0.0;
            for (var i = lid; i < p.a; i += 32u) { sum += dot(b0[at + spread(i, p.a)], b1[i]); }
            let k = 1.0 / (1.0 + exp(-total(sum, lid)));
            for (var i = lid; i < p.a; i += 32u) { b2[at + i] *= k; }"
            .into(),
        // a: vec4s in all, b: vec4s in a row
        Shader::PickBias => "let i = wid.x * 64u + lid;
            if (i < p.a) { b0[i] += b1[b2[i / p.b].x * p.b + i % p.b]; }"
            .into(),
        // a: vec4s in all, b: vec4s in a row
        Shader::Merge { used } => format!(
            "let i = wid.x * 64u + lid;
            if (i >= p.a) {{ return; }}
            let first = i / p.b * {used}u;
            var sum = vec4<f32>(0.0);
            for (var j = 0u; j < {used}u; j++) {{
                sum += b0[(first + j) * p.b + i % p.b] * bitcast<f32>(b1[first + j].y);
            }}
            b2[i] = sum;"
        ),
        // a: vec4s in all, c: scale for the result
        Shader::Add => "let i = wid.x * 64u + lid;
            if (i < p.a) { b0[i] = (b0[i] + b1[i]) * bitcast<f32>(p.c); }"
            .into(),
        // a: vec4s in all, b: vec4s in a row
        Shader::Bias => "let i = wid.x * 64u + lid; if (i < p.a) { b0[i] += b1[i % p.b]; }".into(),
        // a: vec4s in all, b: vec4s in a row
        Shader::Gate { gelu } => format!(
            "let i = wid.x * 64u + lid;
            if (i < p.a) {{
                let g = b0[i];
                b2[i / p.b * p.b + spread(i % p.b, p.b)] = {} * b1[i];
            }}",
            if gelu {
                "gelu(g)"
            } else {
                "g / (1.0 + exp(-g))"
            }
        ),
    }
}

/// Workgroups for `Scores` with `t` tokens, and keys up to `end`. Groups that read
/// the same keys run at the same time, so that the card reads them once.
pub fn scores_size(t: usize, end: usize, heads: u32) -> [u32; 3] {
    let across = if t == 1 { 1 } else { t.div_ceil(WIDE) };
    [across as u32, end.div_ceil(64 * KEYS) as u32, heads]
}

/// The same for `Blend`, with `n4` vec4s in a head.
pub fn blend_size(t: usize, n4: u32, heads: u32) -> [u32; 3] {
    let across = if t == 1 { 1 } else { t.div_ceil(WIDE) };
    [across as u32, n4 / VALUES as u32, heads]
}

/// Keys that one invocation of `Scores` compares, and vec4s of values that one
/// workgroup of `Blend` adds up. Together they share the reads of the other side.
const KEYS: usize = 4;
const VALUES: usize = 2;

/// Rows per workgroup in a matrix product.
pub const ROWS: usize = 4;

/// WGSL that reads the scale and minimum of a block of 4-bit weights.
fn scales(format: Format, r: &str) -> String {
    match format {
        Format::Q4 | Format::Mx => format!(
            "let z{r} = unpack2x16float(b1[at{r} / 2u]);
            let sc{r} = select(z{r}.x, z{r}.y, (at{r} & 1u) == 1u) * vec2<f32>(1.0, {}.0);\n",
            if format == Format::Mx { 12 } else { 8 }
        ),
        _ => format!(
            "let u{r} = at{r} / 8u * 5u;
            let sc{r} = vec2<f32>(unpack4xU8(b1[u{r} + at{r} % 8u / 2u] >> (at{r} % 2u * 16u)).xy)
                * unpack2x16float(b1[u{r} + 4u]);\n"
        ),
    }
}

/// Row `r` of `count`, token `t` of `tokens`, and `v`, which counts the eight
/// vec4s in a block of 32 weights. Few values are held at once: cards slow down
/// badly when a shader needs more than their registers can take.
///
/// With `pick`, c is how many experts each token has if they share its row of x,
/// and otherwise 1.
fn matmul(format: Format, tokens: usize, count: usize, pick: bool) -> String {
    let xyzw = ["x", "y", "z", "w"];
    let rows = |f: &dyn Fn(usize) -> String| (0..count).map(f).collect::<String>();
    let each = |f: &dyn Fn(usize) -> String| (0..tokens).map(f).collect::<String>();
    let fetch = rows(&|r| {
        let at = format!("let at{r} = (skip + base + {r}u) * p.b + i;\n");
        at + &match format {
            Format::Q4 | Format::Q4K | Format::Mx => {
                format!("let m{r} = b0[at{r}];\n") + &scales(format, &r.to_string())
            }
            Format::Q6 => format!(
                "let m{r} = b0[at{r}]; let h{r} = vec2<u32>(b1[at{r} * 3u], b1[at{r} * 3u + 1u]);
                let sc{r} = unpack2x16float(b1[at{r} * 3u + 2u]);\n"
            ),
            Format::Q8 => format!(
                "let m{r}_0 = b0[at{r} * 2u]; let m{r}_1 = b0[at{r} * 2u + 1u];
                let sc{r} = unpack2x16float(b1[at{r}]);\n"
            ),
        }
    });
    let weights = |r: usize, v: usize| {
        let nibble = format!("((m{r}.{} >> {}u) & 0x0f0f0f0fu)", xyzw[v / 2], v % 2 * 4);
        let half = xyzw[v / 4];
        match format {
            Format::Mx => format!("vec4<f32>(unpack4xU8(steps({nibble}))) * sc{r}.x - sc{r}.y"),
            Format::Q4 | Format::Q4K => {
                format!("vec4<f32>(unpack4xU8({nibble})) * sc{r}.x - sc{r}.y")
            }
            Format::Q6 => format!(
                "(vec4<f32>(unpack4xU8({nibble} | (((h{r}.{half} >> {}u) & 0x03030303u) << 4u))) - 32.0) * sc{r}.{half}",
                v % 4 * 2
            ),
            Format::Q8 => format!(
                "vec4<f32>(unpack4xI8(m{r}_{}.{})) * sc{r}.{half}",
                v / 4,
                xyzw[v % 4]
            ),
        }
    };
    let work: String = (0..8)
        .map(|v| {
            let x = each(&|t| format!("let x{t} = b2[(from{t} * 8u + {v}u) * p.b + i];\n"));
            let q = rows(&|r| {
                let sums = each(&|t| format!("{} += dot(q, x{t});\n", slot(t * count + r, count)));
                format!("{{ let q = {};\n{sums}}}\n", weights(r, v))
            });
            format!("{{ {x}{q} }}\n")
        })
        .collect();
    let picks = pick.then_some("b4");
    finish(tokens, count, &format!("{fetch}{work}"), "b3", false, picks)
}

/// Like `matmul`, with x as signed bytes. Sums stay whole numbers within a block
/// and get their scales at its end.
fn matmul_small(format: Format, tokens: usize, count: usize, exact: bool, pick: bool) -> String {
    let (xs, work) = small_work(format, tokens, count);
    let picks = pick.then_some("b5");
    finish(tokens, count, &(xs + &work), "b4", exact, picks)
}

/// Columns of the memory that one workgroup of `DeltaWide` looks after.
pub const COLUMNS: usize = 16;

/// See `Shader::DeltaWide`. For a column S of the memory, each token does
///   fix = gate * (value - fade * S.k), S = fade * S + fix * k, out = S.q
/// so what a token adds depends on the tokens before it only through products of
/// their k and q, which are the same for all columns. With those, S has to be read
/// and written just once for all tokens. Each invocation has one vec4 of S, and in
/// the end one of the 32 products of two columns with all k and q.
fn delta_wide() -> String {
    let n = WIDE;
    let each = |f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<String>();
    // How much of what token j added is left after token t.
    let left = |j: usize, t: usize| match j == t {
        true => "1.0".into(),
        false => format!("p{j}_{t}"),
    };
    let mut small = String::new();
    for t in 0..n {
        small += &format!(
            "let x{t} = b1[(b + {t}u) * p.d + h] + b3[p.d + h];
            let f{t} = select(1.0, exp((max(x{t}, 0.0) + log(1.0 + exp(-abs(x{t})))) * b3[h]), b + {t}u < p.e);
            let g{t} = select(0.0, 1.0 / (1.0 + exp(-b2[(b + {t}u) * p.d + h])), b + {t}u < p.e);\n"
        );
        small += &match t {
            0 => "let all0 = f0;\n".into(),
            _ => format!("let all{t} = all{} * f{t};\n", t - 1),
        };
        for j in 0..t {
            small += &match j + 1 == t {
                true => format!("let p{j}_{t} = f{t};\n"),
                false => format!("let p{j}_{t} = p{j}_{} * f{t};\n", t - 1),
            };
        }
    }
    // Products of each k with the k and q of later tokens, four at a time.
    let pairs: Vec<_> = (0..n)
        .flat_map(|t| (0..=t).map(move |j| (j, t)))
        .flat_map(|(j, t)| [("k", j, t), ("q", j, t)])
        .filter(|(part, j, t)| *part == "q" || j < t)
        .collect();
    for (i, four) in pairs.chunks(4).enumerate() {
        let mut dots: Vec<_> = four
            .iter()
            .map(|(part, j, t)| format!("dot(k{j}, {part}{t})"))
            .collect();
        dots.resize(4, "0.0".into());
        small += &format!("let d{i} = subgroupAdd(vec4<f32>({}));\n", dots.join(", "));
        for ((part, j, t), c) in four.iter().zip(["x", "y", "z", "w"]) {
            small += &format!("let {part}{j}_{t} = d{i}.{c};\n");
        }
    }
    // The corrections solve a triangle of equations. w: its inverse.
    small += "var m: array<f32, 128>;\n";
    for t in 0..n {
        for j in 0..t {
            let parts: Vec<_> = (j..t)
                .map(|i| {
                    let more = if i == j {
                        String::new()
                    } else {
                        format!(" * w{j}_{i}")
                    };
                    format!("{} * k{i}_{t}{more}", left(i, t))
                })
                .collect();
            small += &format!("let w{j}_{t} = -g{t} * ({});\n", parts.join(" + "));
            small += &format!("m[{}] = w{j}_{t};\n", t * 8 + (t ^ j));
        }
        small += &format!("m[{}] = 1.0;\n", t * 8);
        for j in 0..=t {
            small += &format!("m[{}] = {} * q{j}_{t};\n", 64 + t * 8 + (t ^ j), left(j, t));
        }
    }
    small += &each(&|d| format!("let c{d} = m[sid % 16u * 8u + {d}u];\n"));
    let pick = |name: &str| {
        let list: Vec<_> = (0..n).map(|t| format!("{name}{t}")).collect();
        format!("array<f32, {n}>({})[t]", list.join(", "))
    };
    let rest: Vec<_> = (0..n).map(|j| left(j, n - 1)).collect();

    let sums: String = (0..4 * n)
        .map(|i| {
            let part = if i / n % 2 == 0 { "k" } else { "q" };
            format!("var s{i} = dot(old{}, {part}{});\n", i / (2 * n), i % n)
        })
        .collect();
    let mut swaps = String::new();
    let mut step = 2 * n;
    while step > 0 {
        swaps += &format!("{{ let up = (sid & {step}u) != 0u;\n");
        for a in 0..step {
            let b = a + step;
            swaps += &format!(
                "s{a} = select(s{a}, s{b}, up) + subgroupShuffleXor(select(s{b}, s{a}, up), {step}u);\n"
            );
        }
        swaps += "}\n";
        step /= 2;
    }
    let from = |name: &str, d: usize| match d {
        0 => name.to_string(),
        _ => format!("subgroupShuffleXor({name}, {d}u)"),
    };
    let solved: Vec<_> = (0..n).map(|d| format!("c{d} * {}", from("r", d))).collect();
    let seen: Vec<_> = (0..n)
        .map(|d| format!("c{d} * {}", from("fix", n ^ d)))
        .collect();
    let new = |c: usize| {
        let adds: Vec<_> = (0..n)
            .map(|j| format!("k{j} * subgroupBroadcast(gain, {}u)", c * 2 * n + j))
            .collect();
        format!("old{c} * all{} + {}", n - 1, adds.join(" + "))
    };
    format!(
        "let h = wid.y; let dim = sid;
        let t = sid % {n}u; let asks = (sid & {n}u) != 0u;
        let to_q = h % p.c * p.a; let to_k = to_q + p.c * p.a;
        let value = 2u * p.c * p.a + h * p.a;
        for (var b = 0u; b < p.e; b += {n}u) {{
            {}
            {small}
            let fades = {}; let gates = {}; let stays = {};
            let real = b + t < p.e;
            for (var v = wid.x * {COLUMNS}u; v < (wid.x + 1u) * {COLUMNS}u; v += 2u) {{
                let at = (h * 128u + v) * 32u + dim;
                let old0 = b4[at]; let old1 = b4[at + 32u];
                {sums}
                {swaps}
                let col = v + sid / {}u;
                let now = b0[(b + t) * p.b + value + col / 4u][col % 4u];
                let r = select(0.0, gates * (now - fades * s0), real);
                let fix = {};
                let out = fades * s0 + {};
                if (asks && real) {{ b5[((b + t) * p.d + h) * 128u + col] = out; }}
                let gain = fix * stays;
                b4[at] = {};
                b4[at + 32u] = {};
            }}
        }}",
        each(&|t| format!(
            "let k{t} = select(vec4<f32>(0.0), b0[(b + {t}u) * p.b + to_k + dim], b + {t}u < p.e);
            let q{t} = select(vec4<f32>(0.0), b0[(b + {t}u) * p.b + to_q + dim], b + {t}u < p.e);\n"
        )),
        pick("all"),
        pick("g"),
        format!("array<f32, {n}>({})[t]", rest.join(", ")),
        2 * n,
        solved.join(" + "),
        seen.join(" + "),
        new(0),
        new(1),
    )
}

/// Tokens that one workgroup of `Attend` looks after.
pub fn attend_tokens(n4: usize) -> usize {
    WIDE / n4.div_ceil(32)
}

/// Keeps a score within a limit. See `Shader::Attend`.
fn squeezed(score: &str, soft: u32) -> String {
    match f32::from_bits(soft) {
        0.0 => score.into(),
        most => format!("tanh(clamp({score} / {most:?}, -20.0, 20.0)) * {most:?}"),
    }
}

/// See `Shader::Attend`. Invocations share out the values of a head. With short
/// heads there are two lanes of 16, each with its own keys.
fn attend(n4: usize, soft: u32) -> String {
    let (deep, lane) = (n4.div_ceil(32), n4.min(32));
    let tokens = attend_tokens(n4);
    // As many products at once as a lane has invocations, so each gets one sum.
    let keys = lane / tokens;
    let at_once = keys * (32 / lane);
    let each = |n: usize, f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<String>();
    let both = |f: &dyn Fn(usize, usize) -> String| each(tokens, &|t| each(deep, &|v| f(t, v)));
    let mut swaps = String::new();
    let mut step = lane / 2;
    while step > 0 {
        swaps += &format!("{{ let up = (sid & {step}u) != 0u;\n");
        for j in 0..step {
            let o = j + step;
            // See `swaps`: the products are with the queries in an order of its own.
            swaps += &match step >= keys {
                true => format!("s{j} += subgroupShuffleXor(s{o}, {step}u);\n"),
                false => format!(
                    "s{j} = select(s{j}, s{o}, up) + subgroupShuffleXor(select(s{o}, s{j}, up), {step}u);\n"
                ),
            };
        }
        swaps += "}\n";
        step /= 2;
    }
    let joined = match lane {
        32 => String::new(),
        _ => both(&|t, v| format!("a{t}_{v} += subgroupShuffleXor(a{t}_{v}, {lane}u);\n")),
    };
    format!(
        "let first = wid.x * {tokens}u;
        let head = wid.y;
        let dim = sid % {lane}u; let lane = sid / {lane}u;
        let mine = dim / {keys}u; let even = dim % {keys}u;
        let now = p.c + first + mine;
        let ahead = p.h >> 31u == 1u; let window = p.h & 0x3fffffffu;
        let far = p.h >> 30u == 2u;
        // Only what the first token can still see, up to what the last one can.
        let old = p.c + first + 1u;
        let begin = select(0u, old - window, old > window) / {at_once}u * {at_once}u;
        let end = select(min(p.e, p.c + first + {tokens}u), p.e, ahead);
        let place = (head / p.f * p.d) * p.a;
        let scale = bitcast<f32>(p.g);
        {}
        {}
        var sum = 0.0;
        for (var at = begin; at < end; at += {at_once}u) {{
            let key = at + lane * {keys}u;
            let start = place + key / 32u * 32u * p.a + key % 32u + dim * 32u;
            {}
            {}
            {swaps}
            let seen = key + dim % {keys}u;
            let ok = seen < p.e && select(ahead && (far || seen - now < window), now - seen < window, seen <= now);
            let score = {};
            // The highest score so far. It needn't be exact, only close enough.
            var top = array<f32, {tokens}>({})[mine];
            if (subgroupAny(ok && score - top > 20.0)) {{
                {}
                top = array<f32, {tokens}>({})[mine];
            }}
            let share = select(0.0, exp(score - top), ok);
            sum += share;
            {}
        }}
        {joined}
        {}
        if (lane == 0u) {{
            let n = p.a * p.b;
            {}
        }}",
        both(&|t, v| format!(
            "let q{t}_{v} = b0[((first + ({t}u ^ mine)) * p.b + head) * p.a + dim + {}u]; var a{t}_{v} = vec4<f32>(0.0);\n",
            v * 32
        )),
        each(tokens, &|t| format!("var top{t} = -1e30;\n")),
        each(keys, &|k| each(deep, &|v| format!(
            "let k{k}_{v} = load(b1[start + {}u]);\n",
            v * 32 * 32 + k
        ))),
        each(tokens, &|t| each(keys, &|k| {
            let dots: Vec<_> = (0..deep)
                .map(|v| format!("dot(q{t}_{v}, k{k}_{v})"))
                .collect();
            format!("var s{} = {};\n", t * keys + k, dots.join(" + "))
        })),
        squeezed("s0 * scale", soft),
        (0..tokens)
            .map(|t| format!("top{t}"))
            .collect::<Vec<_>>()
            .join(", "),
        format!(
            "var fade: array<f32, {tokens}>;\n{}{}sum *= fade[mine];\n",
            each(tokens, &|t| format!(
                "{{ let next = max(top{t}, subgroupMax(select(-1e30, score, ok && mine == {t}u)));
                fade[{t}] = exp(max(top{t} - next, -80.0)); top{t} = next; }}\n"
            )),
            both(&|t, v| format!("a{t}_{v} *= fade[{t}u ^ mine];\n")),
        ),
        (0..tokens)
            .map(|t| format!("top{t}"))
            .collect::<Vec<_>>()
            .join(", "),
        each(keys, &|k| {
            let values = each(deep, &|v| {
                format!(
                    "let v{v} = load(b2[start + {}u + ({k}u ^ even)]);\n",
                    v * 32 * 32
                )
            });
            let adds = each(tokens, &|t| {
                format!(
                    "{{ let w = {}; {} }}\n",
                    match t * keys + k {
                        0 => "share".into(),
                        j => format!("subgroupShuffleXor(share, {j}u)"),
                    },
                    each(deep, &|v| format!("a{t}_{v} += w * v{v}; "))
                )
            });
            format!("{{ {values} {adds} }}\n")
        }),
        format!(
            "var all: array<f32, {tokens}>;\n{}",
            each(tokens, &|t| format!(
                "all[{t}] = 1.0 / subgroupAdd(select(0.0, sum, mine == {t}u));\n"
            ))
        ),
        both(&|t, v| format!(
            "b3[(first + ({t}u ^ mine)) * n + spread(head * p.a + dim + {}u, n)] = a{t}_{v} * all[{t}u ^ mine];\n",
            v * 32
        )),
    )
}

/// See `Shader::Sweep`. Invocation i has block i.
fn sweep(
    format: Format,
    tokens: usize,
    count: usize,
    [wide, steps]: [usize; 2],
    pick: bool,
) -> String {
    let (xs, work) = small_work(format, tokens, count);
    let nth = |t: usize| format!("({t}u ^ sid / {count}u)");
    let (down, skip) = match pick {
        true => ("x", chosen("b5")),
        false => ("y", "let skip = 0u;\n".into()),
    };
    let places: String = (0..tokens)
        .map(|t| match pick {
            true => chosen_token("b5", t, &nth(t)),
            false => format!(
                "let to{t} = wid.x * {tokens}u + {}; let from{t} = to{t};\n",
                nth(t)
            ),
        })
        .collect();
    let sums: String = (0..8)
        .map(|j| format!("var s{j} = vec4<f32>(0.0);\n"))
        .collect();
    // Blocks past the end count for nothing.
    let xs = (0..tokens).fold(xs, |xs, t| {
        xs.replace(
            &format!("let k{t} = b3[from{t} * p.b + i];"),
            &format!("let k{t} = select(vec2<f32>(0.0), b3[from{t} * p.b + i], inside);"),
        )
    });
    format!(
        "{skip}
        let me = sg * 32u + sid;
        let inside = me < p.b;
        let i = select(0u, me, inside);
        {places}
        {xs}
        for (var n = 0u; n < {steps}u; n++) {{
            let base = (wid.{down} * {steps}u + n) * {count}u;
            if (base >= p.a) {{ break; }}
            {sums}
            {work}
            {}
            part[(n * {wide}u + sg) * 32u + sid] = {};
        }}
        workgroupBarrier();
        for (var j = me; j < {steps}u * 32u; j += {wide}u * 32u) {{
            let n = j / 32u; let s = j % 32u;
            let row = (wid.{down} * {steps}u + n) * {count}u + s % {count}u;
            if (row >= p.a) {{ break; }}
            var sum = 0.0;
            for (var g = 0u; g < {wide}u; g++) {{ sum += part[(n * {wide}u + g) * 32u + s]; }}
            b4[to0 * p.a + row] = sum;
        }}",
        swaps(count),
        slot(0, count),
    )
}

/// 32 invocations hold 32 sums each. Handing half of them to a partner five times
/// leaves each with one finished total, for a fifth of the work. Invocations take
/// the tokens in an order of their own, so that those to hand over are always in
/// the same place. Doing that with rows too would scatter the reads of weights.
fn swaps(count: usize) -> String {
    let mut swaps = String::new();
    for step in [16, 8, 4, 2, 1] {
        swaps += &format!("{{ let up = (sid & {step}u) != 0u;\n");
        for j in 0..step {
            let (a, b) = (slot(j, count), slot(j + step, count));
            swaps += &match step >= count {
                true => format!("{a} += subgroupShuffleXor({b}, {step}u);\n"),
                false => format!(
                    "{a} = select({a}, {b}, up) + subgroupShuffleXor(select({b}, {a}, up), {step}u);\n"
                ),
            };
        }
        swaps += "}\n";
    }
    swaps
}

/// WGSL that reads block `i` of x, and that adds up its products with a few rows.
fn small_work(format: Format, tokens: usize, count: usize) -> (String, String) {
    let xyzw = ["x", "y", "z", "w"];
    let rows = |f: &dyn Fn(usize) -> String| (0..count).map(f).collect::<String>();
    let each = |f: &dyn Fn(usize) -> String| (0..tokens).map(f).collect::<String>();
    let weights = |v: usize| {
        let nibble = format!("((m.{} >> {}u) & 0x0f0f0f0fu)", xyzw[v / 2], v % 2 * 4);
        match format {
            Format::Q4 | Format::Q4K => nibble,
            Format::Mx => format!("steps({nibble})"),
            // Takes 32 off each byte without borrowing from its neighbour.
            Format::Q6 => format!(
                "((({nibble} | (((h{} >> {}u) & 0x03030303u) << 4u)) | 0x80808080u) - 0x20202020u) ^ 0x80808080u",
                v / 4,
                v % 4 * 2
            ),
            Format::Q8 => format!("m{}.{}", v / 4, xyzw[v % 4]),
        }
    };
    let fetch = match format {
        Format::Q4 | Format::Q4K | Format::Mx => {
            "let m = b0[at];\n".to_string() + &scales(format, "")
        }
        Format::Q6 => "let m = b0[at]; let h0 = b1[at * 3u]; let h1 = b1[at * 3u + 1u];
            let sc = unpack2x16float(b1[at * 3u + 2u]);\n"
            .into(),
        Format::Q8 => "let m0 = b0[at * 2u]; let m1 = b0[at * 2u + 1u];
            let sc = unpack2x16float(b1[at]);\n"
            .into(),
    };
    let xs = each(&|t| {
        let reads: String = (0..2)
            .map(|h| format!("let x{t}_{h} = b2[(from{t} * 2u + {h}u) * p.b + i];\n"))
            .collect();
        reads + &format!("let k{t} = b3[from{t} * p.b + i];\n")
    });
    let work = rows(&|r| {
        let qs: String = (0..8)
            .map(|v| format!("let q{v} = {};\n", weights(v)))
            .collect();
        let sums = each(&|t| {
            let dots = |vs: std::ops::Range<usize>| {
                vs.map(|v| format!("dot4I8Packed(q{v}, x{t}_{}.{})", v / 4, xyzw[v % 4]))
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            let value = match format {
                Format::Q4 | Format::Q4K | Format::Mx => {
                    format!("f32({}) * sc.x * k{t}.x - sc.y * k{t}.y", dots(0..8))
                }
                _ => format!(
                    "(f32({}) * sc.x + f32({}) * sc.y) * k{t}.x",
                    dots(0..4),
                    dots(4..8)
                ),
            };
            format!("{} += {value};\n", slot(t * count + r, count))
        });
        format!("{{ let at = (skip + base + {r}u) * p.b + i;\n{fetch}{qs}{sums} }}\n")
    });
    (xs, work)
}

/// The variable with sum number `j`, counting rows first, then tokens.
fn slot(j: usize, count: usize) -> String {
    let _ = count;
    format!("s{}.{}", j / 4, ["x", "y", "z", "w"][j % 4])
}

/// WGSL that finds the group of tokens for a workgroup, and where its expert starts.
fn chosen(picks: &str) -> String {
    format!(
        "let group = wid.y * {GROUP}u;
        let skip = {picks}[group] * p.a; let real = {picks}[group + 1u];\n"
    )
}

/// WGSL with the rows of x and y for token `t`, which is number `n` in its group.
fn chosen_token(picks: &str, t: usize, n: &str) -> String {
    format!(
        "let to{t} = {picks}[group + 2u + select(0u, {n}, {n} < real)]; let from{t} = to{t} / p.c;\n"
    )
}

/// The frame around both matrix products: goes over the blocks, joins the sums
/// and writes them to `to`. `picks` says which expert each token goes to.
fn finish(
    tokens: usize,
    count: usize,
    work: &str,
    to: &str,
    exact: bool,
    picks: Option<&str>,
) -> String {
    // Where the matrix starts, and for each token its rows of x and y.
    let mut places = String::new();
    let own = exact && tokens * count == 32;
    let nth = |t: usize| match own {
        true => format!("({t}u ^ sid / {count}u)"),
        false => format!("{t}u"),
    };
    // Workgroups with the same rows run at the same time, so that the card reads
    // the weights once for all tokens.
    let by_token = picks.is_none() && tokens > 1;
    let (down, across) = if by_token { ("y", "x") } else { ("x", "y") };
    match picks {
        None => {
            places += "let skip = 0u;\n";
            for t in 0..tokens {
                places += &format!(
                    "let to{t} = wid.{across} * {tokens}u + {}; let from{t} = to{t};\n",
                    nth(t)
                );
            }
        }
        Some(picks) if tokens == 1 => {
            places += &format!(
                "let skip = {picks}[wid.y].x * p.a; let to0 = wid.y; let from0 = to0 / p.c;\n"
            );
        }
        // Groups that aren't full work on their first token more than once.
        Some(picks) => {
            places += &chosen(picks);
            for t in 0..tokens {
                places += &chosen_token(picks, t, &nth(t));
            }
        }
    }
    let fours = |f: &dyn Fn(usize, usize) -> String| {
        (0..tokens * count / 4)
            .map(|i| f(i / (count / 4), i % (count / 4)))
            .collect::<String>()
    };
    let sums = fours(&|t, g| format!("var s{} = vec4<f32>(0.0);\n", t * count / 4 + g));
    if own {
        let swaps = swaps(count);
        return format!(
            "let base = wid.{down} * {count}u;
            {places}
            {sums}
            for (var i = sid; i < p.b; i += 32u) {{ {work} }}
            {swaps}
            let row = base + sid % {count}u;
            if (row < p.a) {{ {to}[to0 * p.a + row] = {}; }}",
            slot(0, count)
        );
    }
    let joins = fours(&|t, g| format!("let r{t}_{g} = total4(s{}, lid);\n", t * count / 4 + g));
    let writes = fours(&|t, g| {
        let row = format!("base + {}u + lid", g * 4);
        format!("if ({row} < p.a) {{ {to}[to{t} * p.a + {row}] = r{t}_{g}[lid]; }}\n")
    });
    format!(
        "let base = wid.{down} * {count}u;
        {places}
        {sums}
        for (var i = lid; i < p.b; i += 32u) {{ {work} }}
        {joins}
        if (lid < 4u) {{ {writes} }}"
    )
}
#[cfg(test)]
mod tests {
    use super::super::gguf::{sample, split_all as split, unpack};
    use super::*;

    /// Runs one matrix product and compares it with the same sums on the CPU.
    fn check(gpu: &mut Gpu, format: Format, tokens: usize, small: bool, sweep: bool) {
        let (rows, blocks) = (1502usize, 40usize);
        let w = sample(format, rows * blocks);
        let x: Vec<f32> = (0..tokens * blocks * 32)
            // Every block has a 1, so that signed bytes hold these exactly.
            .map(|i| {
                if i % 32 == 9 {
                    1.0
                } else {
                    ((i * 37 % 255) as f32 - 127.0) / 127.0
                }
            })
            .collect();
        let plain = unpack(format, &w);
        let (main, side) = split(format, &w, rows);
        let (wb, sb) = (gpu.upload(&main).unwrap(), gpu.upload(&side).unwrap());
        let mut spread = x.clone();
        for t in 0..tokens {
            for i in 0..blocks * 8 {
                let to = t * blocks * 32 + (i % 8 * blocks + i / 8) * 4;
                let from = (t * blocks * 8 + i) * 4;
                spread[to..to + 4].copy_from_slice(&x[from..from + 4]);
            }
        }
        let xb = gpu.upload_floats(&spread);
        let bytes = rows * tokens * 4;
        let (yb, read) = (gpu.buffer(bytes), gpu.reader(bytes));
        let (x8, scales) = (
            gpu.buffer(tokens * blocks * 32),
            gpu.buffer(tokens * blocks * 8),
        );
        let shrink = gpu.shader(Shader::Shrink);
        let shrink_bind = gpu.bind(&shrink, &[&xb, &x8, &scales]);
        let (pipe, bind) = if small {
            let p = gpu.shader(match sweep {
                true => Shader::Sweep {
                    format,
                    tokens,
                    rows: ROWS,
                    wide: 2,
                    steps: 16,
                    pick: false,
                },
                false => Shader::MatMulSmall {
                    format,
                    tokens,
                    rows: ROWS,
                    pick: false,
                },
            });
            let b = gpu.bind(&p, &[&wb, &sb, &x8, &scales, &yb]);
            (p, b)
        } else {
            let p = gpu.shader(Shader::MatMul {
                format,
                tokens,
                rows: ROWS,
                pick: false,
            });
            let b = gpu.bind(&p, &[&wb, &sb, &xb, &yb]);
            (p, b)
        };
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let all = blocks * tokens;
            pass.set_pipeline(&shrink);
            pass.set_bind_group(0, &shrink_bind, &[]);
            let p = [blocks as u32, all as u32, 0, 0, 0, 0, 0, 0];
            pass.set_immediates(0, bytemuck::cast_slice(&p));
            pass.dispatch_workgroups(all.div_ceil(64) as u32, 1, 1);
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            let p = [rows as u32, blocks as u32, 0, 0, 0, 0, 0, 0];
            pass.set_immediates(0, bytemuck::cast_slice(&p));
            let down = rows.div_ceil(ROWS) as u32;
            match (tokens, sweep) {
                (1, _) => pass.dispatch_workgroups(down, 1, 1),
                (_, false) => pass.dispatch_workgroups(1, down, 1),
                _ => pass.dispatch_workgroups(1, down.div_ceil(16), 1),
            }
        }
        enc.copy_buffer_to_buffer(&yb, 0, &read, 0, bytes as u64);
        gpu.queue.submit([enc.finish()]);
        let y = gpu.read(&read).unwrap();
        for t in 0..tokens {
            for r in (0..rows).step_by(97) {
                let n = blocks * 32;
                let want: f32 = plain[r * n..(r + 1) * n]
                    .iter()
                    .zip(&x[t * n..])
                    .map(|(a, b)| a * b)
                    .sum();
                let got = y[t * rows + r];
                assert!(
                    (want - got).abs() < 0.01,
                    "{format:?} {t} {r}: {want} vs {got}"
                );
            }
        }
    }

    /// Products where each token goes to two of four experts, in both ways.
    fn check_experts(gpu: &mut Gpu, format: Format) {
        let (experts, rows, blocks, tokens, used) = (4, 64, 40, 24, 2);
        let n = blocks * 32;
        let w = sample(format, experts * rows * blocks);
        let plain = unpack(format, &w);
        let (main, side) = split(format, &w, experts * rows);
        let (wb, sb) = (gpu.upload(&main).unwrap(), gpu.upload(&side).unwrap());
        let value = |i: usize| match i % 32 {
            9 => 1.0,
            _ => ((i * 37 % 255) as f32 - 127.0) / 127.0,
        };
        let x: Vec<f32> = (0..tokens * n).map(value).collect();
        let mut spread = x.clone();
        for (to, x) in spread.chunks_mut(n).zip(x.chunks(n)) {
            for (i, x) in x.chunks(4).enumerate() {
                to[(i % 8 * blocks + i / 8) * 4..][..4].copy_from_slice(x);
            }
        }
        // More than eight tokens go to the first expert, so it gets two groups.
        let picks: Vec<usize> = (0..tokens).flat_map(|t| [t % 2, 2 + t / 5 % 2]).collect();
        let list: Vec<u32> = picks.iter().flat_map(|e| [*e as u32, 0]).collect();
        let list = gpu.upload(&list).unwrap();
        let all = tokens * used;
        let (groups, sizes) = (gpu.buffer(all * GROUP * 4), gpu.sizes());
        let xb = gpu.upload_floats(&spread);
        let (x8, scales) = (gpu.buffer(tokens * n), gpu.buffer(tokens * blocks * 8));
        for (wide, sweep) in [(false, false), (true, false), (true, true)] {
            if sweep && !gpu.exact {
                continue;
            }
            let bytes = all * rows * 4;
            let (yb, read) = (gpu.buffer(bytes), gpu.reader(bytes));
            let shader = |tokens| match wide {
                // Seven steps, so that the last workgroup isn't full.
                true if sweep => Shader::Sweep {
                    format,
                    tokens,
                    rows: ROWS,
                    wide: 2,
                    steps: 7,
                    pick: true,
                },
                true => Shader::MatMulSmall {
                    format,
                    tokens,
                    rows: ROWS,
                    pick: true,
                },
                false => Shader::MatMul {
                    format,
                    tokens,
                    rows: ROWS,
                    pick: true,
                },
            };
            let product = gpu.shader(shader(if wide { WIDE } else { 1 }));
            let bind = match wide {
                true => gpu.bind(&product, &[&wb, &sb, &x8, &scales, &yb, &groups]),
                false => gpu.bind(&product, &[&wb, &sb, &xb, &yb, &list]),
            };
            let shrink = gpu.shader(Shader::Shrink);
            let shrink_bind = gpu.bind(&shrink, &[&xb, &x8, &scales]);
            let group = gpu.shader(Shader::Group);
            let group_bind = gpu.bind(&group, &[&list, &groups, &sizes]);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                let down = (rows / ROWS).div_ceil(if sweep { 7 } else { 1 });
                let steps = [
                    (
                        &shrink,
                        &shrink_bind,
                        [blocks, blocks * tokens, 0],
                        [tokens, 1],
                    ),
                    (&group, &group_bind, [all, 1, down], [1, 1]),
                    (&product, &bind, [rows, blocks, used], [down, all]),
                ];
                for (i, (pipe, bind, p, [a, b])) in steps.into_iter().enumerate() {
                    let mut params = [0u32; 8];
                    params.iter_mut().zip(p).for_each(|(to, p)| *to = p as u32);
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bind, &[]);
                    pass.set_immediates(0, bytemuck::cast_slice(&params));
                    match wide && i == 2 {
                        true => pass.dispatch_workgroups_indirect(&sizes, 12),
                        false => pass.dispatch_workgroups(a as u32, b as u32, 1),
                    }
                }
            }
            enc.copy_buffer_to_buffer(&yb, 0, &read, 0, bytes as u64);
            gpu.queue.submit([enc.finish()]);
            let y = gpu.read(&read).unwrap();
            for (i, e) in picks.iter().enumerate() {
                for r in (0..rows).step_by(7) {
                    let w = &plain[(e * rows + r) * n..][..n];
                    let want: f32 = w.iter().zip(&x[i / used * n..]).map(|(a, b)| a * b).sum();
                    let got = y[i * rows + r];
                    assert!(
                        (want - got).abs() < 0.01,
                        "{format:?} {wide} {sweep} {i} {r}: {want} vs {got}"
                    );
                }
            }
        }
    }

    #[test]
    fn finds_a_card_by_name() {
        let Ok(gpu) = Gpu::new("") else {
            eprintln!("skipped: no Vulkan graphics card");
            return;
        };
        let part = gpu.name.to_lowercase();
        assert_eq!(Gpu::new(&part).unwrap().name, gpu.name);
        let err = Gpu::new("no such card").err().unwrap().to_string();
        assert!(err.contains(&gpu.name), "{err}");
    }

    /// The running memory must be the same whether tokens go one by one or in groups.
    #[test]
    fn deltas_agree() {
        let Ok(mut gpu) = Gpu::new("") else {
            eprintln!("skipped: no Vulkan graphics card");
            return;
        };
        if !gpu.deltas(32) {
            return;
        }
        let (kv, heads, tokens) = (2usize, 4usize, 21usize);
        let row = (2 * kv + heads) * 128;
        let mut seed = 7u32;
        let mut noise = |n: usize, size: f32| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0) * size
            };
            (0..n).map(|_| next()).collect()
        };
        let mut mixed = noise((tokens + 3) * row, 1.0);
        for t in 0..tokens {
            // Neighbours are alike, so that corrections matter.
            for i in 0..2 * kv * 128 {
                let before = if t > 0 { mixed[(t - 1) * row + i] } else { 0.0 };
                mixed[t * row + i] += before;
            }
            for part in mixed[t * row..][..2 * kv * 128].chunks_mut(128) {
                let k = 1.0 / part.iter().map(|v| v * v).sum::<f32>().sqrt();
                part.iter_mut().for_each(|v| *v *= k);
            }
        }
        // What is past the end must not matter.
        mixed[tokens * row..].fill(f32::NAN);
        let mut sides = [
            noise((tokens + 3) * heads, 2.0),
            noise((tokens + 3) * heads, 2.0),
        ];
        sides
            .iter_mut()
            .for_each(|s| s[tokens * heads..].fill(f32::NAN));
        let mut rates = noise(2 * heads, 0.5);
        rates[..heads].iter_mut().for_each(|r| *r = -r.abs());
        let memory = noise(heads * 128 * 128, 0.3);
        let inputs = [&mixed, &sides[0], &sides[1], &rates].map(|v| gpu.upload_floats(v));
        let mut results = vec![];
        for (shader, across) in [(Shader::Delta, 2), (Shader::DeltaWide, 128 / COLUMNS)] {
            let state = gpu.upload_floats(&memory);
            let out = gpu.buffer(tokens * heads * 128 * 4);
            let pipe = gpu.shader(shader);
            let [a, b, c, d] = &inputs;
            let bind = gpu.bind(&pipe, &[a, b, c, d, &state, &out]);
            for from in [&state, &out] {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                if std::ptr::eq(from, &state) {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &bind, &[]);
                    let p = [
                        32,
                        (row / 4) as u32,
                        kv as u32,
                        heads as u32,
                        tokens as u32,
                        0,
                        0,
                        0,
                    ];
                    pass.set_immediates(0, bytemuck::cast_slice(&p));
                    pass.dispatch_workgroups(across as u32, heads as u32, 1);
                }
                let read = gpu.reader(from.size() as usize);
                enc.copy_buffer_to_buffer(from, 0, &read, 0, from.size());
                gpu.queue.submit([enc.finish()]);
                results.push(gpu.read(&read).unwrap());
            }
        }
        for (what, a, b) in [
            ("memory", &results[0], &results[2]),
            ("output", &results[1], &results[3]),
        ] {
            let size = a.iter().map(|v| v.abs()).fold(0.0, f32::max);
            assert!(size > 0.1, "{what} is empty");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4 * size.max(1.0),
                    "{what} {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn attention_matches_the_cpu() {
        let Ok(mut gpu) = Gpu::new("") else {
            eprintln!("skipped: no Vulkan graphics card");
            return;
        };
        let mut seed = 5u32;
        let mut noise = |n: usize, size: f32| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0) * size
            };
            (0..n).map(|_| next()).collect()
        };
        for (n4, ahead, soft) in [
            (16, true, 0.0f32),
            (16, false, 0.0),
            (32, true, 0.0),
            (32, false, 0.0),
            (64, false, 0.0),
            (64, false, 5.0),
        ] {
            if !gpu.attends(n4) {
                continue;
            }
            let (dims, heads, slots, tokens) = (n4 * 4, 2usize, 320usize, 24usize);
            let (first, end) = if ahead { (40, 299) } else { (270, 294) };
            // Some keys fit much better than others, as in real texts.
            let q = noise(tokens * heads * dims, 1.0);
            let mut k = noise(heads * slots * dims, 0.5);
            for (i, k) in k.chunks_mut(dims).enumerate() {
                let far = (i * 7919 % 13) as f32 / 3.0;
                let like = &q[i % (tokens * heads) * dims..][..dims];
                k.iter_mut().zip(like).for_each(|(k, q)| *k += q * far);
            }
            let v = noise(heads * slots * dims, 1.0);
            // As the cache has it: 32 positions side by side, as half floats.
            let pack = |x: &[f32]| {
                let mut out = vec![0u32; heads * slots * dims / 2];
                for (i, x) in x.chunks(4).enumerate() {
                    let (h, pos, dim) = (i / n4 / slots, i / n4 % slots, i % n4);
                    let to = (h * slots + pos / 32 * 32) * n4 + pos % 32 + dim * 32;
                    for c in 0..2 {
                        out[to * 2 + c] = u32::from(half::f16::from_f32(x[c * 2]).to_bits())
                            | u32::from(half::f16::from_f32(x[c * 2 + 1]).to_bits()) << 16;
                    }
                }
                out
            };
            let scale = 0.5f32;
            let row = heads * dims;
            let out = gpu.buffer(tokens * row * 4);
            let read = gpu.reader(tokens * row * 4);
            let (qb, kb) = (gpu.upload_floats(&q), gpu.upload(&pack(&k)).unwrap());
            let vb = gpu.upload(&pack(&v)).unwrap();
            let pipe = gpu.shader(Shader::Attend {
                n4,
                soft: soft.to_bits(),
            });
            let bind = gpu.bind(&pipe, &[&qb, &kb, &vb, &out]);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                let window = if ahead { 0xbfff_ffff } else { 0x3fff_ffff };
                let sizes = [n4, heads, first, slots, end, 1].map(|n| n as u32);
                let p = [&sizes[..], &[scale.to_bits(), window]].concat();
                pass.set_immediates(0, bytemuck::cast_slice(&p));
                pass.dispatch_workgroups(tokens.div_ceil(attend_tokens(n4)) as u32, 2, 1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &read, 0, read.size());
            gpu.queue.submit([enc.finish()]);
            let got = gpu.read(&read).unwrap();
            let (mut worst, mut sum) = (0f64, 0f64);
            for t in 0..tokens {
                for h in 0..heads {
                    let sees = if ahead { end } else { first + t + 1 };
                    let q = &q[(t * heads + h) * dims..][..dims];
                    let half = |x: f32| f64::from(half::f16::from_f32(x).to_f32());
                    let at =
                        |x: &[f32], pos: usize, i: usize| half(x[(h * slots + pos) * dims + i]);
                    let scores: Vec<f64> = (0..sees)
                        .map(|p| {
                            (0..dims)
                                .map(|i| f64::from(q[i]) * at(&k, p, i))
                                .sum::<f64>()
                                * 0.5
                        })
                        .map(|s| match f64::from(soft) {
                            0.0 => s,
                            most => (s / most).tanh() * most,
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::MIN, f64::max);
                    let shares: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let all: f64 = shares.iter().sum();
                    for i in 0..dims {
                        let want = (0..sees).map(|p| shares[p] * at(&v, p, i)).sum::<f64>() / all;
                        let n = row / 4;
                        let to = h * n4 + i / 4;
                        let to = t * row + (to % 8 * (n / 8) + to / 8) * 4 + i % 4;
                        let gap = (want - f64::from(got[to])).abs();
                        worst = worst.max(gap);
                        sum += gap;
                    }
                }
            }
            let mean = sum / (tokens * row) as f64;
            println!("heads of {dims}, ahead {ahead}: worst {worst:.2e}, mean {mean:.2e}");
            assert!(
                mean < 1e-4 && worst < 1e-3,
                "heads of {dims}, ahead {ahead}: {worst}"
            );
        }
    }

    #[test]
    fn matrix_products_match_the_cpu() {
        let Ok(mut gpu) = Gpu::new("") else {
            eprintln!("skipped: no Vulkan graphics card");
            return;
        };
        for subgroups in [gpu.subgroups, false] {
            gpu.subgroups = subgroups;
            gpu.shaders.clear();
            use Rotate as R;
            for (rotate, grid) in [
                (R::None, false),
                (R::Pairs, false),
                (R::Halves, false),
                (R::Halves, true),
                (R::Quarters, true),
            ] {
                for flags in 0..4 {
                    let (norm, cache) = (flags & 1 == 1, flags & 2 == 2);
                    gpu.shader(Shader::Heads {
                        rotate,
                        norm,
                        cache,
                        grid,
                    });
                }
            }
            use Shader::*;
            let scores = [1, WIDE].map(|tokens| Scores { tokens, soft: 0 });
            let blend = [1, WIDE].map(|tokens| Blend { tokens });
            let (gelu, spread) = (subgroups, subgroups);
            for s in [
                Norm { spread },
                LayerNorm { spread },
                Clamp,
                Softmax { sink: false },
                Softmax { sink: true },
                Swish,
                Halves { gelu },
                Rate,
                Lead,
                Pick { used: 4 },
                Choose { used: 4 },
                Ease,
                Short,
                Group,
                PickBias,
                Merge { used: 4 },
                Add,
                Bias,
                Gate { gelu },
                Spread,
                Mix,
                Sift,
                Conv,
                Cross,
                Near,
                Unit,
                Delta,
            ]
            .into_iter()
            .chain((subgroups && gpu.deltas(32)).then_some(DeltaWide))
            .chain(scores)
            .chain(blend)
            {
                gpu.shader(s);
            }
            for format in [Format::Q4, Format::Q4K, Format::Q6, Format::Q8, Format::Mx] {
                gpu.exact &= subgroups;
                check(&mut gpu, format, 1, false, false);
                check(&mut gpu, format, WIDE, false, false);
                check(&mut gpu, format, WIDE, true, false);
                if gpu.exact {
                    check(&mut gpu, format, WIDE, true, true);
                }
                check_experts(&mut gpu, format);
            }
        }
    }

    #[test]
    #[ignore = "measures speed"]
    fn speed() {
        let mut gpu = Gpu::new("").unwrap();
        println!("{}, subgroups {}", gpu.name, gpu.subgroups);
        let n = 4096;
        for format in [Format::Q4, Format::Q4K, Format::Q6, Format::Q8, Format::Mx] {
            let w: Vec<u32> = vec![0x1234_5678; n * n / 32 * format.words()];
            let (main, side) = split(format, &w, n);
            let (wb, sb) = (gpu.upload(&main).unwrap(), gpu.upload(&side).unwrap());
            let (xb, yb) = (gpu.buffer(n * 64), gpu.buffer(n * 256));
            let sums = gpu.buffer(n * 64);
            for (tokens, rows, exact) in [(8, 4, false), (8, 4, true), (4, 8, true), (2, 16, true)]
            {
                gpu.exact = exact;
                gpu.shaders.clear();
                let steps = if exact { 16 } else { 1 };
                let pipe = gpu.shader(match exact {
                    true => Shader::Sweep {
                        format,
                        tokens,
                        rows,
                        wide: 4,
                        steps,
                        pick: false,
                    },
                    false => Shader::MatMulSmall {
                        format,
                        tokens,
                        rows,
                        pick: false,
                    },
                });
                let bind = gpu.bind(&pipe, &[&wb, &sb, &xb, &sums, &yb]);
                let go = |times: usize| {
                    let t = std::time::Instant::now();
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &bind, &[]);
                    let p = [n as u32, n as u32 / 32, 0, 0, 0, 0, 0, 0];
                    pass.set_immediates(0, bytemuck::cast_slice(&p));
                    for _ in 0..times {
                        pass.dispatch_workgroups(64 / tokens as u32, (n / rows / steps) as u32, 1);
                    }
                    drop(pass);
                    gpu.queue.submit([enc.finish()]);
                    gpu.wait().unwrap();
                    t.elapsed().as_secs_f32() / times as f32
                };
                go(5);
                let s = go(50) / (64 / tokens) as f32;
                println!(
                    "{format:?} {tokens} tokens, {rows} rows, swaps {exact}: {:.0} GB/s of weights, an 8B model would do {:.0} tokens/s",
                    (w.len() * 4) as f32 / s / 1e9,
                    tokens as f32 / (s * 8.2e9 / (n * n) as f32)
                );
            }
        }
    }
}
