//! Reads GGUF model files and repacks their weights for the graphics card.

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, OnceLock},
};

#[derive(Debug, Clone)]
pub enum Meta {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    List(Vec<Meta>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub kind: u32,
    /// Row length first, as stored in the file.
    pub dims: Vec<usize>,
    offset: usize,
    bytes: usize,
}

impl TensorInfo {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn cols(&self) -> usize {
        self.dims[0]
    }
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product()
    }
}

/// Files are read, not mapped into memory: mapping one makes Windows forget
/// what it had already read of it, and every load would wait for the disk.
pub struct Gguf {
    /// Where each file starts if they lie one after the other. Mostly there is one.
    places: Vec<(usize, PathBuf)>,
    files: Files,
    pub meta: HashMap<String, Meta>,
    pub tensors: HashMap<String, TensorInfo>,
    ahead: OnceLock<Arc<Ahead>>,
    /// A tensor that stays in memory, by where it starts.
    kept: OnceLock<(usize, Vec<u8>)>,
}

/// How far the file has been read ahead.
#[derive(Default)]
struct Ahead {
    upto: Mutex<usize>,
    moved: Condvar,
}

/// Set when nobody needs the rest.
const STOP: usize = usize::MAX;

impl Drop for Gguf {
    fn drop(&mut self) {
        if let Some(a) = self.ahead.get() {
            *a.upto.lock().unwrap() = STOP;
        }
    }
}

/// The files of a model, as if they were one.
struct Files(Vec<(usize, File)>);

impl Files {
    fn open(places: &[(usize, PathBuf)]) -> Result<Self> {
        let open = |(at, path): &(usize, PathBuf)| Ok((*at, File::open(path)?));
        Ok(Self(places.iter().map(open).collect::<Result<_>>()?))
    }
    /// Fills `out` with what starts at `at`. A tensor is never in two files.
    fn read(&self, at: usize, out: &mut [u8]) -> Result<()> {
        let file = self.0.iter().rfind(|(start, _)| *start <= at);
        let (start, file) = file.context("the model has no file")?;
        read_at(file, at - start, out)
    }
}

/// The names of all files of a model that is split over several, such as
/// `model-00001-of-00002.gguf`, and which of them this is, counted from 0.
pub fn parts(name: &str) -> Option<(Vec<String>, usize)> {
    let (rest, count) = name.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, nth) = rest.rsplit_once('-')?;
    let number = |s: &str| match s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()) {
        true => s.parse::<usize>().ok(),
        false => None,
    };
    let (nth, count) = (number(nth)?, number(count)?);
    let all = 1..=count;
    let name = |i| format!("{stem}-{i:05}-of-{count:05}.gguf");
    (all.contains(&nth) && count <= 1000).then(|| (all.map(name).collect(), nth - 1))
}

/// All files of a model, by the first of them. Nothing for the others.
pub fn files(path: &Path) -> Option<Vec<PathBuf>> {
    match path.file_name().and_then(|n| parts(n.to_str()?)) {
        None => Some(vec![path.into()]),
        Some((all, 0)) => Some(all.iter().map(|n| path.with_file_name(n)).collect()),
        Some(_) => None,
    }
}

/// How large a model is with all its files, if they are all there.
pub fn size(path: &Path) -> Option<u64> {
    let sizes = files(path)?.into_iter().map(|p| {
        let file = p.metadata().ok().filter(|m| m.is_file());
        file.map(|m| m.len())
    });
    sizes.sum()
}

/// Fills `out` with what starts at `at`.
fn read_at(file: &File, mut at: usize, mut out: &mut [u8]) -> Result<()> {
    while !out.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, out, at as u64)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, out, at as u64)?;
        ensure!(n > 0, "the model file ends early");
        (at, out) = (at + n, &mut out[n..]);
    }
    Ok(())
}

struct Reader {
    file: BufReader<File>,
    at: usize,
    total: usize,
}

impl Reader {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("can't open {}", path.display()))?;
        Ok(Self {
            at: 0,
            total: file.metadata()?.len().try_into()?,
            file: BufReader::with_capacity(1 << 20, file),
        })
    }
    fn fill(&mut self, out: &mut [u8]) -> Result<()> {
        let end = self.at.checked_add(out.len()).context("bad length")?;
        ensure!(end <= self.total, "the file ends early");
        self.at = end;
        Ok(self.file.read_exact(out)?)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        self.fill(&mut out)?;
        Ok(out)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn len(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.arr()?).try_into()?)
    }
    fn text(&mut self) -> Result<String> {
        let n = self.len()?;
        ensure!(n <= self.total - self.at, "the file ends early");
        let mut text = vec![0; n];
        self.fill(&mut text)?;
        Ok(String::from_utf8(text)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
    fn value(&mut self, kind: u32, depth: u32) -> Result<Meta> {
        Ok(match kind {
            0 => Meta::Int(self.arr::<1>()?[0].into()),
            1 => Meta::Int(i8::from_le_bytes(self.arr()?).into()),
            2 => Meta::Int(u16::from_le_bytes(self.arr()?).into()),
            3 => Meta::Int(i16::from_le_bytes(self.arr()?).into()),
            4 => Meta::Int(self.u32()?.into()),
            5 => Meta::Int(i32::from_le_bytes(self.arr()?).into()),
            6 => Meta::Float(f32::from_le_bytes(self.arr()?).into()),
            7 => Meta::Bool(self.arr::<1>()?[0] != 0),
            8 => Meta::Text(self.text()?),
            9 if depth < 4 => {
                let (inner, n) = (self.u32()?, self.len()?);
                let mut list = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    list.push(self.value(inner, depth + 1)?);
                }
                Meta::List(list)
            }
            10 => Meta::Int(u64::from_le_bytes(self.arr()?) as i64),
            11 => Meta::Int(i64::from_le_bytes(self.arr()?)),
            12 => Meta::Float(f64::from_le_bytes(self.arr()?)),
            _ => bail!("unknown metadata type {kind}"),
        })
    }
}

/// (values per block, bytes per block)
fn block(kind: u32) -> Result<(usize, usize)> {
    Ok(match kind {
        0 => (1, 4),      // F32
        1 | 30 => (1, 2), // F16, BF16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        39 => (32, 17),   // MXFP4
        _ => bail!(
            "weight format {kind} isn't supported. Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16 and MXFP4 files work"
        ),
    })
}

/// What is needed to tell whether the engine can run a file.
#[derive(Default)]
pub struct Kind {
    pub architecture: String,
    pub tokenizer: String,
    /// How the tokenizer splits words.
    pub words: String,
}

/// Reads just enough of a file to know its kind.
pub fn kind(path: &Path) -> Result<Kind> {
    let mut r = Reader::open(path)?;
    ensure!(&r.arr()? == b"GGUF", "this isn't a GGUF file");
    r.u32()?;
    let (_, n_meta) = (r.len()?, r.len()?);
    let mut out = Kind::default();
    for _ in 0..n_meta {
        let key = r.text()?;
        let kind = r.u32()?;
        let Meta::Text(value) = r.value(kind, 0)? else {
            continue;
        };
        match key.as_str() {
            "general.architecture" => out.architecture = value,
            "tokenizer.ggml.model" => out.tokenizer = value,
            "tokenizer.ggml.pre" => out.words = value,
            _ => continue,
        }
        let done = !out.words.is_empty() || (!out.tokenizer.is_empty() && out.tokenizer != "gpt2");
        if done && !out.architecture.is_empty() && !out.tokenizer.is_empty() {
            break;
        }
    }
    Ok(out)
}

impl Gguf {
    /// Opens a model by its only file, or by the first of several.
    pub fn open(path: &Path) -> Result<Self> {
        let all = files(path).context("open the first file of this model instead")?;
        let mut places = vec![];
        let (mut meta, mut tensors) = (HashMap::new(), HashMap::new());
        let mut start = 0usize;
        for (i, file) in all.into_iter().enumerate() {
            let (about, inside, size) = Self::look(&file, start)?;
            // The first file says everything about the model.
            if i == 0 {
                meta = about;
            }
            tensors.extend(inside);
            places.push((start, file));
            start = start.checked_add(size).context("the model is too large")?;
        }
        Ok(Self {
            files: Files::open(&places)?,
            places,
            meta,
            tensors,
            ahead: OnceLock::new(),
            kept: OnceLock::new(),
        })
    }

    /// What one file says and has, and its size. `before` is where it starts.
    #[allow(clippy::type_complexity)]
    fn look(
        path: &Path,
        before: usize,
    ) -> Result<(HashMap<String, Meta>, HashMap<String, TensorInfo>, usize)> {
        let mut r = Reader::open(path)?;
        ensure!(&r.arr()? == b"GGUF", "this isn't a GGUF file");
        let version = r.u32()?;
        ensure!(
            (2..=3).contains(&version),
            "GGUF version {version} isn't supported"
        );
        let (n_tensors, n_meta) = (r.len()?, r.len()?);
        let mut meta = HashMap::new();
        for _ in 0..n_meta {
            let key = r.text()?;
            let kind = r.u32()?;
            meta.insert(key, r.value(kind, 0)?);
        }
        let mut raw = vec![];
        for _ in 0..n_tensors {
            let name = r.text()?;
            let n = r.u32()? as usize;
            ensure!((1..=4).contains(&n), "bad tensor shape");
            let dims = (0..n).map(|_| r.len()).collect::<Result<Vec<_>>>()?;
            raw.push((name, dims, r.u32()?, r.len()?));
        }
        let align = match meta.get("general.alignment") {
            Some(Meta::Int(a)) if *a > 0 && *a <= 65536 => *a as usize,
            _ => 32,
        };
        let start = r.at.next_multiple_of(align);
        let total = r.total;
        let mut tensors = HashMap::new();
        for (name, dims, kind, offset) in raw {
            // Unsupported formats only matter if the model needs that tensor.
            let Ok((values, bytes)) = block(kind) else {
                tensors.insert(
                    name,
                    TensorInfo {
                        kind,
                        dims,
                        offset: 0,
                        bytes: 0,
                    },
                );
                continue;
            };
            let count = dims
                .iter()
                .try_fold(1usize, |a, d| a.checked_mul(*d))
                .context("bad tensor shape")?;
            ensure!(
                dims[0] > 0 && dims[0] % values == 0,
                "tensor {name} has a bad shape"
            );
            let bytes = (count / values)
                .checked_mul(bytes)
                .context("bad tensor size")?;
            let offset = start.checked_add(offset).context("bad tensor offset")?;
            ensure!(
                offset.checked_add(bytes).is_some_and(|e| e <= total),
                "the file is incomplete: {name} is cut off"
            );
            tensors.insert(
                name,
                TensorInfo {
                    kind,
                    dims,
                    offset: before + offset,
                    bytes,
                },
            );
        }
        Ok((meta, tensors, total))
    }

    pub fn int(&self, key: &str) -> Option<usize> {
        match self.meta.get(key)? {
            Meta::Int(v) => usize::try_from(*v).ok(),
            _ => None,
        }
    }
    /// A setting that may differ from layer to layer.
    pub fn layer_int(&self, key: &str, layer: usize) -> Option<usize> {
        match self.meta.get(key)? {
            Meta::List(v) => match v.get(layer)? {
                Meta::Int(v) => usize::try_from(*v).ok(),
                _ => None,
            },
            _ => self.int(key),
        }
    }
    pub fn float(&self, key: &str) -> Option<f32> {
        match self.meta.get(key)? {
            Meta::Float(v) => Some(*v as f32),
            Meta::Int(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn text(&self, key: &str) -> Option<&str> {
        match self.meta.get(key)? {
            Meta::Text(v) => Some(v),
            _ => None,
        }
    }
    pub fn flag(&self, key: &str) -> Option<bool> {
        match self.meta.get(key)? {
            Meta::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn list(&self, key: &str) -> Option<&[Meta]> {
        match self.meta.get(key)? {
            Meta::List(v) => Some(v),
            _ => None,
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("the model has no {name}"))?;
        block(t.kind)?;
        Ok(t)
    }

    /// Reads a tensor once it has been read ahead.
    fn read(&self, t: &TensorInfo, out: &mut [u8]) -> Result<()> {
        if let Some(a) = self.ahead.get() {
            let upto = a.upto.lock().unwrap();
            let far = a.moved.wait_while(upto, |n| *n < t.offset + t.bytes);
            drop(far.unwrap());
        }
        self.files.read(t.offset, out)
    }

    /// A tensor as it is in the file.
    pub fn raw(&self, t: &TensorInfo) -> Result<Vec<u8>> {
        let mut raw = vec![0; t.bytes];
        self.read(t, &mut raw)?;
        Ok(raw)
    }

    pub fn floats(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        let mut raw = vec![0; t.bytes];
        self.read(t, &mut raw)?;
        let mut out = vec![0.0; t.dims.iter().product()];
        decode(t.kind, &raw, &mut out);
        Ok(out)
    }

    /// Starts reading the file from front to back in the background. Hard disks
    /// are slow at anything else, and meanwhile the weights that are in can be
    /// worked on. Windows keeps what was read, for when it's needed. Reads only
    /// tensors whose names start with one of `parts`.
    pub fn read_ahead(&self, parts: &[&str]) {
        let needed = |n: &str| parts.iter().any(|p| n.starts_with(p));
        let mut parts: Vec<(usize, usize)> = self
            .tensors
            .iter()
            .filter(|(n, _)| needed(n))
            .map(|(_, t)| (t.offset, t.bytes))
            .collect();
        parts.sort_unstable();
        // Only single rows of this one are used, so it can wait.
        let late = self.tensors.get("per_layer_token_embd.weight");
        let late = late.map(|t| (t.offset, t.bytes));
        let ahead = self.ahead.get_or_init(Default::default).clone();
        let places = self.places.clone();
        std::thread::spawn(move || {
            let go = |parts: &[(usize, usize)], counts: bool| -> Result<()> {
                let files = Files::open(&places)?;
                let mut piece = vec![0; 4 << 20];
                for (offset, bytes) in parts {
                    for at in (0..*bytes).step_by(piece.len()) {
                        let n = piece.len().min(bytes - at);
                        files.read(offset + at, &mut piece[..n])?;
                        if counts && *ahead.upto.lock().unwrap() == STOP {
                            return Ok(());
                        }
                    }
                    if counts {
                        let mut upto = ahead.upto.lock().unwrap();
                        *upto = (*upto).max(offset + bytes);
                        ahead.moved.notify_all();
                    }
                }
                Ok(())
            };
            let _ = go(&parts, true);
            *ahead.upto.lock().unwrap() = STOP;
            ahead.moved.notify_all();
            let _ = go(late.as_slice(), false);
        });
    }

    /// Keeps a tensor in memory for `row`. Windows forgets parts of files that
    /// are larger than the free memory, and then every row waits for the disk.
    pub fn keep(&self, t: &TensorInfo) -> Result<()> {
        let mut raw = vec![0; t.bytes];
        self.read(t, &mut raw)?;
        let _ = self.kept.set((t.offset, raw));
        Ok(())
    }

    /// Decodes one row, used for token embeddings.
    pub fn row(&self, t: &TensorInfo, row: usize, out: &mut [f32]) -> Result<()> {
        let bytes = t.bytes / t.rows();
        if let Some((_, all)) = self.kept.get().filter(|(at, _)| *at == t.offset) {
            decode(t.kind, &all[row * bytes..][..bytes], out);
            return Ok(());
        }
        let mut raw = vec![0; bytes];
        self.files.read(t.offset + row * raw.len(), &mut raw)?;
        decode(t.kind, &raw, out);
        Ok(())
    }

    /// Bytes a weight matrix takes on the graphics card.
    pub fn packed_size(t: &TensorInfo) -> usize {
        let (blocks, format) = (t.dims.iter().product::<usize>() / 32, format_of(t));
        let (unit, words) = format.side();
        (blocks * format.main() + blocks / unit * words) * 4
    }

    /// Repacks a weight matrix into 32-value blocks the shaders understand, in
    /// two parts, one for each buffer. Uses only the rows to keep, and fills up
    /// the last group of rows.
    pub fn pack(
        &self,
        t: &TensorInfo,
        keep: impl Fn(usize) -> bool,
        pad: Option<Pad>,
        work: &mut Work,
    ) -> Result<(Format, usize)> {
        let format = format_of(t);
        let mut row = t.bytes / t.rows();
        if work.raw.len() < t.bytes {
            work.raw.resize(t.bytes, 0);
        }
        self.read(t, &mut work.raw[..t.bytes])?;
        let mut rows = 0;
        for r in (0..t.rows()).filter(|r| keep(*r)) {
            if r != rows {
                work.raw.copy_within(r * row..(r + 1) * row, rows * row);
            }
            rows += 1;
        }
        let mut cols = t.cols();
        if let Some(p) = pad {
            ensure!(
                matches!(t.kind, 0 | 1 | 30),
                "a matrix has a size that only works with float weights"
            );
            let raw = p.apply(&work.raw[..rows * row], cols, row / cols);
            work.raw = raw;
            row = row / cols * p.cols(cols);
            (cols, rows) = (p.cols(cols), p.rows(rows));
        }
        ensure!(cols % 32 == 0, "rows of {cols} values aren't supported");
        let blocks = cols / 32;

        let (unit, side) = format.side();
        let (a_row, b_row) = (blocks * format.main(), blocks / unit * side);
        let all = rows.next_multiple_of(super::gpu::ROWS);
        work.main.resize(all * a_row, 0);
        work.side.resize(all * b_row, 0);
        work.main[rows * a_row..].fill(0);
        work.side[rows * b_row..].fill(0);
        let group = (1 << 16) / cols + 1;
        work.main[..rows * a_row]
            .par_chunks_mut(group * a_row)
            .zip(work.side[..rows * b_row].par_chunks_mut(group * b_row))
            .zip(work.raw[..rows * row].par_chunks(group * row))
            .for_each_init(Vec::new, |blocks, ((a, b), src)| {
                blocks.resize(a.len() / format.main() * format.words(), 0);
                pack_blocks(t.kind, format, src, blocks);
                split(format, blocks, a, b);
            });
        Ok((format, rows))
    }
}

/// Zeros to add to a matrix, because the shaders work on 32 values at a time: so
/// many columns (or rows) in a piece, and how many each piece grows to.
#[derive(Debug, Clone, Copy)]
pub struct Pad {
    pub cols: [usize; 2],
    pub rows: [usize; 2],
}

impl Pad {
    pub fn cols(&self, n: usize) -> usize {
        n / self.cols[0] * self.cols[1]
    }
    pub fn rows(&self, n: usize) -> usize {
        n / self.rows[0] * self.rows[1]
    }
    /// A list with one value for each row.
    pub fn list(&self, values: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.rows(values.len())];
        let pieces = out.chunks_exact_mut(self.rows[1]);
        for (to, from) in pieces.zip(values.chunks_exact(self.rows[0])) {
            to[..from.len()].copy_from_slice(from);
        }
        out
    }
    /// `raw` has rows of `cols` values with `size` bytes each.
    pub fn apply(&self, raw: &[u8], cols: usize, size: usize) -> Vec<u8> {
        let (row, wide) = (cols * size, self.cols(cols) * size);
        let mut out = vec![0; self.rows(raw.len() / row) * wide];
        for (r, from) in raw.chunks_exact(row).enumerate() {
            let to = r / self.rows[0] * self.rows[1] + r % self.rows[0];
            let to = out[to * wide..][..wide].chunks_exact_mut(self.cols[1] * size);
            for (to, from) in to.zip(from.chunks_exact(self.cols[0] * size)) {
                to[..from.len()].copy_from_slice(from);
            }
        }
        out
    }
}

/// Room for repacking, kept from one matrix to the next.
#[derive(Default)]
pub struct Work {
    raw: Vec<u8>,
    pub main: Vec<u32>,
    pub side: Vec<u32>,
}

/// Turns whole blocks of a file into the engine's own.
fn pack_blocks(kind: u32, format: Format, src: &[u8], dst: &mut [u32]) {
    let (values, bytes) = block(kind).expect("checked when the file was opened");
    // 256 values at a time suits every format, except short float rows.
    let unit = if values == 256 { 256 } else { 32 };
    let src = src.chunks_exact(unit / values * bytes);
    for (dst, src) in dst.chunks_exact_mut(unit / 32 * format.words()).zip(src) {
        match kind {
            2 if format == Format::Q4 => pack_q4_0(src, dst),
            8 => pack_q8_0(src, dst),
            12 => pack_q4_k(src, dst),
            14 => pack_q6_k(src, dst),
            39 if format == Format::Mx => pack_mx(src, dst),
            _ => {
                let mut v = [0.0; 256];
                decode(kind, src, &mut v[..unit]);
                for (dst, v) in dst.chunks_mut(9).zip(v.chunks(32)) {
                    pack_floats(v, dst);
                }
            }
        }
    }
}

/// Splits packed blocks into the large reads and the small ones.
pub fn split(format: Format, data: &[u32], a: &mut [u32], b: &mut [u32]) {
    let (words, main, (unit, side)) = (format.words(), format.main(), format.side());
    for (a, w) in a.chunks_exact_mut(main).zip(data.chunks_exact(words)) {
        a.copy_from_slice(&w[..main]);
    }
    for (b, w) in b
        .chunks_exact_mut(side)
        .zip(data.chunks_exact(words * unit))
    {
        let last = |i: usize| w[i * words + main];
        match format {
            Format::Q4 | Format::Mx => b[0] = last(0) & 0xffff | last(1) << 16,
            Format::Q4K => {
                for i in 0..4 {
                    b[i] = last(2 * i) & 0xffff | last(2 * i + 1) << 16;
                }
                b[4] = last(0) >> 16 | last(1) & 0xffff_0000;
            }
            _ => b.copy_from_slice(&w[main..]),
        }
    }
}

fn format_of(t: &TensorInfo) -> Format {
    match t.kind {
        2 if t.cols() % 64 == 0 => Format::Q4,
        39 if t.cols() % 64 == 0 => Format::Mx,
        12 => Format::Q4K,
        14 => Format::Q6,
        _ => Format::Q8,
    }
}

/// How weights look on the graphics card, always in blocks of 32 values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    /// 4 words of 4-bit values, then a scale as a half float. The minimum is
    /// always eight times that.
    Q4,
    /// 4 words of 4-bit values, then scale and minimum as bytes. Eight blocks
    /// share the half floats these are multiples of: the first block has the one
    /// for scales in its last two bytes, the second the one for minimums.
    Q4K,
    /// 4 words of low bits, 2 words of high bits, then two scales.
    Q6,
    /// 8 words of signed bytes, then two scales.
    Q8,
    /// As `Q4`, but the values stand for those in `STEPS` (gpt-oss).
    Mx,
}

/// What the 4-bit values of `Format::Mx` stand for. The highest bit is the sign.
pub const STEPS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

impl Format {
    pub fn words(self) -> usize {
        match self {
            Self::Q4 | Self::Q4K | Self::Mx => 5,
            Self::Q6 => 7,
            Self::Q8 => 9,
        }
    }

    /// Words of a block that go in the buffer for large reads.
    pub fn main(self) -> usize {
        self.words() / 4 * 4
    }

    /// The other buffer, as split up by `gpu::split`: how many blocks go
    /// together, and the words they take.
    pub fn side(self) -> (usize, usize) {
        match self {
            Self::Q4 | Self::Mx => (2, 1),
            Self::Q4K => (8, 5),
            Self::Q6 => (1, 3),
            Self::Q8 => (1, 1),
        }
    }
}

fn half_at(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

fn two_halves(a: f32, b: f32) -> u32 {
    u32::from(f16::from_f32(a).to_bits()) | u32::from(f16::from_f32(b).to_bits()) << 16
}

/// Puts 32 values below 16 into 4 words: byte lanes, low nibbles first.
fn nibbles(q: &[u8], dst: &mut [u32]) {
    for (w, q) in dst.iter_mut().zip(q.chunks(8)) {
        *w = (0..4).fold(0, |w, i| {
            w | u32::from(q[i] & 15 | (q[i + 4] & 15) << 4) << (8 * i)
        });
    }
}

fn pack_q4_0(src: &[u8], dst: &mut [u32]) {
    pack_nibbles(&src[2..], dst);
    dst[4] = two_halves(half_at(src, 0), 0.0);
}

fn pack_mx(src: &[u8], dst: &mut [u32]) {
    pack_nibbles(&src[1..], dst);
    dst[4] = two_halves(mx_scale(src[0]), 0.0);
}

/// The file stores a power of two. Half of it, because `STEPS` are doubled.
fn mx_scale(power: u8) -> f32 {
    (f32::from(power) - 128.0).exp2()
}

/// Two values in each byte: the first half in the low bits, the second in the high.
fn pack_nibbles(src: &[u8], dst: &mut [u32]) {
    let w: [u32; 4] = std::array::from_fn(|i| word(src, i * 4));
    dst[0] = low(w[0]) | low(w[1]) << 4;
    dst[1] = low(w[2]) | low(w[3]) << 4;
    dst[2] = low(w[0] >> 4) | low(w[1] >> 4) << 4;
    dst[3] = low(w[2] >> 4) | low(w[3] >> 4) << 4;
}

fn word(src: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([src[at], src[at + 1], src[at + 2], src[at + 3]])
}

/// The low half of each byte.
fn low(w: u32) -> u32 {
    w & 0x0f0f_0f0f
}

/// The eight (scale, minimum) pairs of a Q4_K or Q5_K block.
fn k_scales(src: &[u8]) -> [(f32, f32); 8] {
    let (d, dmin) = (half_at(src, 0), half_at(src, 2));
    k_steps(src).map(|(s, m)| (d * f32::from(s), dmin * f32::from(m)))
}

/// The same as whole numbers, before they are scaled themselves.
fn k_steps(src: &[u8]) -> [(u8, u8); 8] {
    let b = &src[4..16];
    std::array::from_fn(|i| {
        let j = i % 4;
        if i < 4 {
            (b[j] & 63, b[4 + j] & 63)
        } else {
            (
                b[8 + j] & 15 | (b[j] >> 6) << 4,
                b[8 + j] >> 4 | (b[4 + j] >> 6) << 4,
            )
        }
    })
}

fn pack_q4_k(src: &[u8], dst: &mut [u32]) {
    let steps = k_steps(src);
    for (sub, dst) in dst.chunks_mut(5).enumerate() {
        let shift = sub as u32 % 2 * 4;
        for (i, dst) in dst[..4].iter_mut().enumerate() {
            let at = 16 + sub / 2 * 32 + i * 8;
            *dst = low(word(src, at) >> shift) | low(word(src, at + 4) >> shift) << 4;
        }
        let shared = if sub < 2 {
            &src[sub * 2..][..2]
        } else {
            &[0; 2]
        };
        dst[4] = u32::from_le_bytes([steps[sub].0, steps[sub].1, shared[0], shared[1]]);
    }
}

/// 256 values from 0 to 63.
fn q6_k_values(src: &[u8]) -> [u8; 256] {
    let mut q = [0u8; 256];
    for half in 0..2 {
        let (ql, qh) = (&src[half * 64..], &src[128 + half * 32..]);
        let q = &mut q[half * 128..];
        for l in 0..32 {
            q[l] = ql[l] & 15 | (qh[l] & 3) << 4;
            q[l + 32] = ql[l + 32] & 15 | (qh[l] >> 2 & 3) << 4;
            q[l + 64] = ql[l] >> 4 | (qh[l] >> 4 & 3) << 4;
            q[l + 96] = ql[l + 32] >> 4 | (qh[l] >> 6 & 3) << 4;
        }
    }
    q
}

fn q6_k_scale(src: &[u8], sub: usize) -> f32 {
    half_at(src, 208) * f32::from(src[192 + sub] as i8)
}

fn pack_q6_k(src: &[u8], dst: &mut [u32]) {
    let q = q6_k_values(src);
    for (b, (dst, q)) in dst.chunks_mut(7).zip(q.chunks(32)).enumerate() {
        nibbles(q, dst);
        dst[4] = 0;
        dst[5] = 0;
        for (i, q) in q.iter().enumerate() {
            let (vec, lane) = (i / 4, i % 4);
            dst[4 + vec / 4] |= u32::from(q >> 4) << (8 * lane + 2 * (vec % 4));
        }
        dst[6] = two_halves(q6_k_scale(src, b * 2), q6_k_scale(src, b * 2 + 1));
    }
}

fn pack_q8_0(src: &[u8], dst: &mut [u32]) {
    for (w, b) in dst.iter_mut().zip(src[2..34].chunks(4)) {
        *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    let scale = half_at(src, 0);
    dst[8] = two_halves(scale, scale);
}

fn pack_floats(v: &[f32], dst: &mut [u32]) {
    let mut scales = [0.0; 2];
    for (s, v) in scales.iter_mut().zip(v.chunks(16)) {
        let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        // Rounded up so that no value lands outside -127..127.
        *s = f16::from_f32(max / 127.0 * 1.0005).to_f32();
    }
    for (i, w) in dst[..8].iter_mut().enumerate() {
        let s = scales[i / 4];
        *w = u32::from_le_bytes(std::array::from_fn(|l| {
            let q = if s > 0.0 {
                (v[i * 4 + l] / s).round()
            } else {
                0.0
            };
            q.clamp(-127.0, 127.0) as i8 as u8
        }));
    }
    dst[8] = two_halves(scales[0], scales[1]);
}

/// Turns whole blocks of any supported format into plain floats.
pub fn decode(kind: u32, src: &[u8], out: &mut [f32]) {
    let (values, bytes) = block(kind).expect("checked when the file was opened");
    for (src, out) in src.chunks_exact(bytes).zip(out.chunks_exact_mut(values)) {
        match kind {
            0 => out[0] = f32::from_le_bytes([src[0], src[1], src[2], src[3]]),
            1 => out[0] = half_at(src, 0),
            30 => out[0] = bf16::from_le_bytes([src[0], src[1]]).to_f32(),
            2 => {
                let s = half_at(src, 0);
                for i in 0..16 {
                    out[i] = (f32::from(src[2 + i] & 15) - 8.0) * s;
                    out[i + 16] = (f32::from(src[2 + i] >> 4) - 8.0) * s;
                }
            }
            3 | 6 | 7 => {
                // 5 bits have the highest ones on their own.
                let (five, lowest) = (kind != 3, kind != 6);
                let at = if lowest { 4 } else { 2 };
                let high = if five { word(src, at) } else { 0 };
                let q = &src[at + if five { 4 } else { 0 }..];
                let s = half_at(src, 0);
                let least = if lowest { half_at(src, 2) } else { -16.0 * s };
                for (i, o) in out.iter_mut().enumerate() {
                    let low = q[i % 16] >> (i / 16 * 4) & 15;
                    let v = low | (high >> i & 1) as u8 * 16;
                    *o = f32::from(v) * s + least;
                }
            }
            8 => {
                let s = half_at(src, 0);
                for (o, b) in out.iter_mut().zip(&src[2..]) {
                    *o = f32::from(*b as i8) * s;
                }
            }
            12 => {
                for (sub, (s, m)) in k_scales(src).into_iter().enumerate() {
                    let qs = &src[16 + sub / 2 * 32..][..32];
                    for (o, q) in out[sub * 32..].iter_mut().zip(qs) {
                        *o = s * f32::from(q >> (sub % 2 * 4) & 15) - m;
                    }
                }
            }
            13 => {
                let (qh, qs) = (&src[16..48], &src[48..]);
                for (sub, (s, m)) in k_scales(src).into_iter().enumerate() {
                    for i in 0..32 {
                        let low = qs[sub / 2 * 32 + i] >> (4 * (sub % 2)) & 15;
                        let q = low | (qh[i] >> sub & 1) << 4;
                        out[sub * 32 + i] = s * f32::from(q) - m;
                    }
                }
            }
            39 => {
                let s = mx_scale(src[0]);
                for i in 0..16 {
                    out[i] = f32::from(STEPS[usize::from(src[1 + i] & 15)]) * s;
                    out[i + 16] = f32::from(STEPS[usize::from(src[1 + i] >> 4)]) * s;
                }
            }
            _ => {
                for (i, (o, q)) in out.iter_mut().zip(q6_k_values(src)).enumerate() {
                    *o = (f32::from(q) - 32.0) * q6_k_scale(src, i / 16);
                }
            }
        }
    }
}

/// Splits a whole matrix. For tests.
#[cfg(test)]
pub fn split_all(format: Format, data: &[u32], rows: usize) -> (Vec<u32>, Vec<u32>) {
    let blocks = data.len() / format.words();
    let all = blocks / rows * rows.next_multiple_of(super::gpu::ROWS);
    let (unit, side) = format.side();
    let mut a = vec![0; all * format.main()];
    let mut b = vec![0; all / unit * side];
    split(format, data, &mut a, &mut b);
    (a, b)
}

/// Reads back packed weights, the way the shaders do. For tests.
#[cfg(test)]
pub fn unpack(format: Format, w: &[u32]) -> Vec<f32> {
    let halves = |w: u32| {
        let f = |b: u32| f16::from_bits(b as u16).to_f32();
        [f(w), f(w >> 16)]
    };
    let nib = |w: &[u32], i: usize| w[i / 8] >> (8 * (i % 4) + 4 * (i / 4 % 2)) & 15;
    let shared = |b: usize| halves(w[b * 5 + 4])[1];
    let one = |b: usize, w: &[u32], i: usize| match format {
        Format::Q4 => (nib(w, i) as f32 - 8.0) * halves(w[4])[0],
        Format::Mx => f32::from(STEPS[nib(w, i) as usize]) * halves(w[4])[0],
        Format::Q4K => {
            let ([s, m, ..], first) = (w[4].to_le_bytes(), b / 8 * 8);
            nib(w, i) as f32 * f32::from(s) * shared(first) - f32::from(m) * shared(first + 1)
        }
        Format::Q6 => {
            let high = w[4 + i / 16] >> (8 * (i % 4) + 2 * (i / 4 % 4)) & 3;
            ((nib(w, i) | high << 4) as f32 - 32.0) * halves(w[6])[i / 16]
        }
        Format::Q8 => f32::from(w[i / 4].to_le_bytes()[i % 4] as i8) * halves(w[8])[i / 16],
    };
    w.chunks(format.words())
        .enumerate()
        .flat_map(|(b, w)| (0..32).map(|i| one(b, w, i)).collect::<Vec<_>>())
        .collect()
}

/// Made-up weights with sane scales. For tests.
#[cfg(test)]
pub fn sample(format: Format, blocks: usize) -> Vec<u32> {
    let mut w: Vec<u32> = (0..blocks * format.words())
        .map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(7))
        .collect();
    for (i, b) in w.chunks_mut(format.words()).enumerate() {
        let last = b.last_mut().unwrap();
        *last = match format {
            Format::Q4K => *last & 0x3f3f | two_halves(0.0, [0.0003, 0.002][i % 8 % 2]),
            _ => two_halves(0.01, 0.07),
        };
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_weights_match_plain_decoding() {
        // Arbitrary bytes, with sane scales written where each format keeps them.
        let noise: Vec<u8> = (0..256u32).map(|i| (i * 197 + 31) as u8).collect();
        let s = f16::from_f32(0.0123).to_le_bytes();
        for (kind, at, words, pack) in [
            (2, vec![0], 5, pack_q4_0 as fn(&[u8], &mut [u32])),
            (8, vec![0], 9, pack_q8_0),
            (12, vec![0, 2], 5, pack_q4_k),
            (14, vec![208], 7, pack_q6_k),
            (39, vec![], 5, pack_mx),
        ] {
            let (values, bytes) = block(kind).unwrap();
            let mut src = noise[..bytes].to_vec();
            if kind == 39 {
                src[0] = 121;
            }
            for a in at {
                src[a..a + 2].copy_from_slice(&s);
            }
            let mut plain = vec![0.0; values];
            decode(kind, &src, &mut plain);
            let mut packed = vec![0; values / 32 * words];
            pack(&src, &mut packed);
            let format = match kind {
                2 => Format::Q4,
                12 => Format::Q4K,
                14 => Format::Q6,
                39 => Format::Mx,
                _ => Format::Q8,
            };
            for (a, b) in plain.iter().zip(unpack(format, &packed)) {
                assert!(
                    (a - b).abs() <= a.abs() * 0.002 + 0.02,
                    "{kind}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn reads_older_formats() {
        let half = |v: f32| f16::from_f32(v).to_le_bytes();
        // The first and the last value are the largest, the others the smallest.
        let mut nibbles = [0u8; 16];
        (nibbles[0], nibbles[15]) = (0x0f, 0xf0);
        let high = (1u32 | 1 << 31).to_le_bytes();
        for (kind, parts, least, most) in [
            (3, vec![&half(0.5)[..], &half(-3.0)], -3.0, 4.5),
            (6, vec![&half(0.5)[..], &high], -8.0, 7.5),
            (7, vec![&half(0.5)[..], &half(-3.0), &high], -3.0, 12.5),
        ] {
            let src = [parts.concat(), nibbles.to_vec()].concat();
            assert_eq!(src.len(), block(kind).unwrap().1);
            let mut out = [0.0; 32];
            decode(kind, &src, &mut out);
            let mut want = [least; 32];
            (want[0], want[31]) = (most, most);
            assert_eq!(out, want, "{kind}");
        }
    }

    #[test]
    fn float_weights_keep_their_values() {
        let v: Vec<f32> = (0..32)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.01)
            .collect();
        let mut w = [0; 9];
        pack_floats(&v, &mut w);
        for (a, b) in v.iter().zip(unpack(Format::Q8, &w)) {
            assert!((a - b).abs() < 0.0003, "{a} vs {b}");
        }
    }

    #[test]
    fn rejects_files_that_are_not_models() {
        let dir = std::env::temp_dir().join(format!("gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, data) in [
            ("a", &b"hello world"[..]),
            (
                "b",
                b"GGUF\x03\0\0\0\xff\xff\xff\xff\xff\xff\xff\xff\x01\0\0\0\0\0\0\0",
            ),
        ] {
            let p = dir.join(name);
            std::fs::write(&p, data).unwrap();
            assert!(Gguf::open(&p).is_err());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
