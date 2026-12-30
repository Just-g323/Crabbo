//! The built-in model engine: installs GGUF models from Hugging Face and runs
//! them on the graphics card. One thread owns the card, and works on a few requests
//! by turns.

pub mod api;
pub mod chat;
mod cpu;
pub mod custom;
mod embed;
pub mod folders;
mod gguf;
mod gpu;
mod grammar;
mod hearing;
pub mod hub;
mod model;
pub mod ollama;
mod sampler;
mod seats;
#[cfg(test)]
mod tiny;
mod tokenizer;
mod vision;

use crate::{config, help};
use anyhow::{Result, anyhow, bail, ensure};
use chat::{Media, Piece, Prompt, Request, Splitter, Template};
use hub::Hub;
use seats::Seat;
use serde::Serialize;
use serde_json::Value;
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    pin::Pin,
    rc::Rc,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        mpsc,
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

/// What a running request reports.
#[derive(Debug)]
pub enum Event {
    /// The prompt was accepted and is being read.
    Started,
    Piece(Piece),
    Done {
        reason: &'static str,
        tokens_in: usize,
        tokens_out: usize,
        times: Times,
    },
    /// The request itself was the problem.
    Refused(String),
    Failed(String),
}

/// Where the time of a request went.
#[derive(Debug, Clone, Copy, Default)]
pub struct Times {
    pub load: Duration,
    pub prompt: Duration,
    pub reply: Duration,
    /// Tokens of the prompt that were still known from before.
    pub known: usize,
    /// Tokens the conversation has room for.
    pub context: usize,
}

/// Replies are short, so what a slow app hasn't fetched yet can wait here.
type Out = tokio_mpsc::UnboundedSender<Event>;

enum Job {
    Run {
        path: PathBuf,
        /// The file with the part for pictures and sound.
        eyes: Option<PathBuf>,
        name: String,
        request: Box<Request>,
        out: Out,
    },
    Embed {
        path: PathBuf,
        ask: embed::Ask,
        out: oneshot::Sender<Result<Result<embed::Vectors, String>>>,
    },
    Unload(oneshot::Sender<()>),
}

#[derive(Clone, Default, Serialize)]
pub struct Status {
    pub card: Option<String>,
    pub loaded: Option<String>,
    /// Layers of the loaded model on the card, and in all.
    pub layers: Option<[usize; 2]>,
    /// The longest conversation the loaded model has room for, in tokens.
    pub context: Option<usize>,
    /// How much of that the latest conversation takes up.
    pub context_used: usize,
    /// What was asked for, or 0 for the most that fits.
    pub context_setting: usize,
    pub memory: Option<gpu::Memory>,
    /// Speed of the latest reply.
    pub tokens_per_second: Option<f32>,
    /// Bytes of the loaded model that didn't fit on the card.
    pub in_ram: u64,
    /// Whether models may be kept in normal memory in part.
    pub offload: bool,
    /// Whether Gemma models look at pictures in high detail.
    pub sharp: bool,
    /// When the loaded model goes, in seconds since 1970, if ever.
    pub until: Option<u64>,
}

/// Room is needed on the card for the conversation and other programs, and in RAM for
/// Windows.
fn place(bytes: u64, card: u64, ram: Option<u64>, offload: bool) -> &'static str {
    let on_card = card.saturating_sub(1_800_000_000);
    let in_ram = ram.unwrap_or(0).saturating_sub(8_000_000_000);
    match bytes {
        b if b <= on_card => "card",
        b if offload && b <= on_card + in_ram => "ram",
        _ => "no",
    }
}

pub struct Engine {
    pub hub: Hub,
    status: Arc<Mutex<Status>>,
    context: Arc<AtomicUsize>,
    offload: Arc<AtomicBool>,
    sharp: Arc<AtomicBool>,
    /// The gateway is being turned off, so replies end where they are.
    ending: Arc<AtomicBool>,
    /// The settings file, for changes made on the dashboard.
    pub settings: OnceLock<PathBuf>,
    jobs: mpsc::Sender<Job>,
    /// Part of the name of the card, and its memory once that was looked up.
    card: (String, OnceLock<Option<u64>>),
}

impl Engine {
    pub fn new(cfg: &config::Engine, base: &Path) -> Result<Arc<Self>> {
        let status = Arc::new(Mutex::new(Status::default()));
        let (jobs, inbox) = mpsc::channel();
        let context = Arc::new(AtomicUsize::new(cfg.context));
        let offload = Arc::new(AtomicBool::new(cfg.offload));
        let sharp = Arc::new(AtomicBool::new(cfg.photo_detail == config::Detail::High));
        let ending = Arc::new(AtomicBool::new(false));
        let worker = Worker {
            context: context.clone(),
            card: cfg.card.clone(),
            offload: offload.clone(),
            sharp: sharp.clone(),
            ending: ending.clone(),
            status: status.clone(),
            gpu: None,
            loaded: None,
            embedder: None,
        };
        let at_once = cfg.at_once.clamp(1, 8);
        let rest = Duration::from_secs(cfg.keep_alive_minutes.max(1) * 60);
        std::thread::Builder::new()
            .name("engine".into())
            .spawn(move || worker.work(inbox, rest, at_once))?;
        Ok(Arc::new(Self {
            hub: Hub::new(
                base.join(&cfg.models_dir),
                (!cfg.ollama_dir.is_empty()).then(|| base.join(&cfg.ollama_dir)),
                folders::Folders::new(base, cfg.folders.clone()),
            )?,
            status,
            context,
            offload,
            sharp,
            ending,
            settings: OnceLock::new(),
            jobs,
            card: (cfg.card.clone(), OnceLock::new()),
        }))
    }

    pub fn status(&self) -> Status {
        Status {
            context_setting: self.context.load(Relaxed),
            offload: self.offload.load(Relaxed),
            sharp: self.sharp.load(Relaxed),
            ..self.status.lock().unwrap().clone()
        }
    }

    /// Changes the longest conversation (0 for the most that fits), here and in the
    /// settings file. A loaded model is loaded again for its next request.
    pub fn set_context(&self, size: usize) -> Result<()> {
        let value = match size {
            0 => "\"auto\"".to_string(),
            n => n.to_string(),
        };
        self.save("context", &value)?;
        self.context.store(size, Relaxed);
        Ok(())
    }

    /// Allows or forbids keeping part of a model in normal memory, in the same way.
    pub fn set_offload(&self, on: bool) -> Result<()> {
        self.save("offload", &on.to_string())?;
        self.offload.store(on, Relaxed);
        Ok(())
    }

    /// Changes how closely Gemma models look at pictures, from the next one on.
    pub fn set_detail(&self, detail: config::Detail) -> Result<()> {
        self.save("photo_detail", &serde_json::to_string(&detail)?)?;
        self.sharp.store(detail == config::Detail::High, Relaxed);
        Ok(())
    }

    /// Uses the models in one more folder, or no longer.
    pub fn set_folder(&self, path: &str, on: bool) -> Result<()> {
        let folders = &self.hub.folders;
        let list = match on {
            true => folders.with(path, &self.hub.own())?,
            false => folders.without(path),
        };
        // JSON's texts are right for the settings file too, except that "#" would
        // look like the start of a note.
        let text = serde_json::to_string(&list)?.replace('#', "\\u0023");
        self.save("folders", &text)?;
        folders.set(list);
        Ok(())
    }

    fn save(&self, key: &str, value: &str) -> Result<()> {
        match self.settings.get() {
            Some(path) => config::save(path, "engine", key, value),
            None => Ok(()),
        }
    }

    /// Where a model of this size would go: "card", "ram" (in part), "no" if it is
    /// too big for this PC, or "" if nobody knows.
    pub fn place(&self, bytes: u64) -> &'static str {
        let card = self.card.1.get_or_init(|| {
            let known = self.status().memory;
            Some(known.or_else(|| gpu::look(&self.card.0))?.total)
        });
        let ram = gpu::ram().map(|[_, all]| all);
        match card {
            Some(card) => place(bytes, *card, ram, self.offload.load(Relaxed)),
            None => "",
        }
    }

    /// Loads a model without asking it anything.
    pub async fn prepare(&self, name: &str, room: usize, keep: Option<Duration>) -> Result<()> {
        if self.embeds(name) {
            return Ok(()); // quick enough when it's needed
        }
        let own = || {
            let m = self.hub.find(name)?;
            m.extras.settings.get("num_ctx")?.as_u64()
        };
        let room = match room {
            0 => own().unwrap_or(0) as usize,
            n => n,
        };
        let room = room.min(config::MOST);
        let mut events = self.start(name, Request::nothing(room, keep))?;
        while let Some(event) = events.recv().await {
            match event {
                Event::Done { .. } => return Ok(()),
                Event::Refused(m) | Event::Failed(m) => bail!("{m}"),
                _ => {}
            }
        }
        bail!("the engine stopped")
    }

    /// Reads a request, with the model's own settings where it leaves them open.
    pub fn request(&self, name: &str, path: &str, body: &Value) -> Result<Request> {
        let mut body = body.clone();
        if let Some(m) = self.hub.find(name) {
            m.extras.apply(&mut body);
        }
        Request::parse(path, &body)
    }

    pub fn start(
        &self,
        name: &str,
        request: Request,
    ) -> Result<tokio_mpsc::UnboundedReceiver<Event>> {
        let m = self.hub.find(name).ok_or_else(|| self.absent(name))?;
        let (out, events) = tokio_mpsc::unbounded_channel();
        self.send(Job::Run {
            path: m.path,
            eyes: m.eyes,
            name: m.name,
            request: Box::new(request),
            out,
        })?;
        Ok(events)
    }

    /// Whether a model only makes embeddings.
    fn embeds(&self, name: &str) -> bool {
        self.hub
            .find(name)
            .is_some_and(|m| self.hub.about(&m).embeds)
    }

    /// Turns texts into vectors. The inner error is the request's own fault.
    async fn embed(&self, name: &str, ask: embed::Ask) -> Result<Result<embed::Vectors, String>> {
        let m = self.hub.find(name).ok_or_else(|| self.absent(name))?;
        if !self.hub.about(&m).embeds {
            return Ok(Err(format!(
                "\"{name}\" can't make embeddings. Use a model made for that, such as nomic-embed-text"
            )));
        }
        let (out, answer) = oneshot::channel();
        self.send(Job::Embed {
            path: m.path,
            ask,
            out,
        })?;
        answer.await?
    }

    /// The best model here for finding texts by meaning, if there is one.
    pub fn embedder(&self) -> Option<String> {
        let all = self.hub.installed();
        let ways = embed::WAYS.iter();
        let mut fit = ways.filter_map(|(part, ..)| {
            let mut all = all.iter();
            all.find(|m| m.name.to_lowercase().contains(part) && self.hub.about(m).embeds)
        });
        fit.next().map(|m| m.name.clone())
    }

    /// Texts as vectors for finding them again. A question is written differently
    /// from what it should find.
    pub async fn numbers(
        &self,
        name: &str,
        mut texts: Vec<String>,
        question: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let own = name.to_lowercase();
        let way = embed::WAYS.iter().find(|w| own.contains(w.0));
        let before = way.map_or("", |w| if question { w.1 } else { w.2 });
        texts.iter_mut().for_each(|t| t.insert_str(0, before));
        let ask = embed::Ask {
            texts,
            cut: true,
            ..Default::default()
        };
        match self.embed(name, ask).await? {
            Ok((vectors, _)) => Ok(vectors),
            Err(why) => bail!("{why}"),
        }
    }

    fn absent(&self, name: &str) -> anyhow::Error {
        let all = self.hub.installed();
        let near = help::near(name, all.iter().map(|m| m.name.as_str()));
        let near = near.map(|n| format!(". Did you mean {n}?"));
        anyhow!("\"{name}\" isn't installed{}", near.unwrap_or_default())
    }

    fn send(&self, job: Job) -> Result<()> {
        self.jobs
            .send(job)
            .map_err(|_| anyhow!("the engine has stopped. Turn Crabbo off and on again"))
    }

    /// Frees the graphics card, and with it the model file.
    pub async fn unload(&self) -> Result<()> {
        let (tx, rx) = oneshot::channel();
        self.send(Job::Unload(tx))?;
        Ok(rx.await?)
    }

    /// Ends the reply that is being written, as if it had reached its limit, and
    /// those that wait.
    pub fn end(&self) {
        self.ending.store(true, Relaxed);
    }

    pub async fn remove(&self, name: &str) -> Result<()> {
        if let Some(m) = self.hub.find(name)
            && m.made.is_some()
        {
            // Otherwise it would stay on the card under a name that is gone.
            if self.status().loaded.as_ref() == Some(&m.name) {
                self.unload().await?;
            }
            return self.hub.remove(&m.name);
        }
        if let Some(m) = self.hub.find(name)
            && self.hub.custom.on(&m.name).is_empty()
            && !m.from_ollama
            && !m.from_folder
            && (self.status().loaded.as_ref() == Some(&m.name) || self.embeds(name))
        {
            self.unload().await?;
        }
        self.hub.remove(name)
    }
}

struct Loaded {
    path: PathBuf,
    /// The settings it was loaded with.
    context: usize,
    offload: bool,
    /// The most room a request has asked for.
    room: usize,
    model: model::Model,
    tokenizer: tokenizer::Tokenizer,
    template: Option<Template>,
    /// Looks at pictures, once there was one.
    vision: Option<vision::Vision>,
    /// Listens to sounds, in the same way.
    hearing: Option<Arc<hearing::Hearing>>,
    /// The conversation on the card, and the ones that wait.
    seat: Seat,
    others: Vec<Seat>,
}

/// A request that is being worked on.
struct Talk<'a> {
    name: String,
    keep: Option<Duration>,
    out: Out,
    /// The number of its conversation, once it has one.
    seat: Rc<Cell<u64>>,
    work: Pin<Box<dyn Future<Output = Result<()>> + 'a>>,
}

/// Lets another request go on, if there is one.
async fn pause() {
    let mut paused = false;
    std::future::poll_fn(|_| match std::mem::replace(&mut paused, true) {
        true => Poll::Ready(()),
        false => Poll::Pending,
    })
    .await
}

struct Worker {
    context: Arc<AtomicUsize>,
    card: String,
    offload: Arc<AtomicBool>,
    sharp: Arc<AtomicBool>,
    ending: Arc<AtomicBool>,
    status: Arc<Mutex<Status>>,
    gpu: Option<gpu::Gpu>,
    loaded: Option<Loaded>,
    /// It is small, so it stays next to the other model.
    embedder: Option<embed::Embedder>,
}

impl Talk<'_> {
    fn fails(&self, problem: &str) {
        let problem = help::engine(problem, &self.name);
        let _ = self.out.send(Event::Failed(problem));
    }
}

/// How long one request has the card while others wait.
const TURN: Duration = Duration::from_millis(400);

const BLIND: &str = "this model can't look at pictures. Choose one that can, such as Gemma 3 4B, Gemma 4, Qwen 3.5 or LFM3 Omni";
const DEAF: &str =
    "this model can't listen to sound. Choose one that can, such as Gemma 4 E4B or LFM3 Omni";
const CRASHED: &str = "the engine crashed on this request and was restarted";

impl Worker {
    fn work(self, inbox: mpsc::Receiver<Job>, usual: Duration, at_once: usize) {
        let cell = RefCell::new(self);
        let mut rest = usual;
        let mut waiting: VecDeque<Job> = VecDeque::new();
        let mut talks: VecDeque<Talk> = VecDeque::new();
        let mut turn_ends = Instant::now();
        // The first in line has to wait until nothing else is going on.
        let mut held = false;
        loop {
            if talks.is_empty() && waiting.is_empty() {
                match inbox.recv_timeout(rest) {
                    Ok(job) => waiting.push_back(job),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        let mut w = cell.borrow_mut();
                        w.embedder = None;
                        w.unload();
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            waiting.extend(inbox.try_iter());
            held &= !talks.is_empty();
            while !held && let Some(job) = waiting.pop_front() {
                let alone = talks.is_empty();
                match job {
                    Job::Run { ref out, .. } if out.is_closed() => {}
                    Job::Run {
                        path,
                        eyes,
                        name,
                        request,
                        out,
                    } if alone
                        || (talks.len() < at_once && cell.borrow().suits(&path, request.room)) =>
                    {
                        let seat = Rc::new(Cell::new(0));
                        let mut talk = Talk {
                            name: name.clone(),
                            keep: request.keep,
                            out: out.clone(),
                            seat: seat.clone(),
                            work: Box::pin(std::future::ready(Ok(()))),
                        };
                        let cell = &cell;
                        talk.work = Box::pin(async move {
                            Self::run(cell, &path, eyes.as_deref(), &name, &request, &out, &seat)
                                .await
                        });
                        // It starts right away.
                        talks.push_front(talk);
                        turn_ends = Instant::now() + TURN;
                        // It may bring its own model, so nobody joins before that is in.
                        if alone {
                            break;
                        }
                    }
                    Job::Embed { path, ask, out } => {
                        let run = || cell.borrow_mut().embed(&path, &ask, alone);
                        match catch_unwind(AssertUnwindSafe(run)) {
                            Ok(Some(done)) => drop(out.send(done)),
                            Ok(None) => {
                                waiting.push_front(Job::Embed { path, ask, out });
                                held = true;
                            }
                            Err(_) => {
                                cell.borrow_mut().crashed();
                                let _ = out.send(Err(anyhow!(CRASHED)));
                                for t in talks.drain(..) {
                                    t.fails(CRASHED);
                                }
                            }
                        }
                    }
                    Job::Unload(done) if alone => {
                        let mut w = cell.borrow_mut();
                        w.embedder = None;
                        w.unload();
                        let _ = done.send(());
                    }
                    job => {
                        waiting.push_front(job);
                        break;
                    }
                }
            }

            let Some(talk) = talks.front_mut() else {
                continue;
            };
            let mut context = Context::from_waker(Waker::noop());
            // A crash in one request must not take the gateway down.
            let step = catch_unwind(AssertUnwindSafe(|| talk.work.as_mut().poll(&mut context)));
            let done = match step {
                Ok(Poll::Pending) => {
                    if talks.len() > 1 && Instant::now() >= turn_ends {
                        talks.rotate_left(1);
                        // Changing places may take at most a small part of the time.
                        let weight = cell.borrow().loaded.as_ref().map_or(0, Loaded::weighs);
                        let change = Duration::from_secs_f64(weight as f64 * 2.0 / 6e9);
                        turn_ends = Instant::now() + TURN.max(change * 8);
                    }
                    continue;
                }
                Ok(Poll::Ready(done)) => done,
                Err(_) => {
                    // The others lost what the model remembered of them.
                    for t in talks.drain(..) {
                        t.fails(CRASHED);
                    }
                    cell.borrow_mut().crashed();
                    continue;
                }
            };
            let talk = talks.pop_front().expect("it was just there");
            turn_ends = Instant::now() + TURN;
            rest = talk.keep.unwrap_or(usual);
            let mut w = cell.borrow_mut();
            let until = SystemTime::now().checked_add(rest);
            let until = until.and_then(|t| t.duration_since(UNIX_EPOCH).ok());
            w.status.lock().unwrap().until = until.map(|t| t.as_secs());
            if let Some(l) = &mut w.loaded {
                l.free(talk.seat.get(), done.is_ok());
            }
            match done {
                Ok(()) if rest.is_zero() && talks.is_empty() => w.unload(),
                Ok(()) => {}
                Err(e) => talk.fails(&format!("{e:#}")),
            }
        }
    }

    /// After a crash, nothing on the card can be trusted.
    fn crashed(&mut self) {
        self.unload();
        self.embedder = None;
        self.gpu = None;
    }

    /// Whether the loaded model can take one more request as it is.
    fn suits(&self, path: &Path, room: usize) -> bool {
        let (context, offload) = (self.context.load(Relaxed), self.offload.load(Relaxed));
        self.loaded.as_ref().is_some_and(|l| {
            l.path == path
                && (l.context, l.offload) == (context, offload)
                && (room <= l.room || room <= l.model.shape.context)
        })
    }

    /// The model with this conversation on the card.
    fn at(&mut self, seat: u64) -> Result<(&mut Loaded, &gpu::Gpu)> {
        let (Some(l), Some(gpu)) = (&mut self.loaded, &self.gpu) else {
            bail!("the model was unloaded");
        };
        l.sit(gpu, seat)?;
        Ok((l, gpu))
    }

    fn unload(&mut self) {
        if self.loaded.take().is_some() {
            if let Some(gpu) = &self.gpu {
                let _ = gpu.wait(); // lets the card release the memory
            }
            let mut status = self.status.lock().unwrap();
            *status = Status {
                card: status.card.take(),
                tokens_per_second: status.tokens_per_second,
                memory: self.gpu.as_ref().and_then(|g| g.memory()),
                ..Status::default()
            };
        }
    }

    /// Gets hold of the card.
    fn wake(&mut self) -> Result<()> {
        if self.gpu.is_none() {
            let gpu = gpu::Gpu::new(&self.card)?;
            self.status.lock().unwrap().card = Some(gpu.name.clone());
            self.gpu = Some(gpu);
        }
        Ok(())
    }

    /// Nothing means that it has to wait until it is `alone`, for lack of room.
    fn embed(
        &mut self,
        path: &Path,
        ask: &embed::Ask,
        alone: bool,
    ) -> Option<Result<Result<embed::Vectors, String>>> {
        if self.embedder.as_ref().is_none_or(|e| e.path != path) {
            let mut new = self.embedder(path);
            if new.is_err() && !alone {
                return None;
            }
            if new.is_err() && self.loaded.is_some() {
                // The other model may have left too little room.
                self.unload();
                new = self.embedder(path);
            }
            match new {
                Ok(e) => self.embedder = Some(e),
                Err(e) => return Some(Err(e)),
            }
        }
        let (Some(e), Some(gpu)) = (&self.embedder, &self.gpu) else {
            unreachable!("both were just set")
        };
        Some(e.run(gpu, ask))
    }

    fn embedder(&mut self, path: &Path) -> Result<embed::Embedder> {
        self.wake()?;
        self.embedder = None;
        embed::Embedder::load(self.gpu.as_mut().expect("just set"), path)
    }

    fn load(&mut self, path: &Path, name: &str, mut room: usize) -> Result<()> {
        let context = self.context.load(Relaxed);
        let offload = self.offload.load(Relaxed);
        if let Some(l) = &self.loaded
            && l.path == path
            && (l.context, l.offload) == (context, offload)
        {
            room = room.max(l.room);
        }
        if self.suits(path, room) {
            self.status.lock().unwrap().loaded = Some(name.into());
            return Ok(());
        }
        self.unload();
        self.wake()?;
        let gpu = self.gpu.as_mut().expect("just set");
        let file = gguf::Gguf::open(path)?;
        let tokenizer = tokenizer::Tokenizer::new(&file)?;
        let template = Template::of(&file)?;
        let model = model::Model::load(gpu, file, context, room, offload)?;
        {
            let mut status = self.status.lock().unwrap();
            status.in_ram = model.in_ram;
            status.layers = Some(model.layers());
            status.context = Some(model.shape.context);
            status.context_used = 0;
            status.memory = gpu.memory();
        }
        self.loaded = Some(Loaded {
            path: path.into(),
            context,
            offload,
            room,
            model,
            tokenizer,
            template,
            vision: None,
            hearing: None,
            seat: Seat::new(1),
            others: vec![],
        });
        self.status.lock().unwrap().loaded = Some(name.into());
        Ok(())
    }

    /// Works on a request. Between its steps others may have their turn.
    async fn run(
        cell: &RefCell<Self>,
        path: &Path,
        eyes: Option<&Path>,
        name: &str,
        req: &Request,
        out: &Out,
        seat: &Cell<u64>,
    ) -> Result<()> {
        let clock = Instant::now();
        let mut worker = cell.borrow_mut();
        let w = &mut *worker;
        w.load(path, name, req.room)?;
        let mut times = Times {
            load: clock.elapsed(),
            ..Times::default()
        };
        let sharp = w.sharp.load(Relaxed);
        let (status, ending) = (w.status.clone(), w.ending.clone());
        let (Some(l), Some(gpu)) = (&mut w.loaded, &mut w.gpu) else {
            unreachable!("load succeeded")
        };
        let refuse = |why: String| {
            let _ = out.send(Event::Refused(why));
            Ok(())
        };
        let ears = eyes.filter(|e| hearing::supported(e));
        let eyes = eyes.filter(|e| vision::supported(e));
        // Before the model's template, which would complain in words nobody knows.
        if let Prompt::Chat { files, .. } = &req.prompt {
            let has = |sound: bool| {
                let mut files = files.iter();
                files.any(|f| matches!(f, Media::Sound(_)) == sound)
            };
            if has(true) && ears.is_none() {
                return refuse(DEAF.into());
            }
            if has(false) && eyes.is_none() {
                return refuse(BLIND.into());
            }
        }
        let chat = matches!(req.prompt, Prompt::Chat { .. });
        let text = match (&req.prompt, &l.template) {
            (Prompt::Nothing, _) => {
                let done = Event::Done {
                    reason: "load",
                    tokens_in: 0,
                    tokens_out: 0,
                    times,
                };
                let _ = out.send(Event::Started);
                let _ = out.send(done);
                return Ok(());
            }
            (Prompt::Raw(t), _) => t.clone(),
            (Prompt::Middle(before, after), _) => {
                if l.tokenizer.special("<|fim_middle|>").is_none() {
                    return refuse("this model can't fill in the middle of a text. Choose one that can, such as Qwen 3 Coder".into());
                }
                format!("<|fim_prefix|>{before}<|fim_suffix|>{after}<|fim_middle|>")
            }
            (p, Some(t)) => match t.render(p, &l.tokenizer) {
                Ok(t) => t,
                Err(e) => return refuse(format!("{e:#}")),
            },
            (_, None) => {
                return refuse("this model has no chat template. Use /v1/completions".into());
            }
        };
        let mut tokens = l.tokenizer.encode(&text)?;
        let files = match &req.prompt {
            Prompt::Chat { files, .. } => &files[..],
            _ => &[],
        };
        let mut ready = vec![];
        for file in files {
            let part = match file {
                Media::Picture(file, close) => {
                    let Some(eyes) = eyes else {
                        return refuse(BLIND.into());
                    };
                    if l.vision.is_none() {
                        l.vision = Some(vision::Vision::load(gpu, eyes)?);
                    }
                    let v = l.vision.as_ref().expect("just set");
                    l.model.takes(v.out, v.deep)?;
                    v.prepare(file, sharp || *close)
                        .map(|r| Ready::Picture(r, v.open))
                }
                Media::Sound(file) => {
                    let Some(ears) = ears else {
                        return refuse(DEAF.into());
                    };
                    if l.hearing.is_none() {
                        l.hearing = Some(Arc::new(hearing::Hearing::load(ears)?));
                    }
                    let h = l.hearing.as_ref().expect("just set");
                    l.model.takes(h.out, 0)?;
                    h.prepare(file).map(|c| Ready::Sound(Arc::new(c)))
                }
            };
            match part {
                Ok(r) => ready.push(r),
                Err(e) => return refuse(format!("{e:#}")),
            }
        }
        if !ready.is_empty() {
            let marks = [
                l.vision.as_ref().map(|v| v.marks()),
                l.hearing.as_ref().map(|h| h.marks()),
            ];
            tokens = match place_files(&l.tokenizer, marks, &tokens, &ready) {
                Ok(t) => t,
                Err(e) => return refuse(format!("{e:#}")),
            };
        }
        let context = l.model.shape.context;
        times.context = context;
        if tokens.is_empty() {
            return refuse("the prompt is empty".into());
        }
        if tokens.len() >= context {
            return refuse(format!(
                "the conversation is {} tokens long and there is room for {context}. Nothing was cut. Forget the oldest messages, start a new chat, or pick a larger context on the dashboard",
                tokens.len()
            ));
        }
        if out.send(Event::Started).is_err() {
            return Ok(());
        }
        drop(worker);

        let clock = Instant::now();
        let mut worker = loop {
            let mut worker = cell.borrow_mut();
            let w = &mut *worker;
            let (Some(l), Some(gpu)) = (&mut w.loaded, &w.gpu) else {
                bail!("the model was unloaded");
            };
            if let Some(id) = l.choose(gpu, &tokens)? {
                seat.set(id);
                break worker;
            }
            drop(worker);
            if out.is_closed() {
                return Ok(());
            }
            pause().await;
        };
        let (l, gpu) = worker.at(seat.get())?;
        l.model.scene.clear();
        let mut at = 0;
        for r in &ready {
            let first = r.tokens().first().copied();
            at += tokens[at..]
                .iter()
                .position(|t| Some(*t) == first)
                .unwrap_or(0);
            l.model.scene.push(vision::Placed {
                at,
                grid: r.grid(),
                open: matches!(r, Ready::Picture(_, true)),
                vectors: Arc::default(),
            });
            at += r.grid()[0] * r.grid()[1];
        }
        // The last token always runs again, to get its scores.
        let mut same = l
            .seat
            .seen
            .iter()
            .zip(&tokens)
            .take_while(|(a, b)| a == b)
            .count();
        // Some pictures are read as a whole or not at all.
        let inside = |p: &&vision::Placed| p.open && p.meets(same, 1);
        same = l.model.scene.iter().find(inside).map_or(same, |p| p.at);
        l.go_back(gpu, same.min(tokens.len() - 1));
        times.known = l.seat.seen.len();
        let mut old = std::mem::take(&mut l.seat.pictures);
        drop(worker);
        for (i, r) in ready.iter().enumerate() {
            let mut worker = cell.borrow_mut();
            let (l, gpu) = worker.at(seat.get())?;
            let p = &l.model.scene[i];
            let code = tokens[p.at];
            let vectors = match old.remove(&code).or(l.seat.pictures.get(&code).cloned()) {
                Some(v) => v,
                None if p.at + p.count() <= l.seat.seen.len() => continue,
                None => {
                    if out.is_closed() {
                        return Ok(());
                    }
                    match r {
                        Ready::Picture(r, _) => {
                            let v = l.vision.as_ref().expect("loaded for them");
                            Arc::new(v.look(gpu, r)?)
                        }
                        Ready::Sound(c) => {
                            let h = l.hearing.clone().expect("loaded for them");
                            let mut work = hearing::Hearing::listen(c.clone());
                            drop(worker);
                            let vectors = loop {
                                if out.is_closed() {
                                    return Ok(());
                                }
                                if let Some(v) = h.step(&mut work)? {
                                    break v;
                                }
                                pause().await;
                            };
                            worker = cell.borrow_mut();
                            Arc::new(vectors)
                        }
                    }
                }
            };
            let (l, _) = worker.at(seat.get())?;
            l.seat.pictures.insert(code, vectors.clone());
            l.model.scene[i].vectors = vectors;
        }
        // The next message usually repeats all but the end of this prompt.
        let mark = tokens.len().saturating_sub(8);
        let mut scores = None;
        loop {
            if out.is_closed() {
                return Ok(());
            }
            let mut worker = cell.borrow_mut();
            let (l, gpu) = worker.at(seat.get())?;
            let at = l.seat.seen.len();
            if at >= tokens.len() {
                break;
            }
            let mut end = l.model.stretch(at, tokens.len());
            if l.model.has_memory() {
                if at < mark {
                    end = end.min(mark);
                } else if at == mark && at > 0 {
                    l.model.save_memory(gpu);
                    l.seat.saved = at;
                }
            }
            scores = l
                .model
                .run(gpu, &tokens[at..end], at, end == tokens.len())?;
            l.seat.seen.extend(&tokens[at..end]);
            drop(worker);
            pause().await;
        }

        times.prompt = clock.elapsed();

        let seed = req.seed.unwrap_or_else(|| {
            let now = SystemTime::now().duration_since(UNIX_EPOCH);
            now.map_or(1, |d| d.as_nanos() as u64)
        });
        let mut sampler = sampler::Sampler::new(req.settings.clone(), seed);
        let mut worker = cell.borrow_mut();
        let (l, _) = worker.at(seat.get())?;
        let mut split = Splitter::new(chat, &text, req.stop.clone());
        if let Prompt::Chat { tools, .. } = &req.prompt {
            split.tools = tools.clone();
            split.calls = l.template.as_ref().map(|t| t.calls).unwrap_or_default();
        }
        let mut format = req
            .format
            .as_ref()
            .map(|g| Follow::new(g, split.thinking()));
        if let Prompt::Chat { think, .. } = &req.prompt
            && *think != Some(false)
            && let Some(f) = &mut format
        {
            f.may_think = l.template.as_ref().is_some_and(|t| t.thinks);
        }
        drop(worker);
        let room = context - tokens.len();
        let limit = req.limit.unwrap_or(room).min(room);
        let (mut written, mut bytes, mut used_tool) = (vec![], vec![], false);
        let mut reason = "length";
        let clock = Instant::now();
        let mut send = |pieces: Vec<Piece>| {
            pieces.into_iter().all(|p| {
                used_tool |= matches!(p, Piece::Tool(..));
                out.send(Event::Piece(p)).is_ok()
            })
        };
        while written.len() < limit && !ending.load(Relaxed) {
            let mut worker = cell.borrow_mut();
            let (l, gpu) = worker.at(seat.get())?;
            let got = scores.take().ok_or(anyhow!("the model gave no scores"))?;
            ensure!(
                got[0].is_finite(),
                "the model's output is broken (not a number)"
            );
            let tokenizer = &l.tokenizer;
            let next = match format.as_ref().filter(|f| f.active) {
                Some(f) if f.state.finished() => {
                    reason = "stop";
                    break;
                }
                Some(f) => {
                    let fits = |t: u32| f.fits(tokenizer, t);
                    sampler.pick(got, &written, Some(&fits))
                }
                None => sampler.pick(got, &written, None),
            };
            written.push(next);
            if l.tokenizer.stop.contains(&next) {
                reason = "stop";
                break;
            }
            bytes.extend_from_slice(l.tokenizer.piece(next));
            let pieces = split.feed(&whole_text(&mut bytes));
            if let Some(f) = &mut format {
                f.wrote(l.tokenizer.piece(next), split.thinking());
            }
            if !send(pieces) {
                return Ok(()); // the client left
            }
            if split.stopped {
                reason = "stop";
                break;
            }
            if written.len() < limit {
                l.model.guess = guess(&l.seat.seen, next);
                let at = l.seat.seen.len();
                scores = l.model.run(gpu, &[next], at, true)?;
                l.seat.seen.push(next);
            }
            drop(worker);
            pause().await;
        }
        let rest = String::from_utf8_lossy(&bytes).into_owned();
        let mut pieces = split.feed(&rest);
        pieces.extend(split.finish());
        send(pieces);
        times.reply = clock.elapsed();
        if used_tool && reason == "stop" {
            reason = "tool_calls";
        }
        {
            let mut status = status.lock().unwrap();
            if written.len() > 4 {
                let speed = written.len() as f32 / clock.elapsed().as_secs_f32();
                status.tokens_per_second = Some(speed);
            }
            status.context_used = tokens.len() + written.len();
            let worker = cell.borrow();
            status.memory = worker.gpu.as_ref().and_then(|g| g.memory());
        }
        let _ = out.send(Event::Done {
            reason,
            tokens_in: tokens.len(),
            tokens_out: written.len(),
            times,
        });
        Ok(())
    }
}

/// Keeps a reply to its format. Thinking comes first and is free.
struct Follow<'a> {
    state: grammar::State<'a>,
    active: bool,
    may_think: bool,
    thinking: bool,
}

impl<'a> Follow<'a> {
    fn new(g: &'a grammar::Grammar, thinking: bool) -> Self {
        Self {
            state: g.start(),
            active: !thinking,
            may_think: false,
            thinking,
        }
    }

    fn opens(&self, piece: &[u8]) -> bool {
        self.may_think && self.state.untouched() && matches!(piece, b"<think>" | b"<|channel>")
    }

    fn fits(&self, tokenizer: &tokenizer::Tokenizer, token: u32) -> bool {
        if tokenizer.stop.contains(&token) {
            return self.state.can_end();
        }
        let piece = tokenizer.piece(token);
        !piece.is_empty() && (self.opens(piece) || self.state.fits(piece))
    }

    /// `thinking`: whether the text so far ends in the middle of that.
    fn wrote(&mut self, piece: &[u8], thinking: bool) {
        if self.active {
            match self.opens(piece) {
                true => (self.active, self.may_think) = (false, false),
                false => self.state.write(piece),
            }
        } else if self.thinking && !thinking {
            self.active = true;
        }
        self.thinking = thinking;
    }
}

/// A picture or a sound, ready for the model.
enum Ready {
    /// And whether its parts see each other, whatever their order.
    Picture(vision::Ready, bool),
    Sound(Arc<hearing::Clip>),
}

impl Ready {
    fn tokens(&self) -> Vec<u32> {
        match self {
            Self::Picture(r, _) => r.tokens().collect(),
            Self::Sound(c) => c.tokens().collect(),
        }
    }
    /// Tokens across and down.
    fn grid(&self) -> [usize; 2] {
        match self {
            Self::Picture(r, _) => r.grid,
            Self::Sound(c) => [c.count, 1],
        }
    }
}

/// Puts the tokens of pictures and sounds where the chat template left a mark for
/// each. `marks`: those for pictures and for sounds, if the model has them.
fn place_files(
    tokenizer: &tokenizer::Tokenizer,
    marks: [Option<vision::Marks>; 2],
    tokens: &[u32],
    files: &[Ready],
) -> Result<Vec<u32>> {
    let id = |name: &str| {
        tokenizer
            .special(name)
            .ok_or(anyhow!("the model has no {name}"))
    };
    let mut known = vec![];
    for (sound, marks) in [false, true].into_iter().zip(marks) {
        if let Some(m) = marks {
            let all = |names: &[&str]| names.iter().map(|n| id(n)).collect::<Result<Vec<_>>>();
            let [before, after] = m.around;
            known.push((id(m.marker)?, sound, [all(before)?, all(after)?]));
        }
    }
    let mut files = files.iter();
    let mut out = vec![];
    for t in tokens {
        let Some((_, sound, around)) = known.iter().find(|k| k.0 == *t) else {
            out.push(*t);
            continue;
        };
        let file = files.next();
        let file = file.filter(|f| matches!(f, Ready::Sound(_)) == *sound);
        let file = file.ok_or(anyhow!(
            "this model's template mixed up the pictures and sounds"
        ))?;
        out.extend(&around[0]);
        out.extend(file.tokens());
        out.extend(&around[1]);
    }
    ensure!(
        files.next().is_none(),
        "this model's template made no room for a picture or sound in the chat"
    );
    Ok(out)
}

/// The token that came after `next` the last time, at best with the same token
/// before it.
fn guess(seen: &[u32], next: u32) -> Option<u32> {
    let last = seen.last();
    let mut spots = (0..seen.len().saturating_sub(1)).rev();
    let spots: Vec<usize> = spots
        .by_ref()
        .filter(|&i| seen[i] == next)
        .take(64)
        .collect();
    let same = spots.iter().find(|&&i| i > 0 && Some(&seen[i - 1]) == last);
    let after = same.or(spots.first()).map(|i| seen[i + 1]);
    after.filter(|t| !vision::is_picture(*t)).or(Some(next))
}

/// Takes the finished characters out of `bytes`, leaving a half-written one.
fn whole_text(bytes: &mut Vec<u8>) -> String {
    let keep = match std::str::from_utf8(bytes) {
        Err(e) if e.error_len().is_none() => bytes.len() - e.valid_up_to(),
        _ => 0,
    };
    let rest = bytes.split_off(bytes.len() - keep);
    let text = String::from_utf8_lossy(bytes).into_owned();
    *bytes = rest;
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_from_what_came_before() {
        assert_eq!(guess(&[1, 2, 3, 9, 2, 4, 1], 2), Some(3));
        assert_eq!(guess(&[1, 2, 3, 9, 2, 4, 7], 2), Some(4));
        assert_eq!(guess(&[1], 5), Some(5));
    }

    #[test]
    fn waits_for_whole_characters() {
        let mut b = "aé".as_bytes()[..2].to_vec();
        assert_eq!(whole_text(&mut b), "a");
        b.push("é".as_bytes()[1]);
        assert_eq!(whole_text(&mut b), "é");
        let mut broken = vec![b'a', 0xff, b'b'];
        assert_eq!(whole_text(&mut broken), "a\u{fffd}b");
    }

    /// Run by hand, with a model file:
    /// `ENGINE_MODEL=<file> cargo test --release speaks -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a model file"]
    fn speaks() {
        let path = std::env::var("ENGINE_MODEL").unwrap();
        let t0 = Instant::now();
        let g = gguf::Gguf::open(path.as_ref()).unwrap();
        let tok = tokenizer::Tokenizer::new(&g).unwrap();
        let mut gpu = gpu::Gpu::new("").unwrap();
        println!("tokenizer and {} ready {:?}", gpu.name, t0.elapsed());
        let mut m = model::Model::load(&mut gpu, g, 4096, 0, true).unwrap();
        println!("in normal memory: {:.1} GB", m.in_ram as f64 / 1e9);
        println!(
            "loaded {:?}, layers {:?}, {:?}",
            t0.elapsed(),
            m.layers(),
            gpu.memory()
        );
        let text = std::env::var("ENGINE_PROMPT").unwrap_or("The capital of France is".into());
        let mut all = tok.encode(&text).unwrap();
        println!("{} tokens {:?}", all.len(), &all[..all.len().min(12)]);
        let t = Instant::now();
        let mut next = None;
        let size = m.batch();
        for (i, c) in all.chunks(size).enumerate() {
            let end = (i + 1) * size >= all.len();
            next = m.run(&gpu, c, i * size, end).unwrap();
        }
        println!(
            "prompt {:.1} tokens/s",
            all.len() as f32 / t.elapsed().as_secs_f32()
        );
        let greedy = sampler::Settings {
            temperature: 0.0,
            ..Default::default()
        };
        let mut pick = sampler::Sampler::new(greedy, 0);
        let (t, n, start) = (Instant::now(), 60, all.len());
        let mut close = vec![];
        for i in 0..n {
            let scores = next.take().unwrap();
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.select_nth_unstable_by(1, |a, b| scores[*b].total_cmp(&scores[*a]));
            let gap = (scores[order[0]] - scores[order[1]]).abs();
            if gap < 0.5 {
                let word = |t: usize| String::from_utf8_lossy(tok.piece(t as u32)).into_owned();
                close.push((i, gap, word(order[0]), word(order[1])));
            }
            let token = pick.pick(scores, &[], None);
            m.guess = guess(&all, token);
            all.push(token);
            next = m
                .run(&gpu, &all[all.len() - 1..], all.len() - 1, true)
                .unwrap();
        }
        println!("reply {:.1} tokens/s", n as f32 / t.elapsed().as_secs_f32());
        let out: Vec<u8> = all[start..]
            .iter()
            .flat_map(|t| tok.piece(*t).to_vec())
            .collect();
        println!("{}", String::from_utf8_lossy(&out));
        println!("near ties: {close:?}");
    }

    /// How far the scores after reading a text in pieces are from those after
    /// reading it token by token, to compare two versions of the engine.
    #[test]
    #[ignore = "needs a model file"]
    fn strays() {
        let path = std::env::var("ENGINE_MODEL").unwrap();
        let g = gguf::Gguf::open(path.as_ref()).unwrap();
        let tok = tokenizer::Tokenizer::new(&g).unwrap();
        let mut gpu = gpu::Gpu::new("").unwrap();
        let mut m = model::Model::load(&mut gpu, g, 4096, 0, true).unwrap();
        let all = tok
            .encode(&std::env::var("ENGINE_PROMPT").unwrap())
            .unwrap();
        let (size, most) = (m.batch(), 400);
        let exact: Vec<Vec<f32>> = (0..most)
            .map(|i| m.run(&gpu, &all[i..=i], i, true).unwrap().unwrap())
            .collect();
        let top = |s: &[f32]| (0..s.len()).max_by(|a, b| s[*a].total_cmp(&s[*b])).unwrap();
        let (mut squares, mut worst, mut other, mut count) = (0f64, 0f64, 0, 0);
        for n in (2..=most).step_by(3) {
            m.clear_memory(&gpu);
            let mut last = None;
            for (i, c) in all[..n].chunks(size).enumerate() {
                last = m.run(&gpu, c, i * size, (i + 1) * size >= n).unwrap();
            }
            let (s, e) = (last.unwrap(), &exact[n - 1]);
            let sum: f64 = s.iter().zip(e).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let off = (sum / s.len() as f64).sqrt();
            squares += off * off;
            worst = worst.max(off);
            other += (top(&s) != top(e)) as usize;
            count += 1;
        }
        let mean = (squares / count as f64).sqrt();
        println!("strays {mean:.5}, worst {worst:.5}, other first choice {other} of {count}");
    }
    /// Shows what the card spends its time on while it reads a text.
    #[test]
    #[ignore = "needs a model file"]
    fn profile() {
        let path = std::env::var("ENGINE_MODEL").unwrap();
        let g = gguf::Gguf::open(path.as_ref()).unwrap();
        let mut gpu = gpu::Gpu::new("").unwrap();
        let mut m = model::Model::load(&mut gpu, g, 4096, 0, true).unwrap();
        let tokens: Vec<u32> = (0..m.batch() as u32).map(|i| 1000 + i * 37).collect();
        for pos in [0, 0, 1024] {
            let t = Instant::now();
            model::timing::start(&gpu);
            m.run(&gpu, &tokens, pos, false).unwrap();
            let wall = t.elapsed();
            let all = model::timing::stop(&gpu);
            let sum: f32 = all.iter().map(|(_, t, _)| t).sum();
            println!("at {pos}: {wall:?}, on the card {sum:.1} ms");
            for (name, t, n) in all.iter().take(18).filter(|_| pos > 0) {
                println!("{t:7.2} ms {n:4} times {name}");
            }
        }
    }

    /// Shows what one written token costs, on the card and next to it.
    #[test]
    #[ignore = "needs a model file"]
    fn times_a_token() {
        let path = std::env::var("ENGINE_MODEL").unwrap();
        let g = gguf::Gguf::open(path.as_ref()).unwrap();
        let mut gpu = gpu::Gpu::new("").unwrap();
        let mut m = model::Model::load(&mut gpu, g, 4096, 0, true).unwrap();
        let tokens: Vec<u32> = (0..64).map(|i| 1000 + i * 37).collect();
        m.run(&gpu, &tokens, 0, true).unwrap();
        let greedy = sampler::Settings {
            temperature: 0.0,
            ..Default::default()
        };
        let mut pick = sampler::Sampler::new(greedy, 0);
        let ms = |t: Instant| t.elapsed().as_secs_f32() * 1000.0;
        let mut spent = [0f32; 3];
        for i in 0..100 {
            let t = Instant::now();
            m.run(&gpu, &[2000 + i], 64 + i as usize, false).unwrap();
            gpu.wait().unwrap();
            spent[0] += ms(t) / 100.0;
            let t = Instant::now();
            let scores = m.run(&gpu, &[2000 + i], 64 + i as usize, true);
            spent[1] += ms(t) / 100.0;
            let t = Instant::now();
            pick.pick(scores.unwrap().unwrap(), &[], None);
            spent[2] += ms(t) / 100.0;
        }
        println!(
            "without scores {:.2} ms, with scores {:.2} ms, picking {:.2} ms",
            spent[0], spent[1], spent[2]
        );
        model::timing::start(&gpu);
        for i in 0..1 {
            m.run(&gpu, &[3000 + i], 300 + i as usize, true).unwrap();
        }
        let all = model::timing::stop(&gpu);
        let sum: f32 = all.iter().map(|(_, t, _)| t).sum();
        println!("steps on the card {sum:.2} ms");
        for (name, t, n) in all.iter().take(24) {
            println!("{:7.3} ms {:4} times {name}", t, n);
        }
    }

    /// Reading a text in chunks, or token by token, must lead to the same next
    /// token. Chunks round their input to 8 bits, so scores differ a little.
    #[test]
    #[ignore = "needs a model file"]
    fn agrees_with_itself() {
        let path = std::env::var("ENGINE_MODEL").unwrap();
        let g = gguf::Gguf::open(path.as_ref()).unwrap();
        let tok = tokenizer::Tokenizer::new(&g).unwrap();
        let mut gpu = gpu::Gpu::new("").unwrap();
        let mut m = model::Model::load(&mut gpu, g, 4096, 0, true).unwrap();
        let text = std::env::var("ENGINE_PROMPT").unwrap();
        let all = tok.encode(&text).unwrap();
        let top = |s: &[f32]| {
            let mut o: Vec<usize> = (0..s.len()).collect();
            o.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
            let w = |t: usize| String::from_utf8_lossy(tok.piece(t as u32)).into_owned();
            o[..3].iter().map(|&t| (w(t), s[t])).collect::<Vec<_>>()
        };
        let mut read = |upto: usize, size: usize| {
            let mut last = None;
            for (i, c) in all[..upto].chunks(size).enumerate() {
                last = m.run(&gpu, c, i * size, (i + 1) * size >= upto).unwrap();
            }
            last.unwrap()
        };
        let n = all.len();
        println!("{n} tokens");
        for size in [64, 64, 56, 8] {
            println!("chunks of {size}: {:?}", top(&read(n, size)));
        }
        let start = n.saturating_sub(70);
        read(start, 64);
        let mut worst = 0f32;
        for i in start..n {
            let one = m.run(&gpu, &all[i..=i], i, true).unwrap().unwrap();
            if i % 6 == 0 || i > n - 4 {
                // Same position read as part of a chunk, which rewrites the
                // same cache entries.
                let from = i / 64 * 64;
                let many = if from == i {
                    continue;
                } else {
                    m.run(&gpu, &all[from..=i], from, true).unwrap().unwrap()
                };
                let gap = one
                    .iter()
                    .zip(&many)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max);
                let (a, b) = (top(&one), top(&many));
                worst = worst.max((a[0].1 - b[0].1).abs());
                assert!(
                    a[0].0 == b[0].0 || a[0].1 - a[1].1 < 0.5,
                    "{i}: {a:?} {b:?}"
                );
                println!(
                    "{i}: gap {gap:.3} one {:?} many {:?}",
                    top(&one),
                    top(&many)
                );
            }
        }
        assert!(worst < 1.0, "{worst}");
    }

    #[test]
    #[ignore = "prints what is in a model file"]
    fn describe() {
        let g = gguf::Gguf::open(std::env::var("ENGINE_MODEL").unwrap().as_ref()).unwrap();
        let mut keys: Vec<_> = g.meta.iter().collect();
        keys.sort_by_key(|(k, _)| k.as_str());
        for (k, v) in keys {
            let text = format!("{v:?}");
            println!(
                "{k} = {}",
                text.chars()
                    .take(if k.ends_with("template") { 40000 } else { 300 })
                    .collect::<String>()
            );
        }
        let mut names: Vec<_> = g.tensors.iter().collect();
        names.sort_by_key(|(k, _)| k.as_str());
        for (k, t) in names {
            let early = ["blk.0.", "blk.5.", "blk.41."]
                .iter()
                .any(|b| k.starts_with(b));
            if early || (!k.starts_with("blk.") && !k.starts_with("v.") && !k.starts_with("a.")) {
                println!("{k} kind {} {:?}", t.kind, t.dims);
            }
        }
    }
}
