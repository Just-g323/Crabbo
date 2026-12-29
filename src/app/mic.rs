//! Listens to the microphone, from a click on "Talk" until the next one.

use crate::{pictures::Data, place};
use base64::prelude::*;
use cpal::{
    ErrorKind, FromSample, SampleFormat, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{
    f32::consts::PI,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// What models want, in samples per second.
const RATE: usize = 16_000;
/// A question is shorter than this. It ends by itself, in case it was forgotten.
pub const LONGEST: Duration = Duration::from_secs(120);

const NONE: &str = "No microphone was found. Plug one in, and try again.";
const FORBIDDEN: &str = "Windows doesn't let apps use the microphone. In Windows' settings, under Privacy, Microphone, turn on \"Allow desktop apps to access your microphone\".";
const GONE: &str = "The microphone stopped. Is it still plugged in?";
const SHORT: &str = "That was too short. Press Talk, speak, then press Send.";

fn silent(name: &str) -> String {
    format!(
        "No sound came from \"{name}\". Is it turned off? You can choose another microphone in Crabbo's Settings, under Talk."
    )
}

/// A microphone, or something else Windows can record from.
#[derive(Clone, Debug, PartialEq)]
pub struct Mic {
    pub id: String,
    pub name: String,
}

/// What Windows uses for calls. The usual one can be something else, such as "Stereo
/// Mix", which records what the PC plays.
#[cfg(windows)]
fn for_calls() -> Option<String> {
    use windows::Win32::{
        Media::Audio::{IMMDeviceEnumerator, MMDeviceEnumerator, eCapture, eCommunications},
        System::Com::{
            CLSCTX_ALL, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        },
    };
    unsafe {
        // The window has done this already, and then nothing changes.
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let all: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).ok()?;
        let device = all
            .GetDefaultAudioEndpoint(eCapture, eCommunications)
            .ok()?;
        let text = device.GetId().ok()?;
        let id = text.to_string().ok();
        CoTaskMemFree(Some(text.as_ptr() as _));
        id
    }
}

#[cfg(not(windows))]
fn for_calls() -> Option<String> {
    None
}

fn known(device: &cpal::Device) -> Option<Mic> {
    Some(Mic {
        id: device.id().ok()?.id().to_string(),
        name: device.description().ok()?.name().to_string(),
    })
}

/// Every one there is.
pub fn all() -> Vec<Mic> {
    let devices = cpal::default_host().input_devices();
    devices.map_or(vec![], |d| d.filter_map(|d| known(&d)).collect())
}

/// The one the user chose, if it is there. Otherwise the one for calls, and then the
/// usual one.
fn device(chosen: Option<String>) -> Option<cpal::Device> {
    let host = cpal::default_host();
    let find = |id: String| {
        let is = |d: &cpal::Device| d.id().is_ok_and(|d| d.id() == id);
        host.input_devices().ok()?.find(is)
    };
    let own = chosen.and_then(find);
    own.or_else(|| for_calls().and_then(find))
        .or_else(|| host.default_input_device())
}

/// The one that is used when the user chose none.
pub fn automatic() -> Option<Mic> {
    known(&device(None)?)
}

/// The one the user chose.
pub fn chosen() -> Option<String> {
    place::note("microphone").filter(|id| !id.is_empty())
}

#[derive(Default)]
struct Heard {
    samples: Vec<f32>,
    /// How loud it was just now, from 0 to 1.
    loud: f32,
    broken: bool,
}

pub struct Recording {
    /// It listens for as long as this is there.
    _stream: cpal::Stream,
    heard: Arc<Mutex<Heard>>,
    rate: usize,
    name: String,
    start: Instant,
}

fn why(e: cpal::Error) -> String {
    match e.kind() {
        ErrorKind::PermissionDenied => FORBIDDEN.into(),
        ErrorKind::DeviceNotAvailable => NONE.into(),
        ErrorKind::DeviceBusy => "Another program keeps the microphone to itself.".into(),
        _ => format!("The microphone can't be used: {e}"),
    }
}

fn listen<T: SizedSample>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    heard: &Arc<Mutex<Heard>>,
) -> Result<cpal::Stream, cpal::Error>
where
    f32: FromSample<T>,
{
    let (to, broken) = (heard.clone(), heard.clone());
    let channels = config.channels.max(1) as usize;
    let take = move |data: &[T], _: &cpal::InputCallbackInfo| {
        let mut heard = to.lock().unwrap();
        let all = data.chunks_exact(channels);
        let one = |s: &[T]| {
            let sum: f32 = s.iter().map(|s| f32::from_sample_(*s)).sum();
            sum / channels as f32
        };
        let from = heard.samples.len();
        heard.samples.extend(all.map(one));
        let new = heard.samples[from..].iter();
        let peak = new.fold(0f32, |m, s| m.max(s.abs()));
        heard.loud = peak.max(heard.loud * 0.8);
    };
    let fail = move |e: cpal::Error| {
        let passing = matches!(e.kind(), ErrorKind::Xrun | ErrorKind::RealtimeDenied);
        broken.lock().unwrap().broken |= !passing;
    };
    let stream = device.build_input_stream(config, take, fail, None)?;
    stream.play()?;
    Ok(stream)
}

impl Recording {
    pub fn start() -> Result<Self, String> {
        let device = device(chosen()).ok_or(NONE)?;
        let config = device.default_input_config().map_err(why)?;
        let (kind, rate) = (config.sample_format(), config.sample_rate() as usize);
        let (heard, config) = (Arc::default(), config.into());
        let stream = match kind {
            SampleFormat::F32 => listen::<f32>(&device, config, &heard),
            SampleFormat::I16 => listen::<i16>(&device, config, &heard),
            SampleFormat::I32 => listen::<i32>(&device, config, &heard),
            other => return Err(format!("This microphone's format ({other}) isn't known.")),
        };
        Ok(Self {
            _stream: stream.map_err(why)?,
            heard,
            rate,
            name: known(&device).map_or("the microphone".into(), |m| m.name),
            start: Instant::now(),
        })
    }

    /// The microphone it listens to.
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn took(&self) -> Duration {
        self.start.elapsed()
    }

    pub fn loud(&self) -> f32 {
        self.heard.lock().unwrap().loud
    }

    /// It can't go on: the time is up, or the microphone is gone.
    pub fn over(&self) -> bool {
        self.took() >= LONGEST || self.heard.lock().unwrap().broken
    }

    /// Stops listening, and gives what was said as a sound file.
    pub fn done(self) -> Result<Data, String> {
        let Self {
            _stream,
            heard,
            rate,
            name,
            ..
        } = self;
        drop(_stream);
        let heard = std::mem::take(&mut *heard.lock().unwrap());
        ready(&heard, rate, &name)
    }
}

fn ready(heard: &Heard, rate: usize, name: &str) -> Result<Data, String> {
    if heard.samples.len() < rate * 4 / 10 {
        return Err(if heard.broken { GONE } else { SHORT }.into());
    }
    // A microphone that is on always gives a little noise.
    if heard.samples.iter().all(|s| s.abs() < 1e-4) {
        return Err(silent(name));
    }
    let sound = wav(&resample(&heard.samples, rate, RATE), RATE);
    Ok(Data::of_sound("wav", &BASE64_STANDARD.encode(sound)))
}

/// Changes the number of samples per second, without what is too high for the new one.
fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let step = from as f64 / to as f64;
    let cut = (1.0 / step).min(1.0) as f32;
    let reach = (12.0 / cut).ceil() as isize;
    let count = (x.len() as f64 / step) as usize;
    let one = |i: usize| {
        let at = i as f64 * step;
        let middle = at.floor() as isize;
        let (mut sum, mut all) = (0.0, 0.0);
        for n in middle - reach..=middle + reach {
            let away = (n as f64 - at) as f32;
            let edge = away / (reach + 1) as f32;
            let wave = match PI * away * cut {
                a if a.abs() < 1e-5 => 1.0,
                a => a.sin() / a,
            };
            let weight = wave * (0.5 + 0.5 * (PI * edge).cos());
            all += weight;
            let sample = usize::try_from(n).ok().and_then(|n| x.get(n));
            sum += weight * sample.copied().unwrap_or(0.0);
        }
        sum / all
    };
    (0..count).map(one).collect()
}

fn wav(samples: &[f32], rate: usize) -> Vec<u8> {
    let size = samples.len() as u32 * 2;
    let rate = rate as u32;
    let mut out = b"RIFF".to_vec();
    out.extend((36 + size).to_le_bytes());
    out.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(b"\x02\0\x10\0data");
    out.extend(size.to_le_bytes());
    for s in samples {
        out.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, rate: usize, seconds: usize) -> Vec<f32> {
        let one = |i: usize| (2.0 * PI * hz * i as f32 / rate as f32).sin() * 0.5;
        (0..rate * seconds).map(one).collect()
    }

    #[test]
    fn changes_the_rate() {
        for rate in [44_100, 48_000, 8_000] {
            let (got, want) = (
                resample(&tone(440.0, rate, 1), rate, RATE),
                tone(440.0, RATE, 1),
            );
            assert!(got.len().abs_diff(RATE) <= 1, "{}", got.len());
            let middle = 500..RATE - 500;
            let worst = middle.map(|i| (got[i] - want[i]).abs()).fold(0.0, f32::max);
            assert!(worst < 0.01, "{rate}: {worst}");
        }
        // Too high to keep. It must not come back as another tone.
        let high = resample(&tone(11_000.0, 48_000, 1), 48_000, RATE);
        assert!(high[500..RATE - 500].iter().all(|s| s.abs() < 0.02));
    }

    #[test]
    fn makes_a_sound_file() {
        let heard = |samples| Heard {
            samples,
            ..Default::default()
        };
        let sound = ready(&heard(tone(440.0, 48_000, 1)), 48_000, "it").unwrap();
        let (kind, text) = sound.sound().unwrap();
        let file = BASE64_STANDARD.decode(text).unwrap();
        assert!(kind == "wav" && &file[..4] == b"RIFF" && &file[36..40] == b"data");
        assert_eq!(file.len(), 44 + RATE * 2);
        assert_eq!(
            ready(&heard(vec![0.1; 100]), 48_000, "it").unwrap_err(),
            SHORT.to_string()
        );
        assert_eq!(
            ready(&heard(vec![0.0; 48_000]), 48_000, "it").unwrap_err(),
            silent("it")
        );
    }

    /// Asks which microphone there is, without listening to it.
    #[test]
    #[ignore = "needs a microphone"]
    fn finds_the_microphone() {
        println!("all: {:#?}", all());
        println!(
            "Windows' usual one: {:?}",
            known(&cpal::default_host().default_input_device().unwrap())
        );
        println!("ours: {:?}", automatic());
        let ours = device(None).unwrap();
        println!("{:?}", ours.default_input_config().unwrap());
        // Each can be chosen, and one that is gone gives the automatic one.
        for m in all() {
            assert_eq!(known(&device(Some(m.id.clone())).unwrap()), Some(m));
        }
        assert_eq!(known(&device(Some("gone".into())).unwrap()), automatic());
    }
}
