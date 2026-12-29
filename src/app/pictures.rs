//! Pictures and sounds that go along with a message.

use base64::prelude::*;
use eframe::egui::{Color32, ColorImage, Context, TextureHandle, TextureOptions};
use image::{
    DynamicImage, GenericImageView, ImageDecoder, ImageFormat, ImageReader, RgbImage, RgbaImage,
    imageops::FilterType, metadata::Orientation,
};
use std::{cell::OnceCell, io::Cursor, path::Path, rc::Rc};

/// Models don't look closer than this, and chats stay small.
const LARGEST: u32 = 2048;
const SMALL_FILE: usize = 1_000_000;
/// How large they show in a chat, in points.
pub const SHOWN: f32 = 260.0;
pub const KINDS: [&str; 6] = ["png", "jpg", "jpeg", "webp", "gif", "bmp"];
pub const SOUNDS: [&str; 11] = [
    "wav", "mp3", "m4a", "aac", "flac", "ogg", "oga", "opus", "webm", "aif", "aiff",
];
/// Larger sounds would make chats slow to open, and requests too large.
const LARGEST_SOUND: usize = 30_000_000;

/// A picture or a sound as it is sent and saved.
#[derive(Debug, Clone, PartialEq)]
pub struct Data(pub String);

impl Data {
    /// The kind and the content, if it's a sound.
    pub fn sound(&self) -> Option<(&str, &str)> {
        self.0.strip_prefix("data:audio/")?.split_once(";base64,")
    }

    pub fn of_sound(kind: &str, content: &str) -> Self {
        Self(format!("data:audio/{kind};base64,{content}"))
    }
}

/// The same with what is on the screen, made when it is first shown.
pub struct Picture {
    pub data: Data,
    /// The model should look closely, as at the small letters on a screen.
    pub close: bool,
    view: OnceCell<Option<TextureHandle>>,
}

pub type Shared = Rc<Picture>;

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "a picture of {} letters", self.data.0.len())
    }
}

impl PartialEq for Picture {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

fn ending(path: &Path) -> String {
    let end = path.extension().unwrap_or_default();
    end.to_string_lossy().to_lowercase()
}

pub fn fits(path: &Path) -> bool {
    let end = ending(path);
    KINDS.iter().chain(&SOUNDS).any(|k| *k == end)
}

fn pack(kind: &str, bytes: &[u8]) -> Data {
    let text = BASE64_STANDARD.encode(bytes);
    Data(format!("data:image/{kind};base64,{text}"))
}

/// Makes a picture small enough to send, as a JPEG without see-through parts.
fn shrink(mut picture: DynamicImage) -> Result<Data, String> {
    let (w, h) = picture.dimensions();
    if w.max(h) > LARGEST {
        picture = picture.resize(LARGEST, LARGEST, FilterType::CatmullRom);
    }
    let flat = match picture.color().has_alpha() {
        false => picture.into_rgb8(),
        true => {
            let see: RgbaImage = picture.into_rgba8();
            RgbImage::from_fn(see.width(), see.height(), |x, y| {
                let [r, g, b, a] = see.get_pixel(x, y).0;
                let on_white = |c: u8| {
                    let (c, a) = (c as u32, a as u32);
                    ((c * a + 255 * (255 - a) + 127) / 255) as u8
                };
                image::Rgb([r, g, b].map(on_white))
            })
        }
    };
    let mut out = vec![];
    let mut jpeg = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
    jpeg.encode_image(&flat)
        .map_err(|_| "That picture can't be used.")?;
    Ok(pack("jpeg", &out))
}

/// Gets a picture file ready to send.
pub fn ready(bytes: &[u8]) -> Result<Data, String> {
    let odd = "That isn't a picture Crabbo can read. PNG, JPEG, WebP, GIF and BMP work.";
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format();
    let reader = reader.map_err(|_| odd)?;
    let format = reader.format();
    let mut decoder = reader.into_decoder().map_err(|_| odd)?;
    // Phones save photos lying on their side, with a note to turn them.
    let turn = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let (w, h) = decoder.dimensions();
    let mut picture = DynamicImage::from_decoder(decoder)
        .map_err(|_| "That picture is damaged or too large.".to_string())?;
    let small = w.max(h) <= LARGEST && bytes.len() <= SMALL_FILE;
    match format {
        // Text on a screenshot stays sharp this way.
        Some(ImageFormat::Png) if small && turn == Orientation::NoTransforms => {
            Ok(pack("png", bytes))
        }
        Some(ImageFormat::Jpeg) if small && turn == Orientation::NoTransforms => {
            Ok(pack("jpeg", bytes))
        }
        _ => {
            picture.apply_orientation(turn);
            shrink(picture)
        }
    }
}

/// Reads a picture or sound file from the disk.
pub fn open(path: &Path) -> Result<Data, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("The file can't be opened: {e}"))?;
    let end = ending(path);
    if !SOUNDS.contains(&end.as_str()) {
        return ready(&bytes);
    }
    if bytes.len() > LARGEST_SOUND {
        return Err("That sound is larger than 30 MB. An MP3 of it may be small enough.".into());
    }
    Ok(Data::of_sound(&end, &BASE64_STANDARD.encode(bytes)))
}

/// One that was copied, such as a screenshot.
pub fn pasted(picture: &ColorImage) -> Result<Data, String> {
    let [w, h] = picture.resolution().map(|n| n as u32);
    let dots = picture.pixels().iter();
    let dots: Vec<u8> = dots.flat_map(|p| p.to_srgba_unmultiplied()).collect();
    packed(RgbaImage::from_raw(w, h, dots).ok_or("That picture can't be used.")?)
}

pub fn packed(picture: RgbaImage) -> Result<Data, String> {
    let (w, h) = picture.dimensions();
    if w.max(h) <= LARGEST {
        let mut out = vec![];
        let png = picture.write_to(&mut Cursor::new(&mut out), ImageFormat::Png);
        if png.is_ok() && out.len() <= SMALL_FILE {
            return Ok(pack("png", &out));
        }
    }
    shrink(picture.into())
}

impl Picture {
    pub fn new(data: Data) -> Shared {
        Self::with(data, false)
    }

    pub fn with(data: Data, close: bool) -> Shared {
        Rc::new(Self {
            data,
            close,
            view: OnceCell::new(),
        })
    }

    /// What to draw, or nothing if it can't be read.
    pub fn view(&self, ctx: &Context) -> Option<&TextureHandle> {
        let make = || {
            let (_, text) = self.data.0.split_once(";base64,")?;
            let bytes = BASE64_STANDARD.decode(text).ok()?;
            let picture = image::load_from_memory(&bytes).ok()?;
            // Twice the size, for screens with small dots.
            let most = (SHOWN * 2.0) as u32;
            let picture = match picture.width().max(picture.height()) > most {
                true => picture.thumbnail(most, most),
                false => picture,
            };
            let picture = picture.into_rgba8();
            let size = [picture.width() as usize, picture.height() as usize];
            let dots = picture.pixels().map(|p| {
                let [r, g, b, a] = p.0;
                Color32::from_rgba_unmultiplied(r, g, b, a)
            });
            let shown = ColorImage::new(size, dots.collect());
            Some(ctx.load_texture("picture", shown, TextureOptions::LINEAR))
        };
        self.view.get_or_init(make).as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(w: u32, h: u32, format: ImageFormat) -> Vec<u8> {
        let mut out = vec![];
        let picture = DynamicImage::from(RgbImage::from_pixel(w, h, image::Rgb([200, 90, 30])));
        let mut place = Cursor::new(&mut out);
        picture.write_to(&mut place, format).unwrap();
        out
    }

    fn size(data: &Data) -> (u32, u32) {
        let bytes = data.0.split_once(";base64,").unwrap().1;
        let bytes = BASE64_STANDARD.decode(bytes).unwrap();
        image::load_from_memory(&bytes).unwrap().dimensions()
    }

    #[test]
    fn gets_sounds_ready() {
        let path = std::env::temp_dir().join(format!("crabbo-{}.MP3", std::process::id()));
        std::fs::write(&path, b"hi").unwrap();
        let sound = open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(fits(&path) && !fits(Path::new("a.txt")) && !fits(Path::new("mp3")));
        assert_eq!(sound.unwrap().sound(), Some(("mp3", "aGk=")));
    }

    #[test]
    fn gets_pictures_ready() {
        let png = file(40, 20, ImageFormat::Png);
        assert_eq!(ready(&png).unwrap(), pack("png", &png));
        let bmp = ready(&file(40, 20, ImageFormat::Bmp)).unwrap();
        assert!(bmp.0.starts_with("data:image/jpeg;") && size(&bmp) == (40, 20));
        let large = ready(&file(4096, 1024, ImageFormat::Png)).unwrap();
        assert_eq!(size(&large), (2048, 512));
        assert!(ready(b"hello").is_err() && ready(&png[..50]).is_err());
        let copied = ColorImage::filled([30, 10], Color32::RED);
        assert_eq!(size(&pasted(&copied).unwrap()), (30, 10));
    }

    #[test]
    fn turns_photos_upright() {
        let jpeg = file(40, 20, ImageFormat::Jpeg);
        // The note a phone adds: turn it by 90 degrees.
        let mut note = b"\xff\xe1\x00\x22Exif\0\0MM\0\x2a\0\0\0\x08\0\x01".to_vec();
        note.extend(b"\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0");
        let turned = [&jpeg[..2], &note, &jpeg[2..]].concat();
        assert_eq!(size(&ready(&turned).unwrap()), (20, 40));
    }
}
