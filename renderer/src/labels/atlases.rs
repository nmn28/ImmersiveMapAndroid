// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The images the labels are drawn from, as textures (the web's
//! `labels/drawers/label-gpu.ts`, the Swift `TextRenderer` atlases and
//! `PoiSpriteAtlas`): the bold and the thin text atlas, and the POI
//! sprites. The host hands over their files (`map_assets::TEXT_ATLAS`,
//! `THIN_TEXT_ATLAS`, `POI_SPRITES`), lossless WebP decoded with no
//! premultiplication and no colour conversion: every channel of a distance
//! field is data. One mip level and a linear sampler, as on the web.

use std::io::Cursor;
use std::sync::Arc;

use ash::vk;

use super::system_glyphs::SystemGlyphAtlas;
use crate::vulkan::{Device, Image, Sampler};

/// The files of the label images, as a host ships them.
#[derive(Clone, PartialEq)]
pub struct LabelImages {
    /// The bold text atlas, `map_assets::TEXT_ATLAS`. `None` for a host
    /// that draws the text with the system's fonts and ships no baked
    /// glyphs: a style file that asks for the baked ones then has no labels.
    pub text_atlas: Option<Arc<[u8]>>,
    /// The thin text atlas, `map_assets::THIN_TEXT_ATLAS`, as the bold one.
    pub thin_text_atlas: Option<Arc<[u8]>>,
    /// The POI sprites, `map_assets::POI_SPRITES`.
    pub poi_sprites: Arc<[u8]>,
}

/// The files by their sizes: their bytes are not for a log.
impl std::fmt::Debug for LabelImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabelImages")
            .field("text_atlas", &self.text_atlas.as_ref().map(|bytes| format!("{} bytes", bytes.len())))
            .field("thin_text_atlas", &self.thin_text_atlas.as_ref().map(|bytes| format!("{} bytes", bytes.len())))
            .field("poi_sprites", &format!("{} bytes", self.poi_sprites.len()))
            .finish()
    }
}

/// An image's pixels, RGBA with straight alpha, the top row first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Decodes a WebP file into RGBA as it is stored: an image without alpha
/// takes an opaque one.
pub fn decode_webp(bytes: &[u8]) -> Result<RgbaImage, String> {
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(|error| error.to_string())?;
    let (width, height) = decoder.dimensions();
    let length = decoder.output_buffer_size().ok_or("too large")?;
    let mut pixels = vec![0u8; length];
    decoder.read_image(&mut pixels).map_err(|error| error.to_string())?;
    if !decoder.has_alpha() {
        pixels = pixels.as_chunks::<3>().0.iter().flat_map(|rgb| [rgb[0], rgb[1], rgb[2], u8::MAX]).collect();
    }
    Ok(RgbaImage { width, height, pixels })
}

/// What the text pipelines need to know of the field the text atlases keep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphField {
    /// Atlas texels per em, bold then thin.
    pub em_texels: [f64; 2],
    /// The width of the distance field's range, in atlas texels.
    pub distance_range: f64,
    /// 4 for the baked atlases' fields, 1 for the system's glyphs'.
    pub channels: u32,
}

impl GlyphField {
    /// The field of the layout's source.
    pub fn of(layout: &text_layout::TextLayout, channels: u32) -> GlyphField {
        use map_style::style::LabelFontWeight;
        let geometry = layout.source().atlas_geometry(LabelFontWeight::Bold);
        GlyphField { em_texels: [LabelFontWeight::Bold, LabelFontWeight::Thin].map(|weight| layout.atlas_em_texels(weight)), distance_range: f64::from(geometry.distance_range), channels }
    }

    /// The text shaders' override constants (`label-text.wgsl`).
    pub fn label_constants(&self) -> [(&'static str, f64); 2] {
        [("kLabelDistanceRange", self.distance_range), ("kLabelFieldChannels", f64::from(self.channels))]
    }

    /// The same for the names painted on the map (`surface-label.wgsl`).
    pub fn surface_constants(&self) -> [(&'static str, f64); 2] {
        [("kSurfaceLabelDistanceRange", self.distance_range), ("kSurfaceLabelFieldChannels", f64::from(self.channels))]
    }
}

/// The label images on the GPU: handles, whose clones are the same images.
#[derive(Clone)]
pub struct LabelAtlases {
    /// The bold text's atlas: the baked one, or the system's glyphs', which both weights share.
    pub text: Image,
    pub thin_text: Image,
    pub poi_sprites: Image,
    pub sampler: Sampler,
    pub field: GlyphField,
}

impl LabelAtlases {
    /// Decodes the images, each on its own thread (about 50 ms an atlas on
    /// a desktop, all before the first frame), and uploads them; an image
    /// that does not decode fails them all. With the system's glyphs
    /// (`system`) the text is drawn from their atlas, and the baked text
    /// atlases are neither decoded nor uploaded.
    pub fn new(device: &Arc<Device>, images: &LabelImages, system: Option<&SystemGlyphAtlas>) -> Result<LabelAtlases, String> {
        let mut named = vec![("label POI sprites", &images.poi_sprites)];
        if system.is_none() {
            let text = images.text_atlas.as_ref().ok_or("the style file asks for the baked glyphs, and the host ships no text atlas")?;
            let thin = images.thin_text_atlas.as_ref().ok_or("the style file asks for the baked glyphs, and the host ships no thin text atlas")?;
            named.extend([("label text atlas", text), ("label thin text atlas", thin)]);
        }
        let mut decoded: Vec<Result<RgbaImage, String>> = std::thread::scope(|scope| {
            let threads: Vec<_> = named.iter().map(|(name, bytes)| scope.spawn(move || decode_webp(bytes).map_err(|why| format!("{name}: {why}")))).collect();
            threads.into_iter().map(|thread| thread.join().unwrap_or_else(|_| Err("the decoder panicked".to_owned()))).collect::<Vec<_>>()
        })
        .into_iter()
        .rev()
        .collect();
        let poi_sprites = decoded.pop().ok_or("the POI sprites")?;
        let upload = |name: &str, image: RgbaImage| Image::sampled(device, name, vk::Format::R8G8B8A8_UNORM, image.width, image.height, Some(&image.pixels)).map_err(|error| error.to_string());
        let poi_sprites = upload(named[0].0, poi_sprites?)?;
        let (text, thin_text, field) = match system {
            Some(system) => (system.image().clone(), system.image().clone(), GlyphField::of(&system.layout(), 1)),
            None => {
                let text = upload(named[1].0, decoded.pop().ok_or("the text atlas")??)?;
                let thin_text = upload(named[2].0, decoded.pop().ok_or("the thin text atlas")??)?;
                (text, thin_text, GlyphField::of(&text_layout::bundled(), 4))
            }
        };
        Ok(LabelAtlases {
            text,
            thin_text,
            poi_sprites,
            sampler: Sampler::linear(device).map_err(|error| error.to_string())?,
            field,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_atlases_decode_to_their_sizes_with_every_channel_kept() {
        for (bytes, side) in [(map_assets::TEXT_ATLAS.bytes, 2048), (map_assets::THIN_TEXT_ATLAS.bytes, 2048), (map_assets::POI_SPRITES.bytes, 640)] {
            let image = decode_webp(bytes).expect("a WebP image");
            assert_eq!((image.width, image.height, image.pixels.len()), (side, side, (side * side * 4) as usize));
        }
        // A distance field keeps colour under a clear alpha: a decoder that
        // premultiplied would zero it. The bold atlas has such texels.
        let atlas = decode_webp(map_assets::TEXT_ATLAS.bytes).expect("the bold atlas");
        assert!(atlas.pixels.as_chunks::<4>().0.iter().any(|texel| texel[3] == 0 && texel[..3].iter().any(|&channel| channel > 0)));
    }

    #[test]
    fn junk_is_no_image() {
        assert!(decode_webp(b"not an image").is_err());
    }
}
