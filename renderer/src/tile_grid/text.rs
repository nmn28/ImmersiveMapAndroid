// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The font the tile grid writes its texts with, as the grid reads it: the
//! bold label atlas's glyphs in the table the GPU draws them from, and the
//! layout of one line of text over it. A port of the web's
//! `tile-grid-atlas.ts`. A tile's text is one line, so it needs none of the
//! labels' layout, and it is laid out once for every text.

use map_frame::tile_grid::GLYPH_WORDS;
use text_layout::FontAtlas;

/// Floats a glyph of the table: its box about the pen in ems (left, bottom,
/// right, top), then its place in the atlas (left, bottom, right, top, v down).
pub const ATLAS_GLYPH_FLOATS: usize = 8;

/// The most glyphs a text may name: a glyph's index takes the high half of a word.
const INDEX_LIMIT: usize = 0x10000;

pub struct TileGridFont {
    /// The glyphs as the GPU reads them (`TileGridAtlasGlyph` in tile-grid.wgsl).
    table: Vec<f32>,
    /// The glyphs' code points, ascending: a glyph's place here is its index in the table.
    code_points: Vec<u32>,
    /// Each glyph's advance, in ems.
    advances: Vec<f32>,
    /// Whether each glyph has a picture in the atlas: a space only advances.
    drawn: Vec<bool>,
    /// The atlas's distance range, in texels.
    pub distance_range: f32,
    /// Atlas texels per em.
    pub em_texels: f32,
    em_size: f32,
}

/// A text laid out round its own middle, as the grid's frame takes it (`TileGrid::define_layout`).
#[derive(Debug, Clone, PartialEq)]
pub struct TextLayout {
    pub width_em: f32,
    pub height_em: f32,
    /// The glyphs, four words each: the glyph's index in the table in the
    /// high half of the first, then the pen from the text's middle in ems
    /// (x right, y up) as two floats, and a word the frame fills.
    pub records: Vec<u32>,
}

impl TileGridFont {
    pub fn new(atlas: &FontAtlas) -> TileGridFont {
        let code_points: Vec<u32> = atlas.code_points().collect();
        let mut table = vec![0.0f32; code_points.len() * ATLAS_GLYPH_FLOATS];
        let (mut advances, mut drawn) = (Vec::with_capacity(code_points.len()), Vec::with_capacity(code_points.len()));
        for (glyph, entry) in code_points.iter().filter_map(|&code_point| atlas.glyph(code_point)).zip(table.as_chunks_mut::<ATLAS_GLYPH_FLOATS>().0) {
            advances.push(glyph.advance);
            drawn.push(glyph.uv.is_some());
            entry[..4].copy_from_slice(&[glyph.plane_left, glyph.plane_bottom, glyph.plane_right, glyph.plane_top]);
            if let Some(uv) = glyph.uv {
                entry[4..].copy_from_slice(&uv);
            }
        }
        TileGridFont { table, code_points, advances, drawn, distance_range: atlas.info.distance_range as f32, em_texels: atlas.info.size as f32, em_size: atlas.metrics.em_size as f32 }
    }

    /// The bold atlas the engines ship, whose picture is the labels' text atlas.
    pub fn bundled() -> TileGridFont {
        TileGridFont::new(text_layout::bundled_source().atlas(map_style::style::LabelFontWeight::Bold))
    }

    /// The table as the GPU's buffer holds it.
    pub fn table_bytes(&self) -> Vec<u8> {
        self.table.iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    /// One line of text at one em to the unit, `None` for a text that draws
    /// nothing. A character the atlas lacks takes a quarter em and draws nothing.
    pub fn lay_out(&self, text: &str) -> Option<TextLayout> {
        let mut records: Vec<u32> = Vec::with_capacity(text.len() * GLYPH_WORDS);
        let mut x = 0.0f32;
        let (mut min, mut max) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for character in text.chars().filter(|&character| character != '\n') {
            let Ok(index) = self.code_points.binary_search(&u32::from(character)) else {
                x += self.em_size * 0.25;
                continue;
            };
            if self.drawn[index] && index < INDEX_LIMIT {
                let plane = &self.table[index * ATLAS_GLYPH_FLOATS..][..4];
                // The pen stays a float in its word until the text's middle is known.
                records.extend_from_slice(&[(index as u32) << 16, x.to_bits(), 0, 0]);
                min = [min[0].min(x + plane[0]), min[1].min(plane[1])];
                max = [max[0].max(x + plane[2]), max[1].max(plane[3])];
            }
            x += self.advances[index];
        }
        let (width_em, height_em) = (max[0] - min[0], max[1] - min[1]);
        // A size that is no number draws nothing either.
        if records.is_empty() || width_em.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || height_em.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let middle = [min[0] + width_em / 2.0, min[1] + height_em / 2.0];
        for record in records.as_chunks_mut::<GLYPH_WORDS>().0 {
            record[1] = (f32::from_bits(record[1]) - middle[0]).to_bits();
            // The line's baseline is at zero.
            record[2] = (-middle[1]).to_bits();
        }
        Some(TextLayout { width_em, height_em, records })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use text_layout::AtlasData;

    /// Three glyphs: a letter, a space that only advances, and a letter that hangs under the baseline.
    fn font() -> TileGridFont {
        let json = r#"{
            "atlas": {"type": "mtsdf", "distanceRange": 4, "distanceRangeMiddle": 0, "size": 32, "width": 100, "height": 200, "yOrigin": "bottom"},
            "metrics": {"emSize": 1, "lineHeight": 1.2, "ascender": 0.9, "descender": -0.3, "underlineY": -0.1, "underlineThickness": 0.05},
            "glyphs": [
                {"unicode": 65, "advance": 0.6, "planeBounds": {"left": 0.1, "bottom": 0.0, "right": 0.5, "top": 0.7}, "atlasBounds": {"left": 10, "bottom": 20, "right": 30, "top": 60}},
                {"unicode": 32, "advance": 0.25},
                {"unicode": 103, "advance": 0.5, "planeBounds": {"left": 0.0, "bottom": -0.2, "right": 0.4, "top": 0.5}, "atlasBounds": {"left": 40, "bottom": 100, "right": 60, "top": 150}}
            ],
            "kerning": []
        }"#;
        TileGridFont::new(&FontAtlas::new(AtlasData::from_json(json).expect("an atlas")))
    }

    fn floats(layout: &TextLayout, word: usize) -> Vec<f32> {
        layout.records.as_chunks::<GLYPH_WORDS>().0.iter().map(|record| f32::from_bits(record[word])).collect()
    }

    #[test]
    fn the_table_holds_each_glyphs_box_and_its_place_in_the_atlas_by_its_code_point() {
        let font = font();
        assert_eq!(font.code_points, [32, 65, 103]);
        assert_eq!(font.drawn, [false, true, true]);
        assert_eq!((font.distance_range, font.em_texels), (4.0, 32.0));
        // The atlas's y grows up from its bottom, the texture's v down from its top.
        assert_eq!(font.table[ATLAS_GLYPH_FLOATS..2 * ATLAS_GLYPH_FLOATS], [0.1, 0.0, 0.5, 0.7, 0.1, 0.9, 0.3, 0.7]);
        assert_eq!(font.table[..ATLAS_GLYPH_FLOATS], [0.0; ATLAS_GLYPH_FLOATS]);
        assert_eq!(font.table_bytes().len(), 3 * ATLAS_GLYPH_FLOATS * 4);
    }

    #[test]
    fn a_line_is_laid_out_round_its_middle() {
        let layout = font().lay_out("A g").expect("two glyphs");
        // The pens are at 0 and 0.85, the boxes run from 0.1 to 1.25 and from -0.2 to 0.7.
        assert!((layout.width_em - 1.15).abs() < 1e-6 && (layout.height_em - 0.9).abs() < 1e-6, "{layout:?}");
        assert_eq!(layout.records.as_chunks::<GLYPH_WORDS>().0.iter().map(|record| record[0]).collect::<Vec<_>>(), [1 << 16, 2 << 16]);
        let (x, y) = (floats(&layout, 1), floats(&layout, 2));
        assert!((x[0] + 0.675).abs() < 1e-6 && (x[1] - 0.175).abs() < 1e-6, "{x:?}");
        assert!(y.iter().all(|y| (y + 0.25).abs() < 1e-6), "{y:?}");
        assert!(layout.records.as_chunks::<GLYPH_WORDS>().0.iter().all(|record| record[3] == 0));
    }

    #[test]
    fn a_character_the_atlas_lacks_takes_a_quarter_em_and_a_line_break_none() {
        let font = font();
        let plain = floats(&font.lay_out("AA").expect("two glyphs"), 1);
        let apart = floats(&font.lay_out("A\u{1F600}\nA").expect("two glyphs"), 1);
        assert!(((apart[1] - apart[0]) - (plain[1] - plain[0]) - 0.25).abs() < 1e-6, "{plain:?} {apart:?}");
    }

    #[test]
    fn a_text_that_draws_nothing_has_no_layout() {
        let font = font();
        assert_eq!(font.lay_out(""), None);
        assert_eq!(font.lay_out("   "), None);
        assert_eq!(font.lay_out("\u{1F600}"), None);
    }

    #[test]
    fn the_shipped_atlas_writes_a_tiles_numbers() {
        let font = TileGridFont::bundled();
        let layout = font.lay_out("14/9904/5122").expect("digits and slashes");
        assert_eq!(layout.records.len(), 12 * GLYPH_WORDS);
        assert!(layout.width_em > layout.height_em && layout.height_em > 0.5 && layout.height_em < 1.5, "{layout:?}");
        assert!(font.distance_range > 0.0 && font.em_texels > 0.0);
    }
}
