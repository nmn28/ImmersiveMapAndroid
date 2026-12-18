// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The trees of the flat map's woods and parks (the web's
//! `TreeSubsystem`, `TreeModelStore` and `treeInstanceRanges`, the Swift
//! `TreeRenderSubsystem` and `TreeDrawer`): the engine's tree model
//! (`map_assets::TREE_MODEL`, as the host ships it), instanced over each
//! tile's trees (the arena's tree instances, placed by the parser), opaque
//! into the world pass after the buildings. The trees draw from the tiles
//! the buildings draw from (the building coverage plan, `buildings::plan`),
//! from the camera zoom the settings name (`TreeSettings::minimum_zoom`),
//! and rise out of the ground as the buildings do. Below
//! `TreeSettings::full_density_zoom` a tile draws a prefix of each
//! quarter's trees, which are sorted by priority, so the trees thin evenly
//! and a far zoom's trees are among a near zoom's.
//!
//! The soft shadow discs under the crowns are drawn only while the shadow
//! gate is open (`tree_shadow_pipeline`).

use std::sync::Arc;

use ash::vk;
use map_style::style::TreePalette;
use map_style::support::RgbCurve;

use super::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Buffer, Device, GroupLayout, Pipeline, PipelineDescription, VulkanError};

/// The arena's 16-byte tree instance (`tile_parse::trees::TreeInstance`).
pub const TREE_INSTANCE_STRIDE: u64 = 16;
/// One tree tile's uniform slot: the dynamic offsets' alignment.
pub const TREE_TILE_SLOT_BYTES: u64 = 256;
/// The tree tile's uniform (trees.wgsl `TreeTile`): a matrix and the height scale.
pub const TREE_TILE_BYTES: u64 = 80;

/// The share of the model's height its crown's centre stands at, and of
/// its radius the crown spans: what a tree's shadow disc is sized by. The
/// model's crown fills the upper two thirds of its height, over a trunk a
/// third of it.
pub const CROWN_CENTRE_HEIGHT_SHARE: f32 = 0.62;
pub const CROWN_RADIUS_SHARE: f32 = 0.9;

/// One level of detail of the model: its vertices and indices in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeModelLevel {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub index_offset: u32,
    pub index_count: u32,
}

/// The tree model's tables (the Swift `TreeModelContents`, whose comment is
/// the format's reference): the file is drawn from as it is, one buffer.
///
/// The file is little-endian. A 24-byte header: the magic `IMTR`, the
/// format version (1), the count of levels of detail, the model's height
/// and its radius about the trunk in metres (two floats), and a reserved
/// word. Then one 16-byte entry per level, the near level first: the byte
/// offset and count of its vertices, the byte offset and count of its
/// indices, every offset from the file's start and 256-byte aligned. A
/// vertex is 20 bytes: the position in metres, z up, the trunk's foot at
/// the origin (three floats), the unit normal as three signed bytes and a
/// padding byte, and four bytes of shading (how far up its part the point
/// lies, whether it is on the trunk, two reserved). The indices are
/// 16-bit, wound counter-clockwise seen from outside.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeModelContents {
    /// The levels of detail, the near one first.
    pub levels: Vec<TreeModelLevel>,
    pub height_metres: f32,
    pub radius_metres: f32,
}

impl TreeModelContents {
    pub const MAGIC: [u8; 4] = *b"IMTR";
    pub const FORMAT_VERSION: u32 = 1;
    pub const HEADER_BYTES: usize = 24;
    pub const LEVEL_ENTRY_BYTES: usize = 16;
    pub const VERTEX_STRIDE: u64 = 20;
    pub const INDEX_STRIDE: usize = 2;
    pub const BLOCK_ALIGNMENT: u32 = 256;

    /// Reads the tables of a model file and checks that every level's
    /// geometry lies within the file and every index names a vertex.
    pub fn read(bytes: &[u8]) -> Result<TreeModelContents, String> {
        let u32_at = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let f32_at = |at: usize| f32::from_bits(u32_at(at));
        if bytes.len() < Self::HEADER_BYTES {
            return Err("the file is shorter than its header".to_owned());
        }
        if bytes[..4] != Self::MAGIC {
            return Err("the file does not start with the magic".to_owned());
        }
        let version = u32_at(4);
        if version != Self::FORMAT_VERSION {
            return Err(format!("the file is of format version {version}, the engine reads {}", Self::FORMAT_VERSION));
        }
        let level_count = u32_at(8) as usize;
        if !(1..=8).contains(&level_count) {
            return Err(format!("the file holds {level_count} levels of detail"));
        }
        let height_metres = f32_at(12);
        let radius_metres = f32_at(16);
        if !(height_metres > 0.0 && height_metres.is_finite() && radius_metres >= 0.0 && radius_metres.is_finite()) {
            return Err("the model's size is not a positive number".to_owned());
        }
        if bytes.len() < Self::HEADER_BYTES + level_count * Self::LEVEL_ENTRY_BYTES {
            return Err("the file is shorter than its level table".to_owned());
        }
        let mut levels = Vec::with_capacity(level_count);
        for index in 0..level_count {
            let entry = Self::HEADER_BYTES + index * Self::LEVEL_ENTRY_BYTES;
            let level = TreeModelLevel { vertex_offset: u32_at(entry), vertex_count: u32_at(entry + 4), index_offset: u32_at(entry + 8), index_count: u32_at(entry + 12) };
            let end = |offset: u32, count: u32, stride: u64| u64::from(offset) + u64::from(count) * stride;
            let fits = level.vertex_count > 0
                && level.vertex_count <= 65_536
                && level.index_count > 0
                && level.index_count.is_multiple_of(3)
                && level.vertex_offset.is_multiple_of(Self::BLOCK_ALIGNMENT)
                && level.index_offset.is_multiple_of(Self::BLOCK_ALIGNMENT)
                && end(level.vertex_offset, level.vertex_count, Self::VERTEX_STRIDE) <= bytes.len() as u64
                && end(level.index_offset, level.index_count, Self::INDEX_STRIDE as u64) <= bytes.len() as u64;
            if !fits {
                return Err(format!("level {index} lies outside the file"));
            }
            let indices = &bytes[level.index_offset as usize..][..level.index_count as usize * Self::INDEX_STRIDE];
            if let Some(vertex) = indices.as_chunks::<2>().0.iter().map(|pair| u32::from(u16::from_le_bytes(*pair))).find(|&vertex| vertex >= level.vertex_count) {
                return Err(format!("level {index} names vertex {vertex} of {}", level.vertex_count));
            }
            levels.push(level);
        }
        Ok(TreeModelContents { levels, height_metres, radius_metres })
    }

    /// The level drawn at `level` (0 the near one), the farthest the file has past its count.
    pub fn level(&self, level: usize) -> TreeModelLevel {
        self.levels[level.min(self.levels.len() - 1)]
    }
}

/// Which of a tile's trees draw this frame (the web's `treeInstanceRanges`):
/// the first `share` of each quarter run of `starts` that `quarters` draws,
/// a quarter at a time and never joined (each is thinned on its own), at
/// least one tree of a run that has any. Without quarter starts the tile's
/// trees are one run, drawn only by a whole tile. `count` is the tile's
/// trees. The ranges are half-open.
pub fn instance_ranges(count: u32, starts: &[u32], quarters: u8, share: f32) -> Vec<(u32, u32)> {
    use super::buildings::{QUARTER_COUNT, QUARTERS_ALL};
    let mut runs = Vec::new();
    if starts.len() == QUARTER_COUNT + 1 {
        for quarter in 0..QUARTER_COUNT {
            if quarters & (1 << quarter) != 0 {
                runs.push((starts[quarter], starts[quarter + 1].min(count)));
            }
        }
    } else if quarters == QUARTERS_ALL {
        runs.push((0, count));
    }
    runs.into_iter()
        .filter(|(start, end)| end > start)
        .map(|(start, end)| {
            let length = end - start;
            let drawn = ((length as f32 * share).ceil() as u32).clamp(1, length);
            (start, start + drawn)
        })
        .collect()
}

/// Filters a tile's raw 16-byte `TreeInstance` records (`x_f32, y_f32, height_f32, packed_u32`
/// in tile coordinates `0..4096`, X east, Y north), suppressing any tree whose normalized Web
/// Mercator position falls inside any overlapping `ArchiveModelFootprint`. Preserves quarter
/// boundaries and per-quarter priority ordering.
///
/// Returns `None` when zero trees are suppressed (fast path: draw directly from the tile arena).
pub fn filter_tree_instances_against_footprints(
    tile_z: i32,
    tile_x: i32,
    tile_y: i32,
    instance_bytes: &[u8],
    count: u32,
    quarter_starts: &[u32],
    footprints: &[super::hidden_buildings::ArchiveModelFootprint],
) -> Option<(Vec<u8>, u32, Vec<u32>)> {
    if footprints.is_empty() || count == 0 || !(0..=24).contains(&tile_z) || tile_x < 0 || tile_y < 0 {
        return None;
    }
    let stride = TREE_INSTANCE_STRIDE as usize;
    let total = (count as usize).min(instance_bytes.len() / stride);
    if total == 0 {
        return None;
    }
    let tiles_per_axis = f64::from(1u32 << (tile_z as u32));
    let tile_min_x = f64::from(tile_x) / tiles_per_axis;
    let tile_max_x = f64::from(tile_x + 1) / tiles_per_axis;
    let tile_min_y = f64::from(tile_y) / tiles_per_axis;
    let tile_max_y = f64::from(tile_y + 1) / tiles_per_axis;
    let overlapping: Vec<&super::hidden_buildings::ArchiveModelFootprint> = footprints.iter().filter(|fp| fp.overlaps_mercator_rect(tile_min_x, tile_min_y, tile_max_x, tile_max_y)).collect();
    if overlapping.is_empty() {
        return None;
    }

    let is_suppressed = |idx: usize| -> bool {
        let base = idx * stride;
        let tx = f32::from_le_bytes(instance_bytes[base..base + 4].try_into().expect("4 bytes"));
        let ty = f32::from_le_bytes(instance_bytes[base + 4..base + 8].try_into().expect("4 bytes"));
        let nx = (f64::from(tile_x) + f64::from(tx) / 4096.0) / tiles_per_axis;
        let ny = (f64::from(tile_y) + 1.0 - f64::from(ty) / 4096.0) / tiles_per_axis;
        overlapping.iter().any(|fp| fp.contains_mercator_xy(nx, ny))
    };

    // Fast check: if no tree in this tile is suppressed, avoid allocating a filtered buffer.
    if !(0..total).any(is_suppressed) {
        return None;
    }

    let by_quarters = quarter_starts.len() == super::buildings::QUARTER_COUNT + 1;
    let mut out_bytes = Vec::with_capacity(total * stride);
    let mut kept_count = 0u32;
    let mut out_quarters = if by_quarters { Vec::with_capacity(quarter_starts.len()) } else { Vec::new() };

    if by_quarters {
        out_quarters.push(0);
        for q in 0..super::buildings::QUARTER_COUNT {
            let start = (quarter_starts[q] as usize).min(total);
            let end = (quarter_starts[q + 1] as usize).min(total);
            for idx in start..end {
                if !is_suppressed(idx) {
                    let base = idx * stride;
                    out_bytes.extend_from_slice(&instance_bytes[base..base + stride]);
                    kept_count += 1;
                }
            }
            out_quarters.push(kept_count);
        }
    } else {
        for idx in 0..total {
            if !is_suppressed(idx) {
                let base = idx * stride;
                out_bytes.extend_from_slice(&instance_bytes[base..base + stride]);
                kept_count += 1;
            }
        }
    }

    Some((out_bytes, kept_count, out_quarters))
}

/// The trees' frame uniform (standing-frame.wgsl `TreeFrame`, five `vec4f`):
/// the light normalized, the crown's colour and shade, the trunk's colour,
/// and the crown's radius and centre height in the model's metres.
pub fn tree_frame_bytes(light: [f32; 3], palette: &TreePalette, zoom: f64, contents: &TreeModelContents) -> [u8; super::buildings::TREE_FRAME_BYTES as usize] {
    let length = (light[0] * light[0] + light[1] * light[1] + light[2] * light[2]).sqrt();
    let length = if length > 0.0 { length } else { 1.0 };
    let rgb = |color: &RgbCurve| {
        let [r, g, b] = color.value(zoom);
        [r, g, b, 1.0]
    };
    let values: [[f32; 4]; 5] = [
        [light[0] / length, light[1] / length, light[2] / length, 0.0],
        rgb(&palette.crown_color),
        rgb(&palette.crown_shade_color),
        rgb(&palette.trunk_color),
        [contents.radius_metres * CROWN_RADIUS_SHARE, contents.height_metres * CROWN_CENTRE_HEIGHT_SHARE, 0.0, 0.0],
    ];
    let mut bytes = [0u8; super::buildings::TREE_FRAME_BYTES as usize];
    for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values.as_flattened()) {
        *out = value.to_le_bytes();
    }
    bytes
}

/// The tree tile's uniform (`TreeTile`): the tile's matrix, scaled to its
/// size and moved to its origin, and the height scale, the rise over the
/// model's height (a tree's height is in tile units, the model's in metres).
pub fn tree_tile_bytes(origin: [f64; 2], size: f64, rise: f64, model_height_metres: f32) -> [u8; TREE_TILE_BYTES as usize] {
    let scale = (size / 4096.0) as f32;
    let values: [f32; 20] = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, origin[0] as f32, origin[1] as f32, 0.0, 1.0, rise as f32 / model_height_metres, 0.0, 0.0, 0.0];
    let mut bytes = [0u8; TREE_TILE_BYTES as usize];
    for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *out = value.to_le_bytes();
    }
    bytes
}

/// The model on the GPU: the whole file in one buffer, the levels drawn by their offsets.
pub struct TreeModelMesh {
    pub contents: TreeModelContents,
    pub buffer: Buffer,
}

impl TreeModelMesh {
    pub fn new(device: &Arc<Device>, bytes: &[u8]) -> Result<TreeModelMesh, String> {
        let contents = TreeModelContents::read(bytes)?;
        let buffer = Buffer::with_contents(device, "tree model", vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER, bytes).map_err(|error| error.to_string())?;
        Ok(TreeModelMesh { contents, buffer })
    }
}

/// The trees' pipeline (`StandingPipelines`, the trees' half), over the
/// standing frame the buildings read (`standing_frame`) and the tile's own
/// uniform (`tile`).
pub fn tree_pipeline(device: &Arc<Device>, pass: &FramePass, standing_frame: &GroupLayout, tile: &GroupLayout) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("trees", &map_shaders::module("tile/shaders/trees.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: "trees",
            shader: &shader,
            constants: &[],
            vertex: "treeVertex",
            fragment: "treeFragment",
            groups: &[standing_frame, tile],
            buffers: &[
                VertexBuffer { stride: TreeModelContents::VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0), (1, vk::Format::R8G8B8A8_SNORM, 12), (2, vk::Format::R8G8B8A8_UNORM, 16)] },
                VertexBuffer { stride: TREE_INSTANCE_STRIDE as u32, is_per_instance: true, attributes: &[(3, vk::Format::R32G32_SFLOAT, 0), (4, vk::Format::R32_SFLOAT, 8), (5, vk::Format::R32_UINT, 12)] },
            ],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The model's triangles are wound counter-clockwise seen from outside.
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        },
    )
}

/// The trees' shadows: a soft disc on the ground under each crown, drawn
/// over the roads and multiplied into them with the shadows' darkening
/// and tint (`treeShadowVertex`). A tree is no caster of the light's
/// windows: its disc is two triangles of its instance.
pub fn tree_shadow_pipeline(device: &Arc<Device>, pass: &FramePass, standing_frame: &GroupLayout, tile: &GroupLayout) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("trees", &map_shaders::module("tile/shaders/trees.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: "tree shadows",
            shader: &shader,
            constants: &[],
            vertex: "treeShadowVertex",
            fragment: "treeShadowFragment",
            groups: &[standing_frame, tile],
            buffers: &[VertexBuffer { stride: TREE_INSTANCE_STRIDE as u32, is_per_instance: true, attributes: &[(3, vk::Format::R32G32_SFLOAT, 0), (4, vk::Format::R32_SFLOAT, 8)] }],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            // On the ground, under what stands on it.
            depth: DepthTest { compare: vk::CompareOp::LESS, writes: false, bias: 0 },
            stencil: None,
            color: Color::Blended(Blend::MULTIPLIED),
            subpass: Subpass::World,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles::buildings::QUARTERS_ALL;

    #[test]
    fn the_shipped_model_reads() {
        let contents = TreeModelContents::read(map_assets::TREE_MODEL.bytes).expect("the shipped tree model");
        assert!(contents.levels.len() >= 2, "a near and a far level");
        assert!(contents.height_metres > 1.0 && contents.radius_metres > 0.5);
        // The far level is lighter than the near one, and past the last level the last is drawn.
        assert!(contents.levels[1].index_count < contents.levels[0].index_count);
        assert_eq!(contents.level(99), *contents.levels.last().unwrap());
    }

    fn model(levels: &[TreeModelLevel], len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        bytes[..4].copy_from_slice(b"IMTR");
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&(levels.len() as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&10.0f32.to_le_bytes());
        bytes[16..20].copy_from_slice(&3.0f32.to_le_bytes());
        for (index, level) in levels.iter().enumerate() {
            let at = 24 + index * 16;
            for (i, value) in [level.vertex_offset, level.vertex_count, level.index_offset, level.index_count].into_iter().enumerate() {
                bytes[at + i * 4..at + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn a_malformed_model_says_why() {
        let level = TreeModelLevel { vertex_offset: 256, vertex_count: 3, index_offset: 512, index_count: 3 };
        let good = model(&[level], 1024);
        assert!(TreeModelContents::read(&good).is_ok());
        assert!(TreeModelContents::read(&good[..10]).unwrap_err().contains("header"));
        let mut wrong = good.clone();
        wrong[0] = b'X';
        assert!(TreeModelContents::read(&wrong).unwrap_err().contains("magic"));
        let mut version = good.clone();
        version[4] = 2;
        assert!(TreeModelContents::read(&version).unwrap_err().contains("version 2"));
        // Geometry past the end, an offset off the block, an index past the vertices.
        assert!(TreeModelContents::read(&model(&[TreeModelLevel { index_offset: 1024, ..level }], 1024)).unwrap_err().contains("outside"));
        assert!(TreeModelContents::read(&model(&[TreeModelLevel { vertex_offset: 260, ..level }], 1024)).unwrap_err().contains("outside"));
        let mut index = good;
        index[514] = 7;
        assert!(TreeModelContents::read(&index).unwrap_err().contains("names vertex 7 of 3"));
    }

    #[test]
    fn the_ranges_thin_each_quarter_on_its_own() {
        let starts = [0, 10, 20, 20, 40];
        assert_eq!(instance_ranges(40, &starts, QUARTERS_ALL, 1.0), vec![(0, 10), (10, 20), (20, 40)]);
        // Half of each quarter, never joined; an empty quarter draws nothing.
        assert_eq!(instance_ranges(40, &starts, QUARTERS_ALL, 0.5), vec![(0, 5), (10, 15), (20, 30)]);
        // At least one tree of a quarter that has any.
        assert_eq!(instance_ranges(40, &starts, 0b0001, 0.001), vec![(0, 1)]);
        assert_eq!(instance_ranges(40, &starts, 0b1010, 1.0), vec![(10, 20), (20, 40)]);
        // A tile kept whole draws whole or nothing.
        assert_eq!(instance_ranges(7, &[], QUARTERS_ALL, 1.0), vec![(0, 7)]);
        assert!(instance_ranges(7, &[], 0b0111, 1.0).is_empty());
        assert!(instance_ranges(0, &[], QUARTERS_ALL, 1.0).is_empty());
    }

    #[test]
    fn the_shader_reads_the_uniforms_as_laid_out_here() {
        let source = map_shaders::module("tile/shaders/trees.wgsl").expect("the trees' shader");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let size = |name: &str| module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some(name)).map(|(_, ty)| ty.inner.size(module.to_ctx()) as u64);
        assert_eq!(size("TreeTile"), Some(TREE_TILE_BYTES));
        assert_eq!(size("TreeFrame"), Some(super::super::buildings::TREE_FRAME_BYTES));
    }

    #[test]
    fn the_frame_uniform_normalizes_the_light_and_sizes_the_crown() {
        let contents = TreeModelContents { levels: vec![], height_metres: 10.0, radius_metres: 2.0 };
        let palette = crate::settings::day().style.theme.tree_palette();
        let bytes = tree_frame_bytes([0.0, 0.0, 2.0], &palette, 15.0, &contents);
        let float = |index: usize| f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        assert_eq!([float(0), float(1), float(2)], [0.0, 0.0, 1.0]);
        assert_eq!(float(4), palette.crown_color.value(15.0)[0]);
        assert!((float(16) - 1.8).abs() < 1e-6 && (float(17) - 6.2).abs() < 1e-6);
    }
}
