// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A prepared tile on the GPU, a port of the web's `store/tile-gpu.ts`: the
//! arena the core wrote (every GPU-bound array of the tile in one blob, in
//! the canonical slot order, each span 256-byte aligned) in one buffer, and
//! the views the drawers read: the ground, the road buckets and the bridge
//! overlay, each with its style tables bound as storage, and the extruded
//! buildings with theirs.
//!
//! The thread that parsed the tile makes it (`TileMaker`): the phone's one
//! memory is written from there, and the thread that draws the frames is
//! handed a tile it can draw.

use std::sync::Arc;

use ash::vk;
use tile_parse::unification::{ARENA_SPAN_ALIGNMENT, ArenaSpan, GroundStyleRun, RUN_FLATTENED, TileArenaMeta};

use crate::labels::tile_labels::{LabelRuns, TileLabels};
use crate::vulkan::{Buffer, Device, Group, GroupLayout, Resource, VulkanError};

/// The road structures and roles in the arena's order (the web's
/// `roadStructureDrawOrder` and `roadPassRoleDrawOrder`).
pub const ROAD_STRUCTURES: usize = 4;
pub const ROAD_ROLES: usize = 5;
/// The geometry layers: the ground, the road buckets, the bridge overlay.
const GEOMETRY_LAYERS: usize = 1 + ROAD_STRUCTURES * ROAD_ROLES + 1;
const SPANS_PER_LAYER: usize = 5;
/// Byte strides of the style tables (`ArenaStride`).
const POLYGON_STYLE_BYTES: usize = map_style::style::TilePolygonStyle::BYTES;
const ZOOM_FADE_BYTES: usize = 8;
const LINE_STYLE_BYTES: usize = map_style::style::TileLineStyle::BYTES;

/// What the road pass reads of a road style before drawing (`RoadStyleInfo`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoadStyleInfo {
    pub is_alpha_opaque: bool,
    pub zoom_fade: [f32; 2],
    pub ramp_start_alpha: f32,
    pub ramp_start_zoom: f32,
    pub ramp_end_zoom: f32,
    pub is_dashed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoadLayerPass {
    Hidden,
    Opaque,
    Blended,
}

/// The fade's progress at the camera zoom, as the shader computes it (`styleFadeProgress`).
pub fn style_fade_progress(zoom_fade: [f32; 2], camera_zoom: f32) -> f32 {
    let span = zoom_fade[1] - zoom_fade[0];
    if span == 0.0 {
        return if camera_zoom >= zoom_fade[1] { 1.0 } else { 0.0 };
    }
    ((camera_zoom - zoom_fade[0]) / span).clamp(0.0, 1.0)
}

/// A road layer's pass this frame: opaque writes its rank unblended, anything else blends.
pub fn road_layer_pass(styles: &[RoadStyleInfo], camera_zoom: f32) -> RoadLayerPass {
    if styles.is_empty() {
        return RoadLayerPass::Blended;
    }
    if styles.iter().all(|style| style_fade_progress(style.zoom_fade, camera_zoom) <= 0.0) {
        return RoadLayerPass::Hidden;
    }
    let opaque = styles.iter().all(|style| {
        let ramp_one = style.ramp_start_alpha >= 1.0 || style.ramp_end_zoom <= style.ramp_start_zoom || camera_zoom >= style.ramp_end_zoom;
        style.is_alpha_opaque && !style.is_dashed && ramp_one && style_fade_progress(style.zoom_fade, camera_zoom) >= 1.0
    });
    if opaque { RoadLayerPass::Opaque } else { RoadLayerPass::Blended }
}

/// One geometry layer's view of the arena.
pub struct GpuGeometryLayer {
    /// Bytes into the arena.
    pub vertex_offset: u64,
    pub index_offset: u64,
    pub index_count: u32,
    pub index_type: vk::IndexType,
    /// The three style tables, `None` for an empty layer.
    pub styles: Option<Group>,
    /// The ground's runs, by style and class in paint order.
    pub runs: Vec<GroundStyleRun>,
    pub is_flattened: bool,
    pub road_styles: Vec<RoadStyleInfo>,
    /// The road buckets only: the index the one-pixel edge lines start at.
    pub edge_line_index_start: Option<u32>,
}

impl GpuGeometryLayer {
    pub fn base_vertex(&self) -> i32 {
        (self.vertex_offset / 16) as i32
    }

    pub fn first_index(&self) -> u32 {
        let width = if self.index_type == vk::IndexType::UINT16 { 2 } else { 4 };
        (self.index_offset / width) as u32
    }
}

/// The tile's extruded buildings (`ExtrudedGeometry`): their vertices,
/// indices and styles in the arena.
pub struct ExtrudedGeometry {
    /// Bytes into the arena: the vertices are bound from here, the first vertex 0.
    pub vertex_offset: u64,
    pub vertex_byte_count: u64,
    /// The first index, in elements of `index_type`, and the count.
    pub first_index: u32,
    pub index_count: u32,
    pub index_type: vk::IndexType,
    /// The styles, one `vec4f` colour each, bound as storage.
    pub styles: Group,
    /// Where each quarter's indices start, the last the count: empty for a tile kept whole.
    pub quarter_index_starts: Vec<u32>,
    /// Each building's anchor by its ordinal, the middle of its footprint in
    /// the tile's render units (y up, 0 to 4096): where the relief lifts it from.
    pub anchors: Vec<[f32; 2]>,
    /// Each building's indices (`TileBuildingRange`): its feature id, its
    /// first index from `first_index` and its count, sorted by id then
    /// start. What a model standing in for it leaves out (`hidden_buildings`).
    pub building_ranges: Vec<(u64, u32, u32)>,
}

impl ExtrudedGeometry {
    /// Whether the tile keeps its buildings by quarters, as a tile coarser than the tileset's deepest zoom does.
    pub fn by_quarters(&self) -> bool {
        self.quarter_index_starts.len() == crate::tiles::buildings::QUARTER_COUNT + 1
    }
}

/// The tile's trees (`TreeInstances`): their instances in the arena, in
/// quarters sorted by priority.
pub struct TreeGeometry {
    /// Bytes into the arena of the first tree.
    pub byte_offset: u64,
    pub count: u32,
    /// Where each quarter's trees start, the last the count: empty for a tile kept whole.
    pub quarter_starts: Vec<u32>,
}

pub struct GpuTile {
    pub buffer: Buffer,
    pub byte_length: u64,
    pub ground: GpuGeometryLayer,
    /// The road buckets in the arena's order: structure by structure, role by role.
    pub roads: Vec<GpuGeometryLayer>,
    pub bridge_overlay: GpuGeometryLayer,
    /// `None` for a tile without buildings, or whose spans are not whole extruded vertices (an arena of another format).
    pub extruded: Option<ExtrudedGeometry>,
    /// `None` for a tile without trees.
    pub trees: Option<TreeGeometry>,
    /// The tile's labels: their records, run styles and runs in the arena.
    pub labels: Arc<TileLabels>,
}

impl GpuTile {
    /// A road bucket by its structure and role, in the arena's orders.
    pub fn road(&self, structure: usize, role: usize) -> &GpuGeometryLayer {
        &self.roads[structure * ROAD_ROLES + role]
    }
}

fn u32_at(arena: &[u8], at: usize) -> u32 {
    arena.get(at..at + 4).map_or(0, |bytes| u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

fn f32_at(arena: &[u8], at: usize) -> f32 {
    arena.get(at..at + 4).map_or(0.0, |bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

/// A road layer's style tables, read out of the arena before upload.
fn read_road_styles(arena: &[u8], styles: &ArenaSpan, fades: &ArenaSpan, lines: &ArenaSpan) -> Vec<RoadStyleInfo> {
    let count = styles.element_count;
    if count == 0 || fades.element_count != count || lines.element_count != count {
        return Vec::new();
    }
    (0..count)
        .map(|i| {
            let fade = fades.byte_offset + i * ZOOM_FADE_BYTES;
            let line = lines.byte_offset + i * LINE_STYLE_BYTES;
            RoadStyleInfo {
                // TilePolygonStyle: the palette index at 0, the flags at 4.
                is_alpha_opaque: u32_at(arena, styles.byte_offset + i * POLYGON_STYLE_BYTES + 4) & map_style::style::TilePolygonStyle::OPAQUE_FLAG != 0,
                zoom_fade: [f32_at(arena, fade), f32_at(arena, fade + 4)],
                // LineStyle: dashLengthPoints at 4, rampStartZoom at 36, rampEndZoom at 40, rampStartAlpha at 44.
                is_dashed: f32_at(arena, line + 4) > 0.0,
                ramp_start_zoom: f32_at(arena, line + 36),
                ramp_end_zoom: f32_at(arena, line + 40),
                ramp_start_alpha: f32_at(arena, line + 44),
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaMismatch(pub String);

/// Where a prepared tile's label vertices lie in its arena.
pub fn label_runs(meta: &TileArenaMeta) -> Result<LabelRuns, String> {
    // The label slots follow the geometry layers, the buildings' three spans and the trees'.
    LabelRuns::read(&meta.spans, GEOMETRY_LAYERS * SPANS_PER_LAYER + 4, &meta.text_run_counts, &meta.labels.text)
}

impl From<VulkanError> for ArenaMismatch {
    fn from(error: VulkanError) -> ArenaMismatch {
        ArenaMismatch(error.to_string())
    }
}

/// What makes the prepared tiles the GPU's: the device and what the tiles'
/// groups hold. The loader's threads have one.
#[derive(Clone)]
pub struct TileMaker {
    pub device: Arc<Device>,
    /// A layer's style tables (`TileLayouts::styles`).
    pub styles: GroupLayout,
    /// The buildings' (`BuildingLayouts::styles`).
    pub extruded_styles: GroupLayout,
}

impl TileMaker {
    /// Writes a prepared tile where the GPU reads it and makes its layers'
    /// views. Fails when the spans do not fit the arena, or there is no
    /// memory for it: the tile is then taken as unreadable.
    pub fn make(&self, arena: &[u8], meta: TileArenaMeta) -> Result<GpuTile, ArenaMismatch> {
        if meta.spans.len() < GEOMETRY_LAYERS * SPANS_PER_LAYER {
            return Err(ArenaMismatch(format!("{} spans, fewer than the geometry layers' {}", meta.spans.len(), GEOMETRY_LAYERS * SPANS_PER_LAYER)));
        }
        for span in &meta.spans {
            if span.byte_offset % ARENA_SPAN_ALIGNMENT != 0 || span.byte_offset + span.byte_count > arena.len() {
                return Err(ArenaMismatch("a span lies outside the arena".to_owned()));
            }
        }
        let label_runs = label_runs(&meta).map_err(ArenaMismatch)?;
        let usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        let buffer = Buffer::with_contents(&self.device, "tile arena", usage, arena)?;
        let mut road_index = 0;
        let mut layers: Vec<GpuGeometryLayer> = (0..GEOMETRY_LAYERS)
            .map(|layer| {
                let [vertices, indices, styles, fades, lines] = std::array::from_fn(|i| meta.spans[layer * SPANS_PER_LAYER + i]);
                let is_ground = layer == 0;
                let is_road = layer > 0 && layer < GEOMETRY_LAYERS - 1;
                let empty = indices.element_count == 0 || styles.byte_count == 0;
                let table = |span: &ArenaSpan, minimum: usize| Resource::Span { buffer: &buffer, offset: span.byte_offset as u64, size: span.byte_count.max(minimum) as u64 };
                let tables = [table(&styles, POLYGON_STYLE_BYTES), table(&fades, ZOOM_FADE_BYTES), table(&lines, LINE_STYLE_BYTES)];
                let group = if empty { None } else { Some(Group::new(&self.styles, "tile styles", &tables)?) };
                let edge_line_index_start = is_road.then(|| meta.road_edge_line_index_starts.get(road_index).map(|&start| start as u32)).flatten();
                if is_road {
                    road_index += 1;
                }
                Ok(GpuGeometryLayer {
                    vertex_offset: vertices.byte_offset as u64,
                    index_offset: indices.byte_offset as u64,
                    index_count: indices.element_count as u32,
                    index_type: if indices.index_width == Some(2) { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 },
                    styles: group,
                    runs: if is_ground { meta.ground_style_runs.clone() } else { Vec::new() },
                    is_flattened: is_ground && meta.ground_style_runs.iter().any(|run| run.flags & RUN_FLATTENED != 0),
                    road_styles: if is_road { read_road_styles(arena, &styles, &fades, &lines) } else { Vec::new() },
                    edge_line_index_start,
                })
            })
            .collect::<Result<_, VulkanError>>()?;
        let bridge_overlay = layers.pop().expect("the bridge overlay");
        let roads = layers.split_off(1);
        let ground = layers.pop().expect("the ground");
        // The buildings' three spans follow the geometry layers.
        let [vertices, indices, styles] = std::array::from_fn(|i| meta.spans[GEOMETRY_LAYERS * SPANS_PER_LAYER + i]);
        let width = if indices.index_width == Some(2) { 2 } else { 4 };
        let has_buildings = indices.element_count > 0 && styles.byte_count >= POLYGON_STYLE_BYTES && vertices.byte_count as u64 == vertices.element_count as u64 * crate::tiles::buildings::EXTRUDED_VERTEX_STRIDE && indices.byte_offset % width == 0;
        let extruded = if has_buildings {
            Some(ExtrudedGeometry {
                vertex_offset: vertices.byte_offset as u64,
                vertex_byte_count: vertices.byte_count as u64,
                first_index: (indices.byte_offset / width) as u32,
                index_count: indices.element_count as u32,
                index_type: if width == 2 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 },
                styles: Group::new(&self.extruded_styles, "extruded styles", &[Resource::Span { buffer: &buffer, offset: styles.byte_offset as u64, size: styles.byte_count as u64 }])?,
                quarter_index_starts: meta.building_quarter_index_starts.clone(),
                anchors: meta.building_anchors.clone(),
                // The ids come as decimal strings, which a JS number could not hold.
                building_ranges: meta.building_ranges.iter().filter_map(|(id, start, count)| Some((id.parse().ok()?, *start, *count))).collect(),
            })
        } else {
            None
        };
        // The trees' span follows the buildings'.
        let trees = meta.spans[GEOMETRY_LAYERS * SPANS_PER_LAYER + 3];
        let trees = (trees.element_count > 0 && trees.byte_count as u64 == trees.element_count as u64 * crate::tiles::trees::TREE_INSTANCE_STRIDE).then(|| TreeGeometry {
            byte_offset: trees.byte_offset as u64,
            count: trees.element_count as u32,
            quarter_starts: meta.tree_quarter_starts.clone(),
        });
        let labels = TileLabels::new(buffer.clone(), meta.labels, label_runs);
        Ok(GpuTile { byte_length: buffer.size(), buffer, ground, roads, bridge_overlay, extruded, trees, labels })
    }
}
