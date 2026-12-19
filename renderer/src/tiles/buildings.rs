// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What the flat map's buildings are drawn with: the tiles' quarters in
//! view, the rise (`ExtrusionRise`), the pipeline (the web's
//! `StandingPipelines`, the buildings' half), and what the buildings tell
//! the frame (`FrameRoofs`, `StandingBuildings`). The tiles they come in are
//! `building_tiles`, and which of them draw is the core's
//! `map_frame::buildings::coverage`.
//!
//! The buildings are opaque geometry drawn straight into the world pass
//! before the ground, which then fails its depth test under them. They
//! raise the stencil's surface mask bit where they land, so nothing lying
//! on the ground paints over them. They draw from zoom 13 on, on the flat
//! map only, and stand from a camera zoom on
//! (`ExtrusionSettings::buildings_minimum_zoom`). Each tile's grow out of the
//! ground from the frame they first stand in, and a tile taking over from
//! the tiles that stood there keeps their height. Short of that zoom, in
//! tiles coarser than the ones that rise, and in a tile whose style raises
//! none, they lie flat on the ground and cast nothing.
//!
//! On the ground relief each building stands level at the terrain's height
//! under its anchor (`BuildingReliefLifts`), by the pipelines' relief
//! variants, which the relief makes (`relief: true`).

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use ash::vk;
use map_frame::buildings::roofs::BuildingRoofCoverage;
use map_frame::planner::Slot;

use crate::versioned_tiles::share_ground;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest, StencilTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Device, GroupLayout, Pipeline, PipelineDescription, VulkanError};

/// The deepest zoom of the tileset until the archive's header says: the
/// map's tiles service (the web's `provisionalMaximumZoomLevel`).
pub const PROVISIONAL_DEEPEST_ZOOM: i32 = 15;

/// The 12-byte extruded vertex (`ExtrudedVertexIn`).
pub const EXTRUDED_VERTEX_STRIDE: u64 = 12;

/// The four quarters of a tile, the squares of its children: 0 north-west,
/// 1 north-east, 2 south-west, 3 south-east (x east, y south).
pub const QUARTER_COUNT: usize = 4;
/// Every quarter: the mask a whole tile draws with.
pub const QUARTERS_ALL: u8 = 0b1111;

/// The runs of `starts` (five quarter starts, the last the count) that
/// `mask` draws, consecutive quarters joined. Empty `starts` is a tile kept
/// whole, `whole` its range.
pub fn quarter_runs(starts: &[u32], whole: (u32, u32), mask: u8) -> Vec<(u32, u32)> {
    if starts.len() != QUARTER_COUNT + 1 {
        return if mask == QUARTERS_ALL { vec![whole] } else { Vec::new() };
    }
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for quarter in 0..QUARTER_COUNT {
        if mask & (1 << quarter) == 0 {
            continue;
        }
        let (start, end) = (starts[quarter], starts[quarter + 1]);
        if end <= start {
            continue;
        }
        match runs.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// The height no building or tree reaches, in the flat world's units: 2 km
/// at the equator, more than any tower at any latitude the map draws.
pub fn standing_ceiling(render_map_size: f64) -> f64 {
    render_map_size * 2000.0 / 40_075_016.686
}

/// Whether a box may show: false only when its eight corners lie past one
/// plane of the clip volume. `m` is column-major.
fn box_in_view(m: &[f64; 16], x0: f64, y0: f64, side: f64, [floor, ceiling]: [f64; 2]) -> bool {
    let (mut left, mut right, mut below, mut above, mut behind) = (0, 0, 0, 0, 0);
    for corner in 0..8 {
        let x = x0 + f64::from(corner & 1) * side;
        let y = y0 + f64::from((corner >> 1) & 1) * side;
        let z = if corner >> 2 == 0 { floor } else { ceiling };
        let cx = m[0] * x + m[4] * y + m[8] * z + m[12];
        let cy = m[1] * x + m[5] * y + m[9] * z + m[13];
        let cw = m[3] * x + m[7] * y + m[11] * z + m[15];
        left += i32::from(cx < -cw);
        right += i32::from(cx > cw);
        below += i32::from(cy < -cw);
        above += i32::from(cy > cw);
        behind += i32::from(cw <= 0.0);
    }
    left < 8 && right < 8 && below < 8 && above < 8 && behind < 8
}

/// The quarters of `mask` in view (`visibleQuarters`): the tile is the
/// square from (`origin_x`, `origin_y`) of side `size`, y up (north at the
/// top), standing from the lower of `heights` up to the higher: from the
/// plane up to the tallest building's height, or on the relief from its
/// lowest lift to its highest lift and that height. A tile kept whole draws
/// all its quarters or none.
pub fn visible_quarters(projection_view: &[f64; 16], origin_x: f64, origin_y: f64, size: f64, heights: [f64; 2], mask: u8, by_quarters: bool) -> u8 {
    if !by_quarters {
        return if box_in_view(projection_view, origin_x, origin_y, size, heights) { mask } else { 0 };
    }
    let half = size / 2.0;
    let mut visible = 0;
    for quarter in 0..QUARTER_COUNT {
        if mask & (1 << quarter) == 0 {
            continue;
        }
        let x = origin_x + (quarter & 1) as f64 * half;
        let y = origin_y + if quarter >> 1 == 0 { half } else { 0.0 };
        if box_in_view(projection_view, x, y, half, heights) {
            visible |= 1 << quarter;
        }
    }
    visible & QUARTERS_ALL
}

/// Whether two squares share ground: one holds the other, in the same world
/// copy (the rise's hand-over).
pub fn squares_overlap(a: &Slot, b: &Slot) -> bool {
    a.wrap == b.wrap && share_ground(a.tile, b.tile)
}

/// How far the parts of a layer of standing things have risen out of the
/// ground (`ExtrusionRise`): 0 not drawn, 1 at full height. A part rises
/// over `seconds` from the frame it is first drawn in, and is forgotten once
/// a frame leaves it out. The first frame stands its parts up at once, and a
/// part taking the place of parts the last frame drew goes on from the
/// furthest risen of them.
#[derive(Debug, Default)]
pub struct ExtrusionRise<K: Eq + Hash + Clone> {
    start_times: HashMap<K, f64>,
    last_time: Option<f64>,
    seconds: f64,
    animating: bool,
}

impl<K: Eq + Hash + Clone> ExtrusionRise<K> {
    pub fn new() -> ExtrusionRise<K> {
        ExtrusionRise { start_times: HashMap::new(), last_time: None, seconds: 0.0, animating: false }
    }

    /// Whether a part is still rising and the frames have to keep coming.
    pub fn is_animating(&self) -> bool {
        self.animating
    }

    /// Starts the parts first drawn in this frame and forgets the ones it
    /// leaves out. `keys` are the parts the frame draws, `overlaps` names
    /// the last frame's parts a new part takes the place of.
    pub fn advance(&mut self, keys: &[K], time: f64, seconds: f64, overlaps: impl Fn(&K, &K) -> bool) {
        self.advance_over(keys, time, seconds, overlaps, |_| None);
    }

    /// `advance` over things of another layer: `standing_since` says since
    /// when something has stood where a new part comes in, and the part
    /// goes on from there if that is further risen.
    pub fn advance_over(&mut self, keys: &[K], time: f64, seconds: f64, overlaps: impl Fn(&K, &K) -> bool, standing_since: impl Fn(&K) -> Option<f64>) {
        let is_first_frame = self.last_time.is_none();
        self.last_time = Some(time);
        self.seconds = seconds;
        let mut drawn: HashMap<K, f64> = HashMap::new();
        for key in keys {
            if drawn.contains_key(key) {
                continue;
            }
            let start = match self.start_times.get(key) {
                Some(&start) => start,
                None if is_first_frame => f64::NEG_INFINITY,
                None => self.start_times.iter().filter(|(previous, _)| overlaps(key, previous)).map(|(_, &start)| start).chain(standing_since(key)).fold(time, f64::min),
            };
            drawn.insert(key.clone(), start);
        }
        self.start_times = drawn;
        self.animating = seconds > 0.0 && self.start_times.values().any(|&start| time - start < seconds);
    }

    /// When a part began to rise, `None` for one the frame does not draw.
    pub fn start_time(&self, key: &K) -> Option<f64> {
        self.start_times.get(key).copied()
    }

    /// 0 to 1, linear in time; 0 for a part the frame does not draw.
    pub fn progress(&self, key: &K, time: f64) -> f64 {
        let Some(&start) = self.start_times.get(key) else { return 0.0 };
        if self.seconds <= 0.0 {
            return 1.0;
        }
        ((time - start) / self.seconds).clamp(0.0, 1.0)
    }

    /// The progress eased out: quick from the ground, settling at the top.
    pub fn height_scale(&self, key: &K, time: f64) -> f64 {
        if !self.start_times.contains_key(key) {
            return 0.0;
        }
        let remaining = 1.0 - self.progress(key, time);
        1.0 - remaining * remaining * remaining
    }
}

/// What the buildings' groups hold (`StandingPipelines`, the world half).
#[derive(Clone)]
pub struct BuildingLayouts {
    /// The standing frame (standing-frame.wgsl), which the trees read too.
    pub standing_frame: GroupLayout,
    /// A tile's building styles.
    pub styles: GroupLayout,
    /// The relief's lifts (group 3): bound empty off the relief.
    pub lifts: GroupLayout,
}

impl BuildingLayouts {
    pub fn new(device: &Arc<Device>) -> Result<BuildingLayouts, VulkanError> {
        use Binding::{Image, Nothing, Sampler, Storage, Uniform};
        Ok(BuildingLayouts {
            // The camera, the buildings' fog, the shadows and their map with
            // its sampler, the trees' frame, an unread place, the palette.
            standing_frame: GroupLayout::new(device, "standing frame", &[Uniform, Uniform, Uniform, Image, Sampler, Uniform, Nothing, Storage])?,
            styles: GroupLayout::new(device, "extruded styles", &[Storage])?,
            lifts: GroupLayout::new(device, "building lifts", &[Storage, Uniform])?,
        })
    }
}

pub const BUILDING_LIFT_UNIFORM_BYTES: u64 = 16;
/// The trees' frame uniform (`TreeFrame`): the light.
pub const TREE_FRAME_BYTES: u64 = 16;

/// The extruded vertex: the position fetched as four sint16 (the fourth
/// unused), the normal as snorm8, the style index and the building's
/// ordinal in its tile.
const EXTRUDED_VERTEX: VertexBuffer<'static> = VertexBuffer {
    stride: EXTRUDED_VERTEX_STRIDE as u32,
    is_per_instance: false,
    attributes: &[(0, vk::Format::R16G16B16A16_SINT, 0), (1, vk::Format::R8G8_SNORM, 6), (2, vk::Format::R8_SNORM, 8), (3, vk::Format::R8_UINT, 9), (4, vk::Format::R16_UINT, 10)],
};

/// What stands on the ground: the scene depth, written, and the surface bit
/// raised where it lands, so nothing lying on the ground paints over it.
pub(crate) const STANDING_DEPTH: DepthTest = DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: true, bias: 0 };
pub(crate) const STANDING_STENCIL: StencilTest = StencilTest { compare: vk::CompareOp::ALWAYS, pass: vk::StencilOp::REPLACE, read_mask: 0, write_mask: super::pipelines::stencil::SURFACE_MASK_BIT };

/// The override constants of the buildings' variant, lifted onto the relief with `relief`.
fn extruded_constants(relief: bool) -> [(&'static str, f64); 1] {
    [("kExtrudedRelief", if relief { 1.0 } else { 0.0 })]
}

/// The buildings' pipeline, over the tiles' draw records (`draws`), each
/// building lifted by its lift (group 3) with `relief`.
pub fn building_pipeline(device: &Arc<Device>, pass: &FramePass, layouts: &BuildingLayouts, draws: &GroupLayout, relief: bool) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("tile extruded", &map_shaders::module("tile/shaders/tile-extruded.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: if relief { "tile extruded relief" } else { "tile extruded" },
            shader: &shader,
            constants: &extruded_constants(relief),
            vertex: "tileExtrudedVertex",
            fragment: "tileExtrudedFragment",
            groups: &[&layouts.standing_frame, draws, &layouts.styles, &layouts.lifts],
            buffers: &[EXTRUDED_VERTEX],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The walls and the lids are wound clockwise (the parser forces the exterior ring so).
            cull: Cull::CounterClockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        },
    )
}

/// The buildings into a window of the light: their depths alone, both
/// faces, by the light's matrix in each draw record (`tileExtrudedShadowVertex`).
/// It reads the draw records and the lifts, and nothing of the frame.
pub fn caster_pipeline(device: &Arc<Device>, pass: &FramePass, layouts: &BuildingLayouts, draws: &GroupLayout, relief: bool) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("tile extruded", &map_shaders::module("tile/shaders/tile-extruded.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    let nothing = GroupLayout::new(device, "nothing", &[])?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: if relief { "tile extruded relief casters" } else { "tile extruded casters" },
            shader: &shader,
            constants: &extruded_constants(relief),
            vertex: "tileExtrudedShadowVertex",
            fragment: "",
            groups: &[&nothing, draws, &nothing, &layouts.lifts],
            buffers: &[VertexBuffer { stride: EXTRUDED_VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R16G16B16A16_SINT, 0), (4, vk::Format::R16_UINT, 10)] }],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            depth: STANDING_DEPTH,
            stencil: None,
            color: Color::Kept,
            subpass: Subpass::World,
        },
    )
}

/// The height scale of a tile lying flat: kept off zero, since the roofs'
/// normals come out of the scaled matrix.
pub const FLAT_HEIGHT_SCALE: f64 = 0.001;

/// The roofs of the buildings the frame draws, as far as they have risen:
/// what a label on a roof stands at, and where no tree stands.
#[derive(Debug, Default)]
pub struct FrameRoofs {
    pub coverage: BuildingRoofCoverage,
    /// Moves when `coverage` would answer otherwise: the labels on the roofs are placed again then.
    pub signature: u64,
}

/// The frame's roofs, written by the tiles as they place the buildings and read by the labels after them.
pub type SharedRoofs = Arc<Mutex<Arc<FrameRoofs>>>;

/// A building tile standing over its ground, and since when it has risen out of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StandingBuildings {
    pub square: Slot,
    pub since: f64,
}

/// Where buildings stand, written by the tiles and read by the model tiles:
/// a model coming up over them takes their height. The model tiles update
/// before the tiles, so what they read is the last frame's.
pub type SharedStanding = Arc<Mutex<Vec<StandingBuildings>>>;

#[cfg(test)]
mod tests {
    use map_frame::planner::T;

    use super::*;

    fn square(z: i32, x: i32, y: i32) -> Slot {
        Slot { tile: T { z, x, y }, wrap: 0 }
    }

    #[test]
    fn quarter_runs_join_consecutive_quarters() {
        let starts = [0, 10, 20, 30, 40];
        assert_eq!(quarter_runs(&starts, (0, 40), QUARTERS_ALL), vec![(0, 40)]);
        assert_eq!(quarter_runs(&starts, (0, 40), 0b1011), vec![(0, 20), (30, 40)]);
        assert_eq!(quarter_runs(&[0, 10, 10, 30, 40], (0, 40), 0b0110), vec![(10, 30)]);
        // A tile kept whole draws whole or nothing.
        assert_eq!(quarter_runs(&[], (5, 50), QUARTERS_ALL), vec![(5, 50)]);
        assert!(quarter_runs(&[], (5, 50), 0b0111).is_empty());
    }

    #[test]
    fn the_quarters_out_of_view_draw_nothing() {
        // An orthographic camera over the square from (0, 0) to (1, 1): x and y as they are.
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        // A tile from (0.5, -2.5) of side 2: only its north-west quarter (0.5..1.5, -1.5..-0.5) reaches into the view.
        assert_eq!(visible_quarters(&identity, 0.5, -2.5, 2.0, [0.0, 0.1], QUARTERS_ALL, true), 0b0001);
        assert_eq!(visible_quarters(&identity, 0.5, -2.5, 2.0, [0.0, 0.1], 0b1110, true), 0);
        assert_eq!(visible_quarters(&identity, 5.0, 5.0, 2.0, [0.0, 0.1], QUARTERS_ALL, true), 0);
        assert_eq!(visible_quarters(&identity, 5.0, 5.0, 2.0, [0.0, 0.1], QUARTERS_ALL, false), 0);
        assert_eq!(visible_quarters(&identity, -0.5, -0.5, 1.0, [0.0, 0.1], 0b0101, false), 0b0101);
    }

    #[test]
    fn the_rise_stands_the_first_frame_up_and_hands_height_over() {
        let mut rise: ExtrusionRise<Slot> = ExtrusionRise::new();
        let coarse = square(14, 10, 10);
        rise.advance(&[coarse], 0.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&coarse, 0.0), 1.0);
        assert!(!rise.is_animating());
        // A child taking over keeps the coarse tile's height; a new square rises.
        let child = square(15, 21, 20);
        let elsewhere = square(15, 0, 0);
        rise.advance(&[child, elsewhere], 1.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&child, 1.0), 1.0);
        assert_eq!(rise.height_scale(&elsewhere, 1.0), 0.0);
        assert!(rise.is_animating());
        let halfway = rise.height_scale(&elsewhere, 1.3);
        assert!((halfway - 0.875).abs() < 1e-12, "eased out: {halfway}");
        rise.advance(&[child, elsewhere], 1.6, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&elsewhere, 1.6), 1.0);
        assert!(!rise.is_animating());
        // Left out, forgotten: on its return it rises again.
        rise.advance(&[child], 2.0, 0.6, squares_overlap);
        rise.advance(&[child, elsewhere], 3.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&elsewhere, 3.0), 0.0);
        assert_eq!(rise.height_scale(&square(16, 0, 0), 3.0), 0.0, "a part not drawn");
    }

    /// A model over buildings that have stood a while stands at once, and over ones still rising goes on from them.
    #[test]
    fn a_part_over_something_standing_takes_its_height() {
        let mut rise: ExtrusionRise<Slot> = ExtrusionRise::new();
        rise.advance(&[], 0.0, 0.6, squares_overlap);
        let (over, beside) = (square(14, 10, 10), square(14, 12, 10));
        let standing = |key: &Slot| (*key == over).then_some(0.7);
        rise.advance_over(&[over, beside], 1.0, 0.6, squares_overlap, standing);
        assert_eq!((rise.start_time(&over), rise.start_time(&beside)), (Some(0.7), Some(1.0)));
        assert!((rise.progress(&over, 1.0) - 0.5).abs() < 1e-9 && rise.progress(&beside, 1.0) == 0.0);
        // What stood there goes, and the part keeps its own start.
        rise.advance(&[over, beside], 1.1, 0.6, squares_overlap);
        assert_eq!(rise.start_time(&over), Some(0.7));
    }

    /// A rise of zero, the shipped files' own, stands a part up in its first frame and asks for no more frames.
    #[test]
    fn a_rise_of_zero_stands_at_once() {
        let mut rise = ExtrusionRise::new();
        rise.advance(&[1], 1.0, 0.0, |_, _| false);
        rise.advance(&[1, 2], 2.0, 0.0, |_, _| false);
        assert_eq!([1, 2].map(|key| (rise.progress(&key, 2.0), rise.height_scale(&key, 2.0))), [(1.0, 1.0); 2]);
        assert!(!rise.is_animating());
    }

    #[test]
    fn the_shader_reads_the_vertex_and_the_records_as_laid_out_here() {
        let source = map_shaders::module("tile/shaders/tile-extruded.wgsl").expect("the extruded shader");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let draw = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("BuildingDraw")).expect("BuildingDraw");
        assert_eq!(draw.1.inner.size(module.to_ctx()) as u64, super::super::pipelines::TILE_DRAW_BYTES, "a building draw is a tile draw record");
        let frame = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("TreeFrame")).expect("TreeFrame");
        assert_eq!(frame.1.inner.size(module.to_ctx()) as u64, TREE_FRAME_BYTES);
    }
}
