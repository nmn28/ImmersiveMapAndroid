// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The flat map's tiles in the frame: the placement prepass (the web's
//! `PlacementStencilSubsystem`, on the plane) and the ground with what lies
//! on it (`FlatMapSurfaceSubsystem` over `FlatMapSurfaceDrawer`), with the
//! resident tiles they draw from (the web's working set, much reduced).
//!
//! Each frame the subsystem takes the tiles that landed, asks the loader
//! for the coverage's missing ones, plans the placements with the core's
//! planner (a target not in yet draws what the last frame showed there,
//! else its resident descendants, else its finest resident ancestor), and
//! records the draws in the web's order:
//!
//! - placement stencil: every placement's square marked with its source's
//!   zoom, coarse first, so the ground paints each slot from one source;
//! - ground: every source's opaque fills, then the translucent fills;
//! - roads: the ground's ribbons, the road buckets nearest band first
//!   (opaque, then blended), the roads' edge lines, the bridge overlay.
//!
//! A change of style (`set_style`) keeps the map drawn, as the web's
//! `rebuildTiles` does since `7efe78c`: the tiles on screen stay as stale
//! stand-ins, drawn as before but asked for again in the new style, each
//! until its replacement lands. A tile of the old style landing after the
//! change goes in only where nothing else is held, as a stand-in too.
//!
//! On the globe (the presentation's sphere, resting or unrolling) the same
//! placements draw through the sphere's classes (`GlobeVectorSurfaceDrawer`):
//! the prepass marks each placement's grid where the ground lies, and every
//! unique source draws its ground layer whole, finest first, the
//! tile-priority stencil keeping it to the slots the planner gave it. Below
//! zoom 8 a tile's whole drawable content lives in its ground layer.
//!
//! The polar caps, the sphere past the Mercator edge, draw after the
//! ground in the style's colours (`GlobeCapSubsystem`), and fade out over
//! the first third of the unroll.
//!
//! The far rings' ground is drawn from pictures of its tiles (`raster`),
//! on the plane and on the sphere, and the plane's horizon backdrop with it.
//!
//! On the ground relief (`relief`, made only for a map with it on) a tile
//! is placed with the terrain of its slot's ring once that is in, and a
//! flattened source draws through the relief's variant of every class with
//! its terrain bound at group 3: the ground rises by the heights and its
//! slopes are shaded. The prepass then marks the raised ground: its depth
//! first, every point once, then the marks tested against it, and the depth
//! back to the far plane. Off the relief every class binds the relief's
//! empty group. The far rings' pictures rise as the near ground does, on
//! their own grids (`raster::relief_cells`), and the horizon backdrop lies
//! under them at the frame's lowest terrain. The buildings stand on the
//! terrain under their anchors (`TileRelief::building_lifts`), and where the
//! relief casts shadows the raised ground is drawn into the light's windows
//! as the buildings are, every point of it once (`relief::ground_squares`).
//! The trees stand from a zoom the relief has collapsed by.
//!
//! The buildings from zoom 13 on are in none of these tiles: they come in
//! tiles of their own (`building_tiles`), placed over the same targets, and
//! draw here before the ground. A map without a source of them draws none.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use map_frame::buildings::coverage::{BuildingPlacement, coarsest_raised_zoom};
use map_frame::planner::{self, NoRelief, Placement, PlannerInput, Rules, Slot, T};
use map_frame::view::View;

use super::relief::{self, LiftKey, ReliefPasses, TileRelief};
use crate::relief::frame::ground_relief_gpu::ReliefBinding;
use crate::relief::ground_relief_runtime::GroundReliefFrameStart;
use map_geo::matrix;
use tile_loading::around::{around_tiles, predicted_tiles};
use tile_loading::predictor::{Predictor, PredictorCamera};
use tile_loading::retry::TileRetryController;
use tile_parse::unification::{GroundStyleRun, RUN_ALPHA_OPAQUE, RUN_FLATTENED, RUN_LINES_CLASS};

use super::building_tiles::{BuildingTile, BuildingTileMaker, BuildingTiles};
use super::buildings::{self, BuildingLayouts, ExtrusionRise, FrameRoofs, SharedRoofs, SharedStanding, StandingBuildings};
use super::hidden_buildings::{HiddenBuildingIndexBuffers, HiddenIndices, SharedReplacedBuildings};
use super::tree_coverage::{self, TreeSource};
use super::trees::{self, TreeClearance, TreeGround, TreeModels};
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{TreeKind, TreePalette};
use super::pipelines::SphereTileClass;
use crate::scene::{ExtrusionSettings, SceneLightSettings, TreeSettings};
use crate::globe::{self, GlobeFrameConstants, GlobeLight, GlobeLightSettings};
use map_camera::SurfaceMode;
use tile_parse::unification::RUN_SPHERE_VEILED;
use super::gpu::{GpuGeometryLayer, GpuTile, TileMaker, ROAD_ROLES, ROAD_STRUCTURES, RoadLayerPass, road_layer_pass, style_fade_progress};
use crate::labels::system_glyphs::{GlyphLease, SystemGlyphAtlas};
use super::loader::{LabelSettings, Outcome, ParseSettings, TileKey, TileLoader, key};
use super::pipelines::{self, FlatTileClass, FlatTilePipelines, TileLayouts, stencil};
use super::raster::{self, RasterPipelines, RasterTextures};
use crate::frame::{FrameContext, RenderSubsystem};
use crate::engine::TileSettings;
use crate::labels::cache::label_sources;
use crate::labels::screen::SharedLabelSources;
use crate::model_tiles::SharedDrawnModels;
use crate::render_layer::RenderLayer;
use crate::shadow_pass::ShadowTargets;
use crate::versioned_tiles::{share_ground, tile_over};
use crate::vulkan::passes::FramePass;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, Resource, Sampler, VulkanError};

/// The rank-depth constants (`GlobeSurfaceDepthRank`, `RoadRankDepth`).
mod depth_rank {
    pub const LAYER_DEPTH_STEP: f32 = 3.2e-6;
    /// The ribbons class sits one class band nearer than the fills: 256 styles and one step.
    pub const CLASS_DEPTH_BAND: f32 = 257.0 * LAYER_DEPTH_STEP;
    pub const FLAT_ROADS_DEPTH_OFFSET: f32 = 600.0 * LAYER_DEPTH_STEP;
    pub const RANKS_PER_BAND: f32 = 12.0;
    /// The roles of a structure's band, in its order; the overlay role has a band of its own.
    const STRUCTURE_ROLES: usize = 4;
    pub const BRIDGE_OVERLAY_BAND: usize = super::ROAD_STRUCTURES * STRUCTURE_ROLES;

    /// The band of a road bucket: structure and role by their indices in the arena's orders.
    pub fn band(structure: usize, role: usize) -> usize {
        if role < STRUCTURE_ROLES { structure * STRUCTURE_ROLES + role } else { BRIDGE_OVERLAY_BAND + 1 + structure }
    }

    pub fn depth_offset(band: usize) -> f32 {
        FLAT_ROADS_DEPTH_OFFSET + band as f32 * RANKS_PER_BAND * LAYER_DEPTH_STEP
    }

    /// Every road bucket with its band, nearest first: the order the roads draw in.
    pub fn layers_nearest_first() -> Vec<(usize, usize, usize)> {
        let mut layers: Vec<(usize, usize, usize)> = (0..super::ROAD_STRUCTURES).flat_map(|s| (0..super::ROAD_ROLES).map(move |r| (s, r, band(s, r)))).collect();
        layers.sort_by_key(|layer| std::cmp::Reverse(layer.2));
        layers
    }

    /// The share of a road's alpha its edge lines draw with.
    pub const ROAD_EDGE_LINE_ALPHA: f32 = 0.5;
}

/// The GPU bytes the resident tiles may hold before the least recently drawn go.
const RESIDENT_BYTE_BUDGET: u64 = 192 << 20;
/// The tiles subdivided for the sphere: their roads are baked into the lines class (`ground-subdivision.ts`).
fn is_subdivided(zoom: i32) -> bool {
    zoom <= 7
}

/// Which of a tile's layers a draw reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerRef {
    Ground,
    Road(usize),
    Bridge,
}

#[derive(Debug, Clone, Copy)]
struct Draw {
    class: FlatTileClass,
    tile: TileKey,
    layer: LayerRef,
    first_index: u32,
    count: u32,
    base_vertex: i32,
    instance: u32,
    stencil: u32,
    /// The source's relief, `None` on the plane.
    relief: Option<ReliefBinding>,
}

/// One square of the relief's placement prepass: its draw record, its
/// source's stencil reference, its grid's cells a side and its relief, `None` on the plane.
#[derive(Debug, Clone, Copy)]
struct ReliefMark {
    instance: u32,
    stencil: u32,
    cells: u32,
    relief: Option<ReliefBinding>,
}

struct Resident {
    /// `None` for a tile the archive does not have: it is in, and draws nothing.
    gpu: Option<GpuTile>,
    last_used: u64,
    /// Parsed in a style the map has left: drawn until its replacement lands, and asked for again.
    stale: bool,
    /// Its place among the tiles that landed: another tile of the same key has another.
    landed: u64,
    /// The tile's hold of its glyphs in the system's atlas, given back when it goes.
    _glyphs: Option<GlyphLease>,
}

/// One draw on the globe: a span of a source's ground layer in a sphere class.
#[derive(Debug, Clone, Copy)]
struct SphereDraw {
    class: SphereTileClass,
    tile: TileKey,
    first_index: u32,
    count: u32,
    base_vertex: i32,
    instance: u32,
    stencil: u32,
}

/// The style's palette: the colours its tiles and labels name by place,
/// resolved for each frame (`TilePaletteRenderSubsystem`).
pub fn style_palette(style: &ProtomapsBasemapMapStyle) -> map_style::style::Palette {
    use map_style::style::AnyMapStyle;
    AnyMapStyle::new(style).palette().clone()
}

/// A tile's grid on the GPU (`RasterTileGridMesh`).
struct GridMesh {
    vertices: Buffer,
    indices: Buffer,
    index_count: u32,
    index_type: vk::IndexType,
}

impl GridMesh {
    /// The grid's vertices, two floats each, and its indices as `index_type` holds them.
    fn new(device: &Arc<Device>, name: &str, vertices: &[f32], indices: &[u32], index_type: vk::IndexType) -> Result<GridMesh, VulkanError> {
        let vertex_bytes: Vec<u8> = vertices.iter().flat_map(|value| value.to_le_bytes()).collect();
        let index_bytes: Vec<u8> = if index_type == vk::IndexType::UINT16 { indices.iter().flat_map(|&index| (index as u16).to_le_bytes()).collect() } else { indices.iter().flat_map(|index| index.to_le_bytes()).collect() };
        Ok(GridMesh {
            vertices: Buffer::with_contents(device, name, vk::BufferUsageFlags::VERTEX_BUFFER, &vertex_bytes)?,
            indices: Buffer::with_contents(device, name, vk::BufferUsageFlags::INDEX_BUFFER, &index_bytes)?,
            index_count: indices.len() as u32,
            index_type,
        })
    }
}

/// The cells a side of a tile's grid on the sphere (`RasterTileGrid.cells`):
/// the vector ground's split where the sphere needs one, so the marks bend
/// as the ground does, and 16 where it does not.
pub fn grid_cells(tile_zoom: i32) -> u32 {
    const MINIMUM_CELLS: u32 = 16;
    match tile_parse::ground_subdivider::step_for_tile_zoom(tile_zoom) {
        Some(step) => MINIMUM_CELLS.max((4096 / step) as u32),
        None => MINIMUM_CELLS,
    }
}

/// A grid of `cells` cells a side (`RasterTileGrid.geometry`): x, y in tile
/// units row by row from the tile's south edge, two counter-clockwise
/// triangles a cell. The indices are 32-bit past 255 cells a side.
pub fn grid_geometry(cells: u32) -> (Vec<f32>, Vec<u32>) {
    let n = cells.clamp(1, 256);
    let side = n + 1;
    let mut vertices = Vec::with_capacity((side * side * 2) as usize);
    for row in 0..=n {
        for column in 0..=n {
            vertices.push(column as f32 / n as f32 * 4096.0);
            vertices.push(row as f32 / n as f32 * 4096.0);
        }
    }
    let mut indices = Vec::with_capacity((n * n * 6) as usize);
    for row in 0..n {
        for column in 0..n {
            let south_west = row * side + column;
            let (south_east, north_west) = (south_west + 1, south_west + side);
            indices.extend_from_slice(&[south_west, south_east, north_west + 1, south_west, north_west + 1, north_west]);
        }
    }
    (vertices, indices)
}

/// The spans of each run passing `filter`, from the highest rank down: the
/// order the ribbon cores draw in (`highestRankFirstSpans`).
fn highest_rank_first_spans(layer: &GpuGeometryLayer, filter: impl Fn(&GroundStyleRun) -> bool) -> Vec<(u32, u32)> {
    if layer.index_count == 0 {
        return Vec::new();
    }
    layer.runs.iter().rev().filter(|run| run.index_count > 0 && filter(run)).map(|run| (run.index_start, run.index_count)).collect()
}

/// A source's draws this frame: one per (tile, wrap), finest first.
struct Source {
    tile: T,
    wrap: i32,
    stencil: u32,
    draws_lines: bool,
    /// Its ground is drawn from a picture of this size, not from its fills.
    raster: Option<u32>,
    /// The terrain it shades its slopes by and the one it rises by, the finest of its placements'.
    terrain: Option<T>,
    displacement: Option<T>,
    /// Its relief this frame, `None` on the plane.
    relief: Option<ReliefBinding>,
}

/// A far tile's picture on its square (`raster`).
struct RasterDraw {
    tile: TileKey,
    instance: u32,
    stencil: u32,
    /// The cells a side of the grid it is drawn on.
    cells: u32,
    /// Its relief, `None` on the plane.
    relief: Option<ReliefBinding>,
}

/// A picture the frame draws before its passes: the tile's fill runs at the frame's zoom.
struct RasterBake {
    tile: TileKey,
    contents: raster::Contents,
    spans: Vec<(u32, u32)>,
}

/// The size of each tile's picture: a tile is a picture or its geometry in
/// a frame, never both, so one placed with its geometry anywhere has none
/// (`rasterSources`).
fn picture_sizes(placements: &[Placement]) -> HashMap<TileKey, u32> {
    let vector: std::collections::HashSet<TileKey> = placements.iter().filter(|placement| placement.rules.raster < 0).map(|placement| key(placement.source)).collect();
    let mut sizes: HashMap<TileKey, u32> = HashMap::new();
    for placement in placements.iter().filter(|placement| placement.rules.raster >= 0 && !vector.contains(&key(placement.source))) {
        let size = sizes.entry(key(placement.source)).or_default();
        *size = (*size).max(placement.rules.raster as u32);
    }
    sizes
}

/// The cells a side of the grid a picture is drawn on, on the plane.
const RASTER_GRID_CELLS: u32 = 16;

/// A group that is made again, as those that read it find it each frame.
/// What a window's map was drawn of: the name of the window's fit
/// (`ShadowFrame::fits`) and a hash of what cast into it, each tile's
/// quarters at their height. The sun and the buildings stand still, so a
/// map of the same contents is the same map.
type CasterMapContents = (u64, u64);

pub type SharedGroup = Arc<Mutex<Group>>;

/// Cloneable GPU resources needed to build a standing-frame descriptor group with a custom camera buffer
/// (e.g. mirrored planar water reflection for archive model tiles).
#[derive(Clone)]
pub struct StandingResources {
    pub layout: GroupLayout,
    pub building_fog: Buffer,
    pub shadow_uniform: Buffer,
    pub shadow_sampler: Sampler,
    pub tree_frame: Buffer,
    pub palette: Buffer,
}

impl StandingResources {
    pub fn make_group(&self, camera_buffer: &Buffer, shadow_map: &Image, name: &str) -> Result<Group, VulkanError> {
        Group::new(
            &self.layout,
            name,
            &[
                Resource::Buffer(camera_buffer),
                Resource::Buffer(&self.building_fog),
                Resource::Buffer(&self.shadow_uniform),
                Resource::Image(shadow_map),
                Resource::Sampler(&self.shadow_sampler),
                Resource::Buffer(&self.tree_frame),
                Resource::Nothing,
                Resource::Buffer(&self.palette),
            ],
        )
    }
}

/// What stands on the plane beside the tiles' buildings and casts into the
/// light's windows, the scene models and the model tiles: written by its
/// subsystem, which updates before the tiles, and read by them, whose the
/// windows' maps are.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OtherCasters {
    /// Whether it draws anything into each window.
    pub casts: [bool; 2],
    /// What tells a window's casters from others: a map drawn with them holds for the frames of the same.
    pub contents: [u64; 2],
}

pub type SharedCasters = Arc<Mutex<OtherCasters>>;

/// A building tile as the frame draws it, in whatever world copies: the tile and the indices it draws from.
struct DrawnBuildings {
    tile: Arc<BuildingTile>,
    indices: HiddenIndices,
}

/// A tile's standing buildings as they may cast: their place and height in the world, and the quarters they draw.
#[derive(Debug, Clone, Copy)]
struct CasterSource {
    /// The tile, by its place in `drawn_buildings`.
    buildings: usize,
    wrap: i32,
    /// The tile's origin and side, in render world units.
    square: [f64; 3],
    z_scale: f64,
    quarters: u8,
    /// Its buildings' lifts on the relief, `None` on the plane.
    lifts: Option<LiftKey>,
    /// The lowest and the highest its buildings stand to, in world units.
    heights: [f64; 2],
}

/// One tile's buildings into a window of the light: the tile's place in `drawn_buildings`, its quarters, its record and its lifts.
type CasterDraw = (usize, u8, u32, Option<LiftKey>);

impl DrawnBuildings {
    /// The buildings in the quarters of `quarters`, one draw a run of them:
    /// from the tile's own indices, or from its working buffer without the
    /// buildings a model stands in for (`hidden_buildings`).
    fn draw(&self, pass: &mut Pass<'_>, quarters: u8, instance: u32) {
        let tile = &self.tile;
        let (buffer, first_index, index_count, starts) = match &self.indices {
            HiddenIndices::Whole => (&tile.buffer, tile.first_index, tile.index_count, &tile.quarter_index_starts),
            HiddenIndices::Working { buffer, index_count, quarter_starts, .. } => (buffer, 0, *index_count, quarter_starts),
            HiddenIndices::Nothing => return,
        };
        pass.set_vertex_buffer(0, &tile.buffer, tile.vertex_offset);
        pass.set_index_buffer(buffer, 0, tile.index_type);
        for (start, end) in buildings::quarter_runs(starts, (0, index_count), quarters) {
            let end = end.min(index_count);
            if end > start {
                pass.draw_indexed(first_index + start..first_index + end, 0, instance..instance + 1);
            }
        }
    }
}

/// The terrain a building tile stands on (the Swift `BuildingReliefLifts`):
/// the ground under it is drawn in the map's own tiles, each raised by its
/// terrain, and the buildings take the finest of those that holds their tile.
fn building_displacement(ground: &[Placement], square: Slot) -> Option<T> {
    ground
        .iter()
        .filter(|placement| placement.place_in.wrap == square.wrap && share_ground(placement.source, square.tile))
        .filter_map(|placement| placement.displacement)
        .filter(|terrain| tile_over(square.tile, terrain.z) == Some(*terrain))
        .max_by_key(|terrain| terrain.z)
}

/// One square of the terrain casting into the light's windows: its square
/// and world copy, its grid's cells a side and its relief.
#[derive(Debug, Clone, Copy)]
struct ReliefCaster {
    square: T,
    wrap: i32,
    cells: u32,
    relief: ReliefBinding,
}

/// One tile's buildings this frame: the tile's place in `drawn_buildings`, the quarters in view, its draw record, its stencil reference.
#[derive(Debug, Clone, Copy)]
struct BuildingDraw {
    buildings: usize,
    quarters: u8,
    instance: u32,
    stencil: u32,
    /// Its lifts on the relief, `None` on the plane.
    lifts: Option<LiftKey>,
}

/// One kind of a tile's trees in the frame: its uniform slot, where the
/// tile's instances lie and the runs of them drawn.
struct TreeDraw {
    kind: TreeKind,
    slot: u32,
    buffer: Buffer,
    byte_offset: u64,
    ranges: Vec<(u32, u32)>,
    stencil: u32,
}

/// Cached per-tile archive-footprint & G3 Endure-tree filtering outcome for a specific
/// `(footprints_version, endure_version, standing_buffer_raw, standing_byte_offset)`.
struct FilteredTreesEntry {
    version: u64,
    endure_version: u64,
    source_raw: u64,
    source_offset: u64,
    /// `None` means zero trees in this tile were suppressed (use `standing` as-is).
    /// `Some(None)` means every tree in this tile was suppressed.
    /// `Some(Some(filtered))` holds the compacted `StandingTrees`.
    filtered: Option<Option<trees::StandingTrees>>,
}

/// What the tiles did in the last frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TileStats {
    pub resident: usize,
    pub resident_bytes: u64,
    /// Resident tiles of a style the map has left, drawn until their replacements land.
    pub stale: usize,
    pub placements: usize,
    /// The targets of the far rings, which the web draws as textures (`raster_size`); dropped ones included.
    pub far_targets: usize,
    pub draws: usize,
    /// The tiles whose buildings stand in the frame, in view or not.
    pub buildings: usize,
    /// The building tiles drawn in the frame, flat ones among them, and the wanted ones on their way.
    pub building_tiles: usize,
    pub pending_building_tiles: usize,
    /// The building tiles that leave out buildings a drawn model stands in for.
    pub hidden_building_tiles: usize,
    /// The trees drawn in the frame: instances, after the thinning and the quarters out of view.
    pub trees: usize,
    /// The labels of the resident tiles: the screen labels' placement records, the road names and the names painted on the map.
    pub labels: usize,
    /// Tiles that landed in this frame, and the slowest one's load in seconds.
    pub landed: usize,
    pub slowest_load: f64,
    /// The pictures of the system's glyphs drawn into their atlas for the
    /// tiles that landed in this frame, and the seconds those tiles'
    /// glyphs took on the loader's threads, drawing included.
    pub glyphs_drawn: usize,
    pub glyph_seconds: f64,
    /// Tiles wanted or on their way.
    pub loading: bool,
    /// The far tiles drawn from pictures in the frame, and the pictures it drew.
    pub raster_tiles: usize,
    pub raster_bakes: usize,
}

pub struct FlatTilesSubsystem {
    device: Arc<Device>,
    /// Where the frame's label sources go for the labels, when the map draws them.
    label_sources: Option<SharedLabelSources>,
    /// Where the frame's roofs go for the labels on them.
    roofs: SharedRoofs,
    /// The frame's relief as what is placed on the ground reads it, filled while the relief is on.
    ground: crate::relief::lifts::SharedGroundHeights,
    /// The atlas of the system's glyphs, when the text is set with the host's fonts.
    pipelines: FlatTilePipelines,
    loader: TileLoader,
    resident: HashMap<TileKey, Resident>,
    /// The tiles that could not be read, and when each is asked for again.
    retry: TileRetryController<TileKey>,
    /// Where the retry windows' seconds are counted from.
    started: Instant,
    previous: Vec<Placement>,
    use_clock: u64,
    /// The tiles that landed so far.
    landed_count: u64,

    camera_buffer: Buffer,
    /// The ground fog (`GroundFog` in ground-fog.wgsl), written each frame.
    fog_buffer: Buffer,
    overview_fade_buffer: Buffer,
    globe_buffer: Buffer,
    /// The globe's grids by their cells a side.
    grids: HashMap<u32, GridMesh>,
    /// This frame is on the globe, and through the unroll.
    sphere: bool,
    morph: bool,
    /// The polar caps, north and south, and their colours.
    caps: [GridMesh; 2],
    /// The style's colours of each kind of tree.
    tree_palettes: [TreePalette; TreeKind::ALL.len()],
    /// The buffer the frame's palette is written to.
    palette_buffer: Buffer,
    /// Whether the plane's horizon backdrop is laid (off for the debug view of uncovered ground).
    lays_backdrop: bool,
    /// Whether the far rings' targets are drawn (off: the debug measure of what they cost).
    draws_far_rings: bool,
    /// Whether the far rings' ground is drawn from pictures: off, from its geometry, to measure the pictures by.
    pictures_far_rings: bool,
    /// This frame's caps' draw records, on the globe.
    cap_records: Option<[u32; 2]>,
    /// The sphere's placement marks: draw record, stencil reference, grid cells.
    sphere_marks: Vec<(u32, u32, u32)>,
    sphere_draws: Vec<SphereDraw>,
    frame_group: Group,
    relief_group: Group,
    draws_buffer: Buffer,
    draws_group: Group,
    records: Vec<u8>,

    placement_draws: Vec<(u32, u32)>,
    draws: Vec<Draw>,
    /// The ground relief, `None` with it off, and the frame's prepass on it:
    /// the ground's depth, then the marks (`relief_marks_start` on).
    relief: Option<TileRelief>,
    relief_marks: Vec<ReliefMark>,
    relief_marks_start: usize,

    /// The buildings: their pipeline, the standing frame they draw with,
    /// the fog they draw in, the relief's empty lifts.
    building_pipeline: Pipeline,
    standing_group: Group,
    standing_layout: GroupLayout,
    /// The frame's `Shadow` (shadow.wgsl), and the windows and the mask the groups read now.
    shadow_buffer: Buffer,
    shadow_images: (Image, Image),
    samplers: (Sampler, Sampler),
    /// The buildings into the light's windows: what may cast this frame,
    /// and each window's draws of it (the tile, its quarters, its record).
    caster_pipeline: Pipeline,
    caster_sources: Vec<CasterSource>,
    caster_draws: [Vec<CasterDraw>; 2],
    /// The terrain that casts this frame, and each window's records of it
    /// (the record, the grid's cells, the relief): none while it casts nothing.
    relief_casters: Vec<ReliefCaster>,
    relief_caster_draws: [Vec<(u32, u32, ReliefBinding)>; 2],
    /// What the relief's pipelines are made with when it is turned on.
    building_layouts: BuildingLayouts,
    caster_pass: FramePass,
    /// What each window's map would hold after this frame, when that is
    /// not what it holds: the window's pass runs. `None` for a map read as it is.
    caster_passes: [Option<CasterMapContents>; 2],
    /// What each window's map holds, written where its pass is recorded.
    caster_maps: [Mutex<Option<CasterMapContents>>; 2],
    /// The frame group as the names painted on the map read it too.
    shared_frame_group: SharedGroup,
    /// The standing frame, as the models are drawn by it too.
    shared_standing_group: SharedGroup,
    /// What casts beside the buildings (`OtherCasters`).
    other_casters: Vec<SharedCasters>,
    /// The models drawn this frame, written by the model tiles.
    drawn_models: SharedDrawnModels,
    /// Shared Endure suppression state (archive model footprints, procedural tile coverage, app-hidden IDs).
    replaced_buildings: SharedReplacedBuildings,
    /// The tiles' indices without the buildings those stand in for, kept while their tiles live.
    hidden_buildings: HiddenBuildingIndexBuffers,
    /// The building tiles, and the ones this frame draws.
    building_tiles: BuildingTiles,
    drawn_buildings: Vec<DrawnBuildings>,
    /// Where the frame says which buildings stand, for the model tiles.
    standing_buildings: SharedStanding,
    building_fog_buffer: Buffer,
    empty_lifts: Group,
    extrusion: ExtrusionSettings,
    rise: ExtrusionRise<Slot>,
    building_draws: Vec<BuildingDraw>,
    /// The trees: their pipelines, the kinds' models, their frame, the
    /// draws' uniform slots, their settings, the sun they are lit by and
    /// their own rise.
    tree_pipeline: Pipeline,
    tree_shadow_pipeline: Pipeline,
    tree_tile_layout: GroupLayout,
    tree_models: TreeModels,
    tree_frame_buffer: Buffer,
    tree_tiles: Buffer,
    tree_tiles_group: Group,
    tree_slots: Vec<u8>,
    tree_settings: TreeSettings,
    light: SceneLightSettings,
    /// The sun on the globe.
    globe_light: GlobeLightSettings,
    tree_rise: ExtrusionRise<Slot>,
    /// The trees of the drawn tiles off the buildings over them.
    tree_clearance: TreeClearance,
    tree_draws: Vec<TreeDraw>,
    filtered_trees: HashMap<(TileKey, u64), FilteredTreesEntry>,
    /// The far rings' pictures: their pipelines, the pictures kept, and the frame's draws and bakes.
    raster: RasterPipelines,
    raster_textures: RasterTextures,
    raster_draws: Vec<RasterDraw>,
    raster_bakes: Vec<RasterBake>,
    /// The map's own colour under a picture's fills, and the frame's colours in a number (`raster::colors_signature`).
    raster_clear: [f32; 4],
    raster_colors: u64,
    /// The models' level of detail this frame, 0 the near one.
    tree_level: usize,
    /// Where the roads' draws start in `draws`.
    roads_start: usize,
    predictor: Predictor,
    last_pred_cam: Option<PredictorCamera>,
    /// Data Saver / Low Data Mode: skips speculative around-tile prefetching (visible tiles unaffected).
    save_data: bool,
    stats: TileStats,
}

/// What a loader's threads make the tiles of, the same the subsystem draws them by.
pub struct FlatTilesLayouts {
    pub tiles: TileLayouts,
    pub buildings: BuildingLayouts,
}

impl FlatTilesLayouts {
    pub fn new(device: &Arc<Device>) -> Result<FlatTilesLayouts, VulkanError> {
        Ok(FlatTilesLayouts { tiles: TileLayouts::new(device)?, buildings: BuildingLayouts::new(device)? })
    }

    /// What makes the loader's tiles.
    pub fn maker(&self, device: &Arc<Device>) -> TileMaker {
        TileMaker { device: device.clone(), styles: self.tiles.styles.clone() }
    }
}

/// A uniform written every frame.
fn frame_uniform(device: &Arc<Device>, name: &str, size: u64) -> Result<Buffer, VulkanError> {
    Buffer::per_frame(device, name, vk::BufferUsageFlags::UNIFORM_BUFFER, size)
}

/// A uniform of zeros, what an input the map does not have yet is bound to.
fn zero_uniform(device: &Arc<Device>, name: &str, size: u64) -> Result<Buffer, VulkanError> {
    Buffer::with_contents(device, name, vk::BufferUsageFlags::UNIFORM_BUFFER, &vec![0; size as usize])
}

/// A one-texel image of `value`, the same for an image.
fn texel(device: &Arc<Device>, name: &str, value: [u8; 4]) -> Result<Image, VulkanError> {
    Image::sampled(device, name, vk::Format::R8G8B8A8_UNORM, 1, 1, Some(&value))
}

/// Room for `records` draw records, and their group.
fn draws_of(device: &Arc<Device>, layout: &GroupLayout, records: u64) -> Result<(Buffer, Group), VulkanError> {
    let buffer = Buffer::per_frame(device, "tile draws", vk::BufferUsageFlags::STORAGE_BUFFER, records.max(64) * pipelines::TILE_DRAW_BYTES)?;
    let group = Group::new(layout, "tile draws", &[Resource::Buffer(&buffer)])?;
    Ok((buffer, group))
}

/// The trees' draws' uniforms, `slots` of them, and their group, bound at a slot's offset per draw.
fn tree_tiles(device: &Arc<Device>, layout: &GroupLayout, slots: u64) -> Result<(Buffer, Group), VulkanError> {
    let buffer = frame_uniform(device, "tree tiles", slots.max(1) * trees::TREE_TILE_SLOT_BYTES)?;
    let group = Group::new(layout, "tree tiles", &[Resource::Span { buffer: &buffer, offset: 0, size: trees::TREE_TILE_BYTES }])?;
    Ok((buffer, group))
}

/// The view depth of the ground point under the centre of the screen, 0
/// when the centre ray misses the ground (`screenCentreGroundDepth`).
pub fn screen_centre_ground_depth(camera: &[f64; 16]) -> f64 {
    let Some(inverse) = matrix::inverted(camera) else {
        return 0.0;
    };
    let unproject = |z: f64| -> Option<[f64; 3]> {
        let w = inverse[11] * z + inverse[15];
        if w.abs() <= f64::MIN_POSITIVE {
            return None;
        }
        Some([(inverse[8] * z + inverse[12]) / w, (inverse[9] * z + inverse[13]) / w, (inverse[10] * z + inverse[14]) / w])
    };
    let (Some(near), Some(far)) = (unproject(0.0), unproject(1.0)) else {
        return 0.0;
    };
    let descent = near[2] - far[2];
    if descent.abs() <= f64::MIN_POSITIVE {
        return 0.0;
    }
    let t = near[2] / descent;
    if !t.is_finite() || t <= 0.0 {
        return 0.0;
    }
    let (gx, gy) = (near[0] + (far[0] - near[0]) * t, near[1] + (far[1] - near[1]) * t);
    let depth = camera[3] * gx + camera[7] * gy + camera[15];
    if depth.is_finite() && depth > 0.0 { depth } else { 0.0 }
}

/// The overview-fade uniform (`writeOverviewFade`), from the CPU camera matrix.
pub fn overview_fade(pixels_per_point: f64, camera_zoom: f64, width: f64, height: f64, camera: &[f64; 16]) -> [f32; 16] {
    let reference_depth = screen_centre_ground_depth(camera);
    let ax = [camera[0], camera[1], camera[3]];
    let ay = [camera[4], camera[5], camera[7]];
    let mut centre_px = 0.0;
    if reference_depth > 0.0 {
        let gradient = [ax[2], ay[2]];
        let length = gradient[0].hypot(gradient[1]);
        let across = if length > 1e-9 { [-gradient[1] / length, gradient[0] / length] } else { [1.0, 0.0] };
        let step_x = ax[0] * across[0] + ay[0] * across[1];
        let step_y = ax[1] * across[0] + ay[1] * across[1];
        let pixels = (step_x * width * 0.5).hypot(step_y * height * 0.5) / reference_depth;
        centre_px = if pixels.is_finite() { pixels } else { 0.0 };
    }
    [pixels_per_point, camera_zoom, width, height, reference_depth, centre_px, 0.0, 0.0, ax[0], ax[1], ax[2], 0.0, ay[0], ay[1], ay[2], 0.0].map(|value| value as f32)
}

/// Tile units per pixel of a dash at a source tile's world size (`lineDashUnitsPerPixel`).
fn line_dash_units_per_pixel(source_tile_world_size: f64, drawable_height_px: f64) -> f64 {
    if source_tile_world_size <= 0.0 || drawable_height_px <= 0.0 {
        return 0.0;
    }
    4096.0 * 2.0 * (std::f64::consts::PI / 8.0).tan() / (drawable_height_px * source_tile_world_size)
}

/// The index spans of a ground layer worth drawing (`visibleRunSpans`): runs
/// faded out drop, contiguous survivors merge.
fn visible_run_spans(layer: &GpuGeometryLayer, camera_zoom: f32, filter: impl Fn(&GroundStyleRun) -> bool) -> Vec<(u32, u32)> {
    let mut spans: Vec<(u32, u32)> = Vec::new();
    if layer.index_count == 0 {
        return spans;
    }
    for run in &layer.runs {
        if !filter(run) || style_fade_progress(run.zoom_fade, camera_zoom) <= 0.0 {
            continue;
        }
        match spans.last_mut() {
            Some(last) if last.0 + last.1 == run.index_start => last.1 += run.index_count,
            _ => spans.push((run.index_start, run.index_count)),
        }
    }
    spans
}

impl FlatTilesSubsystem {
    /// Hands the frame's label sources to the labels through `sources` from now on.
    pub fn share_label_sources(&mut self, sources: SharedLabelSources) {
        self.label_sources = Some(sources);
    }

    /// Has the frame's roofs written to `roofs` as the buildings are placed, for the labels standing on them.
    pub fn share_roofs(&mut self, roofs: SharedRoofs) {
        self.roofs = roofs;
    }

    /// Has the glyphs of the tiles' names drawn into the system's atlas
    /// by the loader's threads, before each tile lands: the loader sets the
    /// text with its fonts.
    pub fn use_system_glyphs(&mut self, atlas: SystemGlyphAtlas) {
        self.loader.use_system_glyphs(atlas);
    }

    /// The world's frame group with its layout: the camera, the ground fog
    /// and the globe, which what lies on the ground (the names painted on
    /// the map) is drawn with as the ground is.
    pub fn frame_bindings(&self) -> (GroupLayout, SharedGroup) {
        (self.pipelines.layouts.frame.clone(), self.shared_frame_group.clone())
    }

    /// The layout and the group of what stands on the plane, the camera,
    /// the buildings' fog and the shadows: what the models are drawn by, as
    /// the buildings are. The group is made again when the shadows' images are others.
    pub fn standing_bindings(&self) -> (GroupLayout, SharedGroup) {
        (self.standing_layout.clone(), self.shared_standing_group.clone())
    }

    /// Cloneable standing-frame resources for building a mirrored-camera group in the reflection pass.
    pub fn standing_resources(&self) -> StandingResources {
        StandingResources {
            layout: self.standing_layout.clone(),
            building_fog: self.building_fog_buffer.clone(),
            shadow_uniform: self.shadow_buffer.clone(),
            shadow_sampler: self.samplers.1.clone(),
            tree_frame: self.tree_frame_buffer.clone(),
            palette: self.palette_buffer.clone(),
        }
    }

    /// Enables or disables Data Saver mode (skips speculative around-tile prefetching; visible tiles unaffected).
    pub fn set_save_data(&mut self, enabled: bool) {
        self.save_data = enabled;
    }

    /// Where the model tiles name their drawn models: the frame's buildings
    /// leave out the ones those stand in for (`hidden_buildings`).
    pub fn drawn_models(&self) -> SharedDrawnModels {
        self.drawn_models.clone()
    }

    /// Shared Endure suppression state (archive model footprints for trees/props, procedural coverage, app-hidden IDs).
    pub fn replaced_buildings(&self) -> SharedReplacedBuildings {
        self.replaced_buildings.clone()
    }

    /// Where the last frame's buildings stand: a model coming up over them takes their height.
    pub fn standing_buildings(&self) -> SharedStanding {
        self.standing_buildings.clone()
    }

    /// Takes what casts beside the buildings into account: a frame has
    /// shadows when it casts, and a window's map is drawn again when it changes.
    pub fn share_casters(&mut self) -> SharedCasters {
        let casters = SharedCasters::default();
        self.other_casters.push(casters.clone());
        casters
    }

    /// The frame's camera and globe uniforms, written each frame: what the tile grid is drawn by, on the ground as the tiles are.
    pub fn frame_uniforms(&self) -> (Buffer, Buffer) {
        (self.camera_buffer.clone(), self.globe_buffer.clone())
    }

    /// The frame's `Shadow`, written each frame: what the ground's shadow mask is drawn by.
    pub fn shadow_uniform(&self) -> Buffer {
        self.shadow_buffer.clone()
    }

    /// The world's frame group and the standing frame, over the light's windows and the ground's mask.
    fn frame_groups(&self, map: &Image, mask: &Image) -> Result<(Group, Group), VulkanError> {
        let frame = Group::new(
            &self.pipelines.layouts.frame,
            "tile frame",
            &[
                Resource::Buffer(&self.camera_buffer),
                Resource::Buffer(&self.overview_fade_buffer),
                Resource::Buffer(&self.fog_buffer),
                Resource::Buffer(&self.globe_buffer),
                Resource::Buffer(&self.shadow_buffer),
                Resource::Image(mask),
                Resource::Sampler(&self.samplers.0),
                Resource::Image(map),
                Resource::Sampler(&self.samplers.1),
                Resource::Buffer(&self.palette_buffer),
            ],
        )?;
        // The buildings' frame: the tiles' camera, a fog of their own, the
        // shadows as the ground has them, the trees' frame.
        let standing = Group::new(
            &self.standing_layout,
            "standing frame",
            &[
                Resource::Buffer(&self.camera_buffer),
                Resource::Buffer(&self.building_fog_buffer),
                Resource::Buffer(&self.shadow_buffer),
                Resource::Image(map),
                Resource::Sampler(&self.samplers.1),
                Resource::Buffer(&self.tree_frame_buffer),
                Resource::Nothing,
                Resource::Buffer(&self.palette_buffer),
            ],
        )?;
        Ok((frame, standing))
    }

    /// Has the groups read the frame's windows and mask, made again when the images are others.
    fn take_shadow_images(&mut self, context: &FrameContext) -> Result<(), VulkanError> {
        if self.shadow_images.0.raw() == context.shadow_map.raw() && self.shadow_images.1.raw() == context.shadow_mask.raw() {
            return Ok(());
        }
        let (frame, standing) = self.frame_groups(context.shadow_map, context.shadow_mask)?;
        if self.shadow_images.0.raw() != context.shadow_map.raw() {
            // A new map holds nothing.
            self.caster_maps = [Mutex::new(None), Mutex::new(None)];
        }
        self.shadow_images = (context.shadow_map.clone(), context.shadow_mask.clone());
        *self.shared_frame_group.lock().expect("the frame group") = frame.clone();
        *self.shared_standing_group.lock().expect("the standing group") = standing.clone();
        (self.frame_group, self.standing_group) = (frame, standing);
        Ok(())
    }

    /// The tiles of `loader`, which makes them by `layouts`, drawn in
    /// `pass`, the trees standing in them with the models `host` ships, and
    /// the buildings of the tiles the settings name over them.
    pub fn new(device: &Arc<Device>, pass: &FramePass, shadows: &ShadowTargets, layouts: FlatTilesLayouts, loader: TileLoader, host: &TileSettings, settings: &crate::settings::MapSettings) -> Result<FlatTilesSubsystem, VulkanError> {
        let tree_tile_layout = GroupLayout::new(device, "tree tile", &[Binding::MovingUniform])?;
        // Beside the tiles' own, as the engine makes its parts.
        let (pipelines, building_pipeline, tree_pipeline, caster_pipeline, tree_shadow_pipeline) = std::thread::scope(|scope| {
            let tree_shadow = scope.spawn(|| trees::tree_shadow_pipeline(device, shadows.mask_pass(), &layouts.buildings.standing_frame, &tree_tile_layout));
            let building = scope.spawn(|| buildings::building_pipeline(device, pass, &layouts.buildings, &layouts.tiles.draws, false));
            let caster = scope.spawn(|| buildings::caster_pipeline(device, shadows.caster_pass(), &layouts.buildings, &layouts.tiles.draws, false));
            let tree = scope.spawn(|| trees::tree_pipeline(device, pass, &layouts.buildings.standing_frame, &tree_tile_layout));
            let tiles = FlatTilePipelines::new(device, pass, layouts.tiles.clone());
            (tiles, building.join().expect("the buildings' pipeline"), tree.join().expect("the trees' pipeline"), caster.join().expect("the casters' pipeline"), tree_shadow.join().expect("the trees' shadows' pipeline"))
        });
        let (pipelines, building_pipeline, tree_pipeline, caster_pipeline, tree_shadow_pipeline) = (pipelines?, building_pipeline?, tree_pipeline?, caster_pipeline?, tree_shadow_pipeline?);
        let raster = RasterPipelines::new(device, pass, &pipelines.layouts, &settings.rasterization)?;
        let camera_buffer = frame_uniform(device, "tile camera", pipelines::CAMERA_BYTES)?;
        let overview_fade_buffer = frame_uniform(device, "tile overview fade", pipelines::OVERVIEW_FADE_BYTES)?;
        let globe_buffer = frame_uniform(device, "globe", globe::GLOBE_FRAME_BYTES)?;
        let fog_buffer = frame_uniform(device, "ground fog", pipelines::GROUND_FOG_BYTES)?;
        // The frame's shadows, none until a frame has them (`update`).
        let shadow_buffer = frame_uniform(device, "shadow", pipelines::SHADOW_BYTES)?;
        let samplers = (Sampler::linear(device)?, Sampler::comparison(device)?);
        let linear = samplers.0.clone();
        // The frame's palette, written each frame in `update`.
        let palette_buffer = Buffer::per_frame(device, "tile palette", vk::BufferUsageFlags::STORAGE_BUFFER, pipelines::PALETTE_CAPACITY as u64 * pipelines::PALETTE_COLOR_BYTES)?;
        // The relief's empty group (`GroundReliefGpu.bindEmpty`): every class's layout carries it.
        let no_relief = zero_uniform(device, "no ground relief", pipelines::GROUND_RELIEF_BYTES)?;
        let no_heights = texel(device, "no heights", [0; 4])?;
        let relief_group = Group::new(&pipelines.layouts.relief, "no ground relief", &[Resource::Buffer(&no_relief), Resource::Image(&no_heights), Resource::Image(&no_heights), Resource::Image(&no_heights), Resource::Sampler(&linear)])?;
        let max_latitude = map_geo::projection::max_mercator_latitude();
        let cap = |north: bool| {
            let (lat_lon, indices) = globe::cap_grid(12, 48, north, max_latitude);
            GridMesh::new(device, "globe cap", &lat_lon, &indices, vk::IndexType::UINT16)
        };
        let caps = [cap(true)?, cap(false)?];
        let (draws_buffer, draws_group) = draws_of(device, &pipelines.layouts.draws, 1024)?;
        let building_fog_buffer = frame_uniform(device, "building fog", pipelines::GROUND_FOG_BYTES)?;
        let tree_frame_buffer = frame_uniform(device, "tree frame", buildings::TREE_FRAME_BYTES)?;
        let no_lifts = Buffer::with_contents(device, "no building lifts", vk::BufferUsageFlags::STORAGE_BUFFER, &[0; 4])?;
        let no_lift = zero_uniform(device, "no building lift", buildings::BUILDING_LIFT_UNIFORM_BYTES)?;
        let empty_lifts = Group::new(&layouts.buildings.lifts, "no building lifts", &[Resource::Buffer(&no_lifts), Resource::Buffer(&no_lift)])?;
        let tree_models = TreeModels::new(device, &host.trees);
        let maker = BuildingTileMaker { device: device.clone(), styles: layouts.buildings.styles.clone() };
        let building_tiles = BuildingTiles::new(maker, &settings.style, &settings.building_tiles, host.cache_dir.clone(), settings.tile_loading.clears_disk_on_launch);
        let (tree_tiles, tree_tiles_group) = tree_tiles(device, &tree_tile_layout, 16)?;
        // The frame's groups come with the shadows' images, below.
        let nothing = Group::new(&GroupLayout::new(device, "nothing", &[])?, "nothing", &[])?;
        let relief = if settings.ground_relief.is_enabled {
            let passes = ReliefPasses { pass, caster_pass: shadows.caster_pass(), layouts: &pipelines.layouts, buildings: &layouts.buildings, raster: &raster };
            Some(TileRelief::new(device, passes, &linear, settings, &loader)?)
        } else {
            None
        };
        let mut subsystem = FlatTilesSubsystem {
            device: device.clone(),
            label_sources: None,
            roofs: SharedRoofs::default(),
            ground: Default::default(),
            pipelines,
            loader,
            resident: HashMap::new(),
            retry: TileRetryController::default(),
            started: Instant::now(),
            previous: Vec::new(),
            use_clock: 0,
            landed_count: 0,
            camera_buffer,
            fog_buffer,
            overview_fade_buffer,
            globe_buffer,
            grids: HashMap::new(),
            caps,
            tree_palettes: super::loader::tree_palettes(&settings.style),
            palette_buffer,
            lays_backdrop: true,
            draws_far_rings: true,
            pictures_far_rings: true,
            cap_records: None,
            sphere: false,
            morph: false,
            sphere_marks: Vec::new(),
            sphere_draws: Vec::new(),
            frame_group: nothing.clone(),
            relief_group,
            draws_buffer,
            draws_group,
            records: Vec::new(),
            placement_draws: Vec::new(),
            draws: Vec::new(),
            relief,
            relief_marks: Vec::new(),
            relief_marks_start: 0,
            building_pipeline,
            standing_group: nothing.clone(),
            standing_layout: layouts.buildings.standing_frame.clone(),
            shadow_buffer,
            shadow_images: (shadows.map().clone(), shadows.mask().clone()),
            samplers,
            caster_pipeline,
            caster_sources: Vec::new(),
            caster_draws: [Vec::new(), Vec::new()],
            relief_casters: Vec::new(),
            relief_caster_draws: [Vec::new(), Vec::new()],
            building_layouts: layouts.buildings.clone(),
            caster_pass: shadows.caster_pass().clone(),
            caster_passes: [None; 2],
            caster_maps: [Mutex::new(None), Mutex::new(None)],
            shared_frame_group: Arc::new(Mutex::new(nothing.clone())),
            shared_standing_group: Arc::new(Mutex::new(nothing)),
            other_casters: Vec::new(),
            drawn_models: SharedDrawnModels::default(),
            replaced_buildings: SharedReplacedBuildings::default(),
            hidden_buildings: HiddenBuildingIndexBuffers::default(),
            building_tiles,
            drawn_buildings: Vec::new(),
            standing_buildings: SharedStanding::default(),
            building_fog_buffer,
            empty_lifts,
            extrusion: settings.scene.extrusion,
            rise: ExtrusionRise::new(),
            building_draws: Vec::new(),
            tree_pipeline,
            tree_shadow_pipeline,
            tree_tile_layout,
            tree_models,
            tree_frame_buffer,
            tree_tiles,
            tree_tiles_group,
            tree_slots: Vec::new(),
            tree_settings: settings.scene.trees,
            light: settings.scene.light,
            globe_light: settings.scene.globe_light.clone(),
            tree_rise: ExtrusionRise::new(),
            tree_clearance: TreeClearance::default(),
            tree_draws: Vec::new(),
            filtered_trees: HashMap::new(),
            raster,
            raster_textures: RasterTextures::new(device),
            raster_draws: Vec::new(),
            raster_bakes: Vec::new(),
            raster_clear: [0.0; 4],
            raster_colors: 0,
            tree_level: 0,
            roads_start: 0,
            predictor: Predictor::new(),
            last_pred_cam: None,
            save_data: false,
            stats: TileStats::default(),
        };
        let (frame, standing) = subsystem.frame_groups(shadows.map(), shadows.mask())?;
        *subsystem.shared_frame_group.lock().expect("the frame group") = frame.clone();
        *subsystem.shared_standing_group.lock().expect("the standing group") = standing.clone();
        (subsystem.frame_group, subsystem.standing_group) = (frame, standing);
        // The tiles stand trees once there is a model to draw them with.
        subsystem.set_trees(settings.scene.trees);
        Ok(subsystem)
    }

    pub fn stats(&self) -> TileStats {
        self.stats
    }

    /// Draws the far rings' targets, or leaves them out: a debug switch to
    /// measure what drawing their geometry costs, the most the raster rings
    /// could save.
    /// Draws the far rings' ground from pictures, or from its geometry: a
    /// debug switch to measure the pictures by.
    pub fn set_pictures_far_rings(&mut self, pictures: bool) {
        self.pictures_far_rings = pictures;
    }

    pub fn set_draws_far_rings(&mut self, draws: bool) {
        self.draws_far_rings = draws;
    }

    /// Lays the plane's horizon backdrop, or leaves the ground beyond the rings to the clear.
    pub fn set_lays_backdrop(&mut self, lays: bool) {
        self.lays_backdrop = lays;
    }

    /// Parses the tiles in `style` from now on, keeping the ones held as
    /// stale stand-ins until the new ones land. Nothing happens when the
    /// style is the one the tiles are in.
    /// The buildings' zoom and rise.
    pub fn set_extrusion(&mut self, extrusion: ExtrusionSettings) {
        self.extrusion = extrusion;
    }

    /// Where the building tiles come from and how they are kept.
    pub fn set_building_tiles(&mut self, settings: &crate::settings::BuildingTilesSettings) {
        self.building_tiles.set_settings(settings);
    }

    /// Lets go of the building tiles the last frame did not want: the system is short of memory.
    pub fn trim_buildings(&mut self) {
        self.building_tiles.trim();
    }

    /// The trees' zooms, density and count a tile. A change of the count, or
    /// turning them on or off, parses the tiles again, as `set_style` does.
    pub fn set_trees(&mut self, trees: TreeSettings) {
        self.tree_settings = trees;
        let trees_maximum_per_tile = if trees.is_enabled && !self.tree_models.is_empty() { trees.maximum_per_tile.max(0) } else { 0 };
        let settings = ParseSettings { trees_maximum_per_tile, ..self.loader.parse_settings() };
        self.set_parse_settings(settings);
    }

    /// The sun the trees are lit by.
    pub fn set_light(&mut self, light: SceneLightSettings) {
        self.light = light;
    }

    /// The sun on the globe.
    pub fn set_globe_light(&mut self, light: GlobeLightSettings) {
        self.globe_light = light;
    }

    /// How many of the tiles in memory have their ground flattened into one layer, and how many have it in layers.
    pub fn grounds(&self) -> (usize, usize) {
        let grounds = self.resident.values().filter_map(|resident| resident.gpu.as_ref()).filter(|tile| !tile.ground.runs.is_empty());
        grounds.fold((0, 0), |(flattened, layered), tile| if tile.ground.is_flattened { (flattened + 1, layered) } else { (flattened, layered + 1) })
    }

    /// Whether buildings or trees are rising out of the ground, or the
    /// relief rises or collapses: an animation, frames keep coming until it ends.
    pub fn is_rising(&self) -> bool {
        self.rise.is_animating() || self.tree_rise.is_animating() || self.relief.as_ref().is_some_and(TileRelief::is_transitioning)
    }

    /// The relief's start of a frame, before its coverage
    /// (`TileRelief::start_frame`): how far the relief falls and rises about
    /// the plane, `None` without the relief or off it.
    pub fn start_relief_frame(&mut self, start: GroundReliefFrameStart, seconds: f64) -> Option<(f64, f64)> {
        let now = self.now();
        self.relief.as_mut()?.start_frame(GroundReliefFrameStart { now, ..start }, seconds)
    }

    /// The terrain the camera at `camera_zoom` follows, `None` without the
    /// relief (`TileRelief::camera_terrain`).
    pub fn camera_terrain(&self, camera_zoom: f64) -> Option<crate::relief::frame::CameraTerrain<'_, crate::relief::frame::ground_relief_gpu::ReliefTexture>> {
        self.relief.as_ref().map(|relief| relief.camera_terrain(camera_zoom))
    }

    /// The relief's terrain tiles the frames want that are still on their way, 0 without the relief.
    pub fn pending_terrain_tiles(&self) -> usize {
        let now = self.now();
        self.relief.as_ref().map_or(0, |relief| relief.pending_terrain_tiles(now))
    }

    /// Mountains or a plain around the point the camera looks at, as the
    /// last frame read it, `None` without the relief or off it.
    pub fn terrain_surroundings(&self) -> Option<crate::relief::lifts::TerrainSurroundings> {
        self.relief.as_ref().and_then(TileRelief::terrain_surroundings)
    }

    /// The altitude in metres of the plane the frame's ground is drawn
    /// from, the terrain under the point the camera looks at, while the
    /// frame is on the terrain: `None` off it and without the relief.
    pub fn relief_datum_metres(&self) -> Option<f64> {
        self.relief.as_ref().filter(|relief| relief.is_active()).map(TileRelief::datum_metres)
    }

    /// Whether the map has the relief on.
    pub fn has_relief(&self) -> bool {
        self.relief.is_some()
    }

    /// The relief the frame draws by, settled once its coverage is
    /// resolved and before anything of the frame is drawn
    /// (`TileRelief::settle_frame`), and shared with the labels.
    pub fn settle_relief(&mut self, view: &View<'_>, planning_zoom: f64) {
        let Some(relief) = &mut self.relief else { return };
        let on_plane = view.presentation.surface_mode == SurfaceMode::Flat;
        relief.settle_frame(view, on_plane, planning_zoom);
        relief.share_heights(&mut self.ground.lock().expect("the ground heights"));
    }

    /// Monotonically increasing revision of resident ground relief tiles (0 when relief is off).
    pub fn relief_revision(&self) -> u64 {
        self.relief.as_ref().map_or(0, TileRelief::revision)
    }

    /// Bilinearly samples terrain elevation in metres at `(lng_deg, lat_deg)` from the finest
    /// resident ground relief tile, or `None` if no terrain tile covers the point.
    pub fn elevation(&self, lng_deg: f64, lat_deg: f64) -> Option<f64> {
        self.relief.as_ref().and_then(|r| r.elevation(lng_deg, lat_deg)).or_else(|| self.ground.lock().ok()?.elevation(lng_deg, lat_deg))
    }

    /// Replaces the vector tile loader at runtime (e.g. via `MapEngine::set_tile_addresses`),
    /// clearing resident tiles so they reload from the new source.
    pub fn set_loader(&mut self, loader: TileLoader) {
        self.loader = loader;
        self.resident.clear();
        self.retry.reset();
    }

    /// The table the frame's relief is shared into, `None` without the relief.
    pub fn ground_heights(&self) -> Option<&crate::relief::lifts::SharedGroundHeights> {
        self.relief.as_ref().map(|_| &self.ground)
    }

    /// The ground relief of `settings` from now on: made when it is turned
    /// on, let go when it is turned off, changed in place else. Turning it
    /// on or off parses the tiles again, as `set_style` does.
    pub fn set_ground_relief(&mut self, pass: &FramePass, settings: &crate::settings::MapSettings) -> Result<(), VulkanError> {
        match (&mut self.relief, settings.ground_relief.is_enabled) {
            (Some(relief), true) => relief.apply_settings(settings),
            (None, true) => {
                let passes = ReliefPasses { pass, caster_pass: &self.caster_pass, layouts: &self.pipelines.layouts, buildings: &self.building_layouts, raster: &self.raster };
                self.relief = Some(TileRelief::new(&self.device, passes, &self.samplers.0, settings, &self.loader)?);
            }
            (_, false) => self.relief = None,
        }
        // A new relief's store counts its versions afresh: its terrain is taken anew.
        self.ground.lock().expect("the ground heights").release();
        let ground_relief_tile_zoom = crate::relief::settings::ground_relief_parse_tile_zoom(&settings.ground_relief);
        let parse = ParseSettings { ground_relief_tile_zoom, ..self.loader.parse_settings() };
        self.set_parse_settings(parse);
        Ok(())
    }

    /// Flattens the ground of the tiles as `flattening` says from now on. A change parses the tiles again, as `set_style` does.
    pub fn set_ground_flattening(&mut self, ground_flattening: super::loader::GroundFlatteningSettings) {
        let settings = ParseSettings { ground_flattening, ..self.loader.parse_settings() };
        self.set_parse_settings(settings);
    }

    pub fn set_style(&mut self, style: ProtomapsBasemapMapStyle) {
        // The relief's hillshade and occlusion are the style's.
        if let Some(relief) = &mut self.relief {
            relief.set_style(&style.theme);
        }
        let held = self.loader.parse_settings();
        if held.style != style {
            self.building_tiles.set_style(&style);
        }
        self.set_parse_settings(ParseSettings { style, ..held });
    }

    /// Parses the tiles with the label settings `labels` from now on, as `set_style` does.
    pub fn set_label_settings(&mut self, labels: LabelSettings) {
        let settings = ParseSettings { labels, ..self.loader.parse_settings() };
        self.set_parse_settings(settings);
    }

    /// The label settings the tiles are parsed with.
    pub fn label_settings(&self) -> LabelSettings {
        self.loader.parse_settings().labels
    }

    fn set_parse_settings(&mut self, settings: ParseSettings) {
        let revision = self.loader.style_revision();
        let style = settings.style.clone();
        if self.loader.set_parse_settings(settings) == revision {
            return;
        }
        self.tree_palettes = super::loader::tree_palettes(&style);
        for resident in self.resident.values_mut() {
            // A tile the archive does not have is missing in every style.
            if resident.gpu.is_some() {
                resident.stale = true;
            }
        }
        // A tile that failed may well parse with other settings.
        self.retry.reset();
    }

    /// The retry windows' clock, in seconds.
    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    /// How long until a tile that failed may be asked for again, `None`
    /// with no tile waiting. A tile is asked for by the frame that wants
    /// it, so a host that draws on demand draws one frame then: without it
    /// the hole stays until the next gesture. Read after a frame, which
    /// keeps the windows of the tiles it wanted and no others.
    pub fn retry_after(&mut self) -> Option<Duration> {
        let now = self.now();
        let tiles = self.retry.earliest_next_retry(now).map(|at| Duration::from_secs_f64((at - now).max(0.0)));
        [tiles, self.building_tiles.retry_after()].into_iter().flatten().min()
    }

    /// The network is back after being away: the tiles whose request never
    /// reached a server are asked for by the next frame, without waiting
    /// out a pause that has grown while the device was offline. Returns
    /// whether there were any: the host draws a frame then.
    pub fn network_returned(&mut self) -> bool {
        let buildings = self.building_tiles.network_returned();
        self.retry.retry_network_failures_now() || buildings
    }

    /// How many tiles are yet to come in, the map's and the buildings'.
    pub fn pending(&self) -> usize {
        self.loader.pending() + self.building_tiles.stats().pending
    }

    /// Whether there are tiles to bring in: the host draws again when they land.
    pub fn is_loading(&self) -> bool {
        self.loader.is_busy() || self.building_tiles.is_loading() || self.relief.as_ref().is_some_and(TileRelief::is_loading)
    }

    /// Takes in the tiles that landed since the last frame.
    fn take_landed(&mut self) {
        self.stats.landed = 0;
        self.stats.slowest_load = 0.0;
        self.stats.glyphs_drawn = 0;
        self.stats.glyph_seconds = 0.0;
        let revision = self.loader.style_revision();
        let now = self.now();
        for landed in self.loader.landed() {
            let tile_key = key(landed.tile);
            // Parsed in a style the map has left: a stand-in where nothing is held, else of no use.
            let stale = landed.style_revision != revision;
            if stale && self.resident.contains_key(&tile_key) {
                continue;
            }
            self.landed_count += 1;
            match landed.outcome {
                Outcome::Ready(prepared) => {
                    self.stats.glyphs_drawn += prepared.glyphs_drawn;
                    self.stats.glyph_seconds += prepared.glyph_seconds;
                    self.resident.insert(tile_key, Resident { gpu: Some(prepared.tile), last_used: self.use_clock, stale, landed: self.landed_count, _glyphs: prepared.glyphs });
                    self.retry.register_success(&tile_key, now);
                }
                Outcome::Missing => {
                    self.resident.insert(tile_key, Resident { gpu: None, last_used: self.use_clock, stale: false, landed: self.landed_count, _glyphs: None });
                }
                Outcome::Failed(error) => {
                    log::warn!("tile {tile_key:?}: {error}");
                    self.retry.register_failure(tile_key, error.failure_reason(), now);
                }
            }
            self.stats.landed += 1;
            self.stats.slowest_load = self.stats.slowest_load.max(landed.seconds);
        }
    }

    /// Asks the loader for the targets not in yet, or in only as stale stand-ins, in the coverage's order,
    /// followed by predictive lead / around prefetch tiles (visible tiles always go first).
    fn want(&mut self, targets: &[(Slot, Rules)], prefetch: &[T]) {
        let now = self.now();
        let mut seen = std::collections::HashSet::new();
        let mut wanted: Vec<T> = targets
            .iter()
            .map(|(slot, _)| slot.tile)
            .filter(|tile| seen.insert(key(*tile)))
            .filter(|tile| self.resident.get(&key(*tile)).is_none_or(|resident| resident.stale))
            .collect();
        for &tile in prefetch {
            if seen.insert(key(tile)) && self.resident.get(&key(tile)).is_none_or(|resident| resident.stale) {
                wanted.push(tile);
            }
        }
        // Nothing has failed nearly always, and then no tile is asked about.
        if !self.retry.is_idle() {
            // A tile the camera has left keeps no window: it would wake a frame that does not want it.
            self.retry.retain_only(|tile| seen.contains(tile), now);
            wanted.retain(|tile| !self.retry.should_block(&key(*tile), now));
        }
        self.loader.want(wanted);
    }

    /// Lets the least recently drawn tiles go past the budget, never one this frame draws or wants.
    fn evict(&mut self) {
        let bytes = |resident: &Resident| resident.gpu.as_ref().map_or(0, |gpu| gpu.byte_length);
        let mut total: u64 = self.resident.values().map(bytes).sum();
        if total > RESIDENT_BYTE_BUDGET {
            let mut candidates: Vec<(u64, TileKey)> = self.resident.iter().filter(|(_, resident)| resident.last_used < self.use_clock).map(|(&tile, resident)| (resident.last_used, tile)).collect();
            candidates.sort_unstable();
            for (_, tile) in candidates {
                if total <= RESIDENT_BYTE_BUDGET {
                    break;
                }
                if let Some(resident) = self.resident.remove(&tile) {
                    total -= bytes(&resident);
                }
            }
        }
        self.stats.resident = self.resident.len();
        self.stats.resident_bytes = total;
        self.stats.stale = self.resident.values().filter(|resident| resident.stale).count();
        self.stats.labels = self.resident.values().filter_map(|resident| resident.gpu.as_ref()).map(|gpu| gpu.labels.count()).sum();
    }

    /// One draw record (`writeDraw`): the tile's model matrix, its depth band, its alpha and its dash scale.
    fn record(&mut self, context: &FrameContext, tile: T, wrap: i32, band_offset: f32, rank_step: f32, alpha_scale: f32) -> u32 {
        let [ox, oy, size] = context.view.presentation.flat.tile_origin_and_size(tile.x, tile.y, tile.z, wrap);
        let scale = (size / 4096.0) as f32;
        let dash = (context.pixels_per_point * line_dash_units_per_pixel(size, context.draw_height as f64)) as f32;
        let values: [f32; 20] = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, ox as f32, oy as f32, 0.0, 1.0, band_offset, rank_step, alpha_scale, dash];
        let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
        for value in values {
            self.records.extend_from_slice(&value.to_le_bytes());
        }
        instance
    }

    /// Lifts a record's square by `lift` world units: its matrix's z translation.
    fn lift_record(&mut self, instance: u32, lift: f64) {
        let at = instance as usize * pipelines::TILE_DRAW_BYTES as usize + 14 * 4;
        self.records[at..at + 4].copy_from_slice(&(lift as f32).to_le_bytes());
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_layer(&mut self, context: &FrameContext, source: &Source, layer_ref: LayerRef, class: FlatTileClass, band_offset: f32, spans: &[(u32, u32)], alpha_scale: f32) {
        let Some(gpu) = self.resident.get(&key(source.tile)).and_then(|resident| resident.gpu.as_ref()) else {
            return;
        };
        let layer = match layer_ref {
            LayerRef::Ground => &gpu.ground,
            LayerRef::Road(index) => &gpu.roads[index],
            LayerRef::Bridge => &gpu.bridge_overlay,
        };
        if spans.is_empty() || layer.styles.is_none() {
            return;
        }
        // The fills of a flattened ground take one depth: no rank step between their styles.
        let rank_step = if class == FlatTileClass::OpaqueFills && layer.is_flattened { 0.0 } else { depth_rank::LAYER_DEPTH_STEP };
        let (first_index, base_vertex) = (layer.first_index(), layer.base_vertex());
        let instance = self.record(context, source.tile, source.wrap, band_offset, rank_step, alpha_scale);
        for &(start, count) in spans {
            self.draws.push(Draw { class, tile: key(source.tile), layer: layer_ref, first_index: first_index + start, count, base_vertex, instance, stencil: source.stencil, relief: source.relief });
        }
    }

    /// Whether a source rises with the relief: a flattened ground drawn
    /// from its fills, or a far ring's picture. A ground in layers lies on
    /// the plane: its fills overlap and the relief's depth would cut them.
    fn rises(&self, tile: T, pictured: bool) -> bool {
        self.resident.get(&key(tile)).and_then(|resident| resident.gpu.as_ref()).is_some_and(|gpu| pictured || gpu.ground.is_flattened)
    }

    /// The cells a side a source's grid takes on the relief over its whole
    /// tile: a picture's as fine as its terrain and its picture show
    /// (`raster::relief_cells`), a flattened ground's the grid it is cut to.
    fn source_cells(tiles: &TileRelief, source: T, displacement: T, picture: Option<u32>) -> u32 {
        let cells = tiles.grid_cells(source.z);
        match picture {
            Some(size) => raster::relief_cells(cells, tiles.terrain_texels(source, displacement).unwrap_or(cells), size),
            None => cells,
        }
    }

    /// The relief's placement prepass (the web's `PlacementStencilSubsystem.encodeRelief`):
    /// the ground's depth, every point of it once from the placement the
    /// planner gave it, each square on its source's own grid lines as its
    /// ground is drawn, then every placement's mark on its whole square,
    /// coarse first, tested against that depth. `ground` is the frame's
    /// placements but the horizon backdrop, coarse first.
    ///
    /// Where the relief casts shadows, the first pass's squares are the
    /// terrain's casters too (`GroundReliefShadowCasterSubsystem`), a
    /// flattened ground's on a grid of at most `MAXIMUM_CASTER_CELLS`.
    fn record_relief_marks(&mut self, context: &FrameContext, ground: &[Placement], picture_sizes: &HashMap<TileKey, u32>) -> Result<(), VulkanError> {
        let render_map_size = context.view.presentation.flat.render_map_size;
        let casts = self.relief.as_ref().is_some_and(TileRelief::casts_shadows);
        // The cells a side of the source's grid over the square, and of its caster's: `None` on the plane.
        let mark = |subsystem: &mut FlatTilesSubsystem, source: T, wrap: i32, displacement: Option<T>, square: T, stencil: u32| -> Option<(ReliefBinding, u32)> {
            let picture = picture_sizes.get(&key(source)).copied();
            let raised = displacement.filter(|_| subsystem.rises(source, picture.is_some()));
            let relief = raised.and_then(|displacement| {
                let tiles = subsystem.relief.as_mut()?;
                let binding = tiles.bind(source, displacement, None, square, render_map_size)?;
                Some((binding, Self::source_cells(tiles, source, displacement, picture), picture.is_none()))
            });
            let cells = relief.map_or_else(|| grid_cells(square.z), |(_, cells, _)| relief::square_cells(cells, source.z, square.z));
            let instance = subsystem.record(context, square, wrap, 0.0, 0.0, 1.0);
            subsystem.relief_marks.push(ReliefMark { instance, stencil, cells, relief: relief.map(|(binding, _, _)| binding) });
            relief.map(|(binding, cells, vector)| (binding, relief::square_cells(if vector { cells.min(relief::MAXIMUM_CASTER_CELLS) } else { cells }, source.z, square.z)))
        };
        for (source, square) in relief::ground_squares(ground) {
            let caster = mark(self, source.tile, source.wrap, source.displacement, square.tile, 0);
            if let Some((relief, cells)) = caster.filter(|_| casts) {
                self.relief_casters.push(ReliefCaster { square: square.tile, wrap: square.wrap, cells, relief });
            }
        }
        self.relief_marks_start = self.relief_marks.len();
        let displacements = relief::displacements(ground);
        for placement in ground {
            let wrap = placement.place_in.wrap;
            let displacement = displacements.get(&(crate::relief::tile_key(placement.source), wrap)).copied().or(placement.displacement);
            mark(self, placement.source, wrap, displacement, placement.place_in.tile, stencil::reference(placement.source.z));
        }
        let mut cells: Vec<u32> = self.relief_marks.iter().map(|mark| mark.cells).chain(self.relief_casters.iter().map(|caster| caster.cells)).collect();
        cells.sort_unstable();
        cells.dedup();
        for cells in cells {
            self.ensure_grid(cells)?;
        }
        Ok(())
    }

    fn layer(&self, source: &Source, layer_ref: LayerRef) -> Option<&GpuGeometryLayer> {
        let gpu = self.resident.get(&key(source.tile))?.gpu.as_ref()?;
        Some(match layer_ref {
            LayerRef::Ground => &gpu.ground,
            LayerRef::Road(index) => &gpu.roads[index],
            LayerRef::Bridge => &gpu.bridge_overlay,
        })
    }

    /// The frame's draws over its placements, in the web's order.
    fn record_draws(&mut self, context: &FrameContext, placements: &[Placement]) -> Result<(), VulkanError> {
        self.records.clear();
        self.placement_draws.clear();
        self.draws.clear();
        self.relief_marks.clear();
        self.relief_marks_start = 0;
        self.relief_casters.clear();
        let zoom = context.planning_zoom as f32;
        let picture_sizes = picture_sizes(placements);
        let on_terrain = self.relief.as_ref().is_some_and(TileRelief::is_active);
        let render_map_size = context.view.presentation.flat.render_map_size;

        // The prepass: coarse squares first, so a finer mark lies over a
        // coarser one. On the relief only the horizon backdrop is marked so,
        // flat and under every other mark, and the rest on the raised ground.
        let mut ordered: Vec<&Placement> = placements.iter().collect();
        ordered.sort_by_key(|placement| placement.place_in.tile.z);
        for placement in &ordered {
            if on_terrain && placement.place_in.tile != HORIZON_BACKDROP_TILE {
                continue;
            }
            let instance = self.record(context, placement.place_in.tile, placement.place_in.wrap, 0.0, 0.0, 1.0);
            self.placement_draws.push((instance, stencil::reference(placement.source.z)));
        }
        if on_terrain {
            let ground: Vec<Placement> = ordered.iter().filter(|placement| placement.place_in.tile != HORIZON_BACKDROP_TILE).map(|&&placement| placement).collect();
            self.record_relief_marks(context, &ground, &picture_sizes)?;
        }

        // The unique sources, finest first, each with the finest terrain of its placements.
        let mut sources: Vec<Source> = Vec::new();
        for placement in placements {
            match sources.iter_mut().find(|source| source.tile == placement.source && source.wrap == placement.place_in.wrap) {
                Some(source) => {
                    source.draws_lines |= placement.rules.lines;
                    source.terrain = finer(source.terrain, placement.terrain);
                    source.displacement = finer(source.displacement, placement.displacement);
                }
                None => sources.push(Source {
                    tile: placement.source,
                    wrap: placement.place_in.wrap,
                    stencil: stencil::reference(placement.source.z),
                    draws_lines: placement.rules.lines,
                    raster: picture_sizes.get(&key(placement.source)).copied(),
                    terrain: placement.terrain,
                    displacement: placement.displacement,
                    relief: None,
                }),
            }
        }
        sources.sort_by_key(|source| std::cmp::Reverse(source.stencil));
        // A flattened source or a picture rises by its terrain once that is
        // in. A source drawn in layers stays on the plane.
        if on_terrain {
            for source in &mut sources {
                // The horizon backdrop lies flat under the relief.
                if source.tile == HORIZON_BACKDROP_TILE || !self.rises(source.tile, source.raster.is_some()) {
                    continue;
                }
                let Some(displacement) = source.displacement else { continue };
                source.relief = self.relief.as_mut().and_then(|relief| relief.bind(source.tile, displacement, source.terrain, source.tile, render_map_size));
            }
        }

        // A flattened ground's fills overlap nowhere: every run draws in the opaque pass.
        let is_opaque_fill = move |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS == 0 && (run.flags & RUN_FLATTENED != 0 || (run.flags & RUN_ALPHA_OPAQUE != 0 && style_fade_progress(run.zoom_fade, zoom) >= 1.0));
        let is_translucent_fill = move |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS == 0 && !is_opaque_fill(run);
        let is_lines = |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS != 0;

        for (class, filter) in [(FlatTileClass::OpaqueFills, &is_opaque_fill as &dyn Fn(&GroundStyleRun) -> bool), (FlatTileClass::Fills, &is_translucent_fill)] {
            for source in sources.iter().filter(|source| source.raster.is_none()) {
                let spans = self.layer(source, LayerRef::Ground).map(|layer| visible_run_spans(layer, zoom, filter)).unwrap_or_default();
                self.draw_layer(context, source, LayerRef::Ground, class, 0.0, &spans, 1.0);
            }
        }
        self.roads_start = self.draws.len();

        // The pictures, each on its tile's square, on the relief on a grid
        // of its own and the horizon backdrop under it at the frame's lowest terrain.
        let floor = if on_terrain { self.relief.as_ref().map_or(0.0, TileRelief::floor_lift) } else { 0.0 };
        for source in &sources {
            let Some(size) = source.raster else { continue };
            if self.assign_picture(source.tile, size, zoom)? {
                let instance = self.record(context, source.tile, source.wrap, 0.0, 0.0, 1.0);
                if source.tile == HORIZON_BACKDROP_TILE {
                    self.lift_record(instance, floor);
                }
                let cells = match (source.relief, source.displacement, &self.relief) {
                    (Some(_), Some(displacement), Some(tiles)) => Self::source_cells(tiles, source.tile, displacement, Some(size)),
                    _ => RASTER_GRID_CELLS,
                };
                self.raster_draws.push(RasterDraw { tile: key(source.tile), instance, stencil: source.stencil, cells, relief: source.relief });
            }
        }
        for index in 0..self.raster_draws.len() {
            self.ensure_grid(self.raster_draws[index].cells)?;
        }

        let lined: Vec<&Source> = sources.iter().filter(|source| source.draws_lines).collect();
        for &source in &lined {
            let spans = self.layer(source, LayerRef::Ground).map(|layer| visible_run_spans(layer, zoom, is_lines)).unwrap_or_default();
            self.draw_layer(context, source, LayerRef::Ground, FlatTileClass::Lines, depth_rank::CLASS_DEPTH_BAND, &spans, 1.0);
        }

        #[derive(Clone, Copy, PartialEq)]
        enum RoadPass {
            Opaque,
            Blended,
            Baked,
        }
        let mut road_draws: Vec<(usize, LayerRef, usize, RoadPass, u32, u32)> = Vec::new();
        for (structure, role, band) in depth_rank::layers_nearest_first() {
            let layer_ref = LayerRef::Road(structure * ROAD_ROLES + role);
            for (index, &source) in lined.iter().enumerate() {
                let Some(layer) = self.layer(source, layer_ref) else {
                    continue;
                };
                if layer.index_count == 0 {
                    continue;
                }
                let pass = if is_subdivided(source.tile.z) {
                    RoadPass::Baked
                } else {
                    match road_layer_pass(&layer.road_styles, zoom) {
                        RoadLayerPass::Hidden => continue,
                        RoadLayerPass::Opaque => RoadPass::Opaque,
                        RoadLayerPass::Blended => RoadPass::Blended,
                    }
                };
                let edge_start = layer.edge_line_index_start.unwrap_or(layer.index_count).min(layer.index_count);
                road_draws.push((index, layer_ref, band, pass, edge_start, layer.index_count));
            }
        }
        for opaque in [true, false] {
            for &(index, layer_ref, band, pass, edge_start, count) in &road_draws {
                if (pass == RoadPass::Opaque) != opaque {
                    continue;
                }
                let offset = depth_rank::depth_offset(band);
                if pass == RoadPass::Baked {
                    self.draw_layer(context, lined[index], layer_ref, FlatTileClass::Lines, offset, &[(0, count)], 1.0);
                } else {
                    let class = if pass == RoadPass::Opaque { FlatTileClass::RoadOpaque } else { FlatTileClass::RoadBlended };
                    let spans: &[(u32, u32)] = if edge_start > 0 { &[(0, edge_start)] } else { &[] };
                    self.draw_layer(context, lined[index], layer_ref, class, offset, spans, 1.0);
                }
            }
        }
        for &(index, layer_ref, band, pass, edge_start, count) in &road_draws {
            if pass != RoadPass::Baked && edge_start < count {
                self.draw_layer(context, lined[index], layer_ref, FlatTileClass::RoadEdgeLines, depth_rank::depth_offset(band), &[(edge_start, count - edge_start)], depth_rank::ROAD_EDGE_LINE_ALPHA);
            }
        }
        for &source in &lined {
            let count = self.layer(source, LayerRef::Bridge).map_or(0, |layer| layer.index_count);
            if count > 0 {
                self.draw_layer(context, source, LayerRef::Bridge, FlatTileClass::Lines, depth_rank::depth_offset(depth_rank::BRIDGE_OVERLAY_BAND), &[(0, count)], 1.0);
            }
        }
        Ok(())
    }

    /// Gives `tile` its picture of `size` texels, to be drawn first where
    /// it does not hold the tile's fills as the frame's zoom and colours
    /// show them. False for a tile with no ground, which has no picture.
    fn assign_picture(&mut self, tile: T, size: u32, zoom: f32) -> Result<bool, VulkanError> {
        let tile = key(tile);
        let Some(resident) = self.resident.get(&tile) else { return Ok(false) };
        let Some(ground) = resident.gpu.as_ref().map(|gpu| &gpu.ground).filter(|ground| ground.styles.is_some()) else { return Ok(false) };
        let contents = (resident.landed, raster::bake_signature(ground, zoom, self.raster_colors));
        let holds = self.raster_textures.assign(&self.raster, tile, size, contents)?;
        if !holds && !self.raster_bakes.iter().any(|bake| bake.tile == tile) {
            let spans = visible_run_spans(ground, zoom, |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS == 0);
            self.raster_bakes.push(RasterBake { tile, contents, spans });
        }
        Ok(true)
    }

    /// The far tiles' pictures, finest first, under the vector ground's
    /// depth: on their squares or on the sphere
    /// (`RasterTileSubsystem.encodeFlat`, `encodeSphere`).
    fn encode_raster(&self, pass: &mut Pass<'_>) {
        if self.raster_draws.is_empty() {
            return;
        }
        pass.set_group(0, &self.frame_group);
        pass.set_group(1, &self.draws_group);
        if self.sphere {
            pass.set_pipeline(self.raster.sphere(self.morph));
        }
        let mut bound = None;
        // The pipeline and the relief bound, a draw on the plane binding the relief's empty group.
        let mut raised: Option<Option<ReliefBinding>> = None;
        for draw in &self.raster_draws {
            let (Some(texture), Some(grid)) = (self.raster_textures.texture(draw.tile), self.grids.get(&draw.cells)) else { continue };
            if !self.sphere && raised != Some(draw.relief) {
                match draw.relief.and_then(|binding| Some((self.relief.as_ref()?, binding))) {
                    Some((tiles, binding)) => {
                        if !tiles.gpu.bind(pass, binding) {
                            continue;
                        }
                        if raised.is_none_or(|relief| relief.is_none()) {
                            pass.set_pipeline(&tiles.raster);
                        }
                    }
                    None => {
                        pass.set_group_at(3, &self.relief_group, 0);
                        if raised.is_none_or(|relief| relief.is_some()) {
                            pass.set_pipeline(&self.raster.flat);
                        }
                    }
                }
                raised = Some(draw.relief);
            }
            if bound != Some(draw.cells) {
                bound = Some(draw.cells);
                pass.set_vertex_buffer(0, &grid.vertices, 0);
                pass.set_index_buffer(&grid.indices, 0, grid.index_type);
            }
            pass.set_group(2, &texture.group);
            pass.set_stencil_reference(draw.stencil);
            pass.draw_indexed(0..grid.index_count, 0, draw.instance..draw.instance + 1);
        }
    }

    /// Draws the pictures the frame's far tiles lack, each in a pass of its
    /// own, and makes their smaller levels (`RasterTileSubsystem.prepareGPU`).
    fn bake_raster(&self, device: &Device, frame: &Frame) {
        for bake in &self.raster_bakes {
            let Some(texture) = self.raster_textures.texture(bake.tile) else { continue };
            let Some(gpu) = self.resident.get(&bake.tile).and_then(|resident| resident.gpu.as_ref()) else { continue };
            let Some(styles) = &gpu.ground.styles else { continue };
            {
                let mut pass = Pass::begin_side(device, frame, self.raster.pass(), &texture.targets, 0, self.raster_clear);
                if !bake.spans.is_empty() {
                    pass.set_pipeline(&self.raster.bake);
                    pass.set_group(0, &self.frame_group);
                    pass.set_group(1, styles);
                    pass.set_vertex_buffer(0, &gpu.buffer, 0);
                    pass.set_index_buffer(&gpu.buffer, 0, gpu.ground.index_type);
                    let (first_index, base_vertex) = (gpu.ground.first_index(), gpu.ground.base_vertex());
                    for &(start, count) in &bake.spans {
                        pass.draw_indexed(first_index + start..first_index + start + count, base_vertex, 0..1);
                    }
                }
            }
            texture.targets.image().record_levels(frame);
            self.raster_textures.drawn(bake.tile, bake.contents);
        }
    }

    /// The buildings of the frame on the plane (the Swift
    /// `BuildingExtrusionRenderSubsystem.update`): the building tiles over
    /// `targets` and what stands in for the ones on their way, each tile's
    /// rise in its record's z scale, the quarters in the camera's view. They
    /// stand from the buildings' zoom on, in the tiles of that zoom and
    /// finer. The others lie flat on the ground and cast nothing.
    fn record_buildings(&mut self, context: &FrameContext, targets: &[Slot], placements: &[Placement]) {
        self.building_draws.clear();
        self.caster_sources.clear();
        self.drawn_buildings.clear();
        self.stats.hidden_building_tiles = 0;
        let placed = self.building_tiles.place(targets, !self.sphere);
        // The models and Endure procedural tiles updated before the tiles: the buildings they stand in for go from the same frame.
        {
            let drawn_models = self.drawn_models.lock().expect("the drawn models");
            let replaced = self.replaced_buildings.lock().expect("the replaced buildings");
            self.hidden_buildings.update(&drawn_models, &replaced);
        }
        let camera_raises = context.planning_zoom >= self.extrusion.buildings_minimum_zoom;
        let coarsest = coarsest_raised_zoom(self.extrusion.buildings_minimum_zoom);
        let stands = |slot: &Slot, tile: &BuildingTile| camera_raises && slot.tile.z >= coarsest && !tile.is_flat;
        let standing: Vec<Slot> = placed.iter().filter(|(placement, tile)| stands(&placement.place_in, tile)).map(|(placement, _)| placement.place_in).collect();
        // A tile taking over the ground of standing buildings keeps their height.
        self.rise.advance(&standing, context.time_seconds, self.extrusion.rise_seconds, buildings::squares_overlap);
        let flat = &context.view.presentation.flat;
        // World units per metre along z for the depth cue: the tile zoom
        // cancels between the vertices' metres and the tile's matrix (the
        // style's anchor zoom of 16), so one constant serves every tile.
        let meters_to_world_z = (flat.render_map_size / (4096.0 * 65536.0)) as f32;
        let ceiling = buildings::standing_ceiling(flat.render_map_size);
        let mut roofs = FrameRoofs::default();
        let mut signature = std::collections::hash_map::DefaultHasher::new();
        // On the relief each tile's buildings stand on the terrain its ground rises by.
        let on_terrain = !self.sphere && self.relief.as_ref().is_some_and(TileRelief::is_active);
        for (placement, tile) in &placed {
            let slot = placement.place_in;
            let rise = stands(&slot, tile).then(|| self.rise.height_scale(&slot, context.time_seconds));
            // Suppress quarters covered by Endure procedural buildings at this zoom or any descendant zoom.
            let uncovered_quarters = self.hidden_buildings.procedural_uncovered_quarters(slot.tile, placement.quarters);
            if uncovered_quarters == 0 {
                self.stats.hidden_building_tiles += 1;
                continue;
            }
            // Without the buildings a drawn model stands in for (`hidden_buildings`).
            let indices = self.hidden_buildings.indices(&self.device, tile);
            self.stats.hidden_building_tiles += usize::from(!matches!(indices, HiddenIndices::Whole) || uncovered_quarters != placement.quarters);
            if matches!(indices, HiddenIndices::Nothing) {
                continue;
            }
            // The roofs' labels stand on every uncovered quarter the tile draws, in view or not.
            let effective_placement = BuildingPlacement { place_in: slot, quarters: uncovered_quarters };
            roofs.coverage.add(&effective_placement, tile.id, &tile.roofs, rise.unwrap_or(0.0) as f32);
            (tile.id, uncovered_quarters, rise.unwrap_or(0.0).to_bits()).hash(&mut signature);
            let displacement = if on_terrain { building_displacement(placements, slot) } else { None };
            let lifts = match (displacement, &mut self.relief) {
                (Some(displacement), Some(tiles)) => tiles.building_lifts(tile.id, slot.tile, displacement, &tile.anchors),
                _ => None,
            };
            let [ox, oy, size] = flat.tile_origin_and_size(slot.tile.x, slot.tile.y, slot.tile.z, slot.wrap);
            // On the relief the buildings stand between their lowest and their highest lift.
            let heights = lifts.and_then(|key| self.relief.as_ref()?.lift_span(&key)).map_or([0.0, ceiling], |[low, high]| [low.min(0.0), high.max(0.0) + ceiling]);
            let quarters = buildings::visible_quarters(&context.view.camera.projection_view, ox, oy, size, heights, uncovered_quarters, tile.by_quarters());
            let height_scale = rise.unwrap_or(0.0).max(buildings::FLAT_HEIGHT_SCALE);
            let place = self.drawn_buildings.len();
            self.drawn_buildings.push(DrawnBuildings { tile: tile.clone(), indices });
            // Out of view it may still cast into it.
            if rise.is_some() {
                self.caster_sources.push(CasterSource { buildings: place, wrap: slot.wrap, square: [ox, oy, size], z_scale: size / 4096.0 * height_scale, quarters: uncovered_quarters, lifts, heights });
            }
            if quarters == 0 {
                continue;
            }
            let scale = (size / 4096.0) as f32;
            let z_scale = scale * height_scale as f32;
            // A tile lying flat has no height to shade by.
            let depth_cue = if rise.is_some() { meters_to_world_z } else { 0.0 };
            let values: [f32; 20] = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, z_scale, 0.0, ox as f32, oy as f32, 0.0, 1.0, depth_cue, z_scale, 0.0, 0.0];
            let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
            for value in values {
                self.records.extend_from_slice(&value.to_le_bytes());
            }
            self.building_draws.push(BuildingDraw { buildings: place, quarters, instance, stencil: stencil::reference(slot.tile.z) | stencil::SURFACE_MASK_BIT, lifts });
        }
        roofs.signature = signature.finish();
        self.stats.buildings = standing.len();
        let tiles = self.building_tiles.stats();
        (self.stats.building_tiles, self.stats.pending_building_tiles) = (tiles.drawn, tiles.pending);
        *self.standing_buildings.lock().expect("the standing buildings") = standing.into_iter().filter_map(|square| Some(StandingBuildings { square, since: self.rise.start_time(&square)? })).collect();
        *self.roofs.lock().expect("the roofs") = Arc::new(roofs);
    }

    /// The trees of the frame's placements on the plane (the Swift
    /// `TreeRenderSubsystem.update`): the tiles with trees from the trees'
    /// zoom, each tile's rise, its trees off the buildings the frame draws,
    /// the quarters in the camera's view, thinned below the full-density
    /// zoom, a draw for each kind the tile stands. None without a model, off
    /// the trees' zoom and on the globe, and the rise forgets them.
    fn record_trees(&mut self, context: &FrameContext, placements: &[Placement]) {
        self.tree_draws.clear();
        self.tree_slots.clear();
        self.stats.trees = 0;
        if self.tree_models.is_empty() {
            return;
        }
        let resident = &self.resident;
        self.tree_clearance.retain(|tile, landed| resident.get(&tile).is_some_and(|held| held.landed == landed));
        let settings = self.tree_settings;
        let zoom = context.planning_zoom;
        let is_raised = settings.is_enabled && !self.sphere && zoom >= settings.minimum_zoom;
        let deepest = self.loader.max_zoom().map_or(buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from);
        let floor = tree_coverage::minimum_draw_zoom(settings.minimum_zoom, deepest);
        let sources: Vec<TreeSource> = if is_raised {
            placements
                .iter()
                .filter_map(|placement| {
                    let trees = self.resident.get(&key(placement.source))?.gpu.as_ref()?.trees.as_ref()?;
                    Some(TreeSource { square: Slot { tile: placement.source, wrap: placement.place_in.wrap }, by_quarters: trees.quarter_starts.len() == buildings::QUARTER_COUNT + 1 })
                })
                .collect()
        } else {
            Vec::new()
        };
        let planned = tree_coverage::plan(&sources, floor);
        let keys: Vec<Slot> = planned.iter().map(|placement| placement.square).collect();
        self.tree_rise.advance(&keys, context.time_seconds, self.extrusion.rise_seconds, buildings::squares_overlap);
        // All of a tile's trees from the full-density zoom, halving with every zoom below it.
        let density = 2f64.powf(zoom - settings.full_density_zoom).min(1.0) as f32;
        self.tree_level = if zoom >= settings.near_detail_zoom { 0 } else { 1 };
        let roofs = self.roofs.lock().expect("the roofs").clone();
        let flat = &context.view.presentation.flat;
        let ceiling = buildings::standing_ceiling(flat.render_map_size);
        let (footprints, footprints_version, endure_covered_z15, endure_sparse_footprints, endure_tree_version) = {
            let rb = self.replaced_buildings.lock().expect("the replaced buildings");
            (
                rb.model_footprints.clone(),
                rb.footprints_version,
                rb.endure_tree_covered_z15_tiles.clone(),
                rb.endure_tree_sparse_footprints.clone(),
                rb.endure_tree_suppression_version,
            )
        };
        if footprints.is_empty() && endure_sparse_footprints.is_empty() {
            self.filtered_trees.clear();
        } else {
            let resident = &self.resident;
            self.filtered_trees.retain(|&(tile, landed), _| resident.get(&tile).is_some_and(|held| held.landed == landed));
        }
        for placement in planned {
            let Slot { tile, wrap } = placement.square;
            let rise = self.tree_rise.height_scale(&placement.square, context.time_seconds);
            if rise <= 0.0 {
                continue;
            }
            // G3 O(1) fast path: skip whole z >= 15 tile covered by dense Endure CHM trees (`>= 30` trees).
            if tile.z >= crate::endure::ENDURE_TREE_SUPPRESSION_MIN_ZOOM && !endure_covered_z15.is_empty() {
                let shift = (tile.z - 15) as u32;
                if shift < 31 && endure_covered_z15.contains(&(15, tile.x >> shift, tile.y >> shift)) {
                    continue;
                }
            }
            let tile_key = key(tile);
            let Some((gpu, geometry, landed)) = self.resident.get(&tile_key).and_then(|resident| {
                let gpu = resident.gpu.as_ref()?;
                Some((gpu, gpu.trees.as_ref()?, resident.landed))
            }) else {
                continue;
            };
            let [ox, oy, size] = flat.tile_origin_and_size(tile.x, tile.y, tile.z, wrap);
            let quarters = buildings::visible_quarters(&context.view.camera.projection_view, ox, oy, size, [0.0, ceiling], placement.quarters, geometry.quarter_starts.len() == buildings::QUARTER_COUNT + 1);
            if quarters == 0 {
                continue;
            }
            let Some(cleared) = self.tree_clearance.trees(&self.device, tile, landed, &gpu.buffer, geometry, &roofs.coverage) else { continue };
            let needs_filter = !footprints.is_empty()
                || (tile.z >= crate::endure::ENDURE_TREE_SUPPRESSION_MIN_ZOOM && !endure_sparse_footprints.is_empty());
            let standing = if !needs_filter {
                cleared
            } else {
                let cache_key = (tile_key, landed);
                let source_raw = vk::Handle::as_raw(cleared.buffer.raw());
                let source_offset = cleared.byte_offset;
                let needs_rebuild = self.filtered_trees.get(&cache_key).is_none_or(|entry| {
                    entry.version != footprints_version
                        || entry.endure_version != endure_tree_version
                        || entry.source_raw != source_raw
                        || entry.source_offset != source_offset
                });
                if needs_rebuild {
                    let raw = cleared.buffer.bytes(cleared.byte_offset, u64::from(cleared.count) * trees::TREE_INSTANCE_STRIDE);
                    let filtered = trees::filter_tree_instances_with_endure_suppression(
                        tile.z,
                        tile.x,
                        tile.y,
                        &raw,
                        cleared.count,
                        &cleared.quarter_starts,
                        &footprints,
                        &endure_covered_z15,
                        &endure_sparse_footprints,
                    )
                    .map(|(bytes, kept_count, kept_quarters)| {
                        if kept_count == 0 {
                            None
                        } else {
                            let name = format!("filtered trees {}/{}/{}", tile.z, tile.x, tile.y);
                            Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::VERTEX_BUFFER, &bytes)
                                .map_err(|error| log::error!("{name}: {error}"))
                                .ok()
                                .map(|buffer| trees::StandingTrees { buffer, byte_offset: 0, count: kept_count, quarter_starts: kept_quarters })
                        }
                    });
                    self.filtered_trees.insert(
                        cache_key,
                        FilteredTreesEntry { version: footprints_version, endure_version: endure_tree_version, source_raw, source_offset, filtered },
                    );
                }
                match self.filtered_trees.get(&cache_key).and_then(|entry| entry.filtered.as_ref()) {
                    None => cleared,
                    Some(None) => continue,
                    Some(Some(filtered)) => filtered.clone(),
                }
            };
            let ranges = trees::instance_ranges(standing.count, &standing.quarter_starts, quarters, density);
            if ranges.is_empty() {
                continue;
            }
            let ground = TreeGround { origin: [ox, oy], size, rise };
            let mut stands_any = false;
            for (kind, share, model) in self.tree_models.stands(tile) {
                stands_any = true;
                let slot = self.tree_draws.len() as u32;
                self.tree_slots.extend_from_slice(&trees::tree_tile_bytes(ground, share, &model.contents, &self.tree_palettes[kind as usize], zoom));
                self.tree_slots.resize((slot as usize + 1) * trees::TREE_TILE_SLOT_BYTES as usize, 0);
                self.tree_draws.push(TreeDraw { kind, slot, buffer: standing.buffer.clone(), byte_offset: standing.byte_offset, ranges: ranges.clone(), stencil: stencil::reference(tile.z) | stencil::SURFACE_MASK_BIT });
            }
            if stands_any {
                self.stats.trees += ranges.iter().map(|(start, end)| (end - start) as usize).sum::<usize>();
            }
        }
        // A model is bound once for all its draws.
        self.tree_draws.sort_by_key(|draw| draw.kind as usize);
    }

    /// The trees' draws' uniforms and their frame, once a frame.
    fn write_trees(&mut self, frame: &Frame) -> Result<(), VulkanError> {
        if self.tree_draws.is_empty() {
            return Ok(());
        }
        let slots = self.tree_draws.len() as u64;
        if slots * trees::TREE_TILE_SLOT_BYTES > self.tree_tiles.size() {
            (self.tree_tiles, self.tree_tiles_group) = tree_tiles(&self.device, &self.tree_tile_layout, slots.next_power_of_two())?;
        }
        frame.write(&self.tree_tiles, 0, &self.tree_slots);
        frame.write(&self.tree_frame_buffer, 0, &trees::tree_frame_bytes(self.light.direction));
        Ok(())
    }

    /// The trees into the world pass after the buildings.
    fn encode_trees(&self, pass: &mut Pass<'_>) {
        self.encode_tree_models(pass, &self.tree_pipeline, true);
    }

    /// The trees' shadows into the ground's mask, after its own triangle.
    /// The mask's pass is recorded in a frame with shadows alone.
    fn encode_tree_shadows(&self, pass: &mut Pass<'_>) {
        self.encode_tree_models(pass, &self.tree_shadow_pipeline, false);
    }

    /// Each kind's model at the frame's level, instanced over each run of a
    /// tile's trees, in the tile's stencil where the pass has one.
    fn encode_tree_models(&self, pass: &mut Pass<'_>, pipeline: &Pipeline, has_stencil: bool) {
        if self.tree_draws.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_group(0, &self.standing_group);
        let mut bound = None;
        for draw in &self.tree_draws {
            let Some(model) = self.tree_models.mesh(draw.kind) else { continue };
            let level = model.contents.level(self.tree_level);
            if bound != Some(draw.kind) {
                bound = Some(draw.kind);
                pass.set_vertex_buffer(0, &model.buffer, u64::from(level.vertex_offset));
                pass.set_index_buffer(&model.buffer, u64::from(level.index_offset), vk::IndexType::UINT16);
            }
            pass.set_group_at(1, &self.tree_tiles_group, draw.slot * trees::TREE_TILE_SLOT_BYTES as u32);
            if has_stencil {
                pass.set_stencil_reference(draw.stencil);
            }
            pass.set_vertex_buffer(1, &draw.buffer, draw.byte_offset);
            for &(start, end) in &draw.ranges {
                pass.draw_indexed(0..level.index_count, 0, start..end);
            }
        }
    }
    /// The buildings into the light's windows (`BuildingExtrusionSubsystem.drawCasters`):
    /// each window's draws of what stands in its square, by a record whose
    /// matrix is the light's times the tile's, composed in doubles. With
    /// nothing that casts the frame has no shadows.
    ///
    /// Where the relief casts, its squares (`record_relief_marks`) cast
    /// into every window too, each by the light's matrix times the square's
    /// and the light's z column, which a lift in world units moves it by.
    fn record_casters(&mut self, context: &FrameContext) {
        self.caster_draws.iter_mut().for_each(Vec::clear);
        self.relief_caster_draws.iter_mut().for_each(Vec::clear);
        self.caster_passes = [None; 2];
        let Some(shadows) = context.shadows else { return };
        let flat = &context.view.presentation.flat;
        // What the terrain casts from, and what the buildings' lifts stand them at.
        let on_terrain = self.relief.as_ref().filter(|tiles| tiles.is_active());
        let relief_signature = on_terrain.map(|tiles| (tiles.shadow_signature(), tiles.lift_signature()));
        for (slot, (window, draws)) in [Some(&shadows.near), shadows.far.as_ref()].into_iter().zip(&mut self.caster_draws).enumerate() {
            let Some(window) = window else { continue };
            let mut contents = std::collections::hash_map::DefaultHasher::new();
            relief_signature.hash(&mut contents);
            for source in &self.caster_sources {
                let [ox, oy, size] = source.square;
                let buildings = &self.drawn_buildings[source.buildings];
                // What lies outside the window's square in the light's view casts outside it too.
                let quarters = buildings::visible_quarters(&window.light_projection_view, ox, oy, size, source.heights, source.quarters, buildings.tile.by_quarters());
                if quarters == 0 {
                    continue;
                }
                let scale = size / 4096.0;
                let model = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, source.z_scale, 0.0, ox, oy, 0.0, 1.0];
                let composed = matrix::multiply(&window.light_projection_view, &model);
                let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
                // The plain model's z scale after the matrix: a lift in world units rises by it.
                for value in composed.iter().copied().chain([0.0, source.z_scale, 0.0, 0.0]) {
                    self.records.extend_from_slice(&(value as f32).to_le_bytes());
                }
                draws.push((source.buildings, quarters, instance, source.lifts));
                (buildings.tile.id, source.wrap, quarters, source.z_scale.to_bits(), source.lifts.is_some()).hash(&mut contents);
                // A building a model stands in for casts no more.
                buildings.indices.name().hash(&mut contents);
            }
            let light = &window.light_projection_view;
            for caster in &self.relief_casters {
                let [ox, oy, size] = flat.tile_origin_and_size(caster.square.x, caster.square.y, caster.square.z, caster.wrap);
                let scale = size / 4096.0;
                let model = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, ox, oy, 0.0, 1.0];
                let composed = matrix::multiply(light, &model);
                let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
                for value in composed.iter().chain(&light[8..12]) {
                    self.records.extend_from_slice(&(*value as f32).to_le_bytes());
                }
                self.relief_caster_draws[slot].push((instance, caster.cells, caster.relief));
                (caster.square.z, caster.square.x, caster.square.y, caster.wrap, caster.cells).hash(&mut contents);
            }
            for other in &self.other_casters {
                let other = other.lock().expect("the other casters");
                if other.casts[slot] {
                    other.contents[slot].hash(&mut contents);
                }
            }
            let contents = (shadows.fits[slot], contents.finish());
            let held = *self.caster_maps[slot].lock().expect("the window's map");
            self.caster_passes[slot] = (held != Some(contents)).then_some(contents);
        }
    }

    /// Whether the frame has shadows: the light has its windows and something casts.
    fn casts_shadows(&self) -> bool {
        self.caster_draws.iter().any(|draws| !draws.is_empty()) || !self.relief_casters.is_empty() || self.other_casters.iter().any(|other| other.lock().expect("the other casters").casts != [false; 2])
    }

    /// What casts into a window of the light, both faces, one draw a run of quarters.
    fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        // Recorded, the pass leaves the map with the frame's casters, were there none.
        *self.caster_maps[window].lock().expect("the window's map") = self.caster_passes[window];
        let draws = &self.caster_draws[window];
        if draws.is_empty() && self.relief_caster_draws[window].is_empty() {
            return;
        }
        pass.set_group(1, &self.draws_group);
        // On the plane every draw binds the empty lifts, on the relief each its own.
        let mut lifted: Option<Option<LiftKey>> = None;
        for &(buildings, quarters, instance, lifts) in draws {
            if !self.bind_lifts(pass, &mut lifted, lifts, true) {
                continue;
            }
            self.drawn_buildings[buildings].draw(pass, quarters, instance);
        }
        self.encode_relief_casters(pass, window);
    }

    /// The terrain into a window of the light, each square on its grid raised by its relief.
    fn encode_relief_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let draws = &self.relief_caster_draws[window];
        let Some(tiles) = self.relief.as_ref().filter(|_| !draws.is_empty()) else { return };
        pass.set_pipeline(&tiles.casters);
        pass.set_group(1, &self.draws_group);
        let (mut relief, mut grid_bound) = (None, None);
        for &(instance, cells, binding) in draws {
            let Some(grid) = self.grids.get(&cells) else { continue };
            if relief != Some(binding) {
                if !tiles.gpu.bind(pass, binding) {
                    continue;
                }
                relief = Some(binding);
            }
            if grid_bound != Some(cells) {
                grid_bound = Some(cells);
                pass.set_vertex_buffer(0, &grid.vertices, 0);
                pass.set_index_buffer(&grid.indices, 0, grid.index_type);
            }
            pass.draw_indexed(0..grid.index_count, 0, instance..instance + 1);
        }
    }

    /// Binds a draw's lifts at group 3 and the buildings' pipeline that
    /// reads them, the casters' with `casters`, when they are not the ones
    /// bound (`lifted`): the relief's variant over a tile's own lifts, the
    /// plane's over the empty ones. False for lifts whose group is gone.
    fn bind_lifts(&self, pass: &mut Pass<'_>, lifted: &mut Option<Option<LiftKey>>, lifts: Option<LiftKey>, casters: bool) -> bool {
        if *lifted == Some(lifts) {
            return true;
        }
        let was_raised = lifted.map(|bound| bound.is_some());
        match lifts.and_then(|lifts| Some((self.relief.as_ref()?, lifts))) {
            Some((tiles, lifts)) => {
                let Some(group) = tiles.lifts_group(&lifts) else { return false };
                pass.set_group(3, group);
                if was_raised != Some(true) {
                    pass.set_pipeline(if casters { &tiles.building_casters } else { &tiles.buildings });
                }
            }
            None => {
                pass.set_group(3, &self.empty_lifts);
                if was_raised != Some(false) {
                    pass.set_pipeline(if casters { &self.caster_pipeline } else { &self.building_pipeline });
                }
            }
        }
        *lifted = Some(lifts);
        true
    }

    /// The buildings into the world pass, one draw a run of quarters, back faces culled.
    fn encode_buildings(&self, pass: &mut Pass<'_>) {
        if self.building_draws.is_empty() {
            return;
        }
        pass.set_group(0, &self.standing_group);
        pass.set_group(1, &self.draws_group);
        let mut lifted: Option<Option<LiftKey>> = None;
        for draw in &self.building_draws {
            let buildings = &self.drawn_buildings[draw.buildings];
            if !self.bind_lifts(pass, &mut lifted, draw.lifts, false) {
                continue;
            }
            pass.set_group(2, &buildings.tile.styles);
            pass.set_stencil_reference(draw.stencil);
            buildings.draw(pass, draw.quarters, draw.instance);
        }
    }

    /// One sphere draw record: the tile's place in the world uv in the first
    /// row, the dash scale in the last float (`writeDraw`). The rest of the
    /// plane's 80 bytes is not read on the sphere.
    fn record_sphere(&mut self, tile: T, dash: f32) -> u32 {
        let mut values = [0.0f32; 20];
        values[..4].copy_from_slice(&globe::surface_tile(tile.z, tile.x, tile.y));
        values[19] = dash;
        let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
        for value in values {
            self.records.extend_from_slice(&value.to_le_bytes());
        }
        instance
    }

    /// The frame's draws on the globe (`GlobeVectorSurfaceDrawer.draw` and
    /// the prepass's `encodeSphere`): every placement's grid marked, then
    /// every unique source's ground, finest first, class by class.
    fn record_sphere_draws(&mut self, context: &FrameContext, placements: &[Placement]) -> Result<(), VulkanError> {
        self.records.clear();
        self.placement_draws.clear();
        self.draws.clear();
        self.roads_start = 0;
        self.sphere_marks.clear();
        self.sphere_draws.clear();
        let zoom = context.planning_zoom as f32;

        // Coarse grids first, so a finer mark lies over a coarser one.
        let mut ordered: Vec<&Placement> = placements.iter().collect();
        ordered.sort_by_key(|placement| placement.place_in.tile.z);
        for placement in ordered {
            let tile = placement.place_in.tile;
            let instance = self.record_sphere(tile, 0.0);
            self.sphere_marks.push((instance, stencil::reference(placement.source.z), grid_cells(tile.z)));
        }

        // The unique sources, finest first; a source draws its lines where some placement of it does.
        let mut sources: Vec<(T, bool)> = Vec::new();
        for placement in placements {
            match sources.iter_mut().find(|(tile, _)| *tile == placement.source) {
                Some(source) => source.1 |= placement.rules.lines,
                None => sources.push((placement.source, placement.rules.lines)),
            }
        }
        sources.sort_by_key(|(tile, _)| std::cmp::Reverse(tile.z));
        // One record a source serves every class: its place and dash scale do not change between them.
        let render_map_size = context.view.presentation.flat.render_map_size;
        let mut records = HashMap::new();
        for &(tile, _) in &sources {
            let source_tile_world_size = render_map_size / 2f64.powi(tile.z);
            let dash = globe::coarse_tile_dash_scale(tile.z) * context.pixels_per_point * line_dash_units_per_pixel(source_tile_world_size, context.draw_height as f64);
            records.insert(key(tile), self.record_sphere(tile, dash as f32));
        }

        let is_lines = |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS != 0;
        let is_opaque_fill = move |run: &GroundStyleRun| !is_lines(run) && run.flags & RUN_ALPHA_OPAQUE != 0 && style_fade_progress(run.zoom_fade, zoom) >= 1.0;
        let is_translucent_fill = move |run: &GroundStyleRun| !is_lines(run) && !is_opaque_fill(run);
        let is_visible_ribbon = move |run: &GroundStyleRun| is_lines(run) && style_fade_progress(run.zoom_fade, zoom) > 0.0;
        fn ground(resident: &HashMap<TileKey, Resident>, tile: T) -> Option<&GpuGeometryLayer> {
            resident.get(&key(tile)).and_then(|resident| resident.gpu.as_ref()).map(|gpu| &gpu.ground).filter(|layer| layer.styles.is_some())
        }

        // The pictures, each on its tile's grid. Their fills are not drawn.
        let picture_sizes = picture_sizes(placements);
        let mut pictured = std::collections::HashSet::new();
        for &(tile, _) in &sources {
            let Some(&size) = picture_sizes.get(&key(tile)) else { continue };
            if self.assign_picture(tile, size, zoom)? {
                pictured.insert(key(tile));
                self.raster_draws.push(RasterDraw { tile: key(tile), instance: records[&key(tile)], stencil: stencil::reference(tile.z), relief: None, cells: grid_cells(tile.z) });
            }
        }

        let mut draws: Vec<SphereDraw> = Vec::new();
        let mut push = |class: SphereTileClass, tile: T, layer: &GpuGeometryLayer, spans: Vec<(u32, u32)>| {
            let (first_index, base_vertex) = (layer.first_index(), layer.base_vertex());
            for (start, count) in spans {
                draws.push(SphereDraw { class, tile: key(tile), first_index: first_index + start, count, base_vertex, instance: records[&key(tile)], stencil: stencil::reference(tile.z) });
            }
        };
        for (class, filter) in [(SphereTileClass::OpaqueFills, &is_opaque_fill as &dyn Fn(&GroundStyleRun) -> bool), (SphereTileClass::Fills, &is_translucent_fill)] {
            for &(tile, _) in sources.iter().filter(|(tile, _)| !pictured.contains(&key(*tile))) {
                if let Some(layer) = ground(&self.resident, tile) {
                    push(class, tile, layer, visible_run_spans(layer, zoom, filter));
                }
            }
        }
        // The second ribbon draw is paid only where a veiled stroke is on screen.
        let lined: Vec<T> = sources.iter().filter(|(_, lines)| *lines).map(|(tile, _)| *tile).collect();
        let veiled = lined.iter().filter_map(|&tile| ground(&self.resident, tile)).any(|layer| layer.runs.iter().any(|run| run.flags & RUN_SPHERE_VEILED != 0 && is_visible_ribbon(run)));
        if veiled {
            for &tile in &lined {
                if let Some(layer) = ground(&self.resident, tile) {
                    push(SphereTileClass::RibbonCores, tile, layer, highest_rank_first_spans(layer, is_visible_ribbon));
                }
            }
        }
        let ribbons = if veiled { SphereTileClass::RibbonFeathers } else { SphereTileClass::Ribbons };
        for &tile in &lined {
            if let Some(layer) = ground(&self.resident, tile) {
                push(ribbons, tile, layer, visible_run_spans(layer, zoom, is_lines));
            }
        }
        self.sphere_draws = draws;
        Ok(())
    }

    /// The grid of `cells` cells a side, made the first time it is asked for.
    fn ensure_grid(&mut self, cells: u32) -> Result<(), VulkanError> {
        if let std::collections::hash_map::Entry::Vacant(entry) = self.grids.entry(cells) {
            let (vertices, indices) = grid_geometry(cells);
            entry.insert(GridMesh::new(&self.device, "globe grid", &vertices, &indices, if cells <= 255 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 })?);
        }
        Ok(())
    }

    fn encode_sphere_marks(&self, pass: &mut Pass<'_>) {
        if self.sphere_marks.is_empty() {
            return;
        }
        pass.set_pipeline(self.pipelines.sphere_placement(self.morph));
        pass.set_group(0, &self.frame_group);
        pass.set_group(1, &self.draws_group);
        let mut bound = None;
        for &(instance, reference, cells) in &self.sphere_marks {
            let Some(grid) = self.grids.get(&cells) else { continue };
            if bound != Some(cells) {
                bound = Some(cells);
                pass.set_vertex_buffer(0, &grid.vertices, 0);
                pass.set_index_buffer(&grid.indices, 0, grid.index_type);
            }
            pass.set_stencil_reference(reference);
            pass.draw_indexed(0..grid.index_count, 0, instance..instance + 1);
        }
    }

    fn encode_caps(&self, pass: &mut Pass<'_>) {
        let Some(records) = self.cap_records else { return };
        pass.set_pipeline(&self.pipelines.globe_cap);
        pass.set_group(0, &self.frame_group);
        pass.set_group(1, &self.draws_group);
        for (cap, instance) in self.caps.iter().zip(records) {
            pass.set_vertex_buffer(0, &cap.vertices, 0);
            pass.set_index_buffer(&cap.indices, 0, cap.index_type);
            pass.draw_indexed(0..cap.index_count, 0, instance..instance + 1);
        }
    }

    fn encode_sphere_draws(&self, pass: &mut Pass<'_>) {
        if self.sphere_draws.is_empty() {
            return;
        }
        pass.set_group(0, &self.frame_group);
        pass.set_group(1, &self.draws_group);
        let (mut class, mut source, mut reference) = (None, None, None);
        for draw in &self.sphere_draws {
            let Some(gpu) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()) else { continue };
            let Some(styles) = &gpu.ground.styles else { continue };
            if class != Some(draw.class) {
                class = Some(draw.class);
                pass.set_pipeline(self.pipelines.sphere(draw.class, self.morph));
            }
            if source != Some(draw.tile) {
                source = Some(draw.tile);
                pass.set_group(2, styles);
                pass.set_vertex_buffer(0, &gpu.buffer, 0);
                pass.set_index_buffer(&gpu.buffer, 0, gpu.ground.index_type);
            }
            // The tile-priority reference, the source's zoom: every class tests equal to the planner's marks.
            if reference != Some(draw.stencil) {
                reference = Some(draw.stencil);
                pass.set_stencil_reference(draw.stencil);
            }
            pass.draw_indexed(draw.first_index..draw.first_index + draw.count, draw.base_vertex, draw.instance..draw.instance + 1);
        }
    }

    /// The relief's prepass (`record_relief_marks`), and the depth back to the far plane after it.
    fn encode_relief_marks(&self, pass: &mut Pass<'_>) {
        let Some(tiles) = self.relief.as_ref().filter(|_| !self.relief_marks.is_empty()) else { return };
        let pipelines = &tiles.pipelines;
        pass.set_group(0, &self.frame_group);
        pass.set_group(1, &self.draws_group);
        let mut selected = None;
        let mut relief = None;
        let mut grid_bound = None;
        for (index, mark) in self.relief_marks.iter().enumerate() {
            let Some(grid) = self.grids.get(&mark.cells) else { continue };
            let marks = index >= self.relief_marks_start;
            if relief != Some(mark.relief) {
                match mark.relief {
                    Some(binding) => {
                        if !tiles.gpu.bind(pass, binding) {
                            continue;
                        }
                    }
                    None => pass.set_group_at(3, &self.relief_group, 0),
                }
                relief = Some(mark.relief);
            }
            let phase = (marks, mark.relief.is_some());
            if selected != Some(phase) {
                selected = Some(phase);
                pass.set_pipeline(match phase {
                    (false, true) => &pipelines.ground_depth,
                    (false, false) => &pipelines.flat_ground_depth,
                    (true, true) => &pipelines.marks,
                    (true, false) => &pipelines.flat_marks,
                });
            }
            if grid_bound != Some(mark.cells) {
                grid_bound = Some(mark.cells);
                pass.set_vertex_buffer(0, &grid.vertices, 0);
                pass.set_index_buffer(&grid.indices, 0, grid.index_type);
            }
            if marks {
                pass.set_stencil_reference(mark.stencil);
            }
            pass.draw_indexed(0..grid.index_count, 0, mark.instance..mark.instance + 1);
        }
        // The depth was the marks' to test against: the ground passes meet the cleared far plane.
        pass.set_pipeline(&pipelines.depth_reset);
        pass.draw(0..3, 0..1);
    }

    fn encode_draws(&self, pass: &mut Pass<'_>, draws: &[Draw]) {
        if draws.is_empty() {
            return;
        }
        pass.set_group(0, &self.frame_group);
        pass.set_group(1, &self.draws_group);
        // A draw on the plane binds the relief's empty group, one on the relief its own over it.
        pass.set_group_at(3, &self.relief_group, 0);
        let mut relief: Option<ReliefBinding> = None;
        let mut class = None;
        let mut styles: Option<(TileKey, LayerRef)> = None;
        let mut buffer: Option<(TileKey, vk::IndexType)> = None;
        let mut reference = None;
        for draw in draws {
            let Some(gpu) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()) else {
                continue;
            };
            let layer = match draw.layer {
                LayerRef::Ground => &gpu.ground,
                LayerRef::Road(index) => &gpu.roads[index],
                LayerRef::Bridge => &gpu.bridge_overlay,
            };
            let Some(group) = &layer.styles else { continue };
            let raised = draw.relief.and_then(|binding| Some((self.relief.as_ref()?, binding)));
            if relief != draw.relief {
                match raised {
                    Some((tiles, binding)) => {
                        if !tiles.gpu.bind(pass, binding) {
                            continue;
                        }
                    }
                    None => pass.set_group_at(3, &self.relief_group, 0),
                }
                relief = draw.relief;
            }
            if class != Some((draw.class, relief.is_some())) {
                class = Some((draw.class, relief.is_some()));
                pass.set_pipeline(match raised {
                    Some((tiles, _)) => tiles.pipelines.pipeline(draw.class),
                    None => self.pipelines.pipeline(draw.class),
                });
            }
            if styles != Some((draw.tile, draw.layer)) {
                styles = Some((draw.tile, draw.layer));
                pass.set_group(2, group);
            }
            // The tile's whole arena is bound once: a layer is reached by its first vertex and first index.
            if buffer != Some((draw.tile, layer.index_type)) {
                if buffer.map(|bound| bound.0) != Some(draw.tile) {
                    pass.set_vertex_buffer(0, &gpu.buffer, 0);
                }
                pass.set_index_buffer(&gpu.buffer, 0, layer.index_type);
                buffer = Some((draw.tile, layer.index_type));
            }
            if reference != Some(draw.stencil) {
                reference = Some(draw.stencil);
                pass.set_stencil_reference(draw.stencil);
            }
            pass.draw_indexed(draw.first_index..draw.first_index + draw.count, draw.base_vertex, draw.instance..draw.instance + 1);
        }
    }
}

/// The finer of two terrain tiles, either missing.
fn finer(known: Option<T>, other: Option<T>) -> Option<T> {
    match (known, other) {
        (Some(known), Some(other)) if other.z > known.z => Some(other),
        (None, other) => other,
        (known, _) => known,
    }
}

/// The flat map's horizon backdrop (the web's `TileWorkingSet.horizonBackdrops`):
/// the world tile under every placement, flat on the plane. The rules' bands
/// end somewhere, and from a tilted camera the ground beyond the last band
/// would show the clear colour under the sky; the backdrop is the ground
/// there, fogged like the rest. Its mark is the coarsest, so every other
/// placement paints over it. It is drawn from a picture of 64 texels, as
/// the web draws it, without lines or labels.
const HORIZON_BACKDROP_TILE: T = T { z: 0, x: 0, y: 0 };
const HORIZON_BACKDROP_RULES: Rules = Rules { lines: false, labels: false, raster: 64 };

/// The backdrop once per world copy the targets stand in.
fn horizon_backdrops(targets: &[(Slot, Rules)]) -> Vec<Placement> {
    let mut wraps: Vec<i32> = targets.iter().map(|(slot, _)| slot.wrap).collect();
    wraps.sort_unstable();
    wraps.dedup();
    wraps
        .into_iter()
        .map(|wrap| {
            let slot = Slot { tile: HORIZON_BACKDROP_TILE, wrap };
            Placement { source: HORIZON_BACKDROP_TILE, place_in: slot, slot, rules: HORIZON_BACKDROP_RULES, terrain: None, displacement: None }
        })
        .collect()
}

impl RenderSubsystem for FlatTilesSubsystem {
    fn name(&self) -> &'static str {
        "flat tiles"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[
            RenderLayer::ShadowCasters,
            RenderLayer::FarShadowCasters,
            RenderLayer::GroundShadowMask,
            RenderLayer::PlacementStencil,
            RenderLayer::BuildingExtrusion,
            RenderLayer::FlatMapSurface,
            RenderLayer::FlatMapRoads,
            RenderLayer::GlobeVectorSurface,
            RenderLayer::GlobeCap,
        ]
    }

    fn contribute_availability(&self, availability: &mut crate::render_layer::RenderPassAvailability) {
        availability.shadow_casters = self.casts_shadows();
        availability.shadow_windows = self.caster_passes.map(|pass| pass.is_some());
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.use_clock += 1;
        self.take_landed();
        let view = context.view;
        let far_targets = view.content.targets.iter().filter(|target| target.raster_size.is_some()).count();
        let on_plane = view.presentation.surface_mode == SurfaceMode::Flat;
        // The relief the frame draws by was settled before the frame's drawing began (`settle_relief`).
        let on_terrain = on_plane && self.relief.as_ref().is_some_and(TileRelief::is_active);
        let pictured = self.pictures_far_rings;
        let targets: Vec<(Slot, Rules)> = view
            .content
            .targets
            .iter()
            .filter(|target| self.draws_far_rings || target.raster_size.is_none())
            .map(|target| {
                let tile = T { z: target.tile.z, x: target.tile.x, y: target.tile.y };
                // A far ring's ground is a picture of this size.
                let raster = target.raster_size.filter(|_| pictured).map_or(-1, |size| size as i32);
                (Slot { tile, wrap: target.tile.wrap }, Rules { lines: target.lines, labels: target.labels, raster })
            })
            .collect();
        let target_slots: Vec<Slot> = targets.iter().map(|(slot, _)| *slot).collect();
        let flat = on_plane && self.lays_backdrop;
        // The plane's horizon backdrop wants the world tile too.
        let backdrop_slot = (Slot { tile: HORIZON_BACKDROP_TILE, wrap: 0 }, HORIZON_BACKDROP_RULES);
        let demanded = if flat { targets.iter().copied().chain([backdrop_slot]).collect() } else { targets.clone() };
        let mut prefetch: Vec<T> = Vec::new();
        if on_plane && !targets.is_empty() {
            let cs = &view.presentation.camera_state;
            let ppp = context.pixels_per_point.max(1.0);
            let pred_cam = PredictorCamera {
                center_mercator: cs.center_world_mercator,
                zoom: cs.zoom,
                bearing: cs.bearing,
                pitch: cs.pitch,
                width: f64::from(context.draw_width.max(1)) / ppp,
                height: f64::from(context.draw_height.max(1)) / ppp,
            };
            let moving = self.last_pred_cam.is_some_and(|prev| {
                (prev.center_mercator[0] - pred_cam.center_mercator[0]).abs() > 1e-9
                    || (prev.center_mercator[1] - pred_cam.center_mercator[1]).abs() > 1e-9
                    || (prev.zoom - pred_cam.zoom).abs() > 1e-6
                    || (prev.bearing - pred_cam.bearing).abs() > 1e-6
                    || (prev.pitch - pred_cam.pitch).abs() > 1e-6
            });
            self.last_pred_cam = Some(pred_cam);
            let target_zoom = targets.iter().map(|(s, _)| s.tile.z).max().unwrap_or(0);
            let visible_keys: Vec<(i32, i32, i32)> = targets.iter().map(|(s, _)| (s.tile.z, s.tile.x, s.tile.y)).collect();
            if let Some(lead) = self.predictor.lead(pred_cam, moving, context.time_seconds * 1000.0, 1.0) {
                prefetch = predicted_tiles(&visible_keys, lead, target_zoom, 16)
                    .into_iter()
                    .map(|(z, x, y)| T { z, x, y })
                    .collect();
            } else if !self.save_data && (self.loader.is_roomy() || targets.iter().all(|(s, _)| self.resident.contains_key(&key(s.tile)))) {
                prefetch = around_tiles(&visible_keys, pred_cam, target_zoom, 16)
                    .into_iter()
                    .map(|(z, x, y)| T { z, x, y })
                    .collect();
            }
        }
        self.want(&demanded, &prefetch);
        let resident: Vec<T> = self.resident.keys().map(|&(z, x, y)| T { z, x, y }).collect();
        let input = PlannerInput { targets: &targets, resident: &resident, backdrop_zoom: None, descendant_search_depth: i32::MAX, previous: &self.previous };
        let mut placements = match &mut self.relief {
            Some(relief) => planner::plan(&input, &mut relief.planner(on_terrain)),
            None => planner::plan(&input, &mut NoRelief),
        };
        // The terrain the frame reads, asked for once a frame as the map's tiles are.
        let now = self.now();
        if let Some(relief) = &mut self.relief {
            relief.request(on_plane, view, &targets, &placements, now);
        }
        if self.relief.is_some() {
            self.ground.lock().expect("the ground heights").set_displacements(&placements);
        }
        if flat && self.resident.get(&key(HORIZON_BACKDROP_TILE)).is_some_and(|resident| resident.gpu.is_some()) {
            placements.extend(horizon_backdrops(&targets).into_iter().map(|backdrop| Placement { rules: Rules { raster: if pictured { backdrop.rules.raster } else { -1 }, ..backdrop.rules }, ..backdrop }));
        }
        for tile in placements.iter().map(|placement| placement.source).chain(targets.iter().map(|(slot, _)| slot.tile)) {
            if let Some(resident) = self.resident.get_mut(&key(tile)) {
                resident.last_used = self.use_clock;
            }
        }
        self.evict();
        let presentation = &view.presentation;
        self.sphere = presentation.surface_mode == SurfaceMode::Spherical;
        self.morph = self.sphere && !globe::is_pure_sphere(presentation.surface_mode, presentation.globe.transition);
        self.cap_records = None;
        self.raster_draws.clear();
        self.raster_bakes.clear();
        self.raster_textures.begin_frame();
        self.raster_colors = raster::colors_signature(context.palette, context.base_colors.map);
        self.raster_clear = [context.base_colors.map[0], context.base_colors.map[1], context.base_colors.map[2], 1.0];
        self.relief_casters.clear();
        if self.sphere {
            self.record_sphere_draws(context, &placements)?;
            // The caps' records: each its colour in the first row, made opaque, as the planet past the last tile row.
            let cap_colors = [context.base_colors.north_cap, context.base_colors.south_cap].map(|color| [color[0], color[1], color[2], 1.0]);
            self.cap_records = Some(cap_colors.map(|color| {
                let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
                let mut values = [0.0f32; 20];
                values[..4].copy_from_slice(&color);
                for value in values {
                    self.records.extend_from_slice(&value.to_le_bytes());
                }
                instance
            }));
            let cells: Vec<u32> = self.sphere_marks.iter().map(|mark| mark.2).chain(self.raster_draws.iter().map(|draw| draw.cells)).collect();
            for cells in cells {
                self.ensure_grid(cells)?;
            }
        } else {
            self.sphere_marks.clear();
            self.sphere_draws.clear();
            self.record_draws(context, &placements)?;
        }
        self.raster_textures.end_frame();
        self.stats.raster_tiles = self.raster_textures.count();
        self.stats.raster_bakes = self.raster_bakes.len();
        self.record_buildings(context, &target_slots, &placements);
        // Before the casters: a new map holds none of them.
        self.take_shadow_images(context)?;
        self.record_casters(context);
        self.record_trees(context, &placements);
        if let Some(shared) = &self.label_sources {
            let sources = label_sources(&placements, |tile| self.resident.get(&key(tile)).and_then(|resident| resident.gpu.as_ref()).map(|gpu| gpu.labels.clone()));
            *shared.lock().expect("the label sources") = sources;
        }
        self.stats.placements = placements.len();
        self.stats.far_targets = far_targets;
        self.stats.draws = self.raster_draws.len() + self.draws.len() + self.placement_draws.len() + self.sphere_draws.len() + self.sphere_marks.len() + self.building_draws.len() + self.tree_draws.len();
        self.stats.loading = self.loader.is_busy() || self.building_tiles.is_loading();
        self.previous = placements;

        // The frame's uniforms and draw records.
        let mut camera = [0u8; pipelines::CAMERA_BYTES as usize];
        for (bytes, value) in camera.as_chunks_mut::<4>().0.iter_mut().zip(context.projection_view.iter().copied().chain(view.camera.eye.map(|value| value as f32))) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        frame.write(&self.camera_buffer, 0, &camera);
        frame.write(&self.fog_buffer, 0, &context.ground_fog.bytes());
        frame.write(&self.building_fog_buffer, 0, &context.building_fog.bytes());
        // The shadows as the ground and what stands on it read them: none where nothing casts.
        let shadow = context.shadows.filter(|_| self.casts_shadows()).map_or_else(crate::shadows::no_shadows, |shadows| shadows.uniform());
        frame.write(&self.shadow_buffer, 0, &shadow);
        // The globe: its matrices under the camera the GPU draws with, the
        // sun at the camera's own zoom faded by the semantic transition, and
        // the hand-over of its look to the plane's at the geometry's.
        let gpu_camera = matrix::multiply(&map_camera::RenderCamera::gpu_clip_depth_adjustment(), &view.camera.projection_view);
        let globe_uniform = presentation.globe;
        let light = GlobeLight::resolve(&self.globe_light, globe::sun_world_direction(&self.globe_light, &globe_uniform), presentation.surface_mode, presentation.transition, presentation.camera_state.zoom);
        let constants = GlobeFrameConstants::new(&globe_uniform, &gpu_camera);
        frame.write(&self.globe_buffer, 0, &globe::globe_frame_bytes(&globe_uniform, &constants, &light, context.globe_handover));
        // The frame's palette, as the labels read it too.
        let colors = &context.palette[..context.palette.len().min(pipelines::PALETTE_CAPACITY * map_style::style::Palette::FRAME_FLOATS_PER_COLOR)];
        frame.write(&self.palette_buffer, 0, &colors.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>());
        let fade = overview_fade(context.pixels_per_point, context.planning_zoom, context.draw_width as f64, context.draw_height as f64, &view.camera.projection_view);
        frame.write(&self.overview_fade_buffer, 0, &fade.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>());
        if self.records.len() as u64 > self.draws_buffer.size() {
            (self.draws_buffer, self.draws_group) = draws_of(&self.device, &self.pipelines.layouts.draws, (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES).next_power_of_two())?;
        }
        if !self.records.is_empty() {
            frame.write(&self.draws_buffer, 0, &self.records);
        }
        if let Some(relief) = &mut self.relief {
            relief.finish(frame)?;
        }
        self.write_trees(frame)
    }

    fn prepare(&self, device: &Device, frame: &Frame, _context: &FrameContext) {
        self.bake_raster(device, frame);
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::ShadowCasters => self.encode_casters(pass, 0),
            RenderLayer::FarShadowCasters => self.encode_casters(pass, 1),
            RenderLayer::GroundShadowMask => self.encode_tree_shadows(pass),
            RenderLayer::PlacementStencil if self.sphere => self.encode_sphere_marks(pass),
            RenderLayer::GlobeVectorSurface => {
                self.encode_raster(pass);
                self.encode_sphere_draws(pass);
            }
            RenderLayer::GlobeCap => self.encode_caps(pass),
            RenderLayer::PlacementStencil => {
                if !self.placement_draws.is_empty() {
                    pass.set_pipeline(&self.pipelines.placement);
                    pass.set_group(0, &self.frame_group);
                    pass.set_group(1, &self.draws_group);
                    for &(instance, reference) in &self.placement_draws {
                        pass.set_stencil_reference(reference);
                        pass.draw(0..6, instance..instance + 1);
                    }
                }
                self.encode_relief_marks(pass);
            }
            RenderLayer::BuildingExtrusion => {
                self.encode_buildings(pass);
                self.encode_trees(pass);
            }
            RenderLayer::FlatMapSurface => {
                self.encode_raster(pass);
                self.encode_draws(pass, &self.draws[..self.roads_start]);
            }
            RenderLayer::FlatMapRoads => self.encode_draws(pass, &self.draws[self.roads_start..]),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    /// A building tile takes the finest terrain under its ground that holds it whole, of its own world copy.
    #[test]
    fn buildings_stand_on_the_finest_terrain_that_holds_their_tile() {
        use super::*;
        let t = |z, x, y| T { z, x, y };
        let placed = |source: T, wrap: i32, displacement: Option<T>| {
            let slot = Slot { tile: source, wrap };
            Placement { source, place_in: slot, slot, rules: HORIZON_BACKDROP_RULES, terrain: None, displacement }
        };
        let square = Slot { tile: t(14, 40, 80), wrap: 0 };
        let ground = [placed(t(15, 80, 160), 0, Some(t(12, 10, 20))), placed(t(15, 81, 160), 0, Some(t(13, 20, 40))), placed(t(14, 41, 80), 0, Some(t(14, 41, 80))), placed(t(14, 40, 80), 1, Some(t(14, 40, 80)))];
        assert_eq!(building_displacement(&ground, square), Some(t(13, 20, 40)));
        // Terrain of a part of the tile's ground is none for the whole of it.
        assert_eq!(building_displacement(&[placed(t(15, 80, 160), 0, Some(t(15, 80, 160)))], square), None);
        assert_eq!(building_displacement(&[placed(t(15, 80, 160), 0, None)], square), None);
    }

    use super::*;

    #[test]
    fn the_road_bands_run_nearest_first_with_the_bridges_overlay_apart() {
        let layers = depth_rank::layers_nearest_first();
        assert_eq!(layers.len(), ROAD_STRUCTURES * ROAD_ROLES);
        // The overlay roles sit past the bridge overlay's band, the bridges' fill under them.
        assert_eq!(layers[0], (3, 4, depth_rank::BRIDGE_OVERLAY_BAND + 4));
        assert!(layers.windows(2).all(|pair| pair[0].2 > pair[1].2));
        assert_eq!(depth_rank::band(0, 0), 0);
        assert_eq!(depth_rank::band(3, 3), 15);
    }

    #[test]
    fn faded_runs_drop_and_contiguous_runs_merge() {
        let run = |index_start, index_count, zoom_fade, flags| GroundStyleRun { index_start, index_count, zoom_fade, flags };
        let layer = GpuGeometryLayer {
            vertex_offset: 0,
            index_offset: 0,
            index_count: 30,
            index_type: vk::IndexType::UINT16,
            styles: None,
            runs: vec![run(0, 6, [0.0, 0.0], RUN_ALPHA_OPAQUE), run(6, 6, [0.0, 0.0], RUN_ALPHA_OPAQUE), run(12, 6, [16.0, 17.0], RUN_ALPHA_OPAQUE), run(18, 12, [0.0, 0.0], RUN_ALPHA_OPAQUE)],
            is_flattened: false,
            road_styles: Vec::new(),
            edge_line_index_start: None,
        };
        assert_eq!(visible_run_spans(&layer, 14.0, |_| true), vec![(0, 12), (18, 12)]);
    }

    #[test]
    fn a_camera_looking_straight_down_finds_the_ground_at_its_height() {
        // A perspective look down from z 10 over the plane, column-major:
        // w the view depth (10 - z), depth 0 at z 9 and 1 at z -10.
        let mut camera = [0.0; 16];
        camera[0] = 1.0;
        camera[5] = 1.0;
        camera[10] = -20.0 / 19.0;
        camera[14] = 180.0 / 19.0;
        camera[11] = -1.0;
        camera[15] = 10.0;
        let depth = screen_centre_ground_depth(&camera);
        assert!((depth - 10.0).abs() < 1e-6, "{depth}");
    }
}
