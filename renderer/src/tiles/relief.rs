// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief as the flat tiles draw it: the relief's runtime over
//! the store of terrain the tile workers load, its GPU side and its
//! pipelines, made only for a map with the relief on (`TileRelief`). The
//! planner places a tile with the terrain of its slot's ring once that is in
//! (`PlannerRelief`, the web's `terrain` and `terrainResident` of the
//! working set), and the placement prepass marks the ground once per point
//! on the raised grid (`ground_squares`, the web's `PlacementGroundSquare`).
//!
//! The far rings' pictures rise with the near ground, each building stands
//! level at the terrain's height under its anchor (`building_lifts`), and
//! the terrain casts its own shadows into the light's windows where the
//! relief says so (`casts_shadows`, ground-relief-shadow.wgsl). The trees
//! stand from a zoom the relief has collapsed by, on the plane. What is
//! placed on the ground reads the relief through the table the frame's
//! relief is shared into (`share_heights`): the labels. The pins, the
//! models and the taps stay on the base plane, as the Swift engine has them. The camera's
//! follow of the terrain is not here yet.

use std::sync::Arc;

use ash::vk;

use map_frame::planner::{self, Placement, Rules, Slot, T};
use map_frame::view::View;

use crate::relief::frame::CameraTerrain;
use crate::relief::frame::ground_relief_gpu::{GroundReliefGpu, GroundReliefVulkanTextures, ReliefBinding, ReliefTexture};
use crate::relief::ground_relief_runtime::{GroundReliefFrameCoverage, GroundReliefFrameStart, GroundReliefRuntime};
use crate::relief::lifts::{BuildingReliefLifts, GroundHeights, GroundHeightsFrame};
use crate::relief::store::{GroundReliefURLTerrainSource, TerrainDemandRequest};
use crate::relief::{KeySet, tile_key, tile_parent_at};
use crate::settings::MapSettings;
use crate::tiles::buildings::{self, BuildingLayouts};
use crate::tiles::loader::{GroundFlatteningSettings, TileLoader};
use crate::tiles::pipelines::{GRID_VERTEX, ReliefPipelines, TileLayouts};
use crate::tiles::raster::RasterPipelines;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Buffer, Device, Frame, Group, GroupLayout, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

type Runtime = GroundReliefRuntime<GroundReliefVulkanTextures, GroundReliefURLTerrainSource>;

/// What names a building tile's lifts: its id (`BuildingTile::id`).
pub type LiftKey = u64;

/// The depth bias the terrain casts with, by its slope and in steps of the
/// light's depth (`GroundReliefShadowCasterSubsystem.slopeDepthBias`, 4
/// there): the caster's grid and the receiving ground meet with a sliver of
/// difference. Steeper here, as the 16-bit map's steps are coarser and a low
/// sun left stripes on the lit slopes at the web's.
const CASTER_SLOPE_DEPTH_BIAS: i32 = 12;

/// The most cells a side a flattened ground's square casts with: shadows of
/// the same shape at a quarter of the near ring's triangles
/// (`GroundReliefShadowCasterSubsystem.maximumVectorCells`).
pub const MAXIMUM_CASTER_CELLS: u32 = 128;

/// What the relief's pipelines are made for: the frame's pass, the light's
/// windows' pass, and the groups and pipelines of what rises with the ground.
pub struct ReliefPasses<'a> {
    pub pass: &'a FramePass,
    pub caster_pass: &'a FramePass,
    pub layouts: &'a TileLayouts,
    pub buildings: &'a BuildingLayouts,
    pub raster: &'a RasterPipelines,
}

/// What the light's windows' records of the terrain are drawn by: a hash of
/// the terrain in, the frame's rise and its datum, `None` while the terrain
/// casts nothing (the web's `GroundReliefShadowSignature`).
pub type ShadowSignature = Option<u64>;

/// The ground relief of the flat tiles.
pub struct TileRelief {
    device: Arc<Device>,
    runtime: Runtime,
    pub gpu: GroundReliefGpu,
    pub pipelines: ReliefPipelines,
    /// The far rings' pictures raised by the relief.
    pub raster: Pipeline,
    /// The buildings and their casters, each building lifted by its lift.
    pub buildings: Pipeline,
    pub building_casters: Pipeline,
    /// The terrain into the light's windows (ground-relief-shadow.wgsl).
    pub casters: Pipeline,
    /// Each drawn tile's lifts, with their group (group 3 of the buildings).
    lifts: BuildingReliefLifts<LiftKey, Group>,
    lifts_layout: GroupLayout,
    /// The frame's `BuildingLift`: the units a metre rises by, the datum
    /// and the strength, written to a frame's copy when it changed there.
    lift_uniform: Buffer,
    lift_values: [f32; 4],
    lift_written: [Option<[f32; 4]>; FRAMES],
    /// The grid the flattened ground is cut to, which the raised placement marks keep to.
    flattening: GroundFlatteningSettings,
    /// The terrain the last plan wanted and found out, asked for with the frame's demand.
    missing: Vec<T>,
    missing_keys: KeySet,
    /// The frame's start seconds, for the rise's time.
    last_seconds: Option<f64>,
}

impl TileRelief {
    /// The relief of `settings`, its terrain loaded on `loader`'s workers.
    /// The tileset's deepest zoom is the source's once its header is read,
    /// the provisional one until then.
    pub fn new(device: &Arc<Device>, passes: ReliefPasses<'_>, sampler: &Sampler, settings: &MapSettings, loader: &TileLoader) -> Result<TileRelief, VulkanError> {
        let ReliefPasses { pass, caster_pass, layouts, buildings: building_layouts, raster } = passes;
        let pipelines = ReliefPipelines::new(device, pass, layouts)?;
        let gpu = GroundReliefGpu::new(device, &layouts.relief, sampler)?;
        let raster = raster.relief_pipeline(device, pass, layouts)?;
        let buildings = buildings::building_pipeline(device, pass, building_layouts, &layouts.draws, true)?;
        let building_casters = buildings::caster_pipeline(device, caster_pass, building_layouts, &layouts.draws, true)?;
        let casters = caster_pipeline(device, caster_pass, layouts)?;
        let lift_uniform = Buffer::per_frame(device, "building lift", vk::BufferUsageFlags::UNIFORM_BUFFER, buildings::BUILDING_LIFT_UNIFORM_BYTES)?;
        let deepest = loader.max_zoom().map_or(super::buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from);
        let theme = &settings.style.theme;
        let source = GroundReliefURLTerrainSource::new(&settings.ground_relief.source, loader.jobs());
        let runtime = Runtime::new(&settings.ground_relief, deepest, &theme.hillshade, &theme.terrain_occlusion, source, GroundReliefVulkanTextures::new(device));
        Ok(TileRelief {
            device: device.clone(),
            runtime,
            gpu,
            pipelines,
            raster,
            buildings,
            building_casters,
            casters,
            lifts: BuildingReliefLifts::default(),
            lifts_layout: building_layouts.lifts.clone(),
            lift_uniform,
            lift_values: [0.0; 4],
            lift_written: [None; FRAMES],
            flattening: settings.ground_flattening.clone(),
            missing: Vec::new(),
            missing_keys: KeySet::default(),
            last_seconds: None,
        })
    }

    /// The settings a running map changes in place (`GroundReliefRuntime::apply_settings`).
    pub fn apply_settings(&mut self, settings: &MapSettings) {
        let theme = &settings.style.theme;
        self.runtime.apply_settings(&settings.ground_relief, &theme.hillshade, &theme.terrain_occlusion);
        self.flattening = settings.ground_flattening.clone();
    }

    /// The hillshade and the occlusion of a new style, from the next frame.
    pub fn set_style(&mut self, theme: &map_style::style::default::ProtomapsBasemapTheme) {
        self.runtime.state.set_style(&theme.hillshade, &theme.terrain_occlusion);
    }

    /// The frame's start, before its coverage (`GroundReliefRuntime::start_frame`),
    /// `seconds` the frame's clock: how far the relief falls and rises about
    /// the plane this frame (`ViewInput::relief_heights`), `None` off it.
    pub fn start_frame(&mut self, mut start: GroundReliefFrameStart, seconds: f64) -> Option<(f64, f64)> {
        start.delta_time = self.last_seconds.map(|last| (seconds - last).max(0.0));
        self.last_seconds = Some(seconds);
        self.runtime.start_frame(&start);
        self.runtime.coverage_heights(start.is_flat)
    }

    /// The frame once its coverage is resolved (`GroundReliefRuntime::settle_frame`).
    pub fn settle_frame(&mut self, view: &View<'_>, is_flat: bool, planning_zoom: f64) {
        self.runtime.settle_frame(&GroundReliefFrameCoverage {
            is_flat,
            tile_zoom: view.target_zoom,
            flat_ring_bands: &view.content.bands,
            center_world_mercator: view.presentation.camera_state.center_world_mercator,
            planning_zoom,
        });
        self.gpu.begin();
        self.lifts.begin();
        let frame = self.runtime.frame();
        self.lift_values = [frame.world_units_per_metre as f32, frame.datum_metres as f32, frame.strength as f32, 0.0];
    }

    /// The frame's relief into the table the labels & Endure read (`GroundHeights`),
    /// once it is settled: its datum and rise, the terrain tiles in (with GPU textures) when
    /// they changed, and the grid the roads' names are cut at.
    pub fn share_heights(&self, heights: &mut GroundHeights) {
        let frame = self.runtime.frame();
        let store = self.runtime.store();
        let values = GroundHeightsFrame { is_active: frame.is_active, datum_metres: frame.datum_metres, world_units_per_metre: frame.world_units_per_metre, strength: frame.strength };
        heights.settle_with_textures(values, store.version(), || Box::new(store.tiles().map(|(at, tile)| (at, tile.id(), tile.revision(), tile.size(), tile.shared_halves(), Some(tile.texture().image.clone())))));
        heights.set_path_cells(frame.from_tile_zoom, |zoom| self.grid_cells(zoom));
    }

    /// Bilinearly samples terrain elevation in metres directly from the resident terrain store.
    pub fn elevation(&self, lng_deg: f64, lat_deg: f64) -> Option<f64> {
        let limit = map_geo::projection::max_mercator_latitude();
        let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
        let lon_rad = lng_deg.to_radians();
        let [nx, ny] = map_geo::projection::world_mercator(lat_rad, lon_rad);
        let store = self.runtime.store();
        let mut best: Option<(i32, f64)> = None;
        for (at, tile) in store.tiles() {
            if best.is_some_and(|(bz, _)| at.z <= bz) {
                continue;
            }
            let n = f64::from(1u32 << at.z.clamp(0, 20));
            let fx = nx * n;
            let fy = ny * n;
            let tx = fx.floor() as i32;
            let ty = fy.floor() as i32;
            if tx == at.x && ty == at.y {
                let u = (fx - f64::from(tx)).clamp(0.0, 1.0);
                let v = (fy - f64::from(ty)).clamp(0.0, 1.0);
                let h = crate::relief::store::ground_relief_tile::metres_at_texture_uv(tile.halves(), tile.size(), u, v);
                best = Some((at.z, h));
            }
        }
        best.map(|(_, h)| h)
    }

    /// The lowest and the highest the buildings of a tile's lifts stand at
    /// this frame, in world units: what their box in view is tested with.
    pub fn lift_span(&self, key: &LiftKey) -> Option<[f64; 2]> {
        let lifts = self.lifts.get(key)?;
        let [units, datum, strength, _] = self.lift_values.map(f64::from);
        let [low, high] = lifts.range.map(f64::from);
        Some([(low - datum) * units * strength, (high - datum) * units * strength])
    }

    /// The terrain the camera at `camera_zoom` follows, off the last
    /// frame's relief (`GroundReliefFrameState::camera_terrain`).
    pub fn camera_terrain(&self, camera_zoom: f64) -> CameraTerrain<'_, ReliefTexture> {
        self.runtime.state.camera_terrain(camera_zoom)
    }

    /// The altitude of the plane the frame's ground is drawn from, in metres.
    pub fn datum_metres(&self) -> f64 {
        self.runtime.frame().datum_metres
    }

    /// Whether the frame is on the terrain: off it every tile lies on the plane.
    pub fn is_active(&self) -> bool {
        self.runtime.state.is_active()
    }

    /// Whether the relief rises or collapses: frames keep coming until it stands or lies flat.
    pub fn is_transitioning(&self) -> bool {
        self.runtime.state.is_transitioning()
    }

    /// Monotonically increasing revision of resident ground relief tiles.
    pub fn revision(&self) -> u64 {
        self.runtime.store().version()
    }

    /// Whether terrain is on its way: the host draws again when it lands.
    pub fn is_loading(&self) -> bool {
        self.runtime.store().is_busy()
    }

    /// The terrain tiles the frames want that are still on their way, at
    /// `now` on the store's clock (`GroundReliefStore::pending_wanted_count`):
    /// what a still or a video of the map waits for beside its tiles.
    pub fn pending_terrain_tiles(&self, now: f64) -> usize {
        self.runtime.store().pending_wanted_count(now)
    }

    /// Mountains or a plain around the point the camera looks at, as the
    /// last frame read it (`GroundReliefRuntime::terrain_surroundings`).
    pub fn terrain_surroundings(&self) -> Option<crate::relief::lifts::TerrainSurroundings> {
        self.runtime.terrain_surroundings()
    }

    /// What the planner asks of the terrain: the plan's terrain found out is kept for the frame's demand.
    pub fn planner(&mut self, on_terrain: bool) -> PlannerRelief<'_> {
        self.missing.clear();
        self.missing_keys.clear();
        PlannerRelief { relief: self, on_terrain }
    }

    /// The frame's terrain demand, once a frame (the web's `GroundReliefTerrainDemand.request`).
    pub fn request(&mut self, on_flat_map: bool, view: &View<'_>, targets: &[(Slot, Rules)], shown: &[Placement], now: f64) {
        let request = TerrainDemandRequest { on_flat_map, tile_zoom: view.target_zoom, targets, shown, missing: &self.missing, center_world_mercator: view.presentation.camera_state.center_world_mercator };
        self.runtime.store_mut().request(&request, now);
    }

    /// A draw's relief over `tile`: the terrain `displacement` its grid
    /// rises by, its slopes shaded by `terrain` (the displacement's when not
    /// in), over `square`, the tile itself or a square inside it. `None`
    /// for a tile whose terrain is not in: it lies on the plane.
    pub fn bind(&mut self, tile: T, displacement: T, terrain: Option<T>, square: T, render_map_size: f64) -> Option<ReliefBinding> {
        let frame = self.runtime.frame();
        let relief = frame.relief(tile, displacement)?;
        let shading = terrain.and_then(|terrain| frame.relief(tile, terrain)).unwrap_or(relief);
        let (relief, shading) = if square == tile { (relief, shading) } else { (relief.narrowed(square, tile), shading.narrowed(square, tile)) };
        Some(self.gpu.slot(&relief, &shading, square, &frame.values, render_map_size))
    }

    /// The terrain texels a side under `tile` out of `displacement`: how
    /// fine a grid on it shows anything new (`relief_cells`). `None` for a
    /// tile whose terrain is not in.
    pub fn terrain_texels(&self, tile: T, displacement: T) -> Option<u32> {
        let relief = self.runtime.frame().relief(tile, displacement)?;
        Some((relief.terrain.size() as f64 * f64::from(relief.scale)).floor() as u32)
    }

    /// The world z the horizon backdrop lies at on the relief
    /// (`RasterTileSubsystem.backdropFloorLift`): the frame's lowest terrain
    /// over the datum at the frame's rise, never over the plane.
    pub fn floor_lift(&self) -> f64 {
        let frame = self.runtime.frame();
        match frame.height_range_metres() {
            Some(range) if frame.is_active => (f64::from(range.lower_bound) - frame.datum_metres).min(0.0) * frame.world_units_per_metre * frame.strength,
            _ => 0.0,
        }
    }

    /// The lifts of the buildings of `tile`, named `key`, whose anchors are
    /// `anchors`, over the terrain `displacement` its ground rises by: made
    /// once a terrain and kept. `None` for a tile whose terrain is not in,
    /// or with no buildings: its buildings stand on the plane.
    pub fn building_lifts(&mut self, key: LiftKey, tile: T, displacement: T, anchors: &[[f32; 2]]) -> Option<LiftKey> {
        let frame = self.runtime.frame();
        let ground = frame.relief(tile, displacement)?;
        let (device, layout, uniform) = (&self.device, &self.lifts_layout, &self.lift_uniform);
        let made = self.lifts.lifts(key, anchors, &ground, |metres| {
            let bytes: Vec<u8> = metres.iter().flat_map(|value| value.to_le_bytes()).collect();
            let made = Buffer::with_contents(device, "building lifts", vk::BufferUsageFlags::STORAGE_BUFFER, &bytes).and_then(|buffer| Group::new(layout, "building lifts", &[Resource::Buffer(&buffer), Resource::Buffer(uniform)]));
            made.map_err(|error| log::warn!("building lifts: {error}")).ok()
        });
        made.map(|_| key)
    }

    /// The group of a tile's lifts this frame.
    pub fn lifts_group(&self, key: &LiftKey) -> Option<&Group> {
        self.lifts.get(key).map(|lifts| &lifts.gpu)
    }

    /// Whether the terrain casts shadows this frame: the relief stands and its settings say so.
    pub fn casts_shadows(&self) -> bool {
        let frame = self.runtime.frame();
        frame.is_active && frame.casts_shadows
    }

    /// What the terrain casts from this frame (`GroundReliefFrame.shadowSignature`):
    /// a map drawn with it holds for the frames of the same. `None` while it casts nothing.
    pub fn shadow_signature(&self) -> ShadowSignature {
        use std::hash::{Hash, Hasher};
        if !self.casts_shadows() {
            return None;
        }
        let frame = self.runtime.frame();
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        (frame.version(), frame.strength.to_bits(), frame.world_units_per_metre.to_bits(), frame.datum_metres.to_bits()).hash(&mut hash);
        Some(hash.finish())
    }

    /// What the buildings' lifts are drawn by this frame: a change stands them elsewhere and draws the light's windows again.
    pub fn lift_signature(&self) -> [u32; 4] {
        self.lift_values.map(f32::to_bits)
    }

    /// The frame's uniforms and groups, once its draws are recorded.
    pub fn finish(&mut self, frame: &Frame) -> Result<(), VulkanError> {
        self.lifts.finish();
        let written = &mut self.lift_written[frame.slot() % FRAMES];
        if *written != Some(self.lift_values) {
            let mut bytes = [0u8; buildings::BUILDING_LIFT_UNIFORM_BYTES as usize];
            for (bytes, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(self.lift_values) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
            frame.write(&self.lift_uniform, 0, &bytes);
            *written = Some(self.lift_values);
        }
        self.gpu.finish(frame)
    }

    /// The cells a side of the grid a vector source of `zoom` is cut to (`groundFlatteningGrid`).
    pub fn grid_cells(&self, zoom: i32) -> u32 {
        let grid = self.flattening.grid_by_tile_zoom.get(&zoom).copied().unwrap_or(self.flattening.grid);
        grid.clamp(1, 256) as u32
    }
}

/// The terrain into a window of the light (`GroundReliefShadowCasterSubsystem`):
/// a square's grid raised by its heights, depth only, both faces, its
/// record the light's matrix times the square's and the light's z column.
fn caster_pipeline(device: &Arc<Device>, caster_pass: &FramePass, layouts: &TileLayouts) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("ground relief shadow", &map_shaders::module("tile/relief/shaders/ground-relief-shadow.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    let nothing = GroupLayout::new(device, "nothing", &[])?;
    Pipeline::new(
        device,
        caster_pass,
        &PipelineDescription {
            name: "ground relief casters",
            shader: &shader,
            constants: &[],
            vertex: "groundReliefShadowVertex",
            fragment: "",
            groups: &[&nothing, &layouts.draws, &nothing, &layouts.relief],
            buffers: &[GRID_VERTEX],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::None,
            depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: true, bias: CASTER_SLOPE_DEPTH_BIAS },
            stencil: None,
            color: Color::Kept,
            subpass: Subpass::World,
        },
    )
}

/// What the planner asks of the terrain (`planner::Relief`): on the
/// terrain a tile is placed with the terrain of its slot's ring, once that
/// is in, and the terrain it finds out is asked for with the frame's demand.
pub struct PlannerRelief<'a> {
    relief: &'a mut TileRelief,
    on_terrain: bool,
}

impl planner::Relief for PlannerRelief<'_> {
    fn terrain(&mut self, tile: T, slot_zoom: i32) -> Option<(T, T)> {
        if !self.on_terrain {
            return None;
        }
        let store = self.relief.runtime.store();
        Some((store.terrain_source(tile, slot_zoom), store.displacement_source(tile, slot_zoom)))
    }

    fn terrain_resident(&mut self, tile: T) -> bool {
        let resident = self.relief.runtime.store().is_resident(tile);
        if !resident && self.relief.missing_keys.insert(tile_key(tile)) {
            self.relief.missing.push(tile);
        }
        resident
    }
}

/// A ground source as the ground draws it: the tile, the world copy, and
/// the terrain its grid rises by, `None` on the plane (`PlacementGroundSource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroundSource {
    pub tile: T,
    pub wrap: i32,
    pub displacement: Option<T>,
}

fn slot_key(slot: Slot) -> (u64, i32) {
    (tile_key(slot.tile), slot.wrap)
}

/// The terrain each source rises by wherever it draws, by its tile and
/// world copy: the finest of its placements' (`PlacementGroundSquare.displacements`).
pub fn displacements(placements: &[Placement]) -> std::collections::HashMap<(u64, i32), T> {
    let mut terrains = std::collections::HashMap::new();
    displacements_into(placements, &mut terrains);
    terrains
}

/// The same into a map kept from frame to frame, which it adds to.
pub fn displacements_into(placements: &[Placement], terrains: &mut std::collections::HashMap<(u64, i32), T>) {
    for placement in placements {
        let Some(terrain) = placement.displacement else { continue };
        let source = (tile_key(placement.source), placement.place_in.wrap);
        if terrains.get(&source).is_none_or(|known| terrain.z > known.z) {
            terrains.insert(source, terrain);
        }
    }
}

/// The frame's ground, each point once (`PlacementGroundSquare.squares`):
/// every placement's square less the finer squares inside it, the rest
/// split into the largest descendants that hold none of them. Placements
/// sharing a square take it once, from the last one, as the last mark of a
/// square is the one the stencil keeps.
pub fn ground_squares(placements: &[Placement]) -> Vec<(GroundSource, Slot)> {
    let displacements = displacements(placements);
    // The last placement of a square owns it, in the order the squares first came.
    let mut order: Vec<(u64, i32)> = Vec::new();
    let mut owners: std::collections::HashMap<(u64, i32), &Placement> = std::collections::HashMap::new();
    for placement in placements {
        if owners.insert(slot_key(placement.place_in), placement).is_none() {
            order.push(slot_key(placement.place_in));
        }
    }
    let Some(shallowest) = owners.values().map(|placement| placement.place_in.tile.z).min() else { return Vec::new() };
    // Every square with a finer square inside it.
    let mut holds_finer: std::collections::HashSet<(u64, i32)> = std::collections::HashSet::new();
    for placement in owners.values() {
        let square = placement.place_in;
        for zoom in (shallowest..square.tile.z).rev() {
            let Some(ancestor) = tile_parent_at(square.tile, zoom) else { break };
            if !holds_finer.insert((tile_key(ancestor), square.wrap)) {
                break;
            }
        }
    }
    let mut squares = Vec::new();
    for key in order {
        let placement = owners[&key];
        let wrap = placement.place_in.wrap;
        let source = GroundSource { tile: placement.source, wrap, displacement: displacements.get(&(tile_key(placement.source), wrap)).copied().or(placement.displacement) };
        let mut pending = vec![placement.place_in];
        while let Some(next) = pending.pop() {
            if !holds_finer.contains(&slot_key(next)) {
                squares.push((source, next));
                continue;
            }
            let z = next.tile.z + 1;
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let part = Slot { tile: T { z, x: next.tile.x * 2 + dx, y: next.tile.y * 2 + dy }, wrap };
                    // A finer placement's own square is its to take.
                    if !owners.contains_key(&slot_key(part)) {
                        pending.push(part);
                    }
                }
            }
        }
    }
    squares
}

/// The cells a side a square takes of its source's grid of `source_cells`,
/// on the same lines: the source's cells over the part of it the square
/// is, one at the least (`PlacementGroundSquare.cells`).
pub fn square_cells(source_cells: u32, source_zoom: i32, square_zoom: i32) -> u32 {
    (source_cells >> (square_zoom - source_zoom).clamp(0, 31)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placement(source: T, place_in: T, displacement: Option<T>) -> Placement {
        let slot = Slot { tile: place_in, wrap: 0 };
        Placement { source, place_in: slot, slot, rules: Rules { lines: true, labels: true, raster: -1 }, terrain: displacement, displacement }
    }

    #[test]
    fn a_coarse_square_gives_up_the_ground_of_the_finer_ones_inside_it() {
        let parent = T { z: 10, x: 4, y: 4 };
        let child = T { z: 11, x: 8, y: 8 };
        let terrain = T { z: 10, x: 4, y: 4 };
        let squares = ground_squares(&[placement(parent, parent, None), placement(child, child, Some(terrain))]);
        let mut tiles: Vec<T> = squares.iter().map(|(_, square)| square.tile).collect();
        tiles.sort_by_key(|tile| (tile.z, tile.x, tile.y));
        assert_eq!(tiles, [(8, 8), (8, 9), (9, 8), (9, 9)].map(|(x, y)| T { z: 11, x, y }), "the parent's three other quarters, and the child");
        let child_square = squares.iter().find(|(_, square)| square.tile == child).expect("the child's own");
        assert_eq!(child_square.0.displacement, Some(terrain));
        assert!(squares.iter().filter(|(_, square)| square.tile != child).all(|(source, _)| source.tile == parent && source.displacement.is_none()));
    }

    #[test]
    fn a_source_rises_by_the_finest_terrain_of_its_placements() {
        let source = T { z: 12, x: 0, y: 0 };
        let coarse = T { z: 10, x: 0, y: 0 };
        let fine = T { z: 11, x: 0, y: 0 };
        let found = displacements(&[placement(source, source, Some(coarse)), placement(source, T { z: 13, x: 0, y: 0 }, Some(fine))]);
        assert_eq!(found.get(&(tile_key(source), 0)), Some(&fine));
    }

    #[test]
    fn a_square_takes_its_share_of_the_sources_cells() {
        assert_eq!(square_cells(64, 12, 12), 64);
        assert_eq!(square_cells(64, 12, 14), 16);
        assert_eq!(square_cells(4, 12, 15), 1);
        assert_eq!(square_cells(64, 13, 12), 64);
    }
}
