// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The models of the model archive (`modelArchive` of the style file),
//! drawn (the Swift engine's `ModelTileRenderSubsystem`): each frame names
//! the model tiles in and round the view, takes the ones the store has on
//! the GPU, and draws each in the scene models' layer and into the light's
//! windows. A tile's models are one mesh in the tile's space with one
//! array of textures, so a tile is one draw under the matrix the map's own
//! buildings of that tile take, and the models lie on the flat map as the
//! buildings do. Like the buildings, they draw on the flat map only, from
//! the archive's zoom on, each tile coming up out of the ground.
//!
//! What is in view is the map's own answer: a model tile is wanted when a
//! map tile of the frame's coverage lies in it, so the models follow the
//! camera as the map does (`planner::wanted_tiles`). Which tiles draw
//! while the camera crosses from one level of detail to the next is
//! `planner::plan`'s answer.
//!
//! The shader is the core's `model-tile.wgsl`. A tile's textures are ASTC
//! where the GPU samples it, and decoded as the tile loads elsewhere.

pub mod planner;
pub mod source;
pub mod store;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use map_camera::SurfaceMode;
use map_geo::matrix::{self, Mat4};
use map_style::schema::default::ProtomapsBasemapSchema;
use map_style::schema::{OsmElement, TileSchema};
use model_tile::{ModelTileContents, ModelTileElement};

use planner::{Detail, DetailZooms, Tile, TileState, VisibleTile, WantedTile};
use source::{ModelTileBytes, ModelTileSource, Outcome};
use store::{Fetched, Loaded, ModelTileStore};

use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::scene_models::math::Volume;
use crate::settings::ModelArchiveSettings;
use crate::tiles::buildings::{ExtrusionRise, STANDING_DEPTH, STANDING_STENCIL};
use crate::tiles::hidden_buildings::{ReplacedBuildings, SharedReplacedBuildings};
use crate::tiles::pipelines::{globe_shader, stencil};
use crate::tiles::subsystem::{SharedCasters, SharedGroup};
use crate::vulkan::image::LevelTexels;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, VertexBuffer};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The bytes of a draw record, the shader's `ModelTileDraw`.
pub const DRAW_BYTES: usize = 80;

const SHADER: &str = "scene-models/shaders/model-tile.wgsl";

/// A model tile on the GPU: one vertex buffer, one index buffer and one
/// array of textures for every model of the tile.
pub struct ModelTileMesh {
    pub tile: Tile,
    /// Every index of the tile: what one draw of it takes.
    pub index_count: u32,
    /// The bounds of the whole tile, in tile space.
    pub bounds_minimum: [f32; 3],
    pub bounds_maximum: [f32; 3],
    /// The vertices' stored positions into tile space: the first matrix a vertex of the tile takes.
    pub position_matrix: Mat4,
    /// The tile feature ids of the map buildings the tile's models stand
    /// in for, the ones the map's schema can name, by the zoom of the map
    /// tiles each list is for.
    pub replaced_building_ids: BTreeMap<i32, BTreeSet<u64>>,
    vertices: Buffer,
    indices: Buffer,
    /// The array of the tile's textures and how it is read.
    material: Group,
}

/// The format of ASTC blocks of an edge, `None` for an edge the engine has no format for.
fn astc_format(block_edge: usize) -> Option<vk::Format> {
    Some(match block_edge {
        4 => vk::Format::ASTC_4X4_UNORM_BLOCK,
        5 => vk::Format::ASTC_5X5_UNORM_BLOCK,
        6 => vk::Format::ASTC_6X6_UNORM_BLOCK,
        8 => vk::Format::ASTC_8X8_UNORM_BLOCK,
        10 => vk::Format::ASTC_10X10_UNORM_BLOCK,
        12 => vk::Format::ASTC_12X12_UNORM_BLOCK,
        _ => return None,
    })
}

/// Where each level of each layer lies in a tile's texture bytes: level by level, a level's layers one after another.
fn texture_levels(texture: &model_tile::contents::Texture, layer_bytes: impl Fn(usize) -> usize) -> Vec<LevelTexels> {
    let mut levels = Vec::with_capacity(texture.mip_level_count * texture.layer_count);
    let mut offset = 0u64;
    for level in 0..texture.mip_level_count {
        let (width, height) = texture.level_size(level);
        for layer in 0..texture.layer_count {
            levels.push(LevelTexels { level: level as u32, layer: layer as u32, offset, size: [width as u32, height as u32] });
            offset += layer_bytes(level) as u64;
        }
    }
    levels
}

/// The map buildings a tile's models stand in for, by the zoom of the map
/// tiles each list is for, as the map's tiles name them (the default
/// schema's feature ids): an element they cannot name is left out.
fn replaced_building_ids(contents: &ModelTileContents) -> BTreeMap<i32, BTreeSet<u64>> {
    let mut replaced: BTreeMap<i32, BTreeSet<u64>> = BTreeMap::new();
    for building in contents.models.iter().flat_map(|model| &model.replaced_buildings) {
        let element = match building.element {
            ModelTileElement::Node(id) => OsmElement::Node(id),
            ModelTileElement::Way(id) => OsmElement::Way(id),
            ModelTileElement::Relation(id) => OsmElement::Relation(id),
        };
        if let Some(id) = ProtomapsBasemapSchema.tile_feature_id(element) {
            replaced.entry(building.map_tile_zoom as i32).or_default().insert(id);
        }
    }
    replaced
}

/// What a thread of the store makes a tile's mesh with.
struct Maker {
    device: Arc<Device>,
    material: GroupLayout,
    sampler: Sampler,
    /// Decodes the textures whatever the GPU samples, which a test asks for.
    decodes: bool,
}

/// Why a tile did not become a mesh.
enum MakeError {
    /// The bytes are no tile this engine reads.
    Unreadable(String),
    Gpu(VulkanError),
}

impl Maker {
    fn mesh(&self, tile: Tile, bytes: &[u8]) -> Result<(ModelTileMesh, u64), MakeError> {
        let unreadable = |error: model_tile::ModelTileFormatError| MakeError::Unreadable(error.to_string());
        let contents = ModelTileContents::decode(bytes).map_err(unreadable)?;
        if (contents.zoom as i32, contents.x as i32, contents.y as i32) != (tile.z, tile.x, tile.y) {
            return Err(MakeError::Unreadable(format!("the tile says it is {}/{}/{}", contents.zoom, contents.x, contents.y)));
        }
        let (vertices, indices, blocks) = (&bytes[contents.vertex_range.clone()], &bytes[contents.index_range.clone()], &bytes[contents.texture_range.clone()]);
        if vertices.is_empty() || indices.is_empty() {
            return Err(MakeError::Unreadable("a tile with no geometry".to_owned()));
        }
        contents.check_geometry(vertices, indices).map_err(unreadable)?;
        let texture = &contents.texture;
        let Some(format) = astc_format(texture.block_edge) else {
            return Err(MakeError::Unreadable(format!("no format for ASTC {0}x{0}", texture.block_edge)));
        };
        let limits = &self.device.limits;
        if texture.width.max(texture.height) > limits.max_image_dimension2_d as usize || texture.layer_count > limits.max_image_array_layers as usize {
            return Err(MakeError::Unreadable(format!("textures of {}x{} in {} layers, more than this GPU holds", texture.width, texture.height, texture.layer_count)));
        }
        let name = format!("model tile {}/{}/{}", tile.z, tile.x, tile.y);
        let size = (texture.width as u32, texture.height as u32);
        let layers = Some(texture.layer_count as u32);
        let (image, texture_bytes) = if !self.decodes && self.device.samples_format(format) {
            let levels = texture_levels(texture, |level| texture.layer_byte_count(level));
            (Image::sampled_levels(&self.device, &name, format, size, layers, blocks, &levels).map_err(MakeError::Gpu)?, blocks.len())
        } else {
            let pixels = model_tile::astc::decode_rgba8(texture, blocks).map_err(unreadable)?;
            let levels = texture_levels(texture, |level| model_tile::astc::rgba8_layer_byte_count(texture, level));
            (Image::sampled_levels(&self.device, &name, vk::Format::R8G8B8A8_UNORM, size, layers, &pixels, &levels).map_err(MakeError::Gpu)?, pixels.len())
        };
        let vertex_buffer = Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::VERTEX_BUFFER, vertices).map_err(MakeError::Gpu)?;
        let index_buffer = Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::INDEX_BUFFER, indices).map_err(MakeError::Gpu)?;
        let material = Group::new(&self.material, &name, &[Resource::Image(&image), Resource::Sampler(&self.sampler)]).map_err(MakeError::Gpu)?;
        let mesh = ModelTileMesh {
            tile,
            index_count: contents.index_count as u32,
            bounds_minimum: contents.bounds_minimum,
            bounds_maximum: contents.bounds_maximum,
            position_matrix: contents.position_matrix().map(f64::from),
            replaced_building_ids: replaced_building_ids(&contents),
            vertices: vertex_buffer,
            indices: index_buffer,
            material,
        };
        Ok((mesh, (vertices.len() + indices.len() + texture_bytes) as u64))
    }

    /// The mesh of a tile's bytes, as a thread of the store makes it.
    fn load(&self, bytes: &dyn ModelTileBytes, tile: Tile, data: &[u8]) -> Loaded<ModelTileMesh> {
        match self.mesh(tile, data) {
            Ok((mesh, cost)) => Loaded::Mesh { mesh, cost },
            Err(MakeError::Unreadable(why)) => {
                // The bytes may be a kept file cut short: without it the archive is read again.
                bytes.discard(tile);
                log::warn!("model tile {}/{}/{} cannot be read ({why}). Its models are not drawn. Check that the model archive was baked for this version of the engine.", tile.z, tile.x, tile.y);
                Loaded::Empty
            }
            Err(MakeError::Gpu(error)) => {
                log::warn!("model tile {}/{}/{} was not put on the GPU: {error}", tile.z, tile.x, tile.y);
                Loaded::Failed
            }
        }
    }
}

/// A tile's bytes from the archive, as a thread of the store fetches them.
fn fetch(bytes: &dyn ModelTileBytes, tile: Tile) -> Fetched {
    match bytes.tile(tile) {
        Ok(Outcome::Tile(data)) => Fetched::Tile(data),
        Ok(Outcome::Missing) => Fetched::Empty,
        Ok(Outcome::ZoomMissing) => Fetched::ZoomMissing,
        Err(error) => {
            // Every wanted tile carries the same news: said once a while.
            static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
            let mut last = LAST.lock().expect("the last notice");
            if last.is_none_or(|last| last.elapsed() > Duration::from_secs(30)) {
                *last = Some(Instant::now());
                log::warn!("the model archive did not answer for the tile {}/{}/{} ({error}). Check that modelArchive names a PMTiles archive of model tiles.", tile.z, tile.x, tile.y);
            }
            Fetched::Failed
        }
    }
}

struct Pipelines {
    standing: Pipeline,
    /// A tile coming up out of the ground: what is still below it is not drawn.
    rising: Pipeline,
    caster: Pipeline,
}

impl Pipelines {
    fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, standing_frame: &GroupLayout, draws: &GroupLayout, material: &GroupLayout) -> Result<Pipelines, VulkanError> {
        let shader = Shader::new("model tiles", &globe_shader(SHADER, device.capabilities.clip_distances))?;
        let nothing = GroupLayout::new(device, "nothing", &[])?;
        let stride = ModelTileContents::VERTEX_STRIDE as u32;
        // The 16 bytes of a vertex, as the shader reads them: the position
        // in three of four shorts, the texture coordinate in the middle two
        // of the four from byte 4, the normal in two bytes and one, the layer.
        let whole = VertexBuffer {
            stride,
            is_per_instance: false,
            attributes: &[(0, vk::Format::R16G16B16A16_UNORM, 0), (1, vk::Format::R16G16B16A16_UNORM, 4), (2, vk::Format::R8G8_SNORM, 10), (3, vk::Format::R8_SNORM, 12), (4, vk::Format::R8_UINT, 13)],
        };
        let positions = VertexBuffer { stride, is_per_instance: false, attributes: &[(0, vk::Format::R16G16B16A16_UNORM, 0)] };
        let standing = PipelineDescription {
            name: "model tiles",
            shader: &shader,
            constants: &[],
            vertex: "modelTileVertex",
            fragment: "modelTileFragment",
            groups: &[standing_frame, draws, material],
            buffers: &[whole],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The models are wound counter-clockwise seen from outside.
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        let rising = PipelineDescription { name: "model tiles rising", constants: &[("kModelTileClipsBelowGround", 1.0)], ..standing };
        let mut world = Pipeline::all(device, pass, &[standing, rising])?.into_iter();
        let caster = Pipeline::new(
            device,
            caster_pass,
            &PipelineDescription { name: "model tile casters", vertex: "modelTileShadowVertex", fragment: "", groups: &[&nothing, draws], buffers: &[positions], cull: Cull::None, stencil: None, color: Color::Kept, ..standing },
        )?;
        let mut next = || world.next().expect("two pipelines");
        Ok(Pipelines { standing: next(), rising: next(), caster })
    }
}

/// A tile the frame draws: its mesh, its record, and whether it is still coming up.
struct Item {
    mesh: Arc<ModelTileMesh>,
    record: u32,
    is_rising: bool,
}

/// What a frame's model tiles came to, for the diagnostics and the tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ModelTileStats {
    /// The tiles the frame asked the store for.
    pub wanted: usize,
    /// Of those, the ones on their way.
    pub pending: usize,
    /// The tiles the frame draws.
    pub drawn: usize,
    /// The bytes the loaded tiles hold on the GPU.
    pub resident_bytes: u64,
}

/// The archive a store reads, and what it was made with: another of these is another store.
#[derive(Debug, Clone, PartialEq)]
struct StoreKey {
    url: String,
    headers: Vec<(String, String)>,
    disk_bytes: u64,
}

fn draws_of(device: &Arc<Device>, layout: &GroupLayout, records: usize) -> Result<(Buffer, Group), VulkanError> {
    let buffer = Buffer::per_frame(device, "model tile draws", vk::BufferUsageFlags::STORAGE_BUFFER, (records.max(32) * DRAW_BYTES) as u64)?;
    let group = Group::new(layout, "model tile draws", &[Resource::Buffer(&buffer)])?;
    Ok((buffer, group))
}

fn push_record(records: &mut Vec<u8>, model: &Mat4, depth_bias: f32) {
    for value in model {
        records.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    for value in [depth_bias, 0.0, 0.0, 0.0] {
        records.extend_from_slice(&value.to_le_bytes());
    }
}

/// Where a model tile stands in the frame's flat world: the matrix of its
/// space into the world, the one the map's own buildings of the tile take,
/// and the world units a unit of tile space takes.
pub fn placement(flat: &map_geo::FlatRenderState, tile: Tile, wrap: i32) -> (Mat4, f64) {
    let [x, y, size] = flat.tile_origin_and_size(tile.x, tile.y, tile.z, wrap);
    let scale = size / f64::from(ModelTileContents::TILE_EXTENT);
    ([scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, x, y, 0.0, 1.0], scale)
}

/// The archive's models, drawn.
pub struct ModelTilesSubsystem {
    device: Arc<Device>,
    pipelines: Pipelines,
    material_layout: GroupLayout,
    sampler: Sampler,
    draws_layout: GroupLayout,
    draws: Buffer,
    draws_group: Group,
    written: [u64; FRAMES],
    standing: SharedGroup,
    casters: SharedCasters,
    /// Where the drawn tiles name the map buildings their models stand in for.
    replaced: SharedReplacedBuildings,
    settings: ModelArchiveSettings,
    rise_seconds: f64,
    cache_dir: Option<PathBuf>,
    clears_disk: bool,
    decodes_textures: bool,
    /// The archive's store, `None` for a map without a model archive.
    store: Option<(StoreKey, ModelTileStore<ModelTileMesh>)>,
    rise: ExtrusionRise<WantedTile>,
    /// The level of detail the last frame showed.
    detail: Option<Detail>,
    /// The tiles the last frame drew, which stay on screen while the tiles of another level load.
    shown: HashSet<WantedTile>,
    /// The tiles the frame wants, and what they were worked out from: the coverage's version, the zoom of the level and the base map's.
    wanted: Vec<WantedTile>,
    wanted_tiles: Vec<Tile>,
    wanted_of: Option<(u32, Option<i32>, i32)>,
    /// The tiles the frame draws, and the name of what they were planned from.
    drawn: Vec<WantedTile>,
    planned_of: Option<u64>,
    shown_name: u64,
    states: HashMap<Tile, TileState>,
    ready: HashMap<Tile, Arc<ModelTileMesh>>,
    pending: HashSet<Tile>,
    records: Vec<u8>,
    items: Vec<Item>,
    caster_items: [Vec<(Arc<ModelTileMesh>, u32)>; 2],
    stats: ModelTileStats,
}

impl ModelTilesSubsystem {
    /// `standing` is the frame the buildings are drawn by, and `casters`
    /// where the tiles read what of the models casts into the light's
    /// windows. `replaced` is where the drawn tiles name the map buildings
    /// their models stand in for, which the map's tiles leave out.
    /// `cache_dir` is the host's folder for what is kept on disk.
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, standing: (GroupLayout, SharedGroup), casters: SharedCasters, replaced: SharedReplacedBuildings, settings: &ModelArchiveSettings, rise_seconds: f64, cache_dir: Option<PathBuf>, clears_disk: bool) -> Result<ModelTilesSubsystem, VulkanError> {
        let draws_layout = GroupLayout::new(device, "model tile draws", &[Binding::Storage])?;
        let material_layout = GroupLayout::new(device, "model tile textures", &[Binding::Image, Binding::Sampler])?;
        let pipelines = Pipelines::new(device, pass, caster_pass, &standing.0, &draws_layout, &material_layout)?;
        let (draws, draws_group) = draws_of(device, &draws_layout, 32)?;
        let mut subsystem = ModelTilesSubsystem {
            device: device.clone(),
            pipelines,
            material_layout,
            // A facade is seen at a slant more often than head on.
            sampler: Sampler::of_levels(device, 4)?,
            draws_layout,
            draws,
            draws_group,
            written: [0; FRAMES],
            standing: standing.1,
            casters,
            replaced,
            settings: settings.clone(),
            rise_seconds,
            cache_dir,
            clears_disk,
            decodes_textures: false,
            store: None,
            rise: ExtrusionRise::new(),
            detail: None,
            shown: HashSet::new(),
            wanted: Vec::new(),
            wanted_tiles: Vec::new(),
            wanted_of: None,
            drawn: Vec::new(),
            planned_of: None,
            shown_name: 0,
            states: HashMap::new(),
            ready: HashMap::new(),
            pending: HashSet::new(),
            records: Vec::new(),
            items: Vec::new(),
            caster_items: [Vec::new(), Vec::new()],
            stats: ModelTileStats::default(),
        };
        subsystem.remake_store();
        Ok(subsystem)
    }

    /// Takes new settings. Another archive, other headers or another disk
    /// quota is another store, and the tiles load again. The rest applies
    /// to the open map.
    pub fn set_settings(&mut self, settings: &ModelArchiveSettings, rise_seconds: f64) {
        self.rise_seconds = rise_seconds;
        if self.settings == *settings {
            return;
        }
        self.settings = settings.clone();
        self.remake_store();
    }

    /// Decodes the tiles' textures as they load even where the GPU samples
    /// ASTC: the path of a GPU that does not, which a test draws by.
    pub fn set_decodes_textures(&mut self, decodes: bool) {
        if self.decodes_textures != decodes {
            self.decodes_textures = decodes;
            self.store = None;
            self.remake_store();
        }
    }

    fn remake_store(&mut self) {
        let key = self.settings.archive_url.as_ref().map(|url| StoreKey { url: url.clone(), headers: self.settings.request_headers.clone(), disk_bytes: self.settings.disk_cache_size_in_bytes });
        match (key, &mut self.store) {
            (Some(key), Some((held, store))) if *held == key => store.set_cost_limit(self.settings.memory_budget_in_bytes),
            (Some(key), _) => {
                let source = ModelTileSource::new(&key.url, &key.headers, self.cache_dir.as_deref(), key.disk_bytes, self.clears_disk);
                self.set_bytes(key, Arc::new(source));
            }
            (None, _) => self.store = None,
        }
        if self.store.is_none() {
            self.forget_plan();
            self.detail = None;
        }
    }

    fn set_bytes(&mut self, key: StoreKey, bytes: Arc<dyn ModelTileBytes>) {
        let maker = Maker { device: self.device.clone(), material: self.material_layout.clone(), sampler: self.sampler.clone(), decodes: self.decodes_textures };
        let fetched = bytes.clone();
        let store = ModelTileStore::new(Arc::new(move |tile| fetch(fetched.as_ref(), tile)), Box::new(move |tile, data| maker.load(bytes.as_ref(), tile, data)), self.settings.memory_budget_in_bytes);
        self.store = Some((key, store));
        self.forget_plan();
    }

    /// Starts the frame's tiles over: another store holds other tiles.
    fn forget_plan(&mut self) {
        self.shown.clear();
        self.drawn.clear();
        (self.wanted_of, self.planned_of, self.shown_name) = (None, None, 0);
    }

    /// Whether tiles are on their way.
    pub fn is_loading(&self) -> bool {
        self.store.as_ref().is_some_and(|(_, store)| store.loading() > 0)
    }

    /// The wanted tiles that are not in yet.
    pub fn pending(&self) -> usize {
        self.stats.pending
    }

    /// Whether a tile is coming up out of the ground.
    pub fn is_rising(&self) -> bool {
        self.rise.is_animating()
    }

    pub fn stats(&self) -> ModelTileStats {
        self.stats
    }

    /// How long until a wanted tile that could not be fetched may be asked for again.
    pub fn retry_after(&self) -> Option<Duration> {
        self.store.as_ref().and_then(|(_, store)| store.retry_after(Instant::now()))
    }

    /// The network is back: the tiles waiting out a pause are asked for by the next frame.
    pub fn network_returned(&mut self) -> bool {
        self.store.as_mut().is_some_and(|(_, store)| store.network_returned())
    }

    /// Lets go of the tiles the last frame did not want: the system is short of memory.
    pub fn trim(&mut self) {
        if let Some((_, store)) = &mut self.store {
            store.trim();
        }
    }

    fn record(&mut self, context: &FrameContext) {
        self.records.clear();
        self.items.clear();
        self.caster_items.iter_mut().for_each(Vec::clear);
        self.stats = ModelTileStats::default();
        let Some((_, store)) = &mut self.store else {
            *self.casters.lock().expect("the model tiles' casters") = Default::default();
            *self.replaced.lock().expect("the replaced buildings") = ReplacedBuildings::default();
            return;
        };
        let view = context.view;
        let settings = &self.settings;
        let zooms = DetailZooms { minimum_zoom: settings.minimum_zoom, medium_detail_zoom: settings.medium_detail_zoom, high_detail_zoom: settings.high_detail_zoom, detail_switch_margin: settings.detail_switch_margin };
        let is_raised = view.presentation.surface_mode == SurfaceMode::Flat && context.planning_zoom >= settings.minimum_zoom;
        let detail = planner::detail(context.planning_zoom, self.detail, &zooms);
        self.detail = Some(detail);
        let now = Instant::now();
        store.take_landed(now);
        // Below the models' zoom the map's base tiles are coarser than every level and want none: nothing is loaded ahead.
        let base_map_zoom = if is_raised { view.target_zoom } else { i32::MAX };
        let zoom = planner::tile_zoom(detail, store.missing_zooms());
        // The same coverage wants the same tiles.
        let wanted_of = (view.content.coverage_version, zoom, base_map_zoom);
        if self.wanted_of != Some(wanted_of) {
            self.wanted_of = Some(wanted_of);
            self.wanted.clear();
            if let Some(zoom) = zoom {
                let visible = view.content.targets.iter().map(|target| VisibleTile { tile: Tile { z: target.tile.z, x: target.tile.x, y: target.tile.y }, wrap: target.tile.wrap });
                planner::wanted_tiles(visible, zoom, base_map_zoom, &mut self.wanted);
            }
            self.wanted_tiles.clear();
            for wanted in &self.wanted {
                if !self.wanted_tiles.contains(&wanted.tile) {
                    self.wanted_tiles.push(wanted.tile);
                }
            }
        }
        self.ready.clear();
        self.pending.clear();
        store.meshes(&self.wanted_tiles, now, &mut self.ready, &mut self.pending);
        let (ready, pending) = (&mut self.ready, &self.pending);
        // What the plan is a function of: while it stays, the last frame's draws stand.
        let mut planned_of = std::collections::hash_map::DefaultHasher::new();
        (wanted_of, is_raised, store.resident_version(), self.shown_name).hash(&mut planned_of);
        for tile in &self.wanted_tiles {
            (ready.contains_key(tile), pending.contains(tile)).hash(&mut planned_of);
        }
        let planned_of = planned_of.finish();
        if self.planned_of != Some(planned_of) {
            self.planned_of = Some(planned_of);
            self.drawn.clear();
            if is_raised && !self.wanted.is_empty() {
                self.states.clear();
                self.states.extend(self.wanted_tiles.iter().map(|tile| (*tile, if ready.contains_key(tile) { TileState::Ready } else if pending.contains(tile) { TileState::Pending } else { TileState::Absent })));
                let states = &self.states;
                let plan = planner::plan(&self.wanted, |tile| states.get(&tile).copied().unwrap_or(TileState::Absent), |tile| store.is_resident(tile), &self.shown);
                self.drawn.extend(plan.drawn);
            }
            // The tiles are in the flat map's space and draw there alone. Below their zoom they draw nothing.
            self.shown.clear();
            self.shown.extend(&self.drawn);
            // The name of what is shown, whatever its order.
            self.shown_name = self.drawn.iter().fold(self.drawn.len() as u64, |name, tile| {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                tile.hash(&mut hasher);
                name ^ hasher.finish()
            });
        }
        // A tile standing in for a wanted one is held as a wanted one is.
        for drawn in &self.drawn {
            if !ready.contains_key(&drawn.tile)
                && let Some(mesh) = store.held_mesh(drawn.tile)
            {
                ready.insert(drawn.tile, mesh);
            }
        }
        self.rise.advance(&self.drawn, context.time_seconds, self.rise_seconds, |a, b| a.wrap == b.wrap && a.tile.shares_ground_with(b.tile));
        self.stats = ModelTileStats { wanted: self.wanted_tiles.len(), pending: self.pending.len(), drawn: 0, resident_bytes: 0 };
        let depth_bias = settings.depth_bias_at(context.planning_zoom) as f32;
        let volume = Volume::new(&view.camera.projection_view);
        let windows = context.shadows.map(|shadows| [Some(&shadows.near), shadows.far.as_ref()]).unwrap_or([None, None]);
        let lights = windows.map(|window| window.map(|window| (window.light_projection_view, Volume::new(&window.light_projection_view))));
        let mut contents = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
        // A drawn tile, in view or not, names the buildings its models stand in for. A tile not yet in names nothing, and the buildings stand.
        let mut replaced = ReplacedBuildings::default();
        let mut named = HashSet::new();
        for drawn_tile in &self.drawn {
            let Some(mesh) = self.ready.get(&drawn_tile.tile) else { continue };
            if named.insert(mesh.tile) {
                replaced.form_union(&mesh.replaced_building_ids);
            }
            let (placed, scale) = placement(&view.presentation.flat, mesh.tile, drawn_tile.wrap);
            // Coming up out of the ground whole: the tile is lowered by what
            // is left of its tallest model's height, so its models keep
            // their shape and the tallest tops come out first.
            let height_scale = self.rise.height_scale(drawn_tile, context.time_seconds);
            let depth = (1.0 - height_scale) * f64::from(mesh.bounds_maximum[2].max(0.0)) * scale;
            let mut model = matrix::multiply(&placed, &mesh.position_matrix);
            model[14] -= depth;
            let (minimum, maximum) = (mesh.bounds_minimum.map(f64::from), mesh.bounds_maximum.map(f64::from));
            let center = [placed[12] + (minimum[0] + maximum[0]) * 0.5 * scale, placed[13] + (minimum[1] + maximum[1]) * 0.5 * scale, (minimum[2] + maximum[2]) * 0.5 * scale - depth];
            let radius = (0..3).map(|axis| (maximum[axis] - minimum[axis]).powi(2)).sum::<f64>().sqrt() * 0.5 * scale;
            if radius <= 0.0 {
                continue;
            }
            for (window, light) in lights.iter().enumerate() {
                let Some((light_projection_view, light_volume)) = light else { continue };
                if !light_volume.holds_sphere(center, radius) {
                    continue;
                }
                let record = (self.records.len() / DRAW_BYTES) as u32;
                push_record(&mut self.records, &matrix::multiply(light_projection_view, &model), 0.0);
                self.caster_items[window].push((mesh.clone(), record));
                (mesh.tile, drawn_tile.wrap, depth.to_bits()).hash(&mut contents[window]);
            }
            if !volume.holds_sphere(center, radius) {
                continue;
            }
            let record = (self.records.len() / DRAW_BYTES) as u32;
            push_record(&mut self.records, &model, depth_bias);
            self.items.push(Item { mesh: mesh.clone(), record, is_rising: height_scale < 1.0 });
        }
        store.evict();
        self.stats.drawn = self.items.len();
        self.stats.resident_bytes = store.resident_cost();
        // The frame's handles of the meshes go with it: a tile let go is freed.
        self.ready.clear();
        let mut casters = self.casters.lock().expect("the model tiles' casters");
        casters.casts = [!self.caster_items[0].is_empty(), !self.caster_items[1].is_empty()];
        casters.contents = contents.map(|contents| contents.finish());
        *self.replaced.lock().expect("the replaced buildings") = replaced;
    }

    fn encode_tiles(&self, pass: &mut Pass<'_>) {
        if self.items.is_empty() {
            return;
        }
        let standing = self.standing.lock().expect("the standing frame");
        for (pipeline, rising) in [(&self.pipelines.standing, false), (&self.pipelines.rising, true)] {
            if !self.items.iter().any(|item| item.is_rising == rising) {
                continue;
            }
            pass.set_pipeline(pipeline);
            pass.set_group(0, &standing);
            pass.set_group(1, &self.draws_group);
            pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
            for item in self.items.iter().filter(|item| item.is_rising == rising) {
                pass.set_group(2, &item.mesh.material);
                pass.set_vertex_buffer(0, &item.mesh.vertices, 0);
                pass.set_index_buffer(&item.mesh.indices, 0, vk::IndexType::UINT32);
                pass.draw_indexed(0..item.mesh.index_count, 0, item.record..item.record + 1);
            }
        }
    }

    fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let items = &self.caster_items[window];
        if items.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipelines.caster);
        pass.set_group(1, &self.draws_group);
        for (mesh, record) in items {
            pass.set_vertex_buffer(0, &mesh.vertices, 0);
            pass.set_index_buffer(&mesh.indices, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..mesh.index_count, 0, *record..*record + 1);
        }
    }
}

impl RenderSubsystem for ModelTilesSubsystem {
    fn name(&self) -> &'static str {
        "model tiles"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters, RenderLayer::SceneModels]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.record(context);
        if self.records.is_empty() {
            return Ok(());
        }
        if self.records.len() as u64 > self.draws.size() {
            (self.draws, self.draws_group) = draws_of(&self.device, &self.draws_layout, (self.records.len() / DRAW_BYTES).next_power_of_two())?;
            self.written = [0; FRAMES];
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.records.hash(&mut hasher);
        // Never zero, which is a copy that holds nothing.
        let contents = hasher.finish() | 1;
        if self.written[frame.slot()] != contents {
            self.written[frame.slot()] = contents;
            frame.write(&self.draws, 0, &self.records);
        }
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.scene_models_enabled |= !self.items.is_empty();
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::SceneModels => self.encode_tiles(pass),
            RenderLayer::ShadowCasters => self.encode_casters(pass, 0),
            RenderLayer::FarShadowCasters => self.encode_casters(pass, 1),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_record_is_laid_out_as_the_shader_reads_it() {
        let source = globe_shader(SHADER, true);
        let module = naga::front::wgsl::parse_str(&source).expect("the shader parses");
        let (_, record) = module.types.iter().find(|(_, kind)| kind.name.as_deref() == Some("ModelTileDraw")).expect("the record");
        let naga::TypeInner::Struct { members, span } = &record.inner else { panic!("a struct") };
        assert_eq!(*span as usize, DRAW_BYTES);
        assert_eq!(members.iter().map(|member| member.offset).collect::<Vec<_>>(), [0, 64, 68, 72, 76]);
        let mut records = Vec::new();
        push_record(&mut records, &matrix::IDENTITY, 0.25);
        assert_eq!(records.len(), DRAW_BYTES);
        assert_eq!(f32::from_le_bytes(records[64..68].try_into().expect("four bytes")), 0.25);
    }

    #[test]
    fn a_tile_stands_where_the_maps_own_tile_does() {
        let flat = map_geo::FlatRenderState { pan: [0.0, 0.0], render_map_size: 4096.0 * 4.0 };
        // Zoom 2 has four tiles a side, each of the tile's own extent here: a unit of tile space is a unit of the world.
        let (placed, scale) = placement(&flat, Tile { z: 2, x: 2, y: 1 }, 0);
        assert_eq!(scale, 1.0);
        assert_eq!((placed[12], placed[13]), (0.0, 0.0), "the south west corner of the tile east and north of the middle");
        let (wrapped, _) = placement(&flat, Tile { z: 2, x: 2, y: 1 }, 1);
        assert_eq!(wrapped[12], 4096.0 * 4.0);
    }

    #[test]
    fn the_levels_of_a_texture_lie_level_by_level_a_layer_after_another() {
        let texture = model_tile::contents::Texture { width: 8, height: 8, mip_level_count: 2, block_edge: 4, layer_count: 2 };
        let levels = texture_levels(&texture, |level| texture.layer_byte_count(level));
        let places: Vec<(u32, u32, u64, [u32; 2])> = levels.iter().map(|level| (level.level, level.layer, level.offset, level.size)).collect();
        // Four blocks of 16 bytes a layer of the first level, one of the second.
        assert_eq!(places, [(0, 0, 0, [8, 8]), (0, 1, 64, [8, 8]), (1, 0, 128, [4, 4]), (1, 1, 144, [4, 4])]);
        assert_eq!(astc_format(6), Some(vk::Format::ASTC_6X6_UNORM_BLOCK));
        assert_eq!(astc_format(7), None);
    }
}
