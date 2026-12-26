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
//! A model hides the map's buildings that name it: the frame's drawn tiles
//! say the ids of their models (`SharedDrawnModels`), and the buildings'
//! drawer leaves those out of the same frame (`tiles::hidden_buildings`).
//! A tile coming up over standing buildings takes their height, so a model
//! never rises out of the middle of one (`tiles::buildings::SharedStanding`).
//!
//! The shader is the core's `model-tile.wgsl`. A tile's textures are ASTC
//! where the GPU samples it, and decoded as the tile loads elsewhere.

pub mod planner;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use map_camera::SurfaceMode;
use map_frame::planner::T;
use map_geo::matrix::{self, Mat4};
use map_style::schema::default::ProtomapsBasemapSchema;
use map_style::schema::{OsmElement, TileSchema};
use model_tile::contents::Model as ModelTileModel;
use model_tile::{ModelTileContents, ModelTileElement};

use planner::{Detail, DetailZooms, Tile, TileState, VisibleTile, WantedTile};

use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::scene_models::math::Volume;
use crate::settings::ModelArchiveSettings;
use crate::tiles::archive::Archive;
use crate::tiles::buildings::{ExtrusionRise, STANDING_DEPTH, STANDING_STENCIL, SharedStanding};
use crate::tiles::hidden_buildings::{ArchiveModelFootprint, SharedReplacedBuildings};
use crate::tiles::pipelines::{globe_shader, stencil};
use crate::tiles::subsystem::{SharedCasters, SharedGroup, StandingResources};
use crate::versioned_tiles::source::{TileBytes, VersionedTileSource, is_addressed_template};
use crate::versioned_tiles::store::{Fetched, Loaded, VersionedTileStore};
use crate::versioned_tiles::{Kind, share_ground};
use crate::vulkan::image::LevelTexels;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, VertexBuffer};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The archive of models the engine's style files name.
pub const HOSTED_ARCHIVE_URL: &str = "https://tiles.immersivemap.dev/models.pmtiles";
/// The hosted archive's tiles by address, at zooms 14, 15 and 16, each with an ETag of its own.
pub const HOSTED_TILE_URL_TEMPLATE: &str = "https://tiles.immersivemap.dev/models/{z}/{x}/{y}.tile";

/// The model tiles as they are loaded, at the zooms the levels of detail are baked into (`Detail`).
pub const KIND: Kind = Kind { name: "model tiles", folder: "immersivemap-model-tiles", layout: "v1", extension: "immt", zooms: &[14, 15, 16], archive: Archive::of_model_tiles, loads: 4 };
/// Dedicated cache folder for the distant-horizon landmark archive so primary & landmark caches never collide.
pub const LANDMARK_KIND: Kind = Kind { name: "landmark tiles", folder: "immersivemap-landmark-tiles", ..KIND };

/// What to check when the archive does not answer.
const SOURCE_HINT: &str = "Check that modelArchive names a PMTiles archive of model tiles.";

/// The ids of the models drawn this frame, by which the map's buildings
/// they stand in for are hidden: written by the model tiles, which update
/// before the map's tiles, and read by these.
pub type SharedDrawnModels = Arc<Mutex<Arc<BTreeSet<String>>>>;

/// The bytes of a draw record, the shader's `ModelTileDraw` (112 bytes):
/// `mat4x4f` (64) + `depthBias`, `nightFactor`, `landmarkUplight`, `isLandmark` (16)
/// + `groundZ`, `modelSeed`, `padding0`, `padding1` (16)
/// + `tileOriginAndScale: vec4f` (16).
pub const DRAW_BYTES: usize = 112;

/// Default minimum zoom for distant-horizon archive landmarks (`lmk_*`).
pub const LANDMARK_MINIMUM_ZOOM: f64 = 12.0;
/// Guaranteed cardinal ground view distance (metres) for archive landmarks (`z14` horizon).
pub const LANDMARK_VIEW_DISTANCE_METERS: f64 = 4_500.0;

const SHADER: &str = "scene-models/shaders/model-tile.wgsl";

/// Returns `true` if a baked model ID belongs to an Endure landmark (`lmk_*`).
/// Note: Barrelman (`bm_*`) models stay excluded so they use their authored per-vertex
/// night_emissive / _FLOODLIGHT bytes (14-15) instead of blanket `landmarkUplight`.
pub fn is_landmark_model_id(id: &str) -> bool {
    id.starts_with("lmk_")
}

/// Deterministic 32-bit FNV-1a tile hash seed fed into `ModelTileDraw.modelSeed` for the
/// procedural night window mask (matches Swift `ModelTile.metal` & Core bit-for-bit).
pub fn model_tile_window_seed(z: u32, x: u32, y: u32) -> u32 {
    let mut h = 2_166_136_261u32;
    for v in [z, x, y] {
        h = (h ^ v).wrapping_mul(16_777_619);
    }
    h
}

/// Partitions a model tile's models (sorted by `first_index`) into coalesced contiguous
/// index ranges for regular models vs Endure landmarks (`is_landmark_model_id`).
pub fn partition_model_index_ranges(models: &[ModelTileModel], total_index_count: u32) -> (Vec<Range<u32>>, Vec<Range<u32>>) {
    if models.is_empty() {
        #[allow(clippy::single_range_in_vec_init)]
        let regular = if total_index_count > 0 { vec![0..total_index_count] } else { Vec::new() };
        return (regular, Vec::new());
    }
    let mut entries: Vec<(u32, u32, bool)> = models
        .iter()
        .filter_map(|m| {
            let start = u32::try_from(m.first_index).ok()?;
            let count = u32::try_from(m.index_count).ok()?;
            if count == 0 {
                return None;
            }
            let end = start.saturating_add(count).min(total_index_count);
            (start < end).then_some((start, end, is_landmark_model_id(&m.id)))
        })
        .collect();
    entries.sort_unstable_by_key(|&(start, end, _)| (start, end));

    let mut regular: Vec<Range<u32>> = Vec::new();
    let mut landmark: Vec<Range<u32>> = Vec::new();
    let push_coalesced = |ranges: &mut Vec<Range<u32>>, start: u32, end: u32| {
        if let Some(last) = ranges.last_mut()
            && start <= last.end
        {
            last.end = last.end.max(end);
        } else {
            ranges.push(start..end);
        }
    };
    for (start, end, is_landmark) in entries {
        if is_landmark {
            push_coalesced(&mut landmark, start, end);
        } else {
            push_coalesced(&mut regular, start, end);
        }
    }
    (regular, landmark)
}

/// Lightweight metadata retained per baked model on `ModelTileMesh` for ray picking & footprint suppression.
#[derive(Debug, Clone, PartialEq)]
pub struct PickableArchiveModel {
    pub id: String,
    pub is_landmark: bool,
    pub latitude: f64,
    pub longitude: f64,
    pub altitude_meters: f32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub primary_osm_id: Option<u64>,
}

/// Hit returned by [`ModelTilesSubsystem::pick_models`] at exact lifted world placement.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelTilePickHit {
    pub t_world: f64,
    pub osm_id: u64,
    pub tile_key: String,
    pub lng: f64,
    pub lat: f64,
    pub elev_m: f32,
    pub distance_m: f32,
    pub model_id: String,
    pub landmark_slug: String,
}

/// Exact placement of one model tile actually drawn in the most recent frame, retained for CPU ray picking.
struct DrawnModelTilePlacement {
    tile_key: String,
    mesh: Arc<ModelTileMesh>,
    ox: f64,
    oy: f64,
    scale: f64,
    lift_world_z: f64,
    depth: f64,
    landmarks_only: bool,
}

/// A model tile on the GPU: one vertex buffer, one index buffer and one
/// array of textures for every model of the tile.
pub struct ModelTileMesh {
    pub tile: Tile,
    /// Every index of the tile: what one draw of it takes.
    pub index_count: u32,
    pub regular_index_ranges: Vec<Range<u32>>,
    pub landmark_index_ranges: Vec<Range<u32>>,
    pub models: Vec<PickableArchiveModel>,
    /// The bounds of the whole tile, in tile space.
    pub bounds_minimum: [f32; 3],
    pub bounds_maximum: [f32; 3],
    /// The vertices' stored positions into tile space: the first matrix a vertex of the tile takes.
    pub position_matrix: Mat4,
    /// The ids of the tile's models, letter for letter as the buildings they stand in for name them.
    pub model_ids: BTreeSet<String>,
    /// Subset of `model_ids` belonging solely to `lmk_*` landmark models.
    pub landmark_model_ids: BTreeSet<String>,
    /// The tile feature ids of the map buildings the tile's models stand
    /// in for, the ones the map's schema can name, by the zoom of the map
    /// tiles each list is for.
    pub replaced_building_ids: BTreeMap<i32, BTreeSet<u64>>,
    /// Subset of `replaced_building_ids` belonging solely to `lmk_*` landmark models.
    pub landmark_replaced_building_ids: BTreeMap<i32, BTreeSet<u64>>,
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
/// Returns `(all_replaced, landmark_only_replaced)`.
fn replaced_building_ids(contents: &ModelTileContents) -> (BTreeMap<i32, BTreeSet<u64>>, BTreeMap<i32, BTreeSet<u64>>) {
    let mut replaced: BTreeMap<i32, BTreeSet<u64>> = BTreeMap::new();
    let mut landmark_replaced: BTreeMap<i32, BTreeSet<u64>> = BTreeMap::new();
    for model in &contents.models {
        let is_landmark = is_landmark_model_id(&model.id);
        for building in &model.replaced_buildings {
            let element = match building.element {
                ModelTileElement::Node(id) => OsmElement::Node(id),
                ModelTileElement::Way(id) => OsmElement::Way(id),
                ModelTileElement::Relation(id) => OsmElement::Relation(id),
            };
            if let Some(id) = ProtomapsBasemapSchema.tile_feature_id(element) {
                replaced.entry(building.map_tile_zoom as i32).or_default().insert(id);
                if is_landmark {
                    landmark_replaced.entry(building.map_tile_zoom as i32).or_default().insert(id);
                }
            }
        }
    }
    (replaced, landmark_replaced)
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
        let (regular_index_ranges, landmark_index_ranges) = partition_model_index_ranges(&contents.models, contents.index_count as u32);
        let (replaced_ids, landmark_replaced_ids) = replaced_building_ids(&contents);
        let models: Vec<PickableArchiveModel> = contents
            .models
            .iter()
            .map(|m| PickableArchiveModel {
                is_landmark: is_landmark_model_id(&m.id),
                primary_osm_id: m.primary_osm_id(),
                id: m.id.clone(),
                latitude: m.latitude,
                longitude: m.longitude,
                altitude_meters: m.altitude_meters,
                bounds_min: m.bounds_minimum,
                bounds_max: m.bounds_maximum,
            })
            .collect();
        let mesh = ModelTileMesh {
            tile,
            index_count: contents.index_count as u32,
            regular_index_ranges,
            landmark_index_ranges,
            models,
            bounds_minimum: contents.bounds_minimum,
            bounds_maximum: contents.bounds_maximum,
            position_matrix: contents.position_matrix().map(f64::from),
            model_ids: contents.models.iter().map(|model| model.id.clone()).collect(),
            landmark_model_ids: contents.models.iter().filter(|model| is_landmark_model_id(&model.id)).map(|model| model.id.clone()).collect(),
            replaced_building_ids: replaced_ids,
            landmark_replaced_building_ids: landmark_replaced_ids,
            vertices: vertex_buffer,
            indices: index_buffer,
            material,
        };
        Ok((mesh, (vertices.len() + indices.len() + texture_bytes) as u64))
    }

    /// The mesh of a tile's bytes, as a thread of the store makes it.
    fn load(&self, bytes: &dyn TileBytes, tile: Tile, data: &[u8]) -> Loaded<ModelTileMesh> {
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
                Loaded::Failed { retry_after: None }
            }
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
    fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        reflection_pass: &FramePass,
        standing_frame: &GroupLayout,
        draws: &GroupLayout,
        material: &GroupLayout,
    ) -> Result<(Pipelines, Pipeline), VulkanError> {
        let shader = Shader::new("model tiles", &globe_shader(SHADER, device.capabilities.clip_distances))?;
        let nothing = GroupLayout::new(device, "nothing", &[])?;
        let stride = ModelTileContents::VERTEX_STRIDE as u32;
        // The 16 bytes of a vertex, as the shader reads them: the position
        // in three of four shorts, the texture coordinate in the middle two
        // of the four from byte 4, the normal in two bytes and one, the layer,
        // and bytes 14-15 (`R8G8_UNORM`) for night emissive class & floodlight.
        let whole = VertexBuffer {
            stride,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R16G16B16A16_UNORM, 0),
                (1, vk::Format::R16G16B16A16_UNORM, 4),
                (2, vk::Format::R8G8_SNORM, 10),
                (3, vk::Format::R8_SNORM, 12),
                (4, vk::Format::R8_UINT, 13),
                (5, vk::Format::R8G8_UNORM, 14),
            ],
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
        let reflection = Pipeline::new(
            device,
            reflection_pass,
            &PipelineDescription {
                name: "model tiles reflection",
                constants: &[("kModelTileClipsBelowGround", 1.0)],
                cull: Cull::None,
                stencil: None,
                ..standing
            },
        )?;
        let mut next = || world.next().expect("two pipelines");
        Ok((Pipelines { standing: next(), rising: next(), caster }, reflection))
    }
}

/// Candidate drawn model tile handed to the water planar reflection drawer.
pub struct ModelTileReflectionCandidate {
    mesh: Arc<ModelTileMesh>,
    model: Mat4,
    center_xy: [f64; 2],
    is_landmark: bool,
    night_factor: f32,
    landmark_uplight: f32,
    model_seed: u32,
    tile_origin_and_scale: [f32; 4],
}

/// Shared state drawing archive model tiles into Endure's half-res water planar reflection pass.
/// Zero GPU work when water reflection is inactive.
pub struct ModelTileReflectionState {
    device: Arc<Device>,
    pipeline: Pipeline,
    standing_res: StandingResources,
    camera_buffer: Buffer,
    standing_group: Group,
    shadow_map_raw: vk::Image,
    draws_layout: GroupLayout,
    draws: Buffer,
    draws_group: Group,
    candidates: Vec<ModelTileReflectionCandidate>,
    prepared: Vec<(Arc<ModelTileMesh>, u32, bool)>,
    records: Vec<u8>,
}

/// Shared handle connecting `ModelTilesSubsystem` (producer) and `EndureWorldSubsystem` (reflection pass consumer).
pub type SharedModelTileReflection = Arc<Mutex<Option<ModelTileReflectionState>>>;

impl ModelTileReflectionState {
    fn new(
        device: &Arc<Device>,
        pipeline: Pipeline,
        standing_res: StandingResources,
        initial_shadow_map: &Image,
        draws_layout: GroupLayout,
    ) -> Result<Self, VulkanError> {
        let camera_buffer = Buffer::per_frame(device, "model tile refl camera", vk::BufferUsageFlags::UNIFORM_BUFFER, 80)?;
        let standing_group = standing_res.make_group(&camera_buffer, initial_shadow_map, "model tile refl standing")?;
        let (draws, draws_group) = draws_of(device, &draws_layout, 16)?;
        Ok(Self {
            device: device.clone(),
            pipeline,
            standing_res,
            camera_buffer,
            standing_group,
            shadow_map_raw: initial_shadow_map.raw(),
            draws_layout,
            draws,
            draws_group,
            candidates: Vec::new(),
            prepared: Vec::new(),
            records: Vec::new(),
        })
    }

    pub fn clear_prepared(&mut self) {
        self.prepared.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &mut self,
        frame: &Frame,
        mirror_pv: &[f32; 16],
        mirror_eye: [f64; 3],
        clip_z_world: f32,
        camera_eye: [f64; 3],
        meters_per_unit: f32,
        shadow_map: &Image,
    ) -> Result<(), VulkanError> {
        self.prepared.clear();
        self.records.clear();
        if self.candidates.is_empty() {
            return Ok(());
        }
        for cand in &self.candidates {
            let dist_m = (cand.center_xy[0] - camera_eye[0]).hypot(cand.center_xy[1] - camera_eye[1]) * f64::from(meters_per_unit);
            if dist_m > 3200.0 {
                continue;
            }
            let record = (self.records.len() / DRAW_BYTES) as u32;
            push_record(
                &mut self.records,
                &cand.model,
                0.0,
                cand.night_factor,
                cand.landmark_uplight,
                cand.is_landmark,
                clip_z_world,
                cand.model_seed,
                cand.tile_origin_and_scale,
            );
            self.prepared.push((cand.mesh.clone(), record, cand.is_landmark));
        }
        if self.prepared.is_empty() {
            return Ok(());
        }
        if shadow_map.raw() != self.shadow_map_raw {
            self.standing_group = self.standing_res.make_group(&self.camera_buffer, shadow_map, "model tile refl standing")?;
            self.shadow_map_raw = shadow_map.raw();
        }
        let mut cam_bytes = [0u8; 80];
        for (i, v) in mirror_pv.iter().enumerate() {
            cam_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        cam_bytes[64..68].copy_from_slice(&(mirror_eye[0] as f32).to_le_bytes());
        cam_bytes[68..72].copy_from_slice(&(mirror_eye[1] as f32).to_le_bytes());
        cam_bytes[72..76].copy_from_slice(&(mirror_eye[2] as f32).to_le_bytes());
        cam_bytes[76..80].copy_from_slice(&0.0f32.to_le_bytes());
        frame.write(&self.camera_buffer, 0, &cam_bytes);

        if self.records.len() as u64 > self.draws.size() {
            (self.draws, self.draws_group) = draws_of(&self.device, &self.draws_layout, (self.records.len() / DRAW_BYTES).next_power_of_two())?;
        }
        frame.write(&self.draws, 0, &self.records);
        Ok(())
    }

    pub fn encode(&self, pass: &mut Pass<'_>) {
        if self.prepared.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_group(0, &self.standing_group);
        pass.set_group(1, &self.draws_group);
        for (mesh, record, is_landmark) in &self.prepared {
            let ranges = if *is_landmark { &mesh.landmark_index_ranges } else { &mesh.regular_index_ranges };
            if ranges.is_empty() {
                continue;
            }
            pass.set_group(2, &mesh.material);
            pass.set_vertex_buffer(0, &mesh.vertices, 0);
            pass.set_index_buffer(&mesh.indices, 0, vk::IndexType::UINT32);
            for range in ranges {
                pass.draw_indexed(range.clone(), 0, *record..*record + 1);
            }
        }
    }
}

/// A tile the frame draws: its mesh, its record, whether it is rising, and whether it draws landmark ranges.
struct Item {
    mesh: Arc<ModelTileMesh>,
    record: u32,
    is_rising: bool,
    is_landmark: bool,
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

#[allow(clippy::too_many_arguments)]
fn push_record(records: &mut Vec<u8>, model: &Mat4, depth_bias: f32, night_factor: f32, landmark_uplight: f32, is_landmark: bool, ground_z: f32, model_seed: u32, tile_origin_and_scale: [f32; 4]) {
    for value in model {
        records.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    records.extend_from_slice(&depth_bias.to_le_bytes());
    records.extend_from_slice(&night_factor.to_le_bytes());
    records.extend_from_slice(&landmark_uplight.to_le_bytes());
    records.extend_from_slice(&(if is_landmark { 1.0f32 } else { 0.0f32 }).to_le_bytes());
    records.extend_from_slice(&ground_z.to_le_bytes());
    records.extend_from_slice(&model_seed.to_le_bytes());
    records.extend_from_slice(&0.0f32.to_le_bytes());
    records.extend_from_slice(&0.0f32.to_le_bytes());
    for value in tile_origin_and_scale {
        records.extend_from_slice(&value.to_le_bytes());
    }
}

/// Slab ray-AABB intersection returning nearest positive `t` if hit.
fn ray_aabb_intersect(origin: [f64; 3], dir: [f64; 3], aabb_min: [f64; 3], aabb_max: [f64; 3]) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = f64::INFINITY;
    for i in 0..3 {
        if dir[i].abs() < 1e-12 {
            if origin[i] < aabb_min[i] || origin[i] > aabb_max[i] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[i];
            let mut t0 = (aabb_min[i] - origin[i]) * inv;
            let mut t1 = (aabb_max[i] - origin[i]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some(tmin)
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
    /// Where the drawn tiles name their models.
    drawn_models: SharedDrawnModels,
    /// The map's buildings as the last frame stood them.
    standing_buildings: SharedStanding,
    /// Shared Endure suppression state (model footprints for trees/props + replaced IDs).
    replaced: SharedReplacedBuildings,
    settings: ModelArchiveSettings,
    rise_seconds: f64,
    cache_dir: Option<PathBuf>,
    clears_disk: bool,
    decodes_textures: bool,
    /// The archive's store, `None` for a map without a model archive.
    store: Option<(StoreKey, VersionedTileStore<ModelTileMesh>)>,
    /// Optional dedicated distant-horizon landmark store (`set_landmark_archive`, `landmarks_only`).
    horizon_store: Option<(StoreKey, VersionedTileStore<ModelTileMesh>)>,
    /// Dedicated landmark archive URL (`None` = fall back to primary archive for horizon landmarks).
    landmark_archive_url: Option<String>,
    /// Solar night factor in `[0, 1]` driving nocturnal darkening, vertical window mask, and landmark uplight.
    night_factor: f32,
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
    last_drawn_tiles: Vec<DrawnModelTilePlacement>,
    caster_items: [Vec<(Arc<ModelTileMesh>, u32, bool)>; 2],
    shared_reflection: SharedModelTileReflection,
    stats: ModelTileStats,
}

impl ModelTilesSubsystem {
    /// `standing` is the frame the buildings are drawn by, and `casters`
    /// where the tiles read what of the models casts into the light's
    /// windows. `drawn_models` is where the drawn tiles name their models,
    /// whose buildings the map's tiles leave out, and `standing_buildings`
    /// where those tiles say which buildings stand.
    /// `cache_dir` is the host's folder for what is kept on disk.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        reflection_pass: &FramePass,
        standing: (GroupLayout, SharedGroup),
        standing_res: StandingResources,
        initial_shadow_map: &Image,
        shared_reflection: SharedModelTileReflection,
        casters: SharedCasters,
        drawn_models: SharedDrawnModels,
        standing_buildings: SharedStanding,
        replaced: SharedReplacedBuildings,
        settings: &ModelArchiveSettings,
        rise_seconds: f64,
        cache_dir: Option<PathBuf>,
        clears_disk: bool,
    ) -> Result<ModelTilesSubsystem, VulkanError> {
        let draws_layout = GroupLayout::new(device, "model tile draws", &[Binding::Storage])?;
        let material_layout = GroupLayout::new(device, "model tile textures", &[Binding::Image, Binding::Sampler])?;
        let (pipelines, p_reflection) = Pipelines::new(device, pass, caster_pass, reflection_pass, &standing.0, &draws_layout, &material_layout)?;
        let (draws, draws_group) = draws_of(device, &draws_layout, 32)?;
        let refl_state = ModelTileReflectionState::new(device, p_reflection, standing_res, initial_shadow_map, draws_layout.clone())?;
        *shared_reflection.lock().expect("model tile reflection") = Some(refl_state);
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
            drawn_models,
            standing_buildings,
            replaced,
            settings: settings.clone(),
            rise_seconds,
            cache_dir,
            clears_disk,
            decodes_textures: false,
            store: None,
            horizon_store: None,
            landmark_archive_url: None,
            night_factor: 0.0,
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
            last_drawn_tiles: Vec::new(),
            caster_items: [Vec::new(), Vec::new()],
            shared_reflection,
            stats: ModelTileStats::default(),
        };
        subsystem.remake_store();
        Ok(subsystem)
    }

    /// Opens or clears a dedicated distant-horizon landmark archive (`landmarks.pmtiles` or
    /// `{z}/{x}/{y}.tile` template). When `None`, horizon landmarks fall back to the primary store.
    pub fn set_landmark_archive(&mut self, url: Option<String>) {
        let normalized = url.and_then(|raw| {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        });
        if self.landmark_archive_url == normalized {
            return;
        }
        self.landmark_archive_url = normalized;
        self.remake_horizon_store();
    }

    /// Sets the `[0, 1]` solar night factor driving nocturnal darkening, vertical window mask,
    /// and warm architectural floodlight uplighting on `lmk_*` landmarks.
    pub fn set_night_factor(&mut self, night: f32) {
        self.night_factor = if night.is_finite() { night.clamp(0.0, 1.0) } else { 0.0 };
    }

    /// Ray-picks currently drawn archive/landmark models at their exact lifted world placement,
    /// returning the nearest positive hit.
    pub fn pick_models(&self, ray_origin: [f64; 3], ray_dir: [f64; 3], meters_per_unit: f64) -> Option<ModelTilePickHit> {
        let mut best: Option<ModelTilePickHit> = None;
        for drawn in &self.last_drawn_tiles {
            for model in &drawn.mesh.models {
                if drawn.landmarks_only && !model.is_landmark {
                    continue;
                }
                let w0 = [
                    drawn.ox + f64::from(model.bounds_min[0]) * drawn.scale,
                    drawn.oy + f64::from(model.bounds_min[1]) * drawn.scale,
                    f64::from(model.bounds_min[2]) * drawn.scale + drawn.lift_world_z - drawn.depth,
                ];
                let w1 = [
                    drawn.ox + f64::from(model.bounds_max[0]) * drawn.scale,
                    drawn.oy + f64::from(model.bounds_max[1]) * drawn.scale,
                    f64::from(model.bounds_max[2]) * drawn.scale + drawn.lift_world_z - drawn.depth,
                ];
                let aabb_min = [w0[0].min(w1[0]), w0[1].min(w1[1]), w0[2].min(w1[2])];
                let aabb_max = [w0[0].max(w1[0]), w0[1].max(w1[1]), w0[2].max(w1[2])];
                let Some(t_world) = ray_aabb_intersect(ray_origin, ray_dir, aabb_min, aabb_max) else {
                    continue;
                };
                if t_world > 0.0 && best.as_ref().is_none_or(|b| t_world < b.t_world) {
                    best = Some(ModelTilePickHit {
                        t_world,
                        osm_id: model.primary_osm_id.unwrap_or(0),
                        tile_key: drawn.tile_key.clone(),
                        lng: model.longitude,
                        lat: model.latitude,
                        elev_m: model.altitude_meters,
                        distance_m: (t_world * meters_per_unit) as f32,
                        model_id: model.id.clone(),
                        landmark_slug: if model.is_landmark { model.id.clone() } else { String::new() },
                    });
                }
            }
        }
        best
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
        self.remake_horizon_store();
    }

    /// Decodes the tiles' textures as they load even where the GPU samples
    /// ASTC: the path of a GPU that does not, which a test draws by.
    pub fn set_decodes_textures(&mut self, decodes: bool) {
        if self.decodes_textures != decodes {
            self.decodes_textures = decodes;
            self.store = None;
            self.horizon_store = None;
            self.remake_store();
            self.remake_horizon_store();
        }
    }

    fn remake_store(&mut self) {
        let key = self.settings.archive_url.as_ref().map(|url| StoreKey { url: url.clone(), headers: self.settings.request_headers.clone(), disk_bytes: self.settings.disk_cache_size_in_bytes });
        match (key, &mut self.store) {
            (Some(key), Some((held, store))) if *held == key => store.set_cost_limit(self.settings.memory_budget_in_bytes),
            (Some(key), _) => {
                // The hosted archive's tiles, or any addressed `{z}/{x}/{y}` template, are read at their addresses.
                let template = if key.url == HOSTED_ARCHIVE_URL {
                    Some(HOSTED_TILE_URL_TEMPLATE)
                } else if is_addressed_template(&key.url) {
                    Some(key.url.as_str())
                } else {
                    None
                };
                let source = VersionedTileSource::of_archive(KIND, &key.url, template, &key.headers, self.cache_dir.as_deref(), key.disk_bytes, self.clears_disk);
                self.set_bytes(key, Arc::new(source));
            }
            (None, _) => self.store = None,
        }
        if self.store.is_none() {
            self.forget_plan();
            self.detail = None;
        }
    }

    fn remake_horizon_store(&mut self) {
        let key = self.landmark_archive_url.as_ref().map(|url| StoreKey { url: url.clone(), headers: self.settings.request_headers.clone(), disk_bytes: self.settings.disk_cache_size_in_bytes });
        match (key, &mut self.horizon_store) {
            (Some(key), Some((held, store))) if *held == key => store.set_cost_limit(self.settings.memory_budget_in_bytes),
            (Some(key), _) => {
                let template = is_addressed_template(&key.url).then_some(key.url.as_str());
                let source = VersionedTileSource::of_archive(LANDMARK_KIND, &key.url, template, &key.headers, self.cache_dir.as_deref(), key.disk_bytes, self.clears_disk);
                let maker = Maker { device: self.device.clone(), material: self.material_layout.clone(), sampler: self.sampler.clone(), decodes: self.decodes_textures };
                let bytes: Arc<dyn TileBytes> = Arc::new(source);
                let fetched = bytes.clone();
                let store = VersionedTileStore::new(LANDMARK_KIND, Arc::new(move |tile| Fetched::from(fetched.as_ref(), tile, LANDMARK_KIND, SOURCE_HINT)), Box::new(move |tile, data| maker.load(bytes.as_ref(), tile, data)), self.settings.memory_budget_in_bytes);
                self.horizon_store = Some((key, store));
            }
            (None, _) => self.horizon_store = None,
        }
    }

    fn set_bytes(&mut self, key: StoreKey, bytes: Arc<dyn TileBytes>) {
        let maker = Maker { device: self.device.clone(), material: self.material_layout.clone(), sampler: self.sampler.clone(), decodes: self.decodes_textures };
        let fetched = bytes.clone();
        let store = VersionedTileStore::new(KIND, Arc::new(move |tile| Fetched::from(fetched.as_ref(), tile, KIND, SOURCE_HINT)), Box::new(move |tile, data| maker.load(bytes.as_ref(), tile, data)), self.settings.memory_budget_in_bytes);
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
        self.store.as_ref().is_some_and(|(_, store)| store.loading() > 0) || self.horizon_store.as_ref().is_some_and(|(_, store)| store.loading() > 0)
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
        let now = Instant::now();
        let a = self.store.as_ref().and_then(|(_, store)| store.retry_after(now));
        let b = self.horizon_store.as_ref().and_then(|(_, store)| store.retry_after(now));
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        }
    }

    /// The network is back: the tiles waiting out a pause are asked for by the next frame.
    pub fn network_returned(&mut self) -> bool {
        let primary = self.store.as_mut().is_some_and(|(_, store)| store.network_returned());
        let horizon = self.horizon_store.as_mut().is_some_and(|(_, store)| store.network_returned());
        primary || horizon
    }

    /// Lets go of the tiles the last frame did not want: the system is short of memory.
    pub fn trim(&mut self) {
        if let Some((_, store)) = &mut self.store {
            store.trim();
        }
        if let Some((_, store)) = &mut self.horizon_store {
            store.trim();
        }
    }

    fn record(&mut self, context: &FrameContext) {
        self.records.clear();
        self.items.clear();
        self.last_drawn_tiles.clear();
        self.caster_items.iter_mut().for_each(Vec::clear);
        self.stats = ModelTileStats::default();
        if self.store.is_none() && self.horizon_store.is_none() {
            *self.casters.lock().expect("the model tiles' casters") = Default::default();
            self.replaced.lock().expect("the replaced buildings").clear_model_archive();
            *self.drawn_models.lock().expect("the drawn models") = Arc::default();
            return;
        }
        let view = context.view;
        let settings = &self.settings;
        let zooms = DetailZooms { minimum_zoom: settings.minimum_zoom, medium_detail_zoom: settings.medium_detail_zoom, high_detail_zoom: settings.high_detail_zoom, detail_switch_margin: settings.detail_switch_margin };
        let is_raised = view.presentation.surface_mode == SurfaceMode::Flat && context.planning_zoom >= settings.minimum_zoom;
        let is_landmark_raised = view.presentation.surface_mode == SurfaceMode::Flat && context.planning_zoom >= LANDMARK_MINIMUM_ZOOM;
        let detail = planner::detail(context.planning_zoom, self.detail, &zooms);
        self.detail = Some(detail);
        let now = Instant::now();
        if let Some((_, store)) = &mut self.store {
            store.take_landed(now);
        }
        if let Some((_, horizon_store)) = &mut self.horizon_store {
            horizon_store.take_landed(now);
        }

        // Primary near-field wanted tiles.
        let base_map_zoom = if is_raised { view.target_zoom } else { i32::MAX };
        let zoom = self.store.as_ref().and_then(|(_, store)| planner::tile_zoom(detail, store.missing_zooms()));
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
        // Distant-horizon landmark tiles (z14) when a dedicated landmark archive is configured.
        let horizon_missing_low = self
            .horizon_store
            .as_ref()
            .is_none_or(|(_, s)| s.missing_zooms().contains(&Detail::Low.tile_zoom()));
        let volume = Volume::new(&view.camera.projection_view);
        let horizon_wanted: Vec<WantedTile> = if is_landmark_raised && !horizon_missing_low {
            let cs = view.presentation.camera_state;
            let lat_rad = map_geo::projection::latitude_from_normalized_world_y(cs.center_world_mercator[1]);
            let lon_rad = map_geo::projection::longitude_from_normalized_world_x(cs.center_world_mercator[0]);
            let max_h = 900.0 * map_geo::projection::world_units_per_meter(lat_rad, view.presentation.flat.render_map_size);
            planner::landmark_horizon_tiles(lat_rad.to_degrees(), lon_rad.to_degrees(), 0, &self.wanted, LANDMARK_VIEW_DISTANCE_METERS)
                .into_iter()
                .filter(|cand| {
                    let [ox, oy, size] = view.presentation.flat.tile_origin_and_size(cand.tile.x, cand.tile.y, cand.tile.z, cand.wrap);
                    let center = [ox + size * 0.5, oy + size * 0.5, max_h * 0.5];
                    let radius = (2.0 * size * size + max_h * max_h).sqrt() * 0.5;
                    volume.holds_sphere(center, radius)
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut drawn_entries: Vec<(WantedTile, bool, Arc<ModelTileMesh>)> = Vec::new();
        let mut total_pending = 0usize;
        let mut total_resident_bytes = 0u64;

        if let Some((_, store)) = &mut self.store {
            self.ready.clear();
            self.pending.clear();
            store.meshes(&self.wanted_tiles, now, &mut self.ready, &mut self.pending);
            let (ready, pending) = (&mut self.ready, &self.pending);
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
                self.shown.clear();
                self.shown.extend(&self.drawn);
                self.shown_name = self.drawn.iter().fold(self.drawn.len() as u64, |name, tile| {
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    tile.hash(&mut hasher);
                    name ^ hasher.finish()
                });
            }
            for drawn in &self.drawn {
                if !ready.contains_key(&drawn.tile)
                    && let Some(mesh) = store.held_mesh(drawn.tile)
                {
                    ready.insert(drawn.tile, mesh);
                }
            }
            for &drawn in &self.drawn {
                if let Some(mesh) = ready.get(&drawn.tile) {
                    drawn_entries.push((drawn, false, mesh.clone()));
                }
            }
            total_pending += pending.len();
            store.evict();
            total_resident_bytes += store.resident_cost();
            self.ready.clear();
        } else {
            self.drawn.clear();
            self.shown.clear();
        }

        if !horizon_wanted.is_empty() {
            let mut h_unique = Vec::with_capacity(horizon_wanted.len());
            for w in &horizon_wanted {
                if !h_unique.contains(&w.tile) {
                    h_unique.push(w.tile);
                }
            }
            let has_horizon_store = self.horizon_store.is_some();
            let target_store = self.horizon_store.as_mut().or(self.store.as_mut());
            if let Some((_, h_store)) = target_store {
                let mut h_ready = HashMap::new();
                let mut h_pending = HashSet::new();
                h_store.meshes(&h_unique, now, &mut h_ready, &mut h_pending);
                for &tile in &horizon_wanted {
                    if self.drawn.iter().any(|near| near.wrap == tile.wrap && share_ground(near.tile, tile.tile)) {
                        continue;
                    }
                    if let Some(mesh) = h_ready.get(&tile.tile) {
                        drawn_entries.push((tile, true, mesh.clone()));
                    } else if h_pending.contains(&tile.tile) {
                        total_pending += 1;
                    }
                }
                h_store.evict();
                if has_horizon_store {
                    total_resident_bytes += h_store.resident_cost();
                }
            }
        }

        let all_drawn: Vec<WantedTile> = drawn_entries.iter().map(|(t, _, _)| *t).collect();
        {
            let standing = self.standing_buildings.lock().expect("the standing buildings");
            let overlap = |a: &WantedTile, b: &WantedTile| a.wrap == b.wrap && share_ground(a.tile, b.tile);
            // Over standing buildings a tile takes the height of the ones that have stood the longest.
            let standing_since = |tile: &WantedTile| standing.iter().filter(|standing| standing.square.wrap == tile.wrap && share_ground(standing.square.tile, tile.tile)).map(|standing| standing.since).reduce(f64::min);
            self.rise.advance_over(&all_drawn, context.time_seconds, self.rise_seconds, overlap, standing_since);
        }
        self.stats = ModelTileStats { wanted: self.wanted_tiles.len() + horizon_wanted.len(), pending: total_pending, drawn: 0, resident_bytes: total_resident_bytes };
        let depth_bias = settings.depth_bias_at(context.planning_zoom) as f32;
        let night_factor = self.night_factor;
        let landmark_uplight = if night_factor > 0.01 { night_factor } else { 0.0 };
        let windows = context.shadows.map(|shadows| [Some(&shadows.near), shadows.far.as_ref()]).unwrap_or([None, None]);
        let lights = windows.map(|window| window.map(|window| (window.light_projection_view, Volume::new(&window.light_projection_view))));
        let mut contents = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];

        // A drawn tile, in view or not, names its models. A tile not yet in names nothing, and the buildings stand.
        let mut drawn_models: BTreeSet<String> = BTreeSet::new();
        let mut replaced_by_zoom: BTreeMap<i32, BTreeSet<u64>> = BTreeMap::new();
        let mut refl_candidates: Vec<ModelTileReflectionCandidate> = Vec::new();
        let mut model_footprints: Vec<ArchiveModelFootprint> = Vec::new();
        let mut named_full = HashSet::new();
        let mut named_landmark = HashSet::new();

        for (drawn_tile, landmarks_only, mesh) in &drawn_entries {
            let drawn_tile = *drawn_tile;
            let landmarks_only = *landmarks_only;
            let has_regular = !landmarks_only && !mesh.regular_index_ranges.is_empty();
            let has_landmark = !mesh.landmark_index_ranges.is_empty();
            if !has_regular && !has_landmark {
                continue;
            }
            if landmarks_only {
                if named_landmark.insert(mesh.tile) {
                    drawn_models.extend(mesh.landmark_model_ids.iter().cloned());
                    for (&z, ids) in &mesh.landmark_replaced_building_ids {
                        replaced_by_zoom.entry(z).or_default().extend(ids);
                    }
                    for model in &mesh.models {
                        if model.is_landmark
                            && let Some(fp) = ArchiveModelFootprint::from_model_tile_bounds(mesh.tile.z as u32, mesh.tile.x as u32, mesh.tile.y as u32, model.bounds_min, model.bounds_max)
                        {
                            model_footprints.push(fp);
                        }
                    }
                }
            } else if named_full.insert(mesh.tile) {
                drawn_models.extend(mesh.model_ids.iter().cloned());
                for (&z, ids) in &mesh.replaced_building_ids {
                    replaced_by_zoom.entry(z).or_default().extend(ids);
                }
                for model in &mesh.models {
                    if let Some(fp) = ArchiveModelFootprint::from_model_tile_bounds(mesh.tile.z as u32, mesh.tile.x as u32, mesh.tile.y as u32, model.bounds_min, model.bounds_max) {
                        model_footprints.push(fp);
                    }
                }
            }

            let (placed, scale) = placement(&view.presentation.flat, mesh.tile, drawn_tile.wrap);
            let height_scale = self.rise.height_scale(&drawn_tile, context.time_seconds);
            let depth = (1.0 - height_scale) * f64::from(mesh.bounds_maximum[2].max(0.0)) * scale;
            let (minimum, maximum) = (mesh.bounds_minimum.map(f64::from), mesh.bounds_maximum.map(f64::from));
            let extent = f64::from(ModelTileContents::TILE_EXTENT).max(1.0);
            let anchor_u = ((minimum[0] + maximum[0]) * 0.5 / extent).clamp(0.0, 1.0);
            let anchor_v = (1.0 - (minimum[1] + maximum[1]) * 0.5 / extent).clamp(0.0, 1.0);
            let lift_world_z = context
                .ground
                .and_then(|shared| {
                    let g = shared.lock().ok()?;
                    g.tile_lift(T { z: mesh.tile.z, x: mesh.tile.x, y: mesh.tile.y }, drawn_tile.wrap).map(|lift| lift.world_units(anchor_u, anchor_v))
                })
                .unwrap_or(0.0);

            let mut model = matrix::multiply(&placed, &mesh.position_matrix);
            model[14] += lift_world_z - depth;
            let center = [placed[12] + (minimum[0] + maximum[0]) * 0.5 * scale, placed[13] + (minimum[1] + maximum[1]) * 0.5 * scale, (minimum[2] + maximum[2]) * 0.5 * scale - depth + lift_world_z];
            let radius = (0..3).map(|axis| (maximum[axis] - minimum[axis]).powi(2)).sum::<f64>().sqrt() * 0.5 * scale;
            if radius <= 0.0 {
                continue;
            }

            let ground_z = lift_world_z as f32;
            let tile_lat_rad = map_geo::projection::latitude_from_normalized_world_y((f64::from(mesh.tile.y) + 0.5) / f64::from(1u32 << mesh.tile.z));
            let tile_wupm = map_geo::projection::world_units_per_meter(tile_lat_rad, view.presentation.flat.render_map_size);
            let meters_per_world_unit = (1.0 / tile_wupm.max(1e-12)) as f32;
            let model_seed = model_tile_window_seed(mesh.tile.z as u32, mesh.tile.x as u32, mesh.tile.y as u32);
            let tile_origin_and_scale = [placed[12] as f32, placed[13] as f32, (-depth + lift_world_z) as f32, meters_per_world_unit];

            for (window, light) in lights.iter().enumerate() {
                let Some((light_projection_view, light_volume)) = light else { continue };
                if !light_volume.holds_sphere(center, radius) {
                    continue;
                }
                let light_model = matrix::multiply(light_projection_view, &model);
                if has_regular {
                    let record = (self.records.len() / DRAW_BYTES) as u32;
                    push_record(&mut self.records, &light_model, 0.0, 0.0, 0.0, false, ground_z, model_seed, tile_origin_and_scale);
                    self.caster_items[window].push((mesh.clone(), record, false));
                }
                if has_landmark {
                    let record = (self.records.len() / DRAW_BYTES) as u32;
                    push_record(&mut self.records, &light_model, 0.0, 0.0, 0.0, true, ground_z, model_seed, tile_origin_and_scale);
                    self.caster_items[window].push((mesh.clone(), record, true));
                }
                (mesh.tile, drawn_tile.wrap, landmarks_only, depth.to_bits()).hash(&mut contents[window]);
            }

            if !volume.holds_sphere(center, radius) {
                continue;
            }
            self.last_drawn_tiles.push(DrawnModelTilePlacement {
                tile_key: format!("{}/{}/{}", mesh.tile.z, mesh.tile.x, mesh.tile.y),
                mesh: mesh.clone(),
                ox: placed[12],
                oy: placed[13],
                scale,
                lift_world_z,
                depth,
                landmarks_only,
            });
            let is_rising = height_scale < 1.0;
            if has_regular {
                let record = (self.records.len() / DRAW_BYTES) as u32;
                push_record(&mut self.records, &model, depth_bias, night_factor, 0.0, false, ground_z, model_seed, tile_origin_and_scale);
                self.items.push(Item { mesh: mesh.clone(), record, is_rising, is_landmark: false });
                refl_candidates.push(ModelTileReflectionCandidate {
                    mesh: mesh.clone(),
                    model,
                    center_xy: [center[0], center[1]],
                    is_landmark: false,
                    night_factor,
                    landmark_uplight: 0.0,
                    model_seed,
                    tile_origin_and_scale,
                });
            }
            if has_landmark {
                let record = (self.records.len() / DRAW_BYTES) as u32;
                push_record(&mut self.records, &model, depth_bias, night_factor, landmark_uplight, true, ground_z, model_seed, tile_origin_and_scale);
                self.items.push(Item { mesh: mesh.clone(), record, is_rising, is_landmark: true });
                refl_candidates.push(ModelTileReflectionCandidate {
                    mesh: mesh.clone(),
                    model,
                    center_xy: [center[0], center[1]],
                    is_landmark: true,
                    night_factor,
                    landmark_uplight,
                    model_seed,
                    tile_origin_and_scale,
                });
            }
        }
        if let Some(refl) = self.shared_reflection.lock().expect("model tile reflection").as_mut() {
            refl.candidates = refl_candidates;
        }
        self.stats.drawn = self.items.len();
        let mut casters = self.casters.lock().expect("the model tiles' casters");
        casters.casts = [!self.caster_items[0].is_empty(), !self.caster_items[1].is_empty()];
        casters.contents = contents.map(|contents| contents.finish());
        self.replaced.lock().expect("the replaced buildings").set_model_archive(replaced_by_zoom, model_footprints);
        // The same ids are the same set: what reads it compares the handle first.
        let mut shared = self.drawn_models.lock().expect("the drawn models");
        if **shared != drawn_models {
            *shared = Arc::new(drawn_models);
        }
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
                let ranges = if item.is_landmark { &item.mesh.landmark_index_ranges } else { &item.mesh.regular_index_ranges };
                if ranges.is_empty() {
                    continue;
                }
                pass.set_group(2, &item.mesh.material);
                pass.set_vertex_buffer(0, &item.mesh.vertices, 0);
                pass.set_index_buffer(&item.mesh.indices, 0, vk::IndexType::UINT32);
                for range in ranges {
                    pass.draw_indexed(range.clone(), 0, item.record..item.record + 1);
                }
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
        for (mesh, record, is_landmark) in items {
            let ranges = if *is_landmark { &mesh.landmark_index_ranges } else { &mesh.regular_index_ranges };
            if ranges.is_empty() {
                continue;
            }
            pass.set_vertex_buffer(0, &mesh.vertices, 0);
            pass.set_index_buffer(&mesh.indices, 0, vk::IndexType::UINT32);
            for range in ranges {
                pass.draw_indexed(range.clone(), 0, *record..*record + 1);
            }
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
    fn the_levels_are_at_the_zooms_the_tiles_are_asked_for() {
        assert_eq!(KIND.zooms, Detail::ALL.map(Detail::tile_zoom));
    }

    #[test]
    fn a_draw_record_is_laid_out_as_the_shader_reads_it() {
        let source = globe_shader(SHADER, true);
        let module = naga::front::wgsl::parse_str(&source).expect("the shader parses");
        let (_, record) = module.types.iter().find(|(_, kind)| kind.name.as_deref() == Some("ModelTileDraw")).expect("the record");
        let naga::TypeInner::Struct { members, span } = &record.inner else { panic!("a struct") };
        assert_eq!(*span as usize, DRAW_BYTES);
        assert_eq!(members.iter().map(|member| member.offset).collect::<Vec<_>>(), [0, 64, 68, 72, 76, 80, 84, 88, 92, 96]);
        let mut records = Vec::new();
        let seed = model_tile_window_seed(15, 5243, 12663);
        push_record(&mut records, &matrix::IDENTITY, 0.25, 0.8, 0.5, true, 1.5, seed, [10.0, 20.0, 30.0, 12.5]);
        assert_eq!(records.len(), DRAW_BYTES);
        assert_eq!(f32::from_le_bytes(records[64..68].try_into().expect("four bytes")), 0.25);
        assert_eq!(f32::from_le_bytes(records[68..72].try_into().expect("four bytes")), 0.8);
        assert_eq!(f32::from_le_bytes(records[72..76].try_into().expect("four bytes")), 0.5);
        assert_eq!(f32::from_le_bytes(records[76..80].try_into().expect("four bytes")), 1.0);
        assert_eq!(f32::from_le_bytes(records[80..84].try_into().expect("four bytes")), 1.5);
        assert_eq!(u32::from_le_bytes(records[84..88].try_into().expect("four bytes")), seed);
        assert_eq!(f32::from_le_bytes(records[108..112].try_into().expect("four bytes")), 12.5);
        assert!(is_landmark_model_id("lmk_lowpoly_empire_state_building"));
        assert!(!is_landmark_model_id("bm_sf-salesforce-tower"), "Barrelman models must stay excluded from blanket landmarkUplight");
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
