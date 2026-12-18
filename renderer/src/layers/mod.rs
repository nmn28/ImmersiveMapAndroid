// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The layers of the app's own data drawn over the map, a port of the
//! web's `layers` folder (the Swift `Layers`): zones, lines and points of
//! the sources an app registers, each layer saying which source it draws
//! and how. Reading GeoJSON, making a layer's mesh and the mesh's file are
//! the core's (`layer-mesh`), and so is the shader (`layers.wgsl`). Here
//! are the registered sources (`source`), the meshes on the GPU and on
//! disk (`cache`), the workers that read and build off the render thread,
//! the pipelines, the frame's draws and what a tap lands on (`pick`).
//!
//! A layer lies on the ground of whichever surface the frame shows, in a
//! render layer of its own (`RenderLayer::AppLayers`): after the flat
//! map's roads, after the globe's ground, so the names painted on the map
//! come over it on both. A layer draws its zones, then its lines, then the
//! lines of a single vertex, then its points, the layers in the order they
//! are set. On the flat map a chunk draws in the copy of the world nearest
//! the camera, and in its neighbours too at the zooms that show more than
//! one, and a chunk outside the view is not drawn. On the globe every
//! chunk is drawn, and the far side is cut on the GPU. A layer is not
//! tested against the ground's depth unless it asks to be
//! (`Layer::hides_behind_terrain`): the buildings and the trees cover it
//! through the surface mask bit they raise in the stencil. A layer lies on
//! the plane over the ground relief, as the Swift and web engines draw it,
//! and one that hides behind the terrain then lies in the raised ground's
//! depth band, so a mountain nearer the camera covers it.
//!
//! A layer is prepared when a frame first draws it: from its mesh on disk
//! when it was prepared before, and otherwise from its source's shapes,
//! which are read for it and whose mesh is then kept on disk. A layer
//! whose source or styles changed is prepared again, and the frames go on
//! drawing its last mesh until the new one is ready. A map without layers
//! has none of this, and nothing is compiled until a layer has something
//! to draw.

pub mod cache;
pub mod pick;
pub mod source;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};

use ash::vk;
use layer_mesh::mesh::Chunk;
use layer_mesh::mesh_file;
use map_camera::SurfaceMode;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::screen::Place;
use crate::tiles::pipelines::stencil;
use crate::tiles::subsystem::SharedGroup;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, StencilTest, VertexBuffer};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Pass, Pipeline, PipelineDescription, Resource, VulkanError};
pub use layer_mesh::content::{LayerStyles, NO_STYLE, PointStyle, PolygonStyle, PolylineStyle, ShapesBuilder, SourceContent, StyleRecord};
pub use layer_mesh::geojson::GeoJsonError;

use cache::MeshDiskCache;
use source::{Content, Read, SourceIdentity, SourceLibrary};
pub use source::{FlatShapes, LayerSourceData, LayerSourceError, SourceShapes};

/// The input limit of a map that is given none: 64 MB, about four million coordinates.
pub const DEFAULT_INPUT_LIMIT_BYTES: u64 = 64 * 1024 * 1024;
/// The disk cache limit of a map that is given none: 256 MB.
pub const DEFAULT_CACHE_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
/// The camera zoom under which the flat map can show more than one copy of the world across the view.
pub const WRAPPED_COPIES_BELOW_ZOOM: f64 = 4.0;
/// Where the layers sit in the ground's far-plane depth band (`LayerDepth`):
/// a step behind the names painted on the map, which draw over them, and
/// nearer than the ground and the roads.
pub const LAYER_DEPTH: f32 = 1.0 - 1210.0 * 3.2e-6;
const _: () = assert!(LAYER_DEPTH > crate::labels::surface::SURFACE_LABEL_DEPTH && LAYER_DEPTH < 1.0);
/// One draw's record, `LayerDraw` in layers.wgsl.
pub const DRAW_BYTES: usize = 80;
/// The vertex indices a line's or a disc's draw takes a record (`kLayerCornerSlots`).
const CORNER_SLOTS: u32 = 16;
/// The triangles of one segment's shape, over the ten corners the vertex
/// stage places: the body, then half an octagon at the start and one at the end.
pub const LINE_TEMPLATE: [u16; 24] = [0, 1, 5, 5, 1, 6, 0, 2, 4, 0, 4, 3, 0, 3, 1, 5, 7, 9, 5, 9, 8, 5, 8, 6];
/// The pixels a disc's edge adds round its extent, and one more for the rounding of the matrices.
const EDGE_SLACK_PIXELS: f64 = 2.0;
/// The surfaces a layer is drawn on, `kLayerSurface`: the flat map, the resting sphere, the unroll.
const SURFACES: usize = 3;
const WORKER_THREADS: usize = 2;

/// A layer of the app's own data: how one registered source is drawn (the Swift `ImmersiveMapLayer`).
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// The layer's identity among the map's layers.
    pub id: String,
    /// The name of the registered source the layer draws.
    pub source: String,
    /// How the shapes of each kind draw when they carry no style of their own.
    pub styles: LayerStyles,
    pub is_visible: bool,
    /// The camera zooms the layer draws at, both ends among them.
    pub zoom_range: (f64, f64),
    /// Whether the ground nearer the camera hides the layer.
    pub hides_behind_terrain: bool,
}

impl Layer {
    /// A layer that draws `source` in the styles a layer starts with, under the source's name.
    pub fn new(source: &str) -> Layer {
        Layer { id: source.to_owned(), source: source.to_owned(), styles: LayerStyles::default(), is_visible: true, zoom_range: (0.0, 30.0), hides_behind_terrain: false }
    }

    /// Whether the layer draws at the camera's `zoom`.
    pub fn draws(&self, zoom: f64) -> bool {
        self.is_visible && zoom >= self.zoom_range.0 && zoom <= self.zoom_range.1
    }
}

/// The shape of a layer a tap landed on.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerHit {
    pub layer_id: String,
    pub shape_id: u64,
    /// The place on the map under the tap: latitude and longitude, degrees.
    pub coordinate: [f64; 2],
}

/// What a layer's GPU form is made of: its source's data as of a revision
/// and the styles baked into it. A change of visibility, zoom range or how
/// the terrain hides it is not one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MeshKey {
    source: String,
    revision: u64,
    styles: [u32; layer_mesh::content::LAYER_STYLE_FLOATS],
}

impl MeshKey {
    fn new(layer: &Layer, revision: u64) -> MeshKey {
        MeshKey { source: layer.source.clone(), revision, styles: layer.styles.to_floats().map(f32::to_bits) }
    }
}

/// A layer on the GPU: its buffers and the chunks that draw from them. Never changed once made.
struct Mesh {
    key: MeshKey,
    fill_vertices: Option<Buffer>,
    fill_indices: Option<Buffer>,
    line_segments: Option<Buffer>,
    discs: Option<Buffer>,
    chunks: Vec<Chunk>,
}

impl Mesh {
    /// A mesh from its file's bytes (`mesh_file`), its blocks as the GPU
    /// takes them. `None` for bytes that are not a mesh of this version.
    fn from_file(device: &Arc<Device>, key: MeshKey, bytes: &[u8]) -> Option<Mesh> {
        let contents = mesh_file::decode(bytes, bytes.len())?;
        let buffer = |block: usize, name: &str, usage: vk::BufferUsageFlags| -> Result<Option<Buffer>, VulkanError> {
            let range = contents.blocks[block].clone();
            if range.is_empty() { Ok(None) } else { Buffer::with_contents(device, name, usage, &bytes[range]).map(Some) }
        };
        let made = (|| {
            Ok::<_, VulkanError>(Mesh {
                key,
                fill_vertices: buffer(0, "layer fill vertices", vk::BufferUsageFlags::VERTEX_BUFFER)?,
                fill_indices: buffer(1, "layer fill indices", vk::BufferUsageFlags::INDEX_BUFFER)?,
                line_segments: buffer(2, "layer line segments", vk::BufferUsageFlags::VERTEX_BUFFER)?,
                discs: buffer(3, "layer discs", vk::BufferUsageFlags::VERTEX_BUFFER)?,
                chunks: contents.chunks.clone(),
            })
        })();
        made.map_err(|error| log::error!("a layer's mesh was not made: {error}")).ok()
    }
}

/// Work for a thread that is not the render thread's.
enum Job {
    Read(Read),
    /// Loads a layer's mesh from the disk.
    Restore { layer: String, key: MeshKey, identity: SourceIdentity, styles: LayerStyles, cache: Arc<MeshDiskCache> },
    /// Builds a layer's mesh from its source's shapes, and keeps it on disk.
    Build { layer: String, key: MeshKey, content: Arc<Content>, identity: SourceIdentity, styles: LayerStyles, cache: Option<Arc<MeshDiskCache>> },
}

/// What a job came to.
enum Done {
    Read { name: String, revision: u64, outcome: Result<Content, LayerSourceError> },
    /// `mesh` is `None` when the disk holds none.
    Restored { layer: String, key: MeshKey, mesh: Option<Mesh> },
    /// `kept` says the disk has the mesh now.
    Built { layer: String, key: MeshKey, mesh: Option<Mesh>, kept: bool },
}

/// The device the workers make the meshes' buffers with, taken away when the layers go.
type SharedDevice = Arc<RwLock<Option<Arc<Device>>>>;

/// The threads that read the sources and prepare the meshes, started with the first job.
struct Workers {
    jobs: Option<Sender<Job>>,
    queue: Arc<Mutex<Receiver<Job>>>,
    done: Receiver<Done>,
    done_sender: Sender<Done>,
    device: SharedDevice,
    started: bool,
    /// The jobs given and not answered yet.
    in_flight: usize,
}

impl Workers {
    fn new(device: &Arc<Device>) -> Workers {
        let (jobs, queue) = std::sync::mpsc::channel();
        let (done_sender, done) = std::sync::mpsc::channel();
        Workers { jobs: Some(jobs), queue: Arc::new(Mutex::new(queue)), done, done_sender, device: Arc::new(RwLock::new(Some(device.clone()))), started: false, in_flight: 0 }
    }

    fn give(&mut self, job: Job) {
        if !self.started {
            self.started = true;
            for index in 0..WORKER_THREADS {
                let (queue, done, device) = (self.queue.clone(), self.done_sender.clone(), self.device.clone());
                if let Err(error) = std::thread::Builder::new().name(format!("map layers {index}")).spawn(move || work(&queue, &done, &device)) {
                    log::error!("a thread of the layers was not started: {error}");
                }
            }
        }
        if self.jobs.as_ref().is_some_and(|jobs| jobs.send(job).is_ok()) {
            self.in_flight += 1;
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        // Waits for a mesh being made, and leaves the ones after it nothing to be made with.
        *self.device.write().unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        // The threads end with their queue: a read under way is let go, not waited for.
        self.jobs = None;
    }
}

/// A worker's life: a job at a time until the layers are gone.
fn work(queue: &Mutex<Receiver<Job>>, done: &Sender<Done>, device: &RwLock<Option<Arc<Device>>>) {
    loop {
        let job = queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).recv();
        let Ok(job) = job else { return };
        let sent = match job {
            Job::Read((name, revision, data)) => {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| data.load())).unwrap_or_else(|_| Err(LayerSourceError::UnreadableFile("the source could not be read".to_owned())));
                done.send(Done::Read { name, revision, outcome })
            }
            Job::Restore { layer, key, identity, styles, cache } => {
                let name = MeshDiskCache::entry_name(&identity, &key.source, &styles);
                let bytes = name.as_ref().and_then(|name| cache.existing_file(name)).and_then(|path| std::fs::read(path).ok());
                let device = device.read().unwrap_or_else(|poisoned| poisoned.into_inner());
                let mesh = bytes.as_ref().zip(device.as_ref()).and_then(|(bytes, device)| Mesh::from_file(device, key.clone(), bytes));
                if let (Some(name), Some(_), None, Some(_)) = (&name, &bytes, &mesh, device.as_ref()) {
                    // Not a mesh of this version, or cut short: it is written anew by the build that follows.
                    cache.remove(name);
                }
                done.send(Done::Restored { layer, key, mesh })
            }
            Job::Build { layer, key, content, identity, styles, cache } => {
                let file = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| mesh_file::encode(&layer_mesh::mesh::build(&content.shapes.view(), &styles)))).ok();
                drop(content);
                let device = device.read().unwrap_or_else(|poisoned| poisoned.into_inner());
                let mesh = file.as_ref().zip(device.as_ref()).and_then(|(file, device)| Mesh::from_file(device, key.clone(), file));
                let kept = mesh.is_some()
                    && cache.filter(|cache| cache.is_enabled()).is_some_and(|cache| MeshDiskCache::entry_name(&identity, &key.source, &styles).is_some_and(|name| cache.store(file.as_deref().unwrap_or_default(), &name)));
                done.send(Done::Built { layer, key, mesh, kept })
            }
        };
        if sent.is_err() {
            return;
        }
    }
}

/// Whether a chunk of a layer can reach the view on the flat map, where a
/// chunk lies on the plane under one matrix (`LayerChunkCulling`). The
/// four corners of its box go to clip space, and the chunk is left out
/// when all four are beyond one edge of the view, or behind the camera.
/// Never leaves out a chunk that shows: the test is the box's, not the
/// shapes', and the edges are moved out by `reach_pixels`, what a line or
/// a point adds round its position on screen. `clip_from_local` is the
/// matrix a vertex of the chunk is drawn under, column-major.
pub fn chunk_is_visible(bounds_minimum: [f32; 2], bounds_maximum: [f32; 2], clip_from_local: &[f64; 16], reach_pixels: f64, viewport: [f64; 2]) -> bool {
    // A chunk no position was added to: nothing to leave out.
    if bounds_minimum[0].is_nan() || bounds_minimum[0] > bounds_maximum[0] || bounds_minimum[1].is_nan() || bounds_minimum[1] > bounds_maximum[1] {
        return true;
    }
    if viewport[0] <= 0.0 || viewport[1] <= 0.0 {
        return true;
    }
    let margin = [1.0 + (reach_pixels + EDGE_SLACK_PIXELS) * 2.0 / viewport[0], 1.0 + (reach_pixels + EDGE_SLACK_PIXELS) * 2.0 / viewport[1]];
    let m = clip_from_local;
    let corners = [[bounds_minimum[0], bounds_minimum[1]], [bounds_maximum[0], bounds_minimum[1]], [bounds_minimum[0], bounds_maximum[1]], [bounds_maximum[0], bounds_maximum[1]]].map(|[x, y]| {
        let (x, y) = (f64::from(x), f64::from(y));
        [m[0] * x + m[4] * y + m[12], m[1] * x + m[5] * y + m[13], m[3] * x + m[7] * y + m[15]]
    });
    // Each test is linear in clip space, so four corners on its far side
    // put the whole box there. The depth is not tested: a layer draws at
    // one depth of its own, whatever the camera's far plane.
    let is_outside = |test: usize, [x, y, w]: [f64; 3]| match test {
        0 => x + margin[0] * w < 0.0,
        1 => -x + margin[0] * w < 0.0,
        2 => y + margin[1] * w < 0.0,
        3 => -y + margin[1] * w < 0.0,
        _ => w <= 0.0,
    };
    !(0..5).any(|test| corners.iter().all(|&corner| is_outside(test, corner)))
}

/// The kinds of draw, in the order a layer draws them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Fill = 0,
    Line = 1,
    Disc = 2,
}

/// One draw of the frame.
#[derive(Debug, Clone, Copy)]
struct Draw {
    /// The layer's place among the layers.
    layer: u32,
    kind: Kind,
    behind_terrain: bool,
    start: u32,
    count: u32,
    /// The draw's record.
    record: u32,
}

/// What is on the GPU beside the meshes, made when a layer first has something to draw.
struct Gpu {
    /// Fill, line and disc of each surface over the ground, then behind the terrain.
    pipelines: Vec<Pipeline>,
    draw_layout: GroupLayout,
    draw_buffer: Buffer,
    draw_group: Group,
    line_template: Buffer,
    /// The records each frame's copy of the buffer holds, by their revision.
    written: [u64; FRAMES],
}

impl Gpu {
    fn pipeline(&self, surface: usize, behind_terrain: bool, kind: Kind) -> &Pipeline {
        &self.pipelines[(surface * 2 + usize::from(behind_terrain)) * 3 + kind as usize]
    }
}

/// Room for `size` bytes of draw records, and their group.
fn draws_of(device: &Arc<Device>, layout: &GroupLayout, size: u64) -> Result<(Buffer, Group), VulkanError> {
    let buffer = Buffer::per_frame(device, "layer draws", vk::BufferUsageFlags::STORAGE_BUFFER, size)?;
    let group = Group::new(layout, "layer draws", &[Resource::Buffer(&buffer)])?;
    Ok((buffer, group))
}

pub struct LayersSubsystem {
    device: Arc<Device>,
    pass: FramePass,
    /// The world's frame group, the tiles', with its layout: the camera, the ground fog and the globe.
    frame_layout: GroupLayout,
    frame_group: SharedGroup,
    library: SourceLibrary,
    /// The host's cache folder, `None` for a host with none: the meshes are then built in every launch.
    cache_base: Option<PathBuf>,
    cache: Option<Arc<MeshDiskCache>>,
    workers: Workers,
    layers: Vec<Layer>,
    meshes: HashMap<String, Arc<Mesh>>,
    /// The mesh of each layer, as `layers` has them.
    layer_meshes: Vec<Option<Arc<Mesh>>>,
    /// The key each layer is being prepared for, from the disk or from its shapes.
    preparing: HashMap<String, MeshKey>,
    /// The keys the disk holds no mesh for: these are built from shapes.
    missed_on_disk: HashSet<MeshKey>,
    /// The keys whose mesh could not be made: they are not tried in every frame.
    failed: HashSet<MeshKey>,
    /// Whether the layers, the sources or what is prepared changed since the layers were last looked over.
    dirty: bool,
    /// Whether each layer draws at the last frame's zoom.
    drawn: Vec<bool>,
    /// The layers a frame draws whose mesh is on its way.
    pending: usize,
    gpu: Option<Gpu>,
    surface: usize,
    /// The frame's draw records, and the ones the buffer was last given.
    records: Vec<u8>,
    written_records: Vec<u8>,
    records_revision: u64,
    draws: Vec<Draw>,
    /// A layer's chunks in view with their records, while its draws are listed.
    placed: Vec<(u32, u32)>,
    drawn_layers: usize,
    /// What a tap can land on: the layers the last frame drew whose shapes are at hand, by their place among the layers.
    pick: Vec<(u32, Arc<Content>)>,
}

impl LayersSubsystem {
    /// The layers over the world's frame group (`frame`, the tiles'), their
    /// meshes kept under `cache_base`. Nothing is read, built or compiled
    /// until a frame draws a layer.
    pub fn new(device: &Arc<Device>, pass: &FramePass, frame: (GroupLayout, SharedGroup), cache_base: Option<&Path>) -> LayersSubsystem {
        let mut layers = LayersSubsystem {
            device: device.clone(),
            pass: pass.clone(),
            frame_layout: frame.0,
            frame_group: frame.1,
            library: SourceLibrary::new(DEFAULT_INPUT_LIMIT_BYTES),
            cache_base: cache_base.map(Path::to_owned),
            cache: None,
            workers: Workers::new(device),
            layers: Vec::new(),
            meshes: HashMap::new(),
            layer_meshes: Vec::new(),
            preparing: HashMap::new(),
            missed_on_disk: HashSet::new(),
            failed: HashSet::new(),
            dirty: false,
            drawn: Vec::new(),
            pending: 0,
            gpu: None,
            surface: 0,
            records: Vec::new(),
            written_records: Vec::new(),
            records_revision: 0,
            draws: Vec::new(),
            placed: Vec::new(),
            drawn_layers: 0,
            pick: Vec::new(),
        };
        layers.set_limits(DEFAULT_INPUT_LIMIT_BYTES, DEFAULT_CACHE_LIMIT_BYTES);
        layers
    }

    /// The most memory the shapes that are read may take at one time, and
    /// the most disk the prepared layers may take, in bytes. A cache limit
    /// of zero keeps nothing.
    pub fn set_limits(&mut self, input_limit_bytes: u64, cache_limit_bytes: u64) {
        self.library.set_limit_bytes(input_limit_bytes);
        if self.cache.as_ref().map(|cache| cache.limit_bytes()) != Some(cache_limit_bytes) {
            self.cache = self.cache_base.as_ref().map(|base| Arc::new(MeshDiskCache::new(base, cache_limit_bytes)));
        }
        self.dirty = true;
    }

    /// Registers `data` under `name`, in the place of what was there. The same data again changes nothing.
    pub fn register(&mut self, name: &str, data: LayerSourceData) {
        self.dirty |= self.library.register(name, data);
    }

    /// Removes a source. A layer that names it draws nothing until a source is registered under the name again.
    pub fn unregister(&mut self, name: &str) {
        self.dirty |= self.library.unregister(name);
    }

    /// Replaces every layer, in the order they draw. A layer left out is let go, with its mesh.
    pub fn set_layers(&mut self, layers: Vec<Layer>) {
        if layers != self.layers {
            self.layers = layers;
            self.dirty = true;
            // The places among the layers are other ones: nothing is tapped until a frame draws them.
            self.pick.clear();
            self.layer_meshes.clear();
            self.draws.clear();
            if self.layers.is_empty() {
                // No frame looks the layers over while there are none: what they held goes here.
                self.meshes.clear();
                self.preparing.clear();
                self.drawn.clear();
                (self.pending, self.drawn_layers) = (0, 0);
                self.library.set_needed(Vec::new());
            }
        }
    }

    pub fn has_layers(&self) -> bool {
        !self.layers.is_empty()
    }

    /// Whether the shapes of every drawn source are kept at hand, for a tap
    /// to be tested against. Off, a drawn layer needs its mesh alone.
    pub fn set_picks_wanted(&mut self, wanted: bool) {
        self.dirty |= self.library.set_wants_shapes(wanted);
    }

    pub fn library(&self) -> &SourceLibrary {
        &self.library
    }

    /// The sources' failures, when one came or went (`SourceLibrary::take_failures`).
    #[allow(clippy::type_complexity)]
    pub fn take_failures(&mut self) -> Option<(Vec<(String, LayerSourceError)>, Vec<(String, LayerSourceError)>)> {
        self.library.take_failures()
    }

    /// The layers the last frame drew whose mesh is on its way: being
    /// loaded, its source being read, being built, or drawn from the mesh
    /// of what they were before a change.
    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Whether a source is being read or a mesh prepared: the host draws again when it is in.
    pub fn is_loading(&self) -> bool {
        !self.layers.is_empty() && (self.workers.in_flight > 0 || self.dirty)
    }

    /// The layers the last frame drew, and their draws.
    pub fn drawn_layers(&self) -> usize {
        self.drawn_layers
    }

    pub fn draw_count(&self) -> usize {
        self.draws.len()
    }

    /// Lets go of the meshes of the layers the last frame did not draw, and
    /// of the shapes nothing needs. Both come back when a frame draws the layer again.
    pub fn release_undrawn(&mut self) {
        let drawn: HashSet<&str> = self.layers.iter().zip(&self.drawn).filter(|(_, drawn)| **drawn).map(|(layer, _)| layer.id.as_str()).collect();
        self.meshes.retain(|id, _| drawn.contains(id.as_str()));
        self.library.release_unneeded();
        self.dirty = true;
    }

    /// The shape under a place of the map, by the frame last drawn: of the
    /// layer drawn last first, and within a layer its points, then its
    /// lines, then its zones, as they cover each other on screen.
    pub fn shape_at(&self, place: &Place, pixels_per_point: f64) -> Option<LayerHit> {
        self.pick.iter().rev().find_map(|(index, content)| {
            let layer = self.layers.get(*index as usize)?;
            let shape_id = pick::hit(content, &layer.styles, place, pixels_per_point)?;
            Some(LayerHit { layer_id: layer.id.clone(), shape_id, coordinate: crate::screen::coordinate_of(place.world) })
        })
    }

    /// Takes in what the workers finished since the last frame.
    fn take_done(&mut self) {
        while let Ok(done) = self.workers.done.try_recv() {
            self.workers.in_flight = self.workers.in_flight.saturating_sub(1);
            self.dirty = true;
            match done {
                Done::Read { name, revision, outcome } => {
                    if let Err(error) = &outcome {
                        log::warn!("the layer source {name:?} was not read: {error:?}");
                    }
                    self.library.finish_read(&name, revision, outcome);
                }
                Done::Restored { layer, key, mesh } => {
                    if self.preparing.get(&layer) != Some(&key) {
                        continue;
                    }
                    self.preparing.remove(&layer);
                    match mesh {
                        Some(mesh) => drop(self.meshes.insert(layer, Arc::new(mesh))),
                        // The next look builds the layer from its shapes.
                        None => drop(self.missed_on_disk.insert(key)),
                    }
                }
                Done::Built { layer, key, mesh, kept } => {
                    // The disk has it now: the next time it is loaded from there.
                    if kept {
                        self.missed_on_disk.remove(&key);
                    }
                    if self.preparing.get(&layer) != Some(&key) {
                        continue;
                    }
                    self.preparing.remove(&layer);
                    match mesh {
                        Some(mesh) => drop(self.meshes.insert(layer, Arc::new(mesh))),
                        None => drop(self.failed.insert(key)),
                    }
                }
            }
        }
    }

    /// Looks the layers over (the Swift `LayerMeshStore.meshes(for:)`):
    /// lets go of what is no longer set, starts the mesh of each drawn
    /// layer that has none of its key, from the disk first, and says which
    /// sources' shapes are needed for that and for the taps.
    fn prepare(&mut self) {
        self.dirty = false;
        let layers = &self.layers;
        self.meshes.retain(|id, _| layers.iter().any(|layer| layer.id == *id));
        self.preparing.retain(|id, _| layers.iter().any(|layer| layer.id == *id));
        // What was not found or not made under revisions long gone is not kept for good.
        if self.missed_on_disk.len() + self.failed.len() > 1024 {
            self.missed_on_disk.clear();
            self.failed.clear();
        }
        let cache = self.cache.clone().filter(|cache| cache.is_enabled());
        let (mut drawn_sources, mut building, mut jobs): (Vec<&str>, Vec<&str>, Vec<Job>) = (Vec::new(), Vec::new(), Vec::new());
        self.pending = 0;
        for (layer, &drawn) in layers.iter().zip(&self.drawn) {
            if drawn && !drawn_sources.contains(&layer.source.as_str()) {
                drawn_sources.push(&layer.source);
            }
            // A layer draws nothing when its source is not registered, cannot be read or was refused for the limit.
            let Some(state) = self.library.state(&layer.source).filter(|state| !state.is_failed) else {
                self.meshes.remove(&layer.id);
                self.preparing.remove(&layer.id);
                continue;
            };
            let key = MeshKey::new(layer, state.revision);
            if !drawn || self.meshes.get(&layer.id).is_some_and(|mesh| mesh.key == key) || self.failed.contains(&key) {
                continue;
            }
            self.pending += 1;
            let is_preparing = self.preparing.get(&layer.id) == Some(&key);
            // The disk first.
            if let Some(cache) = cache.as_ref().filter(|_| !self.missed_on_disk.contains(&key)) {
                if !is_preparing {
                    self.preparing.insert(layer.id.clone(), key.clone());
                    jobs.push(Job::Restore { layer: layer.id.clone(), key, identity: state.data.identity(), styles: layer.styles, cache: cache.clone() });
                }
                continue;
            }
            if !building.contains(&layer.source.as_str()) {
                building.push(&layer.source);
            }
            if let Some(content) = state.content.filter(|_| !is_preparing) {
                self.preparing.insert(layer.id.clone(), key.clone());
                jobs.push(Job::Build { layer: layer.id.clone(), key, content: content.clone(), identity: state.data.identity(), styles: layer.styles, cache: cache.clone() });
            }
        }
        // The shapes of a source are needed while a mesh is to be built from them, and while it is drawn when a tap is tested against them.
        let wants_shapes = self.library.wants_shapes();
        let needed: Vec<String> = drawn_sources.into_iter().filter(|source| wants_shapes || building.contains(source)).map(str::to_owned).collect();
        jobs.extend(self.library.set_needed(needed).into_iter().map(Job::Read));
        self.layer_meshes.clear();
        self.layer_meshes.extend(self.layers.iter().map(|layer| self.meshes.get(&layer.id).cloned()));
        for job in jobs {
            self.workers.give(job);
        }
    }

    /// The pipelines and the draws' buffer: the first frame with a layer to draw waits for them.
    fn make_gpu(&self) -> Result<Gpu, VulkanError> {
        let device = &self.device;
        let shader = Shader::new("layers", &crate::tiles::pipelines::globe_shader("layers/shaders/layers.wgsl", device.capabilities.clip_distances))?;
        let draw_layout = GroupLayout::new(device, "layer draws", &[Binding::Storage])?;
        let surfaces: [[(&str, f64); 1]; SURFACES] = std::array::from_fn(|surface| [("kLayerSurface", surface as f64)]);
        let fill_buffers = [VertexBuffer { stride: mesh_file::FILL_VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R32G32_SFLOAT, 0), (1, vk::Format::R8G8B8A8_UNORM, 8)] }];
        let line_buffers = [VertexBuffer {
            stride: mesh_file::LINE_SEGMENT_STRIDE as u32,
            is_per_instance: true,
            attributes: &[(0, vk::Format::R32G32_SFLOAT, 0), (1, vk::Format::R32G32_SFLOAT, 8), (2, vk::Format::R32_SFLOAT, 16), (3, vk::Format::R8G8B8A8_UINT, 20)],
        }];
        let disc_buffers = [VertexBuffer {
            stride: mesh_file::DISC_STRIDE as u32,
            is_per_instance: true,
            attributes: &[(0, vk::Format::R32G32_SFLOAT, 0), (1, vk::Format::R32_SFLOAT, 8), (2, vk::Format::R32_SFLOAT, 12), (3, vk::Format::R8G8B8A8_UNORM, 16), (4, vk::Format::R8G8B8A8_UNORM, 20)],
        }];
        let groups = [&self.frame_layout, &draw_layout];
        let mut descriptions = Vec::with_capacity(SURFACES * 6);
        for constants in &surfaces {
            for behind_terrain in [false, true] {
                let fill = PipelineDescription {
                    name: "layer fill",
                    shader: &shader,
                    constants,
                    vertex: "layerFillVertex",
                    fragment: "layerFillFragment",
                    groups: &groups,
                    buffers: &fill_buffers,
                    topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                    // A zone's triangles are counter-clockwise in render space, as the ground's: culling removes the far side of the planet.
                    cull: Cull::Clockwise,
                    // Never against the ground's depth, or against it, so the ground nearer the camera hides the layer. Never written.
                    depth: DepthTest { compare: if behind_terrain { vk::CompareOp::LESS } else { vk::CompareOp::ALWAYS }, writes: false, bias: 0 },
                    // Not where a building or a tree stands: the reference is zero.
                    stencil: Some(StencilTest { compare: vk::CompareOp::EQUAL, pass: vk::StencilOp::KEEP, read_mask: stencil::SURFACE_MASK_BIT, write_mask: 0 }),
                    color: Color::Blended(Blend::OVER),
                    subpass: Subpass::World,
                };
                descriptions.extend([
                    fill,
                    // A line is solid and its shape is its geometry, so it draws without blending. Its quads and a disc's are cut on the far side instead of culled.
                    PipelineDescription { name: "layer line", vertex: "layerLineVertex", fragment: "layerLineFragment", buffers: &line_buffers, cull: Cull::None, color: Color::Replaced, ..fill },
                    PipelineDescription { name: "layer disc", vertex: "layerPointVertex", fragment: "layerPointFragment", buffers: &disc_buffers, cull: Cull::None, ..fill },
                ]);
            }
        }
        let pipelines = Pipeline::all(device, &self.pass, &descriptions)?;
        // The next launch takes them from the file.
        device.save_pipelines();
        let line_template = Buffer::with_contents(device, "layer line template", vk::BufferUsageFlags::INDEX_BUFFER, &LINE_TEMPLATE.iter().flat_map(|index| index.to_le_bytes()).collect::<Vec<u8>>())?;
        let (draw_buffer, draw_group) = draws_of(device, &draw_layout, 64 * DRAW_BYTES as u64)?;
        drop(descriptions);
        Ok(Gpu { pipelines, draw_layout, draw_buffer, draw_group, line_template, written: [0; FRAMES] })
    }

    /// Lists the frame's draws and their records: the chunks of each drawn layer that are in view.
    fn list_draws(&mut self, context: &FrameContext) {
        let presentation = &context.view.presentation;
        let viewport = [f64::from(context.draw_width), f64::from(context.draw_height)];
        let screen = [context.draw_width as f32, context.draw_height as f32, context.pixels_per_point as f32, LAYER_DEPTH];
        let flat = self.surface == 0;
        let copies: &[i32] = if context.planning_zoom < WRAPPED_COPIES_BELOW_ZOOM { &[-1, 0, 1] } else { &[0] };
        let camera = &context.view.camera.projection_view;
        let centre_x = presentation.camera_state.center_world_mercator[0];
        // On the relief the raised ground keeps a depth band of its own: a layer that hides behind the terrain lies in it.
        let on_relief = flat && context.ground.is_some_and(|ground| ground.lock().expect("the ground heights").is_active());
        let (records, placed, draws) = (&mut self.records, &mut self.placed, &mut self.draws);
        let mut record = |tile: [f32; 4], relief_band: bool| {
            let index = (records.len() / DRAW_BYTES) as u32;
            for value in tile.into_iter().chain(screen).chain([if relief_band { 1.0 } else { 0.0 }]) {
                records.extend_from_slice(&value.to_le_bytes());
            }
            records.resize(records.len() + DRAW_BYTES - 36, 0);
            index
        };
        for (index, layer) in self.layers.iter().enumerate() {
            let Some(mesh) = self.layer_meshes.get(index).and_then(Option::as_ref).filter(|_| self.drawn[index]) else { continue };
            let relief_band = on_relief && layer.hides_behind_terrain;
            placed.clear();
            for (chunk_index, chunk) in mesh.chunks.iter().enumerate() {
                if !flat {
                    placed.push((chunk_index as u32, record(crate::globe::surface_tile(chunk.z, chunk.x, chunk.y), false)));
                    continue;
                }
                let nearest = (centre_x - (f64::from(chunk.x) + 0.5) / 2f64.powi(chunk.z)).round() as i32;
                for offset in copies {
                    let [x, y, size] = presentation.flat.tile_origin_and_size(chunk.x, chunk.y, chunk.z, nearest + offset);
                    let scale = size / layer_mesh::mesh::TILE_EXTENT;
                    // The camera's matrix by the chunk's: a scale and a move to its origin.
                    let mut clip = *camera;
                    for row in 0..4 {
                        clip[row] = camera[row] * scale;
                        clip[4 + row] = camera[4 + row] * scale;
                        clip[12 + row] = camera[row] * x + camera[4 + row] * y + camera[12 + row];
                    }
                    if chunk_is_visible(chunk.bounds_minimum, chunk.bounds_maximum, &clip, f64::from(chunk.maximum_reach_points) * context.pixels_per_point, viewport) {
                        placed.push((chunk_index as u32, record([x as f32, y as f32, scale as f32, 0.0], relief_band)));
                    }
                }
            }
            if placed.is_empty() {
                continue;
            }
            self.drawn_layers += 1;
            let mut list = |kind: Kind, range: fn(&Chunk) -> (u32, u32)| {
                for &(chunk, record) in placed.iter() {
                    let (start, count) = range(&mesh.chunks[chunk as usize]);
                    if count > 0 {
                        draws.push(Draw { layer: index as u32, kind, behind_terrain: layer.hides_behind_terrain, start, count, record });
                    }
                }
            };
            list(Kind::Fill, |chunk| (chunk.fill_index_start, chunk.fill_index_count));
            list(Kind::Line, |chunk| (chunk.line_start, chunk.line_count));
            // The lines of a single vertex with the lines, then the points over them.
            list(Kind::Disc, |chunk| (chunk.join_start, chunk.join_count));
            list(Kind::Disc, |chunk| (chunk.point_start, chunk.point_count));
        }
    }

    /// Writes the draws' records into this frame's copy of their buffer, when it does not hold them.
    fn write_records(&mut self, frame: &Frame) -> Result<(), VulkanError> {
        if self.gpu.is_none() {
            self.gpu = Some(self.make_gpu()?);
        }
        let gpu = self.gpu.as_mut().expect("made above");
        if self.records != self.written_records {
            self.written_records.clone_from(&self.records);
            self.records_revision += 1;
        }
        if self.records.len() as u64 > gpu.draw_buffer.size() {
            (gpu.draw_buffer, gpu.draw_group) = draws_of(&self.device, &gpu.draw_layout, (self.records.len() as u64).next_power_of_two())?;
            gpu.written = [0; FRAMES];
        }
        let written = &mut gpu.written[frame.slot()];
        if *written != self.records_revision {
            *written = self.records_revision;
            frame.write(&gpu.draw_buffer, 0, &self.records);
        }
        Ok(())
    }
}

impl RenderSubsystem for LayersSubsystem {
    fn name(&self) -> &'static str {
        "layers"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::AppLayers]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.take_done();
        // Only the layers that draw at the camera's zoom are prepared.
        let zoom = context.planning_zoom;
        if self.drawn.len() != self.layers.len() {
            self.drawn.clear();
            self.drawn.resize(self.layers.len(), false);
            self.dirty = true;
        }
        for (drawn, layer) in self.drawn.iter_mut().zip(&self.layers) {
            let draws = layer.draws(zoom);
            self.dirty |= std::mem::replace(drawn, draws) != draws;
        }
        if self.dirty {
            self.prepare();
        }
        self.draws.clear();
        self.records.clear();
        self.pick.clear();
        self.drawn_layers = 0;
        let presentation = &context.view.presentation;
        self.surface = if presentation.surface_mode == SurfaceMode::Flat {
            0
        } else if crate::globe::is_pure_sphere(presentation.surface_mode, presentation.globe.transition) {
            1
        } else {
            2
        };
        // What is on screen is what can be tapped: a hidden layer, one outside its zooms and one whose shapes are not read are not here.
        if self.library.wants_shapes() {
            for (index, layer) in self.layers.iter().enumerate() {
                if self.drawn[index]
                    && self.layer_meshes.get(index).is_some_and(Option::is_some)
                    && let Some(content) = self.library.state(&layer.source).and_then(|state| state.content)
                {
                    self.pick.push((index as u32, content.clone()));
                }
            }
        }
        self.list_draws(context);
        if !self.draws.is_empty() {
            self.write_records(frame)?;
        }
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.app_layers_enabled |= !self.draws.is_empty() && self.gpu.is_some();
    }

    fn encode(&self, _layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        let Some(gpu) = self.gpu.as_ref().filter(|_| !self.draws.is_empty()) else { return };
        // The tiles keep it through the frame.
        let frame_group = self.frame_group.lock().expect("the frame group").clone();
        pass.set_group(0, &frame_group);
        pass.set_group(1, &gpu.draw_group);
        pass.set_stencil_reference(0);
        let mut bound = None;
        for draw in &self.draws {
            let Some(mesh) = self.layer_meshes.get(draw.layer as usize).and_then(Option::as_ref) else { continue };
            if bound != Some((draw.layer, draw.kind)) {
                bound = Some((draw.layer, draw.kind));
                let buffers = match draw.kind {
                    Kind::Fill => mesh.fill_vertices.as_ref().zip(mesh.fill_indices.as_ref()),
                    Kind::Line => mesh.line_segments.as_ref().map(|segments| (segments, &gpu.line_template)),
                    Kind::Disc => mesh.discs.as_ref().map(|discs| (discs, &gpu.line_template)),
                };
                let Some((vertices, indices)) = buffers else {
                    bound = None;
                    continue;
                };
                pass.set_pipeline(gpu.pipeline(self.surface, draw.behind_terrain, draw.kind));
                pass.set_vertex_buffer(0, vertices, 0);
                match draw.kind {
                    Kind::Fill => pass.set_index_buffer(indices, 0, vk::IndexType::UINT32),
                    Kind::Line => pass.set_index_buffer(indices, 0, vk::IndexType::UINT16),
                    Kind::Disc => {}
                }
            }
            match draw.kind {
                // A zone's record is its instance index.
                Kind::Fill => pass.draw_indexed(draw.start..draw.start + draw.count, 0, draw.record..draw.record + 1),
                // A line's and a disc's ride on the vertex index, the instances being the segments and the discs.
                Kind::Line => pass.draw_indexed(0..LINE_TEMPLATE.len() as u32, (draw.record * CORNER_SLOTS) as i32, draw.start..draw.start + draw.count),
                Kind::Disc => pass.draw(draw.record * CORNER_SLOTS..draw.record * CORNER_SLOTS + 6, draw.start..draw.start + draw.count),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_draws_between_its_zooms_while_it_is_visible() {
        let mut layer = Layer { zoom_range: (10.0, 12.0), ..Layer::new("zones") };
        assert_eq!((layer.id.as_str(), layer.source.as_str()), ("zones", "zones"));
        assert!(layer.draws(10.0) && layer.draws(12.0) && !layer.draws(9.99) && !layer.draws(12.01));
        layer.is_visible = false;
        assert!(!layer.draws(11.0));
    }

    #[test]
    fn a_mesh_is_made_again_for_other_styles_and_other_data_alone() {
        let layer = Layer::new("zones");
        let key = MeshKey::new(&layer, 3);
        assert_eq!(key, MeshKey::new(&Layer { is_visible: false, zoom_range: (1.0, 2.0), hides_behind_terrain: true, id: "other".to_owned(), ..layer.clone() }, 3));
        assert_ne!(key, MeshKey::new(&layer, 4));
        let mut styled = layer.clone();
        styled.styles.point.radius_points = 9.0;
        assert_ne!(key, MeshKey::new(&styled, 3));
    }

    /// A camera that shows x and y from -1 to 1 as they are.
    const IDENTITY: [f64; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

    #[test]
    fn a_chunk_outside_the_view_is_left_out_and_one_that_reaches_it_is_not() {
        let viewport = [1000.0, 1000.0];
        assert!(chunk_is_visible([-0.5, -0.5], [0.5, 0.5], &IDENTITY, 0.0, viewport));
        assert!(chunk_is_visible([0.9, 0.9], [3.0, 3.0], &IDENTITY, 0.0, viewport), "a corner in view");
        assert!(chunk_is_visible([-5.0, -5.0], [5.0, 5.0], &IDENTITY, 0.0, viewport), "the view inside the box");
        assert!(!chunk_is_visible([1.1, -0.5], [2.0, 0.5], &IDENTITY, 0.0, viewport), "past the right edge");
        assert!(!chunk_is_visible([-0.5, -3.0], [0.5, -1.1], &IDENTITY, 0.0, viewport), "past the bottom edge");
        // A point 40 pixels wide just past the edge still reaches into the view: 1.05 is 25 pixels out.
        assert!(chunk_is_visible([1.05, 0.0], [1.05, 0.0], &IDENTITY, 40.0, viewport));
        assert!(!chunk_is_visible([1.05, 0.0], [1.05, 0.0], &IDENTITY, 10.0, viewport));
        // Behind the camera: w is not positive.
        let mut behind = IDENTITY;
        behind[15] = -1.0;
        assert!(!chunk_is_visible([-0.5, -0.5], [0.5, 0.5], &behind, 0.0, viewport));
        // A chunk no position was added to is never left out.
        assert!(chunk_is_visible([f32::INFINITY; 2], [f32::NEG_INFINITY; 2], &IDENTITY, 0.0, viewport));
    }

    #[test]
    fn a_segments_template_draws_the_body_and_a_half_octagon_at_each_end() {
        assert_eq!(LINE_TEMPLATE.len(), 24);
        assert!(LINE_TEMPLATE.iter().all(|&corner| u32::from(corner) < 10 && u32::from(corner) < CORNER_SLOTS));
        assert_eq!(LINE_TEMPLATE[..6], [0, 1, 5, 5, 1, 6], "the body, between the two ends");
        assert!(LINE_TEMPLATE[6..15].iter().all(|&corner| corner < 5) && LINE_TEMPLATE[15..].iter().all(|&corner| corner >= 5));
    }
}
