// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The grid of XYZ tiles an app's user picks tiles on, a port of the web's
//! `tile-grid` folder (the Swift `TileGrid`): the border of every tile of
//! the zoom the camera shows, the fill of the selected ones, and each
//! tile's text lying in its plane. Which zoom shows, which tiles, the
//! selected among them and the glyphs of their texts are the core's
//! (`map_frame::tile_grid`), and so is the shader (`tile-grid.wgsl`). Here
//! are the pipelines, the buffers a frame's grid is written into, and the
//! texts (`text`).
//!
//! The grid names squares of the ground, not the map's own tiles: nothing
//! here reads the tile store or the loader. A map without a grid has none
//! of this (`MapEngine::set_tile_grid_enabled`), and a grid with nothing in
//! view compiles and uploads nothing.
//!
//! The grid lies on the plane and does not rise with the ground relief, as
//! the Swift and web engines draw it, and a tap picks its tile on the plane
//! (`ScreenProjection::place_on_plane`).

pub mod text;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};

use ash::vk;
use map_camera::SurfaceMode;
use map_frame::tile_grid::{Frame as GridFrame, FrameInput, GLYPH_WORDS, NO_LABEL, TILE_WORDS, TileGrid, TileGridSettings as GridRules};
use map_visibility::grid::ZoomSettings;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::labels::atlases::{RgbaImage, decode_webp};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::settings::{TileGridLabelFormat, TileGridSettings};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};
use text::TileGridFont;

/// The frame's look as the shader reads it, `TileGridFrame` in tile-grid.wgsl.
const FRAME_UNIFORM_BYTES: usize = 112;
const TILE_BYTES: usize = TILE_WORDS * 4;
const GLYPH_BYTES: usize = GLYPH_WORDS * 4;
/// The clip-space depth the grid is given (the web's `TileGridDepth`): the
/// grid is tested against no depth, and this keeps it within the clip volume.
const DEPTH: f32 = 1.0 - 1536.0 * 3.2e-6;
/// The quads along a side of the finest lattice a patch is cut from (`kTileGridLatticePoints` less one).
const LATTICE_SIDE: u32 = 64;
/// The sides a patch is drawn with, each a run of the index buffer.
const LATTICE_SIDES: [u32; 6] = [1, 4, 8, 16, 32, 64];
/// The most tiles the grid remembers the text of, and the most texts it keeps laid out.
const CACHE_LIMIT: usize = 4096;
/// The surfaces the grid is drawn on, `kTileGridSurface`: the flat map, the resting sphere, the unroll.
const SURFACES: usize = 3;
const PATCH: usize = 0;
const FRAME: usize = 1;
const GLYPH: usize = 2;

/// The indices of a patch of every side, one run after the other: a tile's
/// quads over the lattice's 65 points a side, as `TileGridPipeline.latticeIndices`.
pub fn lattice_indices() -> (Vec<u16>, [(u32, u32); LATTICE_SIDES.len()]) {
    let points = LATTICE_SIDE + 1;
    let mut indices = Vec::with_capacity(LATTICE_SIDES.iter().map(|side| (side * side * 6) as usize).sum());
    let ranges = LATTICE_SIDES.map(|side| {
        let (first, step) = (indices.len() as u32, LATTICE_SIDE / side);
        for row in 0..side {
            for column in 0..side {
                let top_left = row * step * points + column * step;
                let (top_right, bottom_left) = (top_left + step, top_left + step * points);
                let bottom_right = bottom_left + step;
                indices.extend([top_left, bottom_left, top_right, top_right, bottom_left, bottom_right].map(|index| index as u16));
            }
        }
        (first, indices.len() as u32 - first)
    });
    (indices, ranges)
}

/// What is not the camera's of the frame's look: the colours and the widths, in pixels.
fn frame_uniform(settings: &TileGridSettings, draw_width: u32, draw_height: u32, pixels_per_point: f32, font: Option<(f32, f32)>) -> [u8; FRAME_UNIFORM_BYTES] {
    let mut floats = [0.0f32; FRAME_UNIFORM_BYTES / 4];
    floats[0..4].copy_from_slice(&settings.line_color);
    floats[4..8].copy_from_slice(&settings.selected_fill_color);
    floats[8..12].copy_from_slice(&settings.label_color);
    floats[12..16].copy_from_slice(&settings.label_halo_color);
    let (distance_range, em_texels) = font.unwrap_or((1.0, 1.0));
    floats[16..25].copy_from_slice(&[
        draw_width as f32,
        draw_height as f32,
        // Half the border: each tile draws the half inside its own edge.
        settings.line_width_points * pixels_per_point * 0.5,
        settings.minimum_tile_screen_points as f32 * pixels_per_point,
        DEPTH,
        distance_range,
        em_texels,
        settings.label_halo_width_points * pixels_per_point,
        settings.label_minimum_tile_screen_points as f32 * pixels_per_point,
    ]);
    let mut bytes = [0u8; FRAME_UNIFORM_BYTES];
    for (bytes, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *bytes = value.to_le_bytes();
    }
    bytes
}

/// The text of a tile the app gives none for.
fn formatted(format: TileGridLabelFormat, [z, x, y]: [i32; 3]) -> Option<String> {
    match format {
        TileGridLabelFormat::Zxy => Some(format!("{z}/{x}/{y}")),
        TileGridLabelFormat::Xyz => Some(format!("{x}/{y}/{z}")),
        TileGridLabelFormat::Hidden => None,
    }
}

/// The tile of a zoom a place of the Mercator world is in: zoom, x and y.
/// The world repeats east and west, and ends at its north and its south.
pub fn tile_containing(world: crate::screen::World, zoom: i32) -> [i32; 3] {
    let side = f64::from(1u32 << zoom.clamp(0, map_visibility::grid::MAXIMUM_ZOOM));
    let x = (world[0] - world[0].floor()) * side;
    [zoom, (x as i32).min(side as i32 - 1), ((world[1] * side).floor() as i32).clamp(0, side as i32 - 1)]
}

/// The picture of the font: the labels' bold atlas where the map draws its
/// names from the baked atlases, else the same file decoded for the grid alone.
enum Atlas {
    /// Not asked for yet: no text has been in view.
    None,
    /// The file is being decoded on a thread of its own.
    Decoding(Receiver<Result<RgbaImage, String>>),
    Ready(Image),
    /// The host has no such file, or it did not decode: the grid draws its borders without texts.
    Unavailable,
}

impl Atlas {
    /// The grid's one group: the camera, the globe, the frame's look, the tiles and the glyphs' table, then the font's picture, `no_atlas` in its place until it is in.
    fn group(&self, layout: &GroupLayout, buffers: [&Buffer; 5], no_atlas: &Image, sampler: &Sampler) -> Result<Group, VulkanError> {
        let image = if let Atlas::Ready(image) = self { image } else { no_atlas };
        let mut resources = buffers.map(Resource::Buffer).to_vec();
        resources.extend([Resource::Image(image), Resource::Sampler(sampler)]);
        Group::new(layout, "tile grid", &resources)
    }
}

/// What is on the GPU, made when the grid first has something to draw.
struct Gpu {
    layout: GroupLayout,
    /// Patch, frame and glyph of each surface, in `kTileGridSurface`'s order.
    pipelines: Vec<Pipeline>,
    lattice: Buffer,
    lattice_ranges: [(u32, u32); LATTICE_SIDES.len()],
    uniform: Buffer,
    tiles: Buffer,
    glyphs: Buffer,
    glyph_table: Buffer,
    /// Bound while the font has no picture, and never sampled: no glyph is drawn then.
    no_atlas: Image,
    sampler: Sampler,
    group: Group,
    /// What each frame's copy of the buffers holds: the grid's contents and its look, by their revisions.
    written: [(u64, u64); FRAMES],
}

pub struct TileGridSubsystem {
    device: Arc<Device>,
    pass: FramePass,
    /// The tiles' camera and globe uniforms, written by them every frame.
    camera: Buffer,
    globe: Buffer,
    settings: TileGridSettings,
    grid: TileGrid,
    font: Option<TileGridFont>,
    atlas: Atlas,
    /// The handle of each text laid out, `NO_LABEL` for one that draws nothing.
    layouts: HashMap<String, u32>,
    /// Whether the app gives the tiles' texts: the grid then asks for them (`take_label_misses`) and writes none of its own.
    host_labels: bool,
    /// What the tiles' texts were answered by: another format or another giver, and they are asked again.
    label_key: (TileGridLabelFormat, bool),
    /// The tiles the app has not been asked the text of yet, three ints each.
    asked: Vec<i32>,
    misses: Vec<i32>,
    gpu: Option<Gpu>,
    /// The last frame's grid.
    frame: GridFrame,
    glyph_count: u32,
    surface: usize,
    draws: bool,
    /// Moves when the tiles or the glyphs do, and when the frame's look does.
    content_revision: u64,
    look_revision: u64,
    uniform: [u8; FRAME_UNIFORM_BYTES],
    scratch: Vec<u8>,
}

impl TileGridSubsystem {
    /// A grid drawn by the tiles' `camera` and `globe` uniforms, its texts
    /// from `atlas`, the labels' bold atlas, where the map has one. Nothing
    /// is compiled or uploaded until a frame has tiles of the grid in view.
    pub fn new(device: &Arc<Device>, pass: &FramePass, (camera, globe): (Buffer, Buffer), atlas: Option<Image>, settings: &TileGridSettings) -> TileGridSubsystem {
        let mut grid = TileGridSubsystem {
            device: device.clone(),
            pass: pass.clone(),
            camera,
            globe,
            settings: settings.clone(),
            grid: TileGrid::new(),
            font: None,
            atlas: atlas.map_or(Atlas::None, Atlas::Ready),
            layouts: HashMap::new(),
            host_labels: false,
            label_key: (settings.label_format, false),
            asked: Vec::new(),
            misses: Vec::new(),
            gpu: None,
            frame: GridFrame::default(),
            glyph_count: 0,
            surface: 0,
            draws: false,
            content_revision: 0,
            look_revision: 0,
            uniform: [0; FRAME_UNIFORM_BYTES],
            scratch: Vec::new(),
        };
        grid.apply_rules();
        grid
    }

    pub fn set_settings(&mut self, settings: &TileGridSettings) {
        if *settings != self.settings {
            self.settings = settings.clone();
            self.apply_rules();
        }
    }

    fn apply_rules(&mut self) {
        let settings = &self.settings;
        self.grid.set_settings(GridRules {
            zoom: ZoomSettings { zoom_range: settings.zoom_range, minimum_tile_screen_points: settings.minimum_tile_screen_points, label_minimum_tile_screen_points: settings.label_minimum_tile_screen_points },
            maximum_drawn_tiles: settings.maximum_drawn_tiles,
            label_maximum_width_share: settings.label_maximum_width_share,
            label_maximum_height_share: settings.label_maximum_height_share,
        });
    }

    /// Replaces the selected tiles: three ints each, zoom, x and y.
    pub fn set_selection(&mut self, tiles: &[i32]) {
        self.grid.set_selection(tiles);
    }

    /// Whether the app gives the tiles' texts, in place of the settings' format.
    pub fn set_host_labels(&mut self, host_labels: bool) {
        self.host_labels = host_labels;
    }

    /// Forgets which text each tile carries: the tiles in view are asked again.
    pub fn clear_labels(&mut self) {
        self.grid.clear_tile_labels();
        self.asked.clear();
    }

    /// The tiles in view the app has not been asked the text of, three ints
    /// each: zoom, x and y. Each is named once, until the texts are cleared.
    pub fn take_label_misses(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.asked)
    }

    /// The app's texts of `tiles`, three ints each, one text a tile: an empty one for a tile without.
    pub fn set_labels(&mut self, tiles: &[i32], texts: &[String]) {
        for (&[z, x, y], text) in tiles.as_chunks::<3>().0.iter().zip(texts) {
            let handle = if text.is_empty() { NO_LABEL } else { self.layout(text) };
            self.grid.set_tile_label(z, x, y, handle);
        }
        self.glyph_count = self.grid.lay_out_labels() as u32;
        self.content_revision += 1;
    }

    /// The zoom whose tiles the last frame's grid showed, `None` while it shows none.
    pub fn shown_zoom(&self) -> Option<i32> {
        self.frame.resolution.map(|resolution| resolution.zoom)
    }

    /// The tiles the last frame drew, the selected of other zooms among them.
    pub fn drawn_tiles(&self) -> usize {
        if self.draws { self.frame.tile_count() } else { 0 }
    }

    /// The glyphs the last frame drew.
    pub fn drawn_glyphs(&self) -> usize {
        if self.draws && matches!(self.atlas, Atlas::Ready(_)) { self.glyph_count as usize } else { 0 }
    }

    /// Whether texts are in view and the font has no picture yet: the host is asked for the file once (`set_font`).
    pub fn wants_font(&self) -> bool {
        self.glyph_count > 0 && matches!(self.atlas, Atlas::None)
    }

    /// The bold text atlas's file, WebP, or `None` from a host that ships
    /// none. Decoded on a thread of its own: the map goes on drawing, and
    /// the texts come with the frame after it is done.
    pub fn set_font(&mut self, file: Option<Arc<[u8]>>) {
        if !matches!(self.atlas, Atlas::None) {
            return;
        }
        let Some(file) = file else {
            self.atlas = Atlas::Unavailable;
            return;
        };
        let (sender, receiver) = std::sync::mpsc::channel();
        let decoder = std::thread::Builder::new().name("tile grid font".to_owned()).spawn(move || {
            let _ = sender.send(decode_webp(&file));
        });
        self.atlas = match decoder {
            Ok(_) => Atlas::Decoding(receiver),
            Err(error) => {
                log::warn!("the tile grid has no texts: {error}");
                Atlas::Unavailable
            }
        };
    }

    /// Whether the font's picture is on its way: the host draws again when it is in.
    pub fn is_loading(&self) -> bool {
        matches!(self.atlas, Atlas::Decoding(_))
    }

    /// The handle of a text, laid out the first time it is asked for.
    fn layout(&mut self, text: &str) -> u32 {
        if let Some(&handle) = self.layouts.get(text) {
            return handle;
        }
        let font = self.font.get_or_insert_with(TileGridFont::bundled);
        let handle = font.lay_out(text).map_or(NO_LABEL, |layout| self.grid.define_layout(layout.width_em, layout.height_em, &layout.records));
        self.layouts.insert(text.to_owned(), handle);
        handle
    }

    /// Drops the texts answered by a format or a giver that is no longer the grid's, and the caches that grew past their limit.
    fn sync_labels(&mut self) {
        let key = (self.settings.label_format, self.host_labels);
        if key != self.label_key || self.grid.tile_label_count() > CACHE_LIMIT {
            self.label_key = key;
            self.clear_labels();
        }
        if self.layouts.len() > CACHE_LIMIT {
            self.layouts.clear();
            self.grid.clear_layouts();
            self.asked.clear();
        }
    }

    /// Gives the tiles that came into view their texts: the format's, or none until the app answers.
    fn answer_misses(&mut self) {
        if self.grid.label_misses().is_empty() {
            return;
        }
        self.misses.clear();
        self.misses.extend_from_slice(self.grid.label_misses());
        for index in 0..self.misses.len() / 3 {
            let [z, x, y] = *self.misses[index * 3..].first_chunk::<3>().expect("three ints a tile");
            let handle = if self.host_labels {
                // Without a text until the app says one, and asked once.
                self.asked.extend_from_slice(&[z, x, y]);
                NO_LABEL
            } else {
                formatted(self.settings.label_format, [z, x, y]).map_or(NO_LABEL, |text| self.layout(&text))
            };
            self.grid.set_tile_label(z, x, y, handle);
        }
        if !self.host_labels {
            self.grid.lay_out_labels();
        }
    }

    /// Takes in the font's picture when its thread is done with it.
    fn take_decoded(&mut self) -> Result<(), VulkanError> {
        let Atlas::Decoding(receiver) = &self.atlas else { return Ok(()) };
        let decoded = match receiver.try_recv() {
            Err(TryRecvError::Empty) => return Ok(()),
            Err(TryRecvError::Disconnected) => Err("the decoder stopped".to_owned()),
            Ok(decoded) => decoded,
        };
        self.atlas = match decoded {
            Ok(image) => Atlas::Ready(Image::sampled(&self.device, "tile grid atlas", vk::Format::R8G8B8A8_UNORM, image.width, image.height, Some(&image.pixels))?),
            Err(why) => {
                log::warn!("the tile grid has no texts: {why}");
                Atlas::Unavailable
            }
        };
        if let Some(gpu) = &mut self.gpu {
            gpu.group = self.atlas.group(&gpu.layout, [&self.camera, &self.globe, &gpu.uniform, &gpu.tiles, &gpu.glyph_table], &gpu.no_atlas, &gpu.sampler)?;
        }
        Ok(())
    }

    fn tiles_buffer(device: &Arc<Device>, tiles: usize) -> Result<Buffer, VulkanError> {
        Buffer::per_frame(device, "tile grid tiles", vk::BufferUsageFlags::STORAGE_BUFFER, (tiles * TILE_BYTES) as u64)
    }

    fn glyphs_buffer(device: &Arc<Device>, glyphs: usize) -> Result<Buffer, VulkanError> {
        Buffer::per_frame(device, "tile grid glyphs", vk::BufferUsageFlags::VERTEX_BUFFER, (glyphs * GLYPH_BYTES) as u64)
    }

    /// The pipelines and the buffers: the first frame with tiles of the grid in view waits for them.
    fn make_gpu(&mut self) -> Result<Gpu, VulkanError> {
        let device = &self.device;
        let shader = Shader::new("tile grid", &crate::tiles::pipelines::globe_shader("tile-grid/shaders/tile-grid.wgsl", device.capabilities.clip_distances))?;
        let layout = GroupLayout::new(device, "tile grid", &[Binding::Uniform, Binding::Uniform, Binding::Uniform, Binding::Storage, Binding::Storage, Binding::Image, Binding::Sampler])?;
        let surfaces: [[(&str, f64); 1]; SURFACES] = std::array::from_fn(|surface| [("kTileGridSurface", surface as f64)]);
        let glyph_buffers = [VertexBuffer { stride: GLYPH_BYTES as u32, is_per_instance: true, attributes: &[(0, vk::Format::R32_UINT, 0), (1, vk::Format::R32G32_SFLOAT, 4), (2, vk::Format::R32_SFLOAT, 12)] }];
        let groups = [&layout];
        let mut descriptions = Vec::with_capacity(SURFACES * 3);
        for constants in &surfaces {
            let patch = PipelineDescription {
                name: "tile grid patch",
                shader: &shader,
                constants,
                vertex: "tileGridPatchVertex",
                fragment: "tileGridPatchFragment",
                groups: &groups,
                buffers: &[],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                // A tile seen from under the unroll's fold is still a tile.
                cull: Cull::None,
                // The overlay's own depth, neither tested nor written: nothing the map draws covers the grid.
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Blended(Blend::OVER),
                subpass: Subpass::Overlay,
            };
            descriptions.extend([patch, PipelineDescription { name: "tile grid frame", vertex: "tileGridFrameVertex", ..patch }, PipelineDescription { name: "tile grid glyph", vertex: "tileGridGlyphVertex", fragment: "tileGridGlyphFragment", buffers: &glyph_buffers, ..patch }]);
        }
        let pipelines = Pipeline::all(device, &self.pass, &descriptions)?;
        // The next launch takes them from the file.
        device.save_pipelines();
        let (indices, lattice_ranges) = lattice_indices();
        let lattice = Buffer::with_contents(device, "tile grid lattice", vk::BufferUsageFlags::INDEX_BUFFER, &indices.iter().flat_map(|index| index.to_le_bytes()).collect::<Vec<u8>>())?;
        let glyph_table = Buffer::with_contents(device, "tile grid glyph table", vk::BufferUsageFlags::STORAGE_BUFFER, &self.font.get_or_insert_with(TileGridFont::bundled).table_bytes())?;
        let uniform = Buffer::per_frame(device, "tile grid frame", vk::BufferUsageFlags::UNIFORM_BUFFER, FRAME_UNIFORM_BYTES as u64)?;
        let tiles = Self::tiles_buffer(device, 64)?;
        let no_atlas = Image::sampled(device, "tile grid no atlas", vk::Format::R8G8B8A8_UNORM, 1, 1, None)?;
        let sampler = Sampler::linear(device)?;
        let group = self.atlas.group(&layout, [&self.camera, &self.globe, &uniform, &tiles, &glyph_table], &no_atlas, &sampler)?;
        drop(descriptions);
        Ok(Gpu { layout, pipelines, lattice, lattice_ranges, uniform, tiles, glyphs: Self::glyphs_buffer(device, 64)?, glyph_table, no_atlas, sampler, group, written: [(0, 0); FRAMES] })
    }

    /// Writes into this frame's copies of the buffers what they do not hold yet.
    fn write(&mut self, frame: &Frame) -> Result<(), VulkanError> {
        let Some(gpu) = &mut self.gpu else { return Ok(()) };
        let (tiles, glyphs) = (self.frame.tile_count(), self.glyph_count as usize);
        if (tiles * TILE_BYTES) as u64 > gpu.tiles.size() {
            gpu.tiles = Self::tiles_buffer(&self.device, tiles.next_power_of_two())?;
            gpu.group = self.atlas.group(&gpu.layout, [&self.camera, &self.globe, &gpu.uniform, &gpu.tiles, &gpu.glyph_table], &gpu.no_atlas, &gpu.sampler)?;
            gpu.written = [(0, 0); FRAMES];
        }
        if (glyphs * GLYPH_BYTES) as u64 > gpu.glyphs.size() {
            gpu.glyphs = Self::glyphs_buffer(&self.device, glyphs.next_power_of_two())?;
            gpu.written = [(0, 0); FRAMES];
        }
        let written = &mut gpu.written[frame.slot()];
        if written.0 != self.content_revision {
            written.0 = self.content_revision;
            for (buffer, words) in [(&gpu.tiles, &self.grid.instances()[..tiles * TILE_WORDS]), (&gpu.glyphs, &self.grid.glyphs()[..glyphs * GLYPH_WORDS])] {
                self.scratch.clear();
                self.scratch.extend(words.iter().flat_map(|word| word.to_le_bytes()));
                frame.write(buffer, 0, &self.scratch);
            }
        }
        if written.1 != self.look_revision {
            written.1 = self.look_revision;
            frame.write(&gpu.uniform, 0, &self.uniform);
        }
        Ok(())
    }
}

impl RenderSubsystem for TileGridSubsystem {
    fn name(&self) -> &'static str {
        "tile grid"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::TileGrid]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.draws = false;
        self.take_decoded()?;
        self.sync_labels();
        let view = context.view;
        let presentation = &view.presentation;
        let on_globe = presentation.surface_mode != SurfaceMode::Flat;
        let (resolved, changed) = self.grid.resolve(&FrameInput {
            camera_matrix: view.camera.projection_view,
            flat: presentation.flat,
            globe: on_globe.then_some((presentation.globe, view.camera.eye)),
            centre: presentation.camera_state.center_world_mercator,
            // The camera's own zoom, not the one the map is planned by: the grid's threshold is about what is on screen.
            camera_zoom: presentation.camera_state.zoom,
            viewport_height_points: f64::from(context.draw_height) / context.pixels_per_point.max(1.0),
            // The render world is normalized to the camera's integer zoom: the map's size over that zoom's tile count is one such tile.
            tile_world_size: presentation.flat.render_map_size / presentation.zoom_scale,
        });
        self.frame = resolved;
        if changed {
            self.answer_misses();
            self.glyph_count = (self.grid.glyphs().len() / GLYPH_WORDS) as u32;
            self.content_revision += 1;
        }
        if resolved.tile_count() == 0 {
            return Ok(());
        }
        if self.gpu.is_none() {
            self.gpu = Some(self.make_gpu()?);
        }
        let font = self.font.as_ref().filter(|_| matches!(self.atlas, Atlas::Ready(_))).map(|font| (font.distance_range, font.em_texels));
        let uniform = frame_uniform(&self.settings, context.draw_width, context.draw_height, context.pixels_per_point.max(1e-6) as f32, font);
        if uniform != self.uniform {
            self.uniform = uniform;
            self.look_revision += 1;
        }
        self.write(frame)?;
        self.surface = if !on_globe {
            0
        } else if crate::globe::is_pure_sphere(presentation.surface_mode, presentation.globe.transition) {
            1
        } else {
            2
        };
        self.draws = true;
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.tile_grid_enabled |= self.draws;
    }

    fn encode(&self, _layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        let Some(gpu) = self.gpu.as_ref().filter(|_| self.draws) else { return };
        let pipelines = &gpu.pipelines[self.surface * 3..][..3];
        let (plain, selected, other) = (self.frame.plain_count as u32, self.frame.selected_count as u32, self.frame.other_count as u32);
        pass.set_group(0, &gpu.group);
        if other > 0 || selected > 0 {
            pass.set_pipeline(&pipelines[PATCH]);
            pass.set_index_buffer(&gpu.lattice, 0, vk::IndexType::UINT16);
            // The selected of other zooms under the grid's own.
            for (first, count, subdivision) in [(plain + selected, other, self.frame.other_subdivision), (plain, selected, self.frame.grid_subdivision)] {
                if count > 0 {
                    let side = LATTICE_SIDES.iter().position(|&side| side == subdivision).unwrap_or(LATTICE_SIDES.len() - 1);
                    let (start, indices) = gpu.lattice_ranges[side];
                    pass.draw_indexed(start..start + indices, 0, first..first + count);
                }
            }
        }
        if plain > 0 {
            pass.set_pipeline(&pipelines[FRAME]);
            // Four sides, each a run of quads.
            pass.draw(0..24 * self.frame.grid_subdivision, 0..plain);
        }
        if self.glyph_count > 0 && matches!(self.atlas, Atlas::Ready(_)) {
            pass.set_pipeline(&pipelines[GLYPH]);
            pass.set_vertex_buffer(0, &gpu.glyphs, 0);
            // The halo's draw starts at vertex 6 (`tileGridGlyphVertex`), under the text.
            if self.settings.label_halo_width_points > 0.0 {
                pass.draw(6..12, 0..self.glyph_count);
            }
            pass.draw(0..6, 0..self.glyph_count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lattice_holds_a_patch_of_every_side() {
        let (indices, ranges) = lattice_indices();
        assert_eq!(ranges.map(|(_, count)| count), LATTICE_SIDES.map(|side| side * side * 6));
        assert_eq!(indices.len() as u32, ranges.iter().map(|&(_, count)| count).sum::<u32>());
        // One quad over the whole tile: its corners are the lattice's.
        assert_eq!(indices[..6], [0, 64 * 65, 64, 64, 64 * 65, 64 * 65 + 64]);
        // The finest patch starts with the first cell and ends at the last point.
        let (first, count) = ranges[5];
        assert_eq!(indices[first as usize..first as usize + 6], [0, 65, 1, 1, 65, 66]);
        assert_eq!(indices[(first + count - 1) as usize], 65 * 65 - 1);
        assert!(indices.iter().all(|&index| index < 65 * 65));
    }

    #[test]
    fn the_frames_look_is_written_as_the_shader_reads_it() {
        let mut settings = crate::settings::day().tile_grid;
        settings.line_width_points = 2.0;
        settings.label_halo_width_points = 1.5;
        let bytes = frame_uniform(&settings, 1080, 1920, 3.0, Some((4.0, 48.0)));
        let float = |offset: usize| f32::from_le_bytes(*bytes[offset..].first_chunk::<4>().expect("a float"));
        assert_eq!([0, 4, 8, 12].map(float), settings.line_color);
        assert_eq!([16, 20, 24, 28].map(float), settings.selected_fill_color);
        assert_eq!([32, 36, 40, 44].map(float), settings.label_color);
        assert_eq!([48, 52, 56, 60].map(float), settings.label_halo_color);
        assert_eq!([float(64), float(68)], [1080.0, 1920.0]);
        assert_eq!((float(72), float(76)), (3.0, 144.0));
        assert!(float(80) > 0.99 && float(80) < 1.0);
        assert_eq!((float(84), float(88), float(92), float(96)), (4.0, 48.0, 4.5, 288.0));
        assert_eq!(bytes[100..], [0; 12]);
        // Without the font's picture the field's numbers are ones, and nothing is drawn by them.
        let bare = frame_uniform(&settings, 1080, 1920, 3.0, None);
        assert_eq!((f32::from_le_bytes(*bare[84..].first_chunk::<4>().unwrap()), f32::from_le_bytes(*bare[88..].first_chunk::<4>().unwrap())), (1.0, 1.0));
    }

    #[test]
    fn a_place_of_the_world_is_in_one_tile_of_a_zoom() {
        assert_eq!(tile_containing([0.5, 0.5], 0), [0, 0, 0]);
        assert_eq!(tile_containing([0.5, 0.5], 1), [1, 1, 1]);
        assert_eq!(tile_containing(crate::screen::world_of(55.751244, 37.618423), 14), [14, 9904, 5122]);
        // A copy of the world east or west of the first is the same tiles, and past the poles is the last row.
        assert_eq!(tile_containing([1.25, 0.25], 2), [2, 1, 1]);
        assert_eq!(tile_containing([-0.25, 1.5], 2), [2, 3, 3]);
        assert_eq!(tile_containing([0.999_999_999_999, -0.1], 24), [24, (1 << 24) - 1, 0]);
    }

    #[test]
    fn a_tile_is_labelled_by_the_settings_format() {
        assert_eq!(formatted(TileGridLabelFormat::Zxy, [14, 9904, 5122]).as_deref(), Some("14/9904/5122"));
        assert_eq!(formatted(TileGridLabelFormat::Xyz, [14, 9904, 5122]).as_deref(), Some("9904/5122/14"));
        assert_eq!(formatted(TileGridLabelFormat::Hidden, [14, 9904, 5122]), None);
    }
}
