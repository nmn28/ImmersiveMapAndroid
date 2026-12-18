// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The far rings' ground as pictures (the web's `tile/raster`, the Swift
//! `RasterTileRenderSubsystem`): a tile the coverage places in a ring with
//! a picture's size (`map_visibility`'s ring rules) has its fills drawn
//! once into a picture of that size, and the frames draw the picture on the
//! tile's square in place of the fills. A far tile covers few pixels and
//! holds as many triangles as a near one, so its picture is drawn for a
//! fraction of its geometry's work. The ring's lines, where it has them,
//! are drawn over the picture as they are over the fills. On the globe and
//! through its unroll a picture lies on the sphere as the tile does, where
//! the rings of the zoom have pictures: those of the globe's own zooms have none.
//! On the ground relief a picture rises with the terrain under it as the
//! near ground does, on a grid as fine as the terrain and its picture can
//! show (`relief_cells`), its slopes shaded (`RasterPipelines::relief_pipeline`).
//!
//! A picture is drawn again when its tile is another one, when a style's
//! fade at the zoom takes another step or when the palette's colours
//! change (`bake_signature`). It has every smaller level, and is read
//! between them and along the slant of the ground
//! (`RasterizationSettings`).
//!
//! The web draws the frame's pictures into one atlas of samples and copies
//! each out of it. Here each is drawn in a pass of its own, into samples
//! that stay in the pass's tile memory and leave it as the picture's first
//! level, and the smaller levels are made of that by the GPU's own copies:
//! a tiled GPU keeps no atlas and copies nothing out.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ash::vk;

use super::gpu::{GpuGeometryLayer, style_fade_progress};
use super::pipelines::{FlatTileClass, GRID_VERTEX, TILE_VERTEX, TileLayouts, globe_shader};
use super::loader::TileKey;
use crate::settings::RasterizationSettings;
use crate::vulkan::image::RASTER_TILE_FORMAT;
use crate::vulkan::passes::{FramePass, SideTargets, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Device, Group, GroupLayout, Image, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The steps a style's fade is told apart by: a picture is drawn again when a fade crosses one.
const FADE_STEPS: f32 = 64.0;
/// The pictures of each size kept for the next tile that wants one.
const POOL_SLACK: usize = 16;
use tile_parse::unification::RUN_LINES_CLASS;

/// What a picture is drawn of: its tile as it landed, and the look of its
/// fills at the frame's zoom and colours.
pub type Contents = (u64, u64);

/// The look of a tile's fills in a picture (`rasterBakeSignature`): each
/// fill run's fade at `zoom` in steps, over `colors`, a hash of the frame's
/// colours.
pub fn bake_signature(layer: &GpuGeometryLayer, zoom: f32, colors: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ colors;
    for run in layer.runs.iter().filter(|run| run.flags & RUN_LINES_CLASS == 0) {
        let step = (style_fade_progress(run.zoom_fade, zoom) * FADE_STEPS).round() as u64;
        hash = (hash ^ step).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The cells a side of a picture's grid on the relief (`RasterTileGrid.reliefCells`):
/// the zoom's flattening grid (`grid_cells`), but never finer than the
/// terrain under the tile has heights a side (`terrain_texels`), as a vertex
/// between two heights shows nothing new, nor than a cell to two texels of
/// its picture of `picture_size`. The picture's draw and its placement's
/// marks take the same, so the marks lie where the ground does.
pub fn relief_cells(grid_cells: u32, terrain_texels: u32, picture_size: u32) -> u32 {
    grid_cells.min(terrain_texels).min(picture_size / 2).max(1)
}

/// A hash of the frame's colours: the palette's and the map's own under the fills.
pub fn colors_signature(palette: &[f32], base: [f32; 4]) -> u64 {
    palette.iter().chain(&base).fold(0xcbf2_9ce4_8422_2325u64, |hash, value| (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01b3))
}

pub struct RasterPipelines {
    /// The pass a picture is drawn in.
    pass: FramePass,
    /// A tile's fills into its picture.
    pub bake: Pipeline,
    /// A picture on its tile's square on the plane.
    pub flat: Pipeline,
    /// A picture on its tile's part of the sphere: resting (0) and through the unroll (1).
    sphere: [Pipeline; 2],
    /// A picture and how it is read (the flat pipeline's group 2).
    texture: GroupLayout,
    sampler: Sampler,
    mip_level_bias: f64,
}

/// A picture on its tile's square on the plane, or raised by the relief with `relief`.
fn flat_pipeline(device: &Arc<Device>, pass: &FramePass, layouts: &TileLayouts, texture: &GroupLayout, mip_level_bias: f64, relief: bool) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("tile raster", &map_shaders::module("tile/shaders/tile-raster.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: if relief { "raster tile relief" } else { "raster tile" },
            shader: &shader,
            constants: &[("kTileRasterMipLevelBias", mip_level_bias), ("kTileRasterRelief", if relief { 1.0 } else { 0.0 })],
            vertex: "tileRasterFlatVertex",
            fragment: "tileRasterFlatFragment",
            groups: &[&layouts.frame, &layouts.draws, texture, &layouts.relief],
            buffers: &[GRID_VERTEX],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::Clockwise,
            // Where the opaque fills lie, kept to its source's marks as they are.
            depth: FlatTileClass::OpaqueFills.depth(relief),
            stencil: Some(FlatTileClass::OpaqueFills.stencil()),
            color: Color::Replaced,
            subpass: Subpass::World,
        },
    )
}

impl RasterPipelines {
    pub fn new(device: &Arc<Device>, pass: &FramePass, layouts: &TileLayouts, rasterization: &RasterizationSettings) -> Result<RasterPipelines, VulkanError> {
        let bake_pass = FramePass::bake(device, RASTER_TILE_FORMAT)?;
        let texture = GroupLayout::new(device, "raster tile", &[Binding::Image, Binding::Sampler])?;
        let module = |path: &str| map_shaders::module(path).unwrap_or_else(|error| panic!("{error}"));
        let bake_shader = Shader::new("tile raster bake", &module("tile/shaders/tile-raster-bake.wgsl"))?;
        let bake = Pipeline::new(
            device,
            &bake_pass,
            &PipelineDescription {
                name: "raster tile bake",
                shader: &bake_shader,
                constants: &[],
                vertex: "tileRasterBakeVertex",
                fragment: "tileRasterBakeFragment",
                // The frame's fade and palette, and the layer's style tables, which are the tile pipelines' group 2.
                groups: &[&layouts.frame, &layouts.styles],
                buffers: &[VertexBuffer { stride: 16, is_per_instance: false, attributes: &TILE_VERTEX[..2] }],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Blended(Blend::OVER),
                subpass: Subpass::World,
            },
        )?;
        let flat = flat_pipeline(device, pass, layouts, &texture, rasterization.mip_level_bias, false)?;
        let sphere_shader = Shader::new("tile raster sphere", &globe_shader("tile/shaders/tile-raster-sphere.wgsl", device.capabilities.clip_distances))?;
        let sphere = |morph: f64| {
            Pipeline::new(
                device,
                pass,
                &PipelineDescription {
                    name: "raster tile sphere",
                    shader: &sphere_shader,
                    constants: &[("kGlobeMorph", morph), ("kTileRasterMipLevelBias", rasterization.mip_level_bias)],
                    vertex: "tileRasterSphereVertex",
                    fragment: "tileRasterSphereFragment",
                    groups: &[&layouts.frame, &layouts.draws, &texture],
                    buffers: &[GRID_VERTEX],
                    topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                    // The far side of the planet goes by its orientation, as the sphere's tiles'.
                    cull: Cull::Clockwise,
                    depth: FlatTileClass::OpaqueFills.depth(false),
                    stencil: Some(FlatTileClass::OpaqueFills.stencil()),
                    color: Color::Replaced,
                    subpass: Subpass::World,
                },
            )
        };
        let sphere = [sphere(0.0)?, sphere(1.0)?];
        let anisotropy = if rasterization.maximum_anisotropy.is_finite() { rasterization.maximum_anisotropy.round().clamp(1.0, 16.0) as u32 } else { 1 };
        Ok(RasterPipelines { pass: bake_pass, bake, flat, sphere, texture, sampler: Sampler::of_levels(device, anisotropy)?, mip_level_bias: rasterization.mip_level_bias })
    }

    /// A picture on its tile's square raised by the ground relief, its
    /// slopes shaded by the relief's group 3 (`kTileRasterRelief`): made for a map with the relief on.
    pub fn relief_pipeline(&self, device: &Arc<Device>, pass: &FramePass, layouts: &TileLayouts) -> Result<Pipeline, VulkanError> {
        flat_pipeline(device, pass, layouts, &self.texture, self.mip_level_bias, true)
    }

    /// A picture on the sphere, through the unroll when `morph`.
    pub fn sphere(&self, morph: bool) -> &Pipeline {
        &self.sphere[usize::from(morph)]
    }

    pub fn pass(&self) -> &FramePass {
        &self.pass
    }
}

/// A tile's picture: what its pass draws into and what the ground reads it by.
pub struct RasterTexture {
    pub targets: SideTargets,
    pub group: Group,
    size: u32,
}

struct Held {
    texture: RasterTexture,
    /// What the picture holds, written where its pass is recorded.
    drawn: Mutex<Option<Contents>>,
    used: u64,
}

/// The pictures kept from frame to frame (`RasterTextureCache`): a tile
/// keeps its picture while it is drawn from one, and a picture no tile
/// draws from waits for the next tile of its size, a few of each size.
pub struct RasterTextures {
    device: Arc<Device>,
    held: HashMap<TileKey, Held>,
    free: HashMap<u32, Vec<RasterTexture>>,
    /// The samples a picture of each size is drawn in. They take no memory outside a pass on a tiled GPU.
    samples: HashMap<u32, Image>,
    frame: u64,
}

impl RasterTextures {
    pub fn new(device: &Arc<Device>) -> RasterTextures {
        RasterTextures { device: device.clone(), held: HashMap::new(), free: HashMap::new(), samples: HashMap::new(), frame: 0 }
    }

    /// Begins a frame: the pictures the last one drew from and this one does not are let go after it.
    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }

    /// The picture of `tile` at `size`, its own from the frame before or
    /// another, and whether it holds `contents` already.
    pub fn assign(&mut self, pipelines: &RasterPipelines, tile: TileKey, size: u32, contents: Contents) -> Result<bool, VulkanError> {
        if self.held.get(&tile).is_some_and(|held| held.texture.size != size) {
            self.release(tile);
        }
        if !self.held.contains_key(&tile) {
            let texture = match self.free.get_mut(&size).and_then(Vec::pop) {
                Some(texture) => texture,
                None => self.make(pipelines, size)?,
            };
            self.held.insert(tile, Held { texture, drawn: Mutex::new(None), used: self.frame });
        }
        let held = self.held.get_mut(&tile).expect("put in above");
        held.used = self.frame;
        Ok(*held.drawn.lock().expect("the picture's contents") == Some(contents))
    }

    /// Lets go of the pictures this frame did not ask for, and of everything with no picture asked for.
    pub fn end_frame(&mut self) {
        let unused: Vec<TileKey> = self.held.iter().filter(|(_, held)| held.used != self.frame).map(|(&tile, _)| tile).collect();
        for tile in unused {
            self.release(tile);
        }
        if self.held.is_empty() {
            self.free.clear();
            self.samples.clear();
        }
    }

    fn release(&mut self, tile: TileKey) {
        let Some(held) = self.held.remove(&tile) else { return };
        let pool = self.free.entry(held.texture.size).or_default();
        if pool.len() < POOL_SLACK {
            pool.push(held.texture);
        }
    }

    fn make(&mut self, pipelines: &RasterPipelines, size: u32) -> Result<RasterTexture, VulkanError> {
        let samples = match self.samples.entry(size) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(Image::transient_samples(&self.device, RASTER_TILE_FORMAT, size, size, vk::SampleCountFlags::TYPE_4)?),
        };
        let image = Image::raster_tile(&self.device, size)?;
        let targets = SideTargets::resolved(&self.device, &pipelines.pass, samples, &image)?;
        let group = Group::new(&pipelines.texture, "raster tile", &[Resource::Image(&image), Resource::Sampler(&pipelines.sampler)])?;
        Ok(RasterTexture { targets, group, size })
    }

    pub fn texture(&self, tile: TileKey) -> Option<&RasterTexture> {
        self.held.get(&tile).map(|held| &held.texture)
    }

    /// The picture of `tile` holds `contents` from the frame being recorded on.
    pub fn drawn(&self, tile: TileKey, contents: Contents) {
        if let Some(held) = self.held.get(&tile) {
            *held.drawn.lock().expect("the picture's contents") = Some(contents);
        }
    }

    pub fn count(&self) -> usize {
        self.held.len()
    }
}
