// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The flat tile pipelines and the placement prepass's, ports of the web's
//! `pipelines/tile-pipeline.ts` and `pipelines/placement-pipeline.ts` on
//! the web's own shaders (from `map-shaders`):
//!
//! - `OpaqueFills`: the ground's opaque fills, unblended, the rank band
//!   written (less-equal) under the tile-priority test (the priority bits alone).
//! - `Fills`: the translucent fills, blended, tested only.
//! - `Lines`: the ground's ribbons and the bridge overlay, blended, tested only, with the line fields.
//! - `RoadOpaque` / `RoadBlended`: the road ribbons, the rank written under a strict test.
//! - `RoadEdgeLines`: the roads' one-pixel edge lines, line primitives.
//!
//! The globe's classes (`tile-sphere-pipeline.ts`): one shader
//! (tile-sphere.wgsl), each class on the resting sphere and through the
//! unroll (`kGlobeMorph`), under the plane's depth-stencil states. The
//! placement marks on the sphere are a tile's grid through
//! tile-raster-sphere.wgsl, so they lie where the ground lies. The sphere's
//! modules are the variant of the unroll's cut the device runs: a clip
//! distance where it has `clip-distances`, a discard elsewhere.
//!
//! The groups are the web's, the relief's (group 3) in every flat class's
//! layout: a draw on the plane binds its empty group, as the web does.
//!
//! The relief's (`ReliefPipelines`, made only for a map with the relief
//! on): each flat class's variant on the relief (`kTileGroundRelief`), the
//! vertex raised by the terrain bound at group 3, and the placement
//! prepass on the raised grid (placement-relief.wgsl). Over the relief what
//! lies on the ground keeps over it by a depth bias that scales with the
//! slope, but for the opaque fills, which write the ground's depth, and the
//! roads' edge lines, which are pulled toward the eye in the vertex stage
//! instead (`kTileReliefLineDepthPull`).

use std::sync::Arc;

use ash::vk;

use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest, StencilTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Device, GroupLayout, Pipeline, PipelineDescription, VulkanError};

/// The flat tile shader, put together as the web does: the libraries its
/// `// requires:` line names, then the tile shader.
pub fn tile_shader() -> String {
    map_shaders::module("tile/shaders/tile.wgsl").expect("map-shaders has the tile shader and what it requires")
}

pub fn placement_shader() -> &'static str {
    map_shaders::source("tile/shaders/placement.wgsl").expect("map-shaders has the placement shader")
}

/// A module that draws on the globe's surface, in the variant of the
/// unroll's cut the device runs (`globeModuleSource`): its `// requires:`
/// line puts the clip-distances directive, the libraries and the globe first.
pub fn globe_shader(path: &str, clip_distances: bool) -> String {
    let module = map_shaders::module(path).unwrap_or_else(|error| panic!("{error}"));
    map_shaders::clip_distance_variant(&module, clip_distances)
}

/// Byte sizes of the uniforms and records the shaders read, checked against
/// the shaders' own layout by the tests.
pub const CAMERA_BYTES: u64 = 80;
pub const OVERVIEW_FADE_BYTES: u64 = 64;
pub const GROUND_FOG_BYTES: u64 = 80;
pub const SHADOW_BYTES: u64 = 288;
pub const GROUND_RELIEF_BYTES: u64 = 144;
/// How far the relief's road edge lines are pulled toward the eye in place
/// of a depth bias, a share of the clip w (`kTileReliefLineDepthPull`).
pub const TILE_RELIEF_LINE_DEPTH_PULL: f64 = 2e-6;
pub const TILE_DRAW_BYTES: u64 = 80;
/// One colour of the frame's palette, a `vec4f`.
pub const PALETTE_COLOR_BYTES: u64 = 16;
/// The colours the palette's buffer holds: a style's palette past it draws
/// its last colours transparent. Fixed, so the frame groups never change.
pub const PALETTE_CAPACITY: usize = 1024;

/// The tile-priority stencil (`TileSourceStencilPriority`).
pub mod stencil {
    /// The reference of a source, 1 to 17: the cleared stencil (0) is ground nobody was given.
    pub fn reference(source_zoom: i32) -> u32 {
        source_zoom.clamp(0, 16) as u32 + 1
    }
    pub const PRIORITY_MASK: u32 = 0x3f;
    /// The standing surfaces raise it as they draw: nothing lying on the ground paints over them.
    pub const SURFACE_MASK_BIT: u32 = 0x80;
}

/// The globe's tile classes (`SphereTileClass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SphereTileClass {
    OpaqueFills,
    Fills,
    /// The line ribbons whole.
    Ribbons,
    /// The two phases a frame with a translucent stroke draws its ribbons in:
    /// the cores write the rank under a strict test, the feathers blend over them.
    RibbonCores,
    RibbonFeathers,
}

impl SphereTileClass {
    pub const ALL: [SphereTileClass; 5] = [SphereTileClass::OpaqueFills, SphereTileClass::Fills, SphereTileClass::Ribbons, SphereTileClass::RibbonCores, SphereTileClass::RibbonFeathers];

    /// The plane's class whose depth-stencil state it draws under.
    fn depth_stencil_class(self) -> FlatTileClass {
        match self {
            SphereTileClass::OpaqueFills => FlatTileClass::OpaqueFills,
            SphereTileClass::Fills => FlatTileClass::Fills,
            SphereTileClass::Ribbons | SphereTileClass::RibbonFeathers => FlatTileClass::Lines,
            SphereTileClass::RibbonCores => FlatTileClass::RoadOpaque,
        }
    }

    fn constants(self, morph: bool) -> [(&'static str, f64); 3] {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let phase = match self {
            SphereTileClass::RibbonCores => 1.0,
            SphereTileClass::RibbonFeathers => 2.0,
            _ => 0.0,
        };
        [("kGlobeMorph", flag(morph)), ("kTileLineFields", flag(!matches!(self, SphereTileClass::OpaqueFills | SphereTileClass::Fills))), ("kTileSphereRibbonPhase", phase)]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlatTileClass {
    OpaqueFills,
    Fills,
    Lines,
    RoadOpaque,
    RoadBlended,
    RoadEdgeLines,
}

impl FlatTileClass {
    pub const ALL: [FlatTileClass; 6] = [FlatTileClass::OpaqueFills, FlatTileClass::Fills, FlatTileClass::Lines, FlatTileClass::RoadOpaque, FlatTileClass::RoadBlended, FlatTileClass::RoadEdgeLines];

    fn is_road(self) -> bool {
        matches!(self, FlatTileClass::RoadOpaque | FlatTileClass::RoadBlended | FlatTileClass::RoadEdgeLines)
    }

    fn is_blended(self) -> bool {
        !matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::RoadOpaque)
    }

    /// The override constants of the class's variant (`kTile*`), on the relief with `relief`.
    fn constants(self, relief: bool) -> [(&'static str, f64); 5] {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        [
            ("kTileLineFields", flag(!matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::Fills))),
            ("kTileRoadRibbons", flag(self.is_road())),
            ("kTileRoadBlended", flag(matches!(self, FlatTileClass::RoadBlended | FlatTileClass::RoadEdgeLines))),
            ("kTileGroundRelief", flag(relief)),
            ("kTileReliefLineDepthPull", if relief && self == FlatTileClass::RoadEdgeLines { TILE_RELIEF_LINE_DEPTH_PULL } else { 0.0 }),
        ]
    }

    /// The depth the class is drawn over (`flatTileDepthStencil`), on the
    /// plane, or on the relief with `relief`: there what lies on the ground
    /// keeps over it by a bias toward the eye that scales with the slope
    /// (the Swift `setDepthBias(-1, slopeScale: -1)`).
    pub(super) fn depth(self, relief: bool) -> DepthTest {
        let compare = if self == FlatTileClass::OpaqueFills { vk::CompareOp::LESS_OR_EQUAL } else { vk::CompareOp::LESS };
        let biased = relief && !matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::RoadEdgeLines);
        DepthTest { compare, writes: matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::RoadOpaque | FlatTileClass::RoadBlended), bias: if biased { -1 } else { 0 } }
    }

    /// The class's pipeline over `tile`, the flat tile shader, on the relief with `relief`.
    fn description<'a>(self, relief: bool, tile: &'a Shader, constants: &'a [(&'static str, f64)], groups: &'a [&'a GroupLayout], buffers: &'a [VertexBuffer<'a>]) -> PipelineDescription<'a> {
        PipelineDescription {
            name: if relief { "tile relief" } else { "tile" },
            shader: tile,
            constants,
            vertex: "tileVertex",
            fragment: if self.is_road() { "tileRoadFragment" } else { "tileFragment" },
            groups,
            buffers,
            topology: if self == FlatTileClass::RoadEdgeLines { vk::PrimitiveTopology::LINE_LIST } else { vk::PrimitiveTopology::TRIANGLE_LIST },
            cull: if self == FlatTileClass::RoadEdgeLines { Cull::None } else { Cull::Clockwise },
            depth: self.depth(relief),
            stencil: Some(self.stencil()),
            color: if self.is_blended() { Color::Blended(Blend::OVER) } else { Color::Replaced },
            subpass: Subpass::World,
        }
    }

    /// The marks it keeps to: its source's, and what stands on the ground but for the opaque fills, which lie under it.
    pub(super) fn stencil(self) -> StencilTest {
        let read_mask = if self == FlatTileClass::OpaqueFills { stencil::PRIORITY_MASK } else { stencil::PRIORITY_MASK | stencil::SURFACE_MASK_BIT };
        StencilTest { compare: vk::CompareOp::EQUAL, pass: vk::StencilOp::KEEP, read_mask, write_mask: 0 }
    }
}

/// The tile vertex (`TileVertexIn`), 16 bytes.
pub(super) const TILE_VERTEX: [(u32, vk::Format, u32); 5] = [
    (0, vk::Format::R32G32_SFLOAT, 0),
    (1, vk::Format::R8_UINT, 8),
    (2, vk::Format::R8_SINT, 9),
    (3, vk::Format::R16_SINT, 10),
    (4, vk::Format::R8G8_SNORM, 12),
];

/// A grid vertex (`RasterTileGrid`): x, y in tile units.
pub(super) const GRID_VERTEX: VertexBuffer<'static> = VertexBuffer { stride: 8, is_per_instance: false, attributes: &[(0, vk::Format::R32G32_SFLOAT, 0)] };

/// What the tiles' groups hold, for the pipelines and for the tiles made on the loader's threads.
#[derive(Clone)]
pub struct TileLayouts {
    /// The frame's uniforms (group 0), the globe's at binding 3 among them.
    pub frame: GroupLayout,
    /// The draws' records (group 1).
    pub draws: GroupLayout,
    /// A layer's style tables (group 2).
    pub styles: GroupLayout,
    /// The relief (group 3).
    pub relief: GroupLayout,
}

impl TileLayouts {
    pub fn new(device: &Arc<Device>) -> Result<TileLayouts, VulkanError> {
        use Binding::{Image, MovingUniform, Sampler, Storage, Uniform};
        Ok(TileLayouts {
            // The camera, the overview's fade, the ground fog, the globe
            // (`GlobeFrame`) and the ground's shadows; the ground shadow mask
            // with its sampler; the shadow map's windows with theirs, which
            // the relief samples at its raised points; the frame's palette
            // (`kTilePaletteBinding`), the colour every style names.
            frame: GroupLayout::new(device, "tile frame", &[Uniform, Uniform, Uniform, Uniform, Uniform, Image, Sampler, Image, Sampler, Storage])?,
            draws: GroupLayout::new(device, "tile draws", &[Storage])?,
            styles: GroupLayout::new(device, "tile styles", &[Storage, Storage, Storage])?,
            relief: GroupLayout::new(device, "ground relief", &[MovingUniform, Image, Image, Image, Sampler])?,
        })
    }
}

pub struct FlatTilePipelines {
    pub layouts: TileLayouts,
    classes: Vec<Pipeline>,
    /// The placement prepass on the plane.
    pub placement: Pipeline,
    /// The globe's classes, each resting, then through the unroll.
    sphere_classes: Vec<Pipeline>,
    /// The placement marks on the sphere: resting (0) and through the unroll (1).
    sphere_placement: Vec<Pipeline>,
    /// The polar caps (globe-cap.wgsl).
    pub globe_cap: Pipeline,
}

impl FlatTilePipelines {
    /// The pipelines of `pass`, the sphere's in the clip-distance variant the device runs.
    pub fn new(device: &Arc<Device>, pass: &FramePass, layouts: TileLayouts) -> Result<FlatTilePipelines, VulkanError> {
        let clip_distances = device.capabilities.clip_distances;
        let tile = Shader::new("tile", &tile_shader())?;
        let marks = Shader::new("placement", placement_shader())?;
        let sphere = Shader::new("tile sphere", &globe_shader("tile/shaders/tile-sphere.wgsl", clip_distances))?;
        let grid = Shader::new("placement sphere", &globe_shader("tile/shaders/tile-raster-sphere.wgsl", clip_distances))?;
        let cap = Shader::new("globe cap", &globe_shader("globe/shaders/globe-cap.wgsl", clip_distances))?;

        // Every tile triangle is counter-clockwise, and neither the plane nor
        // the sphere mirrors: culling removes the far side of the planet by
        // orientation alone.
        let flat_groups = [&layouts.frame, &layouts.draws, &layouts.styles, &layouts.relief];
        let (marks_groups, sphere_groups) = (&flat_groups[..2], &flat_groups[..3]);
        let flat_vertices = [VertexBuffer { stride: 16, is_per_instance: false, attributes: &TILE_VERTEX }];
        let sphere_vertices = [VertexBuffer { attributes: &TILE_VERTEX[..4], ..flat_vertices[0] }];

        let flat_constants = FlatTileClass::ALL.map(|class| class.constants(false));
        let flat = FlatTileClass::ALL.iter().zip(&flat_constants).map(|(&class, constants)| class.description(false, &tile, constants, &flat_groups, &flat_vertices));
        let mut descriptions: Vec<PipelineDescription<'_>> = flat.collect();

        // The placement prepass: the depth always passes and is never
        // written, the priority bits are replaced by the source's reference.
        let placement = PipelineDescription {
            name: "placement stencil",
            shader: &marks,
            constants: &[],
            vertex: "placementVertex",
            fragment: "placementFragment",
            groups: marks_groups,
            buffers: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::Clockwise,
            depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
            stencil: Some(StencilTest { compare: vk::CompareOp::ALWAYS, pass: vk::StencilOp::REPLACE, read_mask: 0, write_mask: stencil::PRIORITY_MASK }),
            color: Color::Kept,
            subpass: Subpass::World,
        };
        descriptions.push(placement);

        let sphere_constants: Vec<_> = SphereTileClass::ALL.iter().flat_map(|&class| [false, true].map(|morph| (class, class.constants(morph)))).collect();
        descriptions.extend(sphere_constants.iter().map(|(class, constants)| PipelineDescription {
            name: "tile sphere",
            shader: &sphere,
            constants,
            vertex: "tileSphereVertex",
            fragment: "tileSphereFragment",
            groups: sphere_groups,
            buffers: &sphere_vertices,
            depth: class.depth_stencil_class().depth(false),
            stencil: Some(class.depth_stencil_class().stencil()),
            color: if *class == SphereTileClass::OpaqueFills { Color::Replaced } else { Color::Blended(Blend::OVER) },
            ..placement
        }));

        // The sphere's marks: a tile's grid where the ground lies, the plane's stencil write.
        let marks_constants = [0.0, 1.0].map(|morph| [("kGlobeMorph", morph)]);
        descriptions.extend(marks_constants.iter().map(|constants| PipelineDescription {
            name: "placement stencil sphere",
            shader: &grid,
            constants,
            vertex: "tileRasterSphereVertex",
            fragment: "placementSphereFragment",
            buffers: &[GRID_VERTEX],
            ..placement
        }));

        // The polar caps: fans of the sphere past the Mercator edge, under
        // the scene depth tested less-equal, the stencil left alone
        // (`globeCapDepthState`). Unlike the other ports the caps write
        // their depth: they are planet, so the air's ground side lands on
        // them as on the tiles beside them. Left to the sky side, a cap in
        // a transparent space, where no sky is drawn, stood out of the
        // ocean round it unshaded.
        descriptions.push(PipelineDescription {
            name: "globe cap",
            shader: &cap,
            vertex: "globeCapVertex",
            fragment: "globeCapFragment",
            buffers: &[GRID_VERTEX],
            depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: true, bias: 0 },
            stencil: None,
            color: Color::Blended(Blend::OVER),
            ..placement
        });

        let mut built = Pipeline::all(device, pass, &descriptions)?.into_iter();
        let mut take = |count: usize| built.by_ref().take(count).collect::<Vec<_>>();
        let classes = take(FlatTileClass::ALL.len());
        let placement = take(1).remove(0);
        let sphere_classes = take(sphere_constants.len());
        let sphere_placement = take(marks_constants.len());
        let globe_cap = take(1).remove(0);
        Ok(FlatTilePipelines { layouts, classes, placement, sphere_classes, sphere_placement, globe_cap })
    }

    /// A globe class, through the unroll when `morph`.
    pub fn sphere(&self, class: SphereTileClass, morph: bool) -> &Pipeline {
        &self.sphere_classes[class as usize * 2 + usize::from(morph)]
    }

    /// The sphere's placement marks, through the unroll when `morph`.
    pub fn sphere_placement(&self, morph: bool) -> &Pipeline {
        &self.sphere_placement[usize::from(morph)]
    }

    pub fn pipeline(&self, class: FlatTileClass) -> &Pipeline {
        &self.classes[class as usize]
    }
}

/// The relief's pipelines, made for a map with the relief on: every flat
/// class's variant on the relief, and the placement prepass on the raised
/// grid (the web's `PlacementPipeline` relief passes).
pub struct ReliefPipelines {
    classes: Vec<Pipeline>,
    /// The ground's depth, written behind the surface by one step and one
    /// step of its slope, so its own mark, the same grid drawn again,
    /// passes less-equal against it through the rasterizer's rounding: on
    /// the raised grid, and on the plane for a square whose terrain is not in.
    pub ground_depth: Pipeline,
    pub flat_ground_depth: Pipeline,
    /// The marks, where a placement's ground is the one in front, the depth left as it is.
    pub marks: Pipeline,
    pub flat_marks: Pipeline,
    /// One triangle over the screen that puts the depth back to the far plane after the marks.
    pub depth_reset: Pipeline,
}

impl ReliefPipelines {
    pub fn new(device: &Arc<Device>, pass: &FramePass, layouts: &TileLayouts) -> Result<ReliefPipelines, VulkanError> {
        let tile = Shader::new("tile", &tile_shader())?;
        let marks = Shader::new("placement relief", &map_shaders::module("tile/shaders/placement-relief.wgsl").expect("map-shaders has the relief's placement shader"))?;
        // Group 2 is the styles', which the placement leaves alone: one layout for all of them.
        let groups = [&layouts.frame, &layouts.draws, &layouts.styles, &layouts.relief];
        let vertices = [VertexBuffer { stride: 16, is_per_instance: false, attributes: &TILE_VERTEX }];
        let constants = FlatTileClass::ALL.map(|class| class.constants(true));
        let mut descriptions: Vec<PipelineDescription<'_>> = FlatTileClass::ALL.iter().zip(&constants).map(|(&class, constants)| class.description(true, &tile, constants, &groups, &vertices)).collect();

        let mark = StencilTest { compare: vk::CompareOp::ALWAYS, pass: vk::StencilOp::REPLACE, read_mask: 0, write_mask: stencil::PRIORITY_MASK };
        let ground = PipelineDescription {
            name: "placement relief depth",
            shader: &marks,
            constants: &[],
            vertex: "placementReliefVertex",
            fragment: "placementReliefFragment",
            groups: &groups,
            buffers: &[GRID_VERTEX],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: Cull::Clockwise,
            depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: true, bias: 1 },
            stencil: None,
            color: Color::Kept,
            subpass: Subpass::World,
        };
        let tested = PipelineDescription { name: "placement relief marks", depth: DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: false, bias: 0 }, stencil: Some(mark), ..ground };
        descriptions.extend([
            ground,
            PipelineDescription { name: "placement flat depth", vertex: "placementGridVertex", ..ground },
            tested,
            PipelineDescription { name: "placement flat marks", vertex: "placementGridVertex", ..tested },
            PipelineDescription { name: "placement depth reset", vertex: "placementDepthResetVertex", buffers: &[], depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: true, bias: 0 }, ..ground },
        ]);
        let mut built = Pipeline::all(device, pass, &descriptions)?.into_iter();
        let classes = built.by_ref().take(FlatTileClass::ALL.len()).collect();
        let mut next = || built.next().expect("a pipeline for each description");
        Ok(ReliefPipelines { classes, ground_depth: next(), flat_ground_depth: next(), marks: next(), flat_marks: next(), depth_reset: next() })
    }

    /// A class's variant on the relief.
    pub fn pipeline(&self, class: FlatTileClass) -> &Pipeline {
        &self.classes[class as usize]
    }
}
