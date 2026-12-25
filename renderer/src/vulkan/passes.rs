// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The one render pass a frame is drawn in, and what it draws into.
//!
//! A phone's GPU draws a pass tile by tile in memory of its own, and what
//! costs it is carrying a tile out to the phone's memory and back. So the
//! world and the overlay over it are two subpasses of one pass: the picture
//! stays in the tile between them, the overlay reads the world's depth where
//! the world left it (`Binding::PassInput`), and the picture alone is ever
//! carried out. The depths are transient: cleared in the tile, forgotten in
//! it, with no memory of the phone's behind them.

use std::sync::Arc;

use ash::vk;

use super::device::{Device, Garbage, VulkanError};
use super::image::Image;
use super::turn::Turn;

/// The two halves of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subpass {
    /// Over a depth and a stencil.
    World = 0,
    /// Over a depth of its own, with the world's to read.
    Overlay = 1,
}

/// The overlay's own depth. It orders the labels' halos under their letters.
///
/// With a second depth the Pixel 10a's Mali says it does not merge the two
/// subpasses. By its power rails that costs 5 mW of the GPU's 120 at 60
/// frames a second, and nothing in the phone's memory, against an overlay
/// with no depth at all.
///
/// The unmerged subpasses are why a smooth world becomes its picture at the
/// end of its own half (`FramePass::smooth`). With the overlay drawn in
/// samples too, every sample is carried out of the tile and back between
/// the two: 240 mW more of the GPU's and 400 of the memory's, against 40
/// and 6 as it is.
pub const OVERLAY_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

/// The samples a pixel of a smooth world has.
pub const WORLD_SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

struct Inner {
    device: Arc<Device>,
    raw: vk::RenderPass,
    color: vk::Format,
    world_samples: vk::SampleCountFlags,
    /// Whether it draws a colour: a pass of depths alone has none.
    has_color: bool,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.device.discard(Garbage::RenderPass(self.raw));
    }
}

/// The pass, which every pipeline is built for.
#[derive(Clone)]
pub struct FramePass(Arc<Inner>);

impl FramePass {
    /// The pass that draws pictures of `color`, left in the layout `left_in`:
    /// to be shown, or copied out. With `smooth` the world is drawn with
    /// `WORLD_SAMPLES` a pixel where the device can.
    pub fn new(device: &Arc<Device>, color: vk::Format, left_in: vk::ImageLayout, smooth: bool) -> Result<FramePass, VulkanError> {
        Self::new_with_sampled_depth(device, color, left_in, smooth, false)
    }

    pub fn new_with_sampled_depth(device: &Arc<Device>, color: vk::Format, left_in: vk::ImageLayout, smooth: bool, sample_world_depth: bool) -> Result<FramePass, VulkanError> {
        let world_samples = if smooth && device.capabilities.smooth_world { WORLD_SAMPLES } else { vk::SampleCountFlags::TYPE_1 };
        use vk::{AccessFlags as Access, AttachmentLoadOp as Load, AttachmentStoreOp as Store, ImageLayout as Layout, PipelineStageFlags as Stage};
        let attachment = |format: vk::Format| {
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(Load::CLEAR)
                .store_op(Store::DONT_CARE)
                .stencil_load_op(Load::DONT_CARE)
                .stencil_store_op(Store::DONT_CARE)
                .initial_layout(Layout::UNDEFINED)
        };
        let depth_store = if sample_world_depth { Store::STORE } else { Store::DONT_CARE };
        let attachments = [
            attachment(color).store_op(Store::STORE).final_layout(left_in),
            // The stencil carries the tile-priority marks and the surface bits.
            attachment(device.capabilities.depth_stencil_format).store_op(depth_store).stencil_load_op(Load::CLEAR).final_layout(Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
            attachment(OVERLAY_DEPTH_FORMAT).final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let picture = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let world_depth = vk::AttachmentReference { attachment: 1, layout: Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let read = [vk::AttachmentReference { attachment: 1, layout: Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL }];
        let overlay_depth = vk::AttachmentReference { attachment: 2, layout: Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let subpass = || vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&picture);
        let subpasses = [subpass().depth_stencil_attachment(&world_depth), subpass().input_attachments(&read).depth_stencil_attachment(&overlay_depth)];
        let depths = Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS;
        let (color_written, color_used) = (Access::COLOR_ATTACHMENT_WRITE, Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE);
        let (depth_written, depth_used) = (Access::DEPTH_STENCIL_ATTACHMENT_WRITE, Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE);
        // The depths, and a smooth world's samples, are the same images frame after frame, and the picture waits for the screen to let go of it.
        let before = |dst: u32| {
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(dst)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | depths)
                .src_access_mask(color_written | depth_written)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | depths)
                .dst_access_mask(color_used | depth_used)
        };
        let dependencies = [
            before(0),
            before(1),
            // Pixel by pixel, so the tile need not leave the GPU between the two.
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(1)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | depths)
                .src_access_mask(color_written | depth_written)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::FRAGMENT_SHADER | depths)
                // The last is the end of the world's depth, dropped with the pass.
                .dst_access_mask(color_used | Access::INPUT_ATTACHMENT_READ | depth_used)
                .dependency_flags(vk::DependencyFlags::BY_REGION),
            vk::SubpassDependency::default()
                .src_subpass(1)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(color_written)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::TRANSFER)
                .dst_access_mask(Access::TRANSFER_READ),
        ];
        let made = if world_samples == vk::SampleCountFlags::TYPE_1 {
            // Safety: the description lives through the call.
            unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }
        } else {
            FramePass::smooth(device, color, left_in, &dependencies, sample_world_depth)
        };
        let raw = made.map_err(VulkanError::at("the frame's pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color, world_samples, has_color: true })))
    }

    /// The same pass with the world drawn in samples. They never leave the
    /// tile: at the end of the world's half they become the picture, one
    /// colour a pixel, and the first of them the depth the overlay reads.
    /// The overlay draws over the picture as it does without them, since
    /// its text has edges of its own making.
    fn smooth(device: &Device, color: vk::Format, left_in: vk::ImageLayout, dependencies: &[vk::SubpassDependency], sample_world_depth: bool) -> Result<vk::RenderPass, vk::Result> {
        use vk::{AttachmentLoadOp as Load, AttachmentStoreOp as Store, ImageAspectFlags as Aspect, ImageLayout as Layout};
        let (one, depth_stencil) = (vk::SampleCountFlags::TYPE_1, device.capabilities.depth_stencil_format);
        let attachment = |format: vk::Format, samples: vk::SampleCountFlags| {
            vk::AttachmentDescription2::default()
                .format(format)
                .samples(samples)
                .load_op(Load::CLEAR)
                .store_op(Store::DONT_CARE)
                .stencil_load_op(Load::DONT_CARE)
                .stencil_store_op(Store::DONT_CARE)
                .initial_layout(Layout::UNDEFINED)
        };
        // The first three are the pass's without samples, in their places (`Targets`).
        let attachments = [
            attachment(color, one).load_op(Load::DONT_CARE).store_op(Store::STORE).final_layout(left_in),
            attachment(depth_stencil, WORLD_SAMPLES).stencil_load_op(Load::CLEAR).final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            attachment(OVERLAY_DEPTH_FORMAT, one).final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            attachment(color, WORLD_SAMPLES).final_layout(Layout::COLOR_ATTACHMENT_OPTIMAL),
            attachment(depth_stencil, one).load_op(Load::DONT_CARE).store_op(if sample_world_depth { Store::STORE } else { Store::DONT_CARE }).final_layout(Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
        ];
        let reference = |attachment: u32, layout: Layout, aspects: Aspect| vk::AttachmentReference2::default().attachment(attachment).layout(layout).aspect_mask(aspects);
        let both = Aspect::DEPTH | Aspect::STENCIL;
        let picture = [reference(0, Layout::COLOR_ATTACHMENT_OPTIMAL, Aspect::COLOR)];
        let samples = [reference(3, Layout::COLOR_ATTACHMENT_OPTIMAL, Aspect::COLOR)];
        let world_depth = reference(1, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, both);
        let first_depth = reference(4, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, both);
        let read = [reference(4, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, Aspect::DEPTH)];
        let overlay_depth = reference(2, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, Aspect::DEPTH);
        // One sample serves: a road name is cut at a building's edge to the pixel.
        let mut depth_left = vk::SubpassDescriptionDepthStencilResolve::default().depth_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO).stencil_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO).depth_stencil_resolve_attachment(&first_depth);
        let subpass = || vk::SubpassDescription2::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        let subpasses = [
            subpass().color_attachments(&samples).resolve_attachments(&picture).depth_stencil_attachment(&world_depth).push_next(&mut depth_left),
            subpass().color_attachments(&picture).input_attachments(&read).depth_stencil_attachment(&overlay_depth),
        ];
        let dependencies: Vec<_> = dependencies
            .iter()
            .map(|dependency| {
                vk::SubpassDependency2::default()
                    .src_subpass(dependency.src_subpass)
                    .dst_subpass(dependency.dst_subpass)
                    .src_stage_mask(dependency.src_stage_mask)
                    .dst_stage_mask(dependency.dst_stage_mask)
                    .src_access_mask(dependency.src_access_mask)
                    .dst_access_mask(dependency.dst_access_mask)
                    .dependency_flags(dependency.dependency_flags)
            })
            .collect();
        // Safety: the description lives through the call.
        unsafe { device.raw().create_render_pass2(&vk::RenderPassCreateInfo2::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }
    }

    /// A pass beside the frame's, drawn before it into one image of
    /// `format`, depths or a colour, which the frame's shaders then read:
    /// the shadow map's and the ground's shadow mask's. It is one half
    /// (`Subpass::World`), and finds the image as the shaders read it and
    /// leaves it so.
    pub fn side(device: &Arc<Device>, name: &str, format: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let has_color = format != super::image::SHADOW_MAP_FORMAT;
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(Layout::SHADER_READ_ONLY_OPTIMAL)
            .final_layout(Layout::SHADER_READ_ONLY_OPTIMAL)];
        let (layout, stages, written) = if has_color {
            (Layout::COLOR_ATTACHMENT_OPTIMAL, Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE)
        } else {
            (Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS, Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE)
        };
        let reference = vk::AttachmentReference { attachment: 0, layout };
        let references = [reference];
        let subpass = vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        let subpasses = [if has_color { subpass.color_attachments(&references) } else { subpass.depth_stencil_attachment(&reference) }];
        // The frame before read the image, and this one's reads it after the pass.
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(Stage::FRAGMENT_SHADER | stages).src_access_mask(Access::SHADER_READ | written).dst_stage_mask(stages).dst_access_mask(written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stages).src_access_mask(written).dst_stage_mask(Stage::FRAGMENT_SHADER).dst_access_mask(Access::SHADER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at(name))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: vk::SampleCountFlags::TYPE_1, has_color })))
    }

    /// The pass that ends a frame drawn into a picture of the engine's own
    /// (`fxaa`): it reads that picture and writes every pixel of the
    /// screen's, of `format`, which it leaves in `left_in`. It has no depth.
    pub fn last(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        // Every pixel is written, so what the picture held is not read.
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(Layout::UNDEFINED)
            .final_layout(left_in)];
        let references = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&references)];
        let (stage, written) = (Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE);
        // The frame's own pass wrote what this one reads, and the picture waits for the screen to let go of it.
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(Stage::FRAGMENT_SHADER | stage).dst_access_mask(Access::SHADER_READ | written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(stage | Stage::TRANSFER).dst_access_mask(Access::TRANSFER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("the last pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: vk::SampleCountFlags::TYPE_1, has_color: true })))
    }

    /// The pass a far tile's ground is drawn in (`tiles::raster`): into
    /// four samples a texel, which stay in the pass's tile memory, and out
    /// of them into the first level of the tile's image, which it leaves to
    /// be copied from (`Image::record_levels`). What the image held is not kept.
    pub fn bake(device: &Arc<Device>, format: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let samples = vk::SampleCountFlags::TYPE_4;
        let attachment = vk::AttachmentDescription::default().format(format).stencil_load_op(vk::AttachmentLoadOp::DONT_CARE).stencil_store_op(vk::AttachmentStoreOp::DONT_CARE).initial_layout(Layout::UNDEFINED);
        let attachments = [
            attachment.samples(samples).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::DONT_CARE).final_layout(Layout::COLOR_ATTACHMENT_OPTIMAL),
            attachment.samples(vk::SampleCountFlags::TYPE_1).load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::STORE).final_layout(Layout::TRANSFER_SRC_OPTIMAL),
        ];
        let colors = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let resolves = [vk::AttachmentReference { attachment: 1, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&colors).resolve_attachments(&resolves)];
        // The frame before read the image, and the levels are copied from it after the pass.
        let (stage, written) = (Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE);
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(Stage::FRAGMENT_SHADER | Stage::TRANSFER | stage).src_access_mask(Access::SHADER_READ | Access::TRANSFER_READ | written).dst_stage_mask(stage).dst_access_mask(written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(Stage::TRANSFER).dst_access_mask(Access::TRANSFER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("the raster tiles' pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: samples, has_color: true })))
    }

    /// Half-res planar water reflection pass: 1x colour cleared transparent + 1x D32 depth.
    pub fn reflection(device: &Arc<Device>, color: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, AttachmentLoadOp as Load, AttachmentStoreOp as Store, ImageLayout as Layout, PipelineStageFlags as Stage};
        let attachments = [
            vk::AttachmentDescription::default()
                .format(color)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(Load::CLEAR)
                .store_op(Store::STORE)
                .stencil_load_op(Load::DONT_CARE)
                .stencil_store_op(Store::DONT_CARE)
                .initial_layout(Layout::UNDEFINED)
                .final_layout(Layout::SHADER_READ_ONLY_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(OVERLAY_DEPTH_FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(Load::CLEAR)
                .store_op(Store::DONT_CARE)
                .stencil_load_op(Load::DONT_CARE)
                .stencil_store_op(Store::DONT_CARE)
                .initial_layout(Layout::UNDEFINED)
                .final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let depth_ref = vk::AttachmentReference { attachment: 1, layout: Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&color_ref).depth_stencil_attachment(&depth_ref)];
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(Stage::FRAGMENT_SHADER | Stage::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(Access::SHADER_READ | Access::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::EARLY_FRAGMENT_TESTS)
                .dst_access_mask(Access::COLOR_ATTACHMENT_WRITE | Access::DEPTH_STENCIL_ATTACHMENT_WRITE),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(Access::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(Stage::FRAGMENT_SHADER)
                .dst_access_mask(Access::SHADER_READ),
        ];
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("the water reflection pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color, world_samples: vk::SampleCountFlags::TYPE_1, has_color: true })))
    }

    /// Additive post-world light pass loading an existing `SHADER_READ_ONLY_OPTIMAL` scene image
    /// and returning it in `SHADER_READ_ONLY_OPTIMAL` for bloom/post-processing.
    pub fn additive_load(device: &Arc<Device>, format: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, AttachmentLoadOp as Load, AttachmentStoreOp as Store, ImageLayout as Layout, PipelineStageFlags as Stage};
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(Load::LOAD)
            .store_op(Store::STORE)
            .stencil_load_op(Load::DONT_CARE)
            .stencil_store_op(Store::DONT_CARE)
            .initial_layout(Layout::SHADER_READ_ONLY_OPTIMAL)
            .final_layout(Layout::SHADER_READ_ONLY_OPTIMAL)];
        let color_ref = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&color_ref)];
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::LATE_FRAGMENT_TESTS)
                .src_access_mask(Access::COLOR_ATTACHMENT_WRITE | Access::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::FRAGMENT_SHADER)
                .dst_access_mask(Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE | Access::SHADER_READ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(Access::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(Stage::FRAGMENT_SHADER)
                .dst_access_mask(Access::SHADER_READ),
        ];
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("the additive lights pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: vk::SampleCountFlags::TYPE_1, has_color: true })))
    }

    /// Whether the pass draws a colour.
    pub fn has_color(&self) -> bool {
        self.0.has_color
    }

    /// How many samples a pixel of `subpass` is drawn with.
    pub fn samples(&self, subpass: Subpass) -> vk::SampleCountFlags {
        if subpass == Subpass::World { self.0.world_samples } else { vk::SampleCountFlags::TYPE_1 }
    }

    pub(super) fn raw(&self) -> vk::RenderPass {
        self.0.raw
    }
}

/// What the pass draws into at one size: the pictures, which are the
/// caller's, and the depths they share.
pub struct Targets {
    device: Arc<Device>,
    /// The pictures' own size, and how far the map lies turned in them.
    pub width: u32,
    pub height: u32,
    pub turn: Turn,
    world_depth: Image,
    overlay_depth: Image,
    /// Of a smooth world: its picture's samples, and the first sample of its depth.
    smooth: Option<(Image, Image)>,
    framebuffers: Vec<vk::Framebuffer>,
}

impl Targets {
    pub fn new(device: &Arc<Device>, pass: &FramePass, (width, height): (u32, u32), turn: Turn, pictures: &[vk::ImageView]) -> Result<Targets, VulkanError> {
        Self::new_with_sampled_depth(device, pass, (width, height), turn, pictures, false)
    }

    pub fn new_with_sampled_depth(device: &Arc<Device>, pass: &FramePass, (width, height): (u32, u32), turn: Turn, pictures: &[vk::ImageView], sample_world_depth: bool) -> Result<Targets, VulkanError> {
        let (samples, one) = (pass.samples(Subpass::World), vk::SampleCountFlags::TYPE_1);
        let depth_stencil = device.capabilities.depth_stencil_format;
        let world_depth = Image::depth_attachment(device, "the world's depth", depth_stencil, width, height, samples, samples == one, sample_world_depth && samples == one)?;
        let overlay_depth = Image::transient_depth(device, "the overlay's depth", OVERLAY_DEPTH_FORMAT, width, height, one, false)?;
        let smooth = if samples == one { None } else { Some((Image::transient_samples(device, pass.0.color, width, height, samples)?, Image::depth_attachment(device, "the world's first depth", depth_stencil, width, height, one, true, sample_world_depth)?)) };
        let mut targets = Targets { device: device.clone(), width, height, turn, world_depth, overlay_depth, smooth, framebuffers: Vec::with_capacity(pictures.len()) };
        for &picture in pictures {
            let mut views = vec![picture, targets.world_depth.view(), targets.overlay_depth.view()];
            views.extend(targets.smooth.iter().flat_map(|(samples, depth)| [samples.view(), depth.view()]));
            // Safety: the views are live, and what is made goes before them.
            let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(&views).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
            targets.framebuffers.push(framebuffer);
        }
        Ok(targets)
    }

    /// The world's depth as the overlay reads it in the pass.
    pub fn scene_depth(&self) -> &Image {
        self.smooth.as_ref().map_or(&self.world_depth, |(_, depth)| depth)
    }

    pub(super) fn framebuffer(&self, picture: usize) -> vk::Framebuffer {
        self.framebuffers[picture]
    }
}

impl Drop for Targets {
    fn drop(&mut self) {
        for framebuffer in self.framebuffers.drain(..) {
            self.device.discard(Garbage::Framebuffer(framebuffer));
        }
    }
}

/// What the last pass (`FramePass::last`) draws into: the caller's pictures.
pub struct LastTargets {
    device: Arc<Device>,
    pub width: u32,
    pub height: u32,
    framebuffers: Vec<vk::Framebuffer>,
}

impl LastTargets {
    pub fn new(device: &Arc<Device>, pass: &FramePass, (width, height): (u32, u32), pictures: &[vk::ImageView]) -> Result<LastTargets, VulkanError> {
        let mut targets = LastTargets { device: device.clone(), width, height, framebuffers: Vec::with_capacity(pictures.len()) };
        for picture in pictures {
            // Safety: the view is live, and what is made goes before it.
            let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(std::slice::from_ref(picture)).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
            targets.framebuffers.push(framebuffer);
        }
        Ok(targets)
    }

    pub(super) fn framebuffer(&self, picture: usize) -> vk::Framebuffer {
        self.framebuffers[picture]
    }
}

impl Drop for LastTargets {
    fn drop(&mut self) {
        for framebuffer in self.framebuffers.drain(..) {
            self.device.discard(Garbage::Framebuffer(framebuffer));
        }
    }
}

/// Half-resolution planar reflection render targets (`FramePass::reflection`).
pub struct ReflectionTargets {
    device: Arc<Device>,
    pub width: u32,
    pub height: u32,
    color: Image,
    _depth: Image,
    framebuffer: vk::Framebuffer,
}

impl ReflectionTargets {
    pub fn new(device: &Arc<Device>, pass: &FramePass, format: vk::Format, (width, height): (u32, u32)) -> Result<ReflectionTargets, VulkanError> {
        let w = width.max(1);
        let h = height.max(1);
        let color = Image::scene(device, format, w, h)?;
        let depth = Image::transient_depth(device, "water reflection depth", OVERLAY_DEPTH_FORMAT, w, h, vk::SampleCountFlags::TYPE_1, false)?;
        let views = [color.view(), depth.view()];
        let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(&views).width(w).height(h).layers(1), None) }.map_err(VulkanError::at("water reflection framebuffer"))?;
        Ok(ReflectionTargets { device: device.clone(), width: w, height: h, color, _depth: depth, framebuffer })
    }

    pub fn color(&self) -> &Image {
        &self.color
    }

    pub(super) fn framebuffer(&self) -> vk::Framebuffer {
        self.framebuffer
    }
}

impl Drop for ReflectionTargets {
    fn drop(&mut self) {
        self.device.discard(Garbage::Framebuffer(self.framebuffer));
    }
}

/// What a pass beside the frame's (`FramePass::side`) draws into: an image,
/// or each layer of one.
pub struct SideTargets {
    device: Arc<Device>,
    pub width: u32,
    pub height: u32,
    /// Kept as long as its framebuffers.
    image: Image,
    /// The samples a pass draws before they become the image's texels (`FramePass::bake`).
    _samples: Option<Image>,
    framebuffers: Vec<vk::Framebuffer>,
}

impl SideTargets {
    pub fn new(device: &Arc<Device>, pass: &FramePass, image: &Image) -> Result<SideTargets, VulkanError> {
        let (width, height) = (image.width(), image.height());
        let whole = [image.view()];
        let views = if image.layer_views().is_empty() { &whole[..] } else { image.layer_views() };
        let mut targets = SideTargets { device: device.clone(), width, height, image: image.clone(), _samples: None, framebuffers: Vec::with_capacity(views.len()) };
        for view in views {
            // Safety: the view is live, and what is made goes before it.
            let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(std::slice::from_ref(view)).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
            targets.framebuffers.push(framebuffer);
        }
        Ok(targets)
    }

    /// What `FramePass::bake` draws into: `samples`, of the image's size,
    /// and the first level of `image`.
    pub fn resolved(device: &Arc<Device>, pass: &FramePass, samples: &Image, image: &Image) -> Result<SideTargets, VulkanError> {
        let (width, height) = (image.width(), image.height());
        let views = [samples.view(), image.layer_views()[0]];
        // Safety: the views are live, and what is made goes before them.
        let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(&views).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a raster tile's framebuffer"))?;
        Ok(SideTargets { device: device.clone(), width, height, image: image.clone(), _samples: Some(samples.clone()), framebuffers: vec![framebuffer] })
    }

    /// The image the pass draws, as the shaders read it after.
    pub fn image(&self) -> &Image {
        &self.image
    }

    pub(super) fn framebuffer(&self, layer: usize) -> vk::Framebuffer {
        self.framebuffers[layer]
    }
}

impl Drop for SideTargets {
    fn drop(&mut self) {
        for framebuffer in self.framebuffers.drain(..) {
            self.device.discard(Garbage::Framebuffer(framebuffer));
        }
    }
}
