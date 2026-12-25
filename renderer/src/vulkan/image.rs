// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Images: the ones the shaders sample, filled from any thread, and the
//! ones a pass draws into.
//!
//! A sampled image's texels are written to shared memory by whoever brings
//! them, a loader's thread among them, and the next frame copies them in
//! before it draws, with everything else that came since the last one.
//!
//! What a pass draws into and no one reads after it is transient: cleared
//! and forgotten in the GPU's tile memory, it takes none of the phone's
//! where the device has lazily allocated memory.

use std::sync::Arc;

use ash::vk;

use super::buffer::RawBuffer;
use super::device::{Device, Garbage, VulkanError};
use super::ring::Frame;

/// The depths of the shadow map: sixteen bits serve a window's depth, at half the memory of thirty-two.
pub const SHADOW_MAP_FORMAT: vk::Format = vk::Format::D16_UNORM;
/// The ground's shadow mask: how much light is left, one value a pixel.
pub const SHADOW_MASK_FORMAT: vk::Format = vk::Format::R8_UNORM;
/// A far tile's ground as a picture (`tiles::raster`).
pub const RASTER_TILE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// An image with its memory and views, with nothing that frees them.
pub(super) struct RawImage {
    raw: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    /// The depth alone of an image with a stencil too: what a shader reads.
    depth_view: vk::ImageView,
    /// Each layer alone of an image with several, or the first level alone
    /// of one with smaller levels: what a pass draws into.
    layer_views: Vec<vk::ImageView>,
}

impl RawImage {
    /// Safety: the GPU is done with it.
    pub unsafe fn destroy(self, device: &Device) {
        // Safety: the caller's word. A null handle is let go as nothing.
        unsafe {
            for view in self.layer_views {
                device.raw().destroy_image_view(view, None);
            }
            device.raw().destroy_image_view(self.depth_view, None);
            device.raw().destroy_image_view(self.view, None);
            device.raw().destroy_image(self.raw, None);
            device.raw().free_memory(self.memory, None);
        }
    }
}

/// What the next frame does to an image before it draws.
pub(super) struct Upload {
    image: vk::Image,
    aspects: vk::ImageAspectFlags,
    work: Work,
}

enum Work {
    /// A new image made zero.
    Clear,
    /// `size` texels at `at` of a layer, tightly packed.
    Copy { staging: RawBuffer, layer: u32, at: [u32; 2], size: [u32; 2] },
    /// A new image filled whole, every level of every layer from one buffer.
    Fill { staging: RawBuffer, regions: Vec<vk::BufferImageCopy> },
}

/// The texels of one level of one layer in the bytes an image is filled from (`Image::sampled_levels`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LevelTexels {
    pub level: u32,
    pub layer: u32,
    /// Where they start in the bytes.
    pub offset: u64,
    /// The level's size, texels.
    pub size: [u32; 2],
}

impl Upload {
    pub fn staging(self) -> Option<RawBuffer> {
        match self.work {
            Work::Clear => None,
            Work::Copy { staging, .. } | Work::Fill { staging, .. } => Some(staging),
        }
    }

    /// Whether the two write the same texels.
    fn overlaps(&self, other: &Upload) -> bool {
        if self.image != other.image {
            return false;
        }
        match (&self.work, &other.work) {
            (Work::Copy { layer: first, at: a, size: b, .. }, Work::Copy { layer: second, at: c, size: d, .. }) => first == second && (0..2).all(|axis| a[axis] < c[axis] + d[axis] && c[axis] < a[axis] + b[axis]),
            _ => true,
        }
    }
}

struct Inner {
    device: Arc<Device>,
    /// `None` once dropped.
    image: Option<RawImage>,
    aspects: vk::ImageAspectFlags,
    width: u32,
    height: u32,
    /// The levels, each half the one before: one for an image without them.
    levels: u32,
    memory_flags: vk::MemoryPropertyFlags,
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Some(image) = self.image.take() {
            self.device.discard(Garbage::Image(image));
        }
    }
}

/// A handle: its clones are the same image, which goes with the last of them.
#[derive(Clone)]
pub struct Image(Arc<Inner>);

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Image({}x{})", self.0.width, self.0.height)
    }
}

fn aspects_of(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D32_SFLOAT | vk::Format::D16_UNORM => vk::ImageAspectFlags::DEPTH,
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

impl Image {
    /// An image with memory of its own, of the first kind in `wanted` the device has for it.
    #[allow(clippy::too_many_arguments)]
    fn new(device: &Arc<Device>, name: &str, format: vk::Format, width: u32, height: u32, usage: vk::ImageUsageFlags, view_type: vk::ImageViewType, samples: vk::SampleCountFlags, wanted: &[vk::MemoryPropertyFlags]) -> Result<Image, VulkanError> {
        Image::layered(device, name, format, (width, height, 1, 1), usage, view_type, samples, wanted)
    }

    /// The same of `layers` layers and `levels` levels, with a view of each
    /// layer, or of the first level, beside the view of them all.
    #[allow(clippy::too_many_arguments)]
    fn layered(device: &Arc<Device>, name: &str, format: vk::Format, (width, height, layers, levels): (u32, u32, u32, u32), usage: vk::ImageUsageFlags, view_type: vk::ImageViewType, samples: vk::SampleCountFlags, wanted: &[vk::MemoryPropertyFlags]) -> Result<Image, VulkanError> {
        let failed = VulkanError::at(name);
        let aspects = aspects_of(format);
        let extent = vk::Extent3D { width, height, depth: 1 };
        let info = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(format).extent(extent).mip_levels(levels).array_layers(layers).samples(samples).usage(usage);
        let raw = device.raw();
        // Safety: what is made is put in `image` at once, which destroys it, whole or in part.
        unsafe {
            let handle = raw.create_image(&info, None).map_err(failed)?;
            let mut image = Inner { device: device.clone(), image: Some(RawImage { raw: handle, memory: vk::DeviceMemory::null(), view: vk::ImageView::null(), depth_view: vk::ImageView::null(), layer_views: Vec::new() }), aspects, width, height, levels, memory_flags: vk::MemoryPropertyFlags::empty() };
            let parts = image.image.as_mut().expect("made above");
            let requirements = raw.get_image_memory_requirements(handle);
            let properties = device.memory_properties();
            let kinds = properties.memory_types_as_slice();
            let found = wanted.iter().find_map(|&flags| (0..kinds.len()).find(|&index| requirements.memory_type_bits >> index & 1 == 1 && kinds[index].property_flags.contains(flags)));
            let index = found.ok_or_else(|| VulkanError::new(format!("{name}: no memory for it")))?;
            image.memory_flags = kinds[index].property_flags;
            parts.memory = raw.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(index as u32), None).map_err(failed)?;
            raw.bind_image_memory(handle, parts.memory, 0).map_err(failed)?;
            let view = |aspects: vk::ImageAspectFlags, kind: vk::ImageViewType, first: u32, count: u32, levels: u32| {
                let range = vk::ImageSubresourceRange::default().aspect_mask(aspects).level_count(levels).base_array_layer(first).layer_count(count);
                raw.create_image_view(&vk::ImageViewCreateInfo::default().image(handle).view_type(kind).format(format).subresource_range(range), None).map_err(failed)
            };
            parts.view = view(aspects, view_type, 0, layers, levels)?;
            if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                parts.depth_view = view(vk::ImageAspectFlags::DEPTH, view_type, 0, layers, levels)?;
            }
            for layer in 0..if layers > 1 || levels > 1 { layers } else { 0 } {
                parts.layer_views.push(view(aspects, vk::ImageViewType::TYPE_2D, layer, 1, 1)?);
            }
            Ok(Image(Arc::new(image)))
        }
    }

    /// An image the fragment shaders sample, holding `texels`, the top row
    /// first, or zeros.
    pub fn sampled(device: &Arc<Device>, name: &str, format: vk::Format, width: u32, height: u32, texels: Option<&[u8]>) -> Result<Image, VulkanError> {
        let image = Image::new(device, name, format, width, height, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST, vk::ImageViewType::TYPE_2D, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
        image.clear();
        if let Some(texels) = texels {
            image.write(name, [0, 0], [width, height], texels)?;
        }
        Ok(image)
    }

    /// An image the fragment shaders sample with its smaller levels, one
    /// layer or an array of them, filled whole from `texels`: `levels`
    /// says where each level of each layer lies in them. The format may be
    /// a compressed one, its blocks as the format lays them out. Any thread
    /// may, and the next frame draws with it.
    pub fn sampled_levels(device: &Arc<Device>, name: &str, format: vk::Format, (width, height): (u32, u32), layers: Option<u32>, texels: &[u8], levels: &[LevelTexels]) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let view = if layers.is_some() { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let level_count = levels.iter().map(|level| level.level + 1).max().unwrap_or(1);
        let image = Image::layered(device, name, format, (width, height, layers.unwrap_or(1), level_count), usage, view, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
        let staging = RawBuffer::staging(device, name, texels)?;
        let regions = levels
            .iter()
            .map(|level| {
                vk::BufferImageCopy::default()
                    .buffer_offset(level.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(image.0.aspects).mip_level(level.level).base_array_layer(level.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: level.size[0], height: level.size[1], depth: 1 })
            })
            .collect();
        device.upload([Upload { image: image.raw(), aspects: image.0.aspects, work: Work::Fill { staging, regions } }]);
        Ok(image)
    }

    /// An image of `layers` layers the fragment shaders sample as an array, holding zeros.
    pub fn sampled_layers(device: &Arc<Device>, name: &str, format: vk::Format, width: u32, height: u32, layers: u32) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let image = Image::layered(device, name, format, (width, height, layers, 1), usage, vk::ImageViewType::TYPE_2D_ARRAY, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
        image.clear();
        Ok(image)
    }

    /// The light's two windows (`shadows`): the depths of what casts, `resolution`
    /// texels a side, a layer a window, which a pass draws and the shaders compare with.
    pub fn shadow_map(device: &Arc<Device>, resolution: u32) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let image = Image::layered(device, "the shadow map", SHADOW_MAP_FORMAT, (resolution, resolution, 2, 1), usage, vk::ImageViewType::TYPE_2D_ARRAY, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
        // Left as the shaders read it, which is how a pass finds it and leaves it.
        image.clear();
        Ok(image)
    }

    /// The light left on the ground a pixel (`shadows`): drawn by a pass, read by the ground.
    pub fn shadow_mask(device: &Arc<Device>, width: u32, height: u32) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let image = Image::new(device, "the ground's shadow mask", SHADOW_MASK_FORMAT, width, height, usage, vk::ImageViewType::TYPE_2D, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
        image.clear();
        Ok(image)
    }

    /// A far tile's ground (`tiles::raster`): `size` texels a side with
    /// every smaller level, drawn by a pass into the first, the rest made of
    /// it (`record_levels`), and read by the ground's shaders. It holds
    /// nothing until its pass has run.
    pub fn raster_tile(device: &Arc<Device>, size: u32) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let levels = size.max(1).ilog2() + 1;
        Image::layered(device, "a raster tile", RASTER_TILE_FORMAT, (size, size, 1, levels), usage, vk::ImageViewType::TYPE_2D, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])
    }

    /// Makes every smaller level of the first, each of the one before it,
    /// after the pass that drew the first and left it to be copied from
    /// (`FramePass::bake`), and leaves them all as the shaders read them.
    /// What the smaller levels held is not kept.
    pub fn record_levels(&self, frame: &Frame) {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let (raw, commands, image) = (self.0.device.raw(), frame.commands(), self.raw());
        let range = |first: u32, count: u32| vk::ImageSubresourceRange::default().aspect_mask(self.0.aspects).base_mip_level(first).level_count(count).layer_count(1);
        let moved = |level: u32, count: u32, (from, to): (Layout, Layout), (was, will): (Access, Access)| vk::ImageMemoryBarrier::default().image(image).subresource_range(range(level, count)).old_layout(from).new_layout(to).src_access_mask(was).dst_access_mask(will).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        let side = |level: u32| [vk::Offset3D::default(), vk::Offset3D { x: (self.0.width >> level).max(1) as i32, y: (self.0.height >> level).max(1) as i32, z: 1 }];
        let layers = |level: u32| vk::ImageSubresourceLayers::default().aspect_mask(self.0.aspects).mip_level(level).layer_count(1);
        // Safety: the image is live until the frame is done, and no pass is open.
        unsafe {
            for level in 1..self.0.levels {
                // The frame before read it as the shaders do. Its texels go.
                raw.cmd_pipeline_barrier(commands, Stage::FRAGMENT_SHADER | Stage::TRANSFER, Stage::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[moved(level, 1, (Layout::UNDEFINED, Layout::TRANSFER_DST_OPTIMAL), (Access::SHADER_READ, Access::TRANSFER_WRITE))]);
                let blit = vk::ImageBlit::default().src_subresource(layers(level - 1)).src_offsets(side(level - 1)).dst_subresource(layers(level)).dst_offsets(side(level));
                raw.cmd_blit_image(commands, image, Layout::TRANSFER_SRC_OPTIMAL, image, Layout::TRANSFER_DST_OPTIMAL, &[blit], vk::Filter::LINEAR);
                raw.cmd_pipeline_barrier(commands, Stage::TRANSFER, Stage::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[moved(level, 1, (Layout::TRANSFER_DST_OPTIMAL, Layout::TRANSFER_SRC_OPTIMAL), (Access::TRANSFER_WRITE, Access::TRANSFER_READ))]);
            }
            raw.cmd_pipeline_barrier(commands, Stage::COLOR_ATTACHMENT_OUTPUT | Stage::TRANSFER, Stage::FRAGMENT_SHADER, vk::DependencyFlags::empty(), &[], &[], &[moved(0, self.0.levels, (Layout::TRANSFER_SRC_OPTIMAL, Layout::SHADER_READ_ONLY_OPTIMAL), (Access::COLOR_ATTACHMENT_WRITE | Access::TRANSFER_READ, Access::SHADER_READ))]);
        }
    }

    /// The frame as its own pass draws it, read by the pass that carries it onto the screen's picture (`fxaa`).
    pub fn scene(device: &Arc<Device>, format: vk::Format, width: u32, height: u32) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        Image::new(device, "the frame before the last pass", format, width, height, usage, vk::ImageViewType::TYPE_2D, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])
    }

    /// A picture a pass draws into, kept after it to be copied out.
    pub fn picture(device: &Arc<Device>, format: vk::Format, width: u32, height: u32) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        Image::new(device, "the picture", format, width, height, usage, vk::ImageViewType::TYPE_2D, vk::SampleCountFlags::TYPE_1, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])
    }

    /// A depth, with a stencil where the format has one, that lives in the
    /// tile memory of the pass that clears it. A later subpass may read the
    /// depth at its own pixel with `is_read`. When `sampled` is true, keeps
    /// device-local storage and `SAMPLED` usage so post-world passes (such as
    /// `endure-lights.wgsl`) can read the resolved depth texture.
    pub fn transient_depth(device: &Arc<Device>, name: &str, format: vk::Format, width: u32, height: u32, samples: vk::SampleCountFlags, is_read: bool) -> Result<Image, VulkanError> {
        Self::depth_attachment(device, name, format, width, height, samples, is_read, false)
    }

    pub fn depth_attachment(device: &Arc<Device>, name: &str, format: vk::Format, width: u32, height: u32, samples: vk::SampleCountFlags, is_read: bool, sampled: bool) -> Result<Image, VulkanError> {
        let mut usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        if sampled {
            usage |= vk::ImageUsageFlags::SAMPLED;
        } else {
            usage |= vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        }
        if is_read {
            usage |= vk::ImageUsageFlags::INPUT_ATTACHMENT;
        }
        let own = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        if sampled {
            Image::new(device, name, format, width, height, usage, vk::ImageViewType::TYPE_2D, samples, &[own])
        } else {
            Image::new(device, name, format, width, height, usage, vk::ImageViewType::TYPE_2D, samples, &[own | vk::MemoryPropertyFlags::LAZILY_ALLOCATED, own])
        }
    }

    /// The samples of a picture, which live in the tile memory of the pass
    /// and leave it as one colour a pixel.
    pub fn transient_samples(device: &Arc<Device>, format: vk::Format, width: u32, height: u32, samples: vk::SampleCountFlags) -> Result<Image, VulkanError> {
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        let own = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        Image::new(device, "the picture's samples", format, width, height, usage, vk::ImageViewType::TYPE_2D, samples, &[own | vk::MemoryPropertyFlags::LAZILY_ALLOCATED, own])
    }

    fn clear(&self) {
        self.0.device.upload([Upload { image: self.raw(), aspects: self.0.aspects, work: Work::Clear }]);
    }

    /// Writes `size` texels at `at`, tightly packed, the top row first. The
    /// next frame draws with them. Any thread may.
    pub fn write(&self, name: &str, at: [u32; 2], size: [u32; 2], texels: &[u8]) -> Result<(), VulkanError> {
        self.write_layer(name, 0, at, size, texels)
    }

    /// The same into one layer of an image of several.
    pub fn write_layer(&self, name: &str, layer: u32, at: [u32; 2], size: [u32; 2], texels: &[u8]) -> Result<(), VulkanError> {
        let staging = RawBuffer::staging(&self.0.device, name, texels)?;
        self.0.device.upload([Upload { image: self.raw(), aspects: self.0.aspects, work: Work::Copy { staging, layer, at, size } }]);
        Ok(())
    }

    fn parts(&self) -> &RawImage {
        self.0.image.as_ref().expect("taken in drop alone")
    }

    pub fn raw(&self) -> vk::Image {
        self.parts().raw
    }

    pub fn view(&self) -> vk::ImageView {
        self.parts().view
    }

    /// The views of its layers, each alone: none of an image of one layer.
    pub(super) fn layer_views(&self) -> &[vk::ImageView] {
        &self.parts().layer_views
    }

    /// What a shader reads: the depth alone of an image with a stencil too.
    pub(super) fn read_view(&self) -> vk::ImageView {
        let parts = self.parts();
        if parts.depth_view == vk::ImageView::null() { parts.view } else { parts.depth_view }
    }

    pub fn width(&self) -> u32 {
        self.0.width
    }

    pub fn height(&self) -> u32 {
        self.0.height
    }

    /// Whether it takes none of the phone's memory unless the GPU has to spill it.
    pub fn is_lazy(&self) -> bool {
        self.0.memory_flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
    }

    /// The bytes of a `picture` after the frames drawn into it, four a texel,
    /// the top row first. Waits for the GPU.
    pub fn read(&self) -> Result<Vec<u8>, VulkanError> {
        let device = &self.0.device;
        let (width, height) = (self.width(), self.height());
        let bytes = super::Buffer::for_reading(device, "the picture's bytes", u64::from(width) * u64::from(height) * 4)?;
        // Safety: the image and the buffer are live, and the pass left the picture to be copied from.
        device.run_and_wait(|commands| unsafe {
            let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let copy = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width, height, depth: 1 });
            device.raw().cmd_copy_image_to_buffer(commands, self.raw(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, bytes.raw(), &[copy]);
            let barrier = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            device.raw().cmd_pipeline_barrier(commands, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &barrier, &[], &[]);
        })?;
        Ok(bytes.read())
    }
}

/// Records what came for the images since the last frame: every image it
/// touches is taken from the shaders, written, and given back, in two
/// barriers for them all.
pub(super) fn record_uploads(device: &Device, commands: vk::CommandBuffer) {
    let uploads = device.take_uploads();
    if uploads.is_empty() {
        return;
    }
    // Each image once, and whether it is new: a new one has nothing to keep.
    let mut images: Vec<(vk::Image, vk::ImageAspectFlags, bool)> = Vec::new();
    for upload in &uploads {
        if !images.iter().any(|(image, ..)| *image == upload.image) {
            images.push((upload.image, upload.aspects, matches!(upload.work, Work::Clear | Work::Fill { .. })));
        }
    }
    let range = |aspects| vk::ImageSubresourceRange::default().aspect_mask(aspects).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS);
    let barrier = |image, aspects, from: (vk::ImageLayout, vk::AccessFlags), to: (vk::ImageLayout, vk::AccessFlags)| {
        vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(range(aspects))
            .old_layout(from.0)
            .src_access_mask(from.1)
            .new_layout(to.0)
            .dst_access_mask(to.1)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
    };
    let nothing = (vk::ImageLayout::UNDEFINED, vk::AccessFlags::empty());
    let written = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::TRANSFER_WRITE);
    let sampled = (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::AccessFlags::SHADER_READ);
    let (shaders, copies) = (vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER, vk::PipelineStageFlags::TRANSFER);
    let raw = device.raw();
    // Safety: the images are live until the frame being recorded is done, and so are the staging buffers, left to the trash here.
    unsafe {
        let taken: Vec<_> = images.iter().map(|&(image, aspects, is_new)| barrier(image, aspects, if is_new { nothing } else { (sampled.0, vk::AccessFlags::empty()) }, written)).collect();
        raw.cmd_pipeline_barrier(commands, shaders, copies, vk::DependencyFlags::empty(), &[], &[], &taken);
        // The writes since the last wait: one over the same texels waits for them.
        let mut since = 0;
        for (index, upload) in uploads.iter().enumerate() {
            if uploads[since..index].iter().any(|earlier| earlier.overlaps(upload)) {
                let wait = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                raw.cmd_pipeline_barrier(commands, copies, copies, vk::DependencyFlags::empty(), &wait, &[], &[]);
                since = index;
            }
            match &upload.work {
                Work::Clear if upload.aspects.contains(vk::ImageAspectFlags::COLOR) => raw.cmd_clear_color_image(commands, upload.image, written.0, &vk::ClearColorValue::default(), &[range(upload.aspects)]),
                Work::Clear => raw.cmd_clear_depth_stencil_image(commands, upload.image, written.0, &vk::ClearDepthStencilValue::default(), &[range(upload.aspects)]),
                Work::Copy { staging, layer, at, size } => {
                    let copy = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(upload.aspects).base_array_layer(*layer).layer_count(1))
                        .image_offset(vk::Offset3D { x: at[0] as i32, y: at[1] as i32, z: 0 })
                        .image_extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 });
                    raw.cmd_copy_buffer_to_image(commands, staging.raw, upload.image, written.0, &[copy]);
                }
                Work::Fill { staging, regions } => raw.cmd_copy_buffer_to_image(commands, staging.raw, upload.image, written.0, regions),
            }
        }
        let given: Vec<_> = images.iter().map(|&(image, aspects, _)| barrier(image, aspects, written, sampled)).collect();
        raw.cmd_pipeline_barrier(commands, copies, shaders, vk::DependencyFlags::empty(), &[], &[], &given);
    }
    for staging in uploads.into_iter().filter_map(Upload::staging) {
        device.discard(Garbage::Buffer(staging));
    }
}

struct SamplerInner {
    device: Arc<Device>,
    raw: vk::Sampler,
}

impl Drop for SamplerInner {
    fn drop(&mut self) {
        self.device.discard(Garbage::Sampler(self.raw));
    }
}

/// How a shader reads between an image's texels: linear, held at the edges.
#[derive(Clone)]
pub struct Sampler(Arc<SamplerInner>);

impl Sampler {
    pub fn linear(device: &Arc<Device>) -> Result<Sampler, VulkanError> {
        Sampler::new(device, None, None)
    }

    /// Reads the nearest texel with no mip filtering (e.g. palette lookup tables).
    pub fn nearest(device: &Arc<Device>) -> Result<Sampler, VulkanError> {
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .max_lod(0.0);
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_sampler(&info, None) }.map_err(VulkanError::at("a nearest sampler"))?;
        Ok(Sampler(Arc::new(SamplerInner { device: device.clone(), raw })))
    }

    /// Reads between an image's levels too, and along a slanted surface up
    /// to `anisotropy` texels a pixel, as many of them as the device reads.
    pub fn of_levels(device: &Arc<Device>, anisotropy: u32) -> Result<Sampler, VulkanError> {
        Sampler::new(device, None, Some(anisotropy.clamp(1, device.capabilities.maximum_anisotropy) as f32))
    }

    /// Reads between an image's levels, the image repeated past its edges: a model's material.
    pub fn repeating(device: &Arc<Device>) -> Result<Sampler, VulkanError> {
        Sampler::made(device, None, Some(1.0), vk::SamplerAddressMode::REPEAT)
    }

    /// Compares the depths it reads with the shader's: less or equal passes.
    pub fn comparison(device: &Arc<Device>) -> Result<Sampler, VulkanError> {
        Sampler::new(device, Some(vk::CompareOp::LESS_OR_EQUAL), None)
    }

    fn new(device: &Arc<Device>, compare: Option<vk::CompareOp>, levels: Option<f32>) -> Result<Sampler, VulkanError> {
        Sampler::made(device, compare, levels, vk::SamplerAddressMode::CLAMP_TO_EDGE)
    }

    fn made(device: &Arc<Device>, compare: Option<vk::CompareOp>, levels: Option<f32>, edge: vk::SamplerAddressMode) -> Result<Sampler, VulkanError> {
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(edge)
            .address_mode_v(edge)
            .address_mode_w(edge)
            .compare_enable(compare.is_some())
            .compare_op(compare.unwrap_or(vk::CompareOp::ALWAYS))
            .mipmap_mode(if levels.is_some() { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .max_lod(if levels.is_some() { vk::LOD_CLAMP_NONE } else { 0.0 })
            .anisotropy_enable(levels.is_some_and(|anisotropy| anisotropy > 1.0))
            .max_anisotropy(levels.unwrap_or(1.0));
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_sampler(&info, None) }.map_err(VulkanError::at("a sampler"))?;
        Ok(Sampler(Arc::new(SamplerInner { device: device.clone(), raw })))
    }

    pub(super) fn raw(&self) -> vk::Sampler {
        self.0.raw
    }
}
