// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The GPU side of the ground relief (the web's `ground-relief-gpu.ts`):
//! the store's textures on Vulkan (`GroundReliefVulkanTextures`), and the
//! group 3 every draw on the relief binds (`GroundReliefGpu`).

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
use map_frame::planner::T;

use super::ground_relief_frame::GroundReliefFrameValues;
use super::ground_relief_uniform::{self, GROUND_RELIEF_UNIFORM_BYTES};
use crate::relief::lifts::GroundRelief;
use crate::relief::store::GroundReliefTextures;
use crate::vulkan::ring::FRAMES;
use crate::vulkan::{Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Resource, Sampler, VulkanError};

/// A relief texture on the GPU: a tile's heights (`R16_SFLOAT`) or its
/// occlusion of the sky (`R8_UNORM`). Its id names it in the groups made
/// over it.
#[derive(Clone)]
pub struct ReliefTexture {
    pub id: u64,
    pub image: Image,
}

/// The store's textures on Vulkan. A weld is a sub-rectangle upload queued
/// for the next frame, and a texture let go is dropped: the device keeps
/// it until the frames that read it are done.
pub struct GroundReliefVulkanTextures {
    device: Arc<Device>,
    next_id: u64,
}

impl GroundReliefVulkanTextures {
    pub fn new(device: &Arc<Device>) -> GroundReliefVulkanTextures {
        GroundReliefVulkanTextures { device: device.clone(), next_id: 0 }
    }

    fn texture(&mut self, name: &str, format: vk::Format, size: usize, bytes: &[u8]) -> Option<ReliefTexture> {
        match Image::sampled(&self.device, name, format, size as u32, size as u32, Some(bytes)) {
            Ok(image) => {
                self.next_id += 1;
                Some(ReliefTexture { id: self.next_id, image })
            }
            Err(error) => {
                log::warn!("{name}: {error}");
                None
            }
        }
    }
}

fn bytes_of_halves(halves: &[u16]) -> Vec<u8> {
    halves.iter().flat_map(|half| half.to_le_bytes()).collect()
}

impl GroundReliefTextures for GroundReliefVulkanTextures {
    type Texture = ReliefTexture;

    fn heights(&mut self, size: usize, halves: &[u16]) -> Option<ReliefTexture> {
        self.texture("ground relief heights", vk::Format::R16_SFLOAT, size, &bytes_of_halves(halves))
    }

    fn write_heights(&mut self, texture: &ReliefTexture, x: usize, y: usize, width: usize, height: usize, values: &[u16]) {
        if let Err(error) = texture.image.write("ground relief weld", [x as u32, y as u32], [width as u32, height as u32], &bytes_of_halves(values)) {
            log::warn!("ground relief weld: {error}");
        }
    }

    fn occlusion(&mut self, resolution: usize, bytes: &[u8]) -> Option<ReliefTexture> {
        self.texture("ground relief occlusion", vk::Format::R8_UNORM, resolution, bytes)
    }

    fn release(&mut self, texture: ReliefTexture) {
        drop(texture);
    }
}

/// The slot a draw's uniform takes in the frame's buffer: the dynamic offset's alignment.
pub const UNIFORM_SLOT_BYTES: usize = 256;

/// What names a group: the heights the grid rises by, the heights the slopes are shaded by, the occlusion.
type GroupKey = (u64, u64, u64);

/// A draw's relief as `GroundReliefGpu::slot` hands it out, bound at encode (`GroundReliefGpu::bind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReliefBinding {
    key: GroupKey,
    offset: u32,
}

/// The group 3 of the draws on the relief: the uniform at a dynamic offset
/// into the frame's buffer, the terrain the grid rises by (the vertex
/// stage's), the terrain the slopes are shaded by and its occlusion of the
/// sky (the fragment stage's), and the sampler. A group is kept for each
/// set of textures while frames draw with it, and made again only when the
/// uniform's buffer grows.
///
/// A frame takes its slots while it records (`slot`), writes them
/// (`finish`), and binds them while it encodes (`bind`). Each frame of the
/// ring has its own copy of the uniforms, written only when its bytes
/// changed since that copy was last written: a still camera writes none.
pub struct GroundReliefGpu {
    device: Arc<Device>,
    layout: GroupLayout,
    sampler: Sampler,
    /// One texel of no darkening, for a tile whose occlusion is not computed.
    occlusion_fallback: Image,
    buffer: Buffer,
    capacity: usize,
    staging: Vec<u8>,
    /// What each frame's copy of the buffer holds, as last written.
    written: [Vec<u8>; FRAMES],
    used: usize,
    groups: HashMap<GroupKey, Kept>,
}

/// A group kept, the images it reads, and whether this frame draws with it.
struct Kept {
    group: Option<Group>,
    images: [Image; 3],
    used: bool,
}

impl GroundReliefGpu {
    /// `layout` is the relief's group layout, shared with the pipelines that rise by it.
    pub fn new(device: &Arc<Device>, layout: &GroupLayout, sampler: &Sampler) -> Result<GroundReliefGpu, VulkanError> {
        let occlusion_fallback = Image::sampled(device, "ground relief occlusion fallback", vk::Format::R8_UNORM, 1, 1, Some(&[0]))?;
        let capacity = 64;
        Ok(GroundReliefGpu {
            device: device.clone(),
            layout: layout.clone(),
            sampler: sampler.clone(),
            occlusion_fallback,
            buffer: Self::make_buffer(device, capacity)?,
            capacity,
            staging: Vec::new(),
            written: Default::default(),
            used: 0,
            groups: HashMap::new(),
        })
    }

    fn make_buffer(device: &Arc<Device>, capacity: usize) -> Result<Buffer, VulkanError> {
        Buffer::per_frame(device, "ground relief uniforms", vk::BufferUsageFlags::UNIFORM_BUFFER, (capacity * UNIFORM_SLOT_BYTES) as u64)
    }

    /// Starts a frame's recording: every uniform slot is free again.
    pub fn begin(&mut self) {
        self.used = 0;
        self.staging.clear();
        for kept in self.groups.values_mut() {
            kept.used = false;
        }
    }

    /// The relief of one tile's draw: `relief` the terrain the grid rises
    /// by, `shading` the one the slopes are shaded by, over `tile`, with the
    /// frame's datum, rise, shading and darkening.
    pub fn slot(&mut self, relief: &GroundRelief<'_, ReliefTexture>, shading: &GroundRelief<'_, ReliefTexture>, tile: T, frame: &GroundReliefFrameValues, render_map_size: f64) -> ReliefBinding {
        let uniform = ground_relief_uniform::uniform(relief, shading, tile, frame, render_map_size);
        let slot = self.used;
        self.used += 1;
        self.staging.extend(uniform.iter().flat_map(|value| value.to_le_bytes()));
        self.staging.resize(self.used * UNIFORM_SLOT_BYTES, 0);
        let heights = relief.texture();
        let shading_heights = shading.texture();
        let occlusion = shading.occlusion;
        let key = (heights.id, shading_heights.id, occlusion.map_or(0, |texture| texture.id));
        match self.groups.get_mut(&key) {
            Some(kept) => kept.used = true,
            None => {
                let occlusion = occlusion.map_or_else(|| self.occlusion_fallback.clone(), |texture| texture.image.clone());
                self.groups.insert(key, Kept { group: None, images: [heights.image.clone(), shading_heights.image.clone(), occlusion], used: true });
            }
        }
        ReliefBinding { key, offset: (slot * UNIFORM_SLOT_BYTES) as u32 }
    }

    /// The frame's recording done: the buffer grown when the slots outgrew
    /// it, the groups the frame wants made, the ones it left let go, and the
    /// uniforms written to the frame's copy.
    pub fn finish(&mut self, frame: &Frame) -> Result<(), VulkanError> {
        if self.used > self.capacity {
            self.capacity = self.used.next_power_of_two();
            self.buffer = Self::make_buffer(&self.device, self.capacity)?;
            // Every group reads the buffer: made again over the new one, which holds nothing yet.
            for kept in self.groups.values_mut() {
                kept.group = None;
            }
            for written in &mut self.written {
                written.clear();
            }
        }
        self.groups.retain(|_, kept| kept.used);
        let span = Resource::Span { buffer: &self.buffer, offset: 0, size: GROUND_RELIEF_UNIFORM_BYTES as u64 };
        for kept in self.groups.values_mut().filter(|kept| kept.group.is_none()) {
            let [heights, shading, occlusion] = &kept.images;
            kept.group = Some(Group::new(&self.layout, "ground relief", &[span.clone(), Resource::Image(heights), Resource::Image(shading), Resource::Image(occlusion), Resource::Sampler(&self.sampler)])?);
        }
        let written = &mut self.written[frame.slot() % FRAMES];
        if !self.staging.is_empty() && *written != self.staging {
            frame.write(&self.buffer, 0, &self.staging);
            written.clone_from(&self.staging);
        }
        Ok(())
    }

    /// Binds a draw's relief at group 3 of `pass`. Whether its group is
    /// there: a draw whose group could not be made draws nothing.
    pub fn bind(&self, pass: &mut Pass<'_>, binding: ReliefBinding) -> bool {
        let Some(group) = self.groups.get(&binding.key).and_then(|kept| kept.group.as_ref()) else { return false };
        pass.set_group_at(3, group, binding.offset);
        true
    }
}
