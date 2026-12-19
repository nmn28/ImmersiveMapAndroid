// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What the shaders read, by the groups they name it in: WGSL's bind groups,
//! which are Vulkan's descriptor sets. Any thread can make one.
//!
//! A group that reads a buffer written every frame is a set for each frame
//! on its way, each over its own copy, and a pass binds the one of its frame.

use std::sync::{Arc, Mutex};

use ash::vk;

use super::buffer::Buffer;
use super::device::{Device, Garbage, VulkanError};
use super::image::{Image, Sampler};
use super::ring::FRAMES;

/// What a place in a group holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    Uniform,
    /// A uniform bound at an offset said with each draw.
    MovingUniform,
    Storage,
    Image,
    Sampler,
    /// What an earlier subpass left at the fragment's own pixel.
    PassInput,
    /// A place no shader reads, between ones they do.
    Nothing,
}

impl Binding {
    fn kind(self) -> vk::DescriptorType {
        match self {
            Binding::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
            Binding::MovingUniform => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            Binding::Storage => vk::DescriptorType::STORAGE_BUFFER,
            Binding::Image => vk::DescriptorType::SAMPLED_IMAGE,
            Binding::Sampler => vk::DescriptorType::SAMPLER,
            Binding::PassInput => vk::DescriptorType::INPUT_ATTACHMENT,
            Binding::Nothing => unreachable!("a place nothing reads is in no set"),
        }
    }
}

struct LayoutInner {
    device: Arc<Device>,
    raw: vk::DescriptorSetLayout,
    bindings: Vec<Binding>,
}

impl Drop for LayoutInner {
    fn drop(&mut self) {
        self.device.discard(Garbage::SetLayout(self.raw));
    }
}

/// What a group of a pipeline holds, place by place from 0.
#[derive(Clone)]
pub struct GroupLayout(Arc<LayoutInner>);

impl GroupLayout {
    pub fn new(device: &Arc<Device>, name: &str, bindings: &[Binding]) -> Result<GroupLayout, VulkanError> {
        let places: Vec<_> = bindings
            .iter()
            .enumerate()
            .filter(|(_, binding)| **binding != Binding::Nothing)
            .map(|(place, binding)| {
                let stages = if *binding == Binding::PassInput { vk::ShaderStageFlags::FRAGMENT } else { vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT };
                vk::DescriptorSetLayoutBinding::default().binding(place as u32).descriptor_type(binding.kind()).descriptor_count(1).stage_flags(stages)
            })
            .collect();
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&places), None) }.map_err(VulkanError::at(name))?;
        Ok(GroupLayout(Arc::new(LayoutInner { device: device.clone(), raw, bindings: bindings.to_vec() })))
    }

    pub(super) fn raw(&self) -> vk::DescriptorSetLayout {
        self.0.raw
    }
}

/// What a group puts in a place of its layout.
#[derive(Clone)]
pub enum Resource<'a> {
    /// A whole buffer.
    Buffer(&'a Buffer),
    /// `size` bytes of a buffer from `offset`.
    Span { buffer: &'a Buffer, offset: u64, size: u64 },
    Image(&'a Image),
    Sampler(&'a Sampler),
    /// For a place of `Binding::Nothing`.
    Nothing,
}

/// What a group reads, kept as long as the group is.
enum Kept {
    Buffer { _buffer: Buffer },
    Image { _image: Image },
    Sampler { _sampler: Sampler },
}

struct Inner {
    layout: GroupLayout,
    /// One, or one for each frame on its way.
    sets: Vec<(vk::DescriptorPool, vk::DescriptorSet)>,
    _kept: Vec<Kept>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        for &(pool, set) in &self.sets {
            self.layout.0.device.discard(Garbage::Set(pool, set));
        }
    }
}

/// A handle: its clones are the same group.
#[derive(Clone)]
pub struct Group(Arc<Inner>);

impl Group {
    pub fn new(layout: &GroupLayout, name: &str, resources: &[Resource<'_>]) -> Result<Group, VulkanError> {
        let device = &layout.0.device;
        assert_eq!(resources.len(), layout.0.bindings.len(), "{name}: a resource for every place of the layout");
        let buffer_of = |resource: &Resource<'_>| match resource {
            Resource::Buffer(buffer) | Resource::Span { buffer, .. } => Some((*buffer).clone()),
            _ => None,
        };
        let copies = if resources.iter().filter_map(buffer_of).any(|buffer| buffer.is_per_frame()) { FRAMES } else { 1 };
        let kept = resources
            .iter()
            .filter_map(|resource| match resource {
                Resource::Buffer(buffer) | Resource::Span { buffer, .. } => Some(Kept::Buffer { _buffer: (*buffer).clone() }),
                Resource::Image(image) => Some(Kept::Image { _image: (*image).clone() }),
                Resource::Sampler(sampler) => Some(Kept::Sampler { _sampler: (*sampler).clone() }),
                Resource::Nothing => None,
            })
            .collect();
        let mut group = Inner { layout: layout.clone(), sets: Vec::with_capacity(copies), _kept: kept };
        for slot in 0..copies {
            let (pool, set) = device.pools.allocate(device.raw(), layout.raw(), name)?;
            group.sets.push((pool, set));
            let buffers: Vec<[vk::DescriptorBufferInfo; 1]> = resources
                .iter()
                .map(|resource| match resource {
                    Resource::Buffer(buffer) => [vk::DescriptorBufferInfo { buffer: buffer.raw(), offset: buffer.offset(slot), range: buffer.size() }],
                    Resource::Span { buffer, offset, size } => [vk::DescriptorBufferInfo { buffer: buffer.raw(), offset: buffer.offset(slot) + offset, range: *size }],
                    _ => Default::default(),
                })
                .collect();
            let images: Vec<[vk::DescriptorImageInfo; 1]> = resources
                .iter()
                .zip(&layout.0.bindings)
                .map(|(resource, binding)| match resource {
                    // A subpass reads the depth in the layout the pass left it in (`passes`).
                    Resource::Image(image) => [vk::DescriptorImageInfo::default().image_view(image.read_view()).image_layout(if *binding == Binding::PassInput { vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL })],
                    Resource::Sampler(sampler) => [vk::DescriptorImageInfo::default().sampler(sampler.raw())],
                    _ => Default::default(),
                })
                .collect();
            let writes: Vec<_> = resources
                .iter()
                .enumerate()
                .filter(|(_, resource)| !matches!(resource, Resource::Nothing))
                .map(|(place, resource)| {
                    let write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(place as u32).descriptor_type(layout.0.bindings[place].kind());
                    match resource {
                        Resource::Buffer(_) | Resource::Span { .. } => write.buffer_info(&buffers[place]),
                        _ => write.image_info(&images[place]),
                    }
                })
                .collect();
            // Safety: the set is this call's alone so far, and what it names is kept by the group.
            unsafe { device.raw().update_descriptor_sets(&writes, &[]) };
        }
        Ok(Group(Arc::new(group)))
    }

    /// The set of the frame in `slot`.
    pub(super) fn set(&self, slot: usize) -> vk::DescriptorSet {
        self.0.sets[slot % self.0.sets.len()].1
    }
}

/// The sets a pool holds. A tile takes a set for each of its layers, some
/// twenty, and the relief one for each terrain a frame draws with, its
/// moving uniform and three images in each frame's copy.
const SETS_PER_POOL: u32 = 512;

/// The pools the sets are taken from and given back to, one more made when they are full.
#[derive(Default)]
pub(super) struct DescriptorPools(Mutex<Vec<vk::DescriptorPool>>);

impl DescriptorPools {
    fn allocate(&self, device: &ash::Device, layout: vk::DescriptorSetLayout, name: &str) -> Result<(vk::DescriptorPool, vk::DescriptorSet), VulkanError> {
        let mut pools = self.0.lock().expect("the descriptor pools");
        let layouts = [layout];
        // Safety: the pools are touched under the lock alone, and live until the device goes.
        unsafe {
            let take = |pool: vk::DescriptorPool| device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)).map(|sets| (pool, sets[0]));
            // The newest has room nearly always.
            if let Some(taken) = pools.iter().rev().find_map(|&pool| take(pool).ok()) {
                return Ok(taken);
            }
            let size = |ty, sets: u32| vk::DescriptorPoolSize { ty, descriptor_count: sets };
            let sizes = [
                size(vk::DescriptorType::STORAGE_BUFFER, SETS_PER_POOL * 3),
                size(vk::DescriptorType::UNIFORM_BUFFER, 64),
                size(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, 64),
                size(vk::DescriptorType::SAMPLED_IMAGE, 192),
                size(vk::DescriptorType::SAMPLER, 64),
                size(vk::DescriptorType::INPUT_ATTACHMENT, 16),
            ];
            let info = vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET).max_sets(SETS_PER_POOL).pool_sizes(&sizes);
            let pool = device.create_descriptor_pool(&info, None).map_err(VulkanError::at(name))?;
            pools.push(pool);
            take(pool).map_err(VulkanError::at(name))
        }
    }

    /// Safety: the set is of the pool, and the GPU is done with it.
    pub unsafe fn free(&self, device: &ash::Device, pool: vk::DescriptorPool, set: vk::DescriptorSet) {
        let _pools = self.0.lock().expect("the descriptor pools");
        // Safety: the caller's word, and the pool is touched under the lock alone.
        if let Err(error) = unsafe { device.free_descriptor_sets(pool, &[set]) } {
            log::error!("a descriptor set: {error}");
        }
    }

    /// Safety: the GPU is done with every set.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        for pool in self.0.lock().expect("the descriptor pools").drain(..) {
            // Safety: the caller's word.
            unsafe { device.destroy_descriptor_pool(pool, None) };
        }
    }
}
