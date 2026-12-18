// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Vulkan as the renderer uses it: a thin layer, shaped by what a phone's
//! GPU is. The CPU and the GPU share one memory, so a buffer is written
//! where the GPU reads it, from any thread, with no copy between (`buffer`).
//! The GPU draws in tiles kept in memory of its own, so the whole map is one
//! render pass whose depth never leaves the GPU (`passes`).
//!
//! What is dropped is destroyed once the GPU is done with it (`device`), and
//! what the CPU writes every frame has a copy for each frame on its way
//! (`ring`), so no thread waits for the GPU but the one that begins a frame.

pub mod buffer;
pub mod device;
pub mod group;
pub mod image;
pub mod pass;
pub mod passes;
pub mod pipeline;
pub mod ring;
pub mod shader;
#[cfg(target_os = "android")]
pub mod swapchain;
pub mod turn;

pub use buffer::Buffer;
pub use device::{Device, VulkanError};
pub use group::{Binding, Group, GroupLayout, Resource};
pub use image::{Image, Sampler};
pub use pass::Pass;
pub use pipeline::{Pipeline, PipelineDescription};
pub use ring::Frame;
pub use turn::Turn;
