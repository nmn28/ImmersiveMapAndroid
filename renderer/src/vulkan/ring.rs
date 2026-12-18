// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The frames on their way: while the GPU draws one the CPU records the
//! next, and a frame begins once the one whose place it takes is drawn.

use std::sync::Arc;

use ash::vk;

use super::device::{Device, VulkanError};
use super::image::record_uploads;

/// How many frames are on their way at most: one the GPU draws and one the
/// CPU records. A third would show every gesture a frame later.
pub const FRAMES: usize = 2;

struct Slot {
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    /// Signalled once the GPU is done with the slot's last frame.
    done: vk::Fence,
    /// Signalled once the screen lets go of the picture the slot's frame draws into.
    acquired: vk::Semaphore,
    /// The slot's last submitted frame, 0 for none.
    frame: u64,
}

/// A frame begun: what it writes goes to its slot's copies.
pub struct Frame {
    slot: usize,
    commands: vk::CommandBuffer,
    acquired: vk::Semaphore,
}

impl Frame {
    /// Which of the `FRAMES` copies of a `per_frame` buffer the frame
    /// writes and reads. A subsystem that writes its buffer only when the
    /// contents change keeps, by this, what each copy holds.
    pub fn slot(&self) -> usize {
        self.slot
    }

    pub(super) fn commands(&self) -> vk::CommandBuffer {
        self.commands
    }

    /// What the picture's acquisition signals.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    pub(super) fn acquired(&self) -> vk::Semaphore {
        self.acquired
    }
}

pub struct Ring {
    device: Arc<Device>,
    slots: Vec<Slot>,
    next: usize,
    /// Two timestamps a slot, where the queue writes them.
    times: vk::QueryPool,
    last_gpu_seconds: Option<f64>,
}

impl Ring {
    pub fn new(device: &Arc<Device>) -> Result<Ring, VulkanError> {
        let failed = VulkanError::at("the frames");
        let raw = device.raw();
        let mut ring = Ring { device: device.clone(), slots: Vec::new(), next: 0, times: vk::QueryPool::null(), last_gpu_seconds: None };
        // Safety: what is made is put in `ring` at once, which destroys it. A null handle is let go as nothing.
        unsafe {
            if device.capabilities.timestamps {
                ring.times = raw.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * FRAMES as u32), None).map_err(failed)?;
            }
            for _ in 0..FRAMES {
                ring.slots.push(Slot { pool: vk::CommandPool::null(), commands: vk::CommandBuffer::null(), done: vk::Fence::null(), acquired: vk::Semaphore::null(), frame: 0 });
                let slot = ring.slots.last_mut().expect("pushed above");
                slot.pool = raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(device.queue_family).flags(vk::CommandPoolCreateFlags::TRANSIENT), None).map_err(failed)?;
                slot.commands = raw.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(slot.pool).command_buffer_count(1)).map_err(failed)?[0];
                slot.done = raw.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(failed)?;
                slot.acquired = raw.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(failed)?;
            }
        }
        Ok(ring)
    }

    /// Begins a frame, once the GPU is done with the one before the last:
    /// the buffers written every frame are the frame's to write from here.
    /// A frame begun and not submitted leaves its place to the next.
    pub fn begin(&mut self) -> Result<Frame, VulkanError> {
        let slot = &self.slots[self.next];
        // Safety: the fence is the slot's own.
        unsafe { self.device.raw().wait_for_fences(&[slot.done], true, u64::MAX) }.map_err(VulkanError::at("the wait for the GPU"))?;
        self.device.frame_done(slot.frame);
        if slot.frame > 0 && self.times != vk::QueryPool::null() {
            let mut times = [0u64; 2];
            // Safety: the queries were written by the frame that is done.
            if unsafe { self.device.raw().get_query_pool_results(self.times, 2 * self.next as u32, &mut times, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                self.last_gpu_seconds = Some(times[1].saturating_sub(times[0]) as f64 * f64::from(self.device.limits.timestamp_period) * 1e-9);
            }
        }
        Ok(Frame { slot: self.next, commands: slot.commands, acquired: slot.acquired })
    }

    /// Begins the frame's commands with what came for the images since the
    /// last one. After this the frame is submitted, whatever it draws.
    pub fn record(&self, frame: &Frame) -> Result<(), VulkanError> {
        let raw = self.device.raw();
        let failed = VulkanError::at("the frame's commands");
        // Safety: the GPU is done with the slot's last commands.
        unsafe {
            raw.reset_command_pool(self.slots[frame.slot].pool, vk::CommandPoolResetFlags::empty()).map_err(failed)?;
            raw.begin_command_buffer(frame.commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(failed)?;
            if self.times != vk::QueryPool::null() {
                raw.cmd_reset_query_pool(frame.commands, self.times, 2 * frame.slot as u32, 2);
                raw.cmd_write_timestamp(frame.commands, vk::PipelineStageFlags::TOP_OF_PIPE, self.times, 2 * frame.slot as u32);
            }
        }
        record_uploads(&self.device, frame.commands);
        Ok(())
    }

    /// Hands the frame to the GPU. With a screen it waits for the picture
    /// the frame acquired, and signals `drawn` once it can be shown.
    pub fn submit(&mut self, frame: Frame, drawn: Option<vk::Semaphore>) -> Result<(), VulkanError> {
        let raw = self.device.raw();
        let failed = VulkanError::at("the frame's submission");
        let slot = &mut self.slots[frame.slot];
        let waits: Vec<_> = drawn.is_some().then_some(slot.acquired).into_iter().collect();
        let signals: Vec<_> = drawn.into_iter().collect();
        // The vertices need not wait for the picture, only its colours.
        let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let number = self.device.next_frame();
        // Safety: the commands are whole, and the fence is reset once nothing but the submission is left to fail.
        unsafe {
            if self.times != vk::QueryPool::null() {
                raw.cmd_write_timestamp(frame.commands, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.times, 2 * frame.slot as u32 + 1);
            }
            raw.end_command_buffer(frame.commands).map_err(failed)?;
            raw.reset_fences(&[slot.done]).map_err(failed)?;
            let commands = [frame.commands];
            let submit = vk::SubmitInfo::default().command_buffers(&commands).wait_semaphores(&waits).wait_dst_stage_mask(&stages[..waits.len()]).signal_semaphores(&signals);
            raw.queue_submit(*self.device.queue(), &[submit], slot.done).map_err(failed)?;
        }
        self.device.frame_submitted(number);
        slot.frame = number;
        self.next = (frame.slot + 1) % FRAMES;
        Ok(())
    }

    /// How long the GPU worked on the last frame known to be done, in
    /// seconds: from its first command to its last.
    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.last_gpu_seconds
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        self.device.wait_idle();
        let raw = self.device.raw();
        // Safety: the GPU is done with them all.
        unsafe {
            for slot in &self.slots {
                raw.destroy_command_pool(slot.pool, None);
                raw.destroy_fence(slot.done, None);
                raw.destroy_semaphore(slot.acquired, None);
            }
            raw.destroy_query_pool(self.times, None);
        }
    }
}
