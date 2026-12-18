// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The pictures of an Android window, taken from the screen and given back
//! to be shown at its pace.

use std::sync::Arc;

use ash::{khr, vk};

use super::device::{Device, VulkanError};
use super::ring::Frame;
use super::turn::Turn;

/// The pictures the window is asked for: one on the screen, one waiting for
/// its refresh, one being drawn. The window may want more: five on the Pixel 10a.
const PICTURES: u32 = 3;

pub struct Swapchain {
    device: Arc<Device>,
    surfaces: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swapchains: khr::swapchain::Device,
    raw: vk::SwapchainKHR,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    /// The window's turn the pictures are made for, and the same for the shaders.
    transform: vk::SurfaceTransformFlagsKHR,
    turn: Turn,
    views: Vec<vk::ImageView>,
    /// Signalled once the GPU has drawn a picture, one for each.
    drawn: Vec<vk::Semaphore>,
}

impl Swapchain {
    /// The pictures of `window`, an `ANativeWindow` the caller keeps longer, `width` by `height`.
    ///
    /// # Safety
    /// `window` is a live native window.
    pub unsafe fn new(device: &Arc<Device>, window: *mut vk::ANativeWindow, width: u32, height: u32) -> Result<Swapchain, VulkanError> {
        let (entry, instance) = (device.entry(), device.instance());
        let surfaces = khr::surface::Instance::new(entry, instance);
        // Safety: the caller's word, and what is made is put in `swapchain` at once, which destroys it.
        unsafe {
            let surface = khr::android_surface::Instance::new(entry, instance).create_android_surface(&vk::AndroidSurfaceCreateInfoKHR::default().window(window), None).map_err(VulkanError::at("the window"))?;
            let mut swapchain = Swapchain {
                device: device.clone(),
                surfaces,
                surface,
                swapchains: khr::swapchain::Device::new(instance, device.raw()),
                raw: vk::SwapchainKHR::null(),
                format: vk::SurfaceFormatKHR::default(),
                extent: vk::Extent2D::default(),
                transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
                turn: Turn::None,
                views: Vec::new(),
                drawn: Vec::new(),
            };
            let shows = swapchain.surfaces.get_physical_device_surface_support(device.physical(), device.queue_family, surface).map_err(VulkanError::at("the window"))?;
            if !shows {
                return Err(VulkanError::new("the device cannot show a picture in the window"));
            }
            let formats = swapchain.surfaces.get_physical_device_surface_formats(device.physical(), surface).map_err(VulkanError::at("the window's formats"))?;
            // Not sRGB: the shaders write colours already in sRGB, which such a picture would encode again, every colour lighter than the style's.
            swapchain.format = [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM]
                .iter()
                .find_map(|wanted| formats.iter().find(|format| format.format == *wanted))
                .copied()
                .ok_or_else(|| VulkanError::new(format!("the window has no format the map draws in, only {formats:?}")))?;
            swapchain.resize(width, height)?;
            Ok(swapchain)
        }
    }

    pub fn format(&self) -> vk::Format {
        self.format.format
    }

    /// The pictures' own size.
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// How far the map lies turned in the pictures.
    pub fn turn(&self) -> Turn {
        self.turn
    }

    pub fn views(&self) -> &[vk::ImageView] {
        &self.views
    }

    /// Makes the pictures again for a map `width` by `height`, as far as the
    /// window allows, turned as the screen is. Waits for the GPU.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), VulkanError> {
        self.device.wait_idle();
        self.forget_pictures();
        let failed = VulkanError::at("the window's pictures");
        // Safety: the surface is live, and the GPU is done with the pictures before these.
        unsafe {
            let can = self.surfaces.get_physical_device_surface_capabilities(self.device.physical(), self.surface).map_err(failed)?;
            // The caller's word over the window's own: Android tells the app
            // of a turned window before the window itself has the new size.
            (self.transform, self.turn) = turn_of(&can);
            let (width, height) = self.turn.size((width, height));
            self.extent = vk::Extent2D { width: width.clamp(can.min_image_extent.width, can.max_image_extent.width), height: height.clamp(can.min_image_extent.height, can.max_image_extent.height) };
            let most = if can.max_image_count == 0 { u32::MAX } else { can.max_image_count };
            // Whether what is behind shows through is the window's to say.
            let alpha = [vk::CompositeAlphaFlagsKHR::INHERIT, vk::CompositeAlphaFlagsKHR::OPAQUE].into_iter().find(|alpha| can.supported_composite_alpha.contains(*alpha)).unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
            let before = self.raw;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(PICTURES.max(can.min_image_count).min(most))
                .image_format(self.format.format)
                .image_color_space(self.format.color_space)
                .image_extent(self.extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .pre_transform(self.transform)
                .composite_alpha(alpha)
                // Every picture is shown, each at a refresh of the screen.
                .present_mode(vk::PresentModeKHR::FIFO)
                .clipped(true)
                .old_swapchain(before);
            let made = self.swapchains.create_swapchain(&info, None);
            self.swapchains.destroy_swapchain(before, None);
            self.raw = vk::SwapchainKHR::null();
            self.raw = made.map_err(failed)?;
            for image in self.swapchains.get_swapchain_images(self.raw).map_err(failed)? {
                let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
                self.views.push(self.device.raw().create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(self.format.format).subresource_range(range), None).map_err(failed)?);
                self.drawn.push(self.device.raw().create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(failed)?);
            }
        }
        Ok(())
    }

    /// The picture the frame draws into, by its place, and `None` when the
    /// window has changed and the pictures must be made again first.
    pub fn acquire(&self, frame: &Frame) -> Result<Option<usize>, VulkanError> {
        // Safety: the frame's semaphore is not waited for by any other.
        match unsafe { self.swapchains.acquire_next_image(self.raw, u64::MAX, frame.acquired(), vk::Fence::null()) } {
            // A picture not turned as the screen is still shows as it should, and `present` tells of it.
            Ok((picture, _)) => Ok(Some(picture as usize)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(None),
            Err(error) => Err(VulkanError::at("the next picture")(error)),
        }
    }

    /// What the frame signals once `picture` is drawn.
    pub fn drawn(&self, picture: usize) -> vk::Semaphore {
        self.drawn[picture]
    }

    /// Gives the picture to the screen. False when the window has changed,
    /// or the phone was turned from one side to the other, which leaves the
    /// window its size.
    pub fn present(&self, picture: usize) -> Result<bool, VulkanError> {
        let (waits, swapchains, pictures) = ([self.drawn[picture]], [self.raw], [picture as u32]);
        let info = vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&swapchains).image_indices(&pictures);
        // Safety: the frame that signals the semaphore is submitted.
        match unsafe { self.swapchains.queue_present(*self.device.queue(), &info) } {
            Ok(false) => Ok(true),
            // Safety: the surface is live.
            Ok(true) => match unsafe { self.surfaces.get_physical_device_surface_capabilities(self.device.physical(), self.surface) } {
                Ok(can) => Ok(turn_of(&can).0 == self.transform),
                Err(error) => Err(VulkanError::at("the window's turn")(error)),
            },
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(false),
            Err(error) => Err(VulkanError::at("showing the picture")(error)),
        }
    }

    /// Safety in the caller: the GPU is done with the pictures.
    fn forget_pictures(&mut self) {
        // Safety: the caller's word.
        unsafe {
            for view in self.views.drain(..) {
                self.device.raw().destroy_image_view(view, None);
            }
            for drawn in self.drawn.drain(..) {
                self.device.raw().destroy_semaphore(drawn, None);
            }
        }
    }
}

/// The turn to make the window's pictures with: the screen's own, so that
/// the system has none to make. A mirrored screen is left to the system.
fn turn_of(can: &vk::SurfaceCapabilitiesKHR) -> (vk::SurfaceTransformFlagsKHR, Turn) {
    use vk::SurfaceTransformFlagsKHR as Transform;
    let turn = match can.current_transform {
        Transform::ROTATE_90 => Turn::Quarter,
        Transform::ROTATE_180 => Turn::Half,
        Transform::ROTATE_270 => Turn::ThreeQuarters,
        _ if can.supported_transforms.contains(Transform::IDENTITY) => return (Transform::IDENTITY, Turn::None),
        _ => Turn::None,
    };
    (can.current_transform, turn)
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        self.device.wait_idle();
        self.forget_pictures();
        // Safety: the GPU is done with them, and the surface goes last.
        unsafe {
            self.swapchains.destroy_swapchain(self.raw, None);
            self.surfaces.destroy_surface(self.surface, None);
        }
    }
}
