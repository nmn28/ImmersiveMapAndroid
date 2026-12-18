// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The instance, the device and its one queue, shared by everything made of
//! them: the memory, the descriptor sets, the pipeline cache, what waits to
//! be copied into images, and what waits to be destroyed.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use ash::{ext, khr, vk};
use gpu_allocator::AllocationSizes;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};

use super::buffer::RawBuffer;
use super::group::DescriptorPools;
use super::image::{RawImage, Upload};

/// What Vulkan refused, and at what.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanError {
    pub what: String,
    /// The code Vulkan gave, where the refusal is its own.
    pub code: Option<vk::Result>,
}

impl std::fmt::Display for VulkanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code {
            Some(code) => write!(f, "{}: {code}", self.what),
            None => f.write_str(&self.what),
        }
    }
}

impl std::error::Error for VulkanError {}

impl VulkanError {
    pub fn new(what: impl Into<String>) -> VulkanError {
        VulkanError { what: what.into(), code: None }
    }

    pub fn at(what: &str) -> impl Fn(vk::Result) -> VulkanError + Copy + '_ {
        move |code| VulkanError { what: what.to_owned(), code: Some(code) }
    }
}

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// What of the device the renderer picks its variants by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// The shaders may cut by a clip distance rather than by a discard.
    pub clip_distances: bool,
    /// The world's depth and stencil: the float depth where the device draws to it.
    pub depth_stencil_format: vk::Format,
    /// The queue writes timestamps, so a frame's time on the GPU is known.
    pub timestamps: bool,
    /// The world may be drawn in samples that become its picture and its depth in the pass (`passes`): Vulkan 1.2's.
    pub smooth_world: bool,
    /// The most texels a sampler may read along a slanted surface's pixel, 1 where the device reads one.
    pub maximum_anisotropy: u32,
}

/// What was made of the device, dropped, and not destroyed yet.
pub(super) enum Garbage {
    Buffer(RawBuffer),
    Image(RawImage),
    Sampler(vk::Sampler),
    Set(vk::DescriptorPool, vk::DescriptorSet),
    SetLayout(vk::DescriptorSetLayout),
    Pipeline(vk::Pipeline),
    PipelineLayout(vk::PipelineLayout),
    RenderPass(vk::RenderPass),
    Framebuffer(vk::Framebuffer),
}

/// Where the pipelines the driver compiled are kept between runs.
struct PipelineCache {
    raw: vk::PipelineCache,
    file: Option<PathBuf>,
    /// The bytes the file holds, so it is written again only when there is more.
    saved: Mutex<usize>,
}

/// The blocks the buffers' memory is taken from the system in: enough for
/// a few tiles, so a block is given back soon after its tiles go.
const MEMORY_BLOCK: u64 = 16 << 20;

/// The device the engine draws with. Everything made of it holds it, so it goes last.
pub struct Device {
    allocator: Option<Mutex<Allocator>>,
    queue: Mutex<vk::Queue>,
    pub queue_family: u32,
    pub name: String,
    pub is_validated: bool,
    pub capabilities: Capabilities,
    pub limits: vk::PhysicalDeviceLimits,
    raw: ash::Device,
    physical: vk::PhysicalDevice,
    pub(super) pools: DescriptorPools,
    pipeline_cache: PipelineCache,
    /// What the next frame copies into images before it draws.
    uploads: Mutex<Vec<Upload>>,
    /// What waits for the GPU, each with the frame it may still be read by.
    trash: Mutex<VecDeque<(u64, Garbage)>>,
    /// The last frame handed to the GPU, counted from 1.
    submitted: AtomicU64,
    messenger: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// What the validation layer complained of, for the tests. Boxed: the messenger holds its address.
    complaints: Box<AtomicU64>,
    instance: ash::Instance,
    entry: ash::Entry,
}

unsafe extern "system" fn validation_message(_severity: vk::DebugUtilsMessageSeverityFlagsEXT, _kind: vk::DebugUtilsMessageTypeFlagsEXT, data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, complaints: *mut c_void) -> vk::Bool32 {
    // Safety: the layer hands a live message, and `complaints` is the device's own counter, which outlives the messenger.
    unsafe {
        (*complaints.cast::<AtomicU64>()).fetch_add(1, Ordering::Relaxed);
        if !(*data).p_message.is_null() {
            let message = CStr::from_ptr((*data).p_message).to_string_lossy();
            log::error!("Vulkan validation: {message}");
            // A test has no logger: what is wrong must still be read.
            eprintln!("Vulkan validation: {message}");
        }
    }
    vk::FALSE
}

/// What `Device::on_instance` makes of a physical device.
struct Made {
    physical: vk::PhysicalDevice,
    name: String,
    queue_family: u32,
    raw: ash::Device,
    allocator: Allocator,
    capabilities: Capabilities,
    limits: vk::PhysicalDeviceLimits,
}

impl Device {
    /// The device of this machine, integrated before discrete. With
    /// `validated` the Khronos validation layer checks every call, where it
    /// is installed. The pipelines the driver compiles are kept in
    /// `pipeline_cache` between runs, when there is such a file.
    pub fn new(validated: bool, pipeline_cache: Option<PathBuf>) -> Result<Arc<Device>, VulkanError> {
        // Safety: the calls below follow Vulkan's order, and what they make is destroyed in `drop`.
        unsafe {
            let entry = ash::Entry::load().map_err(|error| VulkanError::new(format!("no Vulkan here: {error}")))?;
            let layers = entry.enumerate_instance_layer_properties().map_err(VulkanError::at("the layers"))?;
            let is_validated = validated && layers.iter().any(|layer| layer.layer_name_as_c_str() == Ok(VALIDATION_LAYER));
            let offered = entry.enumerate_instance_extension_properties(None).map_err(VulkanError::at("the instance's extensions"))?;
            let offers = |name: &CStr| offered.iter().any(|extension| extension.extension_name_as_c_str() == Ok(name));

            let layer_names: Vec<*const c_char> = is_validated.then_some(VALIDATION_LAYER.as_ptr()).into_iter().collect();
            let mut extensions = Vec::new();
            if is_validated {
                extensions.push(ext::debug_utils::NAME.as_ptr());
            }
            if cfg!(target_os = "android") {
                extensions.extend([khr::surface::NAME.as_ptr(), khr::android_surface::NAME.as_ptr()]);
            }
            // A Mac's Vulkan is a layer over Metal, shown only to who asks for such.
            let portability = offers(khr::portability_enumeration::NAME);
            if portability {
                extensions.push(khr::portability_enumeration::NAME.as_ptr());
            }
            // 1.1 is what Android 10 devices have.
            let application = vk::ApplicationInfo::default().application_name(c"ImmersiveMap").api_version(vk::API_VERSION_1_2);
            let flags = if portability { vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR } else { vk::InstanceCreateFlags::empty() };
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&application).enabled_layer_names(&layer_names).enabled_extension_names(&extensions).flags(flags), None)
                .map_err(VulkanError::at("the instance"))?;

            let complaints = Box::new(AtomicU64::new(0));
            let messenger = is_validated.then(|| {
                let utils = ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                    .pfn_user_callback(Some(validation_message))
                    .user_data(std::ptr::from_ref(&*complaints).cast_mut().cast());
                utils.create_debug_utils_messenger(&info, None).map(|messenger| (utils, messenger))
            });
            let messenger = messenger.and_then(Result::ok);

            match Self::on_instance(&instance) {
                Ok(made) => {
                    let pipeline_cache = PipelineCache::open(&made.raw, pipeline_cache);
                    Ok(Arc::new(Device {
                        allocator: Some(Mutex::new(made.allocator)),
                        queue: Mutex::new(made.raw.get_device_queue(made.queue_family, 0)),
                        queue_family: made.queue_family,
                        name: made.name,
                        is_validated,
                        capabilities: made.capabilities,
                        limits: made.limits,
                        raw: made.raw,
                        physical: made.physical,
                        pools: DescriptorPools::default(),
                        pipeline_cache,
                        uploads: Mutex::new(Vec::new()),
                        trash: Mutex::new(VecDeque::new()),
                        submitted: AtomicU64::new(0),
                        messenger,
                        complaints,
                        instance,
                        entry,
                    }))
                }
                Err(error) => {
                    if let Some((utils, messenger)) = &messenger {
                        utils.destroy_debug_utils_messenger(*messenger, None);
                    }
                    instance.destroy_instance(None);
                    Err(error)
                }
            }
        }
    }

    unsafe fn on_instance(instance: &ash::Instance) -> Result<Made, VulkanError> {
        // Safety: the instance is live, and the device is destroyed here when its allocator cannot be made.
        unsafe {
            let usable = |physical: vk::PhysicalDevice| {
                let properties = instance.get_physical_device_properties(physical);
                let families = instance.get_physical_device_queue_family_properties(physical);
                let family = families.iter().position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))?;
                (properties.api_version >= vk::API_VERSION_1_1).then_some((physical, properties, family as u32, families[family].timestamp_valid_bits > 0))
            };
            let (physical, properties, queue_family, timestamps) = instance
                .enumerate_physical_devices()
                .map_err(VulkanError::at("the devices"))?
                .into_iter()
                .filter_map(usable)
                .min_by_key(|(_, properties, ..)| properties.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU)
                .ok_or_else(|| VulkanError::new("no device with Vulkan 1.1 that draws"))?;
            let name = properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();

            // Vulkan asks every device for one of the two.
            let drawable = |format: &vk::Format| instance.get_physical_device_format_properties(physical, *format).optimal_tiling_features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT);
            let depth_stencil_format = [vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D24_UNORM_S8_UINT].into_iter().find(drawable).ok_or_else(|| VulkanError::new("no format with a depth and a stencil"))?;

            let offered = instance.enumerate_device_extension_properties(physical).map_err(VulkanError::at("the device's extensions"))?;
            // The first the specification asks for where it is offered, the second puts the picture on the screen.
            let wanted: &[&CStr] = if cfg!(target_os = "android") { &[khr::portability_subset::NAME, khr::swapchain::NAME] } else { &[khr::portability_subset::NAME] };
            let extensions: Vec<*const c_char> = wanted.iter().filter(|name| offered.iter().any(|extension| extension.extension_name_as_c_str() == Ok(**name))).map(|name| name.as_ptr()).collect();

            let has = instance.get_physical_device_features(physical);
            // A Mac's Vulkan makes Metal shaders that do not compile of the clip distances naga writes.
            let is_portability = offered.iter().any(|extension| extension.extension_name_as_c_str() == Ok(khr::portability_subset::NAME));
            let clip_distances = has.shader_clip_distance == vk::TRUE && !is_portability;
            // A shader that reads past the end of a buffer gets a value of it or zero, and the GPU goes on.
            let anisotropy = has.sampler_anisotropy == vk::TRUE;
            let maximum_anisotropy = if anisotropy { properties.limits.max_sampler_anisotropy.max(1.0) as u32 } else { 1 };
            let features = vk::PhysicalDeviceFeatures::default().shader_clip_distance(clip_distances).robust_buffer_access(true).sampler_anisotropy(anisotropy);
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&[1.0])];
            let raw = instance
                .create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).enabled_features(&features), None)
                .map_err(VulkanError::at("the device"))?;
            let allocator = Allocator::new(&AllocatorCreateDesc { instance: instance.clone(), device: raw.clone(), physical_device: physical, debug_settings: Default::default(), buffer_device_address: false, allocation_sizes: AllocationSizes::new(MEMORY_BLOCK, MEMORY_BLOCK) });
            match allocator {
                Ok(allocator) => {
                    let limits = &properties.limits;
                    let sampled = limits.framebuffer_color_sample_counts & limits.framebuffer_depth_sample_counts & limits.framebuffer_stencil_sample_counts;
                    let smooth_world = properties.api_version >= vk::API_VERSION_1_2 && sampled.contains(super::passes::WORLD_SAMPLES);
                    let capabilities = Capabilities { clip_distances, depth_stencil_format, timestamps, smooth_world, maximum_anisotropy };
                    Ok(Made { physical, name, queue_family, raw, allocator, capabilities, limits: properties.limits })
                }
                Err(error) => {
                    raw.destroy_device(None);
                    Err(VulkanError::new(format!("the memory: {error}")))
                }
            }
        }
    }

    pub fn raw(&self) -> &ash::Device {
        &self.raw
    }

    pub fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    pub fn physical(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// The queue, held for one call: the frames' and the tests'.
    pub fn queue(&self) -> MutexGuard<'_, vk::Queue> {
        self.queue.lock().expect("the queue")
    }

    pub(super) fn allocator(&self) -> MutexGuard<'_, Allocator> {
        self.allocator.as_ref().expect("taken in drop alone").lock().expect("the allocator")
    }

    pub(super) fn pipeline_cache(&self) -> vk::PipelineCache {
        self.pipeline_cache.raw
    }

    /// Keeps what the driver compiled so far for the next run.
    pub fn save_pipelines(&self) {
        self.pipeline_cache.save(&self.raw);
    }

    /// Whether the fragment shaders read images of `format` between their
    /// texels: a compressed format is one a device may not have.
    pub fn samples_format(&self, format: vk::Format) -> bool {
        // Safety: the physical device is the instance's.
        let properties = unsafe { self.instance.get_physical_device_format_properties(self.physical, format) };
        properties.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    }

    pub fn memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        // Safety: the physical device is the instance's.
        unsafe { self.instance.get_physical_device_memory_properties(self.physical) }
    }

    /// How many times the validation layer complained.
    pub fn complaints(&self) -> u64 {
        self.complaints.load(Ordering::Relaxed)
    }

    /// The device and its limits, in lines for a log.
    pub fn report(&self) -> String {
        let limits = &self.limits;
        format!(
            "Vulkan: {}, {:?}\nlimits: 2D image {}, storage buffers a stage {}, bound sets {}, uniform offsets by {}, storage offsets by {}",
            self.name, self.capabilities, limits.max_image_dimension2_d, limits.max_per_stage_descriptor_storage_buffers, limits.max_bound_descriptor_sets, limits.min_uniform_buffer_offset_alignment, limits.min_storage_buffer_offset_alignment
        )
    }

    /// What the next frame copies, after the copies asked for already.
    pub(super) fn upload(&self, uploads: impl IntoIterator<Item = Upload>) {
        self.uploads.lock().expect("the uploads").extend(uploads);
    }

    pub(super) fn take_uploads(&self) -> Vec<Upload> {
        std::mem::take(&mut self.uploads.lock().expect("the uploads"))
    }

    /// Leaves `garbage` to be destroyed once the GPU is done with the frame
    /// being made now, the last one that can read it.
    pub(super) fn discard(&self, garbage: Garbage) {
        let frame = self.submitted.load(Ordering::Acquire) + 1;
        self.trash.lock().expect("the trash").push_back((frame, garbage));
    }

    /// The number the next submitted frame takes.
    pub(super) fn next_frame(&self) -> u64 {
        self.submitted.load(Ordering::Acquire) + 1
    }

    pub(super) fn frame_submitted(&self, frame: u64) {
        self.submitted.store(frame, Ordering::Release);
    }

    /// The GPU is done with `frame` and every one before it: what they alone could read goes.
    pub(super) fn frame_done(&self, frame: u64) {
        let mut trash = self.trash.lock().expect("the trash");
        // Two threads may have left theirs out of order by a frame: what is late goes with the next.
        let mut done = Vec::new();
        while trash.front().is_some_and(|(last, _)| *last <= frame) {
            done.extend(trash.pop_front().map(|(_, garbage)| garbage));
        }
        drop(trash);
        for garbage in done {
            self.destroy(garbage);
        }
    }

    fn destroy(&self, garbage: Garbage) {
        // Safety: nothing is left that names it, and the GPU is done with it.
        unsafe {
            match garbage {
                Garbage::Buffer(buffer) => buffer.destroy(self),
                Garbage::Image(image) => image.destroy(self),
                Garbage::Sampler(sampler) => self.raw.destroy_sampler(sampler, None),
                Garbage::Set(pool, set) => self.pools.free(&self.raw, pool, set),
                Garbage::SetLayout(layout) => self.raw.destroy_descriptor_set_layout(layout, None),
                Garbage::Pipeline(pipeline) => self.raw.destroy_pipeline(pipeline, None),
                Garbage::PipelineLayout(layout) => self.raw.destroy_pipeline_layout(layout, None),
                Garbage::RenderPass(pass) => self.raw.destroy_render_pass(pass, None),
                Garbage::Framebuffer(framebuffer) => self.raw.destroy_framebuffer(framebuffer, None),
            }
        }
    }

    /// Waits until the GPU has nothing left to do.
    pub fn wait_idle(&self) {
        let _queue = self.queue();
        // Safety: the queue is held, so no thread hands it work meanwhile.
        if let Err(error) = unsafe { self.raw.device_wait_idle() } {
            log::error!("the GPU did not finish: {error}");
        }
    }

    /// Submits `work`, recorded into a command buffer of its own, and waits for the GPU to finish it.
    pub fn run_and_wait(&self, work: impl FnOnce(vk::CommandBuffer)) -> Result<(), VulkanError> {
        // Safety: the pool and the fence are this call's own, and the GPU is done with them when they go.
        unsafe {
            let pool = self.raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family).flags(vk::CommandPoolCreateFlags::TRANSIENT), None).map_err(VulkanError::at("a command pool"))?;
            let fence = self.raw.create_fence(&vk::FenceCreateInfo::default(), None);
            let outcome = fence.and_then(|fence| {
                let commands = self.raw.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                self.raw.begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                work(commands);
                self.raw.end_command_buffer(commands)?;
                let buffers = [commands];
                self.raw.queue_submit(*self.queue(), &[vk::SubmitInfo::default().command_buffers(&buffers)], fence)?;
                self.raw.wait_for_fences(&[fence], true, u64::MAX)
            });
            if outcome.is_err() {
                // Whatever did reach the queue must be done before its pool goes.
                self.wait_idle();
            }
            if let Ok(fence) = fence {
                self.raw.destroy_fence(fence, None);
            }
            self.raw.destroy_command_pool(pool, None);
            outcome.map_err(VulkanError::at("the GPU's work"))
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.wait_idle();
        self.save_pipelines();
        for upload in self.take_uploads() {
            if let Some(staging) = upload.staging() {
                self.destroy(Garbage::Buffer(staging));
            }
        }
        let trash = std::mem::take(&mut *self.trash.lock().expect("the trash"));
        for (_, garbage) in trash {
            self.destroy(garbage);
        }
        // Safety: whatever was made of the device held it, so nothing of it is left.
        unsafe {
            self.pools.destroy(&self.raw);
            self.raw.destroy_pipeline_cache(self.pipeline_cache.raw, None);
            self.allocator = None;
            self.raw.destroy_device(None);
            if let Some((utils, messenger)) = &self.messenger {
                utils.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

impl PipelineCache {
    /// The cache of `file`. The driver checks the bytes are its own and
    /// leaves them out when they are not, as after a system update.
    fn open(device: &ash::Device, file: Option<PathBuf>) -> PipelineCache {
        let bytes = file.as_ref().and_then(|file| std::fs::read(file).ok()).unwrap_or_default();
        // Safety: the bytes live through the call.
        let make = |bytes: &[u8]| unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(bytes), None) };
        let (raw, saved) = match make(&bytes) {
            Ok(raw) => (raw, bytes.len()),
            // Without one the pipelines are compiled every time.
            Err(_) => (make(&[]).unwrap_or_default(), 0),
        };
        PipelineCache { raw, file, saved: Mutex::new(saved) }
    }

    fn save(&self, device: &ash::Device) {
        let Some(file) = &self.file else { return };
        let mut saved = self.saved.lock().expect("the pipelines' file");
        // Safety: the cache is the device's, live until the device goes.
        let Ok(bytes) = (unsafe { device.get_pipeline_cache_data(self.raw) }) else { return };
        if bytes.len() == *saved {
            return;
        }
        // Written beside and moved over, so a run cut short leaves a whole file.
        let beside = file.with_extension("new");
        match std::fs::write(&beside, &bytes).and_then(|()| std::fs::rename(&beside, file)) {
            Ok(()) => *saved = bytes.len(),
            Err(error) => log::warn!("the pipelines were not kept in {}: {error}", file.display()),
        }
    }
}
