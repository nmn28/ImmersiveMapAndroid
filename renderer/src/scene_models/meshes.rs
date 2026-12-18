// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The scene models' meshes on the GPU, one for each file however many
//! models draw it (the Swift engine's `SceneModelMeshStore`). A mesh is
//! read, its pictures decoded and their smaller levels made, and its
//! buffers filled on a thread of the store's own, one file at a time, and
//! the frames draw the models whose mesh is there. A file that fails is
//! tried again after a pause, three times in all. Only the last step of a
//! load touches the GPU, and a store that goes takes what does it along,
//! so its thread never holds the device past it. The meshes no model
//! draws stay for a model that comes back, until together they pass the
//! store's budget, and then the longest unused go first.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use ash::vk;

use super::asset::{self, Asset, ModelFiles, Picture, VERTEX_BYTES};
use super::math::Bounds;
use crate::vulkan::image::LevelTexels;
use crate::vulkan::{Buffer, Device, Group, GroupLayout, Image, Resource, Sampler, VulkanError};

/// The memory the meshes no model draws may keep, bytes.
const COST_LIMIT: u64 = 128 * 1024 * 1024;
/// How many times a file is read before it is given up on.
const MAXIMUM_ATTEMPTS: u32 = 3;
/// The pause before a file that failed is read again, for each time it has failed.
const RETRY_PAUSE: Duration = Duration::from_secs(5);
/// The largest side of a material's picture: a larger one is drawn from its smaller levels.
const MAXIMUM_PICTURE_SIDE: u32 = 4096;

/// A run of a mesh's indices and what it is drawn with.
pub struct GpuPart {
    pub first_index: u32,
    pub index_count: u32,
    pub base_color: [f32; 4],
    /// The material's picture and how it is read.
    pub material: Group,
}

/// A model's mesh on the GPU.
pub struct GpuMesh {
    pub vertices: Buffer,
    pub indices: Buffer,
    pub parts: Vec<GpuPart>,
    pub bounds: Bounds,
    /// The bytes it holds on the GPU.
    pub cost: u64,
}

/// A picture halved: each texel the mean of the four it covers.
fn halved(picture: &Picture) -> Picture {
    let (width, height) = ((picture.width / 2).max(1), (picture.height / 2).max(1));
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    let at = |x: u32, y: u32| {
        let start = (y.min(picture.height - 1) as usize * picture.width as usize + x.min(picture.width - 1) as usize) * 4;
        &picture.rgba[start..start + 4]
    };
    for y in 0..height {
        for x in 0..width {
            let four = [at(x * 2, y * 2), at(x * 2 + 1, y * 2), at(x * 2, y * 2 + 1), at(x * 2 + 1, y * 2 + 1)];
            for channel in 0..4 {
                rgba.push(((four.iter().map(|texel| u32::from(texel[channel])).sum::<u32>() + 2) / 4) as u8);
            }
        }
    }
    Picture { width, height, rgba }
}

/// A picture with every smaller level after it, as one run of bytes, and where each level lies.
pub fn with_levels(picture: &Picture, maximum_side: u32) -> (Vec<u8>, Vec<LevelTexels>, [u32; 2]) {
    let mut level = None;
    // A picture past what the GPU takes starts from the first level that fits.
    while level.as_ref().unwrap_or(picture).width.max(level.as_ref().unwrap_or(picture).height) > maximum_side {
        level = Some(halved(level.as_ref().unwrap_or(picture)));
    }
    let first = level.as_ref().unwrap_or(picture);
    let size = [first.width, first.height];
    let (mut texels, mut levels) = (first.rgba.clone(), vec![LevelTexels { level: 0, layer: 0, offset: 0, size }]);
    let mut current = halved(first);
    let mut previous = size;
    while previous != [1, 1] {
        levels.push(LevelTexels { level: levels.len() as u32, layer: 0, offset: texels.len() as u64, size: [current.width, current.height] });
        texels.extend_from_slice(&current.rgba);
        previous = [current.width, current.height];
        current = halved(&current);
    }
    (texels, levels, size)
}

/// What the store's thread makes a mesh with.
#[derive(Clone)]
struct Maker {
    device: Arc<Device>,
    material: GroupLayout,
    sampler: Sampler,
    white: Image,
}

impl Maker {
    fn mesh(&self, source: &str, asset: &Asset) -> Result<GpuMesh, VulkanError> {
        let vertices = Buffer::with_contents(&self.device, source, vk::BufferUsageFlags::VERTEX_BUFFER, &asset.vertices)?;
        let index_bytes: Vec<u8> = asset.indices.iter().flat_map(|index| index.to_le_bytes()).collect();
        let indices = Buffer::with_contents(&self.device, source, vk::BufferUsageFlags::INDEX_BUFFER, &index_bytes)?;
        let mut cost = (asset.vertices.len() + index_bytes.len()) as u64;
        let limit = MAXIMUM_PICTURE_SIDE.min(self.device.limits.max_image_dimension2_d);
        let mut images = Vec::with_capacity(asset.pictures.len());
        for picture in &asset.pictures {
            let (texels, levels, size) = with_levels(picture, limit);
            cost += texels.len() as u64;
            // The channels are read as they are stored, with no decode, as every model's picture is.
            images.push(Image::sampled_levels(&self.device, source, vk::Format::R8G8B8A8_UNORM, (size[0], size[1]), None, &texels, &levels)?);
        }
        let parts = asset
            .parts
            .iter()
            .map(|part| {
                let image = part.picture.and_then(|picture| images.get(picture)).unwrap_or(&self.white);
                let material = Group::new(&self.material, source, &[Resource::Image(image), Resource::Sampler(&self.sampler)])?;
                Ok(GpuPart { first_index: part.first_index, index_count: part.index_count, base_color: part.base_color, material })
            })
            .collect::<Result<Vec<_>, VulkanError>>()?;
        Ok(GpuMesh { vertices, indices, parts, bounds: asset.bounds, cost })
    }
}

enum Entry {
    Loading { attempts: u32 },
    Ready { mesh: Arc<GpuMesh>, last_used: u64 },
    Failed { attempts: u32, retry_at: Option<Instant> },
}

type Landed = (String, Result<GpuMesh, String>);

/// The meshes of the models' files.
pub struct MeshStore {
    /// Gone with the store: its thread finds `None` and makes nothing.
    maker: Arc<RwLock<Option<Maker>>>,
    files: Arc<dyn ModelFiles>,
    entries: HashMap<String, Entry>,
    /// The thread that reads the files, started with the first of them.
    worker: Option<(Sender<String>, Receiver<Landed>)>,
    loading: usize,
    use_clock: u64,
    cost_limit: u64,
}

impl MeshStore {
    pub fn new(device: &Arc<Device>, material: &GroupLayout, files: Arc<dyn ModelFiles>) -> Result<MeshStore, VulkanError> {
        let maker = Maker { device: device.clone(), material: material.clone(), sampler: Sampler::repeating(device)?, white: Image::sampled(device, "a model without a picture", vk::Format::R8G8B8A8_UNORM, 1, 1, Some(&[u8::MAX; 4]))? };
        Ok(MeshStore { maker: Arc::new(RwLock::new(Some(maker))), files, entries: HashMap::new(), worker: None, loading: 0, use_clock: 0, cost_limit: COST_LIMIT })
    }

    /// Reads the files with `files` from now on. What was read stays.
    pub fn set_files(&mut self, files: Arc<dyn ModelFiles>) {
        self.files = files;
        self.worker = None;
        // What the old thread was reading is asked for again.
        self.entries.retain(|_, entry| !matches!(entry, Entry::Loading { .. }));
        self.loading = 0;
    }

    /// Whether a file is being read.
    pub fn is_loading(&self) -> bool {
        self.loading > 0
    }

    pub fn pending(&self) -> usize {
        self.loading
    }

    /// How long until a file that failed is read again, `None` with none waiting.
    pub fn retry_after(&self) -> Option<Duration> {
        let now = Instant::now();
        let waits = self.entries.values().filter_map(|entry| match entry {
            Entry::Failed { retry_at: Some(at), .. } => Some(at.saturating_duration_since(now)),
            _ => None,
        });
        waits.min()
    }

    /// Takes in the meshes read since the last frame, and starts the frame's count of what is drawn.
    pub fn begin_frame(&mut self) {
        self.use_clock += 1;
        let Some((_, landed)) = &self.worker else { return };
        loop {
            match landed.try_recv() {
                Ok((source, made)) => {
                    let attempts = match self.entries.get(&source) {
                        Some(Entry::Loading { attempts }) => *attempts,
                        // Asked for under other files, or no longer wanted.
                        _ => continue,
                    };
                    self.loading -= 1;
                    let entry = match made {
                        Ok(mesh) => Entry::Ready { mesh: Arc::new(mesh), last_used: self.use_clock },
                        Err(why) => {
                            log::warn!("a model was not read: {why}");
                            let retry_at = (attempts < MAXIMUM_ATTEMPTS).then(|| Instant::now() + RETRY_PAUSE * attempts);
                            Entry::Failed { attempts, retry_at }
                        }
                    };
                    self.entries.insert(source, entry);
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    // The thread is gone: what it had is asked for again by the next frame.
                    self.worker = None;
                    self.entries.retain(|_, entry| !matches!(entry, Entry::Loading { .. }));
                    self.loading = 0;
                    return;
                }
            }
        }
    }

    /// The mesh of a file a model of this frame draws, `None` until it is
    /// read: asked for when the store has not met it, and again when its
    /// pause after a failure is over.
    pub fn mesh(&mut self, source: &str) -> Option<Arc<GpuMesh>> {
        let attempts = match self.entries.get_mut(source) {
            Some(Entry::Ready { mesh, last_used }) => {
                *last_used = self.use_clock;
                return Some(mesh.clone());
            }
            Some(Entry::Loading { .. }) => return None,
            Some(Entry::Failed { attempts, retry_at }) => match retry_at {
                Some(at) if Instant::now() >= *at => *attempts,
                _ => return None,
            },
            None => 0,
        };
        if self.worker.is_none() {
            self.worker = self.start();
        }
        let (requests, _) = self.worker.as_ref()?;
        if requests.send(source.to_owned()).is_ok() {
            self.entries.insert(source.to_owned(), Entry::Loading { attempts: attempts + 1 });
            self.loading += 1;
        }
        None
    }

    /// Lets go of the longest unused meshes no model of this frame drew, while they are over the budget.
    pub fn end_frame(&mut self) {
        let cost = |entry: &Entry| match entry {
            Entry::Ready { mesh, .. } => mesh.cost,
            _ => 0,
        };
        let mut total: u64 = self.entries.values().map(cost).sum();
        while total > self.cost_limit {
            let oldest = self.entries.iter().filter_map(|(source, entry)| match entry {
                Entry::Ready { last_used, .. } if *last_used < self.use_clock => Some((*last_used, source)),
                _ => None,
            });
            let Some((_, source)) = oldest.min_by_key(|(last_used, _)| *last_used) else { return };
            let source = source.clone();
            total -= self.entries.remove(&source).as_ref().map_or(0, cost);
        }
    }

    /// Lets go of every mesh no model of the last frame drew: the system is short of memory.
    pub fn trim(&mut self) {
        let clock = self.use_clock;
        self.entries.retain(|_, entry| !matches!(entry, Entry::Ready { last_used, .. } if *last_used < clock));
    }

    fn start(&self) -> Option<(Sender<String>, Receiver<Landed>)> {
        let (requests, asked) = std::sync::mpsc::channel::<String>();
        let (landing, landed) = std::sync::mpsc::channel::<Landed>();
        let (maker, files) = (self.maker.clone(), self.files.clone());
        let read = move || {
            for source in asked {
                let asset = asset::load(&source, files.as_ref());
                // Made and handed over while the store is there to take it.
                let maker = maker.read().expect("the maker");
                let Some(maker) = maker.as_ref() else { return };
                let made = asset.and_then(|asset| maker.mesh(&source, &asset).map_err(|error| format!("{source}: {error}")));
                if landing.send((source, made)).is_err() {
                    return;
                }
            }
        };
        match std::thread::Builder::new().name("scene models".to_owned()).spawn(read) {
            Ok(_) => Some((requests, landed)),
            Err(error) => {
                log::error!("no thread for the models: {error}");
                None
            }
        }
    }
}

impl Drop for MeshStore {
    fn drop(&mut self) {
        // Waits for a mesh being made, and leaves the files read after it nothing to be made with.
        *self.maker.write().expect("the maker") = None;
    }
}

/// The bytes a vertex of a mesh takes, as the pipelines read it.
pub const VERTEX_STRIDE: u32 = VERTEX_BYTES as u32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_carries_every_smaller_level_down_to_one_texel() {
        let picture = Picture { width: 8, height: 2, rgba: (0..8 * 2).flat_map(|texel| [texel as u8 * 10, 0, 0, 255]).collect() };
        let (texels, levels, size) = with_levels(&picture, 4096);
        assert_eq!(size, [8, 2]);
        assert_eq!(levels.iter().map(|level| level.size).collect::<Vec<_>>(), [[8, 2], [4, 1], [2, 1], [1, 1]]);
        assert_eq!(levels.iter().map(|level| level.offset).collect::<Vec<_>>(), [0, 64, 80, 88]);
        assert_eq!(texels.len(), 92);
        // The first texel of the second level is the mean of the four it covers: 0, 10, 80 and 90.
        assert_eq!(texels[64], 45);
        // A picture past the limit starts from the level that fits.
        let (texels, levels, size) = with_levels(&picture, 4);
        assert_eq!((size, levels.len(), texels.len()), ([4, 1], 3, 28));
        let single = Picture { width: 1, height: 1, rgba: vec![1, 2, 3, 4] };
        assert_eq!(with_levels(&single, 4096).1.len(), 1);
    }
}
