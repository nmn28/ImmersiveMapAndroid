// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The relief's seams faked for the tests (the web's
//! `testing/ground-relief-fakes.ts`): textures as plain values that keep
//! their texels, a terrain source whose answers the test hands out, and a
//! store over them. Used by the relief's tests only.

use std::collections::HashMap;

use map_frame::planner::T;

use super::settings::GroundReliefSettings;
use super::store::{GroundReliefHeights, GroundReliefOcclusionJob, GroundReliefOcclusionKey, GroundReliefStore, GroundReliefTerrainLanded, GroundReliefTerrainResponse, GroundReliefTerrainSource, GroundReliefTextures};

/// A Terrarium PNG of `size` texels a side, every one at `metres`.
pub(crate) fn terrarium_png(size: u32, metres: i32) -> Vec<u8> {
    let encoded = (metres + 32768) as u32;
    let pixel = [(encoded >> 8) as u8, (encoded & 0xFF) as u8, 0];
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, size, size);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("a header");
        writer.write_image_data(&pixel.repeat((size * size) as usize)).expect("the pixels");
    }
    bytes
}

/// Textures as numbers, every one made, written and released recorded, the heights' texels kept as the GPU would hold them.
#[derive(Default)]
pub(crate) struct FakeReliefTextures {
    next_id: u32,
    pub made: Vec<u32>,
    pub released: Vec<u32>,
    pub writes: usize,
    pub occlusions: usize,
    texels: HashMap<u32, (usize, Vec<u16>)>,
}

impl FakeReliefTextures {
    /// A texel of a heights texture as the GPU holds it, in metres.
    pub fn metres(&self, texture: u32, x: usize, y: usize) -> f32 {
        let (size, texels) = &self.texels[&texture];
        ground_relief::f32_from_f16_bits(texels[y * size + x])
    }
}

impl GroundReliefTextures for FakeReliefTextures {
    type Texture = u32;

    fn heights(&mut self, size: usize, halves: &[u16]) -> Option<u32> {
        self.next_id += 1;
        // A copy, as an upload is: the store's halves change apart from it until a weld is written.
        self.texels.insert(self.next_id, (size, halves.to_vec()));
        self.made.push(self.next_id);
        Some(self.next_id)
    }

    fn write_heights(&mut self, texture: &u32, x: usize, y: usize, width: usize, height: usize, values: &[u16]) {
        self.writes += 1;
        let (size, texels) = self.texels.get_mut(texture).expect("a heights texture");
        for row in 0..height {
            texels[(y + row) * *size + x..(y + row) * *size + x + width].copy_from_slice(&values[row * width..(row + 1) * width]);
        }
    }

    fn occlusion(&mut self, resolution: usize, bytes: &[u8]) -> Option<u32> {
        assert_eq!(bytes.len(), resolution * resolution);
        self.occlusions += 1;
        self.next_id += 1;
        Some(self.next_id)
    }

    fn release(&mut self, texture: u32) {
        self.released.push(texture);
    }
}

/// What the fake source answers for a tile: heights in metres row by row from the north edge, no such tile, or a failure.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FakeAnswer {
    Metres(Vec<f32>),
    Missing,
    Fail,
}

/// A tile of one height, `size` texels a side.
pub(crate) fn flat_answer(metres: f32, size: usize) -> FakeAnswer {
    FakeAnswer::Metres(vec![metres; size * size])
}

enum Pending {
    Load(T, GroundReliefOcclusionKey),
    Occlude(GroundReliefOcclusionJob),
}

/// A terrain source whose loads wait until the test answers them
/// (`answer_all`), by `answer`, which the test may change between answers.
/// Every tile asked for is recorded in order.
pub(crate) struct FakeTerrainSource {
    pub asked: Vec<T>,
    pub answer: Box<dyn Fn(T) -> FakeAnswer + Send>,
    pending: Vec<Pending>,
    ready: Vec<GroundReliefTerrainLanded>,
}

impl FakeTerrainSource {
    pub fn new(answer: impl Fn(T) -> FakeAnswer + Send + 'static) -> FakeTerrainSource {
        FakeTerrainSource { asked: Vec::new(), answer: Box::new(answer), pending: Vec::new(), ready: Vec::new() }
    }

    /// The loads and occlusions waiting for an answer.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// The occlusions waiting to be computed.
    pub fn pending_occlusions(&self) -> usize {
        self.pending.iter().filter(|pending| matches!(pending, Pending::Occlude(_))).count()
    }

    /// Answers every load and occlusion waiting now: the store takes them in at its next `take_landed`.
    pub fn answer_all(&mut self) {
        for pending in std::mem::take(&mut self.pending) {
            self.ready.push(match pending {
                Pending::Load(tile, key) => GroundReliefTerrainLanded::Load {
                    tile,
                    response: match (self.answer)(tile) {
                        FakeAnswer::Fail => Err(format!("unreachable {}/{}/{}", tile.z, tile.x, tile.y)),
                        FakeAnswer::Missing => Ok(GroundReliefTerrainResponse::Missing),
                        FakeAnswer::Metres(metres) => {
                            let size = (metres.len() as f64).sqrt().round() as usize;
                            let (min_metres, max_metres) = ground_relief::height_range(&metres);
                            let occlusion = key.computes().then(|| vec![0; key.byte_length()]);
                            Ok(GroundReliefTerrainResponse::Heights(GroundReliefHeights { size, halves: ground_relief::halves(&metres), min_metres, max_metres, occlusion_key: key, occlusion }))
                        }
                    },
                },
                Pending::Occlude(job) => GroundReliefTerrainLanded::Occlusion { tile: job.tile, terrain_id: job.terrain_id, key: job.key, generation: job.generation, bytes: job.key.computes().then(|| vec![0; job.key.byte_length()]) },
            });
        }
    }
}

impl GroundReliefTerrainSource for FakeTerrainSource {
    fn load(&mut self, tile: T, occlusion: GroundReliefOcclusionKey) {
        self.asked.push(tile);
        self.pending.push(Pending::Load(tile, occlusion));
    }

    fn occlude(&mut self, job: GroundReliefOcclusionJob) {
        self.pending.push(Pending::Occlude(job));
    }

    fn landed(&mut self, into: &mut Vec<GroundReliefTerrainLanded>) {
        into.append(&mut self.ready);
    }

    fn is_busy(&self) -> bool {
        !self.pending.is_empty() || !self.ready.is_empty()
    }
}

pub(crate) type TestStore = GroundReliefStore<FakeReliefTextures, FakeTerrainSource>;

/// The day's relief, on, with `change` made to it.
pub(crate) fn relief_settings(change: impl FnOnce(&mut GroundReliefSettings)) -> GroundReliefSettings {
    let mut settings = GroundReliefSettings { is_enabled: true, ..crate::settings::day().ground_relief };
    change(&mut settings);
    settings
}

/// A store over the fakes, its occlusion the day's style's.
pub(crate) fn test_store(settings: &GroundReliefSettings, answer: impl Fn(T) -> FakeAnswer + Send + 'static) -> TestStore {
    let key = GroundReliefOcclusionKey::of_style(&crate::settings::day().style.theme.terrain_occlusion);
    GroundReliefStore::new(settings, FakeTerrainSource::new(answer), FakeReliefTextures::default(), key)
}

/// Asks for the tiles and answers their loads, as frames do, until
/// `condition` holds or `rounds` frames went by: whether it held. The store
/// keeps what a frame asks for and no more, so a test's frames ask for every
/// tile it wants at once.
pub(crate) fn load_until(store: &mut TestStore, tiles: &[T], now: f64, condition: impl Fn(&TestStore) -> bool, rounds: usize) -> bool {
    for _ in 0..rounds {
        store.request_tiles(tiles, now);
        if condition(store) {
            return true;
        }
        store.source_mut().answer_all();
        store.take_landed(now);
    }
    store.request_tiles(tiles, now);
    condition(store)
}
