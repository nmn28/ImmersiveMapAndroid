// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The terrain tiles the frame stopped reading (the web's
//! `ground-relief-released-cache.ts`, the Swift `GroundReliefReleasedCache`).

use map_frame::planner::T;

use super::ground_relief_tile::GroundReliefTile;
use crate::relief::{TileMap, tile_key};

/// A tile kept, with what it cost when it was kept.
pub struct GroundReliefReleasedEntry<X> {
    pub tile: T,
    pub terrain: GroundReliefTile<X>,
    cost: usize,
}

/// The terrain tiles the frame stopped reading, kept for a frame that reads
/// them again (`GroundReliefStore::request_tiles`), up to `capacity_bytes`
/// (`GroundReliefSettings::released_cache_bytes`), the oldest released let
/// go first. A tile asked for again comes back from here without a load. A
/// tile let go is handed to `release`, which frees its textures.
pub struct GroundReliefReleasedCache<X> {
    pub capacity_bytes: usize,
    /// By `tile_key`, in the order they were released, oldest first.
    terrains: TileMap<GroundReliefReleasedEntry<X>>,
    byte_count: usize,
}

impl<X> GroundReliefReleasedCache<X> {
    pub fn new(capacity_bytes: usize) -> GroundReliefReleasedCache<X> {
        GroundReliefReleasedCache { capacity_bytes, terrains: TileMap::default(), byte_count: 0 }
    }

    pub fn count(&self) -> usize {
        self.terrains.len()
    }

    pub fn bytes(&self) -> usize {
        self.byte_count
    }

    /// The tiles kept, for what is computed again over every tile in (the occlusion under a new key).
    pub fn all(&self) -> impl Iterator<Item = &GroundReliefReleasedEntry<X>> {
        self.terrains.values()
    }

    /// The tiles kept, to change in place.
    pub fn all_mut(&mut self) -> impl Iterator<Item = &mut GroundReliefTile<X>> {
        self.terrains.values_mut().map(|entry| &mut entry.terrain)
    }

    /// A tile kept, by its `tile_key`, to change in place (a weld, an occlusion computed again).
    pub fn get_mut(&mut self, key: u64) -> Option<&mut GroundReliefTile<X>> {
        self.terrains.get_mut(key).map(|entry| &mut entry.terrain)
    }

    /// Keeps a tile the frame stopped reading, the oldest kept let go past
    /// the capacity. A tile that alone costs more than the capacity is not kept.
    pub fn keep(&mut self, tile: T, terrain: GroundReliefTile<X>, release: &mut impl FnMut(GroundReliefTile<X>)) {
        let cost = terrain.cost_in_bytes();
        if self.capacity_bytes == 0 || cost > self.capacity_bytes {
            release(terrain);
            return;
        }
        let key = tile_key(tile);
        if let Some(existing) = self.terrains.remove(key) {
            self.byte_count -= existing.cost;
            release(existing.terrain);
        }
        self.byte_count += cost;
        self.terrains.insert(key, GroundReliefReleasedEntry { tile, terrain, cost });
        while self.byte_count > self.capacity_bytes {
            let Some((oldest, _)) = self.terrains.first() else { break };
            let entry = self.terrains.remove(oldest).expect("the first is in");
            self.byte_count -= entry.cost;
            release(entry.terrain);
        }
    }

    /// A tile out of the cache, if it is there.
    pub fn take(&mut self, tile: T) -> Option<GroundReliefTile<X>> {
        let entry = self.terrains.remove(tile_key(tile))?;
        self.byte_count -= entry.cost;
        Some(entry.terrain)
    }

    pub fn remove_all(&mut self, release: &mut impl FnMut(GroundReliefTile<X>)) {
        for entry in self.terrains.drain() {
            release(entry.terrain);
        }
        self.byte_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::relief::store::ClosedRange;

    fn terrain(texture: u32) -> GroundReliefTile<u32> {
        GroundReliefTile::new(texture, 4, Arc::new(vec![0; 16]), ClosedRange::new(0.0, 0.0))
    }

    #[test]
    fn the_oldest_released_goes_first_past_the_capacity() {
        let cost = terrain(0).cost_in_bytes();
        let mut released = Vec::new();
        let mut release = |terrain: GroundReliefTile<u32>| released.push(*terrain.texture());
        let mut cache = GroundReliefReleasedCache::new(cost * 2);
        let tile = |x| T { z: 8, x, y: 0 };
        cache.keep(tile(1), terrain(1), &mut release);
        cache.keep(tile(2), terrain(2), &mut release);
        assert_eq!((cache.count(), cache.bytes()), (2, cost * 2));
        cache.keep(tile(3), terrain(3), &mut release);
        assert_eq!(cache.count(), 2);
        cache.keep(tile(2), terrain(4), &mut release);
        assert_eq!(cache.take(tile(1)).map(|terrain| *terrain.texture()), None, "the first released was let go");
        assert_eq!(cache.take(tile(2)).map(|terrain| *terrain.texture()), Some(4), "kept again, the newer one");
        assert_eq!((cache.count(), cache.bytes()), (1, cost));
        cache.remove_all(&mut release);
        assert_eq!((cache.count(), cache.bytes()), (0, 0));
        let mut none = GroundReliefReleasedCache::new(0);
        none.keep(tile(5), terrain(5), &mut release);
        assert_eq!(none.count(), 0, "no capacity keeps nothing");
        let mut small = GroundReliefReleasedCache::new(cost - 1);
        small.keep(tile(6), terrain(6), &mut release);
        assert_eq!(small.count(), 0, "a tile that alone costs more is not kept");
        assert_eq!(released, [1, 2, 3, 5, 6]);
    }
}
