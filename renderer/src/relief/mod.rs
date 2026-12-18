// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief: the flat map's ground raised by terrain tiles, laid
//! out as the web's `tile/relief/` is, with its names in snake case. The
//! terrain tiles, their loads and their memory are the `store`'s, what a
//! frame asks the store for is the `demand`'s, and the settings they are
//! made by are in `settings`. The relief as one frame draws it is the
//! `frame`'s, what rises with the ground the `lifts`', and
//! `ground_relief_runtime` drives them in the frame's order. The store reaches the GPU through
//! `store::GroundReliefTextures` alone, and the terrain through
//! `store::GroundReliefTerrainSource`, which the map's tile workers serve
//! (`store::GroundReliefURLTerrainSource`).

pub mod demand;
pub mod frame;
pub mod ground_relief_runtime;
pub mod lifts;
pub mod settings;
pub mod store;
#[cfg(test)]
mod testing;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use map_frame::planner::T;

/// A tile's address packed into one integer, what the relief's maps and
/// sets key a tile by: the zoom, then the column and the row in 29 bits each.
pub fn tile_key(tile: T) -> u64 {
    ((tile.z as u64) << 58) | ((tile.x as u64 & 0x1FFF_FFFF) << 29) | (tile.y as u64 & 0x1FFF_FFFF)
}

/// The tile's ancestor at `zoom`, itself at its own zoom, `None` for a zoom finer than the tile's or below zero.
pub fn tile_parent_at(tile: T, zoom: i32) -> Option<T> {
    if tile.z < zoom || zoom < 0 {
        return None;
    }
    let d = tile.z - zoom;
    Some(T { z: zoom, x: tile.x >> d, y: tile.y >> d })
}

/// Hashes a packed tile key with one multiply.
#[derive(Default)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(*byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u64(&mut self, value: u64) {
        let mixed = (self.0 ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = mixed ^ (mixed >> 32);
    }
}

pub type KeyMap<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;
pub type KeySet = std::collections::HashSet<u64, BuildHasherDefault<KeyHasher>>;

/// Values by tile key that keep the order they were put in, as the web's
/// `Map` does: the store's terrain tiles, which leave for the released
/// cache oldest first.
pub struct TileMap<V> {
    entries: Vec<(u64, V)>,
    index: KeyMap<usize>,
}

impl<V> Default for TileMap<V> {
    fn default() -> Self {
        TileMap { entries: Vec::new(), index: KeyMap::default() }
    }
}

impl<V> TileMap<V> {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, key: u64) -> bool {
        self.index.contains_key(&key)
    }

    pub fn get(&self, key: u64) -> Option<&V> {
        self.index.get(&key).map(|&at| &self.entries[at].1)
    }

    pub fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        self.index.get(&key).map(|&at| &mut self.entries[at].1)
    }

    /// Puts a value last, or in the place of the one the key had. Returns the value it replaced.
    pub fn insert(&mut self, key: u64, value: V) -> Option<V> {
        if let Some(&at) = self.index.get(&key) {
            return Some(std::mem::replace(&mut self.entries[at].1, value));
        }
        self.index.insert(key, self.entries.len());
        self.entries.push((key, value));
        None
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|entry| &entry.1)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.entries.iter_mut().map(|entry| &mut entry.1)
    }

    /// Takes out every value whose key `keeps` refuses, oldest first, handing each to `taken`. Returns whether any went.
    pub fn remove_unless(&mut self, keeps: impl Fn(u64) -> bool, mut taken: impl FnMut(V)) -> bool {
        if self.entries.iter().all(|entry| keeps(entry.0)) {
            return false;
        }
        for (_, value) in self.entries.extract_if(.., |entry| !keeps(entry.0)) {
            taken(value);
        }
        self.index.clear();
        for (at, entry) in self.entries.iter().enumerate() {
            self.index.insert(entry.0, at);
        }
        true
    }

    /// Takes out the value of a key, the others keeping their order.
    pub fn remove(&mut self, key: u64) -> Option<V> {
        let at = self.index.remove(&key)?;
        let (_, value) = self.entries.remove(at);
        for entry in &self.entries[at..] {
            *self.index.get_mut(&entry.0).expect("indexed") -= 1;
        }
        Some(value)
    }

    /// The oldest value, with its key.
    pub fn first(&self) -> Option<(u64, &V)> {
        self.entries.first().map(|entry| (entry.0, &entry.1))
    }

    /// Takes out every value, oldest first.
    pub fn drain(&mut self) -> impl Iterator<Item = V> + '_ {
        self.index.clear();
        self.entries.drain(..).map(|entry| entry.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_map_keeps_its_order_through_removals() {
        let mut map = TileMap::default();
        for key in [5u64, 3, 9, 1] {
            assert_eq!(map.insert(key, key * 10), None);
        }
        assert_eq!(map.insert(3, 31), Some(30));
        let mut gone = Vec::new();
        assert!(map.remove_unless(|key| key != 5 && key != 9, |value| gone.push(value)));
        assert_eq!(gone, [50, 90]);
        assert_eq!(map.values().copied().collect::<Vec<_>>(), [31, 10]);
        assert_eq!((map.get(1), map.get(5), map.len()), (Some(&10), None, 2));
        assert!(!map.remove_unless(|_| true, |_| panic!("nothing goes")));
        map.insert(7, 70);
        assert_eq!((map.remove(31), map.remove(3)), (None, Some(31)));
        assert_eq!((map.first(), map.get(7)), (Some((1, &10)), Some(&70)));
    }

    #[test]
    fn a_tile_has_its_ancestors_and_one_key() {
        let tile = T { z: 15, x: 9647, y: 12321 };
        assert_eq!(tile_parent_at(tile, 14), Some(T { z: 14, x: 4823, y: 6160 }));
        assert_eq!(tile_parent_at(tile, 15), Some(tile));
        assert_eq!((tile_parent_at(tile, 16), tile_parent_at(tile, -1)), (None, None));
        assert_ne!(tile_key(tile), tile_key(T { z: 15, x: 12321, y: 9647 }));
        assert_ne!(tile_key(T { z: 1, x: 0, y: 0 }), tile_key(T { z: 0, x: 0, y: 0 }));
    }
}
