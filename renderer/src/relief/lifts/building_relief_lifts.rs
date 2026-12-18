// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The buildings' lifts over the ground relief (the web's
//! `building-relief-lifts.ts`, the Swift `BuildingReliefLifts`): for each
//! drawn tile with buildings, the terrain's height under each building's
//! anchor, in the terrain's metres, which the extruded vertex stage reads
//! by the building's ordinal (tile-extruded.wgsl, `kExtrudedRelief`). A
//! building on a slope stands level at the height of its anchor. Metres,
//! not world units, which change with the zoom, and not as drawn, which
//! changes with the relief's rise: the drawer binds the units a metre rises
//! by this frame beside them.
//!
//! A tile's lifts are made once, when its terrain arrives or changes (a
//! weld, `GroundReliefTile::revision`), and kept while the tile draws with
//! the same terrain. Each is kept with what the GPU reads of it (`G`). A
//! tile is named by its key and the place it landed in, so a tile that
//! lands again in another style is not handed the old lifts.

use std::collections::HashMap;
use std::hash::Hash;

use super::GroundRelief;

/// One tile's lifts: the terrain's metres under each building's anchor, the
/// terrain they were read from, and what the GPU reads of them.
pub struct BuildingLifts<G> {
    pub metres: Vec<f32>,
    /// The lowest and the highest of them.
    pub range: [f32; 2],
    terrain_id: u64,
    revision: u64,
    pub gpu: G,
    used: bool,
}

/// The lifts of the tiles a frame draws on the relief, kept from frame to frame.
pub struct BuildingReliefLifts<K, G> {
    by_tile: HashMap<K, BuildingLifts<G>>,
}

impl<K, G> Default for BuildingReliefLifts<K, G> {
    fn default() -> Self {
        BuildingReliefLifts { by_tile: HashMap::new() }
    }
}

impl<K: Hash + Eq + Copy, G> BuildingReliefLifts<K, G> {
    /// Starts a frame: a tile the frame does not ask for is let go at `finish`.
    pub fn begin(&mut self) {
        for lifts in self.by_tile.values_mut() {
            lifts.used = false;
        }
    }

    /// The lifts of `tile`'s buildings, whose anchors are `anchors` (render
    /// units, y up), over `ground`, the terrain its ground rises by: kept
    /// while the terrain is the same, made again by `make` when it is not.
    /// `None` for a tile with no buildings, or whose lifts `make` could not
    /// put where the GPU reads them.
    pub fn lifts<X>(&mut self, tile: K, anchors: &[[f32; 2]], ground: &GroundRelief<'_, X>, make: impl FnOnce(&[f32]) -> Option<G>) -> Option<&BuildingLifts<G>> {
        if anchors.is_empty() {
            return None;
        }
        let (terrain_id, revision) = (ground.terrain.id(), ground.terrain.revision());
        let kept = self.by_tile.get(&tile).is_some_and(|lifts| lifts.terrain_id == terrain_id && lifts.revision == revision && lifts.metres.len() == anchors.len());
        if !kept {
            // The anchor is render space (y up), the terrain's v grows from the north edge.
            let metres: Vec<f32> = anchors.iter().map(|&[x, y]| ground.metres_at_tile_uv(f64::from(x) / 4096.0, f64::from(4096.0 - y) / 4096.0) as f32).collect();
            let Some(gpu) = make(&metres) else {
                self.by_tile.remove(&tile);
                return None;
            };
            let range = metres.iter().fold([f32::INFINITY, f32::NEG_INFINITY], |[low, high], &value| [low.min(value), high.max(value)]);
            self.by_tile.insert(tile, BuildingLifts { metres, range, terrain_id, revision, gpu, used: false });
        }
        let lifts = self.by_tile.get_mut(&tile)?;
        lifts.used = true;
        Some(lifts)
    }

    /// A tile's lifts as kept this frame.
    pub fn get(&self, tile: &K) -> Option<&BuildingLifts<G>> {
        self.by_tile.get(tile)
    }

    /// Ends a frame: the lifts of the tiles it did not draw are let go.
    pub fn finish(&mut self) {
        self.by_tile.retain(|_, lifts| lifts.used);
    }

    /// Lets go of every tile's lifts.
    pub fn evict(&mut self) {
        self.by_tile.clear();
    }

    pub fn len(&self) -> usize {
        self.by_tile.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_tile.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::relief::lifts::GroundReliefPlacement;
    use crate::relief::store::{ClosedRange, GroundReliefTile};

    /// A terrain of 2 by 2 heights: 0 and 100 m along the north row, 200 and 300 m along the south one.
    fn terrain() -> GroundReliefTile<u32> {
        let metres = [0.0f32, 100.0, 200.0, 300.0];
        GroundReliefTile::new(1, 2, Arc::new(ground_relief::halves(&metres)), ClosedRange::new(0.0, 300.0))
    }

    fn whole(terrain: &GroundReliefTile<u32>) -> GroundRelief<'_, u32> {
        GroundRelief::new(terrain, GroundReliefPlacement { origin_x: 0.0, origin_y: 0.0, scale: 1.0 }, 1.0, None)
    }

    #[test]
    fn a_building_stands_at_the_terrains_height_under_its_anchor() {
        let terrain = terrain();
        let mut lifts: BuildingReliefLifts<u32, ()> = BuildingReliefLifts::default();
        // The north-west corner (y up: 4096 is the north edge) and the south-east one.
        let made = lifts.lifts(1, &[[0.0, 4096.0], [4096.0, 0.0]], &whole(&terrain), |_| Some(())).expect("lifts");
        assert_eq!(made.metres.len(), 2);
        assert!((made.metres[0] - 0.0).abs() < 1.0 && (made.metres[1] - 300.0).abs() < 1.0, "{:?}", made.metres);
    }

    #[test]
    fn the_lifts_are_made_once_a_terrain_and_let_go_when_not_drawn() {
        let terrain = terrain();
        let mut lifts: BuildingReliefLifts<u32, u32> = BuildingReliefLifts::default();
        let mut made = 0;
        for _ in 0..3 {
            lifts.begin();
            lifts.lifts(1, &[[2048.0, 2048.0]], &whole(&terrain), |_| {
                made += 1;
                Some(made)
            });
            lifts.finish();
        }
        assert_eq!(made, 1, "kept while the terrain is the same");
        assert!(lifts.lifts(2, &[], &whole(&terrain), |_| Some(0)).is_none(), "no buildings, no lifts");
        lifts.begin();
        lifts.finish();
        assert!(lifts.is_empty(), "a frame without the tile lets it go");
    }
}
