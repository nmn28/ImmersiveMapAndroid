// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The terrain a frame needs, nearest first (the web's
//! `ground-relief-demand.ts`, the Swift `GroundReliefDemand`).

use map_frame::planner::{Placement, Rules, Slot, T};

use super::GroundReliefTerrainZooms;
use crate::relief::{KeyMap, KeySet, tile_key, tile_parent_at};

/// What a frame's demand is made of.
pub struct GroundReliefDemandInput<'a> {
    /// The frame's targets, as the planner takes them.
    pub targets: &'a [(Slot, Rules)],
    /// What the frame shows, in already: the terrain they rise by is kept.
    pub shown: &'a [Placement],
    /// What the planner wanted and found out.
    pub also: &'a [T],
    /// The point the camera looks at, in normalized world mercator.
    pub center_world_mercator: [f64; 2],
    pub zooms: &'a GroundReliefTerrainZooms,
    /// The zoom past which a target stands for its ancestor, `i32::MAX` for none.
    pub maximum_target_zoom: i32,
}

/// The terrain a frame needs, nearest first: what the frame asks the store
/// for once, as it asks for its map tiles, and what the store keeps. First
/// the camera's map around the point it looks at
/// (`GroundReliefTerrainZooms::camera_zoom`), which the camera's terrain
/// follow reads. Then the terrain of every target, by its distance from
/// that point: the ring's terrain over the target's tile and the one it
/// displaces by, demanded with the tile so they load side by side. Then the
/// terrain the placements shown rise by, in already, kept for as long as
/// they stand. Last, the terrain the planner wanted and found out (`also`).
/// Nothing else.
///
/// A frame past the relief's zooms, collapsed into the plane, asks for the
/// terrain the relief would read when it rises back, no finer: its targets
/// stand for their ancestors at `maximum_target_zoom`, the tile zoom of the
/// collapse.
///
/// Its sets and lists are kept from frame to frame, so a frame asks without allocating.
#[derive(Default)]
pub struct GroundReliefDemand {
    seen: KeySet,
    /// The terrain of the targets by key: its index in `by_distance`.
    distance_index: KeyMap<usize>,
    /// The terrain of the targets: the tile, its nearest target's distance, and the order it was first named in.
    by_distance: Vec<(T, f64, usize)>,
    capped: KeySet,
}

impl GroundReliefDemand {
    /// The frame's terrain, nearest first, into `result`, which is emptied
    /// first. `terrain_source` names the terrain and the displacement tile a
    /// target's tile rises by in a ring of its zoom (the store's
    /// `terrain_source` and `displacement_source`).
    pub fn tiles(&mut self, input: &GroundReliefDemandInput<'_>, terrain_source: impl Fn(T, i32) -> (T, T), result: &mut Vec<T>) {
        result.clear();
        self.seen.clear();
        let seen = &mut self.seen;
        let mut want = |tile: T| {
            if seen.insert(tile_key(tile)) {
                result.push(tile);
            }
        };

        // The camera's map: the tile under the point looked at, then the
        // eight around it, which the eye's ground falls in at a tilt.
        Self::ring(input.center_world_mercator, input.zooms.camera_zoom, &mut want);

        // The targets' terrain, by the target's distance from the point looked at.
        self.distance_index.clear();
        self.by_distance.clear();
        self.capped.clear();
        let center = input.center_world_mercator;
        for &(deep, _) in input.targets {
            let mut target = deep;
            if deep.tile.z > input.maximum_target_zoom
                && let Some(ancestor) = tile_parent_at(deep.tile, input.maximum_target_zoom.max(0))
            {
                target = Slot { tile: ancestor, wrap: deep.wrap };
            }
            let target_key = tile_key(target.tile) ^ (target.wrap as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
            if !self.capped.insert(target_key) {
                continue;
            }
            let (terrain, displacement) = terrain_source(target.tile, target.tile.z);
            let count = (1u64 << target.tile.z.clamp(0, 62)) as f64;
            let middle_x = (target.tile.x as f64 + 0.5) / count + target.wrap as f64;
            let middle_y = (target.tile.y as f64 + 0.5) / count;
            let distance = (middle_x - center[0]).hypot(middle_y - center[1]);
            for source in [displacement, terrain] {
                let key = tile_key(source);
                match self.distance_index.get(&key) {
                    Some(&at) => {
                        let known = &mut self.by_distance[at].1;
                        *known = known.min(distance);
                    }
                    None => {
                        self.distance_index.insert(key, self.by_distance.len());
                        let order = self.by_distance.len();
                        self.by_distance.push((source, distance, order));
                    }
                }
            }
        }
        self.by_distance.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)));
        for &(tile, _, _) in &self.by_distance {
            want(tile);
        }

        // What the placements shown rise by: in, and kept.
        for placement in input.shown {
            if let Some(displacement) = placement.displacement {
                want(displacement);
            }
            if let Some(terrain) = placement.terrain {
                want(terrain);
            }
        }
        // What the planner wanted and found out.
        for &tile in input.also {
            want(tile);
        }
    }

    /// The three by three tiles of `zoom` around a point (normalized world
    /// mercator), each handed to `tile`: the point's own first, then the
    /// four across its edges, then the four across its corners. Fewer at the
    /// poles' rows and at the coarsest zooms, where the tiles wrap onto each other.
    pub fn ring(point: [f64; 2], zoom: i32, mut tile: impl FnMut(T)) {
        let z = zoom.clamp(0, 30);
        let count = 1i64 << z;
        let column = ((wrapped(point[0]) * count as f64).floor() as i64).min(count - 1);
        let row = ((point[1].clamp(0.0, 1.0) * count as f64).floor() as i64).min(count - 1);
        const OFFSETS: [(i64, i64); 9] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
        let mut taken = [(-1i64, -1i64); 9];
        for (index, (dx, dy)) in OFFSETS.into_iter().enumerate() {
            let y = row + dy;
            if y < 0 || y >= count {
                continue;
            }
            let x = (column + dx).rem_euclid(count);
            if taken[..index].contains(&(x, y)) {
                continue;
            }
            taken[index] = (x, y);
            tile(T { z, x: x as i32, y: y as i32 });
        }
    }
}

/// The fraction of a world x, in 0 to 1.
pub(crate) fn wrapped(x: f64) -> f64 {
    let fraction = x - x.floor();
    if fraction < 0.0 { fraction + 1.0 } else { fraction }
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_visibility::rules::FlatRingBand;

    const ALL: Rules = Rules { lines: true, labels: true, raster: -1 };
    /// A point in the north-east quarter of its zoom 10 tile.
    const POINT: [f64; 2] = [(300.0 + 0.8) / 1024.0, (400.0 + 0.3) / 1024.0];

    fn visible(tile: T) -> (Slot, Rules) {
        (Slot { tile, wrap: 0 }, ALL)
    }

    fn band(zoom: i32, distance: f64, tile_count: usize, terrain_zoom: i32) -> FlatRingBand {
        FlatRingBand { zoom, distance, tile_count, terrain_zoom }
    }

    fn keys(tiles: &[T]) -> Vec<u64> {
        tiles.iter().map(|&tile| tile_key(tile)).collect()
    }

    fn demand(input: &GroundReliefDemandInput<'_>, terrain_source: impl Fn(T, i32) -> (T, T)) -> Vec<T> {
        let mut result = Vec::new();
        GroundReliefDemand::default().tiles(input, terrain_source, &mut result);
        result
    }

    fn ring(point: [f64; 2], zoom: i32) -> Vec<T> {
        let mut tiles = Vec::new();
        GroundReliefDemand::ring(point, zoom, |tile| tiles.push(tile));
        tiles
    }

    #[test]
    fn the_demand_is_capped_at_the_collapse_zoom_and_asks_what_the_planner_wanted() {
        let zooms = GroundReliefTerrainZooms::new(10, 10, &[band(17, 1.0, 9, 17)]);
        let streets: Vec<_> = (0..4).map(|index| visible(T { z: 17, x: 38500 + index % 2, y: 51240 + index / 2 })).collect();
        let wanted = T { z: 13, x: 2406, y: 3202 };
        let tiles = demand(&GroundReliefDemandInput { targets: &streets, shown: &[], also: &[wanted], center_world_mercator: POINT, zooms: &zooms, maximum_target_zoom: 13 }, |tile, _| (tile, tile));
        assert!(!tiles.iter().any(|tile| tile.z == 17), "no street tile's own terrain");
        let mut at13 = keys(&tiles.iter().copied().filter(|tile| tile.z == 13).collect::<Vec<_>>());
        at13.sort_unstable();
        let mut expected = keys(&[tile_parent_at(streets[0].0.tile, 13).unwrap(), wanted]);
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(at13, expected, "the four street tiles' one zoom 13 ancestor, and what the planner wanted");
        assert_eq!(tiles.last(), Some(&wanted), "what the planner wanted, last");
    }

    #[test]
    fn what_the_planner_wanted_comes_after_everything_the_frame_reads() {
        let zooms = GroundReliefTerrainZooms::new(10, 10, &[]);
        let near = visible(T { z: 13, x: 2406, y: 3202 });
        let wanted = T { z: 4, x: 1, y: 1 };
        let tiles = demand(&GroundReliefDemandInput { targets: &[near], shown: &[], also: &[wanted], center_world_mercator: POINT, zooms: &zooms, maximum_target_zoom: i32::MAX }, |tile, _| (tile, tile));
        assert_eq!(tiles.len(), 9 + 1 + 1);
        assert_eq!(tiles.last(), Some(&wanted));
    }

    #[test]
    fn the_demand_asks_for_the_cameras_map_then_the_targets_then_the_shown() {
        let zooms = GroundReliefTerrainZooms::new(10, 10, &[band(13, 1.0, 9, 13), band(12, 3.0, 9, 10)]);
        let near = visible(T { z: 13, x: 2406, y: 3202 });
        let far = visible(T { z: 12, x: 1300, y: 1700 });
        let shown_terrain = T { z: 13, x: 2405, y: 3202 };
        let slot = Slot { tile: shown_terrain, wrap: 0 };
        let shown = Placement { source: shown_terrain, place_in: slot, slot, rules: ALL, terrain: Some(shown_terrain), displacement: None };
        let tiles = demand(&GroundReliefDemandInput { targets: &[far, near], shown: &[shown], also: &[], center_world_mercator: POINT, zooms: &zooms, maximum_target_zoom: i32::MAX }, |tile, target_zoom| (zooms.terrain_tile(tile, target_zoom), zooms.displacement_tile(tile, target_zoom)));
        assert_eq!(tiles.len(), 9 + 2 + 1);
        assert_eq!(tiles[0], T { z: 10, x: 300, y: 400 }, "the tile under the point first");
        assert!(tiles[..9].iter().all(|tile| tile.z == 10));
        assert_eq!(tiles[9], near.0.tile, "the near target's own terrain before the far target's, its zoom 10 map the camera's");
        assert_eq!(tiles[10], tile_parent_at(far.0.tile, 10).unwrap(), "the far target's ring reads zoom 10");
        assert_eq!(tiles[11], shown_terrain, "what the placement shown rises by, last");
        assert_eq!(ring([0.5, 0.5], 0), [T { z: 0, x: 0, y: 0 }]);
    }

    #[test]
    fn the_cameras_ring_is_the_points_tile_then_across_its_edges_then_its_corners_wrapped_and_clipped_at_the_poles() {
        let tiles = ring([0.001, 0.001], 2);
        let tile = |x, y| T { z: 2, x, y };
        assert_eq!(tiles, [tile(0, 0), tile(3, 0), tile(1, 0), tile(0, 1), tile(3, 1), tile(1, 1)]);
        assert_eq!(ring([0.5, 0.5], 1).len(), 4, "four tiles at zoom 1, each once");
    }

    #[test]
    fn a_frame_asks_again_without_allocating() {
        let zooms = GroundReliefTerrainZooms::new(10, 10, &[]);
        let targets: Vec<_> = (0..20).map(|index| visible(T { z: 13, x: 2400 + index, y: 3202 })).collect();
        let input = GroundReliefDemandInput { targets: &targets, shown: &[], also: &[], center_world_mercator: POINT, zooms: &zooms, maximum_target_zoom: i32::MAX };
        let (mut demand, mut result) = (GroundReliefDemand::default(), Vec::new());
        demand.tiles(&input, |tile, _| (tile, tile), &mut result);
        let (capacity, pointer) = (result.capacity(), result.as_ptr());
        let first = result.clone();
        demand.tiles(&input, |tile, _| (tile, tile), &mut result);
        assert_eq!((result.capacity(), result.as_ptr()), (capacity, pointer));
        assert_eq!(result, first);
    }
}
