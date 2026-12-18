// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Which terrain tiles the ground reads this frame (the web's
//! `ground-relief-terrain-zooms.ts`, the Swift `GroundReliefTerrainZooms`).

use map_frame::planner::T;
use map_visibility::rules::FlatRingBand;

use crate::relief::tile_parent_at;

/// Which terrain tiles the ground reads this frame: the zoom each band of
/// the frame's ring rules reads its terrain at (`FlatRingRule::terrain_zoom_drop`,
/// resolved into `FlatRingBand::terrain_zoom`), and the map the camera flies
/// over (`GroundReliefSettings::camera_terrain_zoom`). Made by the store from
/// the frame's bands and asked by every draw that reads the terrain and by
/// the frame's demand, so what is drawn and what is loaded agree.
///
/// The terrain is the ring's, not the tile's: whatever stands in a ring's
/// slot, the tile itself or a stand-in while it loads, is raised by the same
/// terrain, so a tile landing changes the fills and never the ground's
/// shape. A terrain tile finer than the ground tile cannot raise it, so a
/// coarser tile reads the terrain of its own address instead.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GroundReliefTerrainZooms {
    /// The zoom of the camera's map.
    pub camera_zoom: i32,
    /// The finest zoom the ground's vertices rise by (`GroundReliefSettings::displacement_maximum_zoom`).
    pub displacement_maximum_zoom: i32,
    /// The terrain zoom by target zoom, the frame's bands' in their order:
    /// where two bands share a zoom, the nearer one's. A few entries, so a
    /// walk is quicker than a map and set again without allocating.
    terrain_zoom_by_target_zoom: Vec<(i32, i32)>,
}

impl GroundReliefTerrainZooms {
    pub fn new(camera_zoom: i32, displacement_maximum_zoom: i32, bands: &[FlatRingBand]) -> GroundReliefTerrainZooms {
        let mut zooms = GroundReliefTerrainZooms { camera_zoom: camera_zoom.max(0), displacement_maximum_zoom: displacement_maximum_zoom.max(0), terrain_zoom_by_target_zoom: Vec::new() };
        zooms.set_bands(bands);
        zooms
    }

    /// The frame's bands in place of the last frame's.
    pub fn set_bands(&mut self, bands: &[FlatRingBand]) {
        self.terrain_zoom_by_target_zoom.clear();
        for band in bands {
            if !self.terrain_zoom_by_target_zoom.iter().any(|&(zoom, _)| zoom == band.zoom) {
                self.terrain_zoom_by_target_zoom.push((band.zoom, band.terrain_zoom.max(0)));
            }
        }
    }

    /// Whether the bands would change nothing: the frame's are the last frame's.
    pub fn has_bands(&self, bands: &[FlatRingBand]) -> bool {
        let mut count = 0;
        for band in bands {
            if self.terrain_zoom_by_target_zoom.iter().take(count).any(|&(zoom, _)| zoom == band.zoom) {
                continue;
            }
            if self.terrain_zoom_by_target_zoom.get(count) != Some(&(band.zoom, band.terrain_zoom.max(0))) {
                return false;
            }
            count += 1;
        }
        count == self.terrain_zoom_by_target_zoom.len()
    }

    /// The zoom a ring of `target_zoom` reads its terrain at: its band's, or its own for a zoom the frame has no band for.
    pub fn terrain_zoom(&self, target_zoom: i32) -> i32 {
        self.terrain_zoom_by_target_zoom.iter().find(|&&(zoom, _)| zoom == target_zoom).map_or(target_zoom.max(0), |&(_, terrain)| terrain)
    }

    /// The terrain tile a ground tile in a ring of `target_zoom` shades its
    /// slopes by: the ring's terrain over the tile, or the tile's own address when that is coarser.
    pub fn terrain_tile(&self, tile: T, target_zoom: i32) -> T {
        tile_parent_at(tile, self.terrain_zoom(target_zoom).min(tile.z).max(0)).unwrap_or(tile)
    }

    /// The zoom a ring of `target_zoom` displaces its ground by: the ring's terrain zoom, no finer than `displacement_maximum_zoom`.
    pub fn displacement_zoom(&self, target_zoom: i32) -> i32 {
        self.terrain_zoom(target_zoom).min(self.displacement_maximum_zoom)
    }

    /// The terrain tile a ground tile in a ring of `target_zoom` displaces its grid by.
    pub fn displacement_tile(&self, tile: T, target_zoom: i32) -> T {
        tile_parent_at(tile, self.displacement_zoom(target_zoom).min(tile.z).max(0)).unwrap_or(tile)
    }

    /// The bands as the panel's status line reads them: target zoom to terrain zoom, nearest first.
    pub fn status_text(&self) -> String {
        let mut bands = self.terrain_zoom_by_target_zoom.clone();
        bands.sort_by_key(|band| std::cmp::Reverse(band.0));
        bands.iter().map(|(zoom, terrain)| format!("z{zoom}→z{terrain}")).collect::<Vec<_>>().join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_visibility::rules::{FlatRingRule, default_rules, normalized};

    fn band(zoom: i32, distance: f64, tile_count: usize, terrain_zoom: i32) -> FlatRingBand {
        FlatRingBand { zoom, distance, tile_count, terrain_zoom }
    }

    #[test]
    fn the_default_rules_read_the_near_rings_own_terrain() {
        let rules = default_rules();
        assert_eq!(rules.iter().map(|rule| rule.terrain_zoom_drop).collect::<Vec<_>>(), [0, 2, 1, 3]);
        assert_eq!(rules.iter().map(|rule| rule.zoom_drop + rule.terrain_zoom_drop).collect::<Vec<_>>(), [0, 3, 3, 7], "under the near tiles' zoom");
        let wild = [FlatRingRule { terrain_zoom_drop: 99, ..FlatRingRule::new(0, 1.0) }, FlatRingRule { terrain_zoom_drop: -4, ..FlatRingRule::new(1, 2.0) }];
        assert_eq!(normalized(&wild).iter().map(|rule| rule.terrain_zoom_drop).collect::<Vec<_>>(), [8, 0]);
        assert_eq!(FlatRingRule::new(2, 3.0).terrain_zoom_drop, 0, "own terrain unless said otherwise");
    }

    #[test]
    fn each_ring_reads_the_terrain_its_band_gives_it() {
        let bands = [band(13, 1.0, 9, 13), band(12, 2.0, 7, 10), band(12, 3.0, 7, 8), band(9, 9.0, 20, 6)];
        let zooms = GroundReliefTerrainZooms::new(10, 10, &bands);
        assert_eq!(zooms.camera_zoom, 10);
        let range = [9, 10, 11, 12, 13, 14];
        assert_eq!(range.map(|zoom| zooms.terrain_zoom(zoom)), [6, 10, 11, 10, 13, 14]);
        assert_eq!(range.map(|zoom| zooms.displacement_zoom(zoom)), [6, 10, 10, 10, 10, 10], "the grid rises by terrain no finer than zoom 10");
        let near = T { z: 13, x: 4823, y: 6160 };
        assert_eq!(zooms.displacement_tile(near, 13), tile_parent_at(near, 10).unwrap());
        assert_eq!(zooms.terrain_tile(near, 13), near, "shaded by its own");
        assert_eq!(GroundReliefTerrainZooms::new(10, 13, &bands).displacement_tile(near, 13), near, "raised, the grid rises by its own");
        assert_eq!(zooms.status_text(), "z13→z13 z12→z10 z9→z6");
        let deep = T { z: 15, x: 9647, y: 12321 };
        assert_eq!(zooms.terrain_tile(deep, 12), tile_parent_at(deep, 10).unwrap());
        assert_eq!(zooms.terrain_tile(deep, 13), tile_parent_at(deep, 13).unwrap());
        let coarse = T { z: 7, x: 37, y: 48 };
        assert_eq!(zooms.terrain_tile(coarse, 13), coarse, "a stand-in coarser than the ring's terrain reads its own address");
        assert_eq!(GroundReliefTerrainZooms::new(12, 10, &[]).terrain_zoom(15), 15, "no bands: a ground outside a frame reads each tile's own terrain");
    }

    #[test]
    fn two_zooms_of_terrain_are_equal_by_their_values() {
        let bands = [band(13, 1.0, 9, 13)];
        assert_eq!(GroundReliefTerrainZooms::new(10, 10, &bands), GroundReliefTerrainZooms::new(10, 10, &bands));
        assert_ne!(GroundReliefTerrainZooms::new(10, 10, &bands), GroundReliefTerrainZooms::new(10, 10, &[band(13, 1.0, 9, 12)]));
        assert_ne!(GroundReliefTerrainZooms::new(10, 10, &bands), GroundReliefTerrainZooms::new(11, 10, &bands));
        let mut zooms = GroundReliefTerrainZooms::new(10, 10, &bands);
        assert!(zooms.has_bands(&bands) && !zooms.has_bands(&[]) && !zooms.has_bands(&[band(13, 1.0, 9, 12)]));
        let shared = [band(12, 2.0, 7, 10), band(12, 3.0, 7, 8)];
        zooms.set_bands(&shared);
        assert!(zooms.has_bands(&shared), "the farther band of a zoom changes nothing");
    }
}
