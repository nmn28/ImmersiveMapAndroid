// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Which of the map's tiles draw their trees, and in which quarters. The
//! trees come in the map's tiles and follow the ground those draw, unlike
//! the buildings, which come in tiles of their own (`building_tiles`).

use std::collections::{HashMap, HashSet};

use map_frame::planner::{Slot, T};
use tile_parse::trees::COARSEST_ZOOM;

use super::buildings::{QUARTER_COUNT, QUARTERS_ALL};
use crate::versioned_tiles::tile_over;

/// The tile zoom the trees draw from: the zoom of the tiles a camera at
/// `trees_minimum_zoom` targets, within the tileset's zooms and never
/// coarser than the coarsest tiles with trees.
pub fn minimum_draw_zoom(trees_minimum_zoom: f64, deepest_zoom: i32) -> i32 {
    let wanted = if trees_minimum_zoom.is_finite() { trees_minimum_zoom.max(0.0).floor() as i32 } else { i32::MAX };
    COARSEST_ZOOM.max(wanted.min(deepest_zoom))
}

/// A tile the ground shows this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeSource {
    pub square: Slot,
    /// The tile keeps its trees by quarters, as a tile coarser than the
    /// tileset's deepest zoom does (its quarter starts are not empty).
    pub by_quarters: bool,
}

/// A tile whose trees draw this frame, in its own square, and the quarters it draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreePlacement {
    pub square: Slot,
    pub quarters: u8,
}

/// The square of a quarter of a tile: 0 north-west, 1 north-east, 2 south-west, 3 south-east.
fn quarter_child(Slot { tile, wrap }: Slot, quarter: usize) -> Slot {
    Slot { tile: T { z: tile.z + 1, x: tile.x * 2 + (quarter & 1) as i32, y: tile.y * 2 + (quarter >> 1) as i32 }, wrap }
}

/// The frame's trees: every tile the ground shows, of the draw zoom or
/// finer, draws its trees in its own square. Where two overlap, the finer
/// draws: a tile kept by quarters draws only the quarters whose child the
/// ground does not show, and a tile under a coarser one's drawn square or
/// quarter waits. So a tree never draws twice. Sorted by world copy, zoom, x, y.
pub fn plan(sources: &[TreeSource], minimum_zoom: i32) -> Vec<TreePlacement> {
    let floor = minimum_zoom.max(COARSEST_ZOOM);
    let unique: HashMap<Slot, TreeSource> = sources.iter().filter(|source| source.square.tile.z >= floor).map(|source| (source.square, *source)).collect();
    let mut ordered: Vec<TreeSource> = unique.values().copied().collect();
    ordered.sort_by_key(|source| (source.square.tile.z, source.square.wrap, source.square.tile.x, source.square.tile.y));
    // The squares and the quarters of squares that draw already.
    let mut taken: HashSet<Slot> = HashSet::new();
    let mut result = Vec::new();
    for source in ordered {
        let square = source.square;
        if (floor..square.tile.z).rev().filter_map(|zoom| tile_over(square.tile, zoom)).any(|tile| taken.contains(&Slot { tile, wrap: square.wrap })) {
            continue;
        }
        let mut quarters = QUARTERS_ALL;
        if !source.by_quarters {
            taken.insert(square);
        } else {
            for quarter in 0..QUARTER_COUNT {
                let child = quarter_child(square, quarter);
                if unique.contains_key(&child) {
                    quarters &= !(1 << quarter);
                } else {
                    taken.insert(child);
                }
            }
            if quarters == 0 {
                continue;
            }
        }
        result.push(TreePlacement { square, quarters });
    }
    result.sort_by_key(|placement| (placement.square.wrap, placement.square.tile.z, placement.square.tile.x, placement.square.tile.y));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(z: i32, x: i32, y: i32, by_quarters: bool) -> TreeSource {
        TreeSource { square: Slot { tile: T { z, x, y }, wrap: 0 }, by_quarters }
    }

    fn child(of: TreeSource, quarter: usize) -> TreeSource {
        TreeSource { square: quarter_child(of.square, quarter), by_quarters: false }
    }

    #[test]
    fn the_draw_zoom_keeps_within_the_tileset_and_never_below_fourteen() {
        assert_eq!(minimum_draw_zoom(14.0, 15), 14);
        assert_eq!(minimum_draw_zoom(16.5, 15), 15);
        assert_eq!(minimum_draw_zoom(12.0, 15), 14);
        assert_eq!(minimum_draw_zoom(f64::INFINITY, 15), 15);
    }

    #[test]
    fn a_tile_by_quarters_leaves_the_quarters_its_children_draw() {
        let coarse = source(14, 100, 200, true);
        let fine = child(coarse, 3);
        assert_eq!(plan(&[fine, coarse], 14), vec![TreePlacement { square: coarse.square, quarters: 0b0111 }, TreePlacement { square: fine.square, quarters: QUARTERS_ALL }]);
        // Another world copy is another square.
        let other = TreeSource { square: Slot { wrap: 1, ..fine.square }, ..fine };
        assert_eq!(plan(&[coarse, other], 14).iter().find(|placement| placement.square.wrap == 0).map(|placement| placement.quarters), Some(QUARTERS_ALL));
    }

    #[test]
    fn a_whole_tile_takes_its_ground_and_coarser_tiles_wait() {
        let whole = source(14, 100, 200, false);
        let under = child(whole, 0);
        assert_eq!(plan(&[under, whole], 14), vec![TreePlacement { square: whole.square, quarters: QUARTERS_ALL }]);
        // Below the floor nothing stands, and a duplicate is one placement.
        assert_eq!(plan(&[source(13, 50, 100, true), under, under], 14), vec![TreePlacement { square: under.square, quarters: QUARTERS_ALL }]);
        // Every quarter given to children: the coarse tile draws nothing.
        let parent = source(14, 7, 9, true);
        let mut sources: Vec<TreeSource> = (0..4).map(|quarter| child(parent, quarter)).collect();
        sources.push(parent);
        assert_eq!(plan(&sources, 14).len(), 4);
    }
}
