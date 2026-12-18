// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Which model tiles a frame asks for and which it draws (the Swift
//! engine's `ModelTilePlanner` and `ModelTileRenderSubsystem.wantedTiles`).
//!
//! The archive holds the models at up to three levels of detail, each in
//! the tiles of one zoom. A frame shows the level of the camera's zoom,
//! and while the tiles of a new level load the ones on screen stay: a
//! coarser tile stands in for finer ones on their way, and finer ones for
//! a coarser one, so the models never leave the ground they stand on.

use std::collections::{HashMap, HashSet};

/// A model tile: x east, y south, as the map's tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tile {
    pub z: i32,
    pub x: i32,
    pub y: i32,
}

impl Tile {
    /// The tile of `zoom` this one lies in, `None` for a finer zoom.
    pub fn parent_at(self, zoom: i32) -> Option<Tile> {
        let shift = self.z - zoom;
        (0..32).contains(&shift).then(|| Tile { z: zoom, x: self.x >> shift, y: self.y >> shift })
    }

    /// Whether one of the two holds the other.
    pub fn shares_ground_with(self, other: Tile) -> bool {
        let (coarse, fine) = if self.z <= other.z { (self, other) } else { (other, self) };
        fine.parent_at(coarse.z) == Some(coarse)
    }
}

/// A model tile in one copy of the world: the flat map repeats in x, and a
/// tile draws in the copy the view is over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WantedTile {
    pub tile: Tile,
    pub wrap: i32,
}

/// A level of detail of the archive, the coarsest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Detail {
    Low,
    Medium,
    High,
}

impl Detail {
    pub const ALL: [Detail; 3] = [Detail::Low, Detail::Medium, Detail::High];

    /// The zoom of the tiles the level is baked into.
    pub fn tile_zoom(self) -> i32 {
        match self {
            Detail::Low => 14,
            Detail::Medium => 15,
            Detail::High => 16,
        }
    }
}

/// The zooms the levels are shown from (`modelArchive` of the style file).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailZooms {
    pub minimum_zoom: f64,
    pub medium_detail_zoom: f64,
    pub high_detail_zoom: f64,
    pub detail_switch_margin: f64,
}

/// The level a frame at `zoom` shows. A finer level comes in at its zoom,
/// and the one on screen (`current`) stays until the camera is the margin
/// under it, so a camera resting at a level's zoom does not flip between two.
pub fn detail(zoom: f64, current: Option<Detail>, zooms: &DetailZooms) -> Detail {
    let level = |zoom: f64| {
        if zoom >= zooms.high_detail_zoom {
            Detail::High
        } else if zoom >= zooms.medium_detail_zoom {
            Detail::Medium
        } else {
            Detail::Low
        }
    };
    let zoom = zoom.max(zooms.minimum_zoom);
    let reached = level(zoom);
    let Some(current) = current else { return reached };
    if reached > current {
        return reached;
    }
    level(zoom + zooms.detail_switch_margin.max(0.0)).min(current)
}

/// The zoom of the tiles to ask for at a level: its own, or the nearest
/// level's the archive holds when it was baked without this one, a finer
/// one before a coarser. `None` for an archive with no level at all.
pub fn tile_zoom(detail: Detail, missing_zooms: &HashSet<i32>) -> Option<i32> {
    let finer = Detail::ALL.into_iter().filter(|level| *level >= detail);
    let coarser = Detail::ALL.into_iter().rev().filter(|level| *level < detail);
    finer.chain(coarser).map(Detail::tile_zoom).find(|zoom| !missing_zooms.contains(zoom))
}

/// A tile of the frame's coverage: what the map draws its ground with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleTile {
    pub tile: Tile,
    pub wrap: i32,
}

/// The tiles around a tile in view that are wanted with it: a model reaches over its tile's edge, and its shadow further.
pub const NEIGHBOUR_RING: i32 = 1;

/// The model tiles of `zoom` a frame wants, nearest first: the tile over
/// each map tile the frame draws at that zoom or deeper, in the coverage's
/// order, and after them the ring round those. A map tile coarser than a
/// model tile is far from the camera and wants none, unless it is of
/// `base_map_zoom`, the zoom of the frame's finest map tiles: it stands
/// for the ground under the camera and wants every model tile under it.
pub fn wanted_tiles(visible: impl Iterator<Item = VisibleTile>, zoom: i32, base_map_zoom: i32, out: &mut Vec<WantedTile>) {
    out.clear();
    let side = 1i32 << zoom;
    let mut seen: HashSet<WantedTile> = HashSet::new();
    let mut add = |tile: WantedTile, out: &mut Vec<WantedTile>| {
        if seen.insert(tile) {
            out.push(tile);
        }
    };
    for VisibleTile { tile, wrap } in visible {
        if tile.z >= zoom {
            if let Some(parent) = tile.parent_at(zoom) {
                add(WantedTile { tile: parent, wrap }, out);
            }
        } else if tile.z >= base_map_zoom {
            let shift = zoom - tile.z;
            // A base tile far coarser than the models is no frame of a map with models.
            if shift > 4 {
                continue;
            }
            for dy in 0..1 << shift {
                for dx in 0..1 << shift {
                    add(WantedTile { tile: Tile { z: zoom, x: (tile.x << shift) + dx, y: (tile.y << shift) + dy }, wrap }, out);
                }
            }
        }
    }
    for at in 0..out.len() {
        let center = out[at];
        for dy in -NEIGHBOUR_RING..=NEIGHBOUR_RING {
            for dx in -NEIGHBOUR_RING..=NEIGHBOUR_RING {
                let y = center.tile.y + dy;
                if (dx == 0 && dy == 0) || y < 0 || y >= side {
                    continue;
                }
                // The world wraps in x: past its edge the neighbour is the first column of the next copy.
                let (mut x, mut wrap) = (center.tile.x + dx, center.wrap);
                if x < 0 {
                    (x, wrap) = (x + side, wrap - 1);
                } else if x >= side {
                    (x, wrap) = (x - side, wrap + 1);
                }
                add(WantedTile { tile: Tile { z: zoom, x, y }, wrap }, out);
            }
        }
    }
}

/// Coarsest-LOD (`z14`) horizon tiles around `(center_lat_deg, center_lon_deg)`
/// guaranteeing at least `min_distance_meters` of cardinal ground reach for
/// archive landmarks (`lmk_*`), ordered nearest-first and excluding any tile
/// whose ground is already covered by `near_wanted`.
pub fn landmark_horizon_tiles(center_lat_deg: f64, center_lon_deg: f64, world_wrap: i32, near_wanted: &[WantedTile], min_distance_meters: f64) -> Vec<WantedTile> {
    if !min_distance_meters.is_finite() || min_distance_meters <= 0.0 || !center_lat_deg.is_finite() || !center_lon_deg.is_finite() {
        return Vec::new();
    }
    let z = Detail::Low.tile_zoom();
    let side = 1i64 << z;
    let meters_per_tile = (40_075_016.686 * center_lat_deg.to_radians().cos().max(0.15)) / (1u32 << z) as f64;
    let tile_radius = ((min_distance_meters / meters_per_tile) + 0.5).ceil().clamp(1.0, 5.0) as i64;
    let [mx, my] = map_geo::projection::world_mercator(center_lat_deg.to_radians(), center_lon_deg.to_radians());
    let n = side as f64;
    let cx = (mx * n).floor().clamp(0.0, n - 1.0) as i64;
    let cy = (my * n).floor().clamp(0.0, n - 1.0) as i64;

    let span = (2 * tile_radius + 1) as usize;
    let mut offsets = Vec::with_capacity(span * span);
    for dy in -tile_radius..=tile_radius {
        for dx in -tile_radius..=tile_radius {
            offsets.push((dx, dy));
        }
    }
    offsets.sort_unstable_by_key(|&(dx, dy)| (dx * dx + dy * dy, dy.abs() + dx.abs(), dy, dx));

    let mut horizon = Vec::with_capacity(offsets.len());
    let mut seen = HashSet::with_capacity(offsets.len());
    for (dx, dy) in offsets {
        let y = cy + dy;
        if y < 0 || y >= side {
            continue;
        }
        let mut x = cx + dx;
        let mut wrap = world_wrap;
        while x < 0 {
            x += side;
            wrap -= 1;
        }
        while x >= side {
            x -= side;
            wrap += 1;
        }
        let candidate = WantedTile { tile: Tile { z, x: x as i32, y: y as i32 }, wrap };
        if near_wanted.iter().any(|near| near.wrap == candidate.wrap && near.tile.shares_ground_with(candidate.tile)) {
            continue;
        }
        if seen.insert(candidate) {
            horizon.push(candidate);
        }
    }
    horizon
}

/// What the store says of a wanted tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileState {
    /// On the GPU.
    Ready,
    /// On its way.
    Pending,
    /// Not in the archive, or not to be had for now.
    Absent,
}

/// A frame's draws.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Plan {
    /// The tiles to draw, of the wanted level or standing in for it.
    pub drawn: Vec<WantedTile>,
    /// The wanted tiles on their way that nothing stands in for: the map's buildings there wait for them.
    pub waiting: HashSet<Tile>,
}

fn groups(tiles: &[WantedTile], zoom: i32) -> Vec<(WantedTile, Vec<WantedTile>)> {
    let mut order: Vec<(WantedTile, Vec<WantedTile>)> = Vec::new();
    let mut places: HashMap<WantedTile, usize> = HashMap::new();
    for tile in tiles {
        let Some(parent) = tile.tile.parent_at(zoom) else { continue };
        let key = WantedTile { tile: parent, wrap: tile.wrap };
        let place = *places.entry(key).or_insert_with(|| {
            order.push((key, Vec::new()));
            order.len() - 1
        });
        order[place].1.push(*tile);
    }
    order
}

struct Planner<'a, S: Fn(Tile) -> TileState, H: FnMut(Tile) -> bool> {
    zoom: i32,
    finest_zoom: i32,
    state: S,
    hold_if_loaded: H,
    shown: &'a HashSet<WantedTile>,
    plan: Plan,
}

impl<S: Fn(Tile) -> TileState, H: FnMut(Tile) -> bool> Planner<'_, S, H> {
    /// The loaded tiles of the finer levels inside a tile that is not loaded, the nearest level first.
    fn draw_finer(&mut self, node: WantedTile) -> bool {
        if node.tile.z >= self.finest_zoom {
            return false;
        }
        let mut drew_any = false;
        for dy in 0..2 {
            for dx in 0..2 {
                let child = WantedTile { tile: Tile { z: node.tile.z + 1, x: node.tile.x * 2 + dx, y: node.tile.y * 2 + dy }, wrap: node.wrap };
                if (self.hold_if_loaded)(child.tile) {
                    self.plan.drawn.push(child);
                    drew_any = true;
                } else if self.draw_finer(child) {
                    drew_any = true;
                }
            }
        }
        drew_any
    }

    /// The draws over the ground of `node`, a tile of the wanted zoom or a coarser one the wanted `members` lie in.
    fn draw(&mut self, node: WantedTile, members: &[WantedTile]) {
        if node.tile.z == self.zoom {
            match (self.state)(node.tile) {
                TileState::Ready => self.plan.drawn.push(node),
                TileState::Pending => {
                    if !self.draw_finer(node) {
                        self.plan.waiting.insert(node.tile);
                    }
                }
                TileState::Absent => {}
            }
            return;
        }
        // Every wanted tile here has its answer: they draw, and a coarser tile has nothing left to stand in for.
        if members.iter().all(|member| (self.state)(member.tile) != TileState::Pending) {
            let ready = members.iter().filter(|member| (self.state)(member.tile) == TileState::Ready);
            self.plan.drawn.extend(ready);
            return;
        }
        // The tile on screen stays. A finer one on screen under it stays
        // too, the coarser standing in only on ground nothing was shown on.
        let shown_under = || self.shown.iter().any(|tile| tile.wrap == node.wrap && tile.tile.z > node.tile.z && tile.tile.parent_at(node.tile.z) == Some(node.tile));
        if (self.shown.contains(&node) || !shown_under()) && (self.hold_if_loaded)(node.tile) {
            self.plan.drawn.push(node);
            return;
        }
        for (child, child_members) in groups(members, node.tile.z + 1) {
            self.draw(child, &child_members);
        }
    }
}

/// The frame's draws. `wanted` are the tiles the frame asked the store
/// for, all of one zoom, and `state` its answer for each. `hold_if_loaded`
/// says whether a tile of another level is on the GPU, and holds it for
/// the frame if so: nothing is loaded for a stand-in. `shown` is what the
/// last frame drew.
pub fn plan(wanted: &[WantedTile], state: impl Fn(Tile) -> TileState, hold_if_loaded: impl FnMut(Tile) -> bool, shown: &HashSet<WantedTile>) -> Plan {
    let Some(zoom) = wanted.first().map(|wanted| wanted.tile.z) else { return Plan::default() };
    let mut planner = Planner { zoom, finest_zoom: Detail::High.tile_zoom().max(zoom), state, hold_if_loaded, shown, plan: Plan::default() };
    for (root, members) in groups(wanted, Detail::Low.tile_zoom().min(zoom)) {
        planner.draw(root, &members);
    }
    planner.plan
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZOOMS: DetailZooms = DetailZooms { minimum_zoom: 14.0, medium_detail_zoom: 15.0, high_detail_zoom: 16.0, detail_switch_margin: 0.15 };

    fn tile(z: i32, x: i32, y: i32) -> Tile {
        Tile { z, x, y }
    }

    fn wanted(z: i32, x: i32, y: i32) -> WantedTile {
        WantedTile { tile: tile(z, x, y), wrap: 0 }
    }

    #[test]
    fn a_level_comes_in_at_its_zoom_and_stays_the_margin_under_it() {
        assert_eq!(detail(13.0, None, &ZOOMS), Detail::Low);
        assert_eq!(detail(15.0, None, &ZOOMS), Detail::Medium);
        assert_eq!(detail(16.2, None, &ZOOMS), Detail::High);
        assert_eq!(detail(15.0, Some(Detail::Low), &ZOOMS), Detail::Medium);
        // A little under its zoom the level on screen stays, and further down it goes.
        assert_eq!(detail(14.9, Some(Detail::Medium), &ZOOMS), Detail::Medium);
        assert_eq!(detail(14.8, Some(Detail::Medium), &ZOOMS), Detail::Low);
        assert_eq!(detail(14.2, Some(Detail::High), &ZOOMS), Detail::Low);
    }

    #[test]
    fn a_level_the_archive_lacks_gives_way_to_the_nearest_a_finer_first() {
        let missing = |zooms: &[i32]| zooms.iter().copied().collect::<HashSet<i32>>();
        assert_eq!(tile_zoom(Detail::Medium, &missing(&[])), Some(15));
        assert_eq!(tile_zoom(Detail::Medium, &missing(&[15])), Some(16));
        assert_eq!(tile_zoom(Detail::Medium, &missing(&[15, 16])), Some(14));
        assert_eq!(tile_zoom(Detail::High, &missing(&[16])), Some(15));
        assert_eq!(tile_zoom(Detail::Low, &missing(&[14, 15, 16])), None);
    }

    #[test]
    fn the_wanted_tiles_lie_over_the_views_and_ring_them() {
        let mut out = Vec::new();
        // A map tile of the models' zoom, one deeper, and a coarser one far away.
        let visible = [VisibleTile { tile: tile(14, 100, 200), wrap: 0 }, VisibleTile { tile: tile(15, 200, 400), wrap: 0 }, VisibleTile { tile: tile(12, 3, 3), wrap: 0 }];
        wanted_tiles(visible.into_iter(), 14, 14, &mut out);
        assert_eq!(out[0], wanted(14, 100, 200));
        assert_eq!(out.len(), 9, "the tile and the ring round it: {out:?}");
        // The base map's tile, coarser than the models, wants every model tile under it.
        wanted_tiles([VisibleTile { tile: tile(15, 10, 10), wrap: 0 }].into_iter(), 16, 15, &mut out);
        assert_eq!(&out[..4], [wanted(16, 20, 20), wanted(16, 21, 20), wanted(16, 20, 21), wanted(16, 21, 21)]);
        assert_eq!(out.len(), 16);
        // Below the models' zoom the base zoom is out of reach and nothing is wanted.
        wanted_tiles([VisibleTile { tile: tile(10, 10, 10), wrap: 0 }].into_iter(), 14, i32::MAX, &mut out);
        assert!(out.is_empty());
        // Across the seam the neighbour is in the next copy of the world, and there is none past the pole.
        wanted_tiles([VisibleTile { tile: tile(14, 0, 0), wrap: 0 }].into_iter(), 14, 14, &mut out);
        assert!(out.contains(&WantedTile { tile: tile(14, 16383, 0), wrap: -1 }));
        assert_eq!(out.len(), 6);
    }

    #[test]
    fn a_ready_tile_draws_and_a_pending_one_waits() {
        let state = |tile: Tile| if tile.x == 1 { TileState::Pending } else if tile.x == 2 { TileState::Absent } else { TileState::Ready };
        let plan = plan(&[wanted(14, 0, 0), wanted(14, 1, 0), wanted(14, 2, 0)], state, |_| false, &HashSet::new());
        assert_eq!(plan.drawn, [wanted(14, 0, 0)]);
        assert_eq!(plan.waiting, [tile(14, 1, 0)].into_iter().collect());
    }

    #[test]
    fn the_level_on_screen_stands_in_while_the_next_loads() {
        // Zooming in: the tiles of 15 are on their way, and the tile of 14 is loaded over them.
        let fine = [wanted(15, 0, 0), wanted(15, 1, 0), wanted(15, 0, 1), wanted(15, 1, 1)];
        let coarse_loaded = |tile: Tile| tile == Tile { z: 14, x: 0, y: 0 };
        let shown: HashSet<WantedTile> = [wanted(14, 0, 0)].into_iter().collect();
        let loading = plan(&fine, |_| TileState::Pending, coarse_loaded, &shown);
        assert_eq!(loading.drawn, [wanted(14, 0, 0)]);
        assert!(loading.waiting.is_empty());
        // Once they are all in they draw and the coarse one goes.
        let landed = plan(&fine, |_| TileState::Ready, coarse_loaded, &shown);
        assert_eq!(landed.drawn, fine);
        // Zooming out: the tile of 14 is on its way, and the loaded tiles of 15 under it stay.
        let fine_loaded = |tile: Tile| tile.z == 15 && tile.y == 0;
        let out = plan(&[wanted(14, 0, 0)], |_| TileState::Pending, fine_loaded, &HashSet::new());
        assert_eq!(out.drawn, [wanted(15, 0, 0), wanted(15, 1, 0)]);
        assert!(out.waiting.is_empty());
    }

    #[test]
    fn a_coarser_tile_does_not_take_the_place_of_finer_ones_on_screen() {
        // Two of the four fine tiles were on screen, a third is still on its way.
        let fine = [wanted(15, 0, 0), wanted(15, 1, 0), wanted(15, 0, 1)];
        let state = |tile: Tile| if tile.y == 1 { TileState::Pending } else { TileState::Ready };
        let shown: HashSet<WantedTile> = [wanted(15, 0, 0), wanted(15, 1, 0)].into_iter().collect();
        let plan = plan(&fine, state, |tile| tile.z == 14, &shown);
        assert_eq!(plan.drawn, [wanted(15, 0, 0), wanted(15, 1, 0)]);
        assert_eq!(plan.waiting, [tile(15, 0, 1)].into_iter().collect());
    }

    #[test]
    fn tiles_share_ground_when_one_holds_the_other() {
        assert!(tile(14, 1, 1).shares_ground_with(tile(16, 5, 6)));
        assert!(tile(16, 5, 6).shares_ground_with(tile(14, 1, 1)));
        assert!(!tile(14, 1, 1).shares_ground_with(tile(16, 8, 6)));
        assert!(tile(14, 1, 1).shares_ground_with(tile(14, 1, 1)));
    }
}
