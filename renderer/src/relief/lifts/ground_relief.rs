// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The heights a flattened ground tile rises by (the web's
//! `lifts/ground-relief.ts`, the Swift `GroundRelief`).

use map_frame::planner::T;

use crate::relief::store::GroundReliefTile;

/// Where a tile lies in the terrain tile `source` over it: its north-west
/// corner and its side in the source's texture, each in 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundReliefPlacement {
    pub origin_x: f32,
    pub origin_y: f32,
    pub scale: f32,
}

impl GroundReliefPlacement {
    pub fn of(tile: T, source: T) -> GroundReliefPlacement {
        let depth = (tile.z - source.z).max(0);
        let span = f64::from(1u32 << depth.min(31));
        GroundReliefPlacement {
            origin_x: ((f64::from(tile.x) - f64::from(source.x) * span) / span) as f32,
            origin_y: ((f64::from(tile.y) - f64::from(source.y) * span) / span) as f32,
            scale: (1.0 / span) as f32,
        }
    }
}

/// The heights a flattened ground tile rises by: a terrain tile's heights in
/// metres as a texture, and where the ground tile lies in it, the terrain
/// tile being the ground tile's own or an ancestor's. With them the frame's
/// strength: a point of the ground rises by its height over the datum,
/// times the strength the frame's zoom leaves of the relief.
pub struct GroundRelief<'a, X> {
    /// The terrain tile's heights, the texture the vertex stages sample and the same numbers the CPU reads.
    pub terrain: &'a GroundReliefTile<X>,
    /// The ground tile's north-west corner in the texture, in 0 to 1.
    pub origin_x: f32,
    pub origin_y: f32,
    /// The ground tile's side in the texture, in 0 to 1: 1 for the tile's own terrain, a half for its parent's.
    pub scale: f32,
    /// How much taller than the terrain the ground is drawn this frame.
    pub strength: f64,
    /// The terrain tile's occlusion of the sky over the same square, `None` while it is not computed, which draws no darkening.
    pub occlusion: Option<&'a X>,
}

impl<X> Clone for GroundRelief<'_, X> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<X> Copy for GroundRelief<'_, X> {}

impl<'a, X> GroundRelief<'a, X> {
    pub fn new(terrain: &'a GroundReliefTile<X>, placement: GroundReliefPlacement, strength: f64, occlusion: Option<&'a X>) -> GroundRelief<'a, X> {
        GroundRelief { terrain, origin_x: placement.origin_x, origin_y: placement.origin_y, scale: placement.scale, strength, occlusion }
    }

    pub fn texture(&self) -> &'a X {
        self.terrain.texture()
    }

    /// The terrain's height in metres under a point of the ground tile, in the tile's uv (v from the north edge), bilinear as the vertex stage samples it.
    pub fn metres_at_tile_uv(&self, u: f64, v: f64) -> f64 {
        let (u, v) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
        let scale = f64::from(self.scale);
        self.terrain.metres_at_texture_uv(f64::from(self.origin_x) + u * scale, f64::from(self.origin_y) + v * scale)
    }

    /// The metres a point of the tile is drawn at over the datum, the frame's strength in them: what to multiply by the world units per metre.
    pub fn drawn_metres_at_tile_uv(&self, u: f64, v: f64, datum_metres: f64) -> f64 {
        (self.metres_at_tile_uv(u, v) - datum_metres) * self.strength
    }

    /// The same heights over `part`, a square inside the ground tile `tile` this relief is over.
    pub fn narrowed(&self, part: T, tile: T) -> GroundRelief<'a, X> {
        let inner = GroundReliefPlacement::of(part, tile);
        GroundRelief {
            origin_x: self.origin_x + inner.origin_x * self.scale,
            origin_y: self.origin_y + inner.origin_y * self.scale,
            scale: self.scale * inner.scale,
            ..*self
        }
    }
}

// Ported from the web's ground-relief-lifts.test.ts (its `GroundRelief` part).
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::relief::store::ClosedRange;

    fn tile_of(metres: &[f32]) -> GroundReliefTile<u32> {
        let size = (metres.len() as f64).sqrt() as usize;
        let (low, high) = ground_relief::height_range(metres);
        GroundReliefTile::new(1, size, Arc::new(ground_relief::halves(metres)), ClosedRange::new(low, high))
    }

    #[test]
    fn a_tile_lies_in_its_ancestors_terrain_by_its_address() {
        assert_eq!(GroundReliefPlacement::of(T { x: 9647, y: 12320, z: 15 }, T { x: 9647, y: 12320, z: 15 }), GroundReliefPlacement { origin_x: 0.0, origin_y: 0.0, scale: 1.0 });
        assert_eq!(GroundReliefPlacement::of(T { x: 9647, y: 12321, z: 15 }, T { x: 1205, y: 1540, z: 12 }), GroundReliefPlacement { origin_x: 0.875, origin_y: 0.125, scale: 0.125 });
    }

    #[test]
    fn a_narrowed_relief_reads_the_same_heights() {
        let metres: Vec<f32> = (0..16).map(|index| index as f32 * 10.0).collect();
        let terrain = tile_of(&metres);
        let whole = GroundRelief::new(&terrain, GroundReliefPlacement { origin_x: 0.0, origin_y: 0.0, scale: 1.0 }, 1.0, None);
        let narrowed = whole.narrowed(T { x: 1, y: 1, z: 2 }, T { x: 0, y: 0, z: 1 });
        for (u, v) in [(0.0, 0.0), (0.5, 0.25), (1.0, 1.0)] {
            let (a, b) = (narrowed.metres_at_tile_uv(u, v), whole.metres_at_tile_uv(0.5 + u * 0.5, 0.5 + v * 0.5));
            assert!((a - b).abs() <= 1e-3, "{a} vs {b}");
        }
        assert!(std::ptr::eq(narrowed.terrain, &terrain), "the same terrain tile");
    }

    #[test]
    fn a_point_is_drawn_at_its_height_over_the_datum_times_the_strength() {
        let terrain = tile_of(&[100.0; 4]);
        let drawn = GroundRelief::new(&terrain, GroundReliefPlacement { origin_x: 0.0, origin_y: 0.0, scale: 1.0 }, 2.0, None);
        assert_eq!(drawn.drawn_metres_at_tile_uv(0.5, 0.5, 40.0), 120.0);
        assert_eq!(drawn.metres_at_tile_uv(-3.0, 7.0), 100.0, "the uv clamped to the tile");
    }
}
