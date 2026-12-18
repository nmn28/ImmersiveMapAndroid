// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The cells of the pins' atlas (the web's `pin-texture-atlas.ts`): each
//! picture the frame's pins show has a cell, by the picture and not by the
//! pin, so a thousand pins of one picture take one. A picture none of the
//! frame's pins shows gives its cell up to a new one, the least recently
//! shown first.
//!
//! The web's atlas is one texture of the settings' size. Here the same
//! cells are laid over pages of `PAGE_SIZE` texels a side, made as the pictures
//! come: a map of a few dozen pictures holds 4 MB of them, where the
//! settings' 4096 texels a side would hold 64 MB from the first pin.

use std::collections::HashMap;

/// The side of a page, texels: of a page of pictures no larger than it.
pub const PAGE_SIZE: u32 = 1024;

/// A cell: its page, and its place in cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    pub page: u32,
    pub x: u32,
    pub y: u32,
}

struct Held {
    slot: Slot,
    last_used: u64,
}

pub struct PinAtlasCells {
    page_size: u32,
    cell_size: u32,
    cells_per_side: u32,
    /// The most pages the settings allow.
    pages_max: u32,
    /// The cells no picture has had yet, counted through the pages in order.
    next_fresh: u32,
    /// The cells of pictures that were let go.
    free: Vec<Slot>,
    held: HashMap<u64, Held>,
    frame: u64,
}

impl PinAtlasCells {
    /// The cells of an atlas that may grow to `atlas_size` texels a side on
    /// each of `pages` pages, with `cell_size` texels a picture.
    pub fn new(atlas_size: u32, cell_size: u32, pages: u32) -> PinAtlasCells {
        let cell_size = cell_size.max(1);
        let page_size = PAGE_SIZE.max(cell_size);
        let cells_per_side = page_size / cell_size;
        let capacity = (u64::from(atlas_size.max(cell_size) / cell_size).pow(2) * u64::from(pages.max(1))).min(u64::from(u32::MAX));
        let per_page = u64::from(cells_per_side * cells_per_side);
        PinAtlasCells { page_size, cell_size, cells_per_side, pages_max: capacity.div_ceil(per_page).max(1) as u32, next_fresh: 0, free: Vec::new(), held: HashMap::new(), frame: 0 }
    }

    /// The cells of one page of `page_size` texels a side that never grows.
    pub fn of_one_page(page_size: u32, cell_size: u32) -> PinAtlasCells {
        let cell_size = cell_size.clamp(1, page_size.max(1));
        PinAtlasCells { page_size, cell_size, cells_per_side: page_size / cell_size, pages_max: 1, next_fresh: 0, free: Vec::new(), held: HashMap::new(), frame: 0 }
    }

    pub fn cell_size(&self) -> u32 {
        self.cell_size
    }

    /// The side of a page, texels.
    pub fn page_size(&self) -> u32 {
        self.page_size
    }

    /// The most pages the atlas may come to.
    pub fn pages_max(&self) -> u32 {
        self.pages_max
    }

    /// The pages the pictures given cells so far lie on.
    pub fn pages_in_use(&self) -> u32 {
        self.next_fresh.div_ceil(self.cells_per_side * self.cells_per_side)
    }

    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }

    /// The cell of a picture that has one, marked as shown this frame.
    pub fn slot(&mut self, picture: u64) -> Option<Slot> {
        let held = self.held.get_mut(&picture)?;
        held.last_used = self.frame;
        Some(held.slot)
    }

    /// A cell for a picture that has none: a fresh one, one let go, or the
    /// one of the picture shown longest ago. `None` when every cell holds a
    /// picture this frame shows.
    pub fn take(&mut self, picture: u64) -> Option<Slot> {
        let per_page = self.cells_per_side * self.cells_per_side;
        let slot = if let Some(slot) = self.free.pop() {
            slot
        } else if self.next_fresh < self.pages_max.saturating_mul(per_page) {
            let (page, cell) = (self.next_fresh / per_page, self.next_fresh % per_page);
            self.next_fresh += 1;
            Slot { page, x: cell % self.cells_per_side, y: cell / self.cells_per_side }
        } else {
            let (&oldest, _) = self.held.iter().filter(|(_, held)| held.last_used < self.frame).min_by_key(|&(&picture, held)| (held.last_used, picture))?;
            self.held.remove(&oldest).expect("found above").slot
        };
        self.held.insert(picture, Held { slot, last_used: self.frame });
        Some(slot)
    }

    /// Gives back the cell of a picture that could not be drawn into it.
    pub fn give_back(&mut self, picture: u64) {
        if let Some(held) = self.held.remove(&picture) {
            self.free.push(held.slot);
        }
    }

    /// Forgets every picture: the pages are made again.
    pub fn clear(&mut self) {
        self.held.clear();
        self.free.clear();
        self.next_fresh = 0;
    }

    /// The pictures that hold cells.
    pub fn pictures(&self) -> impl Iterator<Item = (u64, Slot)> + '_ {
        self.held.iter().map(|(&picture, held)| (picture, held.slot))
    }

    /// A cell's corners in its page, as the shader reads them.
    pub fn uv_rect(&self, slot: Slot) -> [f32; 4] {
        let inverse = 1.0 / self.page_size as f32;
        let cell = self.cell_size as f32;
        [slot.x as f32 * cell * inverse, slot.y as f32 * cell * inverse, (slot.x + 1) as f32 * cell * inverse, (slot.y + 1) as f32 * cell * inverse]
    }
}

/// The counters (`PinCountBadgeAtlas`): a picture a number, 1 to 999, and one for more.
///
/// The web keeps a cell for each of the thousand in one texture. Here a
/// counter takes a cell of a small page when it is first shown, as a pin's
/// picture does.
pub mod badges {
    pub const MAXIMUM_COUNT: u32 = 999;

    /// What tells a count's picture from the others, and what it reads.
    pub fn cell(count: u32) -> (u32, String) {
        if count > MAXIMUM_COUNT { (MAXIMUM_COUNT, format!("{MAXIMUM_COUNT}+")) } else { (count.max(1) - 1, count.max(1).to_string()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_keeps_its_cell_and_pages_come_as_they_fill() {
        let mut cells = PinAtlasCells::new(4096, 512, 1);
        cells.begin_frame();
        let first = cells.take(10).expect("a cell");
        assert_eq!(first, Slot { page: 0, x: 0, y: 0 });
        assert_eq!(cells.slot(10), Some(first));
        assert_eq!(cells.slot(11), None);
        assert_eq!(cells.pages_in_use(), 1);
        for picture in 11..15 {
            cells.take(picture).expect("a cell");
        }
        // Four cells a page of 512-texel pictures: the fifth opens the second page.
        assert_eq!(cells.slot(14), Some(Slot { page: 1, x: 0, y: 0 }));
        assert_eq!(cells.pages_in_use(), 2);
        assert_eq!(cells.uv_rect(Slot { page: 0, x: 1, y: 1 }), [0.5, 0.5, 1.0, 1.0]);
    }

    #[test]
    fn a_full_atlas_gives_up_the_picture_shown_longest_ago() {
        // 1024 texels of 512-texel pictures on one page: four cells.
        let mut cells = PinAtlasCells::new(1024, 512, 1);
        cells.begin_frame();
        let slots: Vec<Slot> = (0..4).map(|picture| cells.take(picture).expect("a cell")).collect();
        // Every cell is shown this frame: no room.
        assert_eq!(cells.take(4), None);
        cells.begin_frame();
        for picture in 1..4 {
            cells.slot(picture);
        }
        assert_eq!(cells.take(4), Some(slots[0]));
        assert_eq!(cells.slot(0), None);
        cells.give_back(4);
        assert_eq!(cells.take(5), Some(slots[0]));
    }

    #[test]
    fn the_counters_read_their_count() {
        assert_eq!(badges::cell(1), (0, "1".to_owned()));
        assert_eq!(badges::cell(0), (0, "1".to_owned()));
        assert_eq!(badges::cell(999), (998, "999".to_owned()));
        assert_eq!(badges::cell(5000), (999, "999+".to_owned()));
    }
}
