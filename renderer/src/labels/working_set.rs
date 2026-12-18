// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The per-label state of a working set and how it survives a change of the
//! frame's tiles (the web's `common/label-working-set-change.ts`,
//! `base/base-label-fade-state.ts` and `base/label-active-spans.ts`).
//!
//! A tile's labels are a run of the set, fixed when the tile was parsed, so
//! a tile that stays carries its labels' state by copying its run, and no
//! key is looked at ([`LabelWorkingSetChange`]). The fades are index-aligned
//! with the set and advanced in place ([`BaseLabelFadeState`]). A frame works
//! on the labels its zoom shows and those still fading out
//! ([`LabelActiveSpans`]). Times are in seconds.

/// A run of a set that survived a change: the labels of one tile, contiguous
/// in the old set and in the new one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LabelBlockMove {
    pub old_start: usize,
    pub new_start: usize,
    pub count: usize,
}

/// What a topology change did to a working set: the new size, the runs that
/// survived, and the runs that left and arrived with the labels' keys.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LabelWorkingSetChange {
    pub count: usize,
    pub moves: Vec<LabelBlockMove>,
    /// The runs of the old set whose tiles left (or were replaced), start and end.
    pub departed_runs: Vec<(usize, usize)>,
    /// The runs of the new set whose tiles arrived (or were replaced).
    pub arrived_runs: Vec<(usize, usize)>,
    pub previous_keys: Vec<u64>,
    pub keys: Vec<u64>,
}

impl LabelWorkingSetChange {
    /// `old` carried into a new vector of `count` entries, `initial`
    /// everywhere a run did not survive. A move outside either is clipped.
    pub fn carry<V: Copy>(&self, old: &[V], initial: V) -> Vec<V> {
        let mut next = vec![initial; self.count];
        for m in &self.moves {
            let count = m.count.min(old.len().saturating_sub(m.old_start)).min(next.len().saturating_sub(m.new_start));
            if count > 0 {
                next[m.new_start..m.new_start + count].copy_from_slice(&old[m.old_start..m.old_start + count]);
            }
        }
        next
    }

    /// The change with a one-label move for every label that should take
    /// over the fade of another copy of its feature, matched by key: a label
    /// of an arriving run from the fullest lit copy anywhere in the old set,
    /// and an unlit label of a surviving run from the fullest lit copy in a
    /// departing run. A feature whose copy changes tile so keeps its fade.
    pub fn seeded(&self, old_alphas: &[f32], threshold: f32) -> LabelWorkingSetChange {
        if self.arrived_runs.is_empty() && self.departed_runs.is_empty() {
            return self.clone();
        }
        let keys = &self.previous_keys;
        let limit = keys.len().min(old_alphas.len());
        // (key, old index, alpha), sorted by key then the fullest first.
        let mut departed_lit: Vec<(u64, usize, f32)> = Vec::new();
        for &(start, end) in &self.departed_runs {
            for index in start..end.min(limit) {
                if old_alphas[index] > threshold {
                    departed_lit.push((keys[index], index, old_alphas[index]));
                }
            }
        }
        let mut all_lit: Vec<(u64, usize, f32)> = Vec::new();
        if !self.arrived_runs.is_empty() {
            all_lit = departed_lit.clone();
            for m in &self.moves {
                for index in m.old_start..(m.old_start + m.count).min(limit) {
                    if old_alphas[index] > threshold {
                        all_lit.push((keys[index], index, old_alphas[index]));
                    }
                }
            }
        }
        if departed_lit.is_empty() && all_lit.is_empty() {
            return self.clone();
        }
        let order = |a: &(u64, usize, f32), b: &(u64, usize, f32)| a.0.cmp(&b.0).then(b.2.total_cmp(&a.2));
        departed_lit.sort_by(order);
        all_lit.sort_by(order);
        let find = |key: u64, table: &[(u64, usize, f32)]| -> Option<usize> {
            let at = table.partition_point(|entry| entry.0 < key);
            table.get(at).filter(|entry| entry.0 == key).map(|entry| entry.1)
        };
        let mut seeds = Vec::new();
        if !all_lit.is_empty() {
            for &(start, end) in &self.arrived_runs {
                let start = start.min(self.keys.len());
                for (offset, &key) in self.keys[start..end.min(self.keys.len())].iter().enumerate() {
                    let index = start + offset;
                    if let Some(source) = find(key, &all_lit) {
                        seeds.push(LabelBlockMove { old_start: source, new_start: index, count: 1 });
                    }
                }
            }
        }
        if !departed_lit.is_empty() {
            for m in &self.moves {
                let count = m.count.min(old_alphas.len().saturating_sub(m.old_start)).min(self.keys.len().saturating_sub(m.new_start));
                for offset in 0..count {
                    if old_alphas[m.old_start + offset] <= threshold
                        && let Some(source) = find(self.keys[m.new_start + offset], &departed_lit)
                    {
                        seeds.push(LabelBlockMove { old_start: source, new_start: m.new_start + offset, count: 1 });
                    }
                }
            }
        }
        // After the block moves: a seed overwrites what its run carried.
        let mut seeded = self.clone();
        seeded.moves.extend(seeds);
        seeded
    }
}

/// The fade alpha of every label of a working set, index-aligned with it.
/// A target set in a frame takes effect from the next: the alpha first moves
/// toward the previous target over the time elapsed, then the new target is
/// stored, so a label that flips its decision mid-fade finishes the step it
/// was on before turning around.
#[derive(Debug, Clone, Default)]
pub struct BaseLabelFadeState {
    pub current_alphas: Vec<f32>,
    target_alphas: Vec<f32>,
    last_update_times: Vec<f64>,
}

impl BaseLabelFadeState {
    /// Binds the state to a set of `change.count` labels: a run that survived
    /// keeps its alphas, targets and times; everything else starts invisible
    /// with `time` as its last update.
    pub fn rebind(&mut self, change: &LabelWorkingSetChange, time: f64) {
        self.current_alphas = change.carry(&self.current_alphas, 0.0);
        self.target_alphas = change.carry(&self.target_alphas, 0.0);
        self.last_update_times = change.carry(&self.last_update_times, time);
    }

    /// Advances the labels of `spans` toward their stored targets over the
    /// time since their last update, then stores `target_visibility` as the
    /// new targets. Returns whether any label is still mid-fade.
    pub fn advance(&mut self, target_visibility: &[u8], time: f64, fade_in_seconds: f64, fade_out_seconds: f64, spans: &[usize]) -> bool {
        let count = self.current_alphas.len();
        let (fade_in, fade_out) = (fade_in_seconds.max(0.0) as f32, fade_out_seconds.max(0.0) as f32);
        let mut active = false;
        for pair in spans.as_chunks::<2>().0 {
            for index in pair[0]..pair[1].min(count) {
                let elapsed = (time - self.last_update_times[index]) as f32;
                let target = self.target_alphas[index];
                let mut alpha = self.current_alphas[index];
                if elapsed > 0.0 {
                    if target > alpha {
                        alpha = if fade_in == 0.0 { target } else { (alpha + elapsed / fade_in).min(target) };
                    } else if target < alpha {
                        alpha = if fade_out == 0.0 { target } else { (alpha - elapsed / fade_out).max(target) };
                    }
                }
                let next_target = if target_visibility.get(index).is_some_and(|&visible| visible != 0) { 1.0 } else { 0.0 };
                self.current_alphas[index] = alpha;
                self.target_alphas[index] = next_target;
                self.last_update_times[index] = time;
                if (alpha - next_target).abs() > 0.001 {
                    active = true;
                }
            }
        }
        active
    }

    /// `loser` is another tile's copy of the feature `winner` is: the winner
    /// takes the fuller alpha of the two, so a change of winner shows no
    /// blink, and the loser goes out at once.
    pub fn transfer(&mut self, loser: usize, winner: usize) {
        let count = self.current_alphas.len();
        if loser == winner || loser >= count || winner >= count {
            return;
        }
        if self.current_alphas[loser] > self.current_alphas[winner] {
            self.current_alphas[winner] = self.current_alphas[loser];
            self.target_alphas[winner] = self.target_alphas[loser];
            self.last_update_times[winner] = self.last_update_times[loser];
        }
        self.current_alphas[loser] = 0.0;
        self.target_alphas[loser] = 0.0;
    }
}

/// The labels of the working set a frame works on, as spans of its indices:
/// in each tile's run, the head of labels whose zoom the camera has reached,
/// and behind it the labels still fading out. The rest wait for a deeper
/// zoom and cost the frame nothing. Spans and runs are start and end pairs.
#[derive(Debug, Clone, Default)]
pub struct LabelActiveSpans {
    pub spans: Vec<usize>,
    runs: Vec<usize>,
    head_ends: Vec<usize>,
    lit_ends: Vec<usize>,
    finds_lit_ends: bool,
}

impl LabelActiveSpans {
    /// Binds the spans to a new set's runs.
    pub fn rebind(&mut self, runs: &[usize]) {
        self.runs = runs.to_vec();
        self.head_ends = runs.as_chunks::<2>().0.iter().map(|pair| pair[1]).collect();
        self.lit_ends = self.head_ends.clone();
        self.spans = runs.as_chunks::<2>().0.iter().filter(|pair| pair[1] > pair[0]).flatten().copied().collect();
        self.finds_lit_ends = true;
    }

    /// The frame's spans for a camera zoom: each run's head of the labels
    /// whose minimum zoom is at or below `camera_zoom`, stretched over the
    /// labels behind it still lit.
    pub fn resolve(&mut self, min_camera_zoom: &[f32], alphas: &[f32], camera_zoom: f64) {
        self.spans.clear();
        let input_count = min_camera_zoom.len();
        for (run, pair) in self.runs.as_chunks::<2>().0.iter().enumerate() {
            let (lower, upper) = (pair[0].min(input_count), pair[1].min(input_count));
            let low = lower + min_camera_zoom[lower..upper].partition_point(|&zoom| f64::from(zoom) <= camera_zoom);
            self.head_ends[run] = low;
            if self.finds_lit_ends {
                let mut lit = upper.min(alphas.len());
                while lit > low && alphas[lit - 1] <= 0.0 {
                    lit -= 1;
                }
                self.lit_ends[run] = lit.max(low);
            }
            let end = low.max(self.lit_ends[run].min(upper));
            if end > lower {
                self.spans.extend([lower, end]);
            }
        }
        self.finds_lit_ends = false;
    }

    /// After the frame's fades: where each run's lit labels end. A run whose
    /// labels behind the head are all dark shrinks to its head.
    pub fn update_lit_ends(&mut self, alphas: &[f32], targets: &[u8]) {
        for (run, pair) in self.runs.as_chunks::<2>().0.iter().enumerate() {
            let head = self.head_ends[run];
            let mut end = self.lit_ends[run].min(pair[1]).min(alphas.len()).min(targets.len());
            while end > head && alphas[end - 1] <= 0.0 && targets[end - 1] == 0 {
                end -= 1;
            }
            self.lit_ends[run] = end.max(head);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_surviving_run_keeps_its_fades_and_a_new_one_starts_dark() {
        let change = LabelWorkingSetChange { count: 4, moves: vec![LabelBlockMove { old_start: 0, new_start: 2, count: 2 }], ..Default::default() };
        let mut fades = BaseLabelFadeState { current_alphas: vec![0.5, 1.0], target_alphas: vec![1.0, 1.0], last_update_times: vec![2.0, 2.0] };
        fades.rebind(&change, 2.0);
        assert_eq!(fades.current_alphas, vec![0.0, 0.0, 0.5, 1.0]);
        // A quarter of the fade in later the half-lit label is at three quarters.
        let active = fades.advance(&[1, 1, 1, 1], 2.0 + 0.25 * 0.15, 0.15, 0.25, &[0, 4]);
        assert!((fades.current_alphas[2] - 0.75).abs() < 1e-5, "{:?}", fades.current_alphas);
        assert_eq!(fades.current_alphas[0], 0.0, "a new label's first target takes effect from the next frame");
        assert!(active);
    }

    #[test]
    fn a_feature_that_changes_tile_keeps_its_fade() {
        // Label key 7 was lit in a departing run; it arrives in a new run.
        let change = LabelWorkingSetChange { count: 2, moves: vec![], departed_runs: vec![(0, 1)], arrived_runs: vec![(0, 2)], previous_keys: vec![7], keys: vec![9, 7] };
        let seeded = change.seeded(&[0.8], 1e-4);
        assert_eq!(seeded.carry(&[0.8f32], 0.0), vec![0.0, 0.8]);
    }

    #[test]
    fn the_spans_are_the_heads_the_zoom_shows_and_the_labels_still_lit() {
        let mut spans = LabelActiveSpans::default();
        spans.rebind(&[0, 4, 4, 6]);
        let zooms = [0.0, 10.0, 12.0, 14.0, 13.0, 15.0];
        spans.resolve(&zooms, &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0], 11.0);
        assert_eq!(spans.spans, vec![0, 4], "the second run shows nothing at 11, the first keeps its lit tail");
        spans.update_lit_ends(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], &[1, 1, 0, 0, 0, 0]);
        spans.resolve(&zooms, &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 11.0);
        assert_eq!(spans.spans, vec![0, 2], "the dark tail leaves");
    }
}
