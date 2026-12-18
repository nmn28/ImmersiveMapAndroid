// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The pins' fades at the globe's horizon (the web's
//! `pin-visibility-fade-state-store.ts`): a pin that comes round the limb
//! appears over the labels' fade-in time and one that leaves goes over
//! their fade-out time, where the projection alone would step.

use std::collections::{HashMap, HashSet};

/// Below this a pin is not drawn and cannot be tapped.
pub const ACTIVE_ALPHA_THRESHOLD: f32 = 0.0001;

struct Entry {
    current: f32,
    target: f32,
    updated_at: f64,
}

#[derive(Default)]
pub struct PinFades {
    /// The pins on their way between shown and hidden. A pin fully shown has no entry.
    entries: HashMap<u64, Entry>,
    /// The pins the last frame showed whole, ascending: one of them that
    /// starts to hide fades from whole, not from where the horizon put it.
    whole: Vec<u64>,
    is_animating: bool,
}

impl PinFades {
    pub fn is_animating(&self) -> bool {
        self.is_animating
    }

    /// The alpha each projected pin is drawn with at `time`: `pins` are id
    /// and the projection's alpha, and the answer is index-aligned, `None`
    /// for a pin that is hidden.
    pub fn resolve(&mut self, pins: &[(u64, f32)], time: f64, fade_in_seconds: f64, fade_out_seconds: f64, out: &mut Vec<Option<f32>>) {
        out.clear();
        let mut seen = HashSet::new();
        let mut whole = Vec::new();
        self.is_animating = false;
        for &(id, alpha) in pins {
            let target = alpha.clamp(0.0, 1.0);
            if target >= 1.0 && !self.entries.contains_key(&id) {
                whole.push(id);
                out.push(Some(target));
                continue;
            }
            seen.insert(id);
            let was_whole = self.whole.binary_search(&id).is_ok();
            let entry = self.entries.entry(id).or_insert(Entry { current: if was_whole { 1.0 } else { target }, target: if was_whole { 1.0 } else { target }, updated_at: time });
            // Toward the target the last frame set, over the time since.
            let elapsed = (time - entry.updated_at).max(0.0);
            if elapsed > 0.0 {
                if entry.target > entry.current {
                    entry.current = if fade_in_seconds > 0.0 { entry.target.min(entry.current + (elapsed / fade_in_seconds) as f32) } else { entry.target };
                } else if entry.target < entry.current {
                    entry.current = if fade_out_seconds > 0.0 { entry.target.max(entry.current - (elapsed / fade_out_seconds) as f32) } else { entry.target };
                }
            }
            entry.target = target;
            entry.updated_at = time;
            let is_moving = (entry.current - entry.target).abs() > 0.001;
            if !is_moving && target >= 1.0 && entry.current >= 1.0 {
                self.entries.remove(&id);
                whole.push(id);
                out.push(Some(target));
                continue;
            }
            let shown = entry.current > ACTIVE_ALPHA_THRESHOLD || target > ACTIVE_ALPHA_THRESHOLD || is_moving;
            out.push(shown.then_some(entry.current));
            self.is_animating |= shown && is_moving;
        }
        self.entries.retain(|id, _| seen.contains(id));
        whole.sort_unstable();
        self.whole = whole;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pin_that_meets_the_horizon_fades_from_whole() {
        let mut fades = PinFades::default();
        let mut out = Vec::new();
        fades.resolve(&[(1, 1.0)], 0.0, 0.2, 0.4, &mut out);
        assert_eq!(out, [Some(1.0)]);
        assert!(!fades.is_animating());
        // The horizon takes it at once. The fade takes its time.
        fades.resolve(&[(1, 0.0)], 1.0, 0.2, 0.4, &mut out);
        assert_eq!(out, [Some(1.0)]);
        assert!(fades.is_animating());
        fades.resolve(&[(1, 0.0)], 1.2, 0.2, 0.4, &mut out);
        assert!((out[0].expect("still fading") - 0.5).abs() < 1e-6);
        fades.resolve(&[(1, 0.0)], 1.5, 0.2, 0.4, &mut out);
        assert_eq!(out, [None]);
        assert!(!fades.is_animating());
        // Back in view: in over the fade-in time, then whole with nothing kept of it.
        fades.resolve(&[(1, 1.0)], 2.0, 0.2, 0.4, &mut out);
        fades.resolve(&[(1, 1.0)], 2.1, 0.2, 0.4, &mut out);
        assert!((out[0].expect("fading in") - 0.5).abs() < 1e-6);
        fades.resolve(&[(1, 1.0)], 2.3, 0.2, 0.4, &mut out);
        assert_eq!(out, [Some(1.0)]);
        assert!(fades.entries.is_empty() && !fades.is_animating());
    }

    #[test]
    fn a_pin_first_seen_at_the_horizon_takes_its_alpha() {
        let mut fades = PinFades::default();
        let mut out = Vec::new();
        fades.resolve(&[(4, 0.3)], 0.0, 0.2, 0.4, &mut out);
        assert_eq!(out, [Some(0.3)]);
    }
}
