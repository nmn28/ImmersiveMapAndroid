// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief's settings, the style file's `tiles.groundRelief`
//! (the web's `GroundReliefSettings`, `ImmersiveMapTerrainSource` and
//! `TerrainSurroundingsSettings`, `configuration/tile-settings.ts` and
//! `configuration/terrain-source.ts`), read by
//! `MapSettings::from_style_file`. How the slopes are shaded and darkened
//! is the style's (`mapStyle.theme.hillshade`, `terrainOcclusion`), and the
//! air over the mountains the scene's (`scene.mountainGroundFog`).

use map_style::style::AttributionCredit;
use serde::Deserialize;

/// How a pixel of a terrain tile holds its height in metres
/// (`ImmersiveMapTerrainSource::encoding`). Both are RGB images, PNG or
/// WebP, and differ only in the arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GroundReliefEncoding {
    /// Red × 256 + green + blue / 256 − 32768: Mapterhorn, AWS Terrain
    /// Tiles and most open sources.
    Terrarium,
    /// (Red × 65536 + green × 256 + blue) × 0.1 − 10000: Mapbox Terrain-DEM
    /// and Terrain-RGB, and MapTiler's terrain.
    Mapbox,
}

impl GroundReliefEncoding {
    /// The encoding as the core's decoder names it.
    pub fn decoder(self) -> ground_relief::Encoding {
        match self {
            GroundReliefEncoding::Terrarium => ground_relief::Encoding::Terrarium,
            GroundReliefEncoding::Mapbox => ground_relief::Encoding::Mapbox,
        }
    }
}

/// Where the ground relief's heights come from
/// (`tiles.groundRelief.source`): terrain tiles at a URL template, how
/// their pixels hold a height, and the credit the data asks for.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ImmersiveMapTerrainSource {
    /// The terrain tiles: a URL with `{z}`, `{x}` and `{y}` in it, of
    /// square images (PNG or WebP, of any size) whose pixels hold heights
    /// in `encoding`. An HTTP 404 is a tile the source does not have. A
    /// `file://` URL or a plain path reads a terrain directory on disk,
    /// where a file that is not there is a tile the source does not have.
    #[serde(rename = "tileURLTemplate")]
    pub tile_url_template: String,
    pub encoding: GroundReliefEncoding,
    /// The credit the terrain's license asks for, laid on the attribution
    /// line at the camera zooms the relief stands out of the plane at.
    /// `None` credits nothing, for a source whose credit the app states itself.
    pub credit: Option<String>,
}

/// How the country around the point the camera looks at is read as
/// mountains or a plain (`tiles.groundRelief.surroundings`): the relief's
/// heights are read on the CPU over a disc around the point, and the span
/// of them says how mountainous the country is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainSurroundingsSettings {
    /// The radius of the disc the heights are read over, in metres, at least 1.
    pub sample_radius_metres: f32,
    /// The span of heights up to which the country is a plain, in metres.
    pub plain_below_metres: f32,
    /// The span of heights from which the country is mountains, in metres.
    pub mountains_above_metres: f32,
    /// How long the reading takes to cover half the way to a new one, in seconds.
    pub smoothing_half_life: f64,
}

/// The ground relief (`tiles.groundRelief`, the web's
/// `GroundReliefSettings`): the flattened ground raised by the terrain
/// tiles of `source`.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundReliefSettings {
    /// Whether the flattened ground rises. False in the day's file.
    pub is_enabled: bool,
    /// Where the heights come from: Mapterhorn's open terrain in the day's file.
    pub source: ImmersiveMapTerrainSource,
    /// How much taller than the ground's real heights the relief is drawn.
    pub exaggeration: f32,
    /// The camera zoom the relief rises out of the plane at. Its floor is
    /// the tile zoom the ground is flattened from (`ground_relief_tile_zoom`).
    pub appear_zoom: f64,
    /// The camera zoom the relief collapses into the plane at.
    pub collapse_zoom: f64,
    /// Whether the relief collapses where the terrain source has no tile at
    /// the zoom the near ring reads it, under the point the camera looks at.
    pub collapses_where_terrain_is_missing: bool,
    /// How long the relief takes to rise and to collapse, in seconds.
    pub transition_seconds: f64,
    /// The coarsest terrain zoom a tile falls back to when the source has
    /// no terrain tile at its own zoom.
    pub minimum_source_zoom: i32,
    /// The zoom of the terrain tiles the camera flies over.
    pub camera_terrain_zoom: i32,
    /// The finest terrain zoom the ground's vertices rise by.
    pub displacement_maximum_zoom: i32,
    /// How many terrain tiles load at once, at least one.
    pub maximum_concurrent_loads: usize,
    /// How many bytes of terrain tiles the frame has stopped reading are
    /// kept for a frame that reads them again. 0 keeps nothing.
    pub released_cache_bytes: usize,
    /// The height in metres the camera keeps over a ridge under it.
    pub camera_clearance_metres: f32,
    /// Whether the mountains cast their shadows.
    pub casts_shadows: bool,
    pub surroundings: TerrainSurroundingsSettings,
}

/// The file's numbers are all doubles: the relief's settings as they are written.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GroundReliefRepr {
    is_enabled: bool,
    source: ImmersiveMapTerrainSource,
    exaggeration: f64,
    appear_zoom: f64,
    collapse_zoom: f64,
    collapses_where_terrain_is_missing: bool,
    transition_seconds: f64,
    minimum_source_zoom: f64,
    camera_terrain_zoom: f64,
    displacement_maximum_zoom: f64,
    maximum_concurrent_loads: f64,
    released_cache_bytes: f64,
    camera_clearance_metres: f64,
    casts_shadows: bool,
    surroundings: SurroundingsRepr,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SurroundingsRepr {
    sample_radius_metres: f64,
    plain_below_metres: f64,
    mountains_above_metres: f64,
    smoothing_half_life: f64,
}

impl From<GroundReliefRepr> for GroundReliefSettings {
    /// With the clamps of the web's and Swift's modifiers: at least one
    /// load, no negative zoom, time or size, a disc of a metre at least.
    fn from(repr: GroundReliefRepr) -> GroundReliefSettings {
        let whole = |value: f64| if value.is_finite() { value.max(0.0).trunc() } else { 0.0 };
        let surroundings = repr.surroundings;
        GroundReliefSettings {
            is_enabled: repr.is_enabled,
            source: repr.source,
            exaggeration: repr.exaggeration as f32,
            appear_zoom: repr.appear_zoom,
            collapse_zoom: repr.collapse_zoom,
            collapses_where_terrain_is_missing: repr.collapses_where_terrain_is_missing,
            transition_seconds: repr.transition_seconds.max(0.0),
            minimum_source_zoom: whole(repr.minimum_source_zoom) as i32,
            camera_terrain_zoom: whole(repr.camera_terrain_zoom) as i32,
            displacement_maximum_zoom: whole(repr.displacement_maximum_zoom) as i32,
            maximum_concurrent_loads: (whole(repr.maximum_concurrent_loads) as usize).max(1),
            released_cache_bytes: whole(repr.released_cache_bytes) as usize,
            camera_clearance_metres: repr.camera_clearance_metres as f32,
            casts_shadows: repr.casts_shadows,
            surroundings: TerrainSurroundingsSettings {
                sample_radius_metres: surroundings.sample_radius_metres.max(1.0) as f32,
                plain_below_metres: surroundings.plain_below_metres.max(0.0) as f32,
                mountains_above_metres: surroundings.mountains_above_metres.max(0.0) as f32,
                smoothing_half_life: surroundings.smoothing_half_life.max(0.0),
            },
        }
    }
}

/// The tile zoom the relief stands from (the web's `groundReliefTileZoom`):
/// the zoom of the frame's own tiles when the relief rises, the tiles
/// drawn as geometry on it, and the zoom the ground is flattened from and
/// a frame is on the terrain from. A tileset stopping short of it is
/// flattened from its deepest zoom.
pub fn ground_relief_tile_zoom(relief: &GroundReliefSettings, deepest_tile_zoom: i32) -> i32 {
    let zoom = if relief.appear_zoom.is_finite() { relief.appear_zoom.max(0.0).floor() as i32 } else { 0 };
    zoom.min(deepest_tile_zoom).max(0)
}

/// The tile zoom the workers parse the ground raised from
/// (`loader::ParseSettings::ground_relief_tile_zoom`), before the tileset's
/// deepest zoom bounds it: `None` with the relief off.
pub fn ground_relief_parse_tile_zoom(relief: &GroundReliefSettings) -> Option<i32> {
    relief.is_enabled.then(|| ground_relief_tile_zoom(relief, i32::MAX))
}

/// The credit of the terrain's source (the web's `groundReliefCredit`),
/// laid on the attribution line after the overview's while the relief is
/// on, at the camera zooms the relief stands out of the plane at, from
/// `appear_zoom` up to `collapse_zoom`. `None` when the relief is off,
/// never rises, or its source states no credit.
pub fn ground_relief_credit(relief: &GroundReliefSettings) -> Option<AttributionCredit> {
    let text = relief.source.credit.as_ref()?;
    if !relief.is_enabled || relief.appear_zoom.partial_cmp(&relief.collapse_zoom) != Some(std::cmp::Ordering::Less) {
        return None;
    }
    Some(AttributionCredit::in_zooms(text.clone(), relief.appear_zoom..relief.collapse_zoom))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_days_relief_is_mapterhorns_and_off() {
        let relief = crate::settings::day().ground_relief;
        assert!(!relief.is_enabled);
        assert_eq!(relief.source, ImmersiveMapTerrainSource { tile_url_template: "https://tiles.mapterhorn.com/{z}/{x}/{y}.webp".to_owned(), encoding: GroundReliefEncoding::Terrarium, credit: Some("© Mapterhorn".to_owned()) });
        assert_eq!((relief.exaggeration, relief.appear_zoom, relief.collapse_zoom, relief.transition_seconds), (1.0, 10.0, 13.7, 0.3));
        assert_eq!((relief.minimum_source_zoom, relief.camera_terrain_zoom, relief.displacement_maximum_zoom), (12, 10, 10));
        assert_eq!((relief.maximum_concurrent_loads, relief.released_cache_bytes), (4, 50 << 20));
        assert!(relief.collapses_where_terrain_is_missing && relief.casts_shadows);
        assert_eq!(relief.surroundings, TerrainSurroundingsSettings { sample_radius_metres: 4000.0, plain_below_metres: 150.0, mountains_above_metres: 600.0, smoothing_half_life: 0.5 });
    }

    #[test]
    fn the_style_shades_and_darkens_the_slopes_and_the_scene_has_the_mountains_air() {
        let day = crate::settings::day();
        let occlusion = &day.style.theme.terrain_occlusion;
        assert_eq!((occlusion.is_enabled, occlusion.radius_meters, occlusion.directions, occlusion.resolution), (true, 3000.0, 8, 128));
        assert!((day.style.theme.hillshade.intensity.value_f64(12.0) - 0.76).abs() < 1e-6);
        let mountains = day.scene.mountain_ground_fog.expect("the day has air over its mountains");
        assert!(mountains.is_enabled && mountains.heights_from_sea_level);
        assert_eq!(mountains.base_altitude_meters, 1500.0);
    }

    #[test]
    fn the_file_is_read_with_the_modifiers_clamps() {
        let day = map_style_file::presets::DAY_FILE;
        let read = |path: &str, value: &str| {
            let file = crate::settings::style_file_with(day, &[(path.to_owned(), value.to_owned())]).expect("the day's file changed");
            crate::settings::MapSettings::from_style_file(&file, "en").expect("read back").ground_relief
        };
        assert_eq!(read("tiles.groundRelief.maximumConcurrentLoads", "0").maximum_concurrent_loads, 1, "one load at least");
        assert_eq!(read("tiles.groundRelief.surroundings.sampleRadiusMetres", "0").surroundings.sample_radius_metres, 1.0, "a disc of a metre at least");
        assert_eq!(read("tiles.groundRelief.cameraTerrainZoom", "11.7").camera_terrain_zoom, 11, "a whole zoom");
    }

    #[test]
    fn the_relief_stands_from_its_tile_zoom_and_credits_its_source_where_it_stands() {
        let off = crate::settings::day().ground_relief;
        assert_eq!(ground_relief_credit(&off), None, "off, nothing of the terrain is drawn");
        let on = GroundReliefSettings { is_enabled: true, ..off };
        assert_eq!(ground_relief_credit(&on), Some(AttributionCredit::in_zooms("© Mapterhorn", 10.0..13.7)));
        assert_eq!(ground_relief_credit(&GroundReliefSettings { collapse_zoom: 9.0, ..on.clone() }), None, "it never rises");
        let silent = ImmersiveMapTerrainSource { credit: None, ..on.source.clone() };
        assert_eq!(ground_relief_credit(&GroundReliefSettings { source: silent, ..on.clone() }), None);
        assert_eq!(ground_relief_tile_zoom(&on, 15), 10);
        assert_eq!(ground_relief_tile_zoom(&GroundReliefSettings { appear_zoom: 11.9, ..on.clone() }, 15), 11);
        assert_eq!(ground_relief_tile_zoom(&GroundReliefSettings { appear_zoom: 14.0, ..on.clone() }, 12), 12, "a tileset stopping short of it");
        assert_eq!(ground_relief_tile_zoom(&GroundReliefSettings { appear_zoom: f64::NAN, ..on }, 12), 0);
    }
}
