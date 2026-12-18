// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief's terrain loaded end to end without a GPU: a store
//! over the fixtures' terrain directory asks for the tiles of zoom 12, the
//! tile workers read, decode and occlude them, the store welds them, and
//! the heights read back where the Matterhorn and Zermatt are. CI has no
//! fixtures: that test returns early there. And the terrain's credit on the
//! attribution line.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use map_frame::planner::T;
use map_renderer::{AttributionSettings, GroundReliefSettings, MapSettings, TileSettings};
use map_renderer::relief::settings::{GroundReliefEncoding, ImmersiveMapTerrainSource};
use map_renderer::relief::store::{GroundReliefOcclusionKey, GroundReliefStore, GroundReliefTextures, GroundReliefURLTerrainSource};
use map_renderer::tiles::archive::ArchiveError;
use map_renderer::tiles::loader::{ParseSettings, TileLoader};
use map_renderer::tiles::source::{Answer, TileAddresses, TileSource};

/// The fixtures' terrain directory, `terrain/` of the fixtures `FIXTURES`
/// names, else of ImmersiveMap Web's checkout beside this one.
fn fixture_terrain() -> Option<PathBuf> {
    let root = std::env::var_os("FIXTURES").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ImmersiveMapWeb/fixtures"));
    let path = root.join("terrain");
    path.join("12-2135-1457.webp").is_file().then_some(path)
}

/// Textures as the bytes they were made of: the heights' texels as the GPU would hold them, and the occlusions'.
#[derive(Default)]
struct Textures {
    heights: Vec<(usize, Vec<u16>)>,
    occlusions: Vec<Vec<u8>>,
    writes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Texture {
    Heights(usize),
    Occlusion(usize),
}

impl GroundReliefTextures for Textures {
    type Texture = Texture;

    fn heights(&mut self, size: usize, halves: &[u16]) -> Option<Texture> {
        self.heights.push((size, halves.to_vec()));
        Some(Texture::Heights(self.heights.len() - 1))
    }

    fn write_heights(&mut self, texture: &Texture, x: usize, y: usize, width: usize, height: usize, values: &[u16]) {
        let Texture::Heights(index) = *texture else { panic!("a weld into an occlusion") };
        let (size, texels) = &mut self.heights[index];
        for row in 0..height {
            texels[(y + row) * *size + x..(y + row) * *size + x + width].copy_from_slice(&values[row * width..(row + 1) * width]);
        }
        self.writes += 1;
    }

    fn occlusion(&mut self, resolution: usize, bytes: &[u8]) -> Option<Texture> {
        assert_eq!(bytes.len(), resolution * resolution);
        self.occlusions.push(bytes.to_vec());
        Some(Texture::Occlusion(self.occlusions.len() - 1))
    }

    fn release(&mut self, _: Texture) {}
}

/// A point's place in the world, normalized mercator, x east and y south.
fn world(latitude: f64, longitude: f64) -> [f64; 2] {
    let sin = latitude.to_radians().sin();
    [(longitude + 180.0) / 360.0, 0.5 - ((1.0 + sin) / (1.0 - sin)).ln() / (4.0 * std::f64::consts::PI)]
}

#[test]
fn the_terrain_of_zermatt_loads_on_the_workers_and_welds() {
    let Some(terrain) = fixture_terrain() else { return };
    let day = MapSettings::day("en");
    // The workers' map tiles come from nowhere: this loader runs the terrain's jobs alone.
    let nowhere = TileSource::Addresses(TileAddresses::with_fetch("", 0, |_, _| Err::<Answer, _>(ArchiveError::Unreachable("no map tiles here".to_owned()))));
    let parse = ParseSettings { style: day.style.clone(), labels: day.labels.clone(), trees_maximum_per_tile: 0, ground_flattening: day.ground_flattening.clone(), ground_relief_tile_zoom: None };
    let loader = TileLoader::without_gpu(nowhere, None, 3, parse);
    let source = ImmersiveMapTerrainSource { tile_url_template: format!("{}/{{z}}-{{x}}-{{y}}.webp", terrain.display()), encoding: GroundReliefEncoding::Terrarium, credit: None };
    let relief = &day.ground_relief;
    assert_eq!(relief.minimum_source_zoom, 12);
    let key = GroundReliefOcclusionKey::of_style(&day.style.theme.terrain_occlusion);
    let mut store = GroundReliefStore::new(relief, GroundReliefURLTerrainSource::new(&source, loader.jobs()), Textures::default(), key);

    let tiles: Vec<T> = (1456..=1458).flat_map(|y| (2134..=2136).map(move |x| T { z: 12, x, y })).collect();
    let started = Instant::now();
    loop {
        let now = started.elapsed().as_secs_f64();
        store.request_tiles(&tiles, now);
        store.take_landed(now);
        if store.status().wanted_resident_count == tiles.len() {
            break;
        }
        assert!(store.status().loading_count <= relief.maximum_concurrent_loads, "no more loads at once than the settings allow");
        assert!(started.elapsed() < Duration::from_secs(120), "the terrain loads: {:?}", store.status());
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!store.is_busy(), "nothing left on its way");
    assert_eq!(store.status().missing_count, 0, "every tile of the fixtures is there");
    assert!(store.apply_pending_welds(), "the neighbours welded");
    assert!(store.textures().writes > 0, "and their textures with them");

    let height = |latitude: f64, longitude: f64| {
        let [x, y] = world(latitude, longitude);
        let (tx, ty) = (x * 4096.0, y * 4096.0);
        let tile = T { z: 12, x: tx.floor() as i32, y: ty.floor() as i32 };
        let (terrain, _) = store.terrain(tile).unwrap_or_else(|| panic!("{tile:?} is in"));
        terrain.metres_at_texture_uv(tx.fract(), ty.fract())
    };
    let summit = height(45.9766, 7.6585);
    assert!((4300.0..4520.0).contains(&summit), "the Matterhorn's summit, about 4478 m: {summit}");
    let valley = height(46.02, 7.75);
    assert!((1450.0..1800.0).contains(&valley), "Zermatt's valley, about 1600 m: {valley}");
    let range = store.height_range_metres().expect("tiles in");
    assert!(range.upper_bound >= summit as f32 && range.upper_bound < 4700.0 && range.lower_bound < valley as f32, "{range:?}");

    // No step across a welded edge: a tile's last column is its east
    // neighbour's first, and its last row its south neighbour's first.
    for tile in &tiles {
        let (west, _) = store.terrain(*tile).expect("in");
        for (neighbour, across) in [(T { x: tile.x + 1, ..*tile }, true), (T { y: tile.y + 1, ..*tile }, false)] {
            let Some((east, _)) = store.terrain(neighbour) else { continue };
            for step in 0..=32 {
                let along = step as f64 / 32.0;
                let (here, there) = if across { (west.metres_at_texture_uv(1.0, along), east.metres_at_texture_uv(0.0, along)) } else { (west.metres_at_texture_uv(along, 1.0), east.metres_at_texture_uv(along, 0.0)) };
                assert_eq!(here, there, "{tile:?} and {neighbour:?} meet at {along}");
            }
        }
    }

    // The occlusion of the sky, computed on the workers with the decode: the valleys lose some of it.
    let occluded = store.terrain(tiles[4]).and_then(|(_, occlusion)| occlusion.copied()).expect("the day's style computes one");
    let Texture::Occlusion(index) = occluded else { panic!("an occlusion") };
    let bytes = &store.textures().occlusions[index];
    assert_eq!(bytes.len(), 128 * 128);
    assert!(bytes.iter().any(|&byte| byte > 60), "a valley among the Alps sees less of the sky");
    assert!(bytes.iter().any(|&byte| byte < 10), "and a ridge sees all of it");
}

#[test]
fn the_terrains_credit_shows_at_the_zooms_the_relief_stands_at() {
    let base = TileSettings::new(None);
    let file = MapSettings::day("en");
    let plain = MapSettings { attribution: AttributionSettings { shows_engine_credit: false, ..file.attribution.clone() }, ..file.clone() };
    let shown = |relief: &GroundReliefSettings, zoom: f64| {
        let attribution = base.resolved_attribution(&MapSettings { ground_relief: relief.clone(), ..plain.clone() });
        attribution.credits_at_zoom(Some(zoom)).iter().map(|credit| credit.text.clone()).collect::<Vec<_>>()
    };
    let off = &file.ground_relief;
    assert_eq!(shown(off, 12.0), ["© OpenStreetMap"], "off in the day's file: nothing of the terrain is drawn");
    let on = GroundReliefSettings { is_enabled: true, ..off.clone() };
    assert_eq!(shown(&on, 9.9), ["© OpenStreetMap"], "below the relief's zooms");
    assert_eq!(shown(&on, 10.0), ["© OpenStreetMap", "© Mapterhorn"]);
    assert_eq!(shown(&on, 13.69), ["© OpenStreetMap", "© Mapterhorn"]);
    assert_eq!(shown(&on, 13.7), ["© OpenStreetMap"], "collapsed into the plane");
    let silent = GroundReliefSettings { source: ImmersiveMapTerrainSource { credit: None, ..on.source.clone() }, ..on.clone() };
    assert_eq!(shown(&silent, 12.0), ["© OpenStreetMap"], "a source whose credit the app states itself");
}

#[test]
fn the_store_over_the_workers_moves_to_the_render_thread() {
    fn sendable<V: Send>() {}
    sendable::<GroundReliefStore<Textures, GroundReliefURLTerrainSource>>();
}
