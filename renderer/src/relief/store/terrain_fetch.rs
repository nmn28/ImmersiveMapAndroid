// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A terrain tile fetched and decoded on a tile worker (the web's
//! `terrain-fetch.ts`, the Swift `GroundReliefURLTerrainSource.heights(of:)`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};

use ground_relief::DecodeError;
use map_frame::planner::T;

use super::ground_relief_occlusion::{self, GroundReliefOcclusionKey};
use super::{GroundReliefHeights, GroundReliefTerrainResponse};
use crate::relief::settings::GroundReliefEncoding;
use crate::tiles::archive::{ArchiveError, http_agent};
use crate::tiles::cache::DiskCache;
use crate::tiles::source::Answer;

type Fetch = Box<dyn Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync>;

/// The URL of a terrain tile by a template with `{z}`, `{x}` and `{y}`
/// (the Swift `GroundReliefURLTerrainSource.url(for:)`).
pub fn terrain_tile_url(template: &str, tile: T) -> String {
    template.replace("{z}", &tile.z.to_string()).replace("{x}", &tile.x.to_string()).replace("{y}", &tile.y.to_string())
}

/// A terrain image decoded by its encoding (the core's `ground_relief`):
/// its heights as half floats, their range, and the tile's occlusion of the
/// sky under `occlusion`, computed here from the same halves the store
/// keeps. An image the decoder cannot read is an error.
pub fn decode_terrain_tile(bytes: &[u8], encoding: GroundReliefEncoding, tile: T, occlusion: GroundReliefOcclusionKey) -> Result<GroundReliefHeights, DecodeError> {
    let heights = ground_relief::decode(bytes, encoding.decoder())?;
    let halves = ground_relief::halves(&heights.metres);
    let (min_metres, max_metres) = ground_relief::height_range(&heights.metres);
    let size = heights.size;
    let bytes = occlusion.computes().then(|| ground_relief_occlusion::compute(&halves, size, ground_relief_occlusion::metres_per_texel(tile, size), &occlusion));
    Ok(GroundReliefHeights { size, halves, min_metres, max_metres, occlusion_key: occlusion, occlusion: bytes })
}

/// Fetches and decodes the terrain tiles of a source on a tile worker: an
/// HTTP 404, a file that is not there, or an image the decoder cannot read
/// is a tile the source does not have (`Missing`, the last logged once a
/// source). A request that does not arrive, or any other status than 2xx
/// and 404, is an error, and the store tries again later.
///
/// A template of `file://` or of a plain path reads a terrain directory on
/// disk. A template over HTTP is fetched with the map's HTTP client, without
/// the map's tile request headers, which are their host's, and the images
/// are kept in the map's disk cache, read before the network.
pub struct TerrainFetch {
    template: String,
    encoding: GroundReliefEncoding,
    fetch: Fetch,
    /// What the source's images are kept on disk under, `None` for a source on disk itself.
    cache_name: Option<String>,
    reported: AtomicBool,
}

impl TerrainFetch {
    /// The terrain at `template`, over HTTP or on disk.
    pub fn new(template: impl Into<String>, encoding: GroundReliefEncoding) -> TerrainFetch {
        let template = template.into();
        if is_on_disk(&template) {
            return TerrainFetch::with_fetch(template, encoding, false, |path| {
                let path = path.strip_prefix("file://").unwrap_or(path);
                match std::fs::read(path) {
                    Ok(body) => Ok(Answer { status: 200, retry_after: None, etag: None, body }),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Answer { status: 404, retry_after: None, etag: None, body: Vec::new() }),
                    Err(error) => Err(ArchiveError::Unreachable(format!("{path}: {error}"))),
                }
            });
        }
        let agent = http_agent();
        TerrainFetch::with_fetch(template, encoding, true, move |url| {
            let unreachable = |error: String| ArchiveError::Unreachable(error);
            let mut response = agent.get(url).config().http_status_as_error(false).build().call().map_err(|error| unreachable(error.to_string()))?;
            let status = response.status().as_u16();
            let mut body = Vec::new();
            if (200..300).contains(&status) {
                response.body_mut().as_reader().read_to_end(&mut body).map_err(|error| unreachable(error.to_string()))?;
            }
            Ok(Answer { status, retry_after: None, etag: None, body })
        })
    }

    /// The same with the answers from `fetch`, which a test gives, the
    /// images kept on disk when `keeps_on_disk` says and there is a cache.
    pub fn with_fetch(template: impl Into<String>, encoding: GroundReliefEncoding, keeps_on_disk: bool, fetch: impl Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync + 'static) -> TerrainFetch {
        let template = template.into();
        let cache_name = keeps_on_disk.then(|| {
            let mut hasher = DefaultHasher::new();
            template.hash(&mut hasher);
            format!("terrain-{:016x}", hasher.finish())
        });
        TerrainFetch { template, encoding, fetch: Box::new(fetch), cache_name, reported: AtomicBool::new(false) }
    }

    pub fn template(&self) -> &str {
        &self.template
    }

    pub fn encoding(&self) -> GroundReliefEncoding {
        self.encoding
    }

    /// Whether an image of the source could not be decoded, which was logged.
    pub fn reported_undecodable(&self) -> bool {
        self.reported.load(Ordering::Relaxed)
    }

    /// A tile's heights, with its occlusion under `occlusion`, read from
    /// `cache` before the source when it is there. On a tile worker.
    pub fn heights(&self, tile: T, occlusion: GroundReliefOcclusionKey, cache: Option<&DiskCache>) -> Result<GroundReliefTerrainResponse, ArchiveError> {
        let cached = cache.zip(self.cache_name.as_ref()).map(|(cache, name)| (cache, format!("{name}-{}-{}-{}", tile.z, tile.x, tile.y)));
        // A file that does not decode is fetched again.
        if let Some((cache, name)) = &cached
            && let Some(bytes) = cache.get_named(name)
            && let Ok(heights) = decode_terrain_tile(&bytes, self.encoding, tile, occlusion)
        {
            return Ok(GroundReliefTerrainResponse::Heights(heights));
        }
        let url = terrain_tile_url(&self.template, tile);
        let answer = (self.fetch)(&url)?;
        match answer.status {
            404 => return Ok(GroundReliefTerrainResponse::Missing),
            200..300 => {}
            status => return Err(ArchiveError::Refused { status, retry_after: answer.retry_after, what: format!("terrain tile {}/{}/{}: HTTP {status}", tile.z, tile.x, tile.y) }),
        }
        match decode_terrain_tile(&answer.body, self.encoding, tile, occlusion) {
            Ok(heights) => {
                if let Some((cache, name)) = &cached {
                    cache.put_named(name, &answer.body);
                }
                Ok(GroundReliefTerrainResponse::Heights(heights))
            }
            Err(error) => {
                if !self.reported.swap(true, Ordering::Relaxed) {
                    log::warn!("terrain tile {}/{}/{} cannot be decoded ({error}). Check that the terrain source serves images in its encoding.", tile.z, tile.x, tile.y);
                }
                Ok(GroundReliefTerrainResponse::Missing)
            }
        }
    }
}

/// Whether a template names files on disk: a `file://` URL, or one with no scheme.
fn is_on_disk(template: &str) -> bool {
    template.starts_with("file://") || !template.contains("://")
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::relief::testing::terrarium_png;

    const TILE: T = T { z: 4, x: 3, y: 5 };
    const NONE: GroundReliefOcclusionKey = GroundReliefOcclusionKey { radius_metres: 0.0, directions: 8, resolution: 0 };

    fn answering(status: u16, body: Vec<u8>) -> impl Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync + 'static {
        move |_| Ok(Answer { status, retry_after: None, etag: None, body: body.clone() })
    }

    #[test]
    fn the_template_takes_the_tiles_address() {
        assert_eq!(terrain_tile_url("https://terrain.example/{z}/{x}/{y}.png", TILE), "https://terrain.example/4/3/5.png");
        assert!(is_on_disk("file:///data/terrain/{z}-{x}-{y}.webp") && is_on_disk("/data/terrain/{z}.webp") && !is_on_disk("https://t.example/{z}"));
    }

    #[test]
    fn the_bytes_of_a_2xx_answer_are_decoded_by_the_sources_encoding() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        let png = terrarium_png(4, 1000);
        let fetch = TerrainFetch::with_fetch("https://t.example/{z}/{x}/{y}.png", GroundReliefEncoding::Terrarium, false, move |url| {
            log.lock().expect("not poisoned").push(url.to_owned());
            Ok(Answer { status: 200, retry_after: None, etag: None, body: png.clone() })
        });
        let key = GroundReliefOcclusionKey::new(3000.0, 8, 16);
        let Ok(GroundReliefTerrainResponse::Heights(heights)) = fetch.heights(TILE, key, None) else { panic!("heights") };
        assert_eq!((heights.size, heights.min_metres, heights.max_metres), (4, 1000.0, 1000.0));
        assert_eq!(heights.halves, vec![ground_relief::f16_bits(1000.0); 16]);
        assert_eq!((heights.occlusion_key, heights.occlusion), (key, Some(vec![0; 256])), "level ground, open to the sky");
        assert_eq!(*asked.lock().expect("not poisoned"), ["https://t.example/4/3/5.png"]);
        let Ok(GroundReliefTerrainResponse::Heights(heights)) = TerrainFetch::with_fetch("t/{z}", GroundReliefEncoding::Mapbox, false, answering(204, terrarium_png(2, 0))).heights(TILE, NONE, None) else { panic!("heights") };
        assert_eq!(heights.occlusion, None, "a key that computes nothing");
        assert!(heights.min_metres != 0.0, "decoded as Mapbox");
    }

    #[test]
    fn a_404_is_a_tile_the_source_does_not_have_and_another_status_is_tried_again() {
        let fetch = |status| TerrainFetch::with_fetch("https://t.example/{z}", GroundReliefEncoding::Terrarium, false, answering(status, Vec::new()));
        assert!(matches!(fetch(404).heights(TILE, NONE, None), Ok(GroundReliefTerrainResponse::Missing)));
        for status in [301, 403, 429, 500, 503] {
            assert!(matches!(fetch(status).heights(TILE, NONE, None), Err(ArchiveError::Refused { status: refused, .. }) if refused == status), "{status}");
        }
        let unreachable = TerrainFetch::with_fetch("https://t.example/{z}", GroundReliefEncoding::Terrarium, false, |_| Err(ArchiveError::Unreachable("offline".to_owned())));
        assert_eq!(unreachable.heights(TILE, NONE, None).err(), Some(ArchiveError::Unreachable("offline".to_owned())));
    }

    #[test]
    fn an_image_that_does_not_decode_is_a_missing_tile_said_once_a_source() {
        let fetch = TerrainFetch::with_fetch("https://t.example/{z}", GroundReliefEncoding::Terrarium, false, answering(200, b"not an image".to_vec()));
        assert!(!fetch.reported_undecodable());
        for _ in 0..3 {
            assert!(matches!(fetch.heights(TILE, NONE, None), Ok(GroundReliefTerrainResponse::Missing)));
        }
        assert!(fetch.reported_undecodable());
    }

    #[test]
    fn a_directory_on_disk_has_its_files_and_misses_the_rest() {
        let root = std::env::temp_dir().join(format!("immersivemap-terrain-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("a folder");
        std::fs::write(root.join("4-3-5.png"), terrarium_png(2, 300)).expect("a tile");
        for template in [format!("{}/{{z}}-{{x}}-{{y}}.png", root.display()), format!("file://{}/{{z}}-{{x}}-{{y}}.png", root.display())] {
            let fetch = TerrainFetch::new(template, GroundReliefEncoding::Terrarium);
            assert!(matches!(fetch.heights(TILE, NONE, None), Ok(GroundReliefTerrainResponse::Heights(heights)) if heights.max_metres == 300.0));
            assert!(matches!(fetch.heights(T { z: 4, x: 3, y: 6 }, NONE, None), Ok(GroundReliefTerrainResponse::Missing)));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_images_are_kept_in_the_disk_cache_and_read_before_the_network() {
        let root = std::env::temp_dir().join(format!("immersivemap-terrain-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = DiskCache::open(&root, "the map's tiles", 1 << 20, std::time::Duration::from_secs(86_400), false).expect("a cache");
        let fetches = Arc::new(Mutex::new(0));
        let count = fetches.clone();
        let png = terrarium_png(2, 700);
        let fetch = TerrainFetch::with_fetch("https://t.example/{z}/{x}/{y}.png", GroundReliefEncoding::Terrarium, true, move |_| {
            *count.lock().expect("not poisoned") += 1;
            Ok(Answer { status: 200, retry_after: None, etag: None, body: png.clone() })
        });
        for _ in 0..2 {
            assert!(matches!(fetch.heights(TILE, NONE, Some(&cache)), Ok(GroundReliefTerrainResponse::Heights(heights)) if heights.max_metres == 700.0));
        }
        assert_eq!(*fetches.lock().expect("not poisoned"), 1, "the second from the disk");
        let _ = std::fs::remove_dir_all(&root);
    }
}
