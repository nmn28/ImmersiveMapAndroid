// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Complete Android Vulkan Endure subsystem mirroring Swift `ImmersiveMap/Endure/`
//! and Core `map-render/src/endure/`:
//! - Procedural buildings (`endure/endure-buildings.wgsl`), strict v2 14-float validation
//! - Pack-building kit instancing (`endure/endure-kit-tiles.wgsl`) + IMKT v1/v2 pack & chunk decoders
//! - Instanced environmental props (`endure/endure-kits.wgsl`) + live footprint suppression
//! - Ground water & pool coping (`endure/endure-water.wgsl`)
//! - Volumetric weather: precip, clouds, lightning (`endure/endure-weather.wgsl`)
//! - 3D draped routes & volumes (`endure/endure-overlays.wgsl`)
//! - 2D GPU pins, clustering & user location (`endure/endure-pins-2d.wgsl`)
//! - 2D vector layers (`endure/endure-2d-overlays.wgsl`), raster overlays (`endure/endure-raster-overlay.wgsl`), MVT routes
//! - Optional emissive bloom / post-processing (`endure/endure-post.wgsl`)

pub mod buildings;
pub mod geometry;
pub mod immkit;
pub mod kits;
pub mod overlays;
pub mod picking;
pub mod post;
pub mod types;
pub mod water;
pub mod weather;

pub use buildings::EndureWorldSubsystem;
pub use geometry::{
    EndureReliefFrame, SurfaceProjection, build_cloud_dome_mesh, build_draped_route_mesh,
    build_overlay_volume_mesh, compute_vertex_aabb, flat_world_to_geo, geo_to_flat_world,
    geo_to_flat_world_relief, instance_world_matrix_with_ground,
    is_prop_suppressed_by_model_footprints, kit_density_share, kit_thinned_count,
    mercator_tile_size_meters, parse_endure_tile_key, point_in_ring, point_to_segment_distance_2d,
    tile_local_model_matrix, tile_uv_to_geo, validate_procedural_building_buffer,
};
pub use immkit::{
    IMMKIT_CODEC_DEFLATE_RAW, IMMKIT_CODEC_RAW, ImmKitContents, ImmKitModuleEntry,
    ImmKitModuleInput, ImmKitPack, ImmKitV2DirEntry, ImmKitV2Directory, ImmKitV2Header,
    decode_immkit_v2_chunk, fnv1a_64, parse_immkit_v2_directory_json, parse_immkit_v2_header_json,
    validate_immkit_v2_raw_payload, write_immkit, write_immkit_v2, write_immkit_v2_with_codec,
};
pub use overlays::{cluster_points_2d, compute_raster_zoom_opacity, route_activity_color};
pub use picking::{
    lookup_span_osm_id_in_tile, ray_aabb_intersect, ray_triangle_intersect,
    raycast_building_tile_local_with_lifts_and_ordinal, resolve_procedural_span_osm_id,
    unproject_screen_ray,
};
pub use post::EndurePost;
pub use types::{
    DEFAULT_KIT_MESH_BUDGET_BYTES, DEFAULT_PRECIP_PARTICLE_COUNT, ENDURE_BUILDING_CAMERA_BYTES,
    ENDURE_BUILDING_RELIEF_UNIFORM_BYTES, ENDURE_BUILDING_TILE_BYTES,
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_BUILDING_VERTEX_STRIDE, ENDURE_ENVIRONMENT_UNIFORM_BYTES,
    ENDURE_FLAG_HIGHLIGHTED, ENDURE_FLAG_LANDMARK, ENDURE_FLAG_MIRRORED, ENDURE_FLAG_NIGHT_LIT,
    ENDURE_FLAG_WIND_ENABLED, ENDURE_INSTANCE_BYTES, ENDURE_KIT_CAMERA_BYTES,
    ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_INSTANCE_STRIDE, ENDURE_KIT_TILE_SLOT_BYTES,
    ENDURE_KIT_TILE_VERTEX_FLOATS, ENDURE_KIT_TILE_VERTEX_STRIDE, ENDURE_KIT_VERTEX_FLOATS,
    ENDURE_KIT_VERTEX_STRIDE, ENDURE_OVERLAY_CAMERA_BYTES, ENDURE_POST_UNIFORM_BYTES,
    ENDURE_SURFACE_RELIEF_UNIFORM_BYTES, ENDURE_WATER_CAMERA_BYTES, ENDURE_WATER_VERTEX_FLOATS,
    ENDURE_WATER_VERTEX_STRIDE, ENDURE_WEATHER_CAMERA_BYTES, EndureBuildingStats, EndureCircle2D,
    EndureDrapedRoute, EndureEnvironmentConfig, EndureGpuStats, EndureInstanceInput,
    EndureKitBuildingPickSpan, EndureLightningBolt, EndureLightningSegment, EndureMvtRouteHit,
    EndureMvtRouteOverlayConfig, EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind,
    EndurePickResult, EndurePin2D, EndurePolygon2D, EndurePolyline2D, EndurePrecipSpecies,
    EndureRasterOverlayConfig, EndureUserLocation2D, EndureVector2DHit, EndureVector2DKind,
    EndureWeatherConfig, KIT_FULL_DENSITY_ZOOM, KIT_MAX_DRAW_DISTANCE_METRES, KIT_MINIMUM_ZOOM,
    KitTileRange, parse_kit_tile_ranges_json, string_id_to_u64,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles::hidden_buildings::ArchiveModelFootprint;
    use crate::tiles::trees::filter_tree_instances_against_footprints;

    fn assert_wgsl_struct_size(shader_path: &str, struct_name: &str, expected_bytes: u64) {
        let source = map_shaders::module(shader_path).unwrap_or_else(|e| panic!("missing shader {shader_path}: {e}"));
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("parse failed for {shader_path}: {e}"));
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(struct_name))
            .unwrap_or_else(|| panic!("missing struct {struct_name} in {shader_path}"));
        let naga::TypeInner::Struct { span, .. } = &ty.inner else { panic!("{struct_name} not struct") };
        assert_eq!(u64::from(*span), expected_bytes, "struct {struct_name} in {shader_path} byte size mismatch");
    }

    #[test]
    fn all_endure_wgsl_uniform_layouts_match_shaders_exactly() {
        assert_wgsl_struct_size("endure/endure-buildings.wgsl", "EndureBuildingCamera", ENDURE_BUILDING_CAMERA_BYTES);
        assert_wgsl_struct_size("endure/endure-buildings.wgsl", "EndureBuildingTile", ENDURE_BUILDING_TILE_BYTES);
        assert_wgsl_struct_size("endure/endure-buildings.wgsl", "EndureReliefLiftUniform", ENDURE_BUILDING_RELIEF_UNIFORM_BYTES);
        assert_wgsl_struct_size("endure/endure-buildings.wgsl", "EndureEnvironmentUniform", ENDURE_ENVIRONMENT_UNIFORM_BYTES);

        assert_wgsl_struct_size("endure/endure-kit-tiles.wgsl", "EndureBuildingCamera", ENDURE_KIT_CAMERA_BYTES);
        assert_wgsl_struct_size("endure/endure-kit-tiles.wgsl", "EndureKitTile", ENDURE_BUILDING_TILE_BYTES);
        assert_wgsl_struct_size("endure/endure-kit-tiles.wgsl", "EndureKitReliefUniform", ENDURE_SURFACE_RELIEF_UNIFORM_BYTES);

        assert_wgsl_struct_size("endure/endure-kits.wgsl", "EndureKitCamera", ENDURE_KIT_CAMERA_BYTES);
        assert_wgsl_struct_size("endure/endure-kits.wgsl", "EndureInstance", ENDURE_INSTANCE_BYTES);

        assert_wgsl_struct_size("endure/endure-water.wgsl", "EndureWaterCamera", ENDURE_WATER_CAMERA_BYTES);
        assert_wgsl_struct_size("endure/endure-water.wgsl", "EndureWaterTile", ENDURE_BUILDING_TILE_BYTES);
        assert_wgsl_struct_size("endure/endure-water.wgsl", "EndureWaterReliefUniform", ENDURE_SURFACE_RELIEF_UNIFORM_BYTES);

        assert_wgsl_struct_size("endure/endure-weather.wgsl", "EndureWeatherCamera", ENDURE_WEATHER_CAMERA_BYTES);
        assert_wgsl_struct_size("endure/endure-overlays.wgsl", "EndureOverlayCamera", ENDURE_OVERLAY_CAMERA_BYTES);
        assert_wgsl_struct_size("endure/endure-pins-2d.wgsl", "Pins2DUniforms", 32);
        assert_wgsl_struct_size("endure/endure-pins-2d.wgsl", "Pin2DInstance", 64);
        assert_wgsl_struct_size("endure/endure-2d-overlays.wgsl", "Overlay2DUniforms", 80);
        assert_wgsl_struct_size("endure/endure-raster-overlay.wgsl", "RasterOverlayUniforms", 80);
        assert_wgsl_struct_size("endure/endure-post.wgsl", "EndurePostUniform", ENDURE_POST_UNIFORM_BYTES);
    }

    #[test]
    fn immkit_v1_and_v2_roundtrip_and_json_parsing() {
        let verts: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.2,
            2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.2,
            0.0, 2.0, 4.0, 0.0, 0.0, 1.0, 0.1, 0.8,
        ];
        let input = [ImmKitModuleInput::from_geometry("wall_a", &verts, &[0, 1, 2], &[0, 2, 1])];
        let v1_bytes = write_immkit(&input);
        let pack = ImmKitPack::from_bytes(v1_bytes).expect("v1 parse");
        assert_eq!(pack.contents.len(), 1);
        assert!(pack.contents.get("wall_a").is_some());

        let v2_bytes = write_immkit_v2(&input);
        let hdr_json = parse_immkit_v2_header_json(&v2_bytes).expect("v2 header json");
        assert!(hdr_json.contains("\"version\":2"));
        let dir_json = parse_immkit_v2_directory_json(&v2_bytes).expect("v2 dir json");
        assert!(dir_json.contains("\"wall_a\""));

        let dir = ImmKitV2Directory::read(&v2_bytes).expect("v2 dir");
        let entry = dir.get("wall_a").expect("wall_a entry");
        let chunk = dir.chunk_bytes(&v2_bytes, entry).expect("chunk slice");
        let raw = decode_immkit_v2_chunk(entry.vertex_count, entry.std_index_count, entry.night_index_count, entry.module_codec, chunk).expect("decode chunk");
        assert_eq!(raw.len(), entry.uncompressed_bytes as usize);
    }

    #[test]
    fn strict_v2_buffer_validation_rejects_v1_loudly_and_accepts_v2() {
        let v2 = vec![0.0f32; 3 * ENDURE_BUILDING_VERTEX_FLOATS];
        assert!(validate_procedural_building_buffer(&v2, &[0, 1, 2], &[]).is_ok());

        let v1 = vec![0.0f32; 3 * 12];
        let err = validate_procedural_building_buffer(&v1, &[0, 1, 2], &[]).unwrap_err();
        assert!(err.contains("legacy v1 12-float"), "unexpected error: {err}");

        let v1_ambig = vec![0.0f32; 84];
        let err2 = validate_procedural_building_buffer(&v1_ambig, &[0, 1, 6], &[]).unwrap_err();
        assert!(err2.contains("out of bounds") && err2.contains("legacy v1"), "unexpected error: {err2}");
    }

    #[test]
    fn tree_and_prop_suppression_inside_archive_model_footprint_and_restore_on_unload() {
        let fp = ArchiveModelFootprint::from_model_tile_bounds(15, 16382, 10896, [1000.0, 1000.0, 0.0], [3000.0, 3000.0, 600.0]).expect("valid footprint");
        let make_tree = |tx: f32, ty: f32| -> [u8; 16] {
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&tx.to_le_bytes());
            b[4..8].copy_from_slice(&ty.to_le_bytes());
            b[8..12].copy_from_slice(&10.0f32.to_le_bytes());
            b[12..16].copy_from_slice(&1u32.to_le_bytes());
            b
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(&make_tree(200.0, 200.0));
        raw.extend_from_slice(&make_tree(2000.0, 2000.0));
        raw.extend_from_slice(&make_tree(3800.0, 3800.0));

        let (filtered, kept_count, _) = filter_tree_instances_against_footprints(15, 16382, 10896, &raw, 3, &[], &[fp]).expect("should suppress interior tree");
        assert_eq!(kept_count, 2);
        assert_eq!(filtered.len(), 32);

        assert!(filter_tree_instances_against_footprints(15, 16382, 10896, &raw, 3, &[], &[]).is_none());

        let center_nx = (fp.min_x + fp.max_x) * 0.5;
        let center_ny = (fp.min_y + fp.max_y) * 0.5;
        let center_lng = map_geo::projection::longitude_from_normalized_world_x(center_nx).to_degrees();
        let center_lat = map_geo::projection::latitude_from_normalized_world_y(center_ny).to_degrees();
        assert!(is_prop_suppressed_by_model_footprints(center_lng, center_lat, 5.0, false, &[fp]));
        assert!(!is_prop_suppressed_by_model_footprints(center_lng, center_lat, 5.0, true, &[fp]));
        assert!(!is_prop_suppressed_by_model_footprints(center_lng + 0.05, center_lat, 5.0, false, &[fp]));
    }

    #[test]
    fn procedural_span_osm_id_resolution_matches_ordinal_seed_and_aabb() {
        let spans = vec![
            EndureKitBuildingPickSpan { osm_id: 232715627, seed: 0.42, min_x: 10.0, min_y: 20.0, min_z: 0.0, max_x: 30.0, max_y: 40.0, max_z: 12.0 },
            EndureKitBuildingPickSpan { osm_id: 104599984, seed: 0.77, min_x: 50.0, min_y: 60.0, min_z: 0.0, max_x: 70.0, max_y: 80.0, max_z: 15.0 },
        ];
        assert_eq!(resolve_procedural_span_osm_id(&spans, 0, 0.42, [0.0, 0.0]), Some(232715627));
        assert_eq!(resolve_procedural_span_osm_id(&spans, 99, 0.77, [0.0, 0.0]), Some(104599984));
        assert_eq!(resolve_procedural_span_osm_id(&spans, 99, 0.0, [60.0, 70.0]), Some(104599984));
    }

    #[test]
    fn prop_density_share_and_prefix_thinning_match_all_four_tiers() {
        use super::geometry::{prop_density_share, prop_thinned_count, resolve_prop_max_distance_m};

        // Small scatter (<= 160m): z15.2..16.8 -> 0.30..1.0
        assert_eq!(prop_density_share(120.0, 15.19), 0.0);
        assert!((prop_density_share(120.0, 15.2) - 0.30).abs() < 1e-5);
        assert!((prop_density_share(160.0, 16.0) - 0.65).abs() < 1e-5);
        assert!((prop_density_share(160.0, 16.8) - 1.0).abs() < 1e-5);

        // Medium props (160..=320m): z14.5..16.2 -> 0.35..1.0
        assert_eq!(prop_density_share(240.0, 14.49), 0.0);
        assert!((prop_density_share(240.0, 14.5) - 0.35).abs() < 1e-5);
        assert!((prop_density_share(320.0, 16.2) - 1.0).abs() < 1e-5);

        // Trees / large props (320..=700m): z13.5..15.5 -> 0.40..1.0
        assert_eq!(prop_density_share(600.0, 13.49), 0.0);
        assert!((prop_density_share(600.0, 13.5) - 0.40).abs() < 1e-5);
        assert!((prop_density_share(600.0, 14.5) - 0.70).abs() < 1e-5);
        assert!((prop_density_share(700.0, 15.5) - 1.0).abs() < 1e-5);

        // Landmarks (> 700m): never thinned
        assert_eq!(prop_density_share(4500.0, 8.0), 1.0);
        assert_eq!(prop_density_share(701.0, 11.0), 1.0);

        // Priority prefix slicing
        assert_eq!(prop_thinned_count(100, 0.0), 0);
        assert_eq!(prop_thinned_count(100, 0.30), 30);
        assert_eq!(prop_thinned_count(10, 0.35), 4);
        assert_eq!(prop_thinned_count(1, 0.30), 1);
        assert_eq!(prop_thinned_count(100, 1.0), 100);

        // Effective max distance fallback
        assert_eq!(resolve_prop_max_distance_m(&EndureInstanceInput::default()), 600.0);
        assert_eq!(resolve_prop_max_distance_m(&EndureInstanceInput { flags: super::types::ENDURE_FLAG_LANDMARK, ..Default::default() }), 4500.0);
        assert_eq!(resolve_prop_max_distance_m(&EndureInstanceInput { max_distance_m: 140.0, ..Default::default() }), 140.0);
    }

    #[test]
    fn endure_instance_flag_bitmasks_match_kits_wgsl() {
        assert_eq!(ENDURE_FLAG_NIGHT_LIT, 1 << 0);
        assert_eq!(ENDURE_FLAG_LANDMARK, 1 << 1);
        assert_eq!(ENDURE_FLAG_MIRRORED, 1 << 2);
        assert_eq!(ENDURE_FLAG_HIGHLIGHTED, 1 << 3);
        assert_eq!(ENDURE_FLAG_WIND_ENABLED, 1 << 4);

        // Cross-check directly against endure-kits.wgsl bit checks.
        let wgsl = map_shaders::module("endure/endure-kits.wgsl").expect("endure-kits.wgsl");
        assert!(wgsl.contains(&format!("in.flags & {}u", ENDURE_FLAG_NIGHT_LIT)), "nightLit bit mismatch");
        assert!(wgsl.contains(&format!("in.flags & {}u", ENDURE_FLAG_LANDMARK)), "landmark bit mismatch");
        assert!(wgsl.contains(&format!("flags & {}u", ENDURE_FLAG_MIRRORED)), "mirrored bit mismatch");
        assert!(wgsl.contains(&format!("in.flags & {}u", ENDURE_FLAG_HIGHLIGHTED)), "highlighted bit mismatch");
        assert!(wgsl.contains(&format!("flags & {}u", ENDURE_FLAG_WIND_ENABLED)), "windEnabled bit mismatch");
    }
}
