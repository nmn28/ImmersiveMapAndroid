// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Endure Run 1 Android Vulkan subsystem mirroring Swift `ImmersiveMap/Endure/`
//! and Core `map-render/src/endure/`:
//! - Procedural buildings (`endure/endure-buildings.wgsl` compiled via `naga` from Core `map-shaders`)
//! - Strict v2 14-float (56-byte) vertex validation (loud v1 rejection)
//! - Palette v4 (sRGB Nearest) + Facade atlas v2 (sRGB straight-alpha linear mipmaps)
//! - GPU relief grounding, contact shadows, opaque + shadow caster passes, LRU eviction
//! - Nearest-hit ray picking across procedural buildings, kit spans, archive/landmark models, and terrain.

pub mod buildings;
pub mod geometry;
pub mod picking;
pub mod types;

pub use buildings::EndureWorldSubsystem;
pub use geometry::{
    compute_vertex_aabb, flat_world_to_geo, geo_to_flat_world, is_prop_suppressed_by_model_footprints,
    mercator_tile_size_meters, parse_endure_tile_key, tile_local_model_matrix,
    validate_procedural_building_buffer,
};
pub use picking::{
    lookup_span_osm_id_in_tile, ray_aabb_intersect, ray_triangle_intersect,
    raycast_building_tile_local_with_lifts_and_ordinal, resolve_procedural_span_osm_id,
    unproject_screen_ray,
};
pub use types::{
    ENDURE_BUILDING_CAMERA_BYTES, ENDURE_BUILDING_RELIEF_UNIFORM_BYTES, ENDURE_BUILDING_TILE_BYTES,
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_BUILDING_VERTEX_STRIDE, ENDURE_ENVIRONMENT_UNIFORM_BYTES,
    EndureBuildingStats, EndureEnvironmentConfig, EndureKitBuildingPickSpan, EndurePickKind,
    EndurePickResult, KIT_MAX_DRAW_DISTANCE_METRES, KIT_MINIMUM_ZOOM,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles::hidden_buildings::ArchiveModelFootprint;
    use crate::tiles::trees::filter_tree_instances_against_footprints;

    #[test]
    fn endure_buildings_wgsl_uniform_layouts_match_shader_exactly() {
        let source = map_shaders::module("endure/endure-buildings.wgsl").expect("endure-buildings.wgsl");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let check = |name: &str, expected_bytes: u64| {
            let (_, ty) = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("missing struct {name}"));
            let naga::TypeInner::Struct { span, .. } = &ty.inner else { panic!("{name} not struct") };
            assert_eq!(u64::from(*span), expected_bytes, "struct {name} byte size mismatch");
        };
        check("EndureBuildingCamera", ENDURE_BUILDING_CAMERA_BYTES);
        check("EndureBuildingTile", ENDURE_BUILDING_TILE_BYTES);
        check("EndureReliefLiftUniform", ENDURE_BUILDING_RELIEF_UNIFORM_BYTES);
        check("EndureEnvironmentUniform", ENDURE_ENVIRONMENT_UNIFORM_BYTES);
    }

    #[test]
    fn strict_v2_buffer_validation_rejects_v1_loudly_and_accepts_v2() {
        // Valid v2: 3 vertices × 14 floats = 42 floats
        let v2 = vec![0.0f32; 3 * ENDURE_BUILDING_VERTEX_FLOATS];
        assert!(validate_procedural_building_buffer(&v2, &[0, 1, 2], &[]).is_ok());

        // Legacy v1: 3 vertices × 12 floats = 36 floats -> rejected loudly with v1 hint
        let v1 = vec![0.0f32; 3 * 12];
        let err = validate_procedural_building_buffer(&v1, &[0, 1, 2], &[]).unwrap_err();
        assert!(err.contains("legacy v1 12-float"), "unexpected error: {err}");

        // Ambiguous multiple (84 = 6*14 = 7*12) with index 6 (valid for v1, OOB for v2) -> rejected loudly!
        let v1_ambig = vec![0.0f32; 84];
        let err2 = validate_procedural_building_buffer(&v1_ambig, &[0, 1, 6], &[]).unwrap_err();
        assert!(err2.contains("out of bounds") && err2.contains("legacy v1"), "unexpected error: {err2}");
    }

    #[test]
    fn tree_and_prop_suppression_inside_archive_model_footprint_and_restore_on_unload() {
        // Footprint covering the center quarter of tile z=15, x=16382, y=10896 (London Stadium area)
        let fp = ArchiveModelFootprint::from_model_tile_bounds(15, 16382, 10896, [1000.0, 1000.0, 0.0], [3000.0, 3000.0, 600.0]).expect("valid footprint");
        // Build 3 raw 16-byte TreeInstance records: 1 inside (2000, 2000), 2 outside (200, 200) and (3800, 3800)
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

        // With footprint active: interior tree suppressed, 2 exterior trees remain intact.
        let (filtered, kept_count, _) = filter_tree_instances_against_footprints(15, 16382, 10896, &raw, 3, &[], &[fp]).expect("should suppress interior tree");
        assert_eq!(kept_count, 2);
        assert_eq!(filtered.len(), 32);

        // With footprints empty (model unloaded): returns None (fast path restoring all 3 trees!).
        assert!(filter_tree_instances_against_footprints(15, 16382, 10896, &raw, 3, &[], &[]).is_none());

        // Prop suppression hook: interior non-landmark prop suppressed, landmark exempt, exterior intact.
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
        // Direct ordinal + seed match
        assert_eq!(resolve_procedural_span_osm_id(&spans, 0, 0.42, [0.0, 0.0]), Some(232715627));
        // Seed match when ordinal differs
        assert_eq!(resolve_procedural_span_osm_id(&spans, 99, 0.77, [0.0, 0.0]), Some(104599984));
        // Local XY AABB fallback
        assert_eq!(resolve_procedural_span_osm_id(&spans, 99, 0.0, [60.0, 70.0]), Some(104599984));
    }
}
