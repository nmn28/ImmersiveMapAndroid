// Copyright (c) 2025-2026 Endure / ImmersiveMap.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import io.github.artembobkin.immersivemap.engine.FfiEndureEnvironment
import io.github.artembobkin.immersivemap.engine.FfiEndureKitBuildingPickSpan
import io.github.artembobkin.immersivemap.engine.FfiEndurePickKind
import io.github.artembobkin.immersivemap.engine.FfiEndurePickResult

/**
 * Endure Run 1 environment lighting, atmosphere, night/dusk, snow/wetness, fog,
 * and tap-highlight state fed into `endure-buildings.wgsl` and `model-tile.wgsl`.
 */
data class EndureEnvironment(
    val sunDirX: Float = 0.45f,
    val sunDirY: Float = -0.45f,
    val sunDirZ: Float = 0.77f,
    val night: Float = 0f,
    val sunColorR: Float = 1.0f,
    val sunColorG: Float = 0.96f,
    val sunColorB: Float = 0.90f,
    val dusk: Float = 0f,
    val ambientColorR: Float = 0.38f,
    val ambientColorG: Float = 0.44f,
    val ambientColorB: Float = 0.54f,
    val localHour: Float = 13.0f,
    val fogColorR: Float = 0.76f,
    val fogColorG: Float = 0.84f,
    val fogColorB: Float = 0.92f,
    val fogNearM: Float = 600f,
    val fogFarM: Float = 4200f,
    val snowDepth: Float = 0f,
    val wetness: Float = 0f,
    val bloomStrength: Float = 0.35f,
    val ssaoStrength: Float = 0.35f,
    val lightningFlash: Float = 0f,
    val highlightSeed: Float = 0f,
    val avatarCutoutX: Float = 0f,
    val avatarCutoutY: Float = 0f,
    val avatarCutoutDepth: Float = 0f,
    val avatarCutoutRadius: Float = 0f,
    val iceCover: Float = 0f,
    val riverIceCover: Float = 0f,
    val seaIceCover: Float = 0f,
    val iceThicknessM: Float = 0.25f,
    val windSpeedMps: Float = 3.5f,
    val windDirX: Float = 0.8f,
    val windDirY: Float = 0.6f,
    val swellHeightM: Float = 0.6f,
    val rainIntensity: Float = 0f,
    val cloudCover: Float = 0.2f,
    val skyColorR: Float = 0.35f,
    val skyColorG: Float = 0.60f,
    val skyColorB: Float = 0.92f,
    val horizonColorR: Float = 0.78f,
    val horizonColorG: Float = 0.86f,
    val horizonColorB: Float = 0.94f,
) {
    internal fun toFfi(): FfiEndureEnvironment = FfiEndureEnvironment(
        sunDirX = sunDirX,
        sunDirY = sunDirY,
        sunDirZ = sunDirZ,
        night = night,
        sunColorR = sunColorR,
        sunColorG = sunColorG,
        sunColorB = sunColorB,
        dusk = dusk,
        ambientColorR = ambientColorR,
        ambientColorG = ambientColorG,
        ambientColorB = ambientColorB,
        localHour = localHour,
        fogColorR = fogColorR,
        fogColorG = fogColorG,
        fogColorB = fogColorB,
        fogNearM = fogNearM,
        fogFarM = fogFarM,
        snowDepth = snowDepth,
        wetness = wetness,
        bloomStrength = bloomStrength,
        ssaoStrength = ssaoStrength,
        lightningFlash = lightningFlash,
        highlightSeed = highlightSeed,
        avatarCutoutX = avatarCutoutX,
        avatarCutoutY = avatarCutoutY,
        avatarCutoutDepth = avatarCutoutDepth,
        avatarCutoutRadius = avatarCutoutRadius,
        iceCover = iceCover,
        riverIceCover = riverIceCover,
        seaIceCover = seaIceCover,
        iceThicknessM = iceThicknessM,
        windSpeedMps = windSpeedMps,
        windDirX = windDirX,
        windDirY = windDirY,
        swellHeightM = swellHeightM,
        rainIntensity = rainIntensity,
        cloudCover = cloudCover,
        skyColorR = skyColorR,
        skyColorG = skyColorG,
        skyColorB = skyColorB,
        horizonColorR = horizonColorR,
        horizonColorG = horizonColorG,
        horizonColorB = horizonColorB,
    )
}

/** Per-building Z-up tile-local AABB span for non-zero OSM ID ray picking. */
data class EndureBuildingPickSpan(
    val osmId: Long,
    val seed: Float,
    val minX: Float,
    val minY: Float,
    val minZ: Float,
    val maxX: Float,
    val maxY: Float,
    val maxZ: Float,
) {
    internal fun toFfi(): FfiEndureKitBuildingPickSpan = FfiEndureKitBuildingPickSpan(
        osmId = osmId.toULong(),
        seed = seed,
        minX = minX,
        minY = minY,
        minZ = minZ,
        maxX = maxX,
        maxY = maxY,
        maxZ = maxZ,
    )
}

enum class EndurePickKind {
    PIN_2D,
    ROUTE_MVT,
    INSTANCED_PROP,
    PROCEDURAL_BUILDING,
    GROUND_WATER,
    TERRAIN,
}

data class EndurePickResult(
    val kind: EndurePickKind,
    val id: Long,
    val seed: Float,
    val tileKey: String,
    val lng: Double,
    val lat: Double,
    val elevM: Float,
    val distanceM: Float,
    val modelId: String,
    val landmarkSlug: String,
)

internal fun FfiEndurePickResult.toPublic(): EndurePickResult = EndurePickResult(
    kind = when (kind) {
        FfiEndurePickKind.PIN2_D -> EndurePickKind.PIN_2D
        FfiEndurePickKind.ROUTE_MVT -> EndurePickKind.ROUTE_MVT
        FfiEndurePickKind.INSTANCED_PROP -> EndurePickKind.INSTANCED_PROP
        FfiEndurePickKind.PROCEDURAL_BUILDING -> EndurePickKind.PROCEDURAL_BUILDING
        FfiEndurePickKind.GROUND_WATER -> EndurePickKind.GROUND_WATER
        FfiEndurePickKind.TERRAIN -> EndurePickKind.TERRAIN
    },
    id = id.toLong(),
    seed = seed,
    tileKey = tileKey,
    lng = lng,
    lat = lat,
    elevM = elevM,
    distanceM = distanceM,
    modelId = modelId,
    landmarkSlug = landmarkSlug,
)

/**
 * Reads the header module count of an `.immkit` v1 binary pack when queuing a load before
 * the native engine is created (full validation still runs in Rust on engine init).
 */
internal fun parseImmKitHeaderModuleCount(bytes: ByteArray): Int {
    if (bytes.size < 24) return 0
    if (bytes[0] != 0x49.toByte() || bytes[1] != 0x4D.toByte() ||
        bytes[2] != 0x4B.toByte() || bytes[3] != 0x54.toByte()
    ) return 0
    val version = (bytes[4].toInt() and 0xFF) or
        ((bytes[5].toInt() and 0xFF) shl 8) or
        ((bytes[6].toInt() and 0xFF) shl 16) or
        ((bytes[7].toInt() and 0xFF) shl 24)
    if (version != 1) return 0
    val count = (bytes[8].toInt() and 0xFF) or
        ((bytes[9].toInt() and 0xFF) shl 8) or
        ((bytes[10].toInt() and 0xFF) shl 16) or
        ((bytes[11].toInt() and 0xFF) shl 24)
    return if (count > 0) count else 0
}
