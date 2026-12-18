// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import io.github.artembobkin.immersivemap.engine.EngineTerrainSurroundings
import io.github.artembobkin.immersivemap.engine.EngineTerrainSurroundingsKind
import org.json.JSONObject

/**
 * Where the ground relief's heights come from: terrain tiles at a URL
 * template, how their pixels hold a height, and the credit the data asks
 * for. Only the source: how the relief draws is
 * [ImmersiveMapSettings.groundRelief].
 *
 *     settings
 *         .terrain(ImmersiveMapTerrainSource("https://terrain.example.com/{z}/{x}/{y}.png", ImmersiveMapGroundReliefEncoding.MAPBOX, "© Example Terrain"))
 *         .groundRelief(isEnabled = true)
 *
 * The engine's style files have Mapterhorn's open global terrain.
 */
data class ImmersiveMapTerrainSource(
    /**
     * The terrain tiles: a URL with `{z}`, `{x}` and `{y}` in it, of square
     * images (PNG or WebP, of any size) whose pixels hold heights in
     * [encoding]. A file URL reads a terrain directory on disk. An HTTP 404,
     * or a file that is not there, is a tile the source does not have.
     */
    val tileURLTemplate: String,
    /** How a pixel of a terrain tile holds its height. */
    val encoding: ImmersiveMapGroundReliefEncoding,
    /**
     * The credit the terrain's license asks for, laid on the attribution
     * line at the camera zooms the relief stands out of the plane at (the
     * relief's `appearZoom` up to its `collapseZoom`). Null credits
     * nothing, for a source whose credit the app states itself with
     * [ImmersiveMapSettings.attributionSettings].
     */
    val credit: String?,
) {
    internal fun json(): String = JSONObject()
        .put("tileURLTemplate", tileURLTemplate)
        .put("encoding", encoding.key)
        .put("credit", credit ?: JSONObject.NULL)
        .toString()
}

/**
 * How a pixel of a terrain tile holds its height in metres
 * ([ImmersiveMapTerrainSource.encoding]). Both are RGB images, PNG or WebP,
 * and differ only in the arithmetic.
 */
enum class ImmersiveMapGroundReliefEncoding(internal val key: String) {
    /** Red × 256 + green + blue / 256 − 32768: Mapterhorn, AWS Terrain Tiles and most open sources. */
    TERRARIUM("terrarium"),

    /** (Red × 65536 + green × 256 + blue) × 0.1 − 10000: Mapbox Terrain-DEM and Terrain-RGB, and MapTiler's terrain. */
    MAPBOX("mapbox"),
}

/**
 * What the country around the point the camera looks at is like, read off
 * the relief's own heights: mountains or a plain. Reported through
 * `onTerrainSurroundingsChange` whenever it changes, null while the map is
 * off the terrain (the relief disabled, collapsed by the zoom, or the
 * globe on screen), for the effects an app turns on in the mountains: a
 * mountain air, a different light.
 *
 * The reading is the span of the terrain's heights, its highest less its
 * lowest, over a disc of the surroundings' `sampleRadiusMetres` around the
 * point the camera looks at, smoothed over time (`smoothingHalfLife`) so a
 * pan does not flicker it ([ImmersiveMapSettings.terrainSurroundings]).
 * [mountainousness] places the span between the two thresholds, and [kind]
 * is a switch over the same thresholds with the band between them as its
 * hysteresis: it rises to [Kind.MOUNTAINS] once the span passes
 * `mountainsAboveMetres` and falls back to [Kind.PLAIN] once the span is
 * under `plainBelowMetres`, and holds in between.
 */
data class ImmersiveMapTerrainSurroundings(
    /** Mountains or a plain, with the hysteresis described above. */
    val kind: Kind,
    /**
     * How mountainous the country is, 0 on a plain and 1 in the mountains,
     * linear between the two thresholds: for an effect blended rather than
     * switched.
     */
    val mountainousness: Float,
    /** The span of the terrain's heights over the sampled disc, in metres, as smoothed: what the two values above are read from. */
    val heightSpanMetres: Float,
    /** The terrain under the point the camera looks at, in metres over the sea, the height the relief is drawn from. */
    val groundMetres: Float,
) {
    enum class Kind {
        PLAIN,
        MOUNTAINS,
    }

    internal constructor(engine: EngineTerrainSurroundings) : this(
        when (engine.kind) {
            EngineTerrainSurroundingsKind.PLAIN -> Kind.PLAIN
            EngineTerrainSurroundingsKind.MOUNTAINS -> Kind.MOUNTAINS
        },
        engine.mountainousness,
        engine.heightSpanMetres,
        engine.groundMetres,
    )
}
