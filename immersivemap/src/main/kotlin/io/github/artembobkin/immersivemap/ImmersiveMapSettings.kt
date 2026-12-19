// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import kotlin.time.Duration
import android.content.Context
import android.graphics.Color
import androidx.annotation.ColorInt
import io.github.artembobkin.immersivemap.engine.SettingChange
import io.github.artembobkin.immersivemap.engine.styleFileWith
import org.json.JSONArray
import org.json.JSONObject

/** A place on the Earth, degrees. */
data class GeoCoordinate(val latitude: Double, val longitude: Double)

/**
 * The part of the Earth the camera stays over
 * ([ImmersiveMapSettings.cameraBounds]): the corners, the zooms the camera
 * is pulled into it between and the curve of that pull, and what its edge
 * does to a drag that passes it.
 */
data class ImmersiveMapCameraBounds(
    val southWest: GeoCoordinate,
    val northEast: GeoCoordinate,
    val pullZoomRange: ClosedFloatingPointRange<Double>,
    val pullCurve: PullCurve,
    val edgeBehavior: EdgeBehavior,
) {
    /** The pull by the zoom, a cubic Bézier curve's two control points. */
    data class PullCurve(val x1: Double, val y1: Double, val x2: Double, val y2: Double)

    sealed interface EdgeBehavior {
        /** The camera stops at the edge. */
        data object Hard : EdgeBehavior

        /** The camera passes the edge by up to [maximumStretch] points and is pulled back. */
        data class Elastic(val maximumStretch: Double, val pullHalfLife: Double, val pullProgression: Double) : EdgeBehavior
    }
}

/** The side of a pin's picture as the map keeps it, pixels ([ImmersiveMapSettings.pinSettings]). */
enum class ImmersiveMapPinSize(internal val pixels: Int) {
    PX64(64),
    PX128(128),
    PX256(256),
    PX512(512),
    PX1024(1024),
}

/** What a label shows when the feature has no name in the map's language. */
enum class ImmersiveMapLabelFallbackPolicy(internal val key: String) {
    /** The English name, then the local name, romanized where the map's language is written in Latin letters. */
    INTERNATIONAL("international"),

    /** The local name as the place spells it, then the English name. */
    LOCAL_FIRST("localFirst"),
}

/**
 * The map's settings: a style file and what an app's code sets over it, as
 * the Swift engine's `ImmersiveMapSettings` and its modifiers. Settings are
 * always made of a file, the one source of the map's look: every value is
 * the file's until a modifier names another, and each modifier gives new
 * settings and leaves these as they were:
 *
 *     ImmersiveMap(ImmersiveMapSettings(ImmersiveMapStyleFile.day).msaa().zoomRange(maximum = 18.0))
 *
 * A modifier's argument left null stays as the file states it. What the
 * file may not hold (a zoom out of its range) shows in the map's place, as
 * a file that cannot be read does.
 */
class ImmersiveMapSettings private constructor(
    /** The style file under the modifiers. */
    val styleFile: ImmersiveMapStyleFile,
    /** What the modifiers set: a setting's path in the file (`camera.maximumZoom`) and its value as JSON. */
    private val changes: Map<String, String>,
) {
    /** The settings of a style file, with nothing set over it. */
    constructor(styleFile: ImmersiveMapStyleFile) : this(styleFile, emptyMap())

    /**
     * The bytes of the style file the map is drawn by: the file's own with
     * no modifier, and otherwise the file the engine writes with the
     * modifiers in it. Throws as [ImmersiveMapStyleFile.read] does, and the
     * engine's exception for a value the file may not hold.
     */
    internal fun read(context: Context): ByteArray {
        val bytes = styleFile.read(context)
        return if (changes.isEmpty()) bytes else styleFileWith(bytes, changes.map { SettingChange(it.key, resolved(it.key, it.value, context)) })
    }

    /** A change's value as the engine reads it: an archive asset's as the part of the app's package it takes ([ImmersiveMapTileArchive.resolved]). */
    private fun resolved(path: String, value: String, context: Context): String {
        if (path !in ARCHIVE_URLS || value == NULL) return value
        val location = JSONArray("[$value]").getString(0)
        val resolved = ImmersiveMapTileArchive.resolved(location, context)
        return if (resolved == location) value else resolved.json()
    }

    /** These settings with each named setting at its value, a null value's setting left as it is. */
    private fun changed(vararg settings: Pair<String, String?>): ImmersiveMapSettings {
        val set = settings.filter { it.second != null }
        if (set.isEmpty()) return this
        val all = LinkedHashMap(changes)
        // The last modifier of a setting stands: it is the last to be written into the file.
        for ((path, value) in set) {
            all.remove(path)
            all[path] = value
        }
        return ImmersiveMapSettings(styleFile, all)
    }

    /** These settings with none of the named changes. */
    private fun without(vararg paths: String): ImmersiveMapSettings {
        if (paths.none { it in changes }) return this
        return ImmersiveMapSettings(styleFile, LinkedHashMap(changes).apply { paths.forEach(::remove) })
    }

    // The camera.

    /** The zooms the camera may take. */
    fun zoomRange(minimum: Double? = null, maximum: Double? = null) =
        changed("camera.minimumZoom" to minimum?.json(), "camera.maximumZoom" to maximum?.json())

    /** The pitches the camera may take, radians. */
    fun pitchRange(minimum: Float? = null, maximum: Float? = null) =
        changed("camera.minimumPitch" to minimum?.json(), "camera.maximumPitch" to maximum?.json())

    /**
     * Moves the point the camera looks at off the middle of the view: it
     * is the middle of the view inset by [padding], in dp. The globe's
     * centre and the flat map's target sit there, and the gestures turn,
     * tilt and zoom about it. The whole view is still drawn. For a map
     * under a sheet, give the sheet's height as the bottom. A padding
     * larger than the view puts the centre outside it, which shows the
     * planet rising from an edge.
     *
     * A change here is taken at once. To ease it, fly the camera
     * ([ImmersiveMapCameraController.fly]). A padding the controller has
     * set stays until this one changes.
     */
    fun cameraPadding(padding: ImmersiveMapCameraPadding) = changed(
        "camera.padding" to JSONObject().put("top", padding.top).put("left", padding.left).put("bottom", padding.bottom).put("right", padding.right).toString(),
    )

    /** The part of the Earth the camera stays over, or the whole of it with null. */
    fun cameraBounds(bounds: ImmersiveMapCameraBounds?) = changed("camera.bounds" to (bounds?.json() ?: NULL))

    /** How far the camera tilts for a two-finger drag. */
    fun tiltGestureSensitivity(sensitivity: Float) = changed("camera.tiltGestureSensitivity" to sensitivity.json())

    /** How far the camera turns for a two-finger turn. */
    fun rotationGestureSensitivity(sensitivity: Float) = changed("camera.rotationGestureSensitivity" to sensitivity.json())

    /**
     * How far the camera turns from north, radians, either way, on the
     * plane and the globe. Null, as the engine's style files have it,
     * leaves the map turning freely.
     */
    fun bearingLimit(maximumAbsoluteBearing: Float?) = changed("camera.maximumAbsoluteBearing" to (maximumAbsoluteBearing?.json() ?: NULL))

    /**
     * Narrows how far a zoomed-out globe turns from north: at zoom 0 at
     * most [minimum] radians, opening evenly to the [bearingLimit], or the
     * half turn, at [unlockZoom].
     */
    fun globeBearingLimit(minimum: Float, unlockZoom: Double) = changed(
        "camera.globeBearingLimit" to JSONObject().put("minimumAbsoluteBearing", minimum.toDouble()).put("unlockZoom", unlockZoom).toString(),
    )

    /** The globe turns as freely as the plane, as in the engine's style files. */
    fun noGlobeBearingLimit() = changed("camera.globeBearingLimit" to NULL)

    /**
     * The pull that keeps a zoomed-out globe upright, north up and seen
     * from straight above. Across [zoomRange] the bearing and the pitch
     * the camera rests at close in, from the camera's own limits at the
     * upper zoom to upright at the lower one and under it. A camera
     * outside that is eased back, halving what is left every [halfLife]
     * seconds: zooming out straightens the globe on the way, and a turn
     * past the bearing allowed springs back when the fingers let go.
     *
     * With both given the pull is set. With one, the other stays as the
     * style file has it, and nothing changes where the file has no pull.
     */
    fun globeUprightPull(zoomRange: ClosedFloatingPointRange<Double>? = null, halfLife: Double? = null): ImmersiveMapSettings {
        val range = zoomRange?.let { JSONObject().put("lowerBound", it.start).put("upperBound", it.endInclusive) }
        if (range != null && halfLife != null) {
            // Set whole, the pull is not also patched by an earlier modifier's part.
            return changed("camera.globeUprightPull" to JSONObject().put("zoomRange", range).put("halfLife", halfLife).toString())
                .without("camera.globeUprightPull?.zoomRange", "camera.globeUprightPull?.halfLife")
        }
        return changed("camera.globeUprightPull?.zoomRange" to range?.toString(), "camera.globeUprightPull?.halfLife" to halfLife?.json())
    }

    /** The globe keeps any bearing and pitch at every zoom. */
    fun noGlobeUprightPull() = changed("camera.globeUprightPull" to NULL).without("camera.globeUprightPull?.zoomRange", "camera.globeUprightPull?.halfLife")

    /**
     * The debug panel over the map: where the camera stands, what the
     * frames draw and what they cost the CPU and the GPU. A development
     * aid, off in the engine's style files. [zoomBadge] shows or hides
     * the camera's zoom, large, in the map's top trailing corner, an
     * omitted value left as the style file has it. While the panel is
     * off nothing is read or drawn for it.
     *
     *     settings.debugPanel(zoomBadge = false)
     */
    fun debugPanel(isEnabled: Boolean = true, zoomBadge: Boolean? = null) = changed(
        "debug.enableDebugPanel" to isEnabled.json(),
        "debug.showsZoomBadge" to zoomBadge?.json(),
    )

    /**
     * How the debug panel is drawn, an omitted value left as the style
     * file has it: the size of the camera's lines and of the frame's,
     * where the panel starts from the view's left and top, the space
     * between its parts (all in pixels of a screen at three pixels a dp,
     * as the style file states them), and the colour of its text.
     */
    fun debugSettings(
        enableDebugPanel: Boolean? = null,
        showsZoomBadge: Boolean? = null,
        coordinateScale: Float? = null,
        diagnosticsScale: Float? = null,
        leftPadding: Float? = null,
        topPadding: Float? = null,
        sectionSpacing: Float? = null,
        @ColorInt textColor: Int? = null,
    ) = changed(
        "debug.enableDebugPanel" to enableDebugPanel?.json(),
        "debug.showsZoomBadge" to showsZoomBadge?.json(),
        "debug.coordinateScale" to coordinateScale?.coerceAtLeast(1f)?.json(),
        "debug.diagnosticsScale" to diagnosticsScale?.coerceAtLeast(1f)?.json(),
        "debug.leftPadding" to leftPadding?.coerceAtLeast(0f)?.json(),
        "debug.topPadding" to topPadding?.coerceAtLeast(0f)?.json(),
        "debug.sectionSpacing" to sectionSpacing?.coerceAtLeast(0f)?.json(),
        "debug.textColor" to textColor?.let { "[${Color.red(it) / 255f},${Color.green(it) / 255f},${Color.blue(it) / 255f}]" },
    )

    /**
     * Hides every control drawn over the map at once, for a clean frame:
     * the camera's on-screen controls and the drag zones. Each keeps its
     * own setting, so `controlsHidden(false)` brings them back as they
     * were. The credits stay, as the licence of the map's data requires.
     */
    fun controlsHidden(isHidden: Boolean = true) = changed("controls.isHidden" to isHidden.json())

    /**
     * How much of the disk the tiles kept there may take, in bytes, 2 GB
     * in the engine's style files: [tileCache] with its other values left
     * as they are. It decides how much of a place seen before comes back
     * with no download.
     */
    fun preparedTileDiskCacheSize(bytes: Long) = changed("tiles.cache.preparedDiskCacheSizeInBytes" to bytes.coerceAtLeast(0).json())

    /**
     * The drag zones in the bottom corners of the map that let one thumb
     * drive the camera: a vertical drag in the leading corner tilts it,
     * and one in the trailing corner zooms. Both are off in the engine's
     * style files: a zone takes the drags that would pan the map there,
     * and nothing on screen marks it. Turn them on (`cameraControlZones()`)
     * to drive a map on a phone with one hand.
     */
    fun cameraControlZones(pitch: Boolean = true, zoom: Boolean = true) = changed(
        "camera.controlZones.isPitchZoneEnabled" to pitch.json(),
        "camera.controlZones.isZoomZoneEnabled" to zoom.json(),
    )

    /**
     * Whether a double tap flies the camera one level in. While it is on, a
     * tap waits for the system's double tap interval before it acts, and
     * two quick taps on one place are the zoom and not two taps. Off, a tap
     * acts at once.
     */
    fun doubleTapZoom(isEnabled: Boolean) = changed("camera.isDoubleTapZoomEnabled" to isEnabled.json())

    /**
     * The half life, seconds, by which what dresses the frame by the zoom,
     * the air, follows the camera's zoom. A camera set outright snaps it.
     * Zero makes the two one.
     */
    fun animatedZoom(halfLife: Double) = changed("camera.animatedZoomHalfLife" to halfLife.coerceAtLeast(0.0).json())

    /**
     * The rest of the camera's settings, as the style file's `camera`
     * states them. Past [highZoomPitchExtensionStartZoom] the camera may
     * tilt further than the pitch range, by up to [highZoomPitchExtension]
     * radians at [highZoomPitchExtensionEndZoom], and so again by the
     * extra extension. The pan and pinch factors scale what a gesture does,
     * and the inertia is the globe's turn on after a fling: its half life
     * in seconds, and the speeds, points a second, it starts from, stops at
     * and never passes. [zoomAnchorFactor] is the share of a pinch that
     * keeps the map under the fingers, 0 zooming about the centre. A tilt
     * eases to where the fingers put it by the pitch follow, and a turn a
     * control asks for by the bearing follow, each halving what is left
     * every half life, seconds. A drag up the whole zoom zone
     * ([cameraControlZones]) gives [dragZoomFactor] levels, and a fast
     * one more, by its speed in zone heights a second up to
     * [dragZoomVelocityLimit], times [dragZoomVelocityFactor].
     */
    fun cameraSettings(
        highZoomPitchExtension: Float? = null,
        highZoomPitchExtensionStartZoom: Double? = null,
        highZoomPitchExtensionEndZoom: Double? = null,
        extraHighZoomPitchExtension: Float? = null,
        extraHighZoomPitchExtensionStartZoom: Double? = null,
        extraHighZoomPitchExtensionEndZoom: Double? = null,
        gesturePanTranslationScale: Double? = null,
        worldPanSensitivity: Double? = null,
        worldPanSpeed: Double? = null,
        pinchZoomFactor: Double? = null,
        pinchZoomVelocityFactor: Double? = null,
        pinchZoomVelocityLimit: Double? = null,
        globePanInertiaEnabled: Boolean? = null,
        globePanInertiaHalfLife: Double? = null,
        globePanInertiaActivationVelocity: Double? = null,
        globePanInertiaStopVelocity: Double? = null,
        globePanInertiaMaxInitialVelocity: Double? = null,
        zoomAnchorFactor: Double? = null,
        dragZoomFactor: Double? = null,
        dragZoomVelocityFactor: Double? = null,
        dragZoomVelocityLimit: Double? = null,
        pitchFollowEnabled: Boolean? = null,
        pitchFollowHalfLife: Double? = null,
        bearingFollowEnabled: Boolean? = null,
        bearingFollowHalfLife: Double? = null,
    ) = changed(
        "camera.zoomAnchorFactor" to zoomAnchorFactor?.json(),
        "camera.dragZoomFactor" to dragZoomFactor?.json(),
        "camera.dragZoomVelocityFactor" to dragZoomVelocityFactor?.json(),
        "camera.dragZoomVelocityLimit" to dragZoomVelocityLimit?.json(),
        "camera.pitchFollowEnabled" to pitchFollowEnabled?.json(),
        "camera.pitchFollowHalfLife" to pitchFollowHalfLife?.json(),
        "camera.bearingFollowEnabled" to bearingFollowEnabled?.json(),
        "camera.bearingFollowHalfLife" to bearingFollowHalfLife?.json(),
        "camera.highZoomPitchExtension" to highZoomPitchExtension?.json(),
        "camera.highZoomPitchExtensionStartZoom" to highZoomPitchExtensionStartZoom?.json(),
        "camera.highZoomPitchExtensionEndZoom" to highZoomPitchExtensionEndZoom?.json(),
        "camera.extraHighZoomPitchExtension" to extraHighZoomPitchExtension?.json(),
        "camera.extraHighZoomPitchExtensionStartZoom" to extraHighZoomPitchExtensionStartZoom?.json(),
        "camera.extraHighZoomPitchExtensionEndZoom" to extraHighZoomPitchExtensionEndZoom?.json(),
        "camera.gesturePanTranslationScale" to gesturePanTranslationScale?.json(),
        "camera.worldPanSensitivity" to worldPanSensitivity?.json(),
        "camera.worldPanSpeed" to worldPanSpeed?.json(),
        "camera.pinchZoomFactor" to pinchZoomFactor?.json(),
        "camera.pinchZoomVelocityFactor" to pinchZoomVelocityFactor?.json(),
        "camera.pinchZoomVelocityLimit" to pinchZoomVelocityLimit?.json(),
        "camera.globePanInertiaEnabled" to globePanInertiaEnabled?.json(),
        "camera.globePanInertiaHalfLife" to globePanInertiaHalfLife?.json(),
        "camera.globePanInertiaActivationVelocity" to globePanInertiaActivationVelocity?.json(),
        "camera.globePanInertiaStopVelocity" to globePanInertiaStopVelocity?.json(),
        "camera.globePanInertiaMaxInitialVelocity" to globePanInertiaMaxInitialVelocity?.json(),
    )

    // The globe.

    /**
     * The globe at low zoom on or off: off keeps the map a plane at every
     * zoom. The handover's bounds are the shares of the way from the globe
     * to the plane it happens between.
     */
    fun globe(isEnabled: Boolean = true, airHandoverStart: Float? = null, airHandoverEnd: Float? = null) = changed(
        "presentation.isGlobeEnabled" to isEnabled.json(),
        "presentation.airHandoverStart" to airHandoverStart?.json(),
        "presentation.airHandoverEnd" to airHandoverEnd?.json(),
    )

    /**
     * How the globe gives way to the plane (the style file's
     * `presentation`): the unroll starts at
     * [automaticTransitionStartZoom] and takes [automaticTransitionSpan]
     * levels of zoom, and [globeRadiusScale] is the globe's size on the
     * screen. The rest is [globe]'s.
     */
    fun presentationSettings(
        automaticTransitionStartZoom: Double? = null,
        automaticTransitionSpan: Double? = null,
        globeRadiusScale: Double? = null,
        isGlobeEnabled: Boolean? = null,
        airHandoverStart: Float? = null,
        airHandoverEnd: Float? = null,
    ) = changed(
        "presentation.automaticTransitionStartZoom" to automaticTransitionStartZoom?.json(),
        "presentation.automaticTransitionSpan" to automaticTransitionSpan?.json(),
        "presentation.globeRadiusScale" to globeRadiusScale?.json(),
        "presentation.isGlobeEnabled" to isGlobeEnabled?.json(),
        "presentation.airHandoverStart" to airHandoverStart?.json(),
        "presentation.airHandoverEnd" to airHandoverEnd?.json(),
    )

    /**
     * Whether a map that left the screen is kept for the next one, and
     * for how long. When the map's surface goes away (its screen is left,
     * or the app goes to the background) the engine lets go of the
     * window and keeps what it drew with: the pipelines, the atlases and
     * the tiles in memory. A surface that comes within [parkedTimeToLive]
     * is drawn to at once, and the next [ImmersiveMap] of the activity
     * takes the kept map over, with its camera unless it is given a
     * camera position or a controller that sets one. After that time, or
     * when the system runs short of memory, the engine is let go of. On
     * in the engine's style files.
     *
     *     settings.viewReuse(false)   // always a fresh engine
     */
    fun viewReuse(isEnabled: Boolean = true) = changed("viewReuse.isEnabled" to isEnabled.json())

    /** The same with the time a map is kept, an omitted value left as the style file has it. */
    fun viewReuseSettings(isEnabled: Boolean? = null, parkedTimeToLive: Duration? = null) = changed(
        "viewReuse.isEnabled" to isEnabled?.json(),
        "viewReuse.parkedTimeToLive" to parkedTimeToLive?.let { (it.inWholeMilliseconds / 1000.0).coerceAtLeast(0.0).json() },
    )

    /**
     * How often the map is drawn. With [forceContinuousRendering] a frame
     * is drawn at every refresh of the screen, with nothing moving too:
     * for measuring, it costs the battery. [labelFadeFramesPerSecond] is
     * the rate of the labels' fades with the camera at rest, 30 in the
     * engine's style files: half the frames of a 60 Hz screen for a fade
     * the eye reads the same. A moving camera is drawn at every refresh.
     */
    fun renderLoopSettings(forceContinuousRendering: Boolean? = null, labelFadeFramesPerSecond: Int? = null) = changed(
        "renderLoop.forceContinuousRendering" to forceContinuousRendering?.json(),
        "renderLoop.labelFadeFramesPerSecond" to labelFadeFramesPerSecond?.coerceAtLeast(1)?.json(),
    )

    /**
     * The flattened ground: from [fromTileZoom] on a tile's ground fills
     * are one layer of triangles that overlap nowhere, cut to a grid of
     * [grid] cells a side, in place of the layers a coarser tile stacks.
     * Nothing of such a ground is ordered in depth, which keeps the near
     * ground whole with the camera in the street and the tiles many
     * screens wide. The engine's style files flatten the tileset's
     * deepest zoom on a grid of 16. [gridByTileZoom] gives a tile zoom a
     * grid of its own, over [grid]. Null leaves a value as it is. A
     * change parses the tiles again.
     */
    fun groundFlattening(fromTileZoom: Int? = null, grid: Int? = null, gridByTileZoom: Map<Int, Int>? = null) = changed(
        "tiles.groundFlattening.fromTileZoom" to fromTileZoom?.json(),
        "tiles.groundFlattening.grid" to grid?.coerceIn(GROUND_GRID_RANGE)?.json(),
        "tiles.groundFlattening.gridByTileZoom" to gridByTileZoom?.let { grids ->
            JSONObject().apply { grids.forEach { (zoom, cells) -> put(zoom.toString(), cells.coerceIn(GROUND_GRID_RANGE)) } }.toString()
        },
    )

    /** The flattened ground on or off. Off, every tile keeps its layers at every zoom. */
    fun groundFlattening(isEnabled: Boolean) = changed("tiles.groundFlattening.isEnabled" to isEnabled.json())

    /** The flattening from the tileset's deepest zoom again, as the engine's style files have it. */
    fun groundFlatteningFromDeepestZoom() = changed("tiles.groundFlattening.fromTileZoom" to NULL)

    /**
     * The flattened ground raised by the terrain of [terrain], with the
     * values of the relief set in place. Off in the engine's style files:
     * `isEnabled = true` raises the ground on Mapterhorn's open terrain
     * unless the settings name another. [exaggeration] scales the heights.
     * The relief rises out of the plane as the zoom crosses [appearZoom]
     * and collapses back past [collapseZoom], over [transitionSeconds]
     * (0 switches at once). Where the source has no terrain tile at the
     * zoom the near ring reads (Mapterhorn past zoom 12, without a
     * country's lidar) the relief collapses as it does past
     * [collapseZoom], unless [collapsesWhereTerrainIsMissing] is false.
     * [cameraTerrainZoom] is the zoom of the terrain the camera flies
     * over and is kept on, [displacementMaximumZoom] the finest terrain
     * the ground's vertices rise by (a finer one only shades the slopes).
     * [maximumConcurrentLoads] terrain tiles load at once, the frame's
     * nearest first, at least one, and [releasedCacheBytes] of the
     * terrain the frame stops reading is kept for a zoom or a pan back,
     * 50 MB in the engine's style files. [cameraClearanceMetres] is the
     * height the camera keeps over a ridge between it and the point it
     * looks at, 0 in the engine's style files. The mountains cast their
     * shadows ([shadows]) unless [castsShadows] is false. Null leaves a
     * value as it is:
     *
     *     settings
     *         .groundFlattening(grid = 64)
     *         .groundRelief(isEnabled = true, exaggeration = 2f, appearZoom = 11.0, cameraTerrainZoom = 12)
     *
     * The relief is as fine as the flattening's grid.
     */
    fun groundRelief(
        isEnabled: Boolean? = null,
        exaggeration: Float? = null,
        appearZoom: Double? = null,
        collapseZoom: Double? = null,
        collapsesWhereTerrainIsMissing: Boolean? = null,
        transitionSeconds: Double? = null,
        cameraTerrainZoom: Int? = null,
        displacementMaximumZoom: Int? = null,
        maximumConcurrentLoads: Int? = null,
        releasedCacheBytes: Long? = null,
        cameraClearanceMetres: Float? = null,
        castsShadows: Boolean? = null,
    ) = changed(
        "tiles.groundRelief.isEnabled" to isEnabled?.json(),
        "tiles.groundRelief.exaggeration" to exaggeration?.json(),
        "tiles.groundRelief.appearZoom" to appearZoom?.json(),
        "tiles.groundRelief.collapseZoom" to collapseZoom?.json(),
        "tiles.groundRelief.collapsesWhereTerrainIsMissing" to collapsesWhereTerrainIsMissing?.json(),
        "tiles.groundRelief.transitionSeconds" to transitionSeconds?.coerceAtLeast(0.0)?.json(),
        "tiles.groundRelief.cameraTerrainZoom" to cameraTerrainZoom?.coerceAtLeast(0)?.json(),
        "tiles.groundRelief.displacementMaximumZoom" to displacementMaximumZoom?.coerceAtLeast(0)?.json(),
        "tiles.groundRelief.maximumConcurrentLoads" to maximumConcurrentLoads?.coerceAtLeast(1)?.json(),
        "tiles.groundRelief.releasedCacheBytes" to releasedCacheBytes?.coerceAtLeast(0)?.json(),
        "tiles.groundRelief.cameraClearanceMetres" to cameraClearanceMetres?.json(),
        "tiles.groundRelief.castsShadows" to castsShadows?.json(),
    )

    /**
     * Where the ground relief reads its heights from: terrain tiles at a
     * URL template, in an encoding, with the credit their license asks
     * for. Mapterhorn's open terrain in the engine's style files. The
     * source alone: the relief is turned on and drawn by [groundRelief],
     * whichever order the two are written in.
     *
     *     settings
     *         .terrain(ImmersiveMapTerrainSource("https://terrain.example.com/{z}/{x}/{y}.png", ImmersiveMapGroundReliefEncoding.MAPBOX, "© Example Terrain"))
     *         .groundRelief(isEnabled = true)
     */
    fun terrain(source: ImmersiveMapTerrainSource) = changed("tiles.groundRelief.source" to source.json())

    /**
     * How the country around the point the camera looks at is read as
     * mountains or a plain, the reading `onTerrainSurroundingsChange`
     * reports ([ImmersiveMapTerrainSurroundings]): the radius of the disc
     * of terrain read around the point, at least a metre, the spans of its
     * heights under which it is a plain and from which it is mountains
     * (the band between them the kind's hysteresis), and how long the
     * reading takes to go half the way to a new one, in seconds (0 follows
     * at once). 4000, 150, 600 and 0.5 in the engine's style files. Null
     * leaves a value as it is:
     *
     *     settings.terrainSurroundings(sampleRadiusMetres = 6000f, mountainsAboveMetres = 800f)
     */
    fun terrainSurroundings(
        sampleRadiusMetres: Float? = null,
        plainBelowMetres: Float? = null,
        mountainsAboveMetres: Float? = null,
        smoothingHalfLife: Double? = null,
    ) = changed(
        "tiles.groundRelief.surroundings.sampleRadiusMetres" to sampleRadiusMetres?.coerceAtLeast(1f)?.json(),
        "tiles.groundRelief.surroundings.plainBelowMetres" to plainBelowMetres?.coerceAtLeast(0f)?.json(),
        "tiles.groundRelief.surroundings.mountainsAboveMetres" to mountainsAboveMetres?.coerceAtLeast(0f)?.json(),
        "tiles.groundRelief.surroundings.smoothingHalfLife" to smoothingHalfLife?.coerceAtLeast(0.0)?.json(),
    )

    // The credits.

    /**
     * The badge of the data's credits. [margin] is the distance between
     * the badge and the map's edges in density-independent pixels, after
     * the system's bars: zero, as in the engine's style files, keeps the
     * badge tight in its corner. With [respectsBottomSafeArea] a badge at
     * the bottom stays above the gesture bar, and without it the badge
     * sits on the bottom edge, moved in from the sides clear of the
     * screen's rounded corners. [textColor] is the line's colour, white
     * in the engine's style files, and a colour with an alpha under 255
     * makes the badge translucent. With [emphasizesLeadingCredit] the
     * first credit is bold and the rest a shade dimmer.
     *
     * [showsEngineCredit] keeps the engine's own credit, "Powered by
     * ImmersiveMap", at the start of the line: a courtesy and no term of
     * a licence. A line too wide for the map scrolls from its start to
     * its end and back while [scrollsWhenOverflowing], [scrollSpeed]
     * density-independent pixels a second with [scrollPauseSeconds] of
     * rest at each end. With the system's animations off it is cut with an ellipsis.
     *
     * A hidden badge leaves the data's credit to the app: the licences of
     * the map's data ask for it near the map. [isProvidedExternally] says
     * that the app shows it, which is all it does.
     */
    fun attributionSettings(
        isVisible: Boolean? = null,
        size: ImmersiveMapAttributionSize? = null,
        position: ImmersiveMapAttributionPosition? = null,
        margin: Float? = null,
        respectsBottomSafeArea: Boolean? = null,
        @ColorInt textColor: Int? = null,
        emphasizesLeadingCredit: Boolean? = null,
        isProvidedExternally: Boolean? = null,
        showsEngineCredit: Boolean? = null,
        scrollsWhenOverflowing: Boolean? = null,
        scrollSpeed: Float? = null,
        scrollPauseSeconds: Float? = null,
    ) = changed(
        "attribution.isVisible" to isVisible?.json(),
        "attribution.size" to size?.key?.json(),
        "attribution.position" to position?.key?.json(),
        "attribution.margin" to margin?.coerceAtLeast(0f)?.json(),
        "attribution.respectsBottomSafeArea" to respectsBottomSafeArea?.json(),
        "attribution.textColor" to textColor?.let { JSONArray(listOf(Color.red(it), Color.green(it), Color.blue(it), Color.alpha(it)).map { channel -> channel / 255.0 }).toString() },
        "attribution.emphasizesLeadingCredit" to emphasizesLeadingCredit?.json(),
        "attribution.isProvidedExternally" to isProvidedExternally?.json(),
        "attribution.showsEngineCredit" to showsEngineCredit?.json(),
        "attribution.scrollsWhenOverflowing" to scrollsWhenOverflowing?.json(),
        "attribution.scrollSpeed" to scrollSpeed?.json(),
        "attribution.scrollPauseSeconds" to scrollPauseSeconds?.coerceAtLeast(0f)?.json(),
    )

    /**
     * The credit the badge shows in place of the hosted tiles': an app
     * that draws its own data states the credit of that data. Null is the
     * hosted tiles' credit again. [ImmersiveMapAttribution.none] takes
     * the whole credit off the badge, the overview's with it, and leaves
     * it to the app to show.
     */
    fun attribution(attribution: ImmersiveMapAttribution?) = changed("attribution.attributionOverride" to (attribution?.json() ?: NULL))

    /** The line's own colour again: the badge's white. */
    fun noAttributionTextColor() = changed("attribution.textColor" to NULL)

    /** Says that the app shows the data's credit itself, in an overlay or a screen of its own: a hidden badge is then no news. Nothing else changes. */
    fun attributionProvidedExternally(isProvidedExternally: Boolean = true) = changed("attribution.isProvidedExternally" to isProvidedExternally.json())

    // The tiles.

    /**
     * The tiles from a PMTiles archive such as
     * `https://tiles.example.com/planet.pmtiles`. The query string is sent
     * as written, so a key can live in the URL, and [headers] are added to
     * every request, for credentials that travel as headers.
     *
     * A `file:` URL or a path reads the archive from the device, which is
     * how an app ships a map and renders it with no network at all. An
     * archive among the app's assets is [ImmersiveMapTileArchive.asset].
     */
    fun tileArchive(archiveUrl: String, headers: Map<String, String> = emptyMap()) = changed(
        TILE_ARCHIVE_URL to archiveUrl.json(),
        "tiles.network.tileRequestHeaders" to JSONObject(headers).toString(),
    )

    /**
     * The tiles from a PMTiles archive on a host, in a file of the device,
     * or among the app's assets, read in place from the app's package. An
     * archive on the device is how an app ships a map and renders it with
     * no network at all:
     *
     *     ImmersiveMapSettings(ImmersiveMapStyleFile.day)
     *         .tileArchive(ImmersiveMapTileArchive.asset("city.pmtiles"))
     *
     * [headers] are added to every request of an archive on a host. The map
     * reads how deep the archive goes from its header, and asks for no
     * tile deeper. The archive's data credit is stated with [attribution].
     */
    fun tileArchive(archive: ImmersiveMapTileArchive, headers: Map<String, String> = emptyMap()) = tileArchive(archive.location, headers)

    /**
     * The tiles by address, such as
     * `https://tiles.example.com/{z}/{x}/{y}.mvt`, down to [maximumZoom],
     * every request carrying [headers].
     */
    fun tileURLTemplate(template: String, maximumZoom: Int, headers: Map<String, String> = emptyMap()) = changed(
        TILE_ARCHIVE_URL to NULL,
        "tiles.network.tileURLTemplate" to template.json(),
        "tiles.network.tileURLMaximumZoom" to maximumZoom.json(),
        "tiles.network.tileRequestHeaders" to JSONObject(headers).toString(),
    )

    /**
     * The most tiles read and parsed at once, 4 in the engine's style
     * files. The device's cores decide under it: one is always left to the
     * frames. Lower it when a fast zoom crowds a small device.
     */
    fun tileParsing(maximumConcurrentParses: Int) = changed("tiles.parsing.maximumConcurrentParses" to maximumConcurrentParses.coerceAtLeast(1).json())

    /**
     * The tiles kept on the disk, under the app's cache folder: whether
     * they are kept at all, how long, how much of the disk they may take,
     * the oldest leaving past it, and whether the disk is emptied once as
     * the app starts. Android keeps the tiles as they were fetched, so
     * they stay good across a change of the style. A null value is left as
     * the style file has it.
     */
    fun tileCache(
        isEnabled: Boolean? = null,
        timeToLive: kotlin.time.Duration? = null,
        sizeInBytes: Long? = null,
        clearDiskCachesOnLaunch: Boolean? = null,
    ) = changed(
        "tiles.cache.preparedTileCacheEnabled" to isEnabled?.json(),
        "tiles.cache.preparedDiskTimeToLive" to timeToLive?.inWholeSeconds?.coerceAtLeast(0)?.json(),
        "tiles.cache.preparedDiskCacheSizeInBytes" to sizeInBytes?.coerceAtLeast(0)?.json(),
        "tiles.cache.clearDiskCachesOnLaunch" to clearDiskCachesOnLaunch?.json(),
    )

    /**
     * The deepest zoom of the tiles the map asks its source for, or the
     * source's own with null. Past it the camera keeps zooming over the
     * deepest tiles.
     */
    fun tileMaximumZoomLevel(maximumZoomLevel: Int?) = changed("tiles.coverage.maximumZoomLevel" to (maximumZoomLevel?.json() ?: NULL))

    /**
     * The overview of the globe laid into the tiles of the low zooms, or
     * not, and the camera's zoom its credit stays on the line up to.
     * [source] is where its tiles come from: the engine's own archive, or
     * one of the app's in the same layers, which then credits itself
     * ([attribution]). Null leaves a value as it is.
     */
    fun overviewTiles(isEnabled: Boolean? = null, creditMaximumZoom: Double? = null, source: ImmersiveMapOverviewSource? = null) = changed(
        "tiles.overview.isEnabled" to isEnabled?.json(),
        "tiles.overview.creditMaximumZoom" to creditMaximumZoom?.json(),
        "tiles.overview.source" to source?.json(),
    )

    // The style.

    /**
     * Changes the theme of the built-in style the style file draws by:
     * the file's colours and the looks of its labels with a few
     * differences made in code.
     *
     *     settings.mapTheme {
     *         color("layers.water", 0xFF99C7EB.toInt())
     *         number("labels.city.sizePoints", 17)
     *     }
     *
     * A value is named by its path in the file's `mapStyle.theme`, which
     * the style file's schema lists. A path the theme does not have, or a
     * value it cannot hold, shows in the map's place when the settings
     * are taken.
     */
    fun mapTheme(change: ImmersiveMapThemeChanges.() -> Unit): ImmersiveMapSettings {
        val theme = ImmersiveMapThemeChanges().apply(change)
        return changed(*theme.changes.map { (path, value) -> "mapStyle.theme.$path" to value }.toTypedArray())
    }

    // The labels.

    /**
     * The labels shown or hidden, whether the tiles carry them at all, and
     * where the glyphs of their text come from. [isEnabled] applies at
     * once and prepares no tile again, so a control the user flips can
     * drive it. [isPrepared] is for a map that never shows a label: off,
     * the tiles are prepared without their text, which loads them for
     * less, and a change prepares them again.
     */
    fun labels(isEnabled: Boolean? = null, isPrepared: Boolean? = null, glyphs: ImmersiveMapGlyphs? = null) = changed(
        "labels.isEnabled" to isEnabled?.json(),
        "labels.isPrepared" to isPrepared?.json(),
        "labels.glyphs" to glyphs?.let { if (it == ImmersiveMapGlyphs.SYSTEM) "system" else "baked" }?.json(),
    )

    /**
     * The language the names are written in, by its code (`"en"`, `"ru"`),
     * and what a label shows for a feature with no name in it. A file that
     * names no language writes the names in the device's.
     */
    fun labelSettings(language: String? = null, fallbackPolicy: ImmersiveMapLabelFallbackPolicy? = null) = changed(
        "labels.language" to language?.let { JSONObject().put("code", it).toString() },
        "labels.fallbackPolicy" to fallbackPolicy?.key?.json(),
    )

    /**
     * How the labels are laid out and shown (the style file's
     * `labels.base` and `labels.road`): the cell of the grid they collide
     * in and the room kept between them, in points, the seconds one fades
     * in and out in, how small a far label of a tilted map gets, and how
     * far from the camera the local detail is kept, metres. A road's name
     * is not written along a bend sharper than [maxGlyphTurnRadians] from
     * letter to letter, and from [hidesBehindBuildingsFromZoom] the
     * buildings hide the names behind them.
     */
    fun labelLayout(
        gridCellSizePoints: Float? = null,
        fadeInSeconds: Double? = null,
        fadeOutSeconds: Double? = null,
        collisionSpacingPoints: Float? = null,
        perspectiveMinimumScale: Float? = null,
        localDetailMaximumDistanceMeters: Float? = null,
        maxGlyphTurnRadians: Float? = null,
        hidesBehindBuildingsFromZoom: Double? = null,
    ) = changed(
        "labels.base.gridCellSizePoints" to gridCellSizePoints?.json(),
        "labels.base.fadeInSeconds" to fadeInSeconds?.json(),
        "labels.base.fadeOutSeconds" to fadeOutSeconds?.json(),
        "labels.base.collisionSpacingPoints" to collisionSpacingPoints?.json(),
        "labels.base.perspectiveMinimumScale" to perspectiveMinimumScale?.json(),
        "labels.base.localDetailMaximumDistanceMeters" to localDetailMaximumDistanceMeters?.json(),
        "labels.road.maxGlyphTurnRadians" to maxGlyphTurnRadians?.json(),
        "labels.road.hidesBehindBuildingsFromZoom" to hidesBehindBuildingsFromZoom?.json(),
    )

    // The scene.

    /**
     * Leaves the space round the globe unpainted: no background, no stars,
     * and the map's view transparent there, so the app's own background
     * shows through and around the globe. The globe itself stays opaque,
     * and the flat map still covers the view. Such a map is drawn in the
     * view's own layer, not on a surface of its own, which costs the
     * system one more copy of every frame: for a globe shown as a part of
     * a screen, not for a map that fills it.
     */
    fun transparentSpace(isTransparent: Boolean = true) = changed("scene.space.isTransparent" to isTransparent.json())

    /** The colour of the space behind the map, by the zoom. */
    fun spaceColor(clearColor: ImmersiveMapRGBACurve) = changed("scene.space.clearColor" to clearColor.json)

    /**
     * The stars behind the globe: how many, their sizes in pixels and how
     * bright they are, from the dimmest to the brightest, and the shell
     * they stand in round the planet.
     */
    fun starfield(
        starCount: Int? = null,
        sizeMin: Float? = null,
        sizeMax: Float? = null,
        brightnessMin: Float? = null,
        brightnessMax: Float? = null,
        near: Float? = null,
        far: Float? = null,
        radiusScale: Float? = null,
    ) = changed(
        "scene.starfield.starCount" to starCount?.coerceAtLeast(0)?.json(),
        "scene.starfield.sizeMin" to sizeMin?.json(),
        "scene.starfield.sizeMax" to sizeMax?.json(),
        "scene.starfield.brightnessMin" to brightnessMin?.json(),
        "scene.starfield.brightnessMax" to brightnessMax?.json(),
        "scene.starfield.near" to near?.json(),
        "scene.starfield.far" to far?.json(),
        "scene.starfield.radiusScale" to radiusScale?.json(),
    )

    /**
     * Where the light of the plane comes from: the direction to the sun,
     * x east, y north and z up. The buildings are shaded by it and cast
     * their shadows away from it.
     */
    fun sceneLight(x: Float, y: Float, z: Float) = changed("scene.light.direction" to "[$x,$y,$z]")

    /** The globe's atmosphere: the halo around the planet and the glow on the surface toward the limb. */
    fun atmosphere(isEnabled: Boolean = true) = changed("scene.atmosphere.isEnabled" to isEnabled.json())

    /**
     * The atmosphere's look: its colour, how bright and how thick it is,
     * and how much the sun's side of the planet has of it, each by the zoom.
     */
    fun atmosphereSettings(
        isEnabled: Boolean? = null,
        color: ImmersiveMapRGBCurve? = null,
        intensity: ImmersiveMapZoomCurve? = null,
        thickness: ImmersiveMapZoomCurve? = null,
        sunInfluence: ImmersiveMapZoomCurve? = null,
    ) = changed(
        "scene.atmosphere.isEnabled" to isEnabled?.json(),
        "scene.atmosphere.color" to color?.json,
        "scene.atmosphere.intensity" to intensity?.json,
        "scene.atmosphere.thickness" to thickness?.json,
        "scene.atmosphere.sunInfluence" to sunInfluence?.json,
    )

    /** The flat map's sky on or off. Off leaves the sky the clear colour. */
    fun fog(isEnabled: Boolean = true) = changed("scene.fog.isEnabled" to isEnabled.json())

    /** The flat map's sky: its colour overhead and at the horizon, by the zoom. */
    fun fogSettings(isEnabled: Boolean? = null, skyColor: ImmersiveMapRGBCurve? = null, horizonColor: ImmersiveMapRGBCurve? = null) = changed(
        "scene.fog.isEnabled" to isEnabled?.json(),
        "scene.fog.skyColor" to skyColor?.json,
        "scene.fog.horizonColor" to horizonColor?.json,
    )

    /**
     * The fog on the ground of the flat map: how dense it is a kilometre,
     * how high it stands, how far from the camera it starts and over what
     * distance it comes in, metres, and the most it hides, each by the
     * zoom. Its colour is the sky's with [takesSkyColor], or [color].
     * With [heightsFromSeaLevel] the heights are from sea level, the
     * density stated at [baseAltitudeMeters].
     */
    fun groundFog(
        isEnabled: Boolean = true,
        densityPerKilometer: ImmersiveMapZoomCurve? = null,
        heightMeters: ImmersiveMapZoomCurve? = null,
        startDistanceMeters: ImmersiveMapZoomCurve? = null,
        startSoftnessMeters: ImmersiveMapZoomCurve? = null,
        color: ImmersiveMapRGBCurve? = null,
        maximumOpacity: ImmersiveMapZoomCurve? = null,
        veilsBuildings: Boolean? = null,
        takesSkyColor: Boolean? = null,
        heightsFromSeaLevel: Boolean? = null,
        baseAltitudeMeters: Float? = null,
    ) = changed(
        "scene.groundFog.isEnabled" to isEnabled.json(),
        "scene.groundFog.densityPerKilometer" to densityPerKilometer?.json,
        "scene.groundFog.heightMeters" to heightMeters?.json,
        "scene.groundFog.startDistanceMeters" to startDistanceMeters?.json,
        "scene.groundFog.startSoftnessMeters" to startSoftnessMeters?.json,
        "scene.groundFog.color" to color?.json,
        "scene.groundFog.maximumOpacity" to maximumOpacity?.json,
        "scene.groundFog.veilsBuildings" to veilsBuildings?.json(),
        "scene.groundFog.takesSkyColor" to takesSkyColor?.json(),
        "scene.groundFog.heightsFromSeaLevel" to heightsFromSeaLevel?.json(),
        "scene.groundFog.baseAltitudeMeters" to baseAltitudeMeters?.json(),
    )

    /**
     * The air over the mountains, the same values as [groundFog]: the
     * frame draws the air between the plain's ([groundFog]) and this one by
     * how mountainous the country around the camera reads
     * (`onTerrainSurroundingsChange`, tuned with [terrainSurroundings]), so
     * a pan from a plain into a range fades one air into the other. The
     * engine's style files have a mountain air. A null leaves a value as
     * it is:
     *
     *     settings.mountainGroundFog(
     *         densityPerKilometer = ImmersiveMapZoomCurve(7.0 to 0.02, 12.0 to 0.02, 16.0 to 1.4, 22.0 to 6.0, interpolation = ImmersiveMapCurveInterpolation.Geometric),
     *         baseAltitudeMeters = 1500f,
     *     )
     *
     * With every value given the mountain air is set whole. With some, the
     * others stay as the style file has them, and nothing changes where
     * the file has no mountain air ([noMountainGroundFog]).
     */
    fun mountainGroundFog(
        isEnabled: Boolean = true,
        densityPerKilometer: ImmersiveMapZoomCurve? = null,
        heightMeters: ImmersiveMapZoomCurve? = null,
        startDistanceMeters: ImmersiveMapZoomCurve? = null,
        startSoftnessMeters: ImmersiveMapZoomCurve? = null,
        color: ImmersiveMapRGBCurve? = null,
        maximumOpacity: ImmersiveMapZoomCurve? = null,
        veilsBuildings: Boolean? = null,
        takesSkyColor: Boolean? = null,
        heightsFromSeaLevel: Boolean? = null,
        baseAltitudeMeters: Float? = null,
    ): ImmersiveMapSettings {
        val values = listOf(
            "isEnabled" to isEnabled.json(),
            "densityPerKilometer" to densityPerKilometer?.json,
            "heightMeters" to heightMeters?.json,
            "startDistanceMeters" to startDistanceMeters?.json,
            "startSoftnessMeters" to startSoftnessMeters?.json,
            "color" to color?.json,
            "maximumOpacity" to maximumOpacity?.json,
            "veilsBuildings" to veilsBuildings?.json(),
            "takesSkyColor" to takesSkyColor?.json(),
            "heightsFromSeaLevel" to heightsFromSeaLevel?.json(),
            "baseAltitudeMeters" to baseAltitudeMeters?.json(),
        )
        val parts = MOUNTAIN_FOG_VALUES.map { "scene.mountainGroundFog?.$it" }.toTypedArray()
        if (values.all { it.second != null }) {
            // Set whole, the air is not also patched by an earlier modifier's part.
            val whole = values.joinToString(",", "{", "}") { (name, value) -> "${JSONObject.quote(name)}:$value" }
            return without(*parts).changed("scene.mountainGroundFog" to whole)
        }
        return changed(*values.map { (name, value) -> "scene.mountainGroundFog?.$name" to value }.toTypedArray())
    }

    /** One air everywhere: the plain's ([groundFog]) over the mountains too. */
    fun noMountainGroundFog() =
        changed("scene.mountainGroundFog" to NULL).without(*MOUNTAIN_FOG_VALUES.map { "scene.mountainGroundFog?.$it" }.toTypedArray())

    /**
     * The sun on the globe on or off, the place on the Earth it stands
     * over, how dark the night side is, how soft the line between day and
     * night, and the colour of the night, each by the zoom.
     */
    fun globeLight(
        isEnabled: Boolean = true,
        subsolarLatitudeDegrees: Float? = null,
        subsolarLongitudeDegrees: Float? = null,
        strength: ImmersiveMapZoomCurve? = null,
        terminatorSoftness: ImmersiveMapZoomCurve? = null,
        nightColor: ImmersiveMapRGBCurve? = null,
    ) = changed(
        "scene.globeLight.isEnabled" to isEnabled.json(),
        "scene.globeLight.subsolarLatitudeDegrees" to subsolarLatitudeDegrees?.json(),
        "scene.globeLight.subsolarLongitudeDegrees" to subsolarLongitudeDegrees?.json(),
        "scene.globeLight.strength" to strength?.json,
        "scene.globeLight.terminatorSoftness" to terminatorSoftness?.json,
        "scene.globeLight.nightColor" to nightColor?.json,
    )

    /**
     * The zoom the buildings stand from and the seconds they rise out of
     * the ground in. A rise of zero stands them up at once.
     */
    fun buildingExtrusion(buildingsMinimumZoom: Double? = null, riseSeconds: Double? = null) = changed(
        "scene.extrusion.buildingsMinimumZoom" to buildingsMinimumZoom?.json(),
        "scene.extrusion.riseSeconds" to riseSeconds?.coerceAtLeast(0.0)?.json(),
    )

    /**
     * How the far rings' ground, drawn from pictures of its tiles, reads
     * them: `maximumAnisotropy` is the most texels read along a slanted
     * pixel, 1 to 16, and `mipLevelBias` is added to the level the GPU
     * picks, below zero sharper and above softer. The map is made again for it.
     */
    fun tileRasterization(maximumAnisotropy: Int? = null, mipLevelBias: Double? = null) = changed(
        "tiles.rasterization.maximumAnisotropy" to maximumAnisotropy?.coerceIn(1, 16)?.json(),
        "tiles.rasterization.mipLevelBias" to mipLevelBias?.json(),
    )

    /** How far past the ground the camera sees the far rings' pictures reach, as a share of it. */
    fun tileCoverage(rasterBandMarginShare: Double) = changed("tiles.coverage.rasterBandMarginShare" to rasterBandMarginShare.coerceAtLeast(0.0).json())

    /**
     * The shadows the sun casts on the flat map: the buildings' on the
     * ground and on each other, and each tree's on the ground. `strength`
     * is how dark they are, from the zoom they come in at. `nearCoverageMeters`
     * and `farCoverageMeters` are the ground the sharp near window of the
     * light and the coarse far one reach, `mapResolution` the side of each
     * window's map in texels (256 to 4096), `maxCasterHeightMeters` the
     * tallest thing whose shadow is whole, `normalOffsetTexels` how far along
     * its normal a surface is read from, `softness` how wide a shadow's edge
     * is blurred (1 to 2.5) and `tint` the colour a shadow leaves of the light.
     */
    fun shadows(
        isEnabled: Boolean = true,
        strength: ImmersiveMapZoomCurve? = null,
        mapResolution: Int? = null,
        nearCoverageMeters: ImmersiveMapZoomCurve? = null,
        farCoverageMeters: ImmersiveMapZoomCurve? = null,
        maxCasterHeightMeters: Double? = null,
        normalOffsetTexels: Double? = null,
        softness: ImmersiveMapZoomCurve? = null,
        tint: ImmersiveMapRGBCurve? = null,
    ) = changed(
        "scene.shadows.isEnabled" to isEnabled.json(),
        "scene.shadows.strength" to strength?.json,
        "scene.shadows.mapResolution" to mapResolution?.json(),
        "scene.shadows.nearCoverageMeters" to nearCoverageMeters?.json,
        "scene.shadows.farCoverageMeters" to farCoverageMeters?.json,
        "scene.shadows.maxCasterHeightMeters" to maxCasterHeightMeters?.json(),
        "scene.shadows.normalOffsetTexels" to normalOffsetTexels?.json(),
        "scene.shadows.softness" to softness?.json,
        "scene.shadows.tint" to tint?.json,
    )

    /** The trees of the woods and the parks. */
    fun trees(
        isEnabled: Boolean? = null,
        minimumZoom: Double? = null,
        fullDensityZoom: Double? = null,
        nearDetailZoom: Double? = null,
        maximumPerTile: Int? = null,
    ) = changed(
        "scene.trees.isEnabled" to isEnabled?.json(),
        "scene.trees.minimumZoom" to minimumZoom?.json(),
        "scene.trees.fullDensityZoom" to fullDensityZoom?.json(),
        "scene.trees.nearDetailZoom" to nearDetailZoom?.json(),
        "scene.trees.maximumPerTile" to maximumPerTile?.coerceAtLeast(0)?.json(),
    )

    // The pins.

    /**
     * How the app's pins look and crowd ([ImmersiveMapPinsController]).
     * [size] is the side of a pin's picture as the map keeps it, and
     * [sizeScale] the pin's side on the screen in those. Where pins crowd
     * they push each other up to [maxOffsetPx] from their places, shrink
     * down to [compressedScale] and, [groupingThreshold] and more in one
     * place, gather into a flower: with [spreadsApart] false each stands
     * where it is put. The sides, widths and distances on the screen are
     * pixels of a display of two pixels a point, and grow or shrink with
     * the map's density, so a pin keeps its size beside the labels.
     * [atlasSizePx] and [atlasPagesMax] bound the memory of the pins'
     * pictures, which is taken a page at a time as pictures come.
     */
    fun pinSettings(
        shape: ImmersiveMapPinShape? = null,
        size: ImmersiveMapPinSize? = null,
        sizeScale: Float? = null,
        compressedScale: Float? = null,
        atlasSizePx: Int? = null,
        atlasPagesMax: Int? = null,
        borderWidthPx: Float? = null,
        @ColorInt borderColor: Int? = null,
        @ColorInt fillColor: Int? = null,
        contentInset: Float? = null,
        @ColorInt beamColor: Int? = null,
        collisionPaddingPx: Float? = null,
        groupingThreshold: Int? = null,
        maxOffsetPx: Float? = null,
        collisionIterations: Int? = null,
        springK: Float? = null,
        smoothing: Float? = null,
        spreadsApart: Boolean? = null,
    ) = changed(
        "pins.shape" to shape?.json,
        "pins.size" to size?.pixels?.json(),
        "pins.sizeScale" to sizeScale?.json(),
        "pins.compressedScale" to compressedScale?.json(),
        "pins.atlasSizePx" to atlasSizePx?.json(),
        "pins.atlasPagesMax" to atlasPagesMax?.json(),
        "pins.borderWidthPx" to borderWidthPx?.json(),
        "pins.borderColor" to borderColor?.colorJson(),
        "pins.fillColor" to fillColor?.colorJson(),
        "pins.contentInset" to contentInset?.json(),
        "pins.beamColor" to beamColor?.colorJson(),
        "pins.collisionPaddingPx" to collisionPaddingPx?.json(),
        "pins.groupingThreshold" to groupingThreshold?.json(),
        "pins.maxOffsetPx" to maxOffsetPx?.json(),
        "pins.collisionIterations" to collisionIterations?.json(),
        "pins.springK" to springK?.json(),
        "pins.smoothing" to smoothing?.json(),
        "pins.spreadsApart" to spreadsApart?.json(),
    )

    // The tile grid.

    /**
     * How the tile grid looks and what its taps do
     * ([ImmersiveMapTileGridController]). The grid shows the tiles of the
     * zooms in [zoomRange], the one the camera's zoom is at, and hides
     * while a tile is narrower on screen than [minimumTileScreenPoints],
     * its texts while one is narrower than [labelMinimumTileScreenPoints].
     * No more than [maximumDrawnTiles] are drawn in a frame, the nearest
     * to where the camera looks first. A text is the tile's numbers in
     * [labelFormat], unless the controller gives one, and takes no more of
     * its tile than [labelMaximumWidthShare] and [labelMaximumHeightShare],
     * each from zero to one. The widths and sizes are dp.
     * [isTapSelectionEnabled] off leaves the selection to the app's code,
     * [selectionGesture] is the gesture that picks a tile, and
     * [selectionMode] whether the taps keep many tiles selected or one.
     */
    fun tileGridSettings(
        zoomRange: IntRange? = null,
        minimumTileScreenPoints: Float? = null,
        labelMinimumTileScreenPoints: Float? = null,
        maximumDrawnTiles: Int? = null,
        @ColorInt lineColor: Int? = null,
        lineWidthPoints: Float? = null,
        @ColorInt labelColor: Int? = null,
        @ColorInt labelHaloColor: Int? = null,
        labelHaloWidthPoints: Float? = null,
        @ColorInt selectedFillColor: Int? = null,
        labelFormat: ImmersiveMapTileGridLabelFormat? = null,
        labelMaximumWidthShare: Float? = null,
        labelMaximumHeightShare: Float? = null,
        isTapSelectionEnabled: Boolean? = null,
        selectionGesture: ImmersiveMapTileGridSelectionGesture? = null,
        selectionMode: ImmersiveMapTileGridSelectionMode? = null,
    ) = changed(
        "tileGrid.zoomRange" to zoomRange?.let { range ->
            // Within the zooms a tile is named at, the last no lower than the first.
            val first = range.first.coerceIn(0, ImmersiveMapTileID.MAXIMUM_ZOOM)
            "[$first,${range.last.coerceIn(first, ImmersiveMapTileID.MAXIMUM_ZOOM)}]"
        },
        "tileGrid.minimumTileScreenPoints" to minimumTileScreenPoints?.coerceAtLeast(1f)?.json(),
        "tileGrid.labelMinimumTileScreenPoints" to labelMinimumTileScreenPoints?.coerceAtLeast(1f)?.json(),
        "tileGrid.maximumDrawnTiles" to maximumDrawnTiles?.coerceAtLeast(0)?.json(),
        "tileGrid.lineColor" to lineColor?.colorJson(),
        "tileGrid.lineWidthPoints" to lineWidthPoints?.coerceAtLeast(0f)?.json(),
        "tileGrid.labelColor" to labelColor?.colorJson(),
        "tileGrid.labelHaloColor" to labelHaloColor?.colorJson(),
        "tileGrid.labelHaloWidthPoints" to labelHaloWidthPoints?.coerceAtLeast(0f)?.json(),
        "tileGrid.selectedFillColor" to selectedFillColor?.colorJson(),
        "tileGrid.labelFormat" to labelFormat?.key?.json(),
        "tileGrid.labelMaximumWidthShare" to labelMaximumWidthShare?.coerceIn(0f, 1f)?.json(),
        "tileGrid.labelMaximumHeightShare" to labelMaximumHeightShare?.coerceIn(0f, 1f)?.json(),
        "tileGrid.isTapSelectionEnabled" to isTapSelectionEnabled?.json(),
        "tileGrid.selectionGesture" to selectionGesture?.key?.json(),
        "tileGrid.selectionMode" to selectionMode?.key?.json(),
    )

    /**
     * What the taps on the tile grid may select: no more than [limit]
     * tiles at once, and only tiles that overlap [selectableBounds]. Both
     * are set as given: null is a value here, no limit and the whole map.
     * A tap past either is told to
     * [ImmersiveMapTileGridController.onTapRejected], and the app's own
     * code selects what it likes.
     */
    fun tileGridSelection(limit: Int?, selectableBounds: ImmersiveMapGeoBounds?) = changed(
        "tileGrid.selectionLimit" to (limit?.coerceAtLeast(0)?.json() ?: NULL),
        "tileGrid.selectableBounds" to (selectableBounds?.let { JSONObject().put("southWest", it.southWest.json()).put("northEast", it.northEast.json()).toString() } ?: NULL),
    )

    // The models.

    /**
     * Loads the 3D models of the map's buildings from an archive of model
     * tiles. A map shows the models of the hosted archive in the engine's
     * style files, and this points it at another one:
     *
     *     ImmersiveMapSettings(ImmersiveMapStyleFile.day)
     *         .modelArchive("https://tiles.example.com/models.pmtiles")
     *
     * `modelArchive(null)` turns the models off.
     *
     * The archive is one PMTiles v3 file whose tiles hold models ready for
     * the GPU, at up to three levels of detail: the zoom 14 tiles the
     * lightest, zoom 15 the middle ones, zoom 16 the models in full. It is
     * read over HTTP range requests like the map's archive, and apart from
     * it: the models of the tiles in view are requested as the camera
     * moves, kept on disk once loaded, and released from memory when the
     * camera has left them and the budget is passed. [headers] are added
     * to every request, and a `file:` URL or a path reads the archive from
     * the device. An archive among the app's assets is
     * [ImmersiveMapTileArchive.asset].
     *
     * The models show on the flat map, one level of detail at a time by
     * the camera zoom. While a model is drawn, the building of the
     * building tiles that names it is not ([buildingTiles]).
     *
     * The source alone: how the models load and draw, the zooms of the
     * levels among it, is [modelArchiveSettings], whichever order the two
     * are written in.
     */
    fun modelArchive(archiveUrl: String?, headers: Map<String, String> = emptyMap()) = changed(
        MODEL_ARCHIVE_URL to (archiveUrl?.json() ?: NULL),
        "modelArchive.requestHeaders" to JSONObject(headers).toString(),
    )

    /**
     * The models from an archive on a host, in a file of the device, or
     * among the app's assets, read in place from the app's package, as
     * [modelArchive] with its URL says.
     */
    fun modelArchive(archive: ImmersiveMapTileArchive, headers: Map<String, String> = emptyMap()) = modelArchive(archive.location, headers)

    /**
     * How the models of the model archive load and draw. A null is left
     * as it is, and the values hold whichever archive [modelArchive]
     * names, before or after it:
     *
     *     settings.modelArchiveSettings(depthBias = minimumZoom = 14.0)
     *
     * [memoryBudgetInBytes] is the GPU memory the loaded model tiles may
     * hold and [diskCacheSizeInBytes] the quota of those kept on disk.
     * [depthBias] draws the models nearer in depth than they stand, by a
     * share of their distance from the camera, by the camera zoom, for an
     * archive whose models stand over buildings that do not name them. It
     * is 0 in the engine's style files.
     *
     * The zooms say which level of detail the camera sees. [minimumZoom]
     * is the camera zoom the models draw from, at the lightest level, 13
     * in the engine's style files. [mediumDetailZoom] is the zoom the
     * middle level shows from, 15 in the engine's style files, and
     * [highDetailZoom] the zoom the models show in full from, 16 there.
     * [detailSwitchMargin] is how far back under a level's zoom the camera
     * goes before the level before it returns, 0.15 of a zoom level in the
     * engine's style files, so a camera resting on a level's zoom does not
     * swap the two with every small move.
     */
    fun modelArchiveSettings(
        memoryBudgetInBytes: Long? = null,
        diskCacheSizeInBytes: Long? = null,
        depthBias: ImmersiveMapZoomCurve? = null,
        minimumZoom: Double? = null,
        mediumDetailZoom: Double? = null,
        highDetailZoom: Double? = null,
        detailSwitchMargin: Double? = null,
    ) = changed(
        "modelArchive.memoryBudgetInBytes" to memoryBudgetInBytes?.coerceAtLeast(0)?.json(),
        "modelArchive.diskCacheSizeInBytes" to diskCacheSizeInBytes?.coerceAtLeast(0)?.json(),
        "modelArchive.depthBias" to depthBias?.json,
        "modelArchive.minimumZoom" to minimumZoom?.json(),
        "modelArchive.mediumDetailZoom" to mediumDetailZoom?.json(),
        "modelArchive.highDetailZoom" to highDetailZoom?.json(),
        "modelArchive.detailSwitchMargin" to detailSwitchMargin?.json(),
    )

    // The buildings.

    /**
     * Takes the map's buildings from tiles by address, or from none:
     *
     *     ImmersiveMapSettings(ImmersiveMapStyleFile.day)
     *         .buildingTiles("https://tiles.example.com/buildings/{z}/{x}/{y}.mvt")
     *
     * The tiles are of zooms 13, 14 and 15. The buildings of the map's own
     * tiles are never drawn from zoom 13 on, so `buildingTiles(null)` is a
     * map without buildings there. The tiles load apart from the map's and
     * from the models', none waiting for another. Each is kept on disk with
     * its ETag, and a session asks the host once whether it has changed.
     * [headers] are added to every request.
     *
     * A building may name the model of the model archive that stands in for
     * it ([modelArchive]): the building is drawn until the model is, and not
     * drawn while the model is.
     */
    fun buildingTiles(tileUrlTemplate: String?, headers: Map<String, String> = emptyMap()) = changed(
        BUILDING_ARCHIVE_URL to NULL,
        "buildingTiles.tileURLTemplate" to (tileUrlTemplate?.json() ?: NULL),
        "buildingTiles.requestHeaders" to JSONObject(headers).toString(),
    )

    /**
     * The buildings out of one PMTiles archive on a host, in a file of the
     * device, or among the app's assets, for a map with no network:
     *
     *     ImmersiveMapSettings(ImmersiveMapStyleFile.day)
     *         .tileArchive(ImmersiveMapTileArchive.asset("city.pmtiles"))
     *         .buildingTiles(ImmersiveMapTileArchive.asset("buildings.pmtiles"))
     */
    fun buildingTiles(archive: ImmersiveMapTileArchive, headers: Map<String, String> = emptyMap()) = changed(
        BUILDING_ARCHIVE_URL to archive.location.json(),
        "buildingTiles.tileURLTemplate" to NULL,
        "buildingTiles.requestHeaders" to JSONObject(headers).toString(),
    )

    /**
     * How the building tiles load, wherever they come from. A null is left
     * as it is. [memoryBudgetInBytes] is the GPU memory the loaded tiles
     * may hold: lower it on a device short of memory.
     * [diskCacheSizeInBytes] is the quota of those kept on disk: raise it
     * for an app whose user comes back to many places without a network.
     */
    fun buildingTilesSettings(memoryBudgetInBytes: Long? = null, diskCacheSizeInBytes: Long? = null) = changed(
        "buildingTiles.memoryBudgetInBytes" to memoryBudgetInBytes?.coerceAtLeast(0)?.json(),
        "buildingTiles.diskCacheSizeInBytes" to diskCacheSizeInBytes?.coerceAtLeast(0)?.json(),
    )

    // The picture.

    /**
     * The edges of the ground, the roads and the buildings smooth: the
     * world drawn with four samples a pixel, or back with one. The GPU
     * works about a half more for it, and a device that cannot draws as
     * without.
     */
    fun msaa(isEnabled: Boolean = true) = changed("postProcessing.multisampleCount" to (if (isEnabled) 4 else 1).json())

    /**
     * The finished frame smoothed along its edges (FXAA), the labels and
     * the pins with it. Off in the engine's style files: the map's own
     * lines are smoothed where they are drawn, and this softens the
     * outlines of the buildings for one more pass over every pixel and a
     * picture of the map's size to draw the frame into first. A map
     * without it has neither.
     */
    fun fxaa(isEnabled: Boolean = true) = changed("postProcessing.fxaaEnabled" to isEnabled.json())

    /** Both smoothings at once: [fxaa], and the samples a pixel of the world is drawn with, 1 or 4 ([msaa]). Null leaves one as it is. */
    fun postProcessingSettings(fxaaEnabled: Boolean? = null, multisampleCount: Int? = null) = changed(
        "postProcessing.fxaaEnabled" to fxaaEnabled?.json(),
        "postProcessing.multisampleCount" to multisampleCount?.json(),
    )

    override fun equals(other: Any?): Boolean =
        other is ImmersiveMapSettings && styleFile == other.styleFile && changes.entries.toList() == other.changes.entries.toList()

    override fun hashCode(): Int = 31 * styleFile.hashCode() + changes.hashCode()

    companion object {
        /** The value of a setting the file states as none. */
        private const val NULL = "null"
        private const val TILE_ARCHIVE_URL = "tiles.network.tileArchiveURL"
        private const val MODEL_ARCHIVE_URL = "modelArchive.archiveURL"
        private const val BUILDING_ARCHIVE_URL = "buildingTiles.archiveURL"
        private val ARCHIVE_URLS = setOf(TILE_ARCHIVE_URL, MODEL_ARCHIVE_URL, BUILDING_ARCHIVE_URL)

        /** The values of a ground fog, as the file names them. */
        private val MOUNTAIN_FOG_VALUES = listOf(
            "isEnabled", "densityPerKilometer", "heightMeters", "startDistanceMeters", "startSoftnessMeters", "color",
            "maximumOpacity", "veilsBuildings", "takesSkyColor", "heightsFromSeaLevel", "baseAltitudeMeters",
        )

        /** The cells a side a flattened tile's grid may have. */
        private val GROUND_GRID_RANGE = 1..256

        private fun Boolean.json() = toString()

        private fun Number.json() = toString()

        private fun String.json() = JSONObject.quote(this)

        /** A colour as the file holds one: red, green, blue and alpha, each from zero to one. */
        private fun Int.colorJson() = ImmersiveMapPinsController.colorComponents(this).joinToString(",", "[", "]")

        private fun GeoCoordinate.json() = JSONObject().put("latitude", latitude).put("longitude", longitude)

        private fun ImmersiveMapCameraBounds.json() = JSONObject()
            .put("southWest", southWest.json())
            .put("northEast", northEast.json())
            .put("pullZoomRange", JSONObject().put("lowerBound", pullZoomRange.start).put("upperBound", pullZoomRange.endInclusive))
            .put("pullCurve", JSONObject().put("x1", pullCurve.x1).put("y1", pullCurve.y1).put("x2", pullCurve.x2).put("y2", pullCurve.y2))
            .put(
                "edgeBehavior",
                when (val edge = edgeBehavior) {
                    ImmersiveMapCameraBounds.EdgeBehavior.Hard -> JSONObject().put("kind", "hard")
                    is ImmersiveMapCameraBounds.EdgeBehavior.Elastic -> JSONObject()
                        .put("kind", "elastic")
                        .put("maximumStretch", edge.maximumStretch)
                        .put("pullHalfLife", edge.pullHalfLife)
                        .put("pullProgression", edge.pullProgression)
                },
            )
            .toString()
    }
}
