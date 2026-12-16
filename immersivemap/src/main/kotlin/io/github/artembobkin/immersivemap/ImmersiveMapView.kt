// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.net.ConnectivityManager
import android.net.Network
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.AttributeSet
import android.util.Log
import android.view.Choreographer
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.VelocityTracker
import io.github.artembobkin.immersivemap.engine.FfiCameraSnapshot
import io.github.artembobkin.immersivemap.engine.FfiClusterInputPoint
import io.github.artembobkin.immersivemap.engine.FfiClusterOutput
import io.github.artembobkin.immersivemap.engine.FfiEndureCircle2D
import io.github.artembobkin.immersivemap.engine.FfiEndureDrapedRoute
import io.github.artembobkin.immersivemap.engine.FfiEndureEnvironment
import io.github.artembobkin.immersivemap.engine.FfiEndureInstance
import io.github.artembobkin.immersivemap.engine.FfiEndureKitBuildingPickSpan
import io.github.artembobkin.immersivemap.engine.FfiEndureMvtRouteHit
import io.github.artembobkin.immersivemap.engine.FfiEndureOverlayVolume
import io.github.artembobkin.immersivemap.engine.FfiEndurePickResult
import io.github.artembobkin.immersivemap.engine.FfiEndurePin2D
import io.github.artembobkin.immersivemap.engine.FfiEndurePolygon2D
import io.github.artembobkin.immersivemap.engine.FfiEndurePolyline2D
import io.github.artembobkin.immersivemap.engine.FfiEndureStylePreset
import io.github.artembobkin.immersivemap.engine.FfiEndureVector2DHit
import io.github.artembobkin.immersivemap.engine.FfiEndureWeather
import io.github.artembobkin.immersivemap.engine.FfiGeoPoint2
import io.github.artembobkin.immersivemap.engine.FfiSceneModelBounds
import io.github.artembobkin.immersivemap.engine.FfiScreenPoint
import io.github.artembobkin.immersivemap.engine.FfiTileCoord
import io.github.artembobkin.immersivemap.engine.ImmersiveMapEngine
import io.github.artembobkin.immersivemap.engine.MapEngineException
import io.github.artembobkin.immersivemap.engine.parseImmkitV2DirectoryJson
import io.github.artembobkin.immersivemap.engine.parseImmkitV2HeaderJson
import java.io.IOException
import java.util.Locale
import java.util.concurrent.CountDownLatch
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2

/**
 * The map as a view. It owns a `Surface` the system composes on its own
 * (a [SurfaceView], no copy through the view hierarchy), a render thread
 * that is the only one to call the engine, and the gestures.
 *
 * Rendering is on demand: nothing is drawn until something asks for a
 * frame (a gesture, a camera command, the surface changing, continuous
 * rendering, or dynamic Endure world effects), and then one frame is drawn
 * at the display's next vsync. A change that should show must call [requestFrame].
 *
 * Every setting of the map is a style file's ([styleFile]): the view holds
 * no value of its own, and with no file, or one that cannot be read, it
 * shows why in the map's place.
 */
class ImmersiveMapView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    SurfaceView(context, attrs), SurfaceHolder.Callback {

    /** Active 3-tier render-on-demand pacing state. */
    enum class RenderDemandTier {
        /** Full display refresh rate (camera animating, active touch gesture, continuousRendering, tiles loading/fading). */
        FULL,
        /** Idle < 10 s with ambient animated effects (water, clouds, wind, routes, location pulse): 20 fps (50 ms interval). */
        AMBIENT_20FPS,
        /** Idle >= 10 s, paused via [onPause], or surface destroyed: 0 GPU frames. */
        PAUSED,
    }

    /**
     * Called on the render thread right before each frame advances animations
     * and renders, with the elapsed seconds since engine creation.
     */
    @Volatile
    var onBeforeFrame: ((frameTimeSeconds: Double) -> Unit)? = null

    /**
     * When true, requests a new frame on every vsync even while no camera
     * animation, label fade, or dynamic Endure weather/water effect is active.
     */
    @Volatile
    var continuousRendering: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            if (value) requestFrame()
        }

    /** Called on the main thread after a frame, with the number of tiles it drew. */
    var onFrame: ((tiles: Int) -> Unit)? = null

    /**
     * Called on the main thread when the credits of the map's data change,
     * with the ones to show now, in order: the line along the map's edge.
     * A credit comes and goes with the zoom.
     */
    var onCredits: ((credits: List<String>) -> Unit)? = null

    /**
     * Called on the main thread when the map cannot be drawn, with why (no
     * style file, or one that cannot be read), and with null once it can.
     * The view shows the reason in the map's place on its own.
     */
    var onError: ((reason: String?) -> Unit)? = null

    /**
     * Called on the main thread when engine creation (e.g. Vulkan init) or
     * style loading throws, so callers can fall back cleanly.
     */
    var onEngineError: ((Throwable) -> Unit)? = null

    /**
     * Called on the main thread whenever new 3D ground relief tiles finish
     * loading (when `engine.reliefRevision()` increases after a frame).
     */
    var onReliefLoaded: (() -> Unit)? = null

    /**
     * Called on the main thread on a confirmed single tap with the view pixel
     * coordinates `(screenX, screenY)` suitable for [pick], [pickPin2d],
     * [pickVectorLayer2d], [pickMvtRoutes], and [unprojectPoint].
     */
    var onTap: ((screenX: Float, screenY: Float) -> Unit)? = null

    /**
     * Called on the main thread on a long press with the unprojected geographic
     * coordinate `(lng, lat)` in degrees and the view pixel coordinates `(screenX, screenY)`.
     */
    var onLongPress: ((lng: Double, lat: Double, screenX: Float, screenY: Float) -> Unit)? = null

    /**
     * The style file the map is drawn by: [ImmersiveMapStyleFile.day],
     * [ImmersiveMapStyleFile.night] or a file of the app's own. Another
     * file is taken with the map kept on screen while its tiles are made
     * again. Main thread.
     */
    var styleFile: ImmersiveMapStyleFile? = null
        set(value) {
            if (field == value) return
            field = value
            render.post { takeStyleFile(value) }
            requestFrame()
        }

    private val renderThread = HandlerThread("ImmersiveMapRender").apply { start() }
    private val render = Handler(renderThread.looper)

    /** The engine, null with no surface. Read and written on the render thread only. */
    private var engine: ImmersiveMapEngine? = null
    private var frameRequested = false

    /** True while paused via [onPause]; prevents any Choreographer scheduling or GPU submissions. */
    @Volatile
    private var isPaused = false

    /** True while a live `wgpu::Surface` is attached to [engine]. Render thread writes, any thread reads. */
    @Volatile
    private var surfaceAttached = false

    /** True while at least one pointer is down on the map. */
    @Volatile
    private var activeTouchGesture = false

    /** Monotonic `System.nanoTime()` of the last input, camera move, tile/scene change, or resume. */
    @Volatile
    private var lastActivityNanos: Long = System.nanoTime()

    /** Most recent 3-tier render-on-demand state. */
    @Volatile
    private var currentRenderTier: RenderDemandTier = RenderDemandTier.PAUSED

    /**
     * Monotonic `System.nanoTime()` origin captured right when `ImmersiveMapEngine`
     * is created so `advanceAnimations`, `doubleTapZoom`, `endPanWithVelocity`,
     * and Rust `fly_to` (which uses `MapEngine::started.elapsed()`) share one clock.
     */
    @Volatile
    private var engineStartNanos: Long = System.nanoTime()

    /** Whether the frame asked for is a delayed one (tiles loading), which a request for the next vsync replaces. */
    private var frameDelayed = false
    private val density = resources.displayMetrics.density

    /** The camera to start at, kept until there is an engine to give it to. */
    private var pendingCamera: DoubleArray? = null

    /** The style file every engine the view makes draws by. Render thread only. */
    private var style: ImmersiveMapStyleFile? = null

    /** The surface to draw to and its size, null with none. Render thread only. */
    private var surface: Surface? = null
    private var surfaceWidth = 0
    private var surfaceHeight = 0

    /**
     * What the app's code sets over the style file's labels, null for what
     * the file says: given to every engine the view makes. Render thread only.
     */
    private var labelsEnabled: Boolean? = null
    private var labelLanguage: String? = null

    private data class TileSourceConfig(val template: String, val maxZoom: UByte)

    private class PendingSkinnedModel(
        val id: String,
        val glbBytes: ByteArray,
        var longitude: Double,
        var latitude: Double,
        var altitudeM: Float,
        var bearingDeg: Float,
        var scale: Float,
        var jointMatrices: FloatArray? = null,
        val onError: ((String) -> Unit)? = null,
    )

    private class PendingSceneModel(
        val id: Int,
        val glbBytes: ByteArray,
        var longitude: Double,
        var latitude: Double,
        var elevationM: Float,
        var bearingDeg: Float,
        var pitchDeg: Float,
        var rollDeg: Float,
        var scale: Float,
        var visible: Boolean,
        var jointMatrices: FloatArray? = null,
        val onError: ((String) -> Unit)? = null,
    )

    private class BuildingTexturesConfig(
        val paletteRgba: ByteArray,
        val palWidth: UInt,
        val palHeight: UInt,
        val facadeRgba: ByteArray,
        val facWidth: UInt,
        val facHeight: UInt,
    )

    private class PendingBuildingTile(
        val key: String,
        val tileLat: Double,
        val tileLng: Double,
        val vertices: FloatArray,
        val opaqueIndices: IntArray,
        val contactIndices: IntArray,
        val byteBudgetBytes: ULong,
        val buildingAnchors: FloatArray,
        val buildingSpans: List<FfiEndureKitBuildingPickSpan>,
        val onError: ((String) -> Unit)? = null,
    )

    private class PendingWaterTile(
        val key: String,
        val tileLat: Double,
        val tileLng: Double,
        val vertices: FloatArray,
        val indices: IntArray,
    )

    private class PendingInstancedMesh(
        val assetId: String,
        val vertices: FloatArray,
        val indices: IntArray,
        val textureRgba: ByteArray?,
        val texWidth: UInt,
        val texHeight: UInt,
    )

    private class PendingInstancedBatch(
        val batchKey: String,
        val assetId: String,
        val instances: List<FfiEndureInstance>,
    )

    private class KitPaletteConfig(
        val paletteId: String,
        val rgba: ByteArray,
        val width: UInt,
        val height: UInt,
    )

    private class PendingKitModule(
        val moduleKey: String,
        val paletteId: String,
        val vertices: FloatArray,
        val stdIndices: IntArray,
        val nightIndices: IntArray,
    )

    private class PendingKitImmKitModule(
        val packName: String,
        val moduleId: String,
        val moduleKey: String,
        val paletteId: String,
    )

    private class PendingKitImmKitV2Chunk(
        val moduleKey: String,
        val paletteId: String,
        val vertexCount: UInt,
        val stdIndexCount: UInt,
        val nightIndexCount: UInt,
        val codec: UInt,
        val chunkBytes: ByteArray,
    )

    private class PendingKitTileInstances(
        val tileKey: String,
        val tileLat: Double,
        val tileLng: Double,
        val instances: FloatArray,
        val rangesJson: String,
        val buildingSpans: List<FfiEndureKitBuildingPickSpan>,
    )

    private data class PendingUserLocation2D(
        val lng: Double,
        val lat: Double,
        val accuracyM: Float,
        val headingDeg: Float?,
        val visible: Boolean,
    )

    private class PendingVectorLayer2D(
        var polygons: List<FfiEndurePolygon2D>? = null,
        var polylines: List<FfiEndurePolyline2D>? = null,
        var circles: List<FfiEndureCircle2D>? = null,
    )

    private data class PendingRasterOverlay(
        val id: String,
        val urlTemplate: String,
        val minZoom: UByte,
        val maxZoom: UByte,
        val opacity: Float,
        val fadeStartZoom: Float,
        val fadeEndZoom: Float,
        val visible: Boolean,
    )

    private data class PendingMvtRouteOverlay(
        val id: String,
        val urlTemplate: String,
        val sourceLayer: String,
        val minZoom: UByte,
        val maxZoom: UByte,
        val visible: Boolean,
        val filterActivityTypes: List<String>,
        val selectedRouteIds: List<String>,
    )

    private data class PendingFitBounds(
        val southLat: Double,
        val westLng: Double,
        val northLat: Double,
        val eastLng: Double,
        val padTop: Float,
        val padLeft: Float,
        val padBottom: Float,
        val padRight: Float,
        val maxZoom: Double,
        val durationSec: Double,
    )

    /** Runtime overrides preserved across engine creations. Render thread only. */
    private var tileAddresses: TileSourceConfig? = null
    private var terrainSource: TileSourceConfig? = null
    private var groundReliefEnabled: Boolean? = null
    private var modelArchiveUrl: String? = null
    private var hasModelArchiveOverride = false
    private var landmarkArchiveUrl: String? = null
    private var hasLandmarkArchiveOverride = false
    private var hiddenBuildingIds: List<ULong>? = null
    private var proceduralCoveredTiles: List<FfiTileCoord>? = null
    private var shadowsEnabledOverride: Boolean? = null
    private var endureEnvironment: FfiEndureEnvironment? = null
    private var buildingTextures: BuildingTexturesConfig? = null
    private val kitPalettes = LinkedHashMap<String, KitPaletteConfig>()
    private var kitMeshBudgetBytes: ULong? = null
    private var weatherState: FfiEndureWeather? = null
    private var drapedRoutes: List<FfiEndureDrapedRoute>? = null
    private var overlayVolumes: List<FfiEndureOverlayVolume>? = null
    private var highlightedBuildingSeed: Float? = null
    private var globeEnabledOverride: Boolean? = null
    private var endureStylePreset: FfiEndureStylePreset? = null
    private var pins2d: List<FfiEndurePin2D>? = null
    private var userLocation2d: PendingUserLocation2D? = null
    private val vectorLayers2d = LinkedHashMap<String, PendingVectorLayer2D>()
    private val rasterOverlays = LinkedHashMap<String, PendingRasterOverlay>()
    private val mvtRouteOverlays = LinkedHashMap<String, PendingMvtRouteOverlay>()
    private var pendingFitBounds: PendingFitBounds? = null

    /** Heavy geometry uploads queued only while engine == null. Render thread only. */
    private val pendingSkinnedModels = LinkedHashMap<String, PendingSkinnedModel>()
    private val pendingSceneModels = LinkedHashMap<Int, PendingSceneModel>()
    private val pendingBuildingTiles = LinkedHashMap<String, PendingBuildingTile>()
    private val pendingWaterTiles = LinkedHashMap<String, PendingWaterTile>()
    private val pendingInstancedMeshes = LinkedHashMap<String, PendingInstancedMesh>()
    private val pendingInstancedBatches = LinkedHashMap<String, PendingInstancedBatch>()
    private val pendingKitImmKitPacks = LinkedHashMap<String, ByteArray>()
    private val pendingKitImmKitModules = LinkedHashMap<String, PendingKitImmKitModule>()
    private val pendingKitImmKitV2Chunks = LinkedHashMap<String, PendingKitImmKitV2Chunk>()
    private val pendingKitModules = LinkedHashMap<String, PendingKitModule>()
    private val pendingKitTileInstances = LinkedHashMap<String, PendingKitTileInstances>()

    /** Last seen ground relief revision. Render thread only. */
    private var lastReliefRevision: ULong = 0UL

    /** Why the map is not drawn, shown in its place, null while it is. Main thread only. */
    private var error: String? = null
    private val errorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ERROR_TEXT_COLOR
        textAlign = Paint.Align.CENTER
        textSize = ERROR_TEXT_SIZE_POINTS * resources.displayMetrics.density
    }

    /** The credits last handed to [onCredits]. Render thread only. */
    private var credits: List<String>? = null

    private fun engineNowSeconds(nowNanos: Long = System.nanoTime()): Double =
        (nowNanos - engineStartNanos).coerceAtLeast(0L) / NANOS_PER_SECOND

    private fun markActivity(nowNanos: Long = System.nanoTime()) {
        lastActivityNanos = nowNanos
    }

    private val frameCallback = Choreographer.FrameCallback { frameTimeNanos ->
        frameRequested = false
        frameDelayed = false
        if (isPaused || !surfaceAttached) {
            currentRenderTier = RenderDemandTier.PAUSED
            return@FrameCallback
        }
        engine?.let { engine ->
            if (!engine.isSurfaceAttached()) {
                surfaceAttached = false
                currentRenderTier = RenderDemandTier.PAUSED
                return@FrameCallback
            }
            val nowSeconds = engineNowSeconds(frameTimeNanos)
            onBeforeFrame?.invoke(nowSeconds)
            // An animation moves the camera to the frame's time, and asks for the next frame while it goes on.
            val animating = engine.advanceAnimations(nowSeconds)
            val tiles = engine.render()
            onFrame?.let { listener -> post { listener(tiles) } }
            val reliefRevision = engine.reliefRevision()
            if (reliefRevision > lastReliefRevision) {
                lastReliefRevision = reliefRevision
                markActivity(frameTimeNanos)
                post { onReliefLoaded?.invoke() }
            }
            val now = engine.visibleCredits()
            if (now != credits) {
                credits = now
                post { onCredits?.invoke(now) }
            }
            // 3-tier Render-on-Demand policy:
            // 1. FULL rate: camera moving/animating, active user gesture, avatar/continuousRendering, or tiles loading/fading.
            val isFading = engine.isFading()
            val isLoading = engine.isLoading()
            if (animating || activeTouchGesture || continuousRendering || isFading) {
                markActivity(frameTimeNanos)
                currentRenderTier = RenderDemandTier.FULL
                scheduleFrameOnRenderThread(0L)
            } else if (isLoading) {
                markActivity(frameTimeNanos)
                currentRenderTier = RenderDemandTier.FULL
                scheduleFrameOnRenderThread(LOADING_FRAME_DELAY_MILLIS)
            } else {
                // 2. AMBIENT_20FPS (50 ms interval): idle < 10 s AND ambient animated effects exist.
                // 3. PAUSED (0 fps): idle >= 10 s OR no ambient effects.
                val idleNanos = (frameTimeNanos - lastActivityNanos).coerceAtLeast(0L)
                val nextIdleNanos = idleNanos + IDLE_AMBIENT_INTERVAL_MILLIS * 1_000_000L
                if (engine.hasAmbientAnimation() && nextIdleNanos <= IDLE_PAUSE_AFTER_NANOS) {
                    currentRenderTier = RenderDemandTier.AMBIENT_20FPS
                    scheduleFrameOnRenderThread(IDLE_AMBIENT_INTERVAL_MILLIS)
                } else {
                    currentRenderTier = RenderDemandTier.PAUSED
                    // Nothing is on its way, and a tile that failed is asked for again only by a
                    // frame: the one drawn when its pause is over. Without it the hole stays until
                    // the next gesture.
                    engine.retryAfterMillis()?.let { pause ->
                        scheduleFrameOnRenderThread(pause.coerceAtLeast(1L))
                    }
                }
            }
        }
    }

    /**
     * The network coming back: the tiles that failed for want of it are asked for at once, not
     * when their pause, grown to half a minute offline, is over. The system also calls it when
     * the view starts listening and when the network changes, where the engine has nothing
     * waiting and says so.
     */
    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            render.post { if (engine?.networkReturned() == true) requestFrame() }
        }
    }
    private var listensToNetwork = false

    init {
        holder.addCallback(this)
        // The view draws over its surface: the reason the map is not there.
        setWillNotDraw(false)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val reason = error ?: return
        canvas.drawColor(ERROR_BACKGROUND_COLOR)
        canvas.drawText(reason, width / 2f, height / 2f, errorPaint)
    }

    /** Shows why the map is not drawn, or the map again with null. Render thread. */
    private fun report(reason: String?, cause: Throwable? = null) {
        post {
            if (error != reason) {
                error = reason
                invalidate()
                onError?.invoke(reason)
            }
            if (cause != null) {
                onEngineError?.invoke(cause)
            }
        }
    }

    /** The language of the device, which the names are written in where the style file names none. */
    private fun systemLanguage() = Locale.getDefault().toLanguageTag()

    /** The style file's bytes, null (and the reason shown) with no file or one that cannot be opened. Render thread. */
    private fun readStyle(): ByteArray? {
        val file = style
        if (file == null) {
            val reason = "No style file: the map is drawn by an .imstyle file."
            report(reason, IllegalStateException(reason))
            return null
        }
        return try {
            file.read(context)
        } catch (failure: IOException) {
            report("The style file could not be opened: ${failure.message}", failure)
            null
        }
    }

    /** Draws by another style file from now on, making the engine when a surface waited for a file. Render thread. */
    private fun takeStyleFile(file: ImmersiveMapStyleFile?) {
        style = file
        val current = engine
        if (current == null) {
            makeEngine()
            return
        }
        val taken = readStyle()?.let { bytes ->
            try {
                current.setStyleFile(bytes, systemLanguage())
                true
            } catch (failure: MapEngineException) {
                report(failure.message, failure)
                false
            }
        } ?: false
        if (taken) {
            report(null)
        } else {
            // With no file to draw by there is no map: the reason stands in its place.
            destroyEngine()
        }
    }

    /** Makes the engine over the surface, when there is one and a style file to draw by. Render thread. */
    private fun makeEngine() {
        val surface = surface ?: return
        val bytes = readStyle() ?: return
        // The engine takes over the window's reference, and releases it even when it cannot be made.
        val window = try {
            NativeWindows.acquire(surface)
        } catch (failure: Throwable) {
            report(failure.message ?: failure.toString(), failure)
            return
        }
        val labels = LabelImages.read(context)
        credits = null
        lastReliefRevision = 0UL
        val tileConfig = tileAddresses
        val terrainConfig = terrainSource
        engine = try {
            if (window == 0L) {
                val failure = IllegalStateException("The Surface has no native window.")
                report(failure.message, failure)
                null
            } else {
                ImmersiveMapEngine(
                    window,
                    context.cacheDir.absolutePath,
                    surfaceWidth,
                    surfaceHeight,
                    density,
                    bytes,
                    systemLanguage(),
                    OverviewArchive.read(context),
                    labels,
                    TreeModel.read(context),
                    tileConfig?.template,
                    tileConfig?.maxZoom,
                    terrainConfig?.template,
                    terrainConfig?.maxZoom,
                )
            }
        } catch (failure: Throwable) {
            // The engine logged why; the reason stands in the map's place.
            report(failure.message ?: failure.toString(), failure)
            null
        }
        val made = engine ?: return
        surfaceAttached = made.isSurfaceAttached()
        Log.w("3D-PERF", "backend=${made.backendName()}")
        engineStartNanos = System.nanoTime()
        report(null)
        val reliefEnabled = groundReliefEnabled
        if (reliefEnabled != null && (terrainConfig == null || !reliefEnabled)) {
            made.setGroundReliefEnabled(reliefEnabled)
        }
        if (hasModelArchiveOverride) {
            made.setModelArchive(modelArchiveUrl)
        }
        if (hasLandmarkArchiveOverride) {
            made.setLandmarkArchive(landmarkArchiveUrl)
        }
        hiddenBuildingIds?.let { made.setHiddenBuildingIds(it) }
        proceduralCoveredTiles?.let { made.setProceduralCoveredTiles(it) }
        shadowsEnabledOverride?.let { made.setShadowsEnabled(it) }
        endureEnvironment?.let { made.setEndureEnvironment(it) }
        buildingTextures?.let { tex ->
            made.setProceduralBuildingTextures(
                tex.paletteRgba,
                tex.palWidth,
                tex.palHeight,
                tex.facadeRgba,
                tex.facWidth,
                tex.facHeight,
            )
        }
        for (palette in kitPalettes.values) {
            made.setKitPaletteRgba(palette.paletteId, palette.rgba, palette.width, palette.height)
        }
        kitMeshBudgetBytes?.let { made.setKitMeshBudgetBytes(it) }
        weatherState?.let { made.setWeatherState(it) }
        drapedRoutes?.let { made.setDrapedRoutes(it) }
        overlayVolumes?.let { made.setOverlayVolumes(it) }
        highlightedBuildingSeed?.let { made.setHighlightedBuildingSeed(it) }
        globeEnabledOverride?.let { made.setGlobeEnabled(it) }
        endureStylePreset?.let { made.setEndureStylePreset(it) }
        pins2d?.let { made.setPins2d(it) }
        userLocation2d?.let { u ->
            made.setUserLocation(u.lng, u.lat, u.accuracyM, u.headingDeg, u.visible)
        }
        for ((layerId, layer) in vectorLayers2d) {
            layer.polygons?.let { made.setGeojsonPolygons2d(layerId, it) }
            layer.polylines?.let { made.setPolylines2d(layerId, it) }
            layer.circles?.let { made.setCircles2d(layerId, it) }
        }
        for (overlay in rasterOverlays.values) {
            made.setRasterOverlay(
                overlay.id,
                overlay.urlTemplate,
                overlay.minZoom,
                overlay.maxZoom,
                overlay.opacity,
                overlay.fadeStartZoom,
                overlay.fadeEndZoom,
                overlay.visible,
            )
        }
        for (overlay in mvtRouteOverlays.values) {
            made.setMvtRouteOverlay(
                overlay.id,
                overlay.urlTemplate,
                overlay.sourceLayer,
                overlay.minZoom,
                overlay.maxZoom,
                overlay.visible,
                overlay.filterActivityTypes,
                overlay.selectedRouteIds,
            )
        }
        lastReliefRevision = made.reliefRevision()
        pendingCamera?.let { camera ->
            made.setCameraPosition(camera[0], camera[1], camera[2], camera[3], camera[4])
            pendingCamera = null
        }
        pendingFitBounds?.let { b ->
            made.fitBounds(
                b.southLat,
                b.westLng,
                b.northLat,
                b.eastLng,
                b.padTop,
                b.padLeft,
                b.padBottom,
                b.padRight,
                b.maxZoom,
                b.durationSec,
            )
            pendingFitBounds = null
        }
        // A new engine has the file's labels: it takes what the app's code set over them.
        if (labelsEnabled != null || labelLanguage != null) made.setLabels(labelsEnabled, labelLanguage)
        if (pendingSkinnedModels.isNotEmpty()) {
            val models = pendingSkinnedModels.values.toList()
            pendingSkinnedModels.clear()
            for (model in models) {
                try {
                    made.setSkinnedModelFromGlb(
                        model.id,
                        model.glbBytes,
                        model.longitude,
                        model.latitude,
                        model.altitudeM,
                        model.bearingDeg,
                        model.scale,
                    )
                    model.jointMatrices?.let { matrices ->
                        made.updateSkinnedModelPose(
                            model.id,
                            model.longitude,
                            model.latitude,
                            model.altitudeM,
                            model.bearingDeg,
                            model.scale,
                            matrices.asList(),
                        )
                    }
                } catch (failure: MapEngineException) {
                    val reason = failure.message ?: failure.toString()
                    model.onError?.let { callback -> post { callback(reason) } }
                }
            }
        }
        if (pendingSceneModels.isNotEmpty()) {
            val models = pendingSceneModels.values.toList()
            pendingSceneModels.clear()
            for (model in models) {
                try {
                    made.setSceneModelFromGlb(
                        model.id.toUInt(),
                        model.glbBytes,
                        model.longitude,
                        model.latitude,
                        model.elevationM,
                        model.bearingDeg,
                        model.pitchDeg,
                        model.rollDeg,
                        model.scale,
                        model.visible,
                    )
                    model.jointMatrices?.let { matrices ->
                        made.updateSceneModel(
                            model.id.toUInt(),
                            model.longitude,
                            model.latitude,
                            model.elevationM,
                            model.bearingDeg,
                            model.pitchDeg,
                            model.rollDeg,
                            model.scale,
                            model.visible,
                            matrices.asList(),
                        )
                    }
                } catch (failure: MapEngineException) {
                    val reason = failure.message ?: failure.toString()
                    model.onError?.let { callback -> post { callback(reason) } }
                }
            }
        }
        if (pendingBuildingTiles.isNotEmpty()) {
            val tiles = pendingBuildingTiles.values.toList()
            pendingBuildingTiles.clear()
            for (tile in tiles) {
                try {
                    made.upsertProceduralBuildingTile(
                        tile.key,
                        tile.tileLat,
                        tile.tileLng,
                        tile.vertices.asList(),
                        tile.opaqueIndices.map(Int::toUInt),
                        tile.contactIndices.map(Int::toUInt),
                        tile.byteBudgetBytes,
                        tile.buildingAnchors.asList(),
                        tile.buildingSpans,
                    )
                } catch (failure: MapEngineException) {
                    val reason = failure.message ?: failure.toString()
                    Log.e("ImmersiveMap", "upsertProceduralBuildingTile(${tile.key}) failed: $reason", failure)
                    tile.onError?.let { callback -> post { callback(reason) } }
                }
            }
        }
        if (pendingWaterTiles.isNotEmpty()) {
            val tiles = pendingWaterTiles.values.toList()
            pendingWaterTiles.clear()
            for (tile in tiles) {
                made.upsertGroundWaterTile(
                    tile.key,
                    tile.tileLat,
                    tile.tileLng,
                    tile.vertices.asList(),
                    tile.indices.map(Int::toUInt),
                )
            }
        }
        if (pendingInstancedMeshes.isNotEmpty()) {
            val meshes = pendingInstancedMeshes.values.toList()
            pendingInstancedMeshes.clear()
            for (mesh in meshes) {
                made.registerInstancedMesh(
                    mesh.assetId,
                    mesh.vertices.asList(),
                    mesh.indices.map(Int::toUInt),
                    mesh.textureRgba,
                    mesh.texWidth,
                    mesh.texHeight,
                )
            }
        }
        if (pendingInstancedBatches.isNotEmpty()) {
            val batches = pendingInstancedBatches.values.toList()
            pendingInstancedBatches.clear()
            for (batch in batches) {
                made.setInstancedBatch(batch.batchKey, batch.assetId, batch.instances)
            }
        }
        if (pendingKitImmKitPacks.isNotEmpty()) {
            val packs = pendingKitImmKitPacks.entries.toList()
            pendingKitImmKitPacks.clear()
            for ((packName, bytes) in packs) {
                made.loadKitPackImmkit(packName, bytes)
            }
        }
        if (pendingKitImmKitModules.isNotEmpty()) {
            val modules = pendingKitImmKitModules.values.toList()
            pendingKitImmKitModules.clear()
            for (module in modules) {
                made.registerKitModuleFromImmkit(
                    module.packName,
                    module.moduleId,
                    module.moduleKey,
                    module.paletteId,
                )
            }
        }
        if (pendingKitImmKitV2Chunks.isNotEmpty()) {
            val chunks = pendingKitImmKitV2Chunks.values.toList()
            pendingKitImmKitV2Chunks.clear()
            for (chunk in chunks) {
                made.registerKitModuleImmkitV2Chunk(
                    chunk.moduleKey,
                    chunk.paletteId,
                    chunk.vertexCount,
                    chunk.stdIndexCount,
                    chunk.nightIndexCount,
                    chunk.codec,
                    chunk.chunkBytes,
                )
            }
        }
        if (pendingKitModules.isNotEmpty()) {
            val modules = pendingKitModules.values.toList()
            pendingKitModules.clear()
            for (module in modules) {
                made.registerKitModule(
                    module.moduleKey,
                    module.paletteId,
                    module.vertices.asList(),
                    module.stdIndices.map(Int::toUInt),
                    module.nightIndices.map(Int::toUInt),
                )
            }
        }
        if (pendingKitTileInstances.isNotEmpty()) {
            val tiles = pendingKitTileInstances.values.toList()
            pendingKitTileInstances.clear()
            for (tile in tiles) {
                made.upsertKitTileInstances(
                    tile.tileKey,
                    tile.tileLat,
                    tile.tileLng,
                    tile.instances.asList(),
                    tile.rangesJson,
                    tile.buildingSpans,
                )
            }
        }
    }

    /** Stops any scheduled Choreographer frame callback on the render thread. Render thread. */
    private fun stopFrameLoopOnRenderThread() {
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        frameRequested = false
        frameDelayed = false
        currentRenderTier = RenderDemandTier.PAUSED
    }

    /**
     * Immediately stops the Choreographer render loop and detaches/drops the `wgpu::Surface`
     * (and its `ANativeWindow`) so ZERO GPU submissions occur while paused or without a surface.
     * Render thread.
     */
    private fun detachSurfaceOnRenderThread() {
        stopFrameLoopOnRenderThread()
        surfaceAttached = false
        engine?.detachSurface()
    }

    /**
     * Rebuilds the `wgpu::Surface` from the live Android [surface] (or creates the engine on first
     * attach), keeping loaded GPU caches intact across pause/resume and surface recreation.
     * Render thread.
     */
    private fun attachOrMakeEngineOnRenderThread() {
        val activeSurface = surface ?: return
        if (isPaused || !activeSurface.isValid) return
        val current = engine
        if (current == null) {
            makeEngine()
            surfaceAttached = engine?.isSurfaceAttached() == true
            return
        }
        if (current.isSurfaceAttached()) {
            surfaceAttached = true
            return
        }
        val window = try {
            NativeWindows.acquire(activeSurface)
        } catch (failure: Throwable) {
            report(failure.message ?: failure.toString(), failure)
            return
        }
        if (window == 0L) {
            val failure = IllegalStateException("The Surface has no native window.")
            report(failure.message, failure)
            return
        }
        try {
            current.attachSurface(window, surfaceWidth.coerceAtLeast(1), surfaceHeight.coerceAtLeast(1))
            surfaceAttached = current.isSurfaceAttached()
            report(null)
        } catch (_: Throwable) {
            // Surface format changed or device lost: cleanly recreate the engine over the new Surface.
            destroyEngine()
            makeEngine()
            surfaceAttached = engine?.isSurfaceAttached() == true
        }
    }

    /** Destroys the engine, releases all GPU buffers/textures, and stops its frames. Render thread. */
    private fun destroyEngine() {
        stopFrameLoopOnRenderThread()
        surfaceAttached = false
        engine?.clearEndureResources()
        engine?.close()
        engine = null
    }

    /** Runs [block] synchronously on the render thread unless the thread has already exited. */
    private fun runSyncOnRenderThread(block: () -> Unit) {
        if (!renderThread.isAlive) return
        if (Looper.myLooper() == renderThread.looper) {
            block()
            return
        }
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                block()
            } finally {
                done.countDown()
            }
        }
        if (!posted) return
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        try {
            context.getSystemService(ConnectivityManager::class.java)?.registerDefaultNetworkCallback(networkCallback)
            listensToNetwork = true
        } catch (error: SecurityException) {
            // An app that took ACCESS_NETWORK_STATE out of its manifest: the tiles are still asked
            // for again when their pauses end.
        }
    }

    /** Schedules a frame on the render thread's Choreographer when live and unpaused. Render thread. */
    private fun scheduleFrameOnRenderThread(delayMillis: Long) {
        if (isPaused || !surfaceAttached || engine == null) return
        val choreographer = Choreographer.getInstance()
        // A delayed ambient/loading frame yields to an immediate vsync request on user activity.
        if (frameRequested && frameDelayed && delayMillis == 0L) {
            choreographer.removeFrameCallback(frameCallback)
            frameRequested = false
            frameDelayed = false
        }
        if (!frameRequested) {
            frameRequested = true
            frameDelayed = delayMillis > 0L
            // The render thread's own choreographer: the frame is drawn on this thread.
            choreographer.postFrameCallbackDelayed(frameCallback, delayMillis)
        }
    }

    /** Marks activity (resetting the 10 s idle pause clock) and asks for one frame at the next vsync. Any thread. */
    fun requestFrame() {
        markActivity()
        requestFrame(0L)
    }

    /** Asks for one frame at the first vsync [delayMillis] from now. */
    private fun requestFrame(delayMillis: Long) {
        if (isPaused) return
        render.post {
            scheduleFrameOnRenderThread(delayMillis)
        }
    }

    /** Executes a synchronous read query on the render thread without deadlocking if already on it. */
    private fun <T> queryEngine(defaultValue: T, call: (ImmersiveMapEngine) -> T): T {
        if (Looper.myLooper() == renderThread.looper) {
            return engine?.let(call) ?: defaultValue
        }
        var result: T = defaultValue
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                result = engine?.let(call) ?: defaultValue
            } finally {
                done.countDown()
            }
        }
        if (!posted) return defaultValue
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        return result
    }

    /** Puts the camera at a latitude and longitude in degrees, the bearing and the pitch in radians. */
    fun setCameraPosition(latitude: Double, longitude: Double, zoom: Double, bearing: Double = 0.0, pitch: Double = 0.0) {
        val camera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
        render.post {
            pendingFitBounds = null
            val engine = engine
            if (engine == null) {
                pendingCamera = camera
            } else {
                engine.setCameraPosition(camera[0], camera[1], camera[2], camera[3], camera[4])
            }
        }
        requestFrame()
    }

    /**
     * Starts a smooth camera flight to `(latitude, longitude)` in degrees, [zoom],
     * [bearing] (radians), [pitch] (radians), over [durationSec] seconds.
     */
    fun flyTo(
        latitude: Double,
        longitude: Double,
        zoom: Double,
        bearing: Double = 0.0,
        pitch: Double = 0.0,
        durationSec: Double = 1.0,
    ) {
        render.post {
            pendingFitBounds = null
            val current = engine
            if (current == null) {
                pendingCamera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
            } else {
                current.flyTo(latitude, longitude, zoom, bearing, pitch, durationSec)
            }
        }
        requestFrame()
    }

    /**
     * Shows the labels, or hides them, over what the style file says: the
     * place names, the POIs, the street names and the names on the water
     * alike. Null leaves it to the file. The map stays on screen while its
     * tiles are made again.
     */
    fun setLabelsEnabled(enabled: Boolean?) {
        render.post {
            labelsEnabled = enabled
            engine?.setLabels(labelsEnabled, labelLanguage)
        }
        requestFrame()
    }

    /**
     * Writes the names in a language, by its code (`"en"`, `"ru"`,
     * `"pt-BR"`), over what the style file says. Null leaves it to the
     * file, which names a language or takes the device's. What a name the
     * map has not in that language falls back to is the file's too. The
     * built-in font has Latin and Cyrillic letters only. The map stays on
     * screen while its tiles are made again.
     */
    fun setLabelLanguage(code: String?) {
        render.post {
            labelLanguage = code
            engine?.setLabels(labelsEnabled, labelLanguage)
        }
        requestFrame()
    }

    /** Tilts the camera by an angle in radians, within the engine's range. */
    fun tiltBy(radians: Double) = command { it.tilt(radians) }

    /**
     * Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and its maximum zoom.
     * Applied on engine creation if called before the surface is ready, or immediately if live.
     */
    fun setTileAddresses(template: String, maxZoom: Int) {
        val clampedZoom = maxZoom.coerceIn(0, 255).toUByte()
        render.post {
            tileAddresses = TileSourceConfig(template, clampedZoom)
            engine?.setTileAddresses(template, clampedZoom)
        }
        requestFrame()
    }

    /**
     * Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief.
     * Applied on engine creation if called before the surface is ready, or immediately if live.
     */
    fun setTerrainSource(template: String, maxZoom: Int) {
        val clampedZoom = maxZoom.coerceIn(0, 255).toUByte()
        render.post {
            terrainSource = TileSourceConfig(template, clampedZoom)
            groundReliefEnabled = true
            engine?.setTerrainSource(template, clampedZoom)
        }
        requestFrame()
    }

    /**
     * Enables or disables 3D ground relief rendering.
     * Applied on engine creation if called before the surface is ready, or immediately if live.
     */
    fun setGroundReliefEnabled(enabled: Boolean) {
        render.post {
            groundReliefEnabled = enabled
            engine?.setGroundReliefEnabled(enabled)
        }
        requestFrame()
    }

    /**
     * Configures the PMTiles 3D model archive URL (HTTP(S) or `file://`), or null to disable.
     * Applied on engine creation if called before the surface is ready, or immediately if live.
     */
    fun setModelArchive(url: String?) {
        render.post {
            modelArchiveUrl = url
            hasModelArchiveOverride = true
            engine?.setModelArchive(url)
        }
        requestFrame()
    }

    /**
     * Configures the dedicated PMTiles landmark horizon archive URL (HTTP(S) or `file://`), or null to disable.
     * Applied on engine creation if called before the surface is ready, or immediately if live.
     */
    fun setLandmarkArchive(url: String?) {
        render.post {
            landmarkArchiveUrl = url
            hasLandmarkArchiveOverride = true
            engine?.setLandmarkArchive(url)
        }
        requestFrame()
    }

    /** Number of 3D model tiles drawn in the most recent frame. */
    fun modelTileDrawnCount(): Int = queryEngine(0) { it.modelTileDrawnCount().toInt() }

    /**
     * Total Endure instanced prop/tree instances actively scheduled for drawing in the last frame
     * (after distance culling and archive-model footprint suppression).
     */
    fun endureDrawnInstancedPropCount(): Int = queryEngine(0) { it.endureDrawnInstancedPropCount().toInt() }

    /**
     * Suppresses plain extruded buildings for the given OSM IDs (raw 44-bit or Protomaps feature IDs).
     */
    fun setHiddenBuildingIds(ids: List<Long>) {
        val copy = ids.map(Long::toULong)
        render.post {
            hiddenBuildingIds = copy
            engine?.setHiddenBuildingIds(copy)
        }
        requestFrame()
    }

    /**
     * Suppresses plain extruded buildings atomically for every `(z, x, y)` tile covered by
     * procedural Endure buildings (including z15 children of z14 quartered tiles).
     */
    fun setProceduralCoveredTiles(tiles: List<FfiTileCoord>) {
        val copy = tiles.toList()
        render.post {
            proceduralCoveredTiles = copy
            engine?.setProceduralCoveredTiles(copy)
        }
        requestFrame()
    }

    /**
     * Returns the sorted, deduplicated 44-bit OSM IDs currently replaced by drawn 3D model tiles
     * so the client can skip them when generating procedural building meshes or props.
     */
    fun modelArchiveReplacedOsmIds(): List<Long> =
        queryEngine(emptyList()) { it.modelArchiveReplacedOsmIds().map(ULong::toLong) }

    /** Enables or disables 2-cascade directional CSM shadows. */
    fun setShadowsEnabled(enabled: Boolean) {
        render.post {
            shadowsEnabledOverride = enabled
            engine?.setShadowsEnabled(enabled)
        }
        requestFrame()
    }

    /** Whether 2-cascade directional CSM shadows are enabled. */
    fun shadowsEnabled(): Boolean = queryEngine(false) { it.shadowsEnabled() }

    /**
     * Bilinearly samples terrain elevation in metres at `(longitude, latitude)`
     * from the finest loaded relief tile, or null if no relief tile covers the point yet.
     */
    fun elevation(longitude: Double, latitude: Double): Double? =
        queryEngine(null) { it.elevation(longitude, latitude)?.toDouble() }

    /**
     * Registers or replaces a skinned GLB 3D scene model anchored at `(longitude, latitude, altitudeM)`.
     * Queued until engine creation if called before the surface is ready.
     */
    fun setSkinnedModelFromGlb(
        id: String,
        glbBytes: ByteArray,
        longitude: Double,
        latitude: Double,
        altitudeM: Float,
        bearingDeg: Float,
        scale: Float,
        onError: ((String) -> Unit)? = null,
    ) {
        val bytesCopy = glbBytes.copyOf()
        render.post {
            val current = engine
            if (current == null) {
                pendingSkinnedModels[id] = PendingSkinnedModel(
                    id = id,
                    glbBytes = bytesCopy,
                    longitude = longitude,
                    latitude = latitude,
                    altitudeM = altitudeM,
                    bearingDeg = bearingDeg,
                    scale = scale,
                    onError = onError,
                )
            } else {
                pendingSkinnedModels.remove(id)
                try {
                    current.setSkinnedModelFromGlb(id, bytesCopy, longitude, latitude, altitudeM, bearingDeg, scale)
                } catch (failure: MapEngineException) {
                    val reason = failure.message ?: failure.toString()
                    onError?.let { callback -> post { callback(reason) } }
                }
            }
        }
        requestFrame()
    }

    /**
     * Updates a registered skinned 3D model's geographic placement and skeletal joint matrices
     * (`16 * N` column-major floats).
     */
    fun updateSkinnedModelPose(
        id: String,
        longitude: Double,
        latitude: Double,
        altitudeM: Float,
        bearingDeg: Float,
        scale: Float,
        jointMatrices: FloatArray,
    ) {
        val matrices = jointMatrices.copyOf()
        render.post {
            val current = engine
            if (current == null) {
                pendingSkinnedModels[id]?.let { pending ->
                    pending.longitude = longitude
                    pending.latitude = latitude
                    pending.altitudeM = altitudeM
                    pending.bearingDeg = bearingDeg
                    pending.scale = scale
                    pending.jointMatrices = matrices
                }
            } else {
                current.updateSkinnedModelPose(id, longitude, latitude, altitudeM, bearingDeg, scale, matrices.asList())
            }
        }
        requestFrame()
    }

    /** Removes a registered skinned 3D scene model by ID. */
    fun removeSkinnedModel(id: String) {
        render.post {
            pendingSkinnedModels.remove(id)
            engine?.removeSkinnedModel(id)
        }
        requestFrame()
    }

    /**
     * Registers or replaces a static or skinned GLB scene model by numeric [id]
     * with full geographic placement, orientation (`bearingDeg`, `pitchDeg`, `rollDeg`),
     * uniform [scale], and [visible] flag.
     */
    fun setSceneModelFromGlb(
        id: Int,
        glbBytes: ByteArray,
        longitude: Double,
        latitude: Double,
        elevationM: Float = 0f,
        bearingDeg: Float = 0f,
        pitchDeg: Float = 0f,
        rollDeg: Float = 0f,
        scale: Float = 1f,
        visible: Boolean = true,
        onError: ((String) -> Unit)? = null,
    ) {
        val bytesCopy = glbBytes.copyOf()
        render.post {
            val current = engine
            if (current == null) {
                pendingSceneModels[id] = PendingSceneModel(
                    id = id,
                    glbBytes = bytesCopy,
                    longitude = longitude,
                    latitude = latitude,
                    elevationM = elevationM,
                    bearingDeg = bearingDeg,
                    pitchDeg = pitchDeg,
                    rollDeg = rollDeg,
                    scale = scale,
                    visible = visible,
                    onError = onError,
                )
            } else {
                pendingSceneModels.remove(id)
                try {
                    current.setSceneModelFromGlb(
                        id.toUInt(),
                        bytesCopy,
                        longitude,
                        latitude,
                        elevationM,
                        bearingDeg,
                        pitchDeg,
                        rollDeg,
                        scale,
                        visible,
                    )
                } catch (failure: MapEngineException) {
                    val reason = failure.message ?: failure.toString()
                    onError?.let { callback -> post { callback(reason) } }
                }
            }
        }
        requestFrame()
    }

    /**
     * Updates a numeric-ID static or skinned scene model's pose, visibility, and optional joint matrices.
     */
    fun updateSceneModel(
        id: Int,
        longitude: Double,
        latitude: Double,
        elevationM: Float = 0f,
        bearingDeg: Float = 0f,
        pitchDeg: Float = 0f,
        rollDeg: Float = 0f,
        scale: Float = 1f,
        visible: Boolean = true,
        jointMatrices: FloatArray? = null,
    ) {
        val matrices = jointMatrices?.copyOf()
        render.post {
            val current = engine
            if (current == null) {
                pendingSceneModels[id]?.let { pending ->
                    pending.longitude = longitude
                    pending.latitude = latitude
                    pending.elevationM = elevationM
                    pending.bearingDeg = bearingDeg
                    pending.pitchDeg = pitchDeg
                    pending.rollDeg = rollDeg
                    pending.scale = scale
                    pending.visible = visible
                    if (matrices != null) pending.jointMatrices = matrices
                }
            } else {
                current.updateSceneModel(
                    id.toUInt(),
                    longitude,
                    latitude,
                    elevationM,
                    bearingDeg,
                    pitchDeg,
                    rollDeg,
                    scale,
                    visible,
                    matrices?.asList(),
                )
            }
        }
        requestFrame()
    }

    /** Toggles visibility of a numeric-ID scene model. */
    fun setSceneModelVisible(id: Int, visible: Boolean) {
        render.post {
            val current = engine
            if (current == null) {
                pendingSceneModels[id]?.visible = visible
            } else {
                current.setSceneModelVisible(id.toUInt(), visible)
            }
        }
        requestFrame()
    }

    /** Removes a numeric-ID scene model. */
    fun removeSceneModel(id: Int) {
        render.post {
            pendingSceneModels.remove(id)
            engine?.removeSceneModel(id.toUInt())
        }
        requestFrame()
    }

    /**
     * Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model,
     * or `null` before load or after removal.
     */
    fun sceneModelLocalBounds(id: Int): FfiSceneModelBounds? =
        queryEngine(null) { it.sceneModelLocalBounds(id.toULong()) }

    /**
     * Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model,
     * or `null` before load or after removal.
     */
    fun sceneModelLocalBounds(id: Long): FfiSceneModelBounds? =
        queryEngine(null) { it.sceneModelLocalBounds(id.toULong()) }

    // Endure World (T1-T7)

    /**
     * Updates the Endure environment uniform and syncs the map's sun direction,
     * ground fog / replay haze, and horizon sky/stars settings.
     */
    fun setEndureEnvironment(env: FfiEndureEnvironment) {
        val copy = env.copy()
        render.post {
            endureEnvironment = copy
            engine?.setEndureEnvironment(copy)
        }
        requestFrame()
    }

    /** Uploads the procedural building palette texture and facade atlas v2 texture (RGBA8). */
    fun setProceduralBuildingTextures(
        paletteRgba: ByteArray,
        palWidth: Int,
        palHeight: Int,
        facadeRgba: ByteArray,
        facWidth: Int,
        facHeight: Int,
    ) {
        val config = BuildingTexturesConfig(
            paletteRgba = paletteRgba.copyOf(),
            palWidth = palWidth.coerceAtLeast(0).toUInt(),
            palHeight = palHeight.coerceAtLeast(0).toUInt(),
            facadeRgba = facadeRgba.copyOf(),
            facWidth = facWidth.coerceAtLeast(0).toUInt(),
            facHeight = facHeight.coerceAtLeast(0).toUInt(),
        )
        render.post {
            buildingTextures = config
            engine?.setProceduralBuildingTextures(
                config.paletteRgba,
                config.palWidth,
                config.palHeight,
                config.facadeRgba,
                config.facWidth,
                config.facHeight,
            )
        }
        requestFrame()
    }

    /**
     * Uploads or replaces a procedural building tile (strictly v2 14-float vertex layout, with
     * optional per-building footprint anchors and pick spans for non-zero `osmId` ray picking)
     * and enforces [byteBudgetBytes] via LRU eviction.
     *
     * Legacy v1 (12-float) and wrong-stride/out-of-bounds buffers are rejected loudly in native
     * code, logged at `Log.e`, and reported to [onError] on the main thread.
     */
    fun upsertProceduralBuildingTile(
        key: String,
        tileLat: Double,
        tileLng: Double,
        vertices: FloatArray,
        opaqueIndices: IntArray,
        contactIndices: IntArray = IntArray(0),
        byteBudgetBytes: Long = DEFAULT_PROCEDURAL_BUILDING_BUDGET_BYTES,
        buildingAnchors: FloatArray = FloatArray(0),
        buildingSpans: List<FfiEndureKitBuildingPickSpan> = emptyList(),
        onError: ((String) -> Unit)? = null,
    ) {
        val vertsCopy = vertices.copyOf()
        val opaqueCopy = opaqueIndices.copyOf()
        val contactCopy = contactIndices.copyOf()
        val anchorsCopy = buildingAnchors.copyOf()
        val spansCopy = buildingSpans.toList()
        val budget = byteBudgetBytes.coerceAtLeast(0L).toULong()
        render.post {
            val current = engine
            if (current == null) {
                pendingBuildingTiles[key] = PendingBuildingTile(
                    key = key,
                    tileLat = tileLat,
                    tileLng = tileLng,
                    vertices = vertsCopy,
                    opaqueIndices = opaqueCopy,
                    contactIndices = contactCopy,
                    byteBudgetBytes = budget,
                    buildingAnchors = anchorsCopy,
                    buildingSpans = spansCopy,
                    onError = onError,
                )
            } else {
                pendingBuildingTiles.remove(key)
                try {
                    current.upsertProceduralBuildingTile(
                        key,
                        tileLat,
                        tileLng,
                        vertsCopy.asList(),
                        opaqueCopy.map(Int::toUInt),
                        contactCopy.map(Int::toUInt),
                        budget,
                        anchorsCopy.asList(),
                        spansCopy,
                    )
                } catch (failure: MapEngineException) {
                    val reason = failure.message ?: failure.toString()
                    Log.e("ImmersiveMap", "upsertProceduralBuildingTile($key) failed: $reason", failure)
                    onError?.let { callback -> post { callback(reason) } }
                }
            }
        }
        requestFrame()
    }

    /** Removes a procedural building tile by key. */
    fun removeProceduralBuildingTile(key: String) {
        render.post {
            pendingBuildingTiles.remove(key)
            engine?.removeProceduralBuildingTile(key)
        }
        requestFrame()
    }

    /** Uploads or replaces a ground water tile. */
    fun upsertGroundWaterTile(
        key: String,
        tileLat: Double,
        tileLng: Double,
        vertices: FloatArray,
        indices: IntArray,
    ) {
        val vertsCopy = vertices.copyOf()
        val indicesCopy = indices.copyOf()
        render.post {
            val current = engine
            if (current == null) {
                pendingWaterTiles[key] = PendingWaterTile(
                    key = key,
                    tileLat = tileLat,
                    tileLng = tileLng,
                    vertices = vertsCopy,
                    indices = indicesCopy,
                )
            } else {
                pendingWaterTiles.remove(key)
                current.upsertGroundWaterTile(
                    key,
                    tileLat,
                    tileLng,
                    vertsCopy.asList(),
                    indicesCopy.map(Int::toUInt),
                )
            }
        }
        requestFrame()
    }

    /** Removes a ground water tile by key. */
    fun removeGroundWaterTile(key: String) {
        render.post {
            pendingWaterTiles.remove(key)
            engine?.removeGroundWaterTile(key)
        }
        requestFrame()
    }

    /** Registers an instanced mesh asset for T1 kits & T3 props. */
    fun registerInstancedMesh(
        assetId: String,
        vertices: FloatArray,
        indices: IntArray,
        textureRgba: ByteArray? = null,
        texWidth: Int = 0,
        texHeight: Int = 0,
    ) {
        val vertsCopy = vertices.copyOf()
        val indicesCopy = indices.copyOf()
        val texCopy = textureRgba?.copyOf()
        val w = texWidth.coerceAtLeast(0).toUInt()
        val h = texHeight.coerceAtLeast(0).toUInt()
        render.post {
            val current = engine
            if (current == null) {
                pendingInstancedMeshes[assetId] = PendingInstancedMesh(
                    assetId = assetId,
                    vertices = vertsCopy,
                    indices = indicesCopy,
                    textureRgba = texCopy,
                    texWidth = w,
                    texHeight = h,
                )
            } else {
                pendingInstancedMeshes.remove(assetId)
                current.registerInstancedMesh(
                    assetId,
                    vertsCopy.asList(),
                    indicesCopy.map(Int::toUInt),
                    texCopy,
                    w,
                    h,
                )
            }
        }
        requestFrame()
    }

    /** Sets or replaces an instanced placement batch for [assetId]. */
    fun setInstancedBatch(
        batchKey: String,
        assetId: String,
        instances: List<FfiEndureInstance>,
    ) {
        val copy = instances.toList()
        render.post {
            val current = engine
            if (current == null) {
                pendingInstancedBatches[batchKey] = PendingInstancedBatch(batchKey, assetId, copy)
            } else {
                pendingInstancedBatches.remove(batchKey)
                current.setInstancedBatch(batchKey, assetId, copy)
            }
        }
        requestFrame()
    }

    /** Removes an instanced placement batch by key. */
    fun removeInstancedBatch(batchKey: String) {
        render.post {
            pendingInstancedBatches.remove(batchKey)
            engine?.removeInstancedBatch(batchKey)
        }
        requestFrame()
    }

    // Tree-Pattern Pack-Building Kit Instancing

    /**
     * Uploads or replaces a shared sRGB pack palette texture (`Nearest` + `ClampToEdge`)
     * referenced by pack-building kit modules via [paletteId].
     */
    fun setKitPaletteRgba(paletteId: String, rgba: ByteArray, width: Int, height: Int) {
        val config = KitPaletteConfig(
            paletteId = paletteId,
            rgba = rgba.copyOf(),
            width = width.coerceAtLeast(0).toUInt(),
            height = height.coerceAtLeast(0).toUInt(),
        )
        render.post {
            kitPalettes[paletteId] = config
            engine?.setKitPaletteRgba(config.paletteId, config.rgba, config.width, config.height)
        }
        requestFrame()
    }

    /**
     * Lazily registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`)
     * with standard and night-lit submesh index lists referencing [paletteId].
     */
    fun registerKitModule(
        moduleKey: String,
        paletteId: String,
        vertices: FloatArray,
        stdIndices: IntArray,
        nightIndices: IntArray = IntArray(0),
    ) {
        val vertsCopy = vertices.copyOf()
        val stdCopy = stdIndices.copyOf()
        val nightCopy = nightIndices.copyOf()
        render.post {
            val current = engine
            if (current == null) {
                pendingKitImmKitModules.remove(moduleKey)
                pendingKitImmKitV2Chunks.remove(moduleKey)
                pendingKitModules[moduleKey] = PendingKitModule(
                    moduleKey = moduleKey,
                    paletteId = paletteId,
                    vertices = vertsCopy,
                    stdIndices = stdCopy,
                    nightIndices = nightCopy,
                )
            } else {
                pendingKitImmKitModules.remove(moduleKey)
                pendingKitImmKitV2Chunks.remove(moduleKey)
                pendingKitModules.remove(moduleKey)
                current.registerKitModule(
                    moduleKey,
                    paletteId,
                    vertsCopy.asList(),
                    stdCopy.map(Int::toUInt),
                    nightCopy.map(Int::toUInt),
                )
            }
        }
        requestFrame()
    }

    /** Returns `true` if [moduleKey] is currently cached on the GPU (or queued for upload). */
    fun hasKitModule(moduleKey: String): Boolean {
        if (Looper.myLooper() == renderThread.looper) {
            return engine?.hasKitModule(moduleKey)
                ?: (
                    pendingKitModules.containsKey(moduleKey) ||
                        pendingKitImmKitModules.containsKey(moduleKey) ||
                        pendingKitImmKitV2Chunks.containsKey(moduleKey)
                    )
        }
        var result = false
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                result = engine?.hasKitModule(moduleKey)
                    ?: (
                        pendingKitModules.containsKey(moduleKey) ||
                            pendingKitImmKitModules.containsKey(moduleKey) ||
                            pendingKitImmKitV2Chunks.containsKey(moduleKey)
                        )
            } finally {
                done.countDown()
            }
        }
        if (!posted) return false
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        return result
    }

    /**
     * Validates and retains a raw `.immkit` binary pack in CPU memory without uploading unused
     * module geometry to the GPU. Returns the number of modules in the pack, or `0` on error.
     */
    fun loadKitPackImmKit(packName: String, bytes: ByteArray): Int {
        val bytesCopy = bytes.copyOf()
        if (Looper.myLooper() == renderThread.looper) {
            val current = engine
            return if (current == null) {
                val count = parseImmKitHeaderModuleCount(bytesCopy)
                if (count > 0) pendingKitImmKitPacks[packName] = bytesCopy
                count
            } else {
                pendingKitImmKitPacks.remove(packName)
                current.loadKitPackImmkit(packName, bytesCopy).toInt()
            }
        }
        var result = 0
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                val current = engine
                result = if (current == null) {
                    val count = parseImmKitHeaderModuleCount(bytesCopy)
                    if (count > 0) pendingKitImmKitPacks[packName] = bytesCopy
                    count
                } else {
                    pendingKitImmKitPacks.remove(packName)
                    current.loadKitPackImmkit(packName, bytesCopy).toInt()
                }
            } finally {
                done.countDown()
            }
        }
        if (!posted) return 0
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        return result
    }

    /** Returns `true` if the `.immkit` pack [packName] is currently loaded (or queued for load). */
    fun hasKitPackImmKit(packName: String): Boolean {
        if (Looper.myLooper() == renderThread.looper) {
            return engine?.hasKitPackImmkit(packName) ?: pendingKitImmKitPacks.containsKey(packName)
        }
        var result = false
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                result = engine?.hasKitPackImmkit(packName) ?: pendingKitImmKitPacks.containsKey(packName)
            } finally {
                done.countDown()
            }
        }
        if (!posted) return false
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        return result
    }

    /**
     * Uploads one module from a loaded `.immkit` pack directly into GPU buffers (zero per-vertex loop).
     * Returns `true` if uploaded (or queued while the engine is initializing).
     */
    fun registerKitModuleFromImmKit(
        packName: String,
        moduleId: String,
        moduleKey: String,
        paletteId: String,
    ): Boolean {
        if (Looper.myLooper() == renderThread.looper) {
            val current = engine
            val ok = if (current == null) {
                if (pendingKitImmKitPacks.containsKey(packName)) {
                    pendingKitModules.remove(moduleKey)
                    pendingKitImmKitV2Chunks.remove(moduleKey)
                    pendingKitImmKitModules[moduleKey] = PendingKitImmKitModule(
                        packName = packName,
                        moduleId = moduleId,
                        moduleKey = moduleKey,
                        paletteId = paletteId,
                    )
                    true
                } else {
                    false
                }
            } else {
                pendingKitModules.remove(moduleKey)
                pendingKitImmKitModules.remove(moduleKey)
                pendingKitImmKitV2Chunks.remove(moduleKey)
                current.registerKitModuleFromImmkit(packName, moduleId, moduleKey, paletteId)
            }
            if (ok) requestFrame()
            return ok
        }
        var result = false
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                val current = engine
                result = if (current == null) {
                    if (pendingKitImmKitPacks.containsKey(packName)) {
                        pendingKitModules.remove(moduleKey)
                        pendingKitImmKitV2Chunks.remove(moduleKey)
                        pendingKitImmKitModules[moduleKey] = PendingKitImmKitModule(
                            packName = packName,
                            moduleId = moduleId,
                            moduleKey = moduleKey,
                            paletteId = paletteId,
                        )
                        true
                    } else {
                        false
                    }
                } else {
                    pendingKitModules.remove(moduleKey)
                    pendingKitImmKitModules.remove(moduleKey)
                    pendingKitImmKitV2Chunks.remove(moduleKey)
                    current.registerKitModuleFromImmkit(packName, moduleId, moduleKey, paletteId)
                }
            } finally {
                done.countDown()
            }
        }
        if (!posted) return false
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        if (result) requestFrame()
        return result
    }

    /** Releases the retained `.immkit` pack bytes for [packName] from CPU memory. */
    fun unloadKitPackImmKit(packName: String) {
        render.post {
            pendingKitImmKitPacks.remove(packName)
            pendingKitImmKitModules.entries.removeAll { it.value.packName == packName }
            engine?.unloadKitPackImmkit(packName)
        }
    }

    /**
     * Parses the 32-byte IMKT v2 header and returns lightweight camelCase JSON metadata without
     * retaining bytes, or `""` on error. Safe to call from any thread before engine init.
     */
    fun parseImmKitV2HeaderJson(bytes: ByteArray): String = parseImmkitV2HeaderJson(bytes)

    /**
     * Parses the IMKT v2 directory block from a prefix slice and returns lightweight camelCase JSON
     * metadata without retaining bytes, or `""` on error. Safe to call from any thread before engine init.
     */
    fun parseImmKitV2DirectoryJson(bytes: ByteArray): String = parseImmkitV2DirectoryJson(bytes)

    /**
     * Decodes a single IMKT v2 module chunk (raw or RFC 1951 deflate-raw), uploads its GPU
     * buffers, and immediately drops any temporary CPU buffer so zero whole-pack CPU memory is retained.
     */
    fun registerKitModuleImmKitV2Chunk(
        moduleKey: String,
        paletteId: String,
        vertexCount: Int,
        stdIndexCount: Int,
        nightIndexCount: Int,
        codec: Int,
        chunkBytes: ByteArray,
    ): Boolean {
        if (vertexCount <= 0 || chunkBytes.isEmpty()) return false
        val chunkCopy = chunkBytes.copyOf()
        val vCount = vertexCount.toUInt()
        val stdCount = stdIndexCount.coerceAtLeast(0).toUInt()
        val nightCount = nightIndexCount.coerceAtLeast(0).toUInt()
        val codecU = codec.coerceAtLeast(0).toUInt()
        if (Looper.myLooper() == renderThread.looper) {
            val current = engine
            val ok = if (current == null) {
                pendingKitModules.remove(moduleKey)
                pendingKitImmKitModules.remove(moduleKey)
                pendingKitImmKitV2Chunks[moduleKey] = PendingKitImmKitV2Chunk(
                    moduleKey = moduleKey,
                    paletteId = paletteId,
                    vertexCount = vCount,
                    stdIndexCount = stdCount,
                    nightIndexCount = nightCount,
                    codec = codecU,
                    chunkBytes = chunkCopy,
                )
                true
            } else {
                pendingKitModules.remove(moduleKey)
                pendingKitImmKitModules.remove(moduleKey)
                pendingKitImmKitV2Chunks.remove(moduleKey)
                current.registerKitModuleImmkitV2Chunk(
                    moduleKey,
                    paletteId,
                    vCount,
                    stdCount,
                    nightCount,
                    codecU,
                    chunkCopy,
                )
            }
            if (ok) requestFrame()
            return ok
        }
        var result = false
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                val current = engine
                result = if (current == null) {
                    pendingKitModules.remove(moduleKey)
                    pendingKitImmKitModules.remove(moduleKey)
                    pendingKitImmKitV2Chunks[moduleKey] = PendingKitImmKitV2Chunk(
                        moduleKey = moduleKey,
                        paletteId = paletteId,
                        vertexCount = vCount,
                        stdIndexCount = stdCount,
                        nightIndexCount = nightCount,
                        codec = codecU,
                        chunkBytes = chunkCopy,
                    )
                    true
                } else {
                    pendingKitModules.remove(moduleKey)
                    pendingKitImmKitModules.remove(moduleKey)
                    pendingKitImmKitV2Chunks.remove(moduleKey)
                    current.registerKitModuleImmkitV2Chunk(
                        moduleKey,
                        paletteId,
                        vCount,
                        stdCount,
                        nightCount,
                        codecU,
                        chunkCopy,
                    )
                }
            } finally {
                done.countDown()
            }
        }
        if (!posted) return false
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        if (result) requestFrame()
        return result
    }

    /** Configures the LRU GPU memory cap for cached pack-building kit module meshes. */
    fun setKitMeshBudgetBytes(budgetBytes: Long) {
        val clamped = budgetBytes.coerceAtLeast(0L).toULong()
        render.post {
            kitMeshBudgetBytes = clamped
            engine?.setKitMeshBudgetBytes(clamped)
        }
        requestFrame()
    }

    /**
     * Uploads or replaces a single tile's pack-building kit instances (`16 floats` / 64 bytes per instance)
     * grouped by `moduleKey` matching [rangesJson], together with optional per-building pick spans for
     * relief-lifted ray picking.
     */
    fun upsertKitTileInstances(
        tileKey: String,
        tileLat: Double,
        tileLng: Double,
        instances: FloatArray,
        rangesJson: String,
        buildingSpans: List<FfiEndureKitBuildingPickSpan> = emptyList(),
    ) {
        val instancesCopy = instances.copyOf()
        val spansCopy = buildingSpans.toList()
        render.post {
            val current = engine
            if (current == null) {
                pendingKitTileInstances[tileKey] = PendingKitTileInstances(
                    tileKey = tileKey,
                    tileLat = tileLat,
                    tileLng = tileLng,
                    instances = instancesCopy,
                    rangesJson = rangesJson,
                    buildingSpans = spansCopy,
                )
            } else {
                pendingKitTileInstances.remove(tileKey)
                current.upsertKitTileInstances(
                    tileKey,
                    tileLat,
                    tileLng,
                    instancesCopy.asList(),
                    rangesJson,
                    spansCopy,
                )
            }
        }
        requestFrame()
    }

    /** Removes a single tile's pack-building kit instance buffer by key. */
    fun removeKitTileInstances(tileKey: String) {
        render.post {
            pendingKitTileInstances.remove(tileKey)
            engine?.removeKitTileInstances(tileKey)
        }
        requestFrame()
    }

    /** Clears all per-tile pack-building kit instance buffers. */
    fun clearKitTileInstances() {
        render.post {
            pendingKitTileInstances.clear()
            engine?.clearKitTileInstances()
        }
        requestFrame()
    }

    /** Resident GPU memory used exclusively by procedural building and ground water tiles (bytes). */
    fun getBuildingAndWaterGpuBytes(): Long =
        queryEngine(0L) { it.getBuildingAndWaterGpuBytes().toLong() }

    /** Separate-category resident GPU memory stats across Endure world & 2D subsystems as camelCase JSON. */
    fun getEndureGpuStatsJson(): String =
        queryEngine("{}") { it.getEndureGpuStatsJson() }

    /** Updates volumetric precipitation, clouds, and lightning bolt state. */
    fun setWeatherState(weather: FfiEndureWeather) {
        val copy = weather.copy()
        render.post {
            weatherState = copy
            engine?.setWeatherState(copy)
        }
        requestFrame()
    }

    /** Sets terrain-draped 3D route ribbons. */
    fun setDrapedRoutes(routes: List<FfiEndureDrapedRoute>) {
        val copy = routes.toList()
        render.post {
            drapedRoutes = copy
            engine?.setDrapedRoutes(copy)
        }
        requestFrame()
    }

    /** Sets 3D extruded hazard/AQI/smoke overlay volumes. */
    fun setOverlayVolumes(volumes: List<FfiEndureOverlayVolume>) {
        val copy = volumes.toList()
        render.post {
            overlayVolumes = copy
            engine?.setOverlayVolumes(copy)
        }
        requestFrame()
    }

    /**
     * Unprojects `(screenX, screenY)` in device pixels and tests instanced props ->
     * procedural buildings -> ground water -> terrain heightfield raymarch.
     */
    fun pick(screenX: Float, screenY: Float): FfiEndurePickResult? =
        queryEngine(null) { it.pick(screenX, screenY) }

    /** Sets the highlighted procedural building seed (`0f` clears highlight). */
    fun setHighlightedBuildingSeed(seed: Float) {
        render.post {
            highlightedBuildingSeed = seed
            engine?.setHighlightedBuildingSeed(seed)
        }
        requestFrame()
    }

    /** Total GPU memory currently used by the Endure world subsystem (bytes). */
    fun endureGpuBytes(): Long = queryEngine(0L) { it.endureGpuBytes().toLong() }

    /** Returns true when dynamic weather, water, wind sway, active routes, or label fades require continuous redraws. */
    fun needsContinuousRedraw(): Boolean = queryEngine(false) { it.needsContinuousRedraw() }

    /** Returns true when ambient animated effects (water, clouds, wind, routes, location pulse) exist. */
    fun hasAmbientAnimation(): Boolean = queryEngine(false) { it.hasAmbientAnimation() }

    /** Total GPU frames rendered on this engine instance. */
    fun frameCount(): Long = queryEngine(0L) { it.frameCount().toLong() }

    /** Current 3-tier render-on-demand pacing state. */
    fun renderTier(): RenderDemandTier = currentRenderTier

    /** Whether a live `wgpu::Surface` is currently attached to the engine. */
    fun isSurfaceAttached(): Boolean = surfaceAttached && !isPaused

    /** Returns the active GPU backend identifier (`"vulkan"`, `"gl"`, etc.), or `""` before engine init. */
    fun backendName(): String = queryEngine("") { it.backendName() }

    // Phase 3B: 2D GPU Pins, Clustering, User Location, App Vector Layers, Raster & MVT Overlays, Camera & Presets

    /** Replaces the active set of GPU-rendered 2D screen-space pins & clusters. */
    fun setPins2d(pins: List<FfiEndurePin2D>) {
        val copy = pins.toList()
        render.post {
            pins2d = copy
            engine?.setPins2d(copy)
        }
        requestFrame()
    }

    /** Clusters geographic points deterministically using Mercator pixel-grid greedy clustering. */
    fun clusterPoints2d(
        points: List<FfiClusterInputPoint>,
        zoom: Double,
        radiusPx: Double = 50.0,
        maxZoom: Double = 14.0,
    ): List<FfiClusterOutput> =
        queryEngine(emptyList()) { it.clusterPoints2d(points, zoom, radiusPx, maxZoom) }

    /** Hit-tests GPU 2D pins at `(screenX, screenY)` in device pixels. */
    fun pickPin2d(screenX: Float, screenY: Float): FfiEndurePin2D? =
        queryEngine(null) { it.pickPin2d(screenX, screenY) }

    /** Updates the live user-location blue dot, pulsing accuracy ring, and compass heading cone. */
    fun setUserLocation(
        lng: Double,
        lat: Double,
        accuracyM: Float,
        headingDeg: Float? = null,
        visible: Boolean = true,
    ) {
        val state = PendingUserLocation2D(lng, lat, accuracyM, headingDeg, visible)
        render.post {
            userLocation2d = state
            engine?.setUserLocation(lng, lat, accuracyM, headingDeg, visible)
        }
        requestFrame()
    }

    /** Sets GeoJSON polygons (exterior + holes) for [layerId]. */
    fun setGeojsonPolygons2d(layerId: String, polygons: List<FfiEndurePolygon2D>) {
        val copy = polygons.toList()
        render.post {
            vectorLayers2d.getOrPut(layerId) { PendingVectorLayer2D() }.polygons = copy
            engine?.setGeojsonPolygons2d(layerId, copy)
        }
        requestFrame()
    }

    /** Sets mitered 2D polylines (with optional casing) for [layerId]. */
    fun setPolylines2d(layerId: String, polylines: List<FfiEndurePolyline2D>) {
        val copy = polylines.toList()
        render.post {
            vectorLayers2d.getOrPut(layerId) { PendingVectorLayer2D() }.polylines = copy
            engine?.setPolylines2d(layerId, copy)
        }
        requestFrame()
    }

    /** Sets 2D circles/discs (screen-pixel or ground-metre radius) for [layerId]. */
    fun setCircles2d(layerId: String, circles: List<FfiEndureCircle2D>) {
        val copy = circles.toList()
        render.post {
            vectorLayers2d.getOrPut(layerId) { PendingVectorLayer2D() }.circles = copy
            engine?.setCircles2d(layerId, copy)
        }
        requestFrame()
    }

    /** Removes a 2D vector overlay layer by ID. */
    fun removeVectorLayer2d(layerId: String) {
        render.post {
            vectorLayers2d.remove(layerId)
            engine?.removeVectorLayer2d(layerId)
        }
        requestFrame()
    }

    /** Hit-tests 2D app vector layers (circles -> polylines -> polygons) at `(screenX, screenY)`. */
    fun pickVectorLayer2d(
        screenX: Float,
        screenY: Float,
        radiusPx: Float = 22f,
    ): FfiEndureVector2DHit? =
        queryEngine(null) { it.pickVectorLayer2d(screenX, screenY, radiusPx) }

    /** Configures or updates an external `{z}/{x}/{y}` raster tile overlay. */
    fun setRasterOverlay(
        id: String,
        urlTemplate: String,
        minZoom: Int,
        maxZoom: Int,
        opacity: Float = 1f,
        fadeStartZoom: Float = 0f,
        fadeEndZoom: Float = 0f,
        visible: Boolean = true,
    ) {
        val minZ = minZoom.coerceIn(0, 255).toUByte()
        val maxZ = maxZoom.coerceIn(0, 255).toUByte()
        val config = PendingRasterOverlay(
            id = id,
            urlTemplate = urlTemplate,
            minZoom = minZ,
            maxZoom = maxZ,
            opacity = opacity,
            fadeStartZoom = fadeStartZoom,
            fadeEndZoom = fadeEndZoom,
            visible = visible,
        )
        render.post {
            rasterOverlays[id] = config
            engine?.setRasterOverlay(
                id,
                urlTemplate,
                minZ,
                maxZ,
                opacity,
                fadeStartZoom,
                fadeEndZoom,
                visible,
            )
        }
        requestFrame()
    }

    /** Removes an external raster tile overlay and releases its cached GPU tiles. */
    fun removeRasterOverlay(id: String) {
        render.post {
            rasterOverlays.remove(id)
            engine?.removeRasterOverlay(id)
        }
        requestFrame()
    }

    /** Configures or updates a secondary MVT route vector tile overlay. */
    fun setMvtRouteOverlay(
        id: String,
        urlTemplate: String,
        sourceLayer: String,
        minZoom: Int,
        maxZoom: Int,
        visible: Boolean = true,
        filterActivityTypes: List<String> = emptyList(),
        selectedRouteIds: List<String> = emptyList(),
    ) {
        val minZ = minZoom.coerceIn(0, 255).toUByte()
        val maxZ = maxZoom.coerceIn(0, 255).toUByte()
        val filtersCopy = filterActivityTypes.toList()
        val selectedCopy = selectedRouteIds.toList()
        val config = PendingMvtRouteOverlay(
            id = id,
            urlTemplate = urlTemplate,
            sourceLayer = sourceLayer,
            minZoom = minZ,
            maxZoom = maxZ,
            visible = visible,
            filterActivityTypes = filtersCopy,
            selectedRouteIds = selectedCopy,
        )
        render.post {
            mvtRouteOverlays[id] = config
            engine?.setMvtRouteOverlay(
                id,
                urlTemplate,
                sourceLayer,
                minZ,
                maxZ,
                visible,
                filtersCopy,
                selectedCopy,
            )
        }
        requestFrame()
    }

    /** Clears cached tiles for an MVT route overlay so it re-fetches fresh tiles on next frame. */
    fun refreshMvtRouteOverlay(id: String) {
        render.post { engine?.refreshMvtRouteOverlay(id) }
        requestFrame()
    }

    /** Removes a secondary MVT route overlay by ID. */
    fun removeMvtRouteOverlay(id: String) {
        render.post {
            mvtRouteOverlays.remove(id)
            engine?.removeMvtRouteOverlay(id)
        }
        requestFrame()
    }

    /** Tap hit-tests secondary MVT routes within [radiusPx] (device pixels). */
    fun pickMvtRoutes(
        screenX: Float,
        screenY: Float,
        radiusPx: Float = 22f,
    ): List<FfiEndureMvtRouteHit> =
        queryEngine(emptyList()) { it.pickMvtRoutes(screenX, screenY, radiusPx) }

    /** Returns the current camera snapshot `(latitude, longitude, zoom, bearing, pitch)`, or null before init. */
    fun cameraStateSnapshot(): FfiCameraSnapshot? =
        queryEngine(null) { it.cameraStateSnapshot() }

    /**
     * Smoothly flies (or snaps when [durationSec] <= 0) to frame the geographic bounding box
     * within the padded viewport, capped at [maxZoom].
     */
    fun fitBounds(
        southLat: Double,
        westLng: Double,
        northLat: Double,
        eastLng: Double,
        padTop: Float = 0f,
        padLeft: Float = 0f,
        padBottom: Float = 0f,
        padRight: Float = 0f,
        maxZoom: Double = 18.0,
        durationSec: Double = 0.6,
    ) {
        val bounds = PendingFitBounds(
            southLat = southLat,
            westLng = westLng,
            northLat = northLat,
            eastLng = eastLng,
            padTop = padTop,
            padLeft = padLeft,
            padBottom = padBottom,
            padRight = padRight,
            maxZoom = maxZoom,
            durationSec = durationSec,
        )
        render.post {
            pendingCamera = null
            val current = engine
            if (current == null) {
                pendingFitBounds = bounds
            } else {
                pendingFitBounds = null
                current.fitBounds(
                    southLat,
                    westLng,
                    northLat,
                    eastLng,
                    padTop,
                    padLeft,
                    padBottom,
                    padRight,
                    maxZoom,
                    durationSec,
                )
            }
        }
        requestFrame()
    }

    /** Projects geographic `(lng, lat)` in degrees to device screen pixels `(x, y)`. */
    fun projectCoordinate(lng: Double, lat: Double): FfiScreenPoint? =
        queryEngine(null) { it.projectCoordinate(lng, lat) }

    /**
     * Projects geographic `(lng, lat)` in degrees at [altitudeMeters] above local ground
     * to device screen pixels `(x, y)`.
     */
    fun projectCoordinateAtAltitude(lng: Double, lat: Double, altitudeMeters: Double): FfiScreenPoint? =
        queryEngine(null) { it.projectCoordinateAtAltitude(lng, lat, altitudeMeters) }

    /** Unprojects device screen pixels `(screenX, screenY)` back to geographic `(lng, lat)` in degrees. */
    fun unprojectPoint(screenX: Float, screenY: Float): FfiGeoPoint2? =
        queryEngine(null) { it.unprojectPoint(screenX, screenY) }

    /** Enables or disables the automatic low-zoom 3D globe presentation. */
    fun setGlobeEnabled(enabled: Boolean) {
        render.post {
            globeEnabledOverride = enabled
            engine?.setGlobeEnabled(enabled)
        }
        requestFrame()
    }

    /**
     * Hot-swaps the active map style, scene colors, and label visibility to one of the
     * 4 built-in Endure presets (`LIGHT`, `DARK`, `ANCIENT_LIGHT`, `ANCIENT_DARK`).
     */
    fun setEndureStylePreset(preset: FfiEndureStylePreset) {
        render.post {
            endureStylePreset = preset
            engine?.setEndureStylePreset(preset)
        }
        requestFrame()
    }

    /** Runs a call on the render thread against the engine, when there is one, and asks for a frame. */
    private fun command(call: (ImmersiveMapEngine) -> Unit) {
        render.post { engine?.let(call) }
        requestFrame()
    }

    // Lifecycle & Surface

    /**
     * Pauses rendering immediately (called from Activity/Fragment/Compose `ON_PAUSE`):
     * stops the Choreographer render loop on the render thread and detaches/drops the
     * `wgpu::Surface` synchronously so ZERO GPU submissions occur while paused.
     */
    fun onPause() {
        isPaused = true
        activeTouchGesture = false
        runSyncOnRenderThread {
            detachSurfaceOnRenderThread()
        }
    }

    /**
     * Resumes rendering (called from Activity/Fragment/Compose `ON_RESUME`):
     * rebuilds the `wgpu::Surface` from the live Android `Surface` if present, resets the
     * 10 s idle pause clock, and requests a fresh frame.
     */
    fun onResume() {
        isPaused = false
        markActivity()
        render.post {
            attachOrMakeEngineOnRenderThread()
            if (surfaceAttached) {
                currentRenderTier = RenderDemandTier.FULL
                scheduleFrameOnRenderThread(0L)
            }
        }
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        val surface = holder.surface
        val (width, height) = holder.surfaceFrame.let { it.width() to it.height() }
        markActivity()
        render.post {
            this.surface = surface
            surfaceWidth = width
            surfaceHeight = height
            if (!isPaused) {
                attachOrMakeEngineOnRenderThread()
                if (surfaceAttached) {
                    currentRenderTier = RenderDemandTier.FULL
                    scheduleFrameOnRenderThread(0L)
                }
            }
        }
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        val surface = holder.surface
        markActivity()
        render.post {
            this.surface = surface
            surfaceWidth = width
            surfaceHeight = height
            if (!isPaused) {
                attachOrMakeEngineOnRenderThread()
                engine?.resize(width, height)
                if (surfaceAttached) {
                    currentRenderTier = RenderDemandTier.FULL
                    scheduleFrameOnRenderThread(0L)
                }
            }
        }
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        // The surface is gone when this returns: immediately stop Choreographer and detach/drop
        // the `wgpu::Surface` synchronously so ZERO GPU submissions occur after this returns.
        runSyncOnRenderThread {
            detachSurfaceOnRenderThread()
            surface = null
        }
    }

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        isPaused = true
        activeTouchGesture = false
        if (listensToNetwork) {
            context.getSystemService(ConnectivityManager::class.java)?.unregisterNetworkCallback(networkCallback)
            listensToNetwork = false
        }
        runSyncOnRenderThread {
            destroyEngine()
            surface = null
        }
        renderThread.quitSafely()
    }

    // The gestures

    private val drag = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(event: MotionEvent): Boolean {
            scrolledSinceDown = false
            return true
        }

        override fun onSingleTapConfirmed(event: MotionEvent): Boolean {
            if (!scrolledSinceDown && !secondFingerSinceDown) {
                onTap?.invoke(event.x, event.y)
            }
            return true
        }

        override fun onLongPress(event: MotionEvent) {
            if (scrolledSinceDown || secondFingerSinceDown) return
            val listener = onLongPress ?: return
            val screenX = event.x
            val screenY = event.y
            render.post {
                val geo = engine?.unprojectPoint(screenX, screenY) ?: return@post
                post { listener(geo.lng, geo.lat, screenX, screenY) }
            }
        }

        /** The second tap's release flies one level in toward it, as on the web, unless the finger dragged. */
        override fun onDoubleTapEvent(event: MotionEvent): Boolean {
            if (event.actionMasked == MotionEvent.ACTION_UP && !scrolledSinceDown) {
                val (x, y) = event.x / density.toDouble() to event.y / density.toDouble()
                val now = engineNowSeconds()
                command { it.doubleTapZoom(x, y, now) }
            }
            return true
        }

        override fun onScroll(first: MotionEvent?, current: MotionEvent, distanceX: Float, distanceY: Float): Boolean {
            scrolledSinceDown = true
            // Two fingers that may be tilting, or are, don't also pan the map.
            if (current.pointerCount >= 2 && tiltPhase != null && tiltPhase != TiltPhase.REJECTED) return true
            // The distances are from the current event back to the last: the finger's move is their negative.
            val (deltaX, deltaY) = -distanceX / density.toDouble() to -distanceY / density.toDouble()
            command { it.pan(deltaX, deltaY) }
            return true
        }
    })

    private val pinch = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            val scale = detector.scaleFactor.toDouble()
            val (focusX, focusY) = detector.focusX / density.toDouble() to detector.focusY / density.toDouble()
            command { it.zoomAbout(scale, focusX, focusY) }
            return true
        }
    })

    /** Whether the finger down now has dragged the map: its release is no tap. */
    private var scrolledSinceDown = false

    /** The drag's velocity, from the first finger down to the last one up. */
    private var velocity: VelocityTracker? = null

    /** Whether a second finger came down since the first: its release is no fling. */
    private var secondFingerSinceDown = false

    /** The angle of the line between the first two pointers, null with fewer than two. */
    private var twoFingerAngle: Double? = null

    /** The fingers' turn so far, until it passes [ROTATION_SLOP] and the map starts turning; null once it has. */
    private var pendingTurn: Double? = 0.0

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        markActivity()
        // A touch takes the camera from its animation, where it is.
        if (event.actionMasked == MotionEvent.ACTION_DOWN) {
            activeTouchGesture = true
            command { it.cancelAnimations() }
            velocity?.recycle()
            velocity = VelocityTracker.obtain()
            secondFingerSinceDown = false
        }
        if (event.actionMasked == MotionEvent.ACTION_POINTER_DOWN) secondFingerSinceDown = true
        velocity?.addMovement(event)
        tilt(event)
        pinch.onTouchEvent(event)
        drag.onTouchEvent(event)
        turn(event)
        if (event.actionMasked == MotionEvent.ACTION_UP || event.actionMasked == MotionEvent.ACTION_CANCEL) {
            activeTouchGesture = false
            endDrag(event.actionMasked == MotionEvent.ACTION_UP)
        }
        return true
    }

    /**
     * The last finger is up. A one-finger drag released while moving hands
     * its velocity to the engine, which keeps the globe turning, as on the
     * web; a cancelled touch, a tap or a gesture that had two fingers just ends.
     */
    private fun endDrag(released: Boolean) {
        val tracker = velocity
        velocity = null
        if (released && scrolledSinceDown && !secondFingerSinceDown && tracker != null) {
            tracker.computeCurrentVelocity(MILLIS_PER_SECOND)
            val (velocityX, velocityY) = tracker.xVelocity / density.toDouble() to tracker.yVelocity / density.toDouble()
            val now = engineNowSeconds()
            command { it.endPanWithVelocity(velocityX, velocityY, now) }
        } else {
            command { it.endPan() }
        }
        tracker?.recycle()
    }

    /**
     * Two fingers turning about each other turn the map with them, once they
     * have turned [ROTATION_SLOP] together, as on the web: a pinch's wobble
     * doesn't turn the map.
     */
    private fun turn(event: MotionEvent) {
        if (event.pointerCount < 2 || event.actionMasked == MotionEvent.ACTION_POINTER_UP) {
            twoFingerAngle = null
            if (event.pointerCount < 2) pendingTurn = 0.0
            return
        }
        val angle = atan2((event.getY(1) - event.getY(0)).toDouble(), (event.getX(1) - event.getX(0)).toDouble())
        twoFingerAngle?.let { previous ->
            var delta = angle - previous
            if (delta > PI) delta -= 2 * PI else if (delta < -PI) delta += 2 * PI
            // On a screen whose y runs down, fingers turning clockwise give a
            // positive delta, and a growing bearing turns the map clockwise on
            // screen (the core's RenderCamera::pose): the map turns with them.
            val pending = pendingTurn
            if (pending == null) {
                if (delta != 0.0) command { it.rotateByGesture(delta) }
            } else if (abs(pending + delta) >= ROTATION_SLOP) {
                pendingTurn = null
                command { it.rotateByGesture(pending + delta) }
            } else {
                pendingTurn = pending + delta
            }
        }
        twoFingerAngle = angle
    }

    /**
     * Where a two-finger drag stands as a tilt: undecided until the fingers
     * have moved together far enough to tell, then tilting, or rejected and
     * left to the pinch and the turn until the fingers lift. Null with other
     * than two fingers down.
     */
    private enum class TiltPhase { UNDECIDED, TILTING, REJECTED }

    private var tiltPhase: TiltPhase? = null

    /** The two fingers' midpoint at the last event, in points. */
    private var tiltLastX = 0.0
    private var tiltLastY = 0.0

    /** The midpoint's movement not yet applied, in points. */
    private var tiltTranslationX = 0.0
    private var tiltTranslationY = 0.0

    /**
     * Two fingers side by side dragged up or down tilt the camera, down
     * tilting further, as on the other ports (the web's
     * `TwoFingerTiltGestureMath`). Fingers stacked closer to vertically than
     * horizontally are a pinch or a turn and never tilt. The drag commits once
     * the fingers have moved [TILT_ACTIVATION_DISTANCE] together: mostly
     * vertically it tilts, with the movement so far, otherwise it never does.
     */
    private fun tilt(event: MotionEvent) {
        if (event.pointerCount != 2 || event.actionMasked == MotionEvent.ACTION_POINTER_UP ||
            event.actionMasked == MotionEvent.ACTION_UP || event.actionMasked == MotionEvent.ACTION_CANCEL
        ) {
            tiltPhase = null
            return
        }
        val points = density.toDouble()
        val x = (event.getX(0) + event.getX(1)) / 2 / points
        val y = (event.getY(0) + event.getY(1)) / 2 / points
        val phase = tiltPhase
        if (phase == null) {
            val sideBySide = abs(event.getY(1) - event.getY(0)) <= abs(event.getX(1) - event.getX(0))
            tiltPhase = if (sideBySide) TiltPhase.UNDECIDED else TiltPhase.REJECTED
            tiltLastX = x
            tiltLastY = y
            tiltTranslationX = 0.0
            tiltTranslationY = 0.0
            return
        }
        tiltTranslationX += x - tiltLastX
        tiltTranslationY += y - tiltLastY
        tiltLastX = x
        tiltLastY = y
        when (phase) {
            TiltPhase.UNDECIDED -> {
                if (abs(tiltTranslationX) + abs(tiltTranslationY) >= TILT_ACTIVATION_DISTANCE) {
                    if (abs(tiltTranslationY) > abs(tiltTranslationX)) {
                        tiltPhase = TiltPhase.TILTING
                        applyTilt()
                    } else {
                        tiltPhase = TiltPhase.REJECTED
                    }
                }
            }
            TiltPhase.TILTING -> applyTilt()
            TiltPhase.REJECTED -> Unit
        }
    }

    private fun applyTilt() {
        val translationY = tiltTranslationY
        tiltTranslationX = 0.0
        tiltTranslationY = 0.0
        if (translationY != 0.0) command { it.tiltByDrag(translationY) }
    }

    private companion object {
        /** How far the fingers move together before a two-finger drag is or isn't a tilt, in points. */
        const val TILT_ACTIVATION_DISTANCE = 8.0

        /** How far two fingers turn together before the map turns with them, radians. */
        const val ROTATION_SLOP = 0.06

        const val NANOS_PER_SECOND = 1.0e9

        /** `VelocityTracker.computeCurrentVelocity`'s unit: per second. */
        private const val MILLIS_PER_SECOND = 1000

        /** How long after a frame the next one comes while tiles are on their way. */
        const val LOADING_FRAME_DELAY_MILLIS = 50L

        /** Idle ambient effects interval (20 fps = 50 ms) while idle < [IDLE_PAUSE_AFTER_NANOS]. */
        const val IDLE_AMBIENT_INTERVAL_MILLIS = 50L

        /** Idle duration after which ambient rendering pauses completely to 0 fps (10 s). */
        const val IDLE_PAUSE_AFTER_NANOS = 10_000_000_000L

        /** Default procedural building tile GPU budget (128 MiB). */
        const val DEFAULT_PROCEDURAL_BUILDING_BUDGET_BYTES = 128L * 1024L * 1024L

        /** The reason the map is not drawn, in its place: grey words on near black. */
        const val ERROR_BACKGROUND_COLOR = 0xFF101010.toInt()
        const val ERROR_TEXT_COLOR = 0xFFB0B0B0.toInt()
        const val ERROR_TEXT_SIZE_POINTS = 14f
    }
}

/**
 * Reads the header module count of an `.immkit` v1 binary pack when queuing a load before
 * the native engine is created (full validation still runs in Rust on `makeEngine`).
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
