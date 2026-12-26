// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.ComponentCallbacks2
import android.content.res.Configuration
import kotlin.coroutines.resume
import kotlinx.coroutines.suspendCancellableCoroutine
import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.SurfaceTexture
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
import android.view.TextureView
import android.view.VelocityTracker
import android.widget.FrameLayout
import io.github.artembobkin.immersivemap.engine.DebugPanel
import io.github.artembobkin.immersivemap.engine.AttributionBadge
import io.github.artembobkin.immersivemap.engine.FlightAltitudeStyle
import io.github.artembobkin.immersivemap.engine.FlightRouteStyle
import io.github.artembobkin.immersivemap.engine.ImmersiveMapEngine
import io.github.artembobkin.immersivemap.engine.CameraSnapshot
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
import io.github.artembobkin.immersivemap.engine.MapEngineException
import io.github.artembobkin.immersivemap.engine.PathFollowBearing
import io.github.artembobkin.immersivemap.engine.PathFollowOptions
import io.github.artembobkin.immersivemap.engine.TileGridSelection
import io.github.artembobkin.immersivemap.engine.parseImmkitV2DirectoryJson
import io.github.artembobkin.immersivemap.engine.parseImmkitV2HeaderJson
import io.github.artembobkin.immersivemap.engine.styleFileSpaceIsTransparent
import java.io.IOException
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds

/**
 * The map as a view. It owns a `Surface` the system composes on its own
 * (a [SurfaceView], no copy through the view hierarchy), a render thread
 * that is the only one to call the engine, and the gestures.
 *
 * Rendering is on demand: nothing is drawn until something asks for a
 * frame (a gesture, a camera command, the surface changing), and then one
 * frame is drawn at the display's next vsync. A change that should show
 * must call [requestFrame].
 *
 * Every setting of the map is a style file's, with what the app's code
 * sets over it ([settings]): the view holds no value of its own, and with no file, or one that cannot be read, it
 * shows why in the map's place.
 */
class ImmersiveMapView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    FrameLayout(context, attrs), SurfaceHolder.Callback, TextureView.SurfaceTextureListener {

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

    /** Called on the main thread when the user touches, drags, or pinches the map. */
    var onUserInteraction: (() -> Unit)? = null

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
     * Called on the main thread on a confirmed single tap with view pixel
     * coordinates `(screenX, screenY)`.
     */
    var onTap: ((screenX: Float, screenY: Float) -> Unit)? = null

    /**
     * Called on the main thread on a long press with the unprojected geographic
     * coordinate `(lng, lat)` in degrees and view pixel coordinates `(screenX, screenY)`.
     */
    var onLongPress: ((lng: Double, lat: Double, screenX: Float, screenY: Float) -> Unit)? = null

    /** Called on the main thread after a frame, with the number of tiles it drew. */
    var onFrame: ((tiles: Int) -> Unit)? = null

    /**
     * Called on the main thread once for every frame the map draws, after
     * the frame's commands were handed to the GPU. Frames are drawn on
     * demand, so a still map calls nothing.
     */
    @Volatile
    var onFrameRendered: ((ImmersiveMapRenderedFrame) -> Unit)? = null

    /**
     * The places the app keeps composables over, latitudes and longitudes
     * one after the other, and null for none. Main thread.
     */
    internal var annotations: List<Double>? = null
        set(value) {
            if (field === value) return
            field = value
            render.post {
                shownAnnotations = value
                reportedAnnotations = null
                engine?.setAnnotations(value.orEmpty())
            }
            requestFrame()
        }

    /**
     * Exports camera tours of this map to a video file, with the map's
     * settings, pins and annotations as they are when an export starts
     * ([ImmersiveMapTourVideoRecorder]). Main thread.
     */
    var tourVideoRecorder: ImmersiveMapTourVideoRecorder? = null
        set(value) {
            if (field === value) return
            field?.detach(this)
            field = value
            value?.attach(this)
        }

    /** The annotations over the map as the screen drew them, for a video to carry. Main thread. */
    internal var annotationPictures: (suspend () -> AnnotationPictures?)? = null

    /** Where the camera stands now, null with no engine yet. */
    internal suspend fun currentCameraPosition(): ImmersiveMapCameraPosition? = suspendCancellableCoroutine { continuation ->
        val asked = render.isRunning && render.post {
            val at = engine?.cameraPosition()
            continuation.resume(at?.let { ImmersiveMapCameraPosition(it[0], it[1], it[2], it[3].toFloat(), it[4].toFloat()) })
        }
        // A view that was let go of has no thread to ask.
        if (!asked) continuation.resume(null)
    }

    /** Called on the main thread with the annotations' places in a frame that moved them. */
    internal var onAnnotationPoints: ((AnnotationPoints) -> Unit)? = null

    /** The annotations the engine has, and their places as last reported. Render thread only. */
    private var shownAnnotations: List<Double>? = null
    private var reportedAnnotations: ByteArray? = null

    /** Tells the annotations where a frame put them, when it moved one. Render thread. */
    private fun reportAnnotations(engine: ImmersiveMapEngine) {
        val places = shownAnnotations?.takeIf { it.isNotEmpty() } ?: return
        val bytes = engine.annotationPoints()
        if (bytes.contentEquals(reportedAnnotations)) return
        reportedAnnotations = bytes
        val points = FloatArray(bytes.size / Float.SIZE_BYTES)
        ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer().get(points)
        val frame = AnnotationPoints(places, points)
        main.post { onAnnotationPoints?.invoke(frame) }
    }

    /** Frames drawn since the view was made. Render thread only. */
    private var frameIndex = 0L

    /** Called on the main thread with whether the settings hide the controls drawn over the map (`controls.isHidden`). */
    internal var onControlsHidden: ((Boolean) -> Unit)? = null

    /**
     * Called on the main thread when the credits of the map's data change,
     * with the ones to show now, in order: the line along the map's edge.
     * A credit comes and goes with the zoom.
     */
    var onCredits: ((credits: List<String>) -> Unit)? = null

    /** Called on the main thread with the badge the credits are drawn in, as the style file states it, when the settings are taken. */
    internal var onAttribution: ((badge: AttributionBadge) -> Unit)? = null

    /**
     * Called on the main thread when the map cannot be drawn, with why (no
     * style file, or one that cannot be read), and with null once it can.
     * The view shows the reason in the map's place on its own.
     */
    var onError: ((reason: String?) -> Unit)? = null

    /**
     * The settings the map is drawn by: a style file
     * ([ImmersiveMapStyleFile.day], [ImmersiveMapStyleFile.night] or a file
     * of the app's own) and what the app's code sets over it. Other
     * settings are taken with the map kept on screen while its tiles are
     * made again, but for what an engine reads as it is made (the glyphs,
     * the smooth edges, where the tiles come from), which makes a new one
     * where the camera is. Main thread.
     */
    var settings: ImmersiveMapSettings? = null
        set(value) {
            if (field == value) return
            field = value
            render.post { takeSettings(value) }
            requestFrame()
        }

    /** The style file the map is drawn by, with nothing set over it: [settings] of the file alone. Main thread. */
    var styleFile: ImmersiveMapStyleFile?
        get() = settings?.styleFile
        set(value) {
            settings = value?.let(::ImmersiveMapSettings)
        }

    /**
     * The pins the map shows, none with null: the app changes them through
     * the controller. Main thread.
     */
    var pins: ImmersiveMapPinsController? = null
        set(value) {
            if (field === value) return
            field?.removeListener(pinsChanged)
            field = value
            if (isAttachedToWindow) value?.addListener(pinsChanged)
            render.post {
                shownPins = value
                givePins(newController = true)
            }
            requestFrame()
        }

    /**
     * The 3D models the map shows, none with null: the app changes them
     * through the controller. Main thread.
     */
    var sceneModels: ImmersiveMapSceneModelsController? = null
        set(value) {
            if (field === value) return
            field?.let { old ->
                old.detach(modelsChanged)
                // The flights of its models are not seen to their ends.
                render.post { old.flightsLost() }
            }
            field = value
            if (isAttachedToWindow) value?.attach(modelsChanged)
            main.post { selectionHandler.featureChanged() }
            render.post {
                shownModels = value
                giveModels()
            }
            requestFrame()
        }

    /**
     * The grid of tiles the app's user picks tiles on, shown while a
     * controller is here and gone with null: the app reads and changes the
     * selected tiles through the controller. Main thread.
     */
    @Volatile
    var tileGrid: ImmersiveMapTileGridController? = null
        set(value) {
            if (field === value) return
            field?.detach(gridListener)
            field = value
            value?.attach(gridListener)
            render.post {
                shownGrid = value
                giveGrid()
            }
            requestFrame()
        }

    /** What moves the camera from the app's code, and hears where it stands. Main thread. */
    var cameraController: ImmersiveMapCameraController? = null
        set(value) {
            if (field === value) return
            field?.detach(this)
            field = value
            value?.attach(this)
            render.post { reportedCamera = null }
            requestFrame()
        }

    /** Called on the main thread for a tap on a pin. */
    var onPinTap: ((ImmersiveMapPinTapEvent) -> Unit)? = null

    /** The pins as a feature a tap picks from and the selection marks. */
    private val pinSelection = object : SelectableMapFeature {
        override fun owns(kind: ImmersiveMapSelection.Kind) = kind == ImmersiveMapSelection.Kind.pin

        override fun contains(selection: ImmersiveMapSelection) = pins?.pin(selection.objectId) != null

        override fun setSelected(isSelected: Boolean, selection: ImmersiveMapSelection) {
            pins?.update(selection.objectId, isSelected = isSelected)
        }

        override fun deliverTap(selection: ImmersiveMapSelection, coordinate: GeoCoordinate?, x: Float, y: Float): Boolean {
            val listener = onPinTap ?: return false
            val pin = pins?.pin(selection.objectId) ?: return false
            listener(ImmersiveMapPinTapEvent(pin, x, y))
            return true
        }
    }

    /**
     * The layers of the app's own data the map draws, none with null: the
     * app registers its data and sets the layers through the controller.
     * Main thread.
     */
    var layers: ImmersiveMapLayersController? = null
        set(value) {
            if (field === value) return
            field?.removeListener(layersListener)
            field = value
            if (isAttachedToWindow) value?.addListener(layersListener)
            render.post {
                shownLayers = value
                giveLayers()
            }
            // The layer of a selected shape may be gone.
            selectionHandler.featureChanged()
            requestFrame()
        }

    /**
     * Called on the main thread for a tap on a shape of a layer of the
     * app's data. While it is set, or the map has a [selection], the
     * shapes of the drawn layers are kept in memory for the taps to be
     * tested against.
     */
    var onLayerTap: ((ImmersiveMapLayerTapEvent) -> Unit)? = null
        set(value) {
            field = value
            wantLayerPicks()
        }

    /**
     * The layers' shapes as a feature a tap picks from. A selection stands
     * while the map holds the shape's layer, and a shape carries no
     * selected appearance.
     */
    private val layerSelection = object : SelectableMapFeature {
        override fun owns(kind: ImmersiveMapSelection.Kind) = kind.layerId != null

        override fun contains(selection: ImmersiveMapSelection) = selection.kind.layerId?.let { layers?.layer(it) } != null

        override fun setSelected(isSelected: Boolean, selection: ImmersiveMapSelection) = Unit

        override fun deliverTap(selection: ImmersiveMapSelection, coordinate: GeoCoordinate?, x: Float, y: Float): Boolean {
            val listener = onLayerTap ?: return false
            val layer = selection.kind.layerId?.let { layers?.layer(it) } ?: return false
            listener(ImmersiveMapLayerTapEvent(layer, selection.objectId, coordinate ?: return false, x, y))
            return true
        }
    }

    /**
     * Called on the main thread for a tap on a 3D model. The model is
     * found as the frame on screen drew it, so the tap follows it on the
     * flat map, on the globe and along its flights, and a model behind the
     * globe's horizon is not found. Of models one over another the nearest
     * to the camera takes the tap, and a pin over a model takes it first.
     * A model too small to aim at is found within 44 dp.
     */
    var onSceneModelTap: ((ImmersiveMapSceneModelTapEvent) -> Unit)? = null

    /**
     * Called on the main thread when the country around the point the
     * camera looks at changes between mountains and a plain, or in how
     * mountainous it reads ([ImmersiveMapTerrainSurroundings]): with the
     * first frame, then with every change, and with null when the map
     * leaves the terrain (the relief disabled, collapsed by the zoom, or the
     * globe on screen). For the effects an app turns on in the mountains,
     * a mountain air for one. The reading is tuned with
     * [ImmersiveMapSettings.terrainSurroundings]. A listener set anew hears
     * the reading of the moment with the next frame. Main thread.
     */
    @Volatile
    var onTerrainSurroundingsChange: ((ImmersiveMapTerrainSurroundings?) -> Unit)? = null
        set(value) {
            val hearsAnew = field == null && value != null
            field = value
            if (hearsAnew) {
                render.post { engine?.forgetReportedTerrainSurroundings() }
                requestFrame()
            }
        }

    /** The 3D models as a feature a tap picks from and the selection holds. A selected model looks as it did. */
    private val modelSelection = object : SelectableMapFeature {
        override fun owns(kind: ImmersiveMapSelection.Kind) = kind == ImmersiveMapSelection.Kind.sceneModel

        override fun contains(selection: ImmersiveMapSelection) = sceneModels?.model(selection.objectId) != null

        override fun setSelected(isSelected: Boolean, selection: ImmersiveMapSelection) = Unit

        // The coordinate is where the frame drew the model the tap found.
        override fun deliverTap(selection: ImmersiveMapSelection, coordinate: GeoCoordinate?, x: Float, y: Float): Boolean {
            val listener = onSceneModelTap ?: return false
            val model = sceneModels?.model(selection.objectId) ?: return false
            listener(ImmersiveMapSceneModelTapEvent(model, coordinate ?: model.coordinate, x, y))
            return true
        }
    }
    private val selectionHandler = SelectionHandler(listOf(pinSelection, modelSelection, layerSelection))

    /**
     * What the map has selected: a tap on a pin, a 3D model or a shape of
     * a layer selects it, one on the bare map lets go of it, and the app
     * selects and clears from code. Main thread.
     */
    var selection: ImmersiveMapSelectionController?
        get() = selectionHandler.controller
        set(value) {
            selectionHandler.controller = value
            wantLayerPicks()
        }

    /**
     * The coordinate under a point of the view, pixels from its top left,
     * by the frame last drawn, on the globe, the plane and the unroll
     * alike. Null where the point is not on the map (off the globe's disc,
     * above a tilted map's horizon), and before the first frame. It waits
     * for a frame being drawn.
     */
    fun coordinateAt(x: Float, y: Float): GeoCoordinate? =
        ask { it.coordinateAt(x / density.toDouble(), y / density.toDouble()) }?.let { GeoCoordinate(it[0], it[1]) }

    /**
     * The point of the view a coordinate is drawn at, pixels from its top
     * left, by the frame last drawn. Null where the map does not show it:
     * the far side of the globe, behind the camera. A point outside the
     * view is still a point.
     */
    fun pointFor(coordinate: GeoCoordinate): PointF? =
        ask { it.pointFor(coordinate.latitude, coordinate.longitude) }?.let { PointF((it[0] * density).toFloat(), (it[1] * density).toFloat()) }

    /** An answer of the engine's, from any thread: null with no engine, and from one destroyed meanwhile. */
    private fun <T> ask(question: (ImmersiveMapEngine) -> T?): T? = try {
        engine?.let(question)
    } catch (gone: IllegalStateException) {
        null
    }

    private val render = RenderQueue()

    /** Whether the view is in a window. Set on the main thread, read where the render thread is stopped. */
    @Volatile
    private var inWindow = false

    /**
     * Whether the engine has no window and waits for one: the surface
     * left, and the settings keep a map's engine for a while
     * (`viewReuse`), with its pipelines, its atlases and the tiles in
     * memory, so a map that comes back is drawn warm. Render thread only.
     */
    private var parked = false

    /** How long an engine is kept with no window, zero for not at all, as the style file the engine draws by says. */
    @Volatile
    internal var parkedTimeToLiveMillis = 0L
        private set

    /** The time is up: the engine that waited for a window is let go of, and with no window to come the thread with it. */
    private val parkExpired = Runnable {
        if (parked) destroyEngine()
        render.stopIf { !inWindow }
    }

    /**
     * Tells the view's listeners anew what they hear once: the badge, the
     * credits, the hidden controls, where the camera and the annotations
     * stand. A view taken over by another screen has other listeners.
     */
    internal fun reportAnew() {
        render.post {
            engine?.let(::readSettings)
            reportedCamera = null
            reportedAnnotations = null
        }
        requestFrame()
    }

    /**
     * The view will not be shown again, its activity is going away: its
     * engine is not kept when the surface leaves, and one kept already is
     * let go of now. Any thread.
     */
    internal fun retire() {
        render.post {
            retired = true
            if (parked) {
                render.removeCallbacks(parkExpired)
                parkExpired.run()
            }
        }
    }

    /** Whether the view was retired. Render thread only. */
    private var retired = false

    /** Lets go of an engine kept with no window, now: the system is short of memory. Any thread. */
    internal fun releaseParkedEngine() {
        render.post {
            if (!parked) return@post
            render.removeCallbacks(parkExpired)
            parkExpired.run()
        }
    }

    /**
     * The main thread, for what the render thread has to say there. The
     * view's own `post` is not for another thread while the view is not
     * attached to a window, and the first settings are read before it is.
     */
    private val main = Handler(Looper.getMainLooper())

    /** The engine, null with no surface. Written on the render thread, which alone commands it: other threads only ask ([ask]). */
    @Volatile
    private var engine: ImmersiveMapEngine? = null
    private var frameRequested = false

    /** Whether the frame asked for is a delayed one (tiles loading), which a request for the next vsync replaces. */
    private var frameDelayed = false
    private val density = resources.displayMetrics.density

    /** True while paused via [onPause]; prevents any Choreographer scheduling or GPU submissions. */
    @Volatile
    private var isPaused = false

    /** True while a live Vulkan window surface is attached to [engine]. Render thread writes, any thread reads. */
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
     * is created so `onBeforeFrame`, `advanceAnimations`, `doubleTapZoom`, `fly`,
     * `flyTo`, `fitBounds`, and Rust `MapEngine::started.elapsed()` share one clock.
     */
    @Volatile
    private var engineStartNanos: Long = System.nanoTime()

    /** Last seen ground relief revision. Render thread only. */
    private var lastReliefRevision: ULong = 0UL

    private fun engineNowSeconds(nowNanos: Long = System.nanoTime()): Double =
        (nowNanos - engineStartNanos).coerceAtLeast(0L) / NANOS_PER_SECOND

    private fun markActivity(nowNanos: Long = System.nanoTime()) {
        lastActivityNanos = nowNanos
    }

    private data class TileSourceConfig(val template: String, val maxZoom: UByte)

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

    /** Runtime Endure overrides preserved across engine recreations. Render thread only. */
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

    /** Heavy geometry uploads queued while engine == null. Render thread only. */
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

    /** The camera to start at, kept until there is an engine to give it to. */
    private var pendingCamera: DoubleArray? = null

    /** The padding the app's code gave the camera before there was an engine to take it. Render thread only. */
    private var pendingPadding: ImmersiveMapCameraPadding? = null

    /** The settings every engine the view makes draws by. Render thread only. */
    private var style: ImmersiveMapSettings? = null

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

    /** Why the map is not drawn, shown in its place, null while it is. Main thread only. */
    private var error: String? = null
    private val errorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ERROR_TEXT_COLOR
        textAlign = Paint.Align.CENTER
        textSize = ERROR_TEXT_SIZE_POINTS * resources.displayMetrics.density
    }

    /** What the flight, or the travel along a path, the app asked for is to tell when it ends, null with neither. Render thread only. */
    private var flightCompletion: ((Boolean) -> Unit)? = null

    /** The camera as the controller last heard it. Render thread only. */
    private var reportedCamera: CameraSnapshot? = null

    /** Ends the app's flight as landed or not, and tells it. Render thread. */
    private fun endFlight(landed: Boolean) {
        val completion = flightCompletion ?: return
        flightCompletion = null
        main.post { completion(landed) }
    }

    /** Called on the main thread with the debug panel to draw, null with none, when the settings are taken. */
    internal var onDebugPanel: ((DebugPanel?) -> Unit)? = null

    /** Called on the main thread with what the debug panel shows, a few times a second while it is on. */
    internal var onDebugFrame: ((DebugFrame) -> Unit)? = null

    /** Whether the debug panel is on. Render thread only. */
    private var reportsDebug = false
    private var debugReportedNanos = 0L
    private var debugFrames = 0

    /** Tells the debug panel of the frames since it was last told, at most [DEBUG_REPORTS_PER_SECOND] times a second. Render thread. */
    private fun reportDebug(engine: ImmersiveMapEngine, woke: Long, frameTimeNanos: Long) {
        debugFrames += 1
        val since = frameTimeNanos - debugReportedNanos
        if (since < NANOS_PER_SECOND / DEBUG_REPORTS_PER_SECOND) return
        val report = engine.debugReport() ?: return
        // After a rest the rate is of no use: one frame in a long while.
        val rate = if (since < NANOS_PER_SECOND * 2) debugFrames * NANOS_PER_SECOND / since else 0.0
        val frame = DebugFrame(report, (System.nanoTime() - woke) / 1.0e6, rate)
        debugReportedNanos = frameTimeNanos
        debugFrames = 0
        main.post { onDebugFrame?.invoke(frame) }
    }

    /** Tells the controller where the camera stands when a frame moved it. Render thread. */
    private fun reportCamera(engine: ImmersiveMapEngine) {
        val controller = cameraController ?: return
        val now = engine.cameraSnapshot()
        if (now == reportedCamera) return
        reportedCamera = now
        val at = now.position
        // The engine's points are the view's dp.
        val snapshot = ImmersiveMapCameraSnapshot(
            ImmersiveMapCameraPosition(at[0], at[1], at[2], at[3].toFloat(), at[4].toFloat()),
            now.maximumAbsoluteBearing.toFloat(), now.minimumPitch.toFloat(), now.maximumPitch.toFloat(),
            now.isSpherical, now.planningZoom, now.metersPerPoint, now.globeRadiusScale,
            ImmersiveMapCameraPadding(now.padding[0], now.padding[1], now.padding[2], now.padding[3]),
        )
        main.post { controller.moved(snapshot) }
    }

    /** Tells the app of a change in the country around the camera, while it listens. Render thread. */
    private fun reportTerrainSurroundings(engine: ImmersiveMapEngine) {
        val listener = onTerrainSurroundingsChange ?: return
        val change = engine.takeTerrainSurroundingsChange() ?: return
        val surroundings = change.surroundings?.let(::ImmersiveMapTerrainSurroundings)
        main.post { listener(surroundings) }
    }

    /** Puts the camera at a position at once: a flight ends unlanded. */
    internal fun jump(position: ImmersiveMapCameraPosition, padding: ImmersiveMapCameraPadding? = null) {
        if (padding != null) {
            render.post {
                val engine = engine
                if (engine == null) pendingPadding = padding else engine.setCameraPadding(padding.top, padding.left, padding.bottom, padding.right)
            }
        }
        setCameraPosition(position.latitudeDegrees, position.longitudeDegrees, position.zoom, position.bearing.toDouble(), position.pitch.toDouble())
    }

    /** Flies the camera to a position, and its padding to another with it. With no engine yet the map starts there. */
    internal fun fly(position: ImmersiveMapCameraPosition, padding: ImmersiveMapCameraPadding?, options: ImmersiveMapCameraFlightOptions, completion: ((Boolean) -> Unit)?) {
        val now = engineNowSeconds()
        render.post {
            endFlight(landed = false)
            val engine = engine
            val seconds = options.duration.inWholeMilliseconds / 1000.0
            val flies = engine?.flyTo(
                position.latitudeDegrees, position.longitudeDegrees, position.zoom, position.bearing.toDouble(), position.pitch.toDouble(),
                options.duration.inWholeMilliseconds / 1000.0,
                when (options.routeStyle) {
                    ImmersiveMapCameraFlightRouteStyle.AUTOMATIC -> FlightRouteStyle.AUTOMATIC
                    ImmersiveMapCameraFlightRouteStyle.MERCATOR_SHORTEST_PATH -> FlightRouteStyle.MERCATOR_SHORTEST_PATH
                    ImmersiveMapCameraFlightRouteStyle.GREAT_CIRCLE -> FlightRouteStyle.GREAT_CIRCLE
                },
                when (options.altitudeStyle) {
                    ImmersiveMapCameraFlightAltitudeStyle.DIRECT -> FlightAltitudeStyle.DIRECT
                    ImmersiveMapCameraFlightAltitudeStyle.OVERVIEW_FIRST -> FlightAltitudeStyle.OVERVIEW_FIRST
                },
                now,
            )
            // After the flight, which stops what flew before it. A flight to where the camera is, with another padding, moves the picture alone.
            val pads = padding != null && engine?.flyCameraPadding(padding.top, padding.left, padding.bottom, padding.right, seconds, now) == true
            if (engine == null && padding != null) pendingPadding = padding
            flightCompletion = completion
            if (engine == null) pendingCamera = doubleArrayOf(position.latitudeDegrees, position.longitudeDegrees, position.zoom, position.bearing.toDouble(), position.pitch.toDouble())
            // The camera is there already, or will start there.
            if (flies != true && !pads) endFlight(landed = true)
        }
        requestFrame()
    }

    /** Travels the camera along a path. With no map on screen yet there is no camera to travel, and the travel ends at once, not run. */
    internal fun follow(path: ImmersiveMapGeoPath, duration: Duration, curve: ImmersiveMapPathAnimationCurve, options: ImmersiveMapCameraFollowOptions, completion: ((Boolean) -> Unit)?) {
        val now = engineNowSeconds()
        val waypoints = path.waypoints.flatMap { listOf(it.latitude, it.longitude) }
        val bearing = when (val bearing = options.bearing) {
            ImmersiveMapCameraFollowOptions.Bearing.Course -> PathFollowBearing.Course
            ImmersiveMapCameraFollowOptions.Bearing.Unchanged -> PathFollowBearing.Unchanged
            is ImmersiveMapCameraFollowOptions.Bearing.Fixed -> PathFollowBearing.Fixed(bearing.radians.toDouble())
        }
        val how = PathFollowOptions(options.zoom, options.pitch?.toDouble(), bearing, options.smoothingHalfLife, curve == ImmersiveMapPathAnimationCurve.EASE_OUT)
        val seconds = duration.inWholeMilliseconds / MILLIS_PER_SECOND.toDouble()
        render.post {
            // The travel before it, or the flight, ends unlanded as this one takes the camera.
            endFlight(landed = false)
            val follows = engine?.followPath(waypoints, seconds, how, now)
            flightCompletion = completion
            // A path that goes nowhere, and no camera, end it at once unrun. One of no duration has run already.
            if (follows != true) endFlight(landed = false)
        }
        requestFrame()
    }

    /** Steers the camera's bearing and pitch towards a target: a flight ends unlanded. */
    internal fun setCameraAngleTarget(bearing: Float, pitch: Float) {
        val now = engineNowSeconds()
        render.post {
            endFlight(landed = false)
            engine?.setAngleTarget(bearing.toDouble(), pitch.toDouble(), now)
        }
        requestFrame()
    }

    /** Ends the app's flight where the camera is. */
    internal fun cancelFlight() {
        render.post {
            if (flightCompletion == null) return@post
            engine?.cancelAnimations()
            endFlight(landed = false)
        }
    }

    /** The controller whose pins the engine has. Render thread only. */
    private var shownPins: ImmersiveMapPinsController? = null

    /** Whether the pins changed since the engine took them: many changes in a row are taken once. */
    private val pinsAwaited = AtomicBoolean(false)

    /** The controller's pins changed, on any thread. */
    private val pinsChanged: () -> Unit = {
        // The selected pin may be gone.
        main.post { selectionHandler.featureChanged() }
        if (pinsAwaited.compareAndSet(false, true)) {
            render.post {
                pinsAwaited.set(false)
                givePins(newController = false)
            }
            requestFrame()
        }
    }

    /** Gives the engine the pins as they are now, and what draws their pictures when it has not met the controller. Render thread. */
    private fun givePins(newController: Boolean) {
        val engine = engine ?: return
        val controller = shownPins
        if (controller != null && newController) engine.setPinImages(controller.pictures)
        engine.setPins(controller?.snapshot().orEmpty())
    }

    /** The controller whose layers the engine draws. Render thread only. */
    private var shownLayers: ImmersiveMapLayersController? = null

    /** The sources the engine has, each by the registration it was given with. A new engine has none. Render thread only. */
    private val givenSources = HashMap<String, Long>()

    /** Whether the layers or the sources changed since the engine took them: many changes in a row are taken once. */
    private val layersAwaited = AtomicBoolean(false)

    /** Whether a tap is tested against the layers' shapes: the app listens to them, or the map has a selection. */
    @Volatile
    private var layerPicksWanted = false

    /** The controller's layers and sources changed, on any thread. */
    private val layersListener = object : ImmersiveMapLayersController.Listener {
        override fun layersChanged() {
            // The layer of a selected shape may be gone.
            main.post { selectionHandler.featureChanged() }
            sourcesChanged()
        }

        override fun sourcesChanged() {
            if (layersAwaited.compareAndSet(false, true)) {
                render.post {
                    layersAwaited.set(false)
                    giveLayers()
                }
                requestFrame()
            }
        }
    }

    /** Says whether the taps are tested against the layers' shapes, when that changed. Main thread. */
    private fun wantLayerPicks() {
        val wanted = onLayerTap != null || selection != null
        if (wanted == layerPicksWanted) return
        layerPicksWanted = wanted
        render.post { if (shownLayers != null) engine?.setLayerPicksWanted(wanted) }
        requestFrame()
    }

    /** Gives the engine the sources that are new to it and the layers as they are now. Render thread. */
    private fun giveLayers() {
        val engine = engine ?: return
        val controller = shownLayers
        val registrations = controller?.registrations().orEmpty()
        // A map that never had a layer makes nothing of them in the engine.
        if (controller == null && givenSources.isEmpty()) return
        controller?.let { engine.setLayerLimits(it.inputLimitBytes.coerceAtLeast(0L).toULong(), it.cacheLimitBytes.coerceAtLeast(0L).toULong()) }
        givenSources.keys.filter { it !in registrations }.forEach { name ->
            engine.unregisterLayerSource(name)
            givenSources -= name
        }
        for ((name, registration) in registrations) {
            if (givenSources[name] == registration.serial) continue
            registration.giveTo(engine, name)
            givenSources[name] = registration.serial
        }
        engine.setLayers(controller?.engineLayers().orEmpty())
        engine.setLayerPicksWanted(controller != null && layerPicksWanted)
    }

    /** Tells the controller which sources cannot be drawn, when that changed, and the app of the new ones. Render thread, after a frame. */
    private fun reportLayerFailures(engine: ImmersiveMapEngine) {
        val controller = shownLayers ?: return
        val failures = engine.takeLayerSourceFailures() ?: return
        controller.failuresChanged(failures.current.associate { it.source to ImmersiveMapLayerSourceError.of(it) })
        if (failures.reported.isEmpty()) return
        main.post {
            for (failure in failures.reported) controller.onSourceFailed?.invoke(failure.source, ImmersiveMapLayerSourceError.of(failure))
        }
    }

    /** An app short of memory: the engine lets go of the layers it does not draw, which come back when they are drawn again. */
    private val memoryCallbacks = object : ComponentCallbacks2 {
        override fun onConfigurationChanged(newConfig: Configuration) = Unit

        @Deprecated("The system calls it on the devices that still do.")
        override fun onLowMemory() {
            render.post { engine?.releaseUndrawnLayers() }
        }

        override fun onTrimMemory(level: Int) {
            if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) render.post { engine?.releaseUndrawnLayers() }
        }
    }

    /** The controller whose models the engine has. Render thread only. */
    private var shownModels: ImmersiveMapSceneModelsController? = null

    /** Whether the models changed since the engine took them: many changes in a row are taken once. */
    private val modelsAwaited = AtomicBoolean(false)

    /** The controller's models changed, on any thread. */
    private val modelsChanged: () -> Unit = {
        // The selected model may be gone.
        main.post { selectionHandler.featureChanged() }
        if (modelsAwaited.compareAndSet(false, true)) {
            render.post {
                modelsAwaited.set(false)
                giveModels()
            }
            requestFrame()
        }
    }

    /** What reads the models' files for the engine, made with the first model. */
    private val modelFiles by lazy { SceneModelFiles(context) }

    /** Whether the engine has [modelFiles]. Render thread only. */
    private var gaveModelFiles = false

    /** Gives the engine the models as they are now, with what was asked of them since. Render thread. */
    private fun giveModels() {
        val engine = engine ?: return
        val controller = shownModels
        if (controller == null) {
            engine.setSceneModels(emptyList(), emptyList(), emptyList(), emptyList())
            return
        }
        if (!gaveModelFiles) {
            engine.setModelFiles(modelFiles)
            gaveModelFiles = true
        }
        val snapshot = controller.snapshot()
        engine.setSceneModels(snapshot.models, snapshot.turns, snapshot.flights, snapshot.cancelled)
    }

    /** The controller whose grid the engine shows. Render thread only. */
    private var shownGrid: ImmersiveMapTileGridController? = null

    /** Whether the grid's texts are the app's: only then is the engine asked, after a frame, which tiles want one. Render thread only. */
    private var gridAsksLabels = false

    /** Whether the selected tiles changed since the engine took them: many changes in a row are taken once. */
    private val gridAwaited = AtomicBoolean(false)

    /** How a tap picks a tile, as the style file the engine draws by states it (`tileGrid`), null with no engine yet. */
    @Volatile
    private var gridRules: TileGridSelection? = null

    /** The controller's tiles and texts changed, on any thread. */
    private val gridListener = object : ImmersiveMapTileGridController.Listener {
        override fun selectionChanged() {
            if (gridAwaited.compareAndSet(false, true)) {
                render.post {
                    gridAwaited.set(false)
                    shownGrid?.let { engine?.setTileGridSelection(it.selectionNumbers()) }
                }
                requestFrame()
            }
        }

        override fun labelsChanged() {
            render.post { giveGridLabels() }
            requestFrame()
        }
    }

    /** Shows the engine the grid as it is now, or takes the grid away from it. Render thread. */
    private fun giveGrid() {
        val engine = engine ?: return
        val grid = shownGrid
        engine.setTileGridEnabled(grid != null)
        if (grid == null) {
            gridAsksLabels = false
            return
        }
        engine.setTileGridSelection(grid.selectionNumbers())
        giveGridLabels()
    }

    /** Has every tile in view take its text anew: from the app when the controller has a provider, else as the style file says. Render thread. */
    private fun giveGridLabels() {
        val engine = engine ?: return
        val grid = shownGrid ?: return
        gridAsksLabels = grid.labelProvider != null
        engine.setTileGridHostLabels(gridAsksLabels)
        engine.clearTileGridLabels()
    }

    /**
     * Asks the app for the texts of the tiles that came into view, on the
     * main thread, and hands the engine its answers. An answer the app
     * gave before its texts changed is dropped: the engine asks again.
     * Render thread.
     */
    private fun askGridLabels(engine: ImmersiveMapEngine) {
        val grid = shownGrid ?: return
        val tiles = engine.tileGridLabelMisses()
        if (tiles.isEmpty()) return
        val revision = grid.labelRevision
        main.post {
            val provider = grid.labelProvider ?: return@post
            // No text is an empty one to the engine.
            val texts = List(tiles.size / 3) { provider(ImmersiveMapTileID(tiles[it * 3], tiles[it * 3 + 1], tiles[it * 3 + 2])).orEmpty() }
            render.post {
                if (shownGrid === grid && grid.labelRevision == revision) this.engine?.setTileGridLabels(tiles, texts)
            }
            requestFrame()
        }
    }

    /** The gesture the grid picks its tiles by now, as the engine numbers them, null while it takes none. */
    private fun gridGesture(): Int? = if (tileGrid == null) null else gridRules?.takeIf { it.isTapSelectionEnabled }?.gesture?.toInt()

    /** Which credits were last handed to [onCredits], a bit for each (`visibleCreditsMask`), and null before the first. Render thread only. */
    private var credits: ULong? = null

    private val frameCallback = Choreographer.FrameCallback { frameTimeNanos ->
        frameRequested = false
        frameDelayed = false
        if (isPaused || parked || !surfaceAttached) {
            currentRenderTier = RenderDemandTier.PAUSED
            return@FrameCallback
        }
        val woke = System.nanoTime()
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
            if (flightCompletion != null && !engine.isFlying() && !engine.isFollowingPath()) endFlight(landed = true)
            val tiles = engine.render()
            onFrameRendered?.let { listener ->
                // The frame shows at the refresh after the one that called for it.
                val refresh = (NANOS_PER_SECOND / (display?.refreshRate?.takeIf { it > 0f } ?: DEFAULT_REFRESH_RATE)).toLong()
                val frame = ImmersiveMapRenderedFrame(
                    frameIndex, (System.nanoTime() - woke).nanoseconds, frameTimeNanos + refresh, tiles.coerceAtLeast(0),
                    engine.pendingTileCount().toInt(), engine.pendingTerrainTileCount().toInt(),
                    engine.pendingSceneModelMeshCount().toInt(), engine.modelTileCount().toInt(),
                    engine.pendingModelTileCount().toInt(), engine.pendingLayerMeshes().toInt(),
                )
                main.post { listener(frame) }
            }
            frameIndex += 1
            val reliefRevision = engine.reliefRevision()
            if (reliefRevision > lastReliefRevision) {
                lastReliefRevision = reliefRevision
                markActivity(frameTimeNanos)
                main.post { onReliefLoaded?.invoke() }
            }
            if (reportsDebug) reportDebug(engine, woke, frameTimeNanos)
            reportCamera(engine)
            reportAnnotations(engine)
            reportTerrainSurroundings(engine)
            // A map with no models of the app's has no flight of one to hear the end of.
            shownModels?.let { models ->
                val ends = engine.sceneModelFlightEnds()
                if (ends.isNotEmpty()) models.flightsEnded(ends)
            }
            if (gridAsksLabels) askGridLabels(engine)
            reportLayerFailures(engine)
            onFrame?.let { listener -> main.post { listener(tiles) } }
            // A frame that changes no credit reads no words.
            val shown = engine.visibleCreditsMask()
            if (shown != credits) {
                credits = shown
                val words = engine.visibleCredits()
                main.post { onCredits?.invoke(words) }
            }
            // 3-tier Render-on-Demand policy:
            // Tier 1 (FULL): moving camera, active touch gesture, continuousRendering, fades, or loading tiles.
            if (forcesFrames || animating || activeTouchGesture || continuousRendering) {
                markActivity(frameTimeNanos)
                currentRenderTier = RenderDemandTier.FULL
                scheduleFrameOnRenderThread(0L)
            } else if (engine.isFading()) {
                markActivity(frameTimeNanos)
                currentRenderTier = RenderDemandTier.FULL
                scheduleFrameOnRenderThread(if (engine.isFadingSlowly()) fadeFrameDelayMillis else 0L)
            } else if (engine.isLoading()) {
                markActivity(frameTimeNanos)
                currentRenderTier = RenderDemandTier.FULL
                scheduleFrameOnRenderThread(LOADING_FRAME_DELAY_MILLIS)
            } else {
                // Tier 2 (AMBIENT_20FPS, 50 ms): idle < 10 s while ambient animations run.
                // Tier 3 (PAUSED, 0 fps): idle >= 10 s or no ambient animations.
                val idleNanos = (frameTimeNanos - lastActivityNanos).coerceAtLeast(0L)
                val nextIdleNanos = idleNanos + IDLE_AMBIENT_INTERVAL_MILLIS * 1_000_000L
                if (engine.hasAmbientAnimation() && nextIdleNanos <= IDLE_PAUSE_AFTER_NANOS) {
                    currentRenderTier = RenderDemandTier.AMBIENT_20FPS
                    scheduleFrameOnRenderThread(IDLE_AMBIENT_INTERVAL_MILLIS)
                } else {
                    currentRenderTier = RenderDemandTier.PAUSED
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
    private fun isDataSaverEnabled(): Boolean {
        val cm = context.getSystemService(ConnectivityManager::class.java) ?: return false
        return cm.restrictBackgroundStatus == ConnectivityManager.RESTRICT_BACKGROUND_STATUS_ENABLED
    }

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            val saveData = isDataSaverEnabled()
            render.post {
                engine?.setSaveData(saveData)
                if (engine?.networkReturned() == true) requestFrame()
            }
        }

        override fun onCapabilitiesChanged(network: Network, networkCapabilities: android.net.NetworkCapabilities) {
            val saveData = isDataSaverEnabled()
            render.post { engine?.setSaveData(saveData) }
        }
    }
    private var listensToNetwork = false

    /** The reason the map is not there, drawn over where it would be. */
    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        val reason = error ?: return
        canvas.drawColor(ERROR_BACKGROUND_COLOR)
        canvas.drawText(reason, width / 2f, height / 2f, errorPaint)
    }

    /**
     * Whether the map is drawn where what is behind the view shows through
     * it: in the view's own layer, and on a surface of its own otherwise,
     * which the view starts with. Render thread only.
     */
    private var drawsTransparent = false

    init {
        // The surface is asked for as the view is made: it arrives with the window, as early as it can.
        showMapOn(transparent = false)
    }

    /**
     * Puts the map on a surface of its own, or in the view's own layer.
     * A surface of its own is what the system shows for the least work,
     * and it is under the app's window: nothing of the app shows through
     * it. A map with a transparent space is drawn in the view's layer,
     * which the app's own background shows through, for one more copy of
     * the frame. The engine of the surface before is destroyed with it,
     * and one is made as the new surface arrives. Main thread.
     */
    private fun showMapOn(transparent: Boolean) {
        removeAllViews()
        val surface = if (transparent) {
            TextureView(context).also {
                it.isOpaque = false
                it.surfaceTextureListener = this
            }
        } else {
            SurfaceView(context).also { it.holder.addCallback(this) }
        }
        addView(surface, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        // The child's surface is made on the window's next pass, which adding the child alone does not always bring.
        invalidate()
    }

    /** Shows why the map is not drawn, or the map again with null. Render thread. */
    private fun report(reason: String?, cause: Throwable? = null) {
        main.post {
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
        } catch (failure: ArchiveAssetException) {
            report(failure.message, failure)
            null
        } catch (failure: IOException) {
            report("The style file could not be opened: ${failure.message}", failure)
            null
        } catch (failure: MapEngineException) {
            // A modifier set what the file may not hold.
            report(failure.message, failure)
            null
        }
    }

    /** Draws by other settings from now on, making the engine when a surface waited for them. Render thread. */
    private fun takeSettings(settings: ImmersiveMapSettings?) {
        style = settings
        val bytes = readStyle()
        // Where the map is drawn is the settings' to say, and is another surface.
        val transparent = bytes != null && styleFileSpaceIsTransparent(bytes)
        if (drawsTransparent != transparent) {
            drawsTransparent = transparent
            main.post { showMapOn(transparent) }
            return
        }
        val current = engine
        if (current == null) {
            makeEngine()
            return
        }
        val taken = bytes?.let { file ->
            try {
                current.setStyleFile(file, systemLanguage())
            } catch (failure: MapEngineException) {
                report(failure.message, failure)
                null
            }
        }
        when (taken) {
            true -> {
                report(null)
                readSettings(current)
            }
            // The settings ask for what an engine reads as it is made: a new one, where the camera is.
            false -> {
                pendingCamera = current.cameraPosition().toDoubleArray()
                destroyEngine()
                makeEngine()
            }
            // With no file to draw by there is no map: the reason stands in its place.
            null -> destroyEngine()
        }
    }

    /** Whether a frame is drawn at every refresh with nothing moving (`renderLoop.forceContinuousRendering`). Render thread only. */
    private var forcesFrames = false

    /**
     * How long after a frame of the labels' fades the next is asked for:
     * the fades' own interval (`renderLoop.labelFadeFramesPerSecond`) less
     * a little, so the frame is drawn at the refresh that ends the
     * interval on a screen of any rate. Render thread only.
     */
    private var fadeFrameDelayMillis = 0L

    /** Takes what the view itself goes by of the style file the engine draws by. Render thread. */
    private fun readSettings(engine: ImmersiveMapEngine) {
        val gestures = engine.gestures()
        doubleTapZooms = gestures.isDoubleTapZoomEnabled
        // Hidden controls keep their own settings: the zones come back as they were.
        pitchZoneEnabled = gestures.isPitchZoneEnabled && !gestures.areControlsHidden
        zoomZoneEnabled = gestures.isZoomZoneEnabled && !gestures.areControlsHidden
        val hidden = gestures.areControlsHidden
        main.post { onControlsHidden?.invoke(hidden) }
        gridRules = engine.tileGridSelection()
        val panel = engine.debugPanel()
        // Hidden controls hide the panel with them, and a hidden panel costs a frame nothing.
        reportsDebug = panel.isEnabled && !hidden
        main.post { onDebugPanel?.invoke(panel.takeIf { reportsDebug }) }
        val reuse = engine.viewReuse()
        parkedTimeToLiveMillis = if (reuse.isEnabled) (reuse.parkedTimeToLive * MILLIS_PER_SECOND).toLong().coerceAtLeast(0L) else 0L
        val loop = engine.renderLoop()
        forcesFrames = loop.forceContinuousRendering
        fadeFrameDelayMillis = (MILLIS_PER_SECOND / loop.labelFadeFramesPerSecond.toInt().coerceAtLeast(1) - FADE_FRAME_MARGIN_MILLIS).coerceAtLeast(0L)
        // Other settings may show other credits: the line is read again with the next frame.
        credits = null
        val badge = engine.attributionBadge()
        main.post { onAttribution?.invoke(badge) }
    }

    /** Makes the engine over the surface, when there is one and a style file to draw by. Render thread. */
    private fun makeEngine() {
        val surface = surface ?: return
        if (isPaused || !surface.isValid) return
        if (parked) {
            // The engine that waited takes the surface, and the map is there with what it had.
            render.removeCallbacks(parkExpired)
            val waited = engine
            val acquired = try {
                NativeWindows.acquire(surface)
            } catch (failure: Throwable) {
                report(failure.message ?: failure.toString(), failure)
                return
            }
            if (waited != null && acquired != 0L && waited.setWindow(acquired, surfaceWidth.coerceAtLeast(1), surfaceHeight.coerceAtLeast(1))) {
                parked = false
                surfaceAttached = waited.isSurfaceAttached()
                report(null)
                givePending(waited)
                return
            }
            // A surface of another kind: the engine is made anew for it.
            destroyEngine()
        }
        val bytes = readStyle() ?: return
        // The engine takes over the window's reference, and releases it even when it cannot be made.
        val window = try {
            NativeWindows.acquire(surface)
        } catch (failure: Throwable) {
            report(failure.message ?: failure.toString(), failure)
            return
        }
        credits = null
        lastReliefRevision = 0UL
        engine = try {
            if (window == 0L) {
                val failure = IllegalStateException("The Surface has no native window.")
                report(failure.message, failure)
                null
            } else {
                ImmersiveMapEngine(
                    window, context.cacheDir.absolutePath, surfaceWidth.coerceAtLeast(1), surfaceHeight.coerceAtLeast(1), density, bytes, systemLanguage(),
                    OverviewArchive.read(context), LabelImages.of(context), SystemFonts, TreeModels.read(context),
                )
            }
        } catch (failure: Throwable) {
            // The engine logged why; the reason stands in the map's place.
            report(failure.message ?: failure.toString(), failure)
            null
        }
        val made = engine ?: return
        surfaceAttached = made.isSurfaceAttached()
        engineStartNanos = System.nanoTime()
        Log.w("3D-PERF", "backend=${made.backendName()}")
        report(null)
        readSettings(made)
        applyEndurePending(made)
        lastReliefRevision = made.reliefRevision()
        givePending(made)
        // A new engine has the file's labels: it takes what the app's code set over them.
        if (labelsEnabled != null || labelLanguage != null) made.setLabels(labelsEnabled, labelLanguage)
        givePins(newController = true)
        // The flights the engine before this one had went with it.
        shownModels?.flightsLost()
        gaveModelFiles = false
        giveModels()
        giveGrid()
        // A new engine has none of the sources.
        givenSources.clear()
        giveLayers()
        // The engine made anew has none of the annotations' places.
        shownAnnotations?.let(made::setAnnotations)
        reportedAnnotations = null
    }

    /** Replays Endure runtime overrides and queued geometry/scene-model uploads onto [made]. Render thread. */
    private fun applyEndurePending(made: ImmersiveMapEngine) {
        tileAddresses?.let { cfg -> made.setTileAddresses(cfg.template, cfg.maxZoom) }
        val terrainCfg = terrainSource
        if (terrainCfg != null) {
            made.setTerrainSource(terrainCfg.template, terrainCfg.maxZoom)
        }
        val reliefEnabled = groundReliefEnabled
        if (reliefEnabled != null && (terrainCfg == null || !reliefEnabled)) {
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
        made.setSaveData(isDataSaverEnabled())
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
                    model.onError?.let { callback -> main.post { callback(reason) } }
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
                    tile.onError?.let { callback -> main.post { callback(reason) } }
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
            for ((packName, packBytes) in packs) {
                made.loadKitPackImmkit(packName, packBytes)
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

    /** Gives an engine the camera and the padding the app's code set while there was none to take them. Render thread. */
    private fun givePending(engine: ImmersiveMapEngine) {
        pendingCamera?.let { camera ->
            engine.setCameraPosition(camera[0], camera[1], camera[2], camera[3], camera[4])
            pendingCamera = null
        }
        pendingFitBounds?.let { b ->
            engine.fitBounds(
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
        pendingPadding?.let { padding ->
            engine.setCameraPadding(padding.top, padding.left, padding.bottom, padding.right)
            pendingPadding = null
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
     * The surface is leaving: the engine lets go of it and is kept for
     * the time the settings give, or is destroyed where they give none.
     * Render thread.
     */
    private fun leaveSurface() {
        stopFrameLoopOnRenderThread()
        surfaceAttached = false
        val engine = engine
        val keep = parkedTimeToLiveMillis
        if (engine == null || keep <= 0L || retired) {
            destroyEngine()
            return
        }
        if (!parked) {
            engine.cancelAnimations()
            endFlight(landed = false)
            engine.leaveWindow()
            parked = true
        }
        render.removeCallbacks(parkExpired)
        render.postDelayed(parkExpired, keep)
    }

    /** Destroys the engine, and stops its frames. Render thread. */
    private fun destroyEngine() {
        render.removeCallbacks(parkExpired)
        parked = false
        surfaceAttached = false
        stopFrameLoopOnRenderThread()
        endFlight(landed = false)
        // The engine made in its place starts where this one looked.
        engine?.let { pendingCamera = it.cameraPosition().toDoubleArray() }
        engine?.clearEndureResources()
        engine?.close()
        engine = null
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        inWindow = true
        render.start()
        if (!listensToTrim) context.applicationContext.registerComponentCallbacks(trim)
        listensToTrim = true
        try {
            context.getSystemService(ConnectivityManager::class.java)?.registerDefaultNetworkCallback(networkCallback)
            listensToNetwork = true
        } catch (error: SecurityException) {
            // An app that took ACCESS_NETWORK_STATE out of its manifest: the tiles are still asked
            // for again when their pauses end.
        }
        pins?.addListener(pinsChanged)
        layers?.addListener(layersListener)
        context.registerComponentCallbacks(memoryCallbacks)
        sceneModels?.let { models ->
            models.attach(modelsChanged)
            // What changed while the view was out of a window.
            modelsChanged()
        }
    }

    /** Schedules a frame on the render thread's Choreographer when live and unpaused. Render thread. */
    private fun scheduleFrameOnRenderThread(delayMillis: Long) {
        if (isPaused || engine == null || parked || !surfaceAttached) return
        val choreographer = Choreographer.getInstance()
        // A frame waiting a little for tiles or idle ambient gives way to one wanted at the next vsync.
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
        if (render.isOnRenderThread()) {
            return engine?.let(call) ?: defaultValue
        }
        if (!render.isRunning) return defaultValue
        var result: T = defaultValue
        val done = CountDownLatch(1)
        render.post {
            try {
                result = engine?.let(call) ?: defaultValue
            } finally {
                done.countDown()
            }
        }
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        return result
    }

    /**
     * Pauses rendering immediately (called from Activity/Fragment/Compose `ON_PAUSE` / `ON_STOP`):
     * stops the Choreographer render loop and detaches the Vulkan window synchronously via `leaveWindow()`
     * so ZERO GPU submissions occur while paused while keeping GPU caches warm.
     */
    fun onPause() {
        isPaused = true
        activeTouchGesture = false
        render.runSync {
            stopFrameLoopOnRenderThread()
            surfaceAttached = false
            val current = engine ?: return@runSync
            if (!parked) {
                current.cancelAnimations()
                endFlight(landed = false)
                current.leaveWindow()
                parked = true
            }
        }
    }

    /**
     * Resumes rendering (called from Activity/Fragment/Compose `ON_RESUME`):
     * re-attaches the Vulkan window via `setWindow()` (or creates the engine on first attach),
     * resets the 10 s idle pause clock, and requests a fresh frame.
     */
    fun onResume() {
        isPaused = false
        markActivity()
        render.post {
            val activeSurface = surface
            if (activeSurface != null && activeSurface.isValid) {
                if (engine == null || parked) {
                    makeEngine()
                } else {
                    surfaceAttached = engine?.isSurfaceAttached() == true
                }
                if (surfaceAttached) {
                    currentRenderTier = RenderDemandTier.FULL
                    scheduleFrameOnRenderThread(0L)
                }
            }
        }
    }

    /** Puts the camera at a latitude and longitude in degrees, the bearing and the pitch in radians. */
    fun setCameraPosition(latitude: Double, longitude: Double, zoom: Double, bearing: Double = 0.0, pitch: Double = 0.0) {
        val camera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
        render.post {
            pendingFitBounds = null
            endFlight(landed = false)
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
        val now = engineNowSeconds()
        render.post {
            pendingFitBounds = null
            endFlight(landed = false)
            val current = engine
            if (current == null) {
                pendingCamera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
            } else {
                current.flyTo(
                    latitude,
                    longitude,
                    zoom,
                    bearing,
                    pitch,
                    durationSec,
                    FlightRouteStyle.AUTOMATIC,
                    FlightAltitudeStyle.DIRECT,
                    now,
                )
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
     * device's fonts write every script they have; the baked atlases,
     * for settings that ask for them (`labels.glyphs`), have Latin and Cyrillic letters only. The map
     * stays on screen while its tiles are made again.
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

    /** Runs a call on the render thread against the engine, when there is one, and asks for a frame. */
    private fun command(call: (ImmersiveMapEngine) -> Unit) {
        render.post { engine?.let(call) }
        requestFrame()
    }

    // The surface

    override fun surfaceCreated(holder: SurfaceHolder) {
        val (width, height) = holder.surfaceFrame.let { it.width() to it.height() }
        surfaceArrived(holder.surface, width, height, transparent = false)
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        markActivity()
        render.post {
            surface = holder.surface
            surfaceWidth = width
            surfaceHeight = height
            if (!isPaused) {
                if (engine == null || parked) {
                    makeEngine()
                } else {
                    engine?.resize(width, height)
                    surfaceAttached = engine?.isSurfaceAttached() == true
                }
                if (surfaceAttached) {
                    currentRenderTier = RenderDemandTier.FULL
                    scheduleFrameOnRenderThread(0L)
                }
            }
        }
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) = surfaceLeft()

    /** The view's own layer, when the map is drawn there: a surface over its texture, which this view releases. */
    private var layerSurface: Surface? = null

    override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
        val surface = Surface(texture)
        layerSurface = surface
        surfaceArrived(surface, width, height, transparent = true)
    }

    override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) {
        markActivity()
        render.post {
            surfaceWidth = width
            surfaceHeight = height
            if (!isPaused) {
                engine?.resize(width, height)
                if (surfaceAttached) {
                    currentRenderTier = RenderDemandTier.FULL
                    scheduleFrameOnRenderThread(0L)
                }
            }
        }
    }

    override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean {
        surfaceLeft()
        layerSurface?.release()
        layerSurface = null
        return true
    }

    override fun onSurfaceTextureUpdated(texture: SurfaceTexture) = Unit

    /** A surface to draw the map to. Main thread. */
    private fun surfaceArrived(arrived: Surface, width: Int, height: Int, transparent: Boolean) {
        markActivity()
        render.post {
            // A surface the settings have already turned away from is on its way out: no engine is made for it.
            if (transparent != drawsTransparent) return@post
            surface = arrived
            surfaceWidth = width
            surfaceHeight = height
            if (!isPaused) {
                if (engine == null || parked) {
                    makeEngine()
                } else {
                    engine?.resize(width, height)
                    surfaceAttached = engine?.isSurfaceAttached() == true
                }
                if (surfaceAttached) {
                    currentRenderTier = RenderDemandTier.FULL
                    scheduleFrameOnRenderThread(0L)
                }
            }
        }
    }

    /** The surface is gone when this returns: the engine has let go of it first. Main thread. */
    private fun surfaceLeft() {
        // With no thread there is no engine over the surface either.
        if (!render.isRunning) return
        val done = CountDownLatch(1)
        render.post {
            leaveSurface()
            surface = null
            done.countDown()
        }
        done.await()
    }

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        if (listensToNetwork) {
            context.getSystemService(ConnectivityManager::class.java)?.unregisterNetworkCallback(networkCallback)
            listensToNetwork = false
        }
        // A controller that outlives the view has nothing to tell it.
        pins?.removeListener(pinsChanged)
        layers?.removeListener(layersListener)
        context.unregisterComponentCallbacks(memoryCallbacks)
        sceneModels?.detach(modelsChanged)
        tileGrid?.detach(gridListener)
        unregisterTrim()
        inWindow = false
        // An engine kept for a window to come keeps the thread until its time is up.
        render.post { if (!parked) render.stopIf { !inWindow } }
    }

    /** Hears the system run short of memory: an engine kept with no window is the first thing to give back. */
    private val trim = object : ComponentCallbacks2 {
        override fun onTrimMemory(level: Int) {
            if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) releaseParkedEngine()
            // The models no frame draws now are read again when one does.
            render.post { engine?.trimModels() }
        }

        override fun onConfigurationChanged(newConfig: Configuration) = Unit

        @Deprecated("The system calls it on old devices only")
        override fun onLowMemory() = releaseParkedEngine()
    }
    private var listensToTrim = false

    private fun unregisterTrim() {
        if (listensToTrim) context.applicationContext.unregisterComponentCallbacks(trim)
        listensToTrim = false
    }

    // The gestures

    private val drag = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(event: MotionEvent): Boolean {
            scrolledSinceDown = false
            zone = zoneAt(event.x, event.y)
            return true
        }

        /** Whether a double tap does anything: it zooms, or the tile grid picks by it. With neither a tap waits for no second one. */
        private fun waitsForSecondTap() = doubleTapZooms || gridGesture() == GRID_DOUBLE_TAP

        /** With no double tap to wait for, a tap is one as the finger lifts. */
        override fun onSingleTapUp(event: MotionEvent): Boolean {
            if (!waitsForSecondTap()) tapped(event, GRID_TAP)
            return true
        }

        /** A tap that no second tap followed. */
        override fun onSingleTapConfirmed(event: MotionEvent): Boolean {
            if (waitsForSecondTap()) tapped(event, GRID_TAP)
            return true
        }

        /** A long press picks for the tile grid, when its settings say so, or invokes [onLongPress]. */
        override fun onLongPress(event: MotionEvent) {
            if (gridGesture() == GRID_LONG_PRESS) {
                tapped(event, GRID_LONG_PRESS)
                return
            }
            if (scrolledSinceDown || secondFingerSinceDown) return
            val listener = onLongPress ?: return
            val screenX = event.x
            val screenY = event.y
            render.post {
                val geo = engine?.unprojectPoint(screenX, screenY) ?: return@post
                main.post { listener(geo.lng, geo.lat, screenX, screenY) }
            }
        }

        /**
         * A tap, or the gesture the tile grid picks by. A single tap on a
         * pin is the app's ([onPinTap], [selection]), and so is one on a 3D
         * model under no pin ([onSceneModelTap]) or on a shape of a layer
         * ([onLayerTap]). Then the grid is
         * asked, when the gesture is its own: a tile selected, deselected
         * or refused spends the tap and ends the map's selection. A single
         * tap nothing took is one on the bare map.
         */
        private fun tapped(event: MotionEvent, gesture: Int) {
            val (x, y) = event.x to event.y
            val grid = tileGrid?.takeIf { gridGesture() == gesture }
            val now = engineNowSeconds()
            // The frame on screen says what was tapped: the answer follows the frames in the render thread's queue.
            render.post {
                val engine = engine
                val (pointX, pointY) = x / density.toDouble() to y / density.toDouble()
                val pin = if (gesture == GRID_TAP) engine?.pinAt(pointX, pointY) else null
                val shape = if (gesture == GRID_TAP && layerPicksWanted) engine?.layerShapeAt(pointX, pointY) else null
                val model = if (gesture == GRID_TAP && shownModels != null) engine?.sceneModelAt(pointX, pointY) else null
                val tile = if (grid != null) engine?.tileGridTileAt(pointX, pointY) else null
                val rules = gridRules
                if (gesture == GRID_DOUBLE_TAP && tile == null) {
                    // The grid shows no tile there: the double tap is the map's own again.
                    if (doubleTapZooms && engine != null) {
                        engine.doubleTapZoom(pointX, pointY, now)
                        requestFrame()
                    }
                    return@post
                }
                main.post {
                    if (pin != null && selectionHandler.tapObject(ImmersiveMapSelection(ImmersiveMapSelection.Kind.pin, pin.toLong()), x, y)) return@post
                    if (model != null) {
                        val hit = ImmersiveMapSelection(ImmersiveMapSelection.Kind.sceneModel, model.id.toLong())
                        if (selectionHandler.tapObject(hit, x, y, GeoCoordinate(model.latitude, model.longitude))) return@post
                    }
                    if (shape != null) {
                        val hit = ImmersiveMapSelection(ImmersiveMapSelection.Kind.layer(shape.layerId), shape.shapeId.toLong())
                        if (selectionHandler.tapObject(hit, x, y, GeoCoordinate(shape.latitude, shape.longitude))) return@post
                    }
                    if (grid != null && tile != null && rules != null && grid === tileGrid) {
                        val bounds = rules.bounds?.let { ImmersiveMapGeoBounds(GeoCoordinate(it[0], it[1]), GeoCoordinate(it[2], it[3])) }
                        val outcome = grid.applyTap(ImmersiveMapTileID(tile.zoom, tile.x, tile.y), rules.isSingle, rules.limit?.toInt(), bounds, GeoCoordinate(tile.latitude, tile.longitude), x, y)
                        if (outcome != ImmersiveMapTileGridController.TapOutcome.PASSED) {
                            // A tile is not the map's selection: picking one lets go of what was selected.
                            selectionHandler.clear(ImmersiveMapSelectionSource.TAP, x, y)
                            return@post
                        }
                    }
                    if (gesture == GRID_TAP) {
                        onTap?.invoke(x, y)
                        selectionHandler.tapBackground(x, y)
                    }
                }
            }
        }

        /**
         * The second tap's release flies one level in toward it, as on the
         * web, unless the finger dragged. While the tile grid picks by the
         * double tap it is the grid's, and the map does not zoom.
         */
        override fun onDoubleTapEvent(event: MotionEvent): Boolean {
            if (event.actionMasked == MotionEvent.ACTION_UP && !scrolledSinceDown) {
                if (gridGesture() == GRID_DOUBLE_TAP) {
                    tapped(event, GRID_DOUBLE_TAP)
                } else if (doubleTapZooms) {
                    val (x, y) = event.x / density.toDouble() to event.y / density.toDouble()
                    val now = engineNowSeconds()
                    command { it.doubleTapZoom(x, y, now) }
                }
            }
            return true
        }

        override fun onScroll(first: MotionEvent?, current: MotionEvent, distanceX: Float, distanceY: Float): Boolean {
            scrolledSinceDown = true
            // Two fingers that may be tilting, or are, don't also pan the map.
            val twoFingerMode = twoFingers?.mode
            if (current.pointerCount >= 2 && twoFingerMode != null && twoFingerMode != TwoFingerGestureArbiter.Mode.ZOOM_ROTATE) return true
            // The distances are from the current event back to the last: the finger's move is their negative.
            val (deltaX, deltaY) = -distanceX / density.toDouble() to -distanceY / density.toDouble()
            // One thumb that came down in a corner zone drives the camera there, and pans nothing.
            when (zone.takeUnless { secondFingerSinceDown }) {
                ControlZone.PITCH -> {
                    val now = engineNowSeconds()
                    command { it.tiltByZoneDrag(deltaY, PITCH_ZONE_HEIGHT, now) }
                }
                ControlZone.ZOOM -> {
                    val speed = velocity?.let { tracker ->
                        tracker.computeCurrentVelocity(MILLIS_PER_SECOND)
                        tracker.yVelocity / density.toDouble()
                    } ?: 0.0
                    command { it.zoomByZoneDrag(deltaY, speed, ZOOM_ZONE_HEIGHT) }
                }
                null -> command { it.pan(deltaX, deltaY) }
            }
            return true
        }
    })

    private val pinch = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            when (twoFingers?.mode) {
                // Held: the spread so far is applied if the touch turns out a pinch.
                TwoFingerGestureArbiter.Mode.UNDECIDED -> heldScale *= detector.scaleFactor.toDouble()
                // A tilt never zooms.
                TwoFingerGestureArbiter.Mode.TILT -> heldScale = 1.0
                else -> {
                    val scale = detector.scaleFactor.toDouble() * heldScale
                    heldScale = 1.0
                    val (focusX, focusY) = detector.focusX / density.toDouble() to detector.focusY / density.toDouble()
                    command { it.zoomAbout(scale, focusX, focusY) }
                }
            }
            return true
        }
    })

    /** Whether the finger down now has dragged the map: its release is no tap. */
    private var scrolledSinceDown = false

    /** Whether a double tap zooms in, as the style file the engine draws by states it (`camera.isDoubleTapZoomEnabled`). */
    @Volatile
    private var doubleTapZooms = true

    /** Whether the bottom corners are the drag zones of the pitch and the zoom (`camera.controlZones`). */
    @Volatile
    private var pitchZoneEnabled = false

    @Volatile
    private var zoomZoneEnabled = false

    /** A drag zone in a bottom corner of the view: one thumb drives the camera there. */
    private enum class ControlZone { PITCH, ZOOM }

    /** The zone the finger down now came down in, null on the rest of the map. */
    private var zone: ControlZone? = null

    /**
     * The zone at a point of the view, in pixels: the pitch's in the
     * bottom leading corner and the zoom's in the bottom trailing one, as
     * in the Swift engine. Nothing on screen marks them.
     */
    private fun zoneAt(x: Float, y: Float): ControlZone? {
        val fromLeading = (if (layoutDirection == LAYOUT_DIRECTION_RTL) width - x else x) / density
        val fromTrailing = width / density - fromLeading
        val fromBottom = (height - y) / density
        return when {
            pitchZoneEnabled && fromLeading <= PITCH_ZONE_WIDTH && fromBottom <= PITCH_ZONE_HEIGHT -> ControlZone.PITCH
            zoomZoneEnabled && fromTrailing <= ZOOM_ZONE_WIDTH && fromBottom <= ZOOM_ZONE_HEIGHT -> ControlZone.ZOOM
            else -> null
        }
    }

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
            onUserInteraction?.invoke()
            command {
                it.cancelAnimations()
                endFlight(landed = false)
            }
            cameraController?.userInteractionBegan()
            velocity?.recycle()
            velocity = VelocityTracker.obtain()
            secondFingerSinceDown = false
        }
        if (event.actionMasked == MotionEvent.ACTION_POINTER_DOWN) {
            onUserInteraction?.invoke()
            secondFingerSinceDown = true
        }
        if (event.actionMasked == MotionEvent.ACTION_MOVE) {
            onUserInteraction?.invoke()
        }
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
        if (released && scrolledSinceDown && !secondFingerSinceDown && tracker != null && zone == null) {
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
     * doesn't turn the map. Not while the touch is a tilt or undecided
     * ([TwoFingerGestureArbiter]).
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
            val mode = twoFingers?.mode
            if (mode == TwoFingerGestureArbiter.Mode.TILT) {
                // A tilt never turns.
            } else if (mode == TwoFingerGestureArbiter.Mode.UNDECIDED) {
                // Held: the turn so far is applied if the touch turns out a turn.
                pendingTurn = (pending ?: 0.0) + delta
            } else if (pending == null) {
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
     * Which one meaning the two fingers on the map have: zoom and rotation,
     * or tilt, never both. Null until two fingers are down, and kept once
     * settled until the last finger lifts.
     */
    private var twoFingers: TwoFingerGestureArbiter? = null

    /** The pinch's scale held while the touch is undecided. */
    private var heldScale = 1.0

    /** Whether a finger lifted while the touch tilted: the tilt is over until all the fingers are up. */
    private var tiltSpent = false

    /** Whether [tiltLastX] and [tiltLastY] hold the two fingers' midpoint at the last event. */
    private var tiltTracking = false

    /** The two fingers' midpoint at the last event, in points. */
    private var tiltLastX = 0.0
    private var tiltLastY = 0.0

    /** The midpoint's movement not yet applied, in points. */
    private var tiltTranslationX = 0.0
    private var tiltTranslationY = 0.0

    /**
     * Settles what two fingers mean ([TwoFingerGestureArbiter]), and tilts
     * the camera while they are a tilt: two fingers side by side dragged up
     * or down, down tilting further, as on the other ports. The movement
     * held while the touch was undecided is applied when it turns out a tilt.
     */
    private fun tilt(event: MotionEvent) {
        if (event.actionMasked == MotionEvent.ACTION_UP || event.actionMasked == MotionEvent.ACTION_CANCEL) {
            twoFingers = null
            tiltSpent = false
            tiltTracking = false
            return
        }
        if (event.pointerCount != 2 || event.actionMasked == MotionEvent.ACTION_POINTER_UP) {
            // A touch not yet settled starts again with the next two fingers.
            when (twoFingers?.mode) {
                TwoFingerGestureArbiter.Mode.UNDECIDED -> twoFingers = null
                TwoFingerGestureArbiter.Mode.TILT -> tiltSpent = true
                else -> Unit
            }
            tiltTracking = false
            return
        }
        val points = density.toDouble()
        val (firstX, firstY) = event.getX(0) / points to event.getY(0) / points
        val (secondX, secondY) = event.getX(1) / points to event.getY(1) / points
        val x = (firstX + secondX) / 2
        val y = (firstY + secondY) / 2
        val arbiter = twoFingers
        if (arbiter == null) {
            twoFingers = TwoFingerGestureArbiter(firstX, firstY, secondX, secondY)
            heldScale = 1.0
            pendingTurn = 0.0
        }
        if (arbiter == null || !tiltTracking) {
            tiltTracking = true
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
        arbiter.observe(firstX, firstY, secondX, secondY)
        if (arbiter.mode == TwoFingerGestureArbiter.Mode.TILT && !tiltSpent) applyTilt()
    }

    private fun applyTilt() {
        val translationY = tiltTranslationY
        tiltTranslationX = 0.0
        tiltTranslationY = 0.0
        val now = engineNowSeconds()
        if (translationY != 0.0) command { it.tiltByDrag(translationY, now) }
    }

    // ---- Endure Run 1 & Run 2 APIs ----

    /** Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and its maximum zoom. */
    fun setTileAddresses(template: String, maxZoom: Int) {
        val clampedZoom = maxZoom.coerceIn(0, 255).toUByte()
        render.post {
            tileAddresses = TileSourceConfig(template, clampedZoom)
            engine?.setTileAddresses(template, clampedZoom)
        }
        requestFrame()
    }

    /** Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief. */
    fun setTerrainSource(template: String, maxZoom: Int) {
        val clampedZoom = maxZoom.coerceIn(0, 255).toUByte()
        render.post {
            terrainSource = TileSourceConfig(template, clampedZoom)
            groundReliefEnabled = true
            engine?.setTerrainSource(template, clampedZoom)
        }
        requestFrame()
    }

    /** Enables or disables 3D ground relief rendering. */
    fun setGroundReliefEnabled(enabled: Boolean) {
        render.post {
            groundReliefEnabled = enabled
            engine?.setGroundReliefEnabled(enabled)
        }
        requestFrame()
    }

    /** Configures the PMTiles 3D model archive URL (HTTP(S) or `file://`), or null to disable. */
    fun setModelArchive(url: String?) {
        render.post {
            modelArchiveUrl = url
            hasModelArchiveOverride = true
            engine?.setModelArchive(url)
        }
        requestFrame()
    }

    /** Alias of [setModelArchive]. */
    fun setModelArchiveUrl(url: String?) = setModelArchive(url)

    /** Configures the dedicated PMTiles landmark horizon archive URL (HTTP(S) or `file://`), or null to disable. */
    fun setLandmarkArchive(url: String?) {
        render.post {
            landmarkArchiveUrl = url
            hasLandmarkArchiveOverride = true
            engine?.setLandmarkArchive(url)
        }
        requestFrame()
    }

    /** Alias of [setLandmarkArchive]. */
    fun setLandmarkArchiveUrl(url: String?) = setLandmarkArchive(url)

    /** Number of 3D model tiles drawn in the most recent frame. */
    fun modelTileDrawnCount(): Int = queryEngine(0) { it.modelTileDrawnCount().toInt() }

    /** Total Endure instanced prop/tree instances actively scheduled for drawing in the last frame. */
    fun endureDrawnInstancedPropCount(): Int = queryEngine(0) { it.endureDrawnInstancedPropCount().toInt() }

    /** Suppresses plain extruded buildings for the given OSM IDs (raw 44-bit or Protomaps feature IDs). */
    fun setHiddenBuildingIds(ids: List<Long>) {
        val copy = ids.map(Long::toULong)
        render.post {
            hiddenBuildingIds = copy
            engine?.setHiddenBuildingIds(copy)
        }
        requestFrame()
    }

    /** Suppresses plain extruded buildings atomically for every `(z, x, y)` tile covered by procedural Endure buildings. */
    fun setProceduralCoveredTiles(tiles: List<FfiTileCoord>) {
        val copy = tiles.toList()
        render.post {
            proceduralCoveredTiles = copy
            engine?.setProceduralCoveredTiles(copy)
        }
        requestFrame()
    }

    /** Returns the sorted, deduplicated 44-bit OSM IDs currently replaced by drawn 3D model tiles. */
    fun modelArchiveReplacedOsmIds(): List<Long> =
        queryEngine(emptyList()) { it.modelArchiveReplacedOsmIds().map(ULong::toLong) }

    /** Enables or disables directional shadow mapping. */
    fun setShadowsEnabled(enabled: Boolean) {
        render.post {
            shadowsEnabledOverride = enabled
            engine?.setShadowsEnabled(enabled)
        }
        requestFrame()
    }

    /** Whether directional shadow mapping is enabled. */
    fun shadowsEnabled(): Boolean = queryEngine(false) { it.shadowsEnabled() }

    /** Bilinearly samples terrain elevation in metres at `(longitude, latitude)`. */
    fun elevation(longitude: Double, latitude: Double): Double? =
        queryEngine(null) { it.elevation(longitude, latitude)?.toDouble() }

    private fun stringSkinnedModelId(id: String): Int = -(id.hashCode() and 0x7FFF_FFFF) - 1

    /** Registers or replaces a skinned GLB 3D scene model by string [id]. */
    fun setSkinnedModelFromGlb(
        id: String,
        glbBytes: ByteArray,
        longitude: Double,
        latitude: Double,
        altitudeM: Float,
        bearingDeg: Float,
        scale: Float,
        onError: ((String) -> Unit)? = null,
    ) = setSceneModelFromGlb(
        id = stringSkinnedModelId(id),
        glbBytes = glbBytes,
        longitude = longitude,
        latitude = latitude,
        elevationM = altitudeM,
        bearingDeg = bearingDeg,
        scale = scale,
        visible = true,
        onError = onError,
    )

    /** Updates a registered skinned 3D model's placement and skeletal joint matrices by string [id]. */
    fun updateSkinnedModelPose(
        id: String,
        longitude: Double,
        latitude: Double,
        altitudeM: Float,
        bearingDeg: Float,
        scale: Float,
        jointMatrices: FloatArray,
    ) = updateSceneModel(
        id = stringSkinnedModelId(id),
        longitude = longitude,
        latitude = latitude,
        elevationM = altitudeM,
        bearingDeg = bearingDeg,
        scale = scale,
        visible = true,
        jointMatrices = jointMatrices,
    )

    /** Removes a registered skinned 3D scene model by string [id]. */
    fun removeSkinnedModel(id: String) = removeSceneModel(stringSkinnedModelId(id))

    /**
     * Registers or replaces a static or skinned GLB scene model by numeric [id]
     * with full geographic placement, orientation, uniform [scale], and [visible] flag.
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
                    onError?.let { callback -> main.post { callback(reason) } }
                }
            }
        }
        requestFrame()
    }

    /** Updates a numeric-ID static or skinned scene model's pose, visibility, and optional joint matrices. */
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
        val apply: () -> Unit = {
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
        if (render.isOnRenderThread()) {
            apply()
        } else {
            render.post(apply)
            requestFrame()
        }
    }

    /** Toggles visibility of a numeric-ID scene model. */
    fun setSceneModelVisible(id: Int, visible: Boolean) {
        val apply: () -> Unit = {
            val current = engine
            if (current == null) {
                pendingSceneModels[id]?.visible = visible
            } else {
                current.setSceneModelVisible(id.toUInt(), visible)
            }
        }
        if (render.isOnRenderThread()) {
            apply()
        } else {
            render.post(apply)
            requestFrame()
        }
    }

    /** Removes a numeric-ID scene model. */
    fun removeSceneModel(id: Int) {
        render.post {
            pendingSceneModels.remove(id)
            engine?.removeSceneModel(id.toUInt())
        }
        requestFrame()
    }

    /** Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model. */
    fun sceneModelLocalBounds(id: Int): FfiSceneModelBounds? =
        queryEngine(null) { it.sceneModelLocalBounds(id.toULong()) }

    /** Returns the local scene-space AABB in glTF metres for a loaded numeric-ID scene model. */
    fun sceneModelLocalBounds(id: Long): FfiSceneModelBounds? =
        queryEngine(null) { it.sceneModelLocalBounds(id.toULong()) }

    /** Updates the Endure environment uniform. */
    fun setEndureEnvironment(env: FfiEndureEnvironment) {
        val copy = env.copy()
        if (render.isOnRenderThread()) {
            endureEnvironment = copy
            engine?.setEndureEnvironment(copy)
        } else {
            render.post {
                endureEnvironment = copy
                engine?.setEndureEnvironment(copy)
            }
            requestFrame()
        }
    }

    /** Convenience overload accepting Kotlin [EndureEnvironment]. */
    fun setEndureEnvironment(environment: EndureEnvironment) = setEndureEnvironment(environment.toFfi())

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

    /** Uploads or replaces a strict v2 14-float procedural building tile and enforces [byteBudgetBytes] via LRU eviction. */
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
                    onError?.let { callback -> main.post { callback(reason) } }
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

    // ---- Tree-Pattern Pack-Building Kit Instancing ----

    /** Uploads or replaces a shared sRGB pack palette texture referenced by pack-building kit modules. */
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

    /** Registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`). */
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
        val check: () -> Boolean = {
            engine?.hasKitModule(moduleKey)
                ?: (
                    pendingKitModules.containsKey(moduleKey) ||
                        pendingKitImmKitModules.containsKey(moduleKey) ||
                        pendingKitImmKitV2Chunks.containsKey(moduleKey)
                    )
        }
        if (render.isOnRenderThread()) return check()
        if (!render.isRunning) return false
        var result = false
        render.runSync { result = check() }
        return result
    }

    /** Validates and retains a raw `.immkit` v1 binary pack in CPU memory without uploading unused geometry. */
    fun loadKitPackImmKit(packName: String, bytes: ByteArray): Int {
        val bytesCopy = bytes.copyOf()
        val load: () -> Int = {
            val current = engine
            if (current == null) {
                val count = parseImmKitHeaderModuleCount(bytesCopy)
                if (count > 0) pendingKitImmKitPacks[packName] = bytesCopy
                count
            } else {
                pendingKitImmKitPacks.remove(packName)
                current.loadKitPackImmkit(packName, bytesCopy).toInt()
            }
        }
        if (render.isOnRenderThread()) return load()
        if (!render.isRunning) return parseImmKitHeaderModuleCount(bytesCopy).also { if (it > 0) render.post { pendingKitImmKitPacks[packName] = bytesCopy } }
        var result = 0
        render.runSync { result = load() }
        return result
    }

    /** Returns `true` if the `.immkit` pack [packName] is currently loaded (or queued for load). */
    fun hasKitPackImmKit(packName: String): Boolean {
        val check: () -> Boolean = { engine?.hasKitPackImmkit(packName) ?: pendingKitImmKitPacks.containsKey(packName) }
        if (render.isOnRenderThread()) return check()
        if (!render.isRunning) return false
        var result = false
        render.runSync { result = check() }
        return result
    }

    /** Uploads one module from a loaded `.immkit` pack directly into GPU buffers. */
    fun registerKitModuleFromImmKit(
        packName: String,
        moduleId: String,
        moduleKey: String,
        paletteId: String,
    ): Boolean {
        val register: () -> Boolean = {
            val current = engine
            if (current == null) {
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
        }
        val ok = if (render.isOnRenderThread()) {
            register()
        } else if (!render.isRunning) {
            false
        } else {
            var result = false
            render.runSync { result = register() }
            result
        }
        if (ok) requestFrame()
        return ok
    }

    /** Releases the retained `.immkit` pack bytes for [packName] from CPU memory. */
    fun unloadKitPackImmKit(packName: String) {
        render.post {
            pendingKitImmKitPacks.remove(packName)
            pendingKitImmKitModules.entries.removeAll { it.value.packName == packName }
            engine?.unloadKitPackImmkit(packName)
        }
    }

    /** Parses the 32-byte IMKT v2 header and returns lightweight camelCase JSON metadata, or `""` on error. */
    fun parseImmKitV2HeaderJson(bytes: ByteArray): String = parseImmkitV2HeaderJson(bytes)

    /** Parses the IMKT v2 directory block from a prefix slice and returns lightweight camelCase JSON metadata, or `""` on error. */
    fun parseImmKitV2DirectoryJson(bytes: ByteArray): String = parseImmkitV2DirectoryJson(bytes)

    /** Decodes a single IMKT v2 module chunk (raw or deflate-raw) and uploads its GPU buffers. */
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
        val register: () -> Boolean = {
            val current = engine
            if (current == null) {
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
        }
        val ok = if (render.isOnRenderThread()) {
            register()
        } else if (!render.isRunning) {
            render.post { register() }
            true
        } else {
            var result = false
            render.runSync { result = register() }
            result
        }
        if (ok) requestFrame()
        return ok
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

    /** Uploads or replaces a single tile's pack-building kit instances and optional per-building pick spans. */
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

    /** Registers per-building kit pick spans for nearest-hit ray picking. */
    fun upsertKitPickSpans(
        key: String,
        tileLat: Double,
        tileLng: Double,
        buildingSpans: List<EndureBuildingPickSpan>,
    ) {
        val spans = buildingSpans.map { it.toFfi() }
        command { it.upsertKitPickSpans(key, tileLat, tileLng, spans) }
    }

    /** Removes kit pick spans for a tile. */
    fun removeKitPickSpans(key: String) {
        command { it.removeKitPickSpans(key) }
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

    /** Nearest-hit ray pick at device pixel coordinates `(screenX, screenY)`. */
    fun pick(screenX: Float, screenY: Float): FfiEndurePickResult? =
        queryEngine(null) { it.pick(screenX, screenY) }

    /** Coroutine nearest-hit ray pick returning Kotlin [EndurePickResult]. */
    suspend fun pickEndure(screenX: Float, screenY: Float): EndurePickResult? = suspendCancellableCoroutine { continuation ->
        val asked = render.isRunning && render.post {
            val hit = engine?.pick(screenX, screenY)?.toPublic()
            continuation.resume(hit)
        }
        if (!asked) continuation.resume(null)
    }

    /** Sets the highlighted procedural building seed (`0f` clears highlight). */
    fun setHighlightedBuildingSeed(seed: Float) {
        render.post {
            highlightedBuildingSeed = seed
            engine?.setHighlightedBuildingSeed(seed)
        }
        requestFrame()
    }

    /** Currently highlighted procedural building seed (`0f` = none). */
    fun highlightedBuildingSeed(): Float = queryEngine(0f) { it.highlightedBuildingSeed() }

    /** Total GPU memory currently used by the Endure world subsystem (bytes). */
    fun endureGpuBytes(): Long = queryEngine(0L) { it.endureGpuBytes().toLong() }

    /** Releases all dynamic Endure GPU resources. */
    fun clearEndureResources() {
        render.post { engine?.clearEndureResources() }
        requestFrame()
    }

    /** Returns true when dynamic weather, water, wind sway, active routes, or label fades require continuous redraws. */
    fun needsContinuousRedraw(): Boolean = queryEngine(false) { it.needsContinuousRedraw() }

    /** Returns true when ambient animated effects (water, clouds, wind, routes, location pulse) exist. */
    fun hasAmbientAnimation(): Boolean = queryEngine(false) { it.hasAmbientAnimation() }

    /** Total GPU frames rendered on this engine instance. */
    fun frameCount(): Long = queryEngine(0L) { it.frameCount().toLong() }

    /** Current 3-tier render-on-demand pacing state. */
    fun renderTier(): RenderDemandTier = currentRenderTier

    /** Whether a live Vulkan window surface is currently attached to the engine. */
    fun isSurfaceAttached(): Boolean = surfaceAttached && !isPaused

    /** Returns the active GPU backend identifier (`"vulkan"`), or `""` before engine init. */
    fun backendName(): String = queryEngine("") { it.backendName() }

    // ---- Phase 3B: 2D GPU Pins, Clustering, User Location, App Vector Layers, Raster & MVT Overlays, Camera & Presets ----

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

    /** Uploads a decoded RGBA8 tile directly into an external raster tile overlay. */
    fun upsertRasterOverlayTileRgba(
        overlayId: String,
        z: Int,
        x: Int,
        y: Int,
        width: Int,
        height: Int,
        rgba: ByteArray,
    ) {
        val copy = rgba.copyOf()
        render.post {
            engine?.upsertRasterOverlayTileRgba(
                overlayId,
                z.coerceIn(0, 255).toUByte(),
                x.coerceAtLeast(0).toUInt(),
                y.coerceAtLeast(0).toUInt(),
                width.coerceAtLeast(0).toUInt(),
                height.coerceAtLeast(0).toUInt(),
                copy,
            )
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

    /** Smoothly flies (or snaps when [durationSec] <= 0) to frame the geographic bounding box within the padded viewport. */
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
            endFlight(landed = false)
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

    /** Projects geographic `(lng, lat)` in degrees at [altitudeMeters] above local ground to device screen pixels `(x, y)`. */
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

    /** Hot-swaps the active map style, scene colors, and label visibility to a built-in Endure preset. */
    fun setEndureStylePreset(preset: FfiEndureStylePreset) {
        render.post {
            endureStylePreset = preset
            engine?.setEndureStylePreset(preset)
        }
        requestFrame()
    }

    private companion object {
        /** The drag zones' sizes, in points, as the Swift engine has them. */
        const val PITCH_ZONE_WIDTH = 88.0
        const val PITCH_ZONE_HEIGHT = 188.0
        const val ZOOM_ZONE_WIDTH = 132.0
        const val ZOOM_ZONE_HEIGHT = 240.0

        /** How far two fingers turn together before the map turns with them, radians. */
        const val ROTATION_SLOP = 0.06

        /** The gestures the tile grid may pick by, as the engine numbers them (`TileGridSelection.gesture`). */
        const val DEBUG_REPORTS_PER_SECOND = 4
        const val GRID_TAP = 0
        const val GRID_DOUBLE_TAP = 1
        const val GRID_LONG_PRESS = 2

        const val NANOS_PER_SECOND = 1.0e9

        /** `VelocityTracker.computeCurrentVelocity`'s unit: per second. */
        private const val MILLIS_PER_SECOND = 1000
        private const val DEFAULT_REFRESH_RATE = 60f

        /** How much sooner than the fades' interval their next frame is asked for: under a refresh of a 120 Hz screen. */
        const val FADE_FRAME_MARGIN_MILLIS = 4L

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
 * The thread the engine is commanded and the map drawn on, and what waits
 * for it. The thread runs while the view is in a window or keeps an
 * engine for one to come. What is posted with no thread waits for the
 * next, in its order, so a view taken out of a window and put into one
 * again misses nothing the app's code set meanwhile.
 */
private class RenderQueue {
    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private val waiting = ArrayList<Runnable>()

    val isRunning: Boolean
        @Synchronized get() = handler != null

    @Synchronized
    fun isOnRenderThread(): Boolean {
        val looper = thread?.looper ?: return false
        return Looper.myLooper() == looper
    }

    /** Executes [block] synchronously on the render thread when running, or inline if already on it. */
    fun runSync(block: () -> Unit) {
        if (isOnRenderThread()) {
            block()
            return
        }
        val activeHandler = synchronized(this) { handler } ?: return
        val done = CountDownLatch(1)
        val posted = activeHandler.post {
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

    @Synchronized
    fun start() {
        if (handler != null) return
        val started = HandlerThread("ImmersiveMapRender").apply { start() }
        val made = Handler(started.looper)
        thread = started
        handler = made
        waiting.forEach(made::post)
        waiting.clear()
    }

    /** Stops the thread when [idle] says so, asked under the lock `start` takes: a view back in a window keeps its thread. */
    @Synchronized
    fun stopIf(idle: () -> Boolean) {
        if (handler == null || !idle()) return
        thread?.quitSafely()
        thread = null
        handler = null
    }

    @Synchronized
    fun post(command: Runnable): Boolean {
        if (handler?.post(command) != true) waiting.add(command)
        return true
    }

    /** Runs [command] after [delayMillis], or with no thread not at all: what is delayed is the thread's own housekeeping. */
    @Synchronized
    fun postDelayed(command: Runnable, delayMillis: Long) {
        handler?.postDelayed(command, delayMillis)
    }

    @Synchronized
    fun removeCallbacks(command: Runnable) {
        handler?.removeCallbacks(command)
        waiting.remove(command)
    }
}
