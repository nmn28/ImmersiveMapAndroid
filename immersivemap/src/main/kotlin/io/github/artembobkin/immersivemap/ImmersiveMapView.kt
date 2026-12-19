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
import io.github.artembobkin.immersivemap.engine.MapEngineException
import io.github.artembobkin.immersivemap.engine.PathFollowBearing
import io.github.artembobkin.immersivemap.engine.PathFollowOptions
import io.github.artembobkin.immersivemap.engine.TileGridSelection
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
        val now = System.nanoTime() / NANOS_PER_SECOND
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
        val now = System.nanoTime() / NANOS_PER_SECOND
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
        val now = System.nanoTime() / NANOS_PER_SECOND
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
        val woke = System.nanoTime()
        engine?.let { engine ->
            // An animation moves the camera to the frame's time, and asks for the next frame while it goes on.
            val animating = engine.advanceAnimations(frameTimeNanos / NANOS_PER_SECOND)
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
            if (forcesFrames || animating) {
                // A moving camera is drawn at every refresh of the screen.
                requestFrame()
            } else if (engine.isFading()) {
                // The labels' fades with the camera at rest are drawn at their own rate: fewer frames, less power.
                requestFrame(if (engine.isFadingSlowly()) fadeFrameDelayMillis else 0L)
            } else if (engine.isLoading()) {
                // Tiles are on their way: a frame a little later takes in the ones that landed.
                requestFrame(LOADING_FRAME_DELAY_MILLIS)
            } else {
                // Nothing is on its way, and a tile that failed is asked for again only by a
                // frame: the one drawn when its pause is over. Without it the hole stays until
                // the next gesture.
                engine.retryAfterMillis()?.let { pause -> requestFrame(pause.coerceAtLeast(1L)) }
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
    private fun report(reason: String?) {
        main.post {
            if (error == reason) return@post
            error = reason
            invalidate()
            onError?.invoke(reason)
        }
    }

    /** The language of the device, which the names are written in where the style file names none. */
    private fun systemLanguage() = Locale.getDefault().toLanguageTag()

    /** The style file's bytes, null (and the reason shown) with no file or one that cannot be opened. Render thread. */
    private fun readStyle(): ByteArray? {
        val file = style
        if (file == null) {
            report("No style file: the map is drawn by an .imstyle file.")
            return null
        }
        return try {
            file.read(context)
        } catch (failure: ArchiveAssetException) {
            report(failure.message)
            null
        } catch (failure: IOException) {
            report("The style file could not be opened: ${failure.message}")
            null
        } catch (failure: MapEngineException) {
            // A modifier set what the file may not hold.
            report(failure.message)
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
                report(failure.message)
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
        if (parked) {
            // The engine that waited takes the surface, and the map is there with what it had.
            render.removeCallbacks(parkExpired)
            val waited = engine
            if (waited != null && waited.setWindow(NativeWindows.acquire(surface), surfaceWidth, surfaceHeight)) {
                parked = false
                givePending(waited)
                return
            }
            // A surface of another kind: the engine is made anew for it.
            destroyEngine()
        }
        val bytes = readStyle() ?: return
        // The engine takes over the window's reference, and releases it even when it cannot be made.
        val window = NativeWindows.acquire(surface)
        credits = null
        engine = try {
            if (window == 0L) {
                null
            } else {
                ImmersiveMapEngine(
                    window, context.cacheDir.absolutePath, surfaceWidth, surfaceHeight, density, bytes, systemLanguage(),
                    OverviewArchive.read(context), LabelImages.of(context), SystemFonts, TreeModels.read(context),
                )
            }
        } catch (failure: MapEngineException) {
            // The engine logged why; the reason stands in the map's place.
            report(failure.message)
            null
        }
        val made = engine ?: return
        report(null)
        readSettings(made)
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

    /** Gives an engine the camera and the padding the app's code set while there was none to take them. Render thread. */
    private fun givePending(engine: ImmersiveMapEngine) {
        pendingCamera?.let { camera ->
            engine.setCameraPosition(camera[0], camera[1], camera[2], camera[3], camera[4])
            pendingCamera = null
        }
        pendingPadding?.let { padding ->
            engine.setCameraPadding(padding.top, padding.left, padding.bottom, padding.right)
            pendingPadding = null
        }
    }

    /**
     * The surface is leaving: the engine lets go of it and is kept for
     * the time the settings give, or is destroyed where they give none.
     * Render thread.
     */
    private fun leaveSurface() {
        val engine = engine
        val keep = parkedTimeToLiveMillis
        if (engine == null || keep <= 0L || retired) {
            destroyEngine()
            return
        }
        if (parked) return
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        frameRequested = false
        engine.cancelAnimations()
        endFlight(landed = false)
        engine.leaveWindow()
        parked = true
        render.postDelayed(parkExpired, keep)
    }

    /** Destroys the engine, and stops its frames. Render thread. */
    private fun destroyEngine() {
        render.removeCallbacks(parkExpired)
        parked = false
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        frameRequested = false
        endFlight(landed = false)
        // The engine made in its place starts where this one looked.
        engine?.let { pendingCamera = it.cameraPosition().toDoubleArray() }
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

    /** Asks for one frame at the next vsync. Any thread. */
    fun requestFrame() = requestFrame(0L)

    /** Asks for one frame at the first vsync [delayMillis] from now. */
    private fun requestFrame(delayMillis: Long) {
        render.post {
            if (engine == null || parked) return@post
            val choreographer = Choreographer.getInstance()
            // A frame waiting a little for tiles gives way to one wanted at the next vsync: a drag
            // while tiles load is not held back by the wait.
            if (frameRequested && frameDelayed && delayMillis == 0L) {
                choreographer.removeFrameCallback(frameCallback)
                frameRequested = false
            }
            if (!frameRequested) {
                frameRequested = true
                frameDelayed = delayMillis > 0L
                // The render thread's own choreographer: the frame is drawn on this thread.
                choreographer.postFrameCallbackDelayed(frameCallback, delayMillis)
            }
        }
    }

    /** Puts the camera at a latitude and longitude in degrees, the bearing and the pitch in radians. */
    fun setCameraPosition(latitude: Double, longitude: Double, zoom: Double, bearing: Double = 0.0, pitch: Double = 0.0) {
        val camera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
        render.post {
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
        command { it.resize(width, height) }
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
        command { it.resize(width, height) }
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
        render.post {
            // A surface the settings have already turned away from is on its way out: no engine is made for it.
            if (transparent != drawsTransparent) return@post
            surface = arrived
            surfaceWidth = width
            surfaceHeight = height
            makeEngine()
        }
        requestFrame()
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

        /** A long press picks for the tile grid, when its settings say so, as the press is recognized. */
        override fun onLongPress(event: MotionEvent) {
            if (gridGesture() == GRID_LONG_PRESS) tapped(event, GRID_LONG_PRESS)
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
            val now = System.nanoTime() / NANOS_PER_SECOND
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
                    if (gesture == GRID_TAP) selectionHandler.tapBackground(x, y)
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
                    val now = System.nanoTime() / NANOS_PER_SECOND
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
                    val now = System.nanoTime() / NANOS_PER_SECOND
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
        // A touch takes the camera from its animation, where it is.
        if (event.actionMasked == MotionEvent.ACTION_DOWN) {
            command {
                it.cancelAnimations()
                endFlight(landed = false)
            }
            cameraController?.userInteractionBegan()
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
            val now = System.nanoTime() / NANOS_PER_SECOND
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
        val now = System.nanoTime() / NANOS_PER_SECOND
        if (translationY != 0.0) command { it.tiltByDrag(translationY, now) }
    }

    // ---- Endure Run 1 APIs ----

    fun setModelArchiveUrl(url: String?) {
        command { it.setModelArchive(url) }
    }

    fun setLandmarkArchiveUrl(url: String?) {
        command { it.setLandmarkArchive(url) }
    }

    fun setHiddenBuildingIds(ids: List<Long>) {
        val unsigned = ids.map { it.toULong() }
        command { it.setHiddenBuildingIds(unsigned) }
    }

    fun setEndureEnvironment(environment: EndureEnvironment) {
        val ffi = environment.toFfi()
        command { it.setEndureEnvironment(ffi) }
    }

    fun setProceduralBuildingTextures(
        paletteRgba: ByteArray,
        palW: Int,
        palH: Int,
        facadeRgba: ByteArray,
        facW: Int,
        facH: Int,
    ) {
        command {
            it.setProceduralBuildingTextures(
                paletteRgba,
                palW.toUInt(),
                palH.toUInt(),
                facadeRgba,
                facW.toUInt(),
                facH.toUInt(),
            )
        }
    }

    fun upsertProceduralBuildingTile(
        key: String,
        tileLat: Double,
        tileLng: Double,
        vertices: FloatArray,
        opaqueIndices: IntArray,
        contactIndices: IntArray,
        byteBudgetBytes: Long = 32L * 1024L * 1024L,
        buildingAnchors: FloatArray = FloatArray(0),
        buildingSpans: List<EndureBuildingPickSpan> = emptyList(),
    ) {
        val verts = vertices.toList()
        val opaque = opaqueIndices.map { it.toUInt() }
        val contact = contactIndices.map { it.toUInt() }
        val anchors = buildingAnchors.toList()
        val spans = buildingSpans.map { it.toFfi() }
        command {
            it.upsertProceduralBuildingTile(
                key,
                tileLat,
                tileLng,
                verts,
                opaque,
                contact,
                byteBudgetBytes.toULong(),
                anchors,
                spans,
            )
        }
    }

    fun removeProceduralBuildingTile(key: String) {
        command { it.removeProceduralBuildingTile(key) }
    }

    fun upsertKitPickSpans(
        key: String,
        tileLat: Double,
        tileLng: Double,
        buildingSpans: List<EndureBuildingPickSpan>,
    ) {
        val spans = buildingSpans.map { it.toFfi() }
        command { it.upsertKitPickSpans(key, tileLat, tileLng, spans) }
    }

    fun removeKitPickSpans(key: String) {
        command { it.removeKitPickSpans(key) }
    }

    /** Nearest-hit ray pick at device pixel coordinates `(screenX, screenY)`. */
    suspend fun pickEndure(screenX: Float, screenY: Float): EndurePickResult? = suspendCancellableCoroutine { continuation ->
        val asked = render.isRunning && render.post {
            val hit = engine?.pick(screenX, screenY)?.toPublic()
            continuation.resume(hit)
        }
        if (!asked) continuation.resume(null)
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
