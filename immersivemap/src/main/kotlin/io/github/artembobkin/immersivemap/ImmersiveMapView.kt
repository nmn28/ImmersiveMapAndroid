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
import android.view.Choreographer
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.VelocityTracker
import io.github.artembobkin.immersivemap.engine.ImmersiveMapEngine
import io.github.artembobkin.immersivemap.engine.MapEngineException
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
 * frame (a gesture, a camera command, the surface changing), and then one
 * frame is drawn at the display's next vsync. A change that should show
 * must call [requestFrame].
 *
 * Every setting of the map is a style file's ([styleFile]): the view holds
 * no value of its own, and with no file, or one that cannot be read, it
 * shows why in the map's place.
 */
class ImmersiveMapView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    SurfaceView(context, attrs), SurfaceHolder.Callback {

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

    /** Runtime overrides preserved across engine creations. Render thread only. */
    private var tileAddresses: TileSourceConfig? = null
    private var terrainSource: TileSourceConfig? = null
    private var groundReliefEnabled: Boolean? = null
    private var modelArchiveUrl: String? = null
    private var hasModelArchiveOverride = false
    private val pendingSkinnedModels = LinkedHashMap<String, PendingSkinnedModel>()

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

    private val frameCallback = Choreographer.FrameCallback { frameTimeNanos ->
        frameRequested = false
        engine?.let { engine ->
            // An animation moves the camera to the frame's time, and asks for the next frame while it goes on.
            val animating = engine.advanceAnimations(frameTimeNanos / NANOS_PER_SECOND)
            val tiles = engine.render()
            onFrame?.let { listener -> post { listener(tiles) } }
            val reliefRevision = engine.reliefRevision()
            if (reliefRevision > lastReliefRevision) {
                lastReliefRevision = reliefRevision
                post { onReliefLoaded?.invoke() }
            }
            val now = engine.visibleCredits()
            if (now != credits) {
                credits = now
                post { onCredits?.invoke(now) }
            }
            // A camera animation or a label fade goes on at the next vsync.
            if (animating || engine.isFading()) {
                requestFrame()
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
        report(null)
        val reliefEnabled = groundReliefEnabled
        if (reliefEnabled != null && (terrainConfig == null || !reliefEnabled)) {
            made.setGroundReliefEnabled(reliefEnabled)
        }
        if (hasModelArchiveOverride) {
            made.setModelArchive(modelArchiveUrl)
        }
        lastReliefRevision = made.reliefRevision()
        pendingCamera?.let { camera ->
            made.setCameraPosition(camera[0], camera[1], camera[2], camera[3], camera[4])
            pendingCamera = null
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
    }

    /** Destroys the engine, and stops its frames. Render thread. */
    private fun destroyEngine() {
        Choreographer.getInstance().removeFrameCallback(frameCallback)
        frameRequested = false
        engine?.close()
        engine = null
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

    /** Asks for one frame at the next vsync. Any thread. */
    fun requestFrame() = requestFrame(0L)

    /** Asks for one frame at the first vsync [delayMillis] from now. */
    private fun requestFrame(delayMillis: Long) {
        render.post {
            if (engine == null) return@post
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
     * Bilinearly samples terrain elevation in metres at `(longitude, latitude)`
     * from the finest loaded relief tile, or null if no relief tile covers the point yet.
     */
    fun elevation(longitude: Double, latitude: Double): Double? {
        if (Looper.myLooper() == renderThread.looper) {
            return engine?.elevation(longitude, latitude)?.toDouble()
        }
        var result: Double? = null
        val done = CountDownLatch(1)
        val posted = render.post {
            try {
                result = engine?.elevation(longitude, latitude)?.toDouble()
            } finally {
                done.countDown()
            }
        }
        if (!posted) return null
        try {
            done.await()
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        return result
    }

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
        render.post {
            val current = engine
            if (current == null) {
                pendingSkinnedModels[id] = PendingSkinnedModel(
                    id = id,
                    glbBytes = glbBytes,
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
                    current.setSkinnedModelFromGlb(id, glbBytes, longitude, latitude, altitudeM, bearingDeg, scale)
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

    /** Runs a call on the render thread against the engine, when there is one, and asks for a frame. */
    private fun command(call: (ImmersiveMapEngine) -> Unit) {
        render.post { engine?.let(call) }
        requestFrame()
    }

    // The surface

    override fun surfaceCreated(holder: SurfaceHolder) {
        val surface = holder.surface
        val (width, height) = holder.surfaceFrame.let { it.width() to it.height() }
        render.post {
            this.surface = surface
            surfaceWidth = width
            surfaceHeight = height
            makeEngine()
        }
        requestFrame()
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        command { it.resize(width, height) }
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        // The surface is gone when this returns: the engine that draws to it is destroyed first.
        val done = CountDownLatch(1)
        render.post {
            destroyEngine()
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
        renderThread.quitSafely()
    }

    // The gestures

    private val drag = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(event: MotionEvent): Boolean {
            scrolledSinceDown = false
            return true
        }

        /** The second tap's release flies one level in toward it, as on the web, unless the finger dragged. */
        override fun onDoubleTapEvent(event: MotionEvent): Boolean {
            if (event.actionMasked == MotionEvent.ACTION_UP && !scrolledSinceDown) {
                val (x, y) = event.x / density.toDouble() to event.y / density.toDouble()
                val now = System.nanoTime() / NANOS_PER_SECOND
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
        // A touch takes the camera from its animation, where it is.
        if (event.actionMasked == MotionEvent.ACTION_DOWN) {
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

        /** The reason the map is not drawn, in its place: grey words on near black. */
        const val ERROR_BACKGROUND_COLOR = 0xFF101010.toInt()
        const val ERROR_TEXT_COLOR = 0xFFB0B0B0.toInt()
        const val ERROR_TEXT_SIZE_POINTS = 14f
    }
}
