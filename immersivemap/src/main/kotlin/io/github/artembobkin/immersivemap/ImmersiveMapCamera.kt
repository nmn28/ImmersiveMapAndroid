// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.graphics.PointF
import android.os.Handler
import android.os.Looper
import io.github.artembobkin.immersivemap.engine.cameraFittingRegion
import io.github.artembobkin.immersivemap.engine.groundMetersPerPoint
import io.github.artembobkin.immersivemap.engine.groundZoom
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

/** Where the camera stands: the place it looks at in degrees, its zoom, and its bearing and pitch in radians. */
data class ImmersiveMapCameraPosition(
    val latitudeDegrees: Double,
    val longitudeDegrees: Double,
    val zoom: Double,
    val bearing: Float = 0f,
    val pitch: Float = 0f,
) {
    companion object {
        /**
         * How many metres of ground one dp of the map's view spans at the
         * point the camera looks at, for a zoom and a latitude: the scale
         * across the view through its centre, which a bearing and a pitch
         * do not change. It goes by the view's height, in dp, alone.
         *
         * The answer is the flat map's. The globe has the same scale from
         * zoom 4 on, and below that shows more ground than this away from
         * the equator. [globeRadiusScale] is the map's own, the
         * `presentation.globeRadiusScale` of its style file, 0.14 in the
         * day's and the night's. [ImmersiveMapCameraSnapshot.metersPerDp]
         * is the scale of the map on screen, with nothing to give.
         */
        fun metersPerDp(zoom: Double, latitudeDegrees: Double, viewHeightDp: Double, globeRadiusScale: Double): Double =
            groundMetersPerPoint(zoom, latitudeDegrees, viewHeightDp, globeRadiusScale)

        /**
         * The zoom at which one dp of the map's view spans [metersPerDp]
         * of ground at a latitude, the other way round. Null for a scale
         * or a height that is not positive. The zoom is not held to the
         * map's range of zooms.
         */
        fun zoom(metersPerDp: Double, latitudeDegrees: Double, viewHeightDp: Double, globeRadiusScale: Double): Double? =
            groundZoom(metersPerDp, latitudeDegrees, viewHeightDp, globeRadiusScale)

        /**
         * The camera over [center] at the zoom that fits a circle of
         * [radiusMeters] around it into a view of [viewWidthDp] by
         * [viewHeightDp], inset by [padding]. Null for a radius that is
         * not positive and for a view the padding leaves nothing of.
         *
         * The fit is that of a camera looking straight down. A pitch is
         * carried into the position as given, and the circle then fits
         * the view's width, its far side drawn smaller and its near side
         * larger. To keep the user from zooming out past the circle, give
         * the position's zoom to the settings' range of zooms.
         */
        fun fitting(
            center: GeoCoordinate,
            radiusMeters: Double,
            viewWidthDp: Double,
            viewHeightDp: Double,
            padding: ImmersiveMapCameraPadding = ImmersiveMapCameraPadding.zero,
            bearing: Float = 0f,
            pitch: Float = 0f,
            globeRadiusScale: Double,
        ): ImmersiveMapCameraPosition? {
            val side = min(padding.insetWidth(viewWidthDp), padding.insetHeight(viewHeightDp))
            if (!(radiusMeters > 0.0) || !radiusMeters.isFinite() || !(side > 0.0)) return null
            val zoom = zoom(2.0 * radiusMeters / side, center.latitude, viewHeightDp, globeRadiusScale) ?: return null
            return ImmersiveMapCameraPosition(center.latitude, center.longitude, zoom, bearing, pitch)
        }

        /**
         * The camera over the middle of the region between [southWest]
         * and [northEast] at the zoom that fits it into a view of
         * [viewWidthDp] by [viewHeightDp], inset by [padding]. A west
         * longitude greater than the east one spans the antimeridian, as
         * in the camera's bounds. Null for a view the padding leaves
         * nothing of. A region that is a single point gives the zoom of a
         * region a metre across.
         *
         * The region is the Mercator rectangle of the two corners, and
         * the fit is that of the flat map seen from straight above at
         * [bearing]: a turned camera fits the turned rectangle. A pitch
         * is carried into the position as given.
         */
        fun fitting(
            southWest: GeoCoordinate,
            northEast: GeoCoordinate,
            viewWidthDp: Double,
            viewHeightDp: Double,
            padding: ImmersiveMapCameraPadding = ImmersiveMapCameraPadding.zero,
            bearing: Float = 0f,
            pitch: Float = 0f,
            globeRadiusScale: Double,
        ): ImmersiveMapCameraPosition? {
            val fit = cameraFittingRegion(
                southWest.latitude, southWest.longitude, northEast.latitude, northEast.longitude,
                padding.insetWidth(viewWidthDp), padding.insetHeight(viewHeightDp), viewHeightDp, bearing.toDouble(), globeRadiusScale,
            ) ?: return null
            return ImmersiveMapCameraPosition(fit[0], fit[1], fit[2], bearing, pitch)
        }
    }
}

/**
 * The part of the map's view the camera leaves out when it centres, dp
 * from its edges: what a sheet, a bar or a panel of the app covers. The
 * point the camera looks at is drawn at the middle of what is left
 * ([ImmersiveMapSettings.cameraPadding]), and a fit keeps within it
 * ([ImmersiveMapCameraPosition.fitting]). The whole view is still drawn.
 */
data class ImmersiveMapCameraPadding(val top: Double = 0.0, val left: Double = 0.0, val bottom: Double = 0.0, val right: Double = 0.0) {
    internal fun insetWidth(width: Double) = max(width - left - right, 0.0)

    internal fun insetHeight(height: Double) = max(height - top - bottom, 0.0)

    companion object {
        val zero = ImmersiveMapCameraPadding()
    }
}

/**
 * The camera as a frame drew it
 * ([ImmersiveMapCameraController.currentCameraSnapshot]): where it
 * stands, and how far the settings let it turn and tilt there. The limits
 * are those of its zoom and its surface: on the globe a low zoom holds
 * the camera upright.
 */
data class ImmersiveMapCameraSnapshot(
    val position: ImmersiveMapCameraPosition,
    /** How far from north the camera may turn either way, in radians: pi when it turns freely. */
    val maximumAbsoluteBearing: Float,
    /** The pitches the camera may take, in radians. */
    val minimumPitch: Float,
    val maximumPitch: Float,
    /** Whether the map under the camera is the globe, and not the flat map. */
    val isSphericalSurfaceActive: Boolean,
    /**
     * The zoom the map is planned by: the zoom of the tiles, the rings and
     * the relief's thresholds. It moves only with a zoom set on purpose, a
     * gesture or a position, while the position's zoom, the camera's own,
     * also follows the ground relief under the point the camera looks at
     * through a drag. Equal to it off the relief.
     */
    val planningZoom: Double,
    /**
     * How many metres of ground one dp of the map's view spans at the
     * point the camera looks at, on the globe and on the flat map alike.
     * Null while the view has no size.
     */
    val metersPerDp: Double?,
    /** The globe's size on the screen, which [ImmersiveMapCameraPosition.fitting] asks for. */
    val globeRadiusScale: Double,
    /** The camera's padding as the frame drew it: through a flight, the padding of the moment. */
    val padding: ImmersiveMapCameraPadding = ImmersiveMapCameraPadding.zero,
) {
    /** A position with its bearing and its pitch held to what the camera may take. */
    fun clampedPosition(position: ImmersiveMapCameraPosition): ImmersiveMapCameraPosition {
        // The bearing between minus pi and pi first, as the camera holds it.
        val turn = (position.bearing.toDouble() + PI).mod(2.0 * PI) - PI
        return position.copy(
            bearing = turn.toFloat().coerceIn(-maximumAbsoluteBearing, maximumAbsoluteBearing),
            pitch = position.pitch.coerceIn(minimumPitch, maximumPitch),
        )
    }
}

/**
 * A path over the ground: its waypoints joined by great circles (the
 * Swift `ImmersiveMapGeoPath`). The altitudes are of what flies along it,
 * a model: [baseAltitudeMeters] all the way, and [peakAltitudeMeters]
 * more at the middle of it, risen to and come down from as an arc. The
 * camera travels over the ground under it.
 */
data class ImmersiveMapGeoPath(val waypoints: List<GeoCoordinate>, val baseAltitudeMeters: Double = 0.0, val peakAltitudeMeters: Double = 0.0) {
    constructor(from: GeoCoordinate, to: GeoCoordinate, baseAltitudeMeters: Double = 0.0, peakAltitudeMeters: Double = 0.0) :
        this(listOf(from, to), baseAltitudeMeters, peakAltitudeMeters)

    /** The altitude a share of the way along the path, from 0 to 1. */
    fun altitudeMeters(atFraction: Double): Double =
        if (peakAltitudeMeters == 0.0) baseAltitudeMeters else baseAltitudeMeters + peakAltitudeMeters * sin(PI * atFraction.coerceIn(0.0, 1.0))
}

/** How the way along a path runs with the time. */
enum class ImmersiveMapPathAnimationCurve {
    /** Evenly. */
    LINEAR,

    /** Fast at first and slowing into the end. */
    EASE_OUT,
}

/**
 * How the camera travels along a path ([ImmersiveMapCameraController.follow]).
 * [zoom] and [pitch], in radians, are what the camera eases to on the
 * way, and null keeps the camera's own, which the app may then change
 * while the camera travels. [smoothingHalfLife] is the seconds in which
 * the camera closes half the gap to its point of the path: zero keeps it
 * on the point, which reads as rigid on a path with corners.
 */
data class ImmersiveMapCameraFollowOptions(
    val zoom: Double? = null,
    val pitch: Float? = null,
    val bearing: Bearing = Bearing.Course,
    val smoothingHalfLife: Double = 0.35,
) {
    /** Where the camera looks while it travels. */
    sealed class Bearing {
        /** Turned to the path, so the way it goes points up the screen, as far as the settings let the camera turn. */
        data object Course : Bearing()

        /** The bearing the camera has. */
        data object Unchanged : Bearing()

        /** A bearing of its own, clockwise from north, in radians. */
        data class Fixed(val radians: Float) : Bearing()
    }

    companion object {
        val default = ImmersiveMapCameraFollowOptions()
    }
}

/** The line a flight of the camera takes over the Earth. */
enum class ImmersiveMapCameraFlightRouteStyle {
    /** The great circle on the globe and where the flight starts or lands on it, the plane's straight line otherwise. */
    AUTOMATIC,
    MERCATOR_SHORTEST_PATH,
    GREAT_CIRCLE,
}

/** How a flight's zoom goes from the start's to the target's. */
enum class ImmersiveMapCameraFlightAltitudeStyle {
    DIRECT,

    /** Up first, the farther the target the higher, most of the way from above, then down to the target. */
    OVERVIEW_FIRST,
}

/** How the camera flies ([ImmersiveMapCameraController.fly]). */
data class ImmersiveMapCameraFlightOptions(
    val duration: Duration = 1.35.seconds,
    val routeStyle: ImmersiveMapCameraFlightRouteStyle = ImmersiveMapCameraFlightRouteStyle.AUTOMATIC,
    val altitudeStyle: ImmersiveMapCameraFlightAltitudeStyle = ImmersiveMapCameraFlightAltitudeStyle.DIRECT,
) {
    companion object {
        val default = ImmersiveMapCameraFlightOptions()
    }
}

/**
 * The camera of a map, moved from the app's code (the Swift engine's
 * `ImmersiveMapCameraController`): an app keeps one and gives it to the map
 * ([ImmersiveMap]'s `camera`, [ImmersiveMapView.cameraController]). A
 * command given before the map is on screen is kept and applied when it
 * is. The callbacks come on the main thread.
 *
 *     val camera = remember { ImmersiveMapCameraController() }
 *     ImmersiveMap(settings, camera = camera)
 *     camera.fly(ImmersiveMapCameraPosition(48.8584, 2.2945, zoom = 16.0))
 */
class ImmersiveMapCameraController {
    /** Called when a finger comes down on the map: the user takes the camera, and a flight ends where it is. */
    var onUserInteractionBegan: (() -> Unit)? = null

    /** Called after a frame in which the camera stood elsewhere than in the frame before. */
    var onCameraPositionChanged: ((ImmersiveMapCameraPosition) -> Unit)? = null

    /**
     * Called after a frame in which the camera, its limits, its surface
     * or the scale of its ground were other than in the frame before:
     * what a compass, a scale bar or the app's own camera controls show.
     */
    var onCameraSnapshotChanged: ((ImmersiveMapCameraSnapshot) -> Unit)? = null

    private val main = Handler(Looper.getMainLooper())
    @Volatile
    private var view: ImmersiveMapView? = null
    private val pending = ArrayList<(ImmersiveMapView) -> Unit>()

    @Volatile
    private var position: ImmersiveMapCameraPosition? = null

    @Volatile
    private var snapshot: ImmersiveMapCameraSnapshot? = null

    /** Who else hears a finger come down, beside the app's callback: a tour, which ends there. Main thread. */
    private val interactionObservers = ArrayList<() -> Unit>()

    internal fun addUserInteractionObserver(observer: () -> Unit) {
        interactionObservers.add(observer)
    }

    internal fun removeUserInteractionObserver(observer: () -> Unit) {
        interactionObservers.remove(observer)
    }

    /** A finger came down on the map. Main thread. */
    internal fun userInteractionBegan() {
        onUserInteractionBegan?.invoke()
        // A copy: an observer takes itself off the list as it is told.
        interactionObservers.toList().forEach { it() }
    }

    /** What the map's own camera controls hear the camera by, beside the app's callback. Main thread. */
    internal var controlsListener: ((ImmersiveMapCameraSnapshot) -> Unit)? = null

    /**
     * Puts the camera at a position at once. [padding] sets the camera's
     * padding with it, and null leaves the padding as it is.
     */
    fun jump(position: ImmersiveMapCameraPosition, padding: ImmersiveMapCameraPadding? = null) {
        this.position = position
        command { it.jump(position, padding) }
    }

    /**
     * Flies the camera to a position. [padding] is the camera's padding
     * the flight ends with, eased to on the flight's own curve, and null
     * leaves the padding as it is. A flight to the position the camera
     * already has, with another padding, moves the picture alone: a sheet
     * coming up over the map. [completion] is called once, on the main
     * thread: with true when the flight landed, with false when another
     * camera command, [cancelFlight] or the user's finger ended it, in
     * which case the padding stays where the flight left it.
     */
    fun fly(
        position: ImmersiveMapCameraPosition,
        padding: ImmersiveMapCameraPadding? = null,
        options: ImmersiveMapCameraFlightOptions = ImmersiveMapCameraFlightOptions.default,
        completion: ((landed: Boolean) -> Unit)? = null,
    ) = command { it.fly(position, padding, options, completion) }

    /** Ends the flight where the camera is. */
    fun cancelFlight() = command { it.cancelFlight() }

    /**
     * Travels the camera along [path] over [duration]. The camera keeps
     * the zoom and the pitch it has unless [options] name them, so the app
     * may zoom while the camera travels, and turns to the path's course.
     * It trails its point of the path by a half life, which rounds the
     * path's corners. [completion] is called once, on the main thread:
     * with true when the travel ran out, with false when another camera
     * command, [cancelFollow] or the user's finger ended it, or when the
     * path goes nowhere.
     */
    fun follow(
        path: ImmersiveMapGeoPath,
        duration: Duration,
        curve: ImmersiveMapPathAnimationCurve = ImmersiveMapPathAnimationCurve.EASE_OUT,
        options: ImmersiveMapCameraFollowOptions = ImmersiveMapCameraFollowOptions.default,
        completion: ((ranOut: Boolean) -> Unit)? = null,
    ) = command { it.follow(path, duration, curve, options, completion) }

    /**
     * Turns and tilts the camera towards a bearing and a pitch, in
     * radians, a share of the way every frame: what a control held or
     * dragged on screen gives, where a jump would snap. A flight ends.
     */
    fun setCameraAngleTarget(bearingRadians: Float, pitchRadians: Float) = command { it.setCameraAngleTarget(bearingRadians, pitchRadians) }

    /** Ends the travel along a path where the camera is. */
    fun cancelFollow() = command { it.cancelFlight() }

    /** Where the camera stood in the last frame, or was last put: null before either. */
    fun currentCameraPosition(): ImmersiveMapCameraPosition? = position

    /** The camera as the last frame drew it, with its limits: null before the map's first frame. */
    fun currentCameraSnapshot(): ImmersiveMapCameraSnapshot? = snapshot

    /**
     * The coordinate under a point of the map's view, pixels from its top
     * left: a tap's place, or the view's centre where a reticle stands.
     * Null where the point is not on the map, with no map, and before the
     * map's first frame. The answer is by the frame last drawn: a jump
     * shows in it after the next one.
     */
    fun coordinateAt(x: Float, y: Float): GeoCoordinate? = view?.coordinateAt(x, y)

    /** The point of the map's view a coordinate is drawn at, the other way round, with the same limits. */
    fun pointFor(coordinate: GeoCoordinate): PointF? = view?.pointFor(coordinate)

    /** Gives a command to the map on the main thread, or keeps it for the map to come. */
    private fun command(command: (ImmersiveMapView) -> Unit) {
        if (Looper.myLooper() != main.looper) {
            main.post { command(command) }
            return
        }
        view?.let(command) ?: pending.add(command)
    }

    /** The map the controller moves from now on: it takes the commands kept for it. Main thread. */
    internal fun attach(view: ImmersiveMapView) {
        this.view = view
        pending.forEach { it(view) }
        pending.clear()
    }

    internal fun detach(view: ImmersiveMapView) {
        if (this.view === view) this.view = null
    }

    /** A frame drew the camera at another position. Main thread. */
    internal fun moved(snapshot: ImmersiveMapCameraSnapshot) {
        val moved = snapshot.position != position
        position = snapshot.position
        this.snapshot = snapshot
        if (moved) onCameraPositionChanged?.invoke(snapshot.position)
        onCameraSnapshotChanged?.invoke(snapshot)
        controlsListener?.invoke(snapshot)
    }
}
