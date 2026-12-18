// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import io.github.artembobkin.immersivemap.engine.EngineModelFiles
import io.github.artembobkin.immersivemap.engine.EngineSceneModel
import io.github.artembobkin.immersivemap.engine.EngineSceneModelFlight
import io.github.artembobkin.immersivemap.engine.EngineSceneModelFlightEnd
import io.github.artembobkin.immersivemap.engine.EngineSceneModelTurn
import io.github.artembobkin.immersivemap.engine.sceneModelPathEnd
import java.io.File
import java.io.IOException

/**
 * A 3D model standing at a coordinate of the map (the Swift engine's
 * `ImmersiveMapSceneModel`): a glTF 2.0 file (`.gltf` with its files beside
 * it, or `.glb`) or a Wavefront OBJ with its MTL. Drawn in the map's world,
 * on the flat map, the globe and the turn between them, lit and shadowed as
 * the map's buildings are. Sized in metres of the ground with the Web
 * Mercator convention: with the map around it the model grows by
 * 1/cos(latitude) toward the poles.
 */
data class ImmersiveMapSceneModel(
    /** What tells it from the map's other models: from zero up to 2^53. */
    val id: Long,
    val source: Source,
    val coordinate: GeoCoordinate,
    /** How far above the map's surface it stands, along the local up, in metres. */
    val altitudeMeters: Double = 0.0,
    /** Its turn about the local up, clockwise from north, in degrees. */
    val headingDegrees: Double = 0.0,
    /** Its turn about the local east, in degrees. */
    val pitchDegrees: Double = 0.0,
    /** Its turn about its own forward axis, in degrees. */
    val rollDegrees: Double = 0.0,
    /** A multiplier over metres: a unit of the file is shown as a metre. */
    val scale: Double = 1.0,
    /** With a value, the model is resized so the longest edge of its bounding box spans this many metres, before [scale]. */
    val fitDiameterMeters: Double? = null,
    /**
     * Whether the model cuts into the ground where it stands. A model sunk
     * below the surface (a negative [altitudeMeters]) would otherwise show
     * its underground part through the ground from every side. With this
     * on, the part below the surface is shown only where it is seen
     * through the model's own outline on the ground, as if the ground were
     * dug out under the model and left whole around it: an open pit, a
     * sunken court, a half-buried hall.
     */
    val cutsIntoGround: Boolean = false,
) {
    init {
        require(id in 0..MAXIMUM_ID) { "a scene model's id is from 0 to 2^53: $id" }
    }

    /**
     * Where a model's file is. The engine fetches nothing: a source is a
     * file of the app's assets, a file of the device, or a content URI.
     * Models of one source share one mesh in memory.
     */
    class Source private constructor(internal val path: String) {
        override fun equals(other: Any?) = other is Source && path == other.path

        override fun hashCode() = path.hashCode()

        override fun toString() = "Source($path)"

        companion object {
            /** A file of the app's assets, such as `models/tower.glb`. The files it names are read beside it. */
            fun asset(path: String) = Source(ASSET_PREFIX + path.trimStart('/'))

            /** A file of the device, such as one the app downloaded. */
            fun file(file: File) = Source(file.absolutePath)

            /** A `content:` or `file:` URI. A model behind a content URI is one file: a `.glb`. */
            fun uri(uri: Uri) = Source(if (uri.scheme == "file") uri.path.orEmpty() else uri.toString())
        }
    }

    internal fun engineModel() = EngineSceneModel(
        id = id.toULong(),
        source = source.path,
        latitude = coordinate.latitude,
        longitude = coordinate.longitude,
        altitudeMeters = altitudeMeters,
        headingDegrees = headingDegrees,
        pitchDegrees = pitchDegrees,
        rollDegrees = rollDegrees,
        scale = scale,
        fitDiameterMeters = fitDiameterMeters,
        cutsIntoGround = cutsIntoGround,
    )

    internal companion object {
        const val MAXIMUM_ID = 1L shl 53
        const val ASSET_PREFIX = "asset:/"
    }
}

/**
 * A tap on a 3D model. It comes for every tap that lands on the model,
 * selected or not, a second tap on a selected model among them.
 */
data class ImmersiveMapSceneModelTapEvent(
    /** The model as the controller had it when it was tapped. */
    val model: ImmersiveMapSceneModel,
    /**
     * Where the model was drawn when it was tapped. During a flight along
     * a path this is the point the model had reached, while the model's
     * own coordinate is already the path's end.
     */
    val coordinate: GeoCoordinate,
    /** Where the finger was in the view, pixels from its top left corner. */
    val screenX: Float,
    val screenY: Float,
)

/**
 * The 3D models of a map (the Swift engine's
 * `ImmersiveMapSceneModelsController`): an app keeps one, gives it to the
 * map ([ImmersiveMap]'s `sceneModels`, [ImmersiveMapView.sceneModels]) and
 * changes the models through it, from any thread. One map shows a
 * controller's models at a time.
 *
 *     val models = remember { ImmersiveMapSceneModelsController() }
 *     ImmersiveMap(settings, sceneModels = models, onSceneModelTap = { tap -> models.setScale(tap.model.id, 2.0) })
 *     models.add(ImmersiveMapSceneModel(id = 1, ImmersiveMapSceneModel.Source.asset("models/tower.glb"), GeoCoordinate(55.75, 37.62)))
 */
class ImmersiveMapSceneModelsController {
    private class Flight(val generation: Long, val path: ImmersiveMapGeoPath, val duration: Double, val curve: ImmersiveMapPathAnimationCurve, val appliesHeading: Boolean, val appliesPitch: Boolean)

    private class Completion(val generation: Long, val call: (Boolean) -> Unit)

    /** What the engine takes of a change: the models, and what was asked of them since it last took them. */
    internal class Snapshot(val models: List<EngineSceneModel>, val turns: List<EngineSceneModelTurn>, val flights: List<EngineSceneModelFlight>, val cancelled: List<ULong>)

    private val lock = Any()
    private val modelsById = LinkedHashMap<Long, ImmersiveMapSceneModel>()

    /** The seconds each changed model takes to its new orientation, scale and altitude, until the engine has them. */
    private val turnDurationsById = HashMap<Long, Double>()

    /** The flights asked for, until the engine has them. */
    private val flightsById = HashMap<Long, Flight>()
    private val cancelledIds = HashSet<Long>()
    private val completionsById = HashMap<Long, Completion>()

    /**
     * A model as it was before [animate] moved it to the path's end, kept
     * until the engine has the flight: cancelling before then leaves the
     * model where it was.
     */
    private val modelsBeforeFlightById = HashMap<Long, ImmersiveMapSceneModel>()
    private var flightGeneration = 0L

    @Volatile
    private var listener: (() -> Unit)? = null
    private val main = Handler(Looper.getMainLooper())

    fun add(model: ImmersiveMapSceneModel) = upsert(listOf(model))

    fun add(models: List<ImmersiveMapSceneModel>) = upsert(models)

    /**
     * These models and no others. A model the map had takes what changed
     * of it at once, and glides to a new coordinate.
     */
    fun set(models: List<ImmersiveMapSceneModel>) {
        val dropped = synchronized(lock) {
            val ids = models.mapTo(HashSet()) { it.id }
            modelsById.clear()
            models.associateByTo(modelsById) { it.id }
            turnDurationsById.clear()
            flightsById.keys.retainAll(ids)
            cancelledIds.retainAll(ids)
            modelsBeforeFlightById.keys.retainAll(ids)
            completionsById.keys.filter { it !in ids }.mapNotNull { completionsById.remove(it)?.call }
        }
        dropped.forEach { deliver(it, false) }
        notifyChanged()
    }

    /** Adds the models, each in the place of the model of its id when the map has one. */
    fun upsert(models: List<ImmersiveMapSceneModel>) {
        synchronized(lock) { models.forEach { modelsById[it.id] = it } }
        notifyChanged()
    }

    /** The model glides to another coordinate along the great circle, the longer the way the longer it takes. */
    fun move(id: Long, coordinate: GeoCoordinate) {
        synchronized(lock) {
            val model = modelsById[id] ?: return
            modelsById[id] = model.copy(coordinate = coordinate)
        }
        notifyChanged()
    }

    fun move(id: Long, latitude: Double, longitude: Double) = move(id, GeoCoordinate(latitude, longitude))

    /**
     * Turns a model, a null leaving that angle as it is. The model turns
     * the short way round over [duration] seconds.
     */
    fun setOrientation(id: Long, headingDegrees: Double? = null, pitchDegrees: Double? = null, rollDegrees: Double? = null, duration: Double = 0.3) = turn(id, duration) {
        it.copy(headingDegrees = headingDegrees ?: it.headingDegrees, pitchDegrees = pitchDegrees ?: it.pitchDegrees, rollDegrees = rollDegrees ?: it.rollDegrees)
    }

    fun setScale(id: Long, scale: Double, duration: Double = 0.3) = turn(id, duration) { it.copy(scale = scale) }

    fun setAltitude(id: Long, meters: Double, duration: Double = 0.3) = turn(id, duration) { it.copy(altitudeMeters = meters) }

    /**
     * Flies the model along [path] over [duration] seconds. While it flies
     * the path has the model's coordinate, its altitude and, with
     * [appliesHeading] and [appliesPitch], its heading and pitch: [move],
     * [setAltitude] and [setOrientation] of that model are left out until
     * the flight ends, and do not come back then. The rest, [setScale]
     * among it, still applies.
     *
     * [completion] is called once on the main thread: with true when the
     * model reached the path's end, with false when another flight took
     * its place, when it was cancelled, and when the model was removed,
     * the map went away or its engine was made anew.
     */
    fun animate(
        id: Long,
        path: ImmersiveMapGeoPath,
        duration: Double,
        curve: ImmersiveMapPathAnimationCurve = ImmersiveMapPathAnimationCurve.EASE_OUT,
        appliesHeading: Boolean = true,
        appliesPitch: Boolean = true,
        completion: ((Boolean) -> Unit)? = null,
    ) {
        val end = sceneModelPathEnd(path.waypoints.flatMap { listOf(it.latitude, it.longitude) }, path.baseAltitudeMeters, path.peakAltitudeMeters)
        var superseded: ((Boolean) -> Unit)? = null
        val flies = synchronized(lock) {
            superseded = completionsById.remove(id)?.call
            val model = modelsById[id]
            if (model == null || end == null) return@synchronized false
            flightGeneration += 1
            modelsBeforeFlightById.getOrPut(id) { model }
            // The model is at the path's end from now: when the flight is over it settles into what is kept here.
            modelsById[id] = model.copy(
                coordinate = GeoCoordinate(end[0], end[1]),
                altitudeMeters = end[2],
                headingDegrees = if (appliesHeading) end[3] else model.headingDegrees,
                pitchDegrees = if (appliesPitch) end[4] else model.pitchDegrees,
            )
            flightsById[id] = Flight(flightGeneration, path, duration, curve, appliesHeading, appliesPitch)
            cancelledIds.remove(id)
            if (completion != null) completionsById[id] = Completion(flightGeneration, completion)
            true
        }
        deliver(superseded, false)
        if (flies) notifyChanged() else deliver(completion, false)
    }

    /** Stops a model's flight along a path where it got to. The flight's completion is called with false. */
    fun cancelPathAnimation(id: Long) {
        var completion: ((Boolean) -> Unit)? = null
        val changed = synchronized(lock) {
            completion = completionsById.remove(id)?.call
            // A flight the engine never had is undone here: nothing moved, and the model is as it was before it.
            val before = modelsBeforeFlightById.remove(id)
            if (flightsById.remove(id) != null) {
                before?.let { modelsById[id] = it }
                true
            } else if (id in modelsById) {
                cancelledIds += id
                true
            } else {
                false
            }
        }
        deliver(completion, false)
        if (changed) notifyChanged()
    }

    fun remove(ids: List<Long>) {
        val dropped = synchronized(lock) {
            ids.mapNotNull { id ->
                modelsById.remove(id)
                turnDurationsById.remove(id)
                flightsById.remove(id)
                cancelledIds.remove(id)
                modelsBeforeFlightById.remove(id)
                completionsById.remove(id)?.call
            }
        }
        dropped.forEach { deliver(it, false) }
        notifyChanged()
    }

    fun remove(id: Long) = remove(listOf(id))

    fun clear() = set(emptyList())

    /** The model of an id as the controller has it. */
    internal fun model(id: Long): ImmersiveMapSceneModel? = synchronized(lock) { modelsById[id] }

    /** The models as they are now: what a still or a video of the map takes a copy of. */
    internal fun models(): List<ImmersiveMapSceneModel> = synchronized(lock) { modelsById.values.toList() }

    /** The models as the engine takes them, with what was asked of them since the last time: asked once, by the map that gives them on. */
    internal fun snapshot(): Snapshot = synchronized(lock) {
        val snapshot = Snapshot(
            models = modelsById.values.map { it.engineModel() },
            turns = turnDurationsById.map { (id, duration) -> EngineSceneModelTurn(id.toULong(), duration) },
            flights = flightsById.map { (id, flight) ->
                EngineSceneModelFlight(
                    id = id.toULong(),
                    path = flight.path.waypoints.flatMap { listOf(it.latitude, it.longitude) },
                    baseAltitudeMeters = flight.path.baseAltitudeMeters,
                    peakAltitudeMeters = flight.path.peakAltitudeMeters,
                    duration = flight.duration,
                    easesOut = flight.curve == ImmersiveMapPathAnimationCurve.EASE_OUT,
                    appliesHeading = flight.appliesHeading,
                    appliesPitch = flight.appliesPitch,
                    generation = flight.generation.toULong(),
                )
            },
            cancelled = cancelledIds.map { it.toULong() },
        )
        turnDurationsById.clear()
        flightsById.clear()
        cancelledIds.clear()
        modelsBeforeFlightById.clear()
        snapshot
    }

    /**
     * The flights that ended in the engine: each leaves its model where it
     * got to, and its completion is called. Nothing is told to the map,
     * which already shows the models there.
     */
    internal fun flightsEnded(ends: List<EngineSceneModelFlightEnd>) {
        val completions = synchronized(lock) {
            ends.mapNotNull { end ->
                val id = end.id.toLong()
                // A flight asked for since owns the model's place, and the completion.
                if (id in flightsById) return@mapNotNull null
                val completion = completionsById[id]
                if (completion != null && completion.generation != end.generation.toLong()) return@mapNotNull null
                modelsById[id]?.let {
                    modelsById[id] = it.copy(coordinate = GeoCoordinate(end.latitude, end.longitude), altitudeMeters = end.altitudeMeters, headingDegrees = end.headingDegrees, pitchDegrees = end.pitchDegrees)
                }
                completionsById.remove(id)?.let { it.call to end.finished }
            }
        }
        completions.forEach { (call, finished) -> deliver(call, finished) }
    }

    /**
     * The engine that flew the models is gone: the flights it had are
     * over, their completions called with false. The flights it never had
     * wait for the engine to come.
     */
    internal fun flightsLost() {
        val dropped = synchronized(lock) {
            completionsById.keys.filter { it !in flightsById }.mapNotNull { completionsById.remove(it)?.call }
        }
        dropped.forEach { deliver(it, false) }
    }

    /** [listener] is called after every change, on the thread that made it. The map that listened before hears no more. */
    internal fun attach(listener: () -> Unit) {
        this.listener = listener
    }

    /** A map that goes away does not take the place of the one that came after it. */
    internal fun detach(listener: () -> Unit) {
        if (this.listener === listener) this.listener = null
    }

    private inline fun turn(id: Long, duration: Double, change: (ImmersiveMapSceneModel) -> ImmersiveMapSceneModel) {
        synchronized(lock) {
            val model = modelsById[id] ?: return
            modelsById[id] = change(model)
            turnDurationsById[id] = duration.coerceAtLeast(0.0)
        }
        notifyChanged()
    }

    private fun notifyChanged() {
        listener?.invoke()
    }

    /** The completions are the main thread's, and the controller is anyone's: every one of them leaves through here. */
    private fun deliver(completion: ((Boolean) -> Unit)?, finished: Boolean) {
        if (completion != null) main.post { completion(finished) }
    }
}

/**
 * The files of the app's models as the engine reads them: an asset, a
 * content URI or a file of the device, by the path
 * [ImmersiveMapSceneModel.Source] made. Called on the engine's own thread
 * for models.
 */
internal class SceneModelFiles(context: Context) : EngineModelFiles {
    private val context = context.applicationContext

    override fun read(path: String): ByteArray? = try {
        when {
            path.startsWith(ImmersiveMapSceneModel.ASSET_PREFIX) -> context.assets.open(plain(path.removePrefix(ImmersiveMapSceneModel.ASSET_PREFIX))).use { it.readBytes() }
            path.startsWith("content://") -> context.contentResolver.openInputStream(Uri.parse(path))?.use { it.readBytes() }
            else -> File(path).readBytes()
        }
    } catch (failure: IOException) {
        null
    } catch (failure: SecurityException) {
        null
    }

    /** An asset's path with its `.` and `..` steps taken: a model may name a file in the folder beside its own. */
    private fun plain(path: String): String {
        val steps = ArrayList<String>()
        for (step in path.split('/')) {
            when (step) {
                "", "." -> Unit
                ".." -> if (steps.isNotEmpty()) steps.removeAt(steps.size - 1)
                else -> steps += step
            }
        }
        return steps.joinToString("/")
    }
}
