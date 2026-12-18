// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import androidx.annotation.ColorInt
import io.github.artembobkin.immersivemap.engine.EnginePin
import java.lang.ref.WeakReference
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

/** What a pin is to the pile it lies in. */
enum class ImmersiveMapPinClusterPolicy {
    NONE,

    /** An event's pin: it leads the flower of a pile it is in. */
    EVENT,
}

/**
 * A pin: a picture in a frame, standing on a coordinate over the map (the
 * Swift engine's `ImmersiveMapPin`). The frame's shape and size are the
 * settings' ([ImmersiveMapSettings.pinSettings]).
 *
 * Pins that show the same [Bitmap] share its place in the map's memory: an
 * app with many pins of a few kinds gives each kind one bitmap. The map
 * keeps the bitmap while a pin shows it, and draws it stretched to the
 * frame's square.
 */
data class ImmersiveMapPin(
    /** What tells it from the map's other pins: from zero up to 2^53. */
    val id: Long,
    val coordinate: GeoCoordinate,
    val image: Bitmap,
    /** The number on its counter, none with null. Above 999 it reads "999+". */
    val count: Int? = null,
    /** The frame's outline, the settings' colour with null. */
    @ColorInt val borderColor: Int? = null,
    /** Its size, in the settings' size. */
    val screenSizeScale: Float = 1f,
    /** A selected pin breathes, and keeps its place where pins crowd. */
    val isSelected: Boolean = false,
    /** A pin of a higher priority is drawn over one of a lower. */
    val drawPriority: Int = 0,
    val clusterPolicy: ImmersiveMapPinClusterPolicy = ImmersiveMapPinClusterPolicy.NONE,
) {
    init {
        require(id in 0..MAXIMUM_ID) { "a pin's id is from 0 to 2^53: $id" }
    }

    private companion object {
        const val MAXIMUM_ID = 1L shl 53
    }
}

/** A tap on a pin: the pin, and where the finger was in the view, pixels from its top left corner. */
data class ImmersiveMapPinTapEvent(val pin: ImmersiveMapPin, val screenX: Float, val screenY: Float)

/**
 * The pins of a map (the Swift engine's `ImmersiveMapPinsController`): an
 * app keeps one, gives it to the map ([ImmersiveMap]'s `pins`,
 * [ImmersiveMapView.pins]) and changes the pins through it, from any
 * thread. A pin whose coordinate changes glides to the new one.
 *
 *     val pins = remember { ImmersiveMapPinsController() }
 *     ImmersiveMap(settings, pins = pins, onPinTap = { tap -> pins.update(tap.pin.id, isSelected = true) })
 *     pins.add(ImmersiveMapPin(id = 1, GeoCoordinate(48.8584, 2.2945), bitmap))
 */
class ImmersiveMapPinsController {
    private class MergedGroup(var memberIds: List<Long>, var template: ImmersiveMapPin, val imageCycleInterval: Duration) {
        var imageCycleIndex = 0
        var cycle: Runnable? = null
    }

    private val lock = Any()
    private val pinsById = LinkedHashMap<Long, ImmersiveMapPin>()
    private val groupsById = LinkedHashMap<Long, MergedGroup>()
    private val listeners = CopyOnWriteArrayList<() -> Unit>()
    private val main = Handler(Looper.getMainLooper())

    /** What draws the pins' pictures for the engine. */
    internal val pictures = PinPictures()

    fun add(pin: ImmersiveMapPin) = upsert(listOf(pin))

    fun add(pins: List<ImmersiveMapPin>) = upsert(pins)

    /** These pins and no others: the merged pins are dissolved. */
    fun set(pins: List<ImmersiveMapPin>) = change {
        dissolveGroups()
        pinsById.clear()
        pins.associateByTo(pinsById) { it.id }
    }

    /** Adds the pins, each in the place of the pin of its id when the map has one. */
    fun upsert(pins: List<ImmersiveMapPin>) = change {
        for (pin in pins) {
            require(pin.id !in groupsById) { "the pin's id ${pin.id} is a merged pin's" }
            pinsById[pin.id] = pin
        }
    }

    /**
     * Shows the pins [ids] as one pin [mergedId] where they are on average,
     * with their number on its counter and their pictures in turn, each for
     * [imageCycleInterval] (zero keeps the first). The members leave the
     * map as pins of their own until [unmerge]. Ids the map has not, and
     * members of another merged pin, are left out.
     */
    fun merge(ids: List<Long>, mergedId: Long, imageCycleInterval: Duration = 3.seconds) = change {
        require(mergedId !in pinsById) { "the merged pin's id $mergedId is a pin's" }
        val taken = groupsById.filterKeys { it != mergedId }.values.flatMapTo(HashSet()) { it.memberIds }
        val memberIds = ids.filter { it in pinsById && it !in taken }.distinct()
        val first = memberIds.firstOrNull()?.let(pinsById::get) ?: return@change
        val template = groupsById[mergedId]?.template
            ?: ImmersiveMapPin(mergedId, first.coordinate, first.image, borderColor = first.borderColor, screenSizeScale = first.screenSizeScale, drawPriority = first.drawPriority)
        groupsById.remove(mergedId)?.let(::stopCycle)
        groupsById[mergedId] = MergedGroup(memberIds, template, imageCycleInterval).also { startCycle(mergedId, it) }
    }

    /** The members of a merged pin stand as pins of their own again. */
    fun unmerge(mergedId: Long) = change {
        groupsById.remove(mergedId)?.let(::stopCycle)
    }

    /** The ids of a merged pin's members, null for an id that is no merged pin's. */
    fun mergedMemberIds(mergedId: Long): List<Long>? = synchronized(lock) { groupsById[mergedId]?.memberIds }

    /** The pin glides to another coordinate. */
    fun move(id: Long, coordinate: GeoCoordinate) = change {
        pinsById[id]?.let { pinsById[id] = it.copy(coordinate = coordinate) }
    }

    fun move(id: Long, latitude: Double, longitude: Double) = move(id, GeoCoordinate(latitude, longitude))

    /**
     * Changes what is named of a pin, the rest left as it is. A merged pin
     * takes the colour and the selection, and keeps its members' pictures.
     */
    fun update(id: Long, image: Bitmap? = null, @ColorInt borderColor: Int? = null, isSelected: Boolean? = null) = change {
        val group = groupsById[id]
        if (group != null) {
            group.template = group.template.copy(borderColor = borderColor ?: group.template.borderColor, isSelected = isSelected ?: group.template.isSelected)
            return@change
        }
        val pin = pinsById[id] ?: return@change
        pinsById[id] = pin.copy(image = image ?: pin.image, borderColor = borderColor ?: pin.borderColor, isSelected = isSelected ?: pin.isSelected)
    }

    /** Removes the pins: a merged pin with its members, a member from its merged pin. */
    fun remove(ids: List<Long>) = change {
        for (id in ids) {
            groupsById.remove(id)?.let { group ->
                stopCycle(group)
                group.memberIds.forEach(pinsById::remove)
            }
            pinsById.remove(id)
            // A merged pin without members is gone, one with a single member shows no pictures in turn.
            for ((mergedId, group) in groupsById.entries.toList()) {
                if (id !in group.memberIds) continue
                group.memberIds = group.memberIds - id
                stopCycle(group)
                if (group.memberIds.isEmpty()) groupsById.remove(mergedId) else startCycle(mergedId, group)
            }
        }
    }

    fun remove(id: Long) = remove(listOf(id))

    fun clear() = change {
        dissolveGroups()
        pinsById.clear()
    }

    /** The pin of an id as the map shows it, a merged pin among them. */
    internal fun pin(id: Long): ImmersiveMapPin? = synchronized(lock) { mergedPin(id) ?: pinsById[id] }

    /** The pins the map shows now, a merged pin in the place of its members: what a video of the map takes a copy of. */
    internal fun shownPins(): List<ImmersiveMapPin> = synchronized(lock) {
        val members = groupsById.values.flatMapTo(HashSet()) { it.memberIds }
        pinsById.values.filter { it.id !in members } + groupsById.keys.mapNotNull(::mergedPin)
    }

    /** The pins the map shows now, as the engine takes them. Leaves [pictures] with the bitmaps they show. */
    internal fun snapshot(): List<EnginePin> = synchronized(lock) {
        val members = groupsById.values.flatMapTo(HashSet()) { it.memberIds }
        val shown = pinsById.values.filter { it.id !in members } + groupsById.keys.mapNotNull(::mergedPin)
        val names = pictures.names(shown.map { it.image })
        shown.mapIndexed { index, pin ->
            EnginePin(
                id = pin.id.toULong(),
                latitude = pin.coordinate.latitude,
                longitude = pin.coordinate.longitude,
                image = names[index].toULong(),
                count = (pin.count ?: 0).coerceAtLeast(0).toUInt(),
                borderColor = pin.borderColor?.let(::colorComponents),
                screenSizeScale = pin.screenSizeScale,
                isSelected = pin.isSelected,
                drawPriority = pin.drawPriority,
                isEvent = pin.clusterPolicy == ImmersiveMapPinClusterPolicy.EVENT,
            )
        }
    }

    /** [listener] is called after every change, on the thread that made it. */
    internal fun addListener(listener: () -> Unit) {
        listeners += listener
    }

    internal fun removeListener(listener: () -> Unit) {
        listeners -= listener
    }

    /** Makes a change under the lock, and tells the maps that show the pins. */
    private inline fun change(body: () -> Unit) {
        synchronized(lock) { body() }
        listeners.forEach { it() }
    }

    private fun mergedPin(mergedId: Long): ImmersiveMapPin? {
        val group = groupsById[mergedId] ?: return null
        val members = group.memberIds.mapNotNull(pinsById::get)
        if (members.isEmpty()) return null
        return group.template.copy(
            coordinate = averageCoordinate(members.map { it.coordinate }),
            image = members[group.imageCycleIndex % members.size].image,
            count = members.size,
        )
    }

    private fun dissolveGroups() {
        groupsById.values.forEach(::stopCycle)
        groupsById.clear()
    }

    /** Shows the next member's picture every interval, while the controller is held and the group has members to turn. */
    private fun startCycle(mergedId: Long, group: MergedGroup) {
        val millis = group.imageCycleInterval.inWholeMilliseconds
        if (millis <= 0 || group.memberIds.size < 2) return
        // The main thread's queue does not keep a controller the app let go of.
        val controller = WeakReference(this)
        val cycle = object : Runnable {
            override fun run() {
                val held = controller.get() ?: return
                held.change { group.imageCycleIndex++ }
                held.main.postDelayed(this, millis)
            }
        }
        group.cycle = cycle
        main.postDelayed(cycle, millis)
    }

    private fun stopCycle(group: MergedGroup) {
        group.cycle?.let(main::removeCallbacks)
        group.cycle = null
    }

    internal companion object {
        /** A colour's red, green, blue and alpha, each from zero to one. */
        fun colorComponents(@ColorInt color: Int): List<Float> =
            listOf(color shr 16 and 0xFF, color shr 8 and 0xFF, color and 0xFF, color ushr 24).map { it / 255f }

        /** The middle of coordinates on the sphere: the direction of the sum of theirs. */
        fun averageCoordinate(coordinates: List<GeoCoordinate>): GeoCoordinate {
            if (coordinates.size < 2) return coordinates.firstOrNull() ?: GeoCoordinate(0.0, 0.0)
            var (x, y, z) = Triple(0.0, 0.0, 0.0)
            for (coordinate in coordinates) {
                val (latitude, longitude) = Math.toRadians(coordinate.latitude) to Math.toRadians(coordinate.longitude)
                x += cos(latitude) * cos(longitude)
                y += cos(latitude) * sin(longitude)
                z += sin(latitude)
            }
            // Coordinates that cancel out have no middle.
            if (sqrt(x * x + y * y + z * z) < Double.MIN_VALUE) return coordinates[0]
            return GeoCoordinate(Math.toDegrees(atan2(z, sqrt(x * x + y * y))), Math.toDegrees(atan2(y, x)))
        }
    }
}
