// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.os.Handler
import android.os.Looper

/** What a tile of the grid is labelled with, when the app gives no text of its own ([ImmersiveMapSettings.tileGridSettings]). */
enum class ImmersiveMapTileGridLabelFormat(internal val key: String) {
    /** `zoom/x/y`. */
    ZXY("zxy"),

    /** `x/y/zoom`. */
    XYZ("xyz"),

    HIDDEN("hidden"),
}

/** The gesture that picks a tile of the grid ([ImmersiveMapSettings.tileGridSettings]). */
enum class ImmersiveMapTileGridSelectionGesture(internal val key: String) {
    TAP("tap"),

    /** The double tap, which then does not zoom the map while the grid shows its tiles. */
    DOUBLE_TAP("doubleTap"),

    /** The long press. */
    SECONDARY_TAP("secondaryTap"),
}

/** How many tiles the taps leave selected ([ImmersiveMapSettings.tileGridSettings]). */
enum class ImmersiveMapTileGridSelectionMode(internal val key: String) {
    /** Any number of tiles, up to the limit of [ImmersiveMapSettings.tileGridSelection]. */
    MULTIPLE("multiple"),

    /** One tile at a time: a tap on another tile moves the selection to it. */
    SINGLE("single"),
}

/** A change of the tiles selected on the grid, by a tap or from code. */
data class ImmersiveMapTileGridSelectionChange(
    /** Every selected tile after the change. */
    val selectedTiles: Set<ImmersiveMapTileID>,
    /** The tiles the change selected. */
    val added: Set<ImmersiveMapTileID>,
    /** The tiles the change deselected. */
    val removed: Set<ImmersiveMapTileID>,
    /** Who made the change: [ImmersiveMapSelectionSource.TAP] for the user, [ImmersiveMapSelectionSource.PROGRAMMATIC] for the app's own call. */
    val source: ImmersiveMapSelectionSource,
)

/** A tap on a tile of the grid that selected nothing. */
data class ImmersiveMapTileGridTapRejection(
    /** The tile under the tap. */
    val tile: ImmersiveMapTileID,
    val reason: Reason,
    /** The place on the map under the tap. */
    val coordinate: GeoCoordinate,
    /** Where the finger was, pixels from the view's top left. */
    val x: Float,
    val y: Float,
) {
    sealed interface Reason {
        /** As many tiles are selected as the limit of [ImmersiveMapSettings.tileGridSelection] allows. */
        data class LimitReached(val limit: Int) : Reason

        /** The tile lies outside the selectable bounds of [ImmersiveMapSettings.tileGridSelection]. */
        data object OutsideSelectableBounds : Reason
    }
}

/**
 * The app's handle on the tile grid, as the Swift engine's
 * `ImmersiveMapTileGridController`: the grid of XYZ tiles an app's user
 * picks tiles on. It holds the tiles that are selected, the events, and
 * the text of a tile. Given to the map as [ImmersiveMap]'s `tileGrid` or
 * [ImmersiveMapView.tileGrid], which also shows the grid:
 *
 *     val grid = remember { ImmersiveMapTileGridController() }
 *     ImmersiveMap(settings.tileGridSettings(zoomRange = 15..15), tileGrid = grid)
 *
 * A tap on a tile selects it, a second tap deselects it, and any number of
 * tiles can be selected at once. The app reads the set at any time
 * ([selectedTiles]) and can change it from code. What the grid shows and
 * what a tap may select are settings ([ImmersiveMapSettings.tileGridSettings],
 * [ImmersiveMapSettings.tileGridSelection]): the limit and the selectable
 * bounds there govern the taps alone, and a change made from code is
 * applied as given.
 *
 * The selection can be read and changed from any thread. The callbacks
 * are called on the main thread.
 */
class ImmersiveMapTileGridController(selectedTiles: Set<ImmersiveMapTileID> = emptySet()) {
    private val lock = Any()
    private val main = Handler(Looper.getMainLooper())

    /** Never changed in place: a change puts another set here, so the one handed out stays as it was. */
    private var selected: Set<ImmersiveMapTileID> = selectedTiles.toSet()
    private var provider: ((ImmersiveMapTileID) -> String?)? = null
    private var revision = 0L
    private var listener: Listener? = null

    // The selection

    /** The selected tiles as they are now, of every zoom. */
    val selectedTiles: Set<ImmersiveMapTileID>
        get() = synchronized(lock) { selected }

    fun isSelected(tile: ImmersiveMapTileID): Boolean = synchronized(lock) { tile in selected }

    fun select(tile: ImmersiveMapTileID) = mutate(ImmersiveMapSelectionSource.PROGRAMMATIC) { it + tile }

    fun select(tiles: Iterable<ImmersiveMapTileID>) = mutate(ImmersiveMapSelectionSource.PROGRAMMATIC) { it + tiles }

    fun deselect(tile: ImmersiveMapTileID) = mutate(ImmersiveMapSelectionSource.PROGRAMMATIC) { it - tile }

    fun deselect(tiles: Iterable<ImmersiveMapTileID>) = mutate(ImmersiveMapSelectionSource.PROGRAMMATIC) { it - tiles.toSet() }

    /** Selects a tile that is not selected and deselects one that is. Returns whether the tile is selected afterwards. */
    fun toggle(tile: ImmersiveMapTileID): Boolean {
        var isSelected = false
        mutate(ImmersiveMapSelectionSource.PROGRAMMATIC) {
            isSelected = tile !in it
            if (isSelected) it + tile else it - tile
        }
        return isSelected
    }

    /** Replaces the selection with [tiles]. */
    fun setSelectedTiles(tiles: Set<ImmersiveMapTileID>) = mutate(ImmersiveMapSelectionSource.PROGRAMMATIC) { tiles.toSet() }

    fun clearSelection() = mutate(ImmersiveMapSelectionSource.PROGRAMMATIC) { emptySet() }

    // The events

    /**
     * Called on the main thread after every change of the selection, by a
     * tap or from code, with what changed. A call that leaves the
     * selection as it was reports nothing.
     */
    @Volatile
    var onSelectionChanged: ((ImmersiveMapTileGridSelectionChange) -> Unit)? = null

    /**
     * Called on the main thread when a tap on a tile selects nothing: the
     * limit is reached, or the tile is outside the selectable bounds.
     */
    @Volatile
    var onTapRejected: ((ImmersiveMapTileGridTapRejection) -> Unit)? = null

    // The texts

    /**
     * The text written inside a tile, in place of the settings' label
     * format: a name the app has for the tile, a count, a status. Null
     * from it leaves the tile without text. The text is one line, of the
     * characters the map's baked labels are written with. Called on the
     * main thread, for the tiles in view, and the answer is kept until
     * [reloadLabels].
     */
    var labelProvider: ((ImmersiveMapTileID) -> String?)?
        get() = synchronized(lock) { provider }
        set(value) {
            val listener = synchronized(lock) {
                provider = value
                revision += 1
                listener
            }
            listener?.labelsChanged()
        }

    /** Asks [labelProvider] again for every tile. Call it when what the provider answers has changed. */
    fun reloadLabels() {
        val listener = synchronized(lock) {
            revision += 1
            listener
        }
        listener?.labelsChanged()
    }

    // The map view's side

    /** The map that shows the grid: told of every change, on the thread that made it. */
    internal interface Listener {
        fun selectionChanged()

        fun labelsChanged()
    }

    /** What a tap on a tile came to. */
    internal enum class TapOutcome {
        /** The tile was selected or deselected. */
        TOGGLED,

        /** The tap selected nothing and is spent. */
        REJECTED,

        /** The tap selected nothing and is not the grid's: it goes on as a tap on the map. */
        PASSED,
    }

    /** Moves with the provider and with [reloadLabels]: an answer asked for under another one is out of date. */
    internal val labelRevision: Long
        get() = synchronized(lock) { revision }

    /** The selected tiles as the engine takes them: zoom, x and y, one tile after the other. */
    internal fun selectionNumbers(): List<Int> {
        val tiles = selectedTiles
        val numbers = ArrayList<Int>(tiles.size * 3)
        for (tile in tiles) {
            numbers.add(tile.zoom)
            numbers.add(tile.x)
            numbers.add(tile.y)
        }
        return numbers
    }

    /**
     * A tap on [tile], under the limit and the bounds a tap is held to,
     * and in the mode the settings give: many tiles, or one, which a tap
     * on another tile moves. A selected tile is always deselected: neither
     * rule keeps a user from taking a tile back. Main thread.
     */
    internal fun applyTap(tile: ImmersiveMapTileID, isSingle: Boolean, limit: Int?, selectableBounds: ImmersiveMapGeoBounds?, coordinate: GeoCoordinate, x: Float, y: Float): TapOutcome {
        val (isSelected, count) = synchronized(lock) { (tile in selected) to selected.size }
        if (!isSelected) {
            val reason = when {
                selectableBounds != null && !selectableBounds.overlaps(tile.bounds) -> ImmersiveMapTileGridTapRejection.Reason.OutsideSelectableBounds
                !isSingle && limit != null && count >= limit -> ImmersiveMapTileGridTapRejection.Reason.LimitReached(limit)
                else -> null
            }
            if (reason != null) {
                onTapRejected?.invoke(ImmersiveMapTileGridTapRejection(tile, reason, coordinate, x, y))
                return if (reason == ImmersiveMapTileGridTapRejection.Reason.OutsideSelectableBounds) TapOutcome.PASSED else TapOutcome.REJECTED
            }
        }
        mutate(ImmersiveMapSelectionSource.TAP) {
            when {
                tile in it -> it - tile
                // One tile at a time: the selection moves to this one.
                isSingle -> setOf(tile)
                else -> it + tile
            }
        }
        return TapOutcome.TOGGLED
    }

    internal fun attach(listener: Listener) = synchronized(lock) { this.listener = listener }

    /** A map that is torn down does not take the binding of the one that came after it. */
    internal fun detach(listener: Listener) = synchronized(lock) {
        if (this.listener === listener) this.listener = null
    }

    /**
     * Applies [change], and when it left the selection other than it was
     * tells the map and reports it on the main thread.
     */
    private fun mutate(source: ImmersiveMapSelectionSource, change: (Set<ImmersiveMapTileID>) -> Set<ImmersiveMapTileID>) {
        val (before, after, listener) = synchronized(lock) {
            val before = selected
            val after = change(before)
            selected = after
            Triple(before, after, listener)
        }
        if (after == before) return
        listener?.selectionChanged()
        val report = onSelectionChanged ?: return
        val event = ImmersiveMapTileGridSelectionChange(after, after - before, before - after, source)
        if (Looper.myLooper() == Looper.getMainLooper()) report(event) else main.post { report(event) }
    }
}
