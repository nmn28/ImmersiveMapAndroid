// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

/** An object of the map the app or a tap selected: the feature it belongs to and its id within that feature. */
data class ImmersiveMapSelection(val kind: Kind, val objectId: Long) {
    /**
     * The feature a selected object belongs to. An open set: each
     * selectable feature has a value of its own ([pin], [layer],
     * [sceneModel]), so a `when` over a kind needs an `else`.
     */
    @JvmInline
    value class Kind(val rawValue: String) {
        /** The id of the layer a selection of this kind names a shape of, null for the kind of another feature. */
        val layerId: String?
            get() = if (rawValue.startsWith(LAYER_PREFIX)) rawValue.substring(LAYER_PREFIX.length) else null

        companion object {
            private const val LAYER_PREFIX = "layer:"

            /** A pin: the object's id is [ImmersiveMapPin.id]. */
            val pin = Kind("pin")

            /**
             * A shape of the layer with [id] ([ImmersiveMapLayer.id]), named
             * by the shape's id within the layer's source:
             *
             *     ImmersiveMapSelection(ImmersiveMapSelection.Kind.layer("zones"), 42)
             */
            fun layer(id: String) = Kind(LAYER_PREFIX + id)

            /** A 3D model: the object's id is [ImmersiveMapSceneModel.id]. */
            val sceneModel = Kind("sceneModel")
        }
    }
}

/** What changed the selection. */
enum class ImmersiveMapSelectionSource {
    TAP,

    /** The app's code, through the controller. */
    PROGRAMMATIC,

    /** The map itself: the selected object is no longer on it. */
    SYSTEM,
}

/** An object was selected. [screenX] and [screenY] are where the finger was, pixels from the view's top left, for a tap. */
data class ImmersiveMapSelectionChangeEvent(val selection: ImmersiveMapSelection, val source: ImmersiveMapSelectionSource, val screenX: Float? = null, val screenY: Float? = null)

/** The selection was ended. */
data class ImmersiveMapSelectionClearEvent(val previousSelection: ImmersiveMapSelection, val source: ImmersiveMapSelectionSource, val screenX: Float? = null, val screenY: Float? = null)

/**
 * The map's selection, as the Swift engine's
 * `ImmersiveMapSelectionController`: one object of the map at a time, which
 * a tap on it selects and a tap on the bare map lets go of, and which the
 * app selects and clears from code. A selected pin breathes. A shape of a
 * layer of the app's data carries no selected appearance: an app that
 * wants one draws it, as a layer over the selected shape. Given to the
 * map as [ImmersiveMap]'s `selection` or [ImmersiveMapView.selection], and
 * used on the main thread, where its callbacks come.
 */
class ImmersiveMapSelectionController {
    var onSelectionChanged: ((ImmersiveMapSelectionChangeEvent) -> Unit)? = null
    var onSelectionCleared: ((ImmersiveMapSelectionClearEvent) -> Unit)? = null

    /** Called for a tap that landed on nothing, with where it was, pixels from the view's top left. */
    var onMapBackgroundTap: ((x: Float, y: Float) -> Unit)? = null

    private var handler: SelectionHandler? = null
    private var selected: ImmersiveMapSelection? = null

    fun currentSelection(): ImmersiveMapSelection? = selected

    /** Selects an object. False when the map has no such object, or the controller no map. */
    fun select(selection: ImmersiveMapSelection): Boolean = handler?.select(selection, ImmersiveMapSelectionSource.PROGRAMMATIC) ?: false

    /** Ends the selection. False when nothing was selected. */
    fun clearSelection(): Boolean = handler?.clear(ImmersiveMapSelectionSource.PROGRAMMATIC) ?: false

    internal fun attach(handler: SelectionHandler) {
        this.handler = handler
    }

    /** A map that is torn down does not take the binding of the one that came after it. */
    internal fun detach(handler: SelectionHandler) {
        if (this.handler !== handler) return
        this.handler = null
        selected = null
    }

    internal fun changed(event: ImmersiveMapSelectionChangeEvent) {
        selected = event.selection
        onSelectionChanged?.invoke(event)
    }

    internal fun cleared(event: ImmersiveMapSelectionClearEvent) {
        selected = null
        onSelectionCleared?.invoke(event)
    }
}

/**
 * A feature of the map whose objects can be tapped and selected (the Swift
 * `SelectableMapFeature`): what tells whether an object is still there, how
 * a selected one looks and which tap event the app gets are the feature's
 * own. Main thread.
 */
internal interface SelectableMapFeature {
    /** Whether selections of a kind are this feature's. */
    fun owns(kind: ImmersiveMapSelection.Kind): Boolean

    fun contains(selection: ImmersiveMapSelection): Boolean

    fun setSelected(isSelected: Boolean, selection: ImmersiveMapSelection)

    /**
     * Hands the app the feature's own tap event, with the place on the
     * map under the tap when the hit came with one. False when the app
     * listens for none.
     */
    fun deliverTap(selection: ImmersiveMapSelection, coordinate: GeoCoordinate?, x: Float, y: Float): Boolean
}

/**
 * What a map has selected, and how a tap or the app changes it (the Swift
 * `ImmersiveMapSelectionHandler`). It names no feature. Main thread.
 */
internal class SelectionHandler(private val features: List<SelectableMapFeature>) {
    var controller: ImmersiveMapSelectionController? = null
        set(value) {
            if (field === value) return
            // The selection is the controller's: without it nothing stays selected.
            clear(ImmersiveMapSelectionSource.SYSTEM)
            field?.detach(this)
            field = value
            value?.attach(this)
        }

    private var current: ImmersiveMapSelection? = null

    private fun feature(kind: ImmersiveMapSelection.Kind) = features.firstOrNull { it.owns(kind) }

    fun select(selection: ImmersiveMapSelection, source: ImmersiveMapSelectionSource, x: Float? = null, y: Float? = null): Boolean {
        val feature = feature(selection.kind)?.takeIf { it.contains(selection) } ?: return false
        if (current == selection) return true
        current?.let { feature(it.kind)?.setSelected(false, it) }
        feature.setSelected(true, selection)
        current = selection
        controller?.changed(ImmersiveMapSelectionChangeEvent(selection, source, x, y))
        return true
    }

    fun clear(source: ImmersiveMapSelectionSource, x: Float? = null, y: Float? = null): Boolean {
        val previous = current ?: return false
        feature(previous.kind)?.setSelected(false, previous)
        current = null
        controller?.cleared(ImmersiveMapSelectionClearEvent(previous, source, x, y))
        return true
    }

    /** A feature's objects changed: the selected one may be gone. */
    fun featureChanged() {
        val selection = current ?: return
        if (feature(selection.kind)?.contains(selection) != true) clear(ImmersiveMapSelectionSource.SYSTEM)
    }

    /**
     * A tap on an object the last frame drew at a point of the view. The
     * feature's tap event first, then the selection, as two consumers: a
     * tap on an object already selected still delivers its event. False
     * when nothing takes the tap: the object is not interactive at all,
     * and what is under it still gets its chance.
     */
    fun tapObject(hit: ImmersiveMapSelection, x: Float, y: Float, coordinate: GeoCoordinate? = null): Boolean {
        val feature = feature(hit.kind) ?: return false
        var consumed = feature.deliverTap(hit, coordinate, x, y)
        if (controller != null && feature.contains(hit)) {
            select(hit, ImmersiveMapSelectionSource.TAP, x, y)
            consumed = true
        }
        return consumed
    }

    /** A tap nothing took is one on the bare map: it ends the selection. */
    fun tapBackground(x: Float, y: Float) {
        controller?.onMapBackgroundTap?.invoke(x, y)
        clear(ImmersiveMapSelectionSource.TAP, x, y)
    }
}
