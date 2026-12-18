// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import androidx.annotation.ColorInt
import io.github.artembobkin.immersivemap.engine.EngineLayer
import io.github.artembobkin.immersivemap.engine.EngineLayerShapes
import io.github.artembobkin.immersivemap.engine.EngineLayerSource
import io.github.artembobkin.immersivemap.engine.ImmersiveMapEngine
import io.github.artembobkin.immersivemap.engine.LayerSourceFailure
import io.github.artembobkin.immersivemap.engine.LayerSourceFailureKind
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicLong

/**
 * A layer of the app's own data drawn over the map: how one registered
 * source is drawn. The data is registered with the map's controller under
 * a name ([ImmersiveMapLayersController.register]), and a layer names the
 * source it draws and gives the styles, the zooms and the visibility:
 *
 *     layers.register("zones", geoJsonFile = zonesFile)
 *     layers.register("stations", identity = "v1", points = coordinates.map { ImmersiveMapPoint(it) })
 *     layers.set(listOf(
 *         ImmersiveMapLayer("zones", polygonStyle = ImmersiveMapPolygonStyle(fillColor = 0x4DE64D33)),
 *         ImmersiveMapLayer("stations", zoomRange = 12.0..30.0),
 *     ))
 *
 * A layer lies on the ground, over the map's fills and roads and under its
 * names and buildings, on the globe, on the flat map and through the
 * unroll between them. Every shape draws in the layer's style for its kind
 * unless it carries its own. Several layers can draw one source, each its
 * own way. A layer is a small value: making the same layers again on every
 * composition redraws nothing.
 */
data class ImmersiveMapLayer(
    /** The name of the registered source the layer draws. */
    val source: String,
    /** The layer's identity among the map's layers: the source's name unless one is given, which several layers of one source need. */
    val id: String = source,
    /** How the shapes of each kind draw when they carry no style of their own. */
    val polygonStyle: ImmersiveMapPolygonStyle = ImmersiveMapPolygonStyle(),
    val polylineStyle: ImmersiveMapPolylineStyle = ImmersiveMapPolylineStyle(),
    val pointStyle: ImmersiveMapPointStyle = ImmersiveMapPointStyle(),
    /** Whether the layer draws. A hidden layer keeps what the map prepared of it while memory allows, so showing it again is immediate. */
    val isVisible: Boolean = true,
    /** The camera zooms the layer draws at. */
    val zoomRange: ClosedFloatingPointRange<Double> = 0.0..30.0,
    /**
     * Whether the ground nearer the camera hides the layer. Off, the layer
     * shows over the ground everywhere, since it lies on the plane. Either
     * way the buildings and the trees standing in front of it cover it.
     */
    val hidesBehindTerrain: Boolean = false,
) {
    internal fun engineLayer() = EngineLayer(
        id, source, polygonStyle.floats() + polylineStyle.floats() + pointStyle.floats(),
        isVisible, zoomRange.start, zoomRange.endInclusive, hidesBehindTerrain,
    )
}

/**
 * A zone: an exterior ring and the holes cut out of it. The rings need not
 * be closed (a ring whose last coordinate repeats its first is taken as it
 * is) and may run either way round. A zone across the 180th meridian is
 * drawn whole when its longitudes run on past ±180 instead of jumping back.
 */
data class ImmersiveMapPolygon(
    val exterior: List<GeoCoordinate>,
    val holes: List<List<GeoCoordinate>> = emptyList(),
    /**
     * Names the zone in a selection and in a tap event, within its source,
     * and is never negative. Left null, the zone goes by its place among
     * the source's shapes, the zones counted first, then the lines, then
     * the points.
     */
    val id: Long? = null,
    /** The zone's own style, null for the layer's. */
    val style: ImmersiveMapPolygonStyle? = null,
)

/** A line through its coordinates: a path, a track, a border. */
data class ImmersiveMapPolyline(
    val coordinates: List<GeoCoordinate>,
    /** Names the line in a selection and in a tap event, within its source. Left null, the line goes by its place among the source's shapes. */
    val id: Long? = null,
    /** The line's own style, null for the layer's. */
    val style: ImmersiveMapPolylineStyle? = null,
)

/** A point: a dot of a size on screen, whatever the zoom. */
data class ImmersiveMapPoint(
    val coordinate: GeoCoordinate,
    /** Names the point in a selection and in a tap event, within its source. Left null, the point goes by its place among the source's shapes. */
    val id: Long? = null,
    /** The point's own style, null for the layer's. */
    val style: ImmersiveMapPointStyle? = null,
)

/**
 * How a zone draws: its fill and the line round it. A zero alpha or a zero
 * width leaves the part out. The fill may be translucent. The line round
 * it is always solid: any alpha of [strokeColor] above zero draws it
 * opaque, as a line is ([ImmersiveMapPolylineStyle]).
 */
data class ImmersiveMapPolygonStyle(
    @ColorInt val fillColor: Int = 0x402E78F5,
    @ColorInt val strokeColor: Int = 0xFF2E78F5.toInt(),
    /** The outline's width on screen, in dp. One below zero is zero. */
    val strokeWidthDp: Float = 2f,
) {
    internal fun floats() = colorFloats(fillColor) + colorFloats(strokeColor) + strokeWidthDp.coerceAtLeast(0f)
}

/**
 * How a line draws. Its joins and its ends are round. A line is always
 * solid: the alpha of [color] only says whether the line draws, zero
 * leaving it out and any other value drawing it opaque. A line is drawn in
 * parts that overlap, so a translucent one would darken itself at every
 * vertex. Its edge is not softened: turn on `msaa()` for smooth edges.
 */
data class ImmersiveMapPolylineStyle(
    @ColorInt val color: Int = 0xFF2E78F5.toInt(),
    /** The width on screen, in dp. One below zero is zero. */
    val widthDp: Float = 3f,
) {
    internal fun floats() = colorFloats(color) + widthDp.coerceAtLeast(0f)
}

/** How a point draws: a disc with a ring round it. */
data class ImmersiveMapPointStyle(
    @ColorInt val color: Int = 0xFF2E78F5.toInt(),
    /** The disc's radius on screen, in dp, the ring outside it. One below zero is zero. */
    val radiusDp: Float = 4f,
    @ColorInt val strokeColor: Int = 0xFFFFFFFF.toInt(),
    val strokeWidthDp: Float = 1f,
) {
    internal fun floats() = colorFloats(color) + radiusDp.coerceAtLeast(0f) + colorFloats(strokeColor) + strokeWidthDp.coerceAtLeast(0f)
}

/** A colour's red, green, blue and alpha, each from zero to one, the alpha straight. */
private fun colorFloats(@ColorInt color: Int): List<Float> = ImmersiveMapPinsController.colorComponents(color)

/**
 * A tap on a shape of a layer of the app's data. Delivered on every tap
 * that lands on a shape the map shows, whatever is selected, a repeated
 * tap on a selected shape among them.
 */
data class ImmersiveMapLayerTapEvent(
    /** The layer the shape is drawn by, as it was at the moment of the tap. Its `source` names the registered data the shape comes from. */
    val layer: ImmersiveMapLayer,
    /** The shape's id within the layer's source: the one it was given, a GeoJSON feature's numeric `id`, or its place in the source. */
    val shapeId: Long,
    /** The place on the map under the tap. */
    val coordinate: GeoCoordinate,
    /** Where the finger was, pixels from the view's top left. */
    val screenX: Float,
    val screenY: Float,
)

/** Why a GeoJSON document could not be read into a layer. */
sealed interface ImmersiveMapGeoJsonError {
    /** The bytes are not JSON. */
    data object InvalidJson : ImmersiveMapGeoJsonError

    /** An object has no `type`, or one GeoJSON does not define. */
    data class UnknownType(val type: String) : ImmersiveMapGeoJsonError

    /** A geometry's `coordinates` are not shaped as its type requires, at the path given (the members from the document's root). */
    data class InvalidCoordinates(val path: String) : ImmersiveMapGeoJsonError
}

/** Why a registered source cannot be drawn ([ImmersiveMapLayersController.onSourceFailed]). */
sealed interface ImmersiveMapLayerSourceError {
    /** The file could not be read, for the reason given. */
    data class UnreadableFile(val reason: String) : ImmersiveMapLayerSourceError

    /** The document is not GeoJSON. */
    data class InvalidGeoJson(val error: ImmersiveMapGeoJsonError) : ImmersiveMapLayerSourceError

    /**
     * The source's shapes take [bytes], and with the other sources being
     * drawn that is over the controller's input limit of [limit] bytes.
     * The source is read again when one of the others stops being drawn.
     */
    data class LimitExceeded(val bytes: Long, val limit: Long) : ImmersiveMapLayerSourceError

    companion object {
        internal fun of(failure: LayerSourceFailure): ImmersiveMapLayerSourceError = when (failure.kind) {
            LayerSourceFailureKind.UNREADABLE_FILE -> UnreadableFile(failure.message)
            LayerSourceFailureKind.INVALID_JSON -> InvalidGeoJson(ImmersiveMapGeoJsonError.InvalidJson)
            LayerSourceFailureKind.UNKNOWN_TYPE -> InvalidGeoJson(ImmersiveMapGeoJsonError.UnknownType(failure.message))
            LayerSourceFailureKind.INVALID_COORDINATES -> InvalidGeoJson(ImmersiveMapGeoJsonError.InvalidCoordinates(failure.message))
            LayerSourceFailureKind.LIMIT_EXCEEDED -> LimitExceeded(failure.bytes.toLong(), failure.limit.toLong())
        }
    }
}

/**
 * Holds the app's own data a map draws, and is the app's handle to change
 * it. The data is registered once, under a name, and the layers say which
 * of it to draw and how ([ImmersiveMapLayer]). Give the controller to the
 * map as [ImmersiveMap]'s `layers` or [ImmersiveMapView.layers]:
 *
 *     val layers = remember { ImmersiveMapLayersController() }
 *     LaunchedEffect(Unit) {
 *         layers.register("districts", geoJsonFile = districtsFile)
 *         layers.register("parks", geoJson = parksBytes, identity = "2026-11")
 *         layers.set(listOf(ImmersiveMapLayer("districts")))
 *     }
 *     ImmersiveMap(settings, layers = layers)
 *
 * A registered source costs nothing until a layer draws it: it is then
 * read off the main thread, so an app can register every file it has and
 * draw the few the user picks. A layer is prepared for the GPU once and
 * kept on disk ([cacheLimitBytes]), so the next launch draws it without
 * reading its source. The shapes that are read are let go once the layer
 * is prepared, unless the app listens to taps on its layers, and are
 * bounded by [inputLimitBytes]. A source that cannot be read, or does not
 * fit, is reported to [onSourceFailed].
 *
 * The layers draw in the order the controller holds them, a later one over
 * an earlier one. An id names one layer: a layer set under an id the
 * controller already holds takes that layer's place. A changed layer is
 * prepared for the GPU off the main thread, and the map goes on drawing
 * the one it replaces until then.
 *
 * The sources and the layers can be changed from any thread.
 */
class ImmersiveMapLayersController(
    layers: List<ImmersiveMapLayer> = emptyList(),
    /**
     * The most memory the shapes that are read may take at one time, in
     * bytes: 16 for a coordinate and a small fixed cost for a shape. Over
     * it, the source drawn last in the layers' order is refused
     * ([ImmersiveMapLayerSourceError.LimitExceeded]). Raise it for an app
     * whose data is larger, lower it on a device short of memory.
     */
    val inputLimitBytes: Long = DEFAULT_INPUT_LIMIT_BYTES,
    /**
     * The most disk the prepared layers may take, in bytes. A layer is
     * prepared for the GPU once and kept in the app's cache directory, so
     * the next launch draws it without reading its source again. The
     * layers used least recently are deleted over the limit, and zero
     * keeps nothing.
     */
    val cacheLimitBytes: Long = DEFAULT_CACHE_LIMIT_BYTES,
) {
    /**
     * Called on the main thread when a source a layer draws cannot be
     * read, or does not fit the input limit, with the source's name.
     */
    @Volatile
    var onSourceFailed: ((source: String, error: ImmersiveMapLayerSourceError) -> Unit)? = null

    private val lock = Any()
    private var ordered = uniqued(layers)
    private var registrations = mapOf<String, Registration>()
    private var failures = mapOf<String, ImmersiveMapLayerSourceError>()
    private val listeners = CopyOnWriteArrayList<Listener>()

    // The sources

    /**
     * Registers the GeoJSON document (RFC 7946) in [geoJsonFile] under
     * [name]: a FeatureCollection, a Feature, a GeometryCollection or a
     * bare geometry. Polygons and MultiPolygons are zones, LineStrings and
     * MultiLineStrings lines, Points and MultiPoints points. A feature's
     * simplestyle properties (`fill`, `fill-opacity`, `stroke`,
     * `stroke-opacity`, `stroke-width`, `marker-color`, `marker-size`,
     * `marker-radius`) are laid over the style of the layer that draws it.
     * The file is read when a layer first draws the source, and may be
     * read again later, so it has to stay where it is.
     */
    fun register(name: String, geoJsonFile: File) = register(name, Source.GeoJsonFile(geoJsonFile.absolutePath))

    /**
     * Registers a GeoJSON document held in memory under [name], read as a
     * file's is. [identity] names this data, and is the app's to choose: a
     * version, a date, an ETag. The map never looks into the data to tell
     * whether it changed. The same identity is the same data, so it is not
     * read again and a layer prepared from it in an earlier launch is
     * loaded from disk. Give other data another identity, or the map goes
     * on drawing the old. The bytes are the controller's from here on:
     * they are not copied, and must not be changed.
     */
    fun register(name: String, geoJson: ByteArray, identity: String) = register(name, Source.GeoJson(identity) { geoJson })

    /** Registers a GeoJSON document held in a string, as the one in bytes. */
    fun register(name: String, geoJson: String, identity: String) = register(name, Source.GeoJson(identity) { geoJson.toByteArray() })

    /**
     * Registers shapes built in code under [name]. [identity] names this
     * data, as for a GeoJSON document held in memory: the same identity is
     * the same shapes, and other shapes need another one.
     */
    fun register(
        name: String,
        identity: String,
        polygons: List<ImmersiveMapPolygon> = emptyList(),
        polylines: List<ImmersiveMapPolyline> = emptyList(),
        points: List<ImmersiveMapPoint> = emptyList(),
    ) = register(name, Source.Shapes(identity, polygons, polylines, points))

    /** Removes a source. A layer that names it draws nothing until a source is registered under the name again. */
    fun unregister(name: String) {
        synchronized(lock) {
            if (name !in registrations) return
            registrations = registrations - name
            failures = failures - name
        }
        listeners.forEach { it.sourcesChanged() }
    }

    /** The names of the registered sources, in alphabetical order. */
    val sourceNames: List<String>
        get() = synchronized(lock) { registrations.keys.sorted() }

    /** Why the source cannot be drawn, null when it can or was not tried. */
    fun failure(ofSource: String): ImmersiveMapLayerSourceError? = synchronized(lock) { failures[ofSource] }

    // The layers

    /** The layers as they are now, in the order they draw. */
    val layers: List<ImmersiveMapLayer>
        get() = synchronized(lock) { ordered }

    /** The layer with [id], null when the controller holds none. */
    fun layer(id: String): ImmersiveMapLayer? = synchronized(lock) { ordered.firstOrNull { it.id == id } }

    /** Replaces every layer. A layer left out is let go, with what the map had prepared of it. */
    fun set(layers: List<ImmersiveMapLayer>) = mutate { uniqued(layers) }

    /** Puts each layer in the place of the one with its id, or after the last layer when the controller holds none with that id. */
    fun upsert(layers: List<ImmersiveMapLayer>) = mutate { uniqued(it + layers) }

    fun upsert(layer: ImmersiveMapLayer) = upsert(listOf(layer))

    fun remove(ids: Collection<String>) {
        val gone = ids.toSet()
        mutate { layers -> layers.filter { it.id !in gone } }
    }

    fun remove(id: String) = remove(listOf(id))

    fun clear() = mutate { emptyList() }

    /** Shows or hides a layer. A hidden layer keeps what the map prepared of it while memory allows, so showing it again is immediate. */
    fun setVisible(id: String, isVisible: Boolean) = mutate { layers -> layers.map { if (it.id == id) it.copy(isVisible = isVisible) else it } }

    // The map view's side

    /** What a map that draws the controller's layers hears, on the thread that made the change. */
    internal interface Listener {
        fun layersChanged()

        fun sourcesChanged()
    }

    internal fun addListener(listener: Listener) {
        listeners.addIfAbsent(listener)
    }

    internal fun removeListener(listener: Listener) {
        listeners -= listener
    }

    /** The registered sources as they are now, by name. */
    internal fun registrations(): Map<String, Registration> = synchronized(lock) { registrations }

    internal fun engineLayers(): List<EngineLayer> = layers.map { it.engineLayer() }

    /**
     * The sources a map's engine cannot draw, as they stand now. The
     * failure of a source registered anew meanwhile is not kept.
     */
    internal fun failuresChanged(current: Map<String, ImmersiveMapLayerSourceError>) = synchronized(lock) {
        failures = current.filterKeys { it in registrations }
    }

    private fun register(name: String, source: Source) {
        synchronized(lock) {
            // The same data again is not another registration: nothing is read twice.
            if (registrations[name]?.source?.isSame(source) == true) return
            registrations = registrations + (name to Registration(source))
            failures = failures - name
        }
        listeners.forEach { it.sourcesChanged() }
    }

    /** Applies a change, and tells the maps when it left the layers other than they were: setting the same layers again asks for no frame. */
    private inline fun mutate(change: (List<ImmersiveMapLayer>) -> List<ImmersiveMapLayer>) {
        synchronized(lock) {
            val after = change(ordered)
            if (after == ordered) return
            ordered = after
        }
        listeners.forEach { it.layersChanged() }
    }

    /** What an app registered under a name. Each kind states what it is without being read. */
    internal sealed interface Source {
        /** What tells the data apart from other data of its kind. */
        val identity: String

        fun isSame(other: Source) = javaClass == other.javaClass && identity == other.identity

        class GeoJsonFile(val path: String) : Source {
            override val identity get() = path
        }

        class GeoJson(override val identity: String, val bytes: () -> ByteArray) : Source

        class Shapes(
            override val identity: String,
            val polygons: List<ImmersiveMapPolygon>,
            val polylines: List<ImmersiveMapPolyline>,
            val points: List<ImmersiveMapPoint>,
        ) : Source
    }

    /**
     * One registration of a source, and what the engine asks for its data:
     * on a thread of the engine's own, when the shapes are needed, so the
     * engine holds no copy of the data while it is not.
     */
    internal class Registration(val source: Source) : EngineLayerSource {
        /** Tells this registration from the one before it under the name. */
        val serial = nextSerial.incrementAndGet()

        /** Registers the source with a map's engine. Render thread. */
        fun giveTo(engine: ImmersiveMapEngine, name: String) = when (source) {
            is Source.GeoJsonFile -> engine.registerLayerGeoJsonFile(name, source.path)
            is Source.GeoJson -> engine.registerLayerGeoJson(name, source.identity, this)
            is Source.Shapes -> engine.registerLayerShapes(name, source.identity, this)
        }

        override fun geoJson(): ByteArray? = (source as? Source.GeoJson)?.bytes?.invoke()

        override fun shapes(): EngineLayerShapes? = (source as? Source.Shapes)?.let(::flatShapes)
    }

    companion object {
        /** The input limit of a controller that is given none: 64 MB, about four million coordinates. */
        const val DEFAULT_INPUT_LIMIT_BYTES = 64L * 1024 * 1024

        /** The disk cache limit of a controller that is given none: 256 MB. */
        const val DEFAULT_CACHE_LIMIT_BYTES = 256L * 1024 * 1024

        private val nextSerial = AtomicLong()

        /** The layers with one layer to an id: the last one given under an id, in the place of the first. */
        private fun uniqued(layers: List<ImmersiveMapLayer>): List<ImmersiveMapLayer> {
            val byId = LinkedHashMap<String, ImmersiveMapLayer>()
            for (layer in layers) byId[layer.id] = layer
            return byId.values.toList()
        }

        /**
         * Shapes as the engine takes them, in flat arrays: the zones first,
         * then the lines, then the points, the coordinates of all of them
         * one after the other in that order, and each style once.
         */
        private fun flatShapes(shapes: Source.Shapes): EngineLayerShapes {
            val ringSizes = ArrayList<UInt>()
            var count = shapes.points.size
            for (polygon in shapes.polygons) {
                ringSizes += polygon.exterior.size.toUInt()
                count += polygon.exterior.size
                for (hole in polygon.holes) {
                    ringSizes += hole.size.toUInt()
                    count += hole.size
                }
            }
            for (polyline in shapes.polylines) count += polyline.coordinates.size
            val coordinates = ByteBuffer.allocate(count * 16).order(ByteOrder.LITTLE_ENDIAN)
            fun put(coordinate: GeoCoordinate) {
                coordinates.putDouble(coordinate.longitude)
                coordinates.putDouble(coordinate.latitude)
            }
            for (polygon in shapes.polygons) {
                polygon.exterior.forEach(::put)
                for (hole in polygon.holes) hole.forEach(::put)
            }
            for (polyline in shapes.polylines) polyline.coordinates.forEach(::put)
            for (point in shapes.points) put(point.coordinate)

            val ids = ArrayList<ULong?>(shapes.polygons.size + shapes.polylines.size + shapes.points.size)
            val styleOf = ArrayList<Int>(ids.size)
            fun id(id: Long?) = id?.takeIf { it >= 0 }?.toULong()

            /** The place of a shape's style among its kind's, each style kept once. */
            fun <Style : Any> place(style: Style?, places: HashMap<Style, Int>, floats: ArrayList<Float>, of: (Style) -> List<Float>): Int {
                if (style == null) return -1
                return places.getOrPut(style) {
                    floats += of(style)
                    places.size
                }
            }
            val (polygonStyles, polylineStyles, pointStyles) = Triple(ArrayList<Float>(), ArrayList<Float>(), ArrayList<Float>())
            val polygonPlaces = HashMap<ImmersiveMapPolygonStyle, Int>()
            for (polygon in shapes.polygons) {
                ids += id(polygon.id)
                styleOf += place(polygon.style, polygonPlaces, polygonStyles) { it.floats() }
            }
            val polylinePlaces = HashMap<ImmersiveMapPolylineStyle, Int>()
            for (polyline in shapes.polylines) {
                ids += id(polyline.id)
                styleOf += place(polyline.style, polylinePlaces, polylineStyles) { it.floats() }
            }
            val pointPlaces = HashMap<ImmersiveMapPointStyle, Int>()
            for (point in shapes.points) {
                ids += id(point.id)
                styleOf += place(point.style, pointPlaces, pointStyles) { it.floats() }
            }
            return EngineLayerShapes(
                coordinates.array(),
                shapes.polygons.map { (1 + it.holes.size).toUInt() },
                ringSizes,
                shapes.polylines.map { it.coordinates.size.toUInt() },
                shapes.points.size.toUInt(),
                ids, polygonStyles, polylineStyles, pointStyles, styleOf,
            )
        }
    }
}
