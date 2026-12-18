// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import kotlin.math.PI
import kotlin.math.atan
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.sinh
import kotlin.math.tan

/**
 * A box of latitude and longitude, in degrees, by its south-west and its
 * north-east corners. A north-east longitude west of the south-west one
 * spans the antimeridian: from 170 to -170 is the 20 degrees across the
 * 180th meridian, not the 340 the other way round.
 */
data class ImmersiveMapGeoBounds(val southWest: GeoCoordinate, val northEast: GeoCoordinate) {
    /** Whether the box holds the coordinate, its edges included. */
    fun contains(coordinate: GeoCoordinate): Boolean {
        if (coordinate.latitude < southWest.latitude || coordinate.latitude > northEast.latitude) return false
        val longitude = wrapped(coordinate.longitude)
        return longitudeSpans().any { longitude >= it.start && longitude <= it.endInclusive }
    }

    /** Whether the two boxes have a point in common, their edges included. */
    fun intersects(other: ImmersiveMapGeoBounds): Boolean {
        if (southWest.latitude > other.northEast.latitude || other.southWest.latitude > northEast.latitude) return false
        val others = other.longitudeSpans()
        return longitudeSpans().any { span -> others.any { span.start <= it.endInclusive && it.start <= span.endInclusive } }
    }

    /**
     * Whether the two boxes share an area, more than an edge or a corner:
     * a tile beside a box drawn along its edge does not overlap it.
     */
    internal fun overlaps(other: ImmersiveMapGeoBounds): Boolean {
        if (southWest.latitude >= other.northEast.latitude || other.southWest.latitude >= northEast.latitude) return false
        val others = other.longitudeSpans()
        return longitudeSpans().any { span -> others.any { span.start < it.endInclusive && it.start < span.endInclusive } }
    }

    /** The longitudes of the box within -180 to 180: one span, or two for a box across the antimeridian. */
    private fun longitudeSpans(): List<ClosedFloatingPointRange<Double>> {
        // A box written as the whole turn or more is the whole turn.
        if (northEast.longitude - southWest.longitude >= 360.0) return listOf(-180.0..180.0)
        val west = wrapped(southWest.longitude)
        var east = wrapped(northEast.longitude)
        // An east edge on the antimeridian is written 180 and wraps to -180.
        if (east == -180.0 && northEast.longitude > southWest.longitude) east = 180.0
        return if (west <= east) listOf(west..east) else listOf(west..180.0, -180.0..east)
    }

    private companion object {
        /** A longitude from -180 up to 180, and 180 itself as it is written. */
        fun wrapped(longitude: Double): Double {
            if (longitude >= -180.0 && longitude <= 180.0) return longitude
            val turn = (longitude + 180.0) % 360.0
            return (if (turn < 0.0) turn + 360.0 else turn) - 180.0
        }
    }
}

/**
 * A tile of the XYZ scheme the web's maps share, as the Swift engine's
 * `ImmersiveMapTileID`: Web Mercator, [zoom] halving the tile's side at
 * each step, [x] counted east from the antimeridian and [y] south from the
 * north edge of the map. It names a square of the ground, not a tile of
 * the map's own archive, so a tile of any zoom can be named, whatever
 * zooms the archive holds.
 *
 * The zoom is held within 0 and [MAXIMUM_ZOOM], the x wraps round the
 * antimeridian (a column past the last is the first again) and the y is
 * held within the map.
 */
class ImmersiveMapTileID(zoom: Int, x: Int, y: Int) {
    val zoom: Int = zoom.coerceIn(0, MAXIMUM_ZOOM)
    val x: Int = Math.floorMod(x, 1 shl this.zoom)
    val y: Int = y.coerceIn(0, (1 shl this.zoom) - 1)

    /** The tile's box in degrees. */
    val bounds: ImmersiveMapGeoBounds
        get() {
            val count = (1 shl zoom).toDouble()
            return ImmersiveMapGeoBounds(
                GeoCoordinate(latitude((y + 1) / count), x / count * 360.0 - 180.0),
                GeoCoordinate(latitude(y / count), (x + 1) / count * 360.0 - 180.0),
            )
        }

    /** The middle of the tile's square on the map, which is north of the middle of its latitudes. */
    val center: GeoCoordinate
        get() {
            val count = (1 shl zoom).toDouble()
            return GeoCoordinate(latitude((y + 0.5) / count), (x + 0.5) / count * 360.0 - 180.0)
        }

    /** The tile one zoom up that holds this one, null at zoom 0. */
    val parent: ImmersiveMapTileID?
        get() = if (zoom > 0) ImmersiveMapTileID(zoom - 1, x shr 1, y shr 1) else null

    /** The four tiles one zoom down, west to east and north to south, none at [MAXIMUM_ZOOM]. */
    val children: List<ImmersiveMapTileID>
        get() = if (zoom < MAXIMUM_ZOOM) listOf(0 to 0, 1 to 0, 0 to 1, 1 to 1).map { ImmersiveMapTileID(zoom + 1, x * 2 + it.first, y * 2 + it.second) } else emptyList()

    override fun equals(other: Any?): Boolean = other is ImmersiveMapTileID && zoom == other.zoom && x == other.x && y == other.y

    override fun hashCode(): Int = (zoom * 31 + x) * 31 + y

    /** The tile as `zoom/x/y`. */
    override fun toString(): String = "$zoom/$x/$y"

    companion object {
        /** The deepest zoom a tile is named at. */
        const val MAXIMUM_ZOOM = 24

        /**
         * The tile of [zoom] that holds the coordinate. A latitude past the
         * map's edge (about 85.05 degrees) gives the tile of the edge.
         */
        fun containing(coordinate: GeoCoordinate, zoom: Int): ImmersiveMapTileID {
            val level = zoom.coerceIn(0, MAXIMUM_ZOOM)
            val count = (1 shl level).toDouble()
            val latitude = Math.toRadians(coordinate.latitude.coerceIn(-MAXIMUM_LATITUDE, MAXIMUM_LATITUDE))
            val worldY = (1.0 - ln(tan(PI / 4.0 + latitude / 2.0)) / PI) / 2.0
            val worldX = (coordinate.longitude + 180.0) / 360.0
            // A whole turn east or west is the same column, which the tile's own x wraps to.
            return ImmersiveMapTileID(level, floor((worldX - floor(worldX)) * count).toInt().coerceAtMost(count.toInt() - 1), floor(worldY * count).toInt())
        }

        /** The latitude where the Mercator map ends, degrees. */
        private const val MAXIMUM_LATITUDE = 85.0511287798066

        /** The latitude, degrees, of a place down the map: 0 its north edge and 1 its south. */
        private fun latitude(worldY: Double): Double = Math.toDegrees(atan(sinh(PI * (1.0 - 2.0 * worldY))))
    }
}
