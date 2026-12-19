// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.net.Uri
import android.system.ErrnoException
import android.system.Os
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException

/**
 * Where a PMTiles archive is, for [ImmersiveMapSettings.tileArchive],
 * [ImmersiveMapSettings.buildingTiles] and
 * [ImmersiveMapSettings.modelArchive]: on a host, read over HTTP range
 * requests, or on the device. An archive on the device is how an app
 * ships a map and renders it with no network at all:
 *
 *     ImmersiveMapSettings(ImmersiveMapStyleFile.day)
 *         .tileArchive(ImmersiveMapTileArchive.asset("city.pmtiles"))
 */
class ImmersiveMapTileArchive private constructor(internal val location: String) {
    override fun equals(other: Any?) = other is ImmersiveMapTileArchive && location == other.location

    override fun hashCode() = location.hashCode()

    override fun toString() = "ImmersiveMapTileArchive($location)"

    companion object {
        /**
         * An archive at a URL, such as `https://tiles.example.com/planet.pmtiles`.
         * A `file:` URL reads the archive from the device.
         */
        fun url(url: String) = ImmersiveMapTileArchive(url)

        /** A file of the device, such as one the app downloaded. */
        fun file(file: File) = ImmersiveMapTileArchive(file.absolutePath)

        /**
         * A file of the app's assets, such as `city.pmtiles`, read in place
         * from the app's package, with nothing copied. The package must
         * keep it uncompressed, which the app's Gradle file says:
         *
         *     android {
         *         androidResources { noCompress += "pmtiles" }
         *     }
         *
         * A compressed asset cannot be read in place, and the map shows
         * why in its place.
         */
        fun asset(path: String) = ImmersiveMapTileArchive(ASSET_PREFIX + path.trimStart('/'))

        private const val ASSET_PREFIX = "asset:/"

        /**
         * A location as the engine reads it: an asset's as the part of the
         * app's package it takes, a `file:` URL with the asset's offset and
         * length, and any other as it is. Throws an [ArchiveAssetException]
         * for an asset that is missing or compressed.
         */
        internal fun resolved(location: String, context: Context): String {
            if (!location.startsWith(ASSET_PREFIX)) return location
            val path = location.removePrefix(ASSET_PREFIX)
            val descriptor = try {
                context.assets.openFd(path)
            } catch (failure: FileNotFoundException) {
                // The asset is there but compressed, or not there at all.
                val isThere = try {
                    context.assets.open(path).close()
                    true
                } catch (missing: IOException) {
                    false
                }
                if (isThere) {
                    throw ArchiveAssetException("The archive asset $path is compressed in the app's package: keep it uncompressed with androidResources { noCompress += \"pmtiles\" }.")
                }
                throw ArchiveAssetException("No archive asset $path in the app's package.")
            }
            return descriptor.use {
                // The package the asset lies in, by the descriptor it was opened with: the base APK or a split.
                val packageFile = try {
                    Os.readlink("/proc/self/fd/${it.parcelFileDescriptor.fd}")
                } catch (failure: ErrnoException) {
                    throw ArchiveAssetException("The package of the archive asset $path cannot be named: ${failure.message}")
                }
                Uri.fromFile(File(packageFile)).buildUpon().encodedFragment("offset=${it.startOffset}&length=${it.length}").build().toString()
            }
        }
    }
}

/** An archive asset that cannot be read in place, the reason its message. */
internal class ArchiveAssetException(message: String) : IOException(message)
