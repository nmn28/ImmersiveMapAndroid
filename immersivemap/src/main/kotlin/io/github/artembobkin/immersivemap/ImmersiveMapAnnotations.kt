// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import android.graphics.Bitmap
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.key
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.graphics.layer.GraphicsLayer
import androidx.compose.ui.graphics.layer.drawLayer
import androidx.compose.ui.graphics.rememberGraphicsLayer
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.unit.Constraints
import kotlin.math.roundToInt

/**
 * The point of an annotation's content that stands on its coordinate, as
 * shares of the content's width and height from its top left.
 */
data class ImmersiveMapAnnotationAnchor(val x: Float, val y: Float) {
    companion object {
        val Center = ImmersiveMapAnnotationAnchor(0.5f, 0.5f)
        val Top = ImmersiveMapAnnotationAnchor(0.5f, 0f)

        /** The middle of the bottom edge: a pin that stands on its place. */
        val Bottom = ImmersiveMapAnnotationAnchor(0.5f, 1f)
    }
}

/**
 * Composables of the app's own kept over places of the map
 * ([ImmersiveMap]'s `annotations`). Each is moved with every frame the
 * map draws, on the flat map, on the globe and through the change between
 * them, and fades out over the globe's horizon. A touch on an
 * annotation is its content's own, a button's or a clickable's, and a
 * touch beside them is the map's. The last item is on top.
 *
 * The content is measured at its own size. An item whose [key] and value
 * stayed what they were is not composed again, so a change of a few
 * items among many costs those few: put what the content shows into the
 * item.
 *
 *     ImmersiveMap(settings, annotations = ImmersiveMapAnnotations(cafes, key = { it.id }, coordinate = { it.place }) { cafe ->
 *         Text(cafe.name)
 *     })
 */
class ImmersiveMapAnnotations<T>(
    internal val items: List<T>,
    internal val key: (T) -> Any,
    coordinate: (T) -> GeoCoordinate,
    internal val anchor: ImmersiveMapAnnotationAnchor = ImmersiveMapAnnotationAnchor.Center,
    internal val content: @Composable (T) -> Unit,
) {
    /** The places as the engine takes them: latitudes and longitudes, one after the other. */
    internal val coordinates: List<Double> = items.flatMap { item -> coordinate(item).let { listOf(it.latitude, it.longitude) } }
}

/** The annotations' places in a frame, with the list they are the places of. */
internal class AnnotationPoints(val coordinates: List<Double>, val points: FloatArray)

/** Lends a video of the map the annotations' pictures while they are composed ([ImmersiveMapTourVideoRecorder]). */
internal class AnnotationCapture {
    @Volatile
    var source: (suspend () -> AnnotationPictures?)? = null

    suspend fun pictures(): AnnotationPictures? = source?.invoke()
}

/** How far aside an annotation the map hides is drawn, pixels: past any view. */
private const val OFF_VIEW = -1.0e6f

/** Below this an annotation at the globe's horizon is neither drawn nor touched. */
private const val SHOWN_ALPHA = 0.0001f

/**
 * The annotations over the map. A frame's places are read as the
 * annotations are placed, so a moving map places them anew and composes
 * and measures nothing.
 */
@Composable
internal fun <T> BoxScope.ImmersiveMapAnnotationsOverlay(annotations: ImmersiveMapAnnotations<T>, capture: AnnotationCapture?, points: () -> AnnotationPoints?) {
    // For a video of the map each annotation is drawn through a layer that keeps its picture.
    val layers = remember(annotations, capture) { arrayOfNulls<GraphicsLayer>(if (capture != null) annotations.items.size else 0) }
    if (capture != null) {
        val density = LocalDensity.current.density
        DisposableEffect(annotations, capture, density) {
            val source: suspend () -> AnnotationPictures? = {
                val bitmaps = layers.map { layer ->
                    // A copy the CPU reads: the layer's own picture may live on the GPU.
                    layer?.takeIf { it.size.width > 0 && it.size.height > 0 }?.toImageBitmap()?.asAndroidBitmap()?.copy(Bitmap.Config.ARGB_8888, false)
                }
                AnnotationPictures(annotations.coordinates, annotations.anchor, bitmaps, density)
            }
            capture.source = source
            onDispose { if (capture.source === source) capture.source = null }
        }
    }
    Layout(
        content = {
            annotations.items.forEachIndexed { index, item ->
                key(annotations.key(item)) {
                    if (capture == null) {
                        Box { annotations.content(item) }
                    } else {
                        val layer = rememberGraphicsLayer()
                        layers[index] = layer
                        Box(
                            Modifier.drawWithContent {
                                layer.record { this@drawWithContent.drawContent() }
                                drawLayer(layer)
                            },
                        ) { annotations.content(item) }
                    }
                }
            }
        },
        modifier = Modifier.matchParentSize().clipToBounds(),
    ) { measurables, constraints ->
        val placeables = measurables.map { it.measure(Constraints()) }
        layout(constraints.maxWidth, constraints.maxHeight) {
            // Places of another list are not these annotations': they wait for a frame of their own.
            val frame = points()?.takeIf { it.coordinates === annotations.coordinates }?.points ?: return@layout
            placeables.forEachIndexed { index, placeable ->
                val at = index * 3
                if (at + 2 >= frame.size) return@forEachIndexed
                val shown = frame[at + 2]
                if (shown <= SHOWN_ALPHA) {
                    // Hidden from the screen and from the fingers, and still drawn once, off the view, where a video takes its picture.
                    if (capture != null) placeable.placeWithLayer(0, 0) { translationX = OFF_VIEW }
                    return@forEachIndexed
                }
                // The engine's points are dp.
                val x = (frame[at] * density - placeable.width * annotations.anchor.x).roundToInt()
                val y = (frame[at + 1] * density - placeable.height * annotations.anchor.y).roundToInt()
                if (shown >= 1f) placeable.place(x, y) else placeable.placeWithLayer(x, y) { alpha = shown }
            }
        }
    }
}
