// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChange
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

private const val BEARING_STEP_DEGREES = 15.0
private const val PITCH_STEP_DEGREES = 5.0
private val PANEL_WIDTH = 248.dp
private val PANEL_SHAPE = RoundedCornerShape(8.dp)
private val THUMB_SIZE = 22.dp
private val TRACK_HEIGHT = 8.dp
private val TRACK_FILL = Color(red = 0.02f, green = 0.55f, blue = 0.95f)

/** The glyphs of the panel's buttons, drawn here: the library ships no icons. */
private enum class CameraGlyph { ROTATE_LEFT, NORTH, ROTATE_RIGHT, TILT_DOWN, LEVEL, TILT_UP }

/**
 * The panel of [ImmersiveMap]'s camera controls over the map, at the
 * middle of its end edge, driving [controller]. It hears the camera
 * through a slot of its own, so the app's
 * [ImmersiveMapCameraController.onCameraSnapshotChanged] stays the app's.
 */
@Composable
internal fun BoxScope.ImmersiveMapCameraControlsOverlay(controller: ImmersiveMapCameraController, maximumPitch: Float?) {
    var live by remember(controller) { mutableStateOf(controller.currentCameraSnapshot()) }
    DisposableEffect(controller) {
        controller.controlsListener = { live = it }
        controller.currentCameraSnapshot()?.let { live = it }
        onDispose { controller.controlsListener = null }
    }
    // Before the map's first frame the camera is taken as free to turn, and to tilt as far as the app said.
    val heard = live ?: ImmersiveMapCameraSnapshot(ImmersiveMapCameraPosition(0.0, 0.0, 0.0), PI.toFloat(), 0f, maximumPitch ?: 0f, false, 0.0, null, 0.0)
    val ceiling = maximumPitch?.coerceIn(heard.minimumPitch, heard.maximumPitch) ?: heard.maximumPitch
    val snapshot = heard.copy(maximumPitch = ceiling)
    ImmersiveMapCameraControlPanel(
        snapshot,
        onChange = {
            val held = snapshot.clampedPosition(it)
            controller.setCameraAngleTarget(held.bearing, held.pitch)
        },
        modifier = Modifier.align(Alignment.CenterEnd).windowInsetsPadding(WindowInsets.safeDrawing).padding(end = 18.dp),
    )
}

/**
 * The camera's on-screen controls: the bearing and the pitch, each with
 * its buttons and a slider, held to what [cameraSnapshot] says the camera
 * may take. [onChange] is given the position the user asked for.
 * [ImmersiveMap] shows the panel itself with `cameraControls = true`.
 * This is the panel alone, for an app that places it where it likes.
 */
@Composable
fun ImmersiveMapCameraControlPanel(cameraSnapshot: ImmersiveMapCameraSnapshot, onChange: (ImmersiveMapCameraPosition) -> Unit, modifier: Modifier = Modifier) {
    var draftBearing by remember { mutableStateOf<Double?>(null) }
    var draftPitch by remember { mutableStateOf<Double?>(null) }
    var isScrubbing by remember { mutableStateOf(false) }
    val position = cameraSnapshot.position
    // While the user scrubs, the camera catches up with the target a frame at a time: the slider
    // stays on the target, or the camera's lag would pull its thumb back every frame.
    LaunchedEffect(position) {
        if (!isScrubbing) {
            draftBearing = null
            draftPitch = null
        }
    }
    val bearing = draftBearing ?: normalizedDegrees(Math.toDegrees(position.bearing.toDouble()))
    val pitch = draftPitch ?: Math.toDegrees(position.pitch.toDouble())
    val limit = Math.toDegrees(cameraSnapshot.maximumAbsoluteBearing.toDouble())
    val bearingRange = if (limit >= 180.0) -180.0..179.0 else -limit..limit
    val pitchRange = Math.toDegrees(cameraSnapshot.minimumPitch.toDouble())..Math.toDegrees(cameraSnapshot.maximumPitch.toDouble())

    fun apply(bearingDegrees: Double, pitchDegrees: Double) =
        onChange(position.copy(bearing = Math.toRadians(normalizedDegrees(bearingDegrees)).toFloat(), pitch = Math.toRadians(pitchDegrees).toFloat()))

    fun setBearing(degrees: Double) {
        val normalized = normalizedDegrees(degrees)
        // A value past a cap stays at that cap: normalized first, it would come out at the other one,
        // and one press at the cap would turn the camera across the compass.
        val held = if (normalized in bearingRange) normalized else degrees.coerceIn(bearingRange)
        draftBearing = held
        apply(held, pitch)
    }

    fun setPitch(degrees: Double) {
        val held = degrees.coerceIn(pitchRange)
        draftPitch = held
        apply(bearing, held)
    }

    Column(
        modifier
            .shadow(14.dp, PANEL_SHAPE, clip = false, ambientColor = Color.Black.copy(alpha = 0.28f), spotColor = Color.Black.copy(alpha = 0.28f))
            .width(PANEL_WIDTH)
            .clip(PANEL_SHAPE)
            .background(Color.Black.copy(alpha = 0.48f))
            .border(1.dp, Color.White.copy(alpha = 0.14f), PANEL_SHAPE)
            // A touch on the panel is the panel's, not the map's under it.
            .pointerInput(Unit) { detectTapGestures { } }
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        BasicText("Camera", style = TextStyle(color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.SemiBold))
        CameraControlSection("Rotate", formattedDegrees(bearing)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                CameraGlyphButton(CameraGlyph.ROTATE_LEFT, "Rotate left 15 deg") { setBearing(bearing - BEARING_STEP_DEGREES) }
                CameraGlyphButton(CameraGlyph.NORTH, "Reset north") { setBearing(0.0) }
                CameraGlyphButton(CameraGlyph.ROTATE_RIGHT, "Rotate right 15 deg") { setBearing(bearing + BEARING_STEP_DEGREES) }
            }
            CameraScrubSlider(bearing, bearingRange, "Rotate", onEditingChanged = { isScrubbing = it }) { setBearing(it) }
        }
        Box(Modifier.fillMaxWidth().height(1.dp).background(Color.White.copy(alpha = 0.2f)))
        CameraControlSection("Tilt", formattedDegrees(pitch)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                CameraGlyphButton(CameraGlyph.TILT_DOWN, "Tilt down 5 deg") { setPitch(pitch - PITCH_STEP_DEGREES) }
                CameraGlyphButton(CameraGlyph.LEVEL, "Reset tilt") { setPitch(0.0) }
                CameraGlyphButton(CameraGlyph.TILT_UP, "Tilt up 5 deg") { setPitch(pitch + PITCH_STEP_DEGREES) }
            }
            CameraScrubSlider(pitch, pitchRange, "Tilt", onEditingChanged = { isScrubbing = it }) { setPitch(it) }
        }
    }
}

@Composable
private fun CameraControlSection(title: String, value: String, content: @Composable () -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Bottom) {
            BasicText(title, style = TextStyle(color = Color.White.copy(alpha = 0.82f), fontSize = 12.sp, fontWeight = FontWeight.Medium))
            Spacer(Modifier.weight(1f))
            BasicText(value, style = TextStyle(color = Color.White.copy(alpha = 0.88f), fontSize = 12.sp, fontWeight = FontWeight.Medium))
        }
        content()
    }
}

@Composable
private fun CameraGlyphButton(glyph: CameraGlyph, help: String, onClick: () -> Unit) {
    val shape = RoundedCornerShape(8.dp)
    Canvas(
        Modifier
            .size(40.dp, 34.dp)
            .clip(shape)
            .background(Color.White.copy(alpha = 0.12f))
            .border(1.dp, Color.White.copy(alpha = 0.16f), shape)
            .clickable(onClickLabel = help, role = Role.Button, onClick = onClick)
            .semantics { contentDescription = help },
    ) { drawGlyph(glyph) }
}

/** A glyph in the middle of the button, in a square of 16 dp. */
private fun DrawScope.drawGlyph(glyph: CameraGlyph) {
    val unit = 1.dp.toPx()
    val stroke = Stroke(width = 1.8f * unit, cap = StrokeCap.Round, join = StrokeJoin.Round)
    val middle = center
    fun at(x: Float, y: Float) = Offset(middle.x + x * unit, middle.y + y * unit)
    fun line(points: List<Offset>) = drawPath(Path().apply {
        moveTo(points[0].x, points[0].y)
        points.drop(1).forEach { lineTo(it.x, it.y) }
    }, Color.White, style = stroke)
    when (glyph) {
        CameraGlyph.ROTATE_LEFT, CameraGlyph.ROTATE_RIGHT -> {
            // Three quarters of a circle open at the top, with an arrow at the end that leads.
            val side = if (glyph == CameraGlyph.ROTATE_RIGHT) 1f else -1f
            val radius = 6.5f * unit
            val start = if (side > 0) -45f else -135f
            drawArc(Color.White, start, side * 270f, false, Offset(middle.x - radius, middle.y - radius), Size(radius * 2, radius * 2), style = stroke)
            val tip = Math.toRadians((start + side * 270f).toDouble())
            val end = Offset(middle.x + radius * cos(tip).toFloat(), middle.y + radius * sin(tip).toFloat())
            line(listOf(Offset(end.x - side * 4.2f * unit, end.y - 0.4f * unit), end, Offset(end.x - side * 0.4f * unit, end.y + 4.2f * unit)))
        }
        CameraGlyph.NORTH -> {
            drawPath(Path().apply {
                moveTo(at(0f, -8f).x, at(0f, -8f).y)
                lineTo(at(5f, 6.5f).x, at(5f, 6.5f).y)
                lineTo(at(0f, 3.5f).x, at(0f, 3.5f).y)
                lineTo(at(-5f, 6.5f).x, at(-5f, 6.5f).y)
                close()
            }, Color.White, style = stroke)
        }
        CameraGlyph.TILT_DOWN -> line(listOf(at(-6f, -3f), at(0f, 3f), at(6f, -3f)))
        CameraGlyph.TILT_UP -> line(listOf(at(-6f, 3f), at(0f, -3f), at(6f, 3f)))
        CameraGlyph.LEVEL -> {
            // The corners of a viewfinder.
            for ((x, y) in listOf(-1f to -1f, 1f to -1f, 1f to 1f, -1f to 1f)) {
                line(listOf(at(7f * x, 3f * y), at(7f * x, 7f * y), at(3f * x, 7f * y)))
            }
            drawCircle(Color.White, 1.4f * unit, middle)
        }
    }
}

/** A slider that follows the finger from where it comes down, with no distance to start it. */
@Composable
private fun CameraScrubSlider(value: Double, range: ClosedFloatingPointRange<Double>, label: String, onEditingChanged: (Boolean) -> Unit, onValue: (Double) -> Unit) {
    val current by rememberUpdatedState(range)
    val changed by rememberUpdatedState(onValue)
    val editing by rememberUpdatedState(onEditingChanged)
    val span = range.endInclusive - range.start
    val progress = if (span > 0.0) ((value.coerceIn(range) - range.start) / span).toFloat() else 0f
    Canvas(
        Modifier
            .fillMaxWidth()
            .height(34.dp)
            .semantics {
                contentDescription = label
                stateDescription = formattedDegrees(value)
            }
            .pointerInput(Unit) {
                val thumb = THUMB_SIZE.toPx()
                fun valueAt(x: Float): Double {
                    val track = (size.width - thumb).coerceAtLeast(1f)
                    val share = ((x - thumb / 2).coerceIn(0f, track) / track).toDouble()
                    return (current.start + (current.endInclusive - current.start) * share).coerceIn(current.start, current.endInclusive)
                }
                awaitEachGesture {
                    val down = awaitFirstDown()
                    down.consume()
                    editing(true)
                    changed(valueAt(down.position.x))
                    while (true) {
                        val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                        if (change.positionChange() != Offset.Zero) changed(valueAt(change.position.x))
                        change.consume()
                        if (!change.pressed) break
                    }
                    editing(false)
                }
            },
    ) {
        val thumb = THUMB_SIZE.toPx()
        val track = TRACK_HEIGHT.toPx()
        val thumbX = thumb / 2 + (size.width - thumb).coerceAtLeast(1f) * progress
        val top = (size.height - track) / 2
        val round = CornerRadius(track / 2)
        drawRoundRect(Color.White.copy(alpha = 0.14f), Offset(0f, top), Size(size.width, track), round)
        drawRoundRect(TRACK_FILL, Offset(0f, top), Size(thumbX, track), round)
        drawCircle(Color.Black.copy(alpha = 0.22f), thumb / 2 + 1.dp.toPx(), Offset(thumbX, size.height / 2 + 1.5f.dp.toPx()))
        drawCircle(Color.White, thumb / 2, Offset(thumbX, size.height / 2))
    }
}

/** Degrees between minus 180 and 180. */
private fun normalizedDegrees(degrees: Double): Double {
    val value = degrees % 360.0
    return if (value > 180.0) value - 360.0 else if (value < -180.0) value + 360.0 else value
}

private fun formattedDegrees(degrees: Double) = "${degrees.roundToInt()} deg"
