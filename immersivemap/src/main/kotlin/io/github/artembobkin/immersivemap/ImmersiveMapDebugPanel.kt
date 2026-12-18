// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.artembobkin.immersivemap.engine.DebugPanel
import io.github.artembobkin.immersivemap.engine.DebugReport
import java.util.Locale

/** What the debug panel shows of a frame: the engine's report, what the frame cost the CPU, and how often frames come. */
internal class DebugFrame(val report: DebugReport, val cpuMillis: Double, val framesPerSecond: Double)

/** The panel's sizes are pixels of a screen at three pixels a dp. */
private const val REFERENCE_DENSITY = 3f

/**
 * The debug panel over the map (`ImmersiveMapSettings.debugPanel`): where
 * the camera stands, what the frames draw and cost, and the camera's zoom
 * large in the top trailing corner. A development aid: nothing of it is
 * composed or reported while it is off, and it takes no touch.
 */
@Composable
internal fun BoxScope.ImmersiveMapDebugOverlay(panel: DebugPanel, frame: DebugFrame?) {
    val color = Color(panel.textColor.getOrElse(0) { 1f }, panel.textColor.getOrElse(1) { 1f }, panel.textColor.getOrElse(2) { 1f })
    // A light edge keeps the text read over a dark map and a light one.
    val edge = Shadow(Color.White.copy(alpha = 0.85f), blurRadius = 3f)
    val coordinates = TextStyle(color = color, fontSize = (panel.coordinateScale / REFERENCE_DENSITY / 1.6f).sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold, shadow = edge)
    val diagnostics = TextStyle(color = color, fontSize = (panel.diagnosticsScale / REFERENCE_DENSITY / 1.6f).sp, fontFamily = FontFamily.Monospace, shadow = edge)
    val report = frame?.report
    Column(
        Modifier.align(Alignment.TopStart).padding(start = (panel.leftPadding / REFERENCE_DENSITY).dp, top = (panel.topPadding / REFERENCE_DENSITY).dp),
        verticalArrangement = Arrangement.spacedBy((panel.sectionSpacing / REFERENCE_DENSITY).dp),
    ) {
        if (report == null) {
            BasicText("no frame yet", style = diagnostics)
            return@Column
        }
        val camera = report.camera
        BasicText(
            String.format(Locale.US, "%.5f, %.5f\nzoom %.2f  bearing %.0f°  pitch %.0f°", camera[0], camera[1], camera[2], Math.toDegrees(camera[3]), Math.toDegrees(camera[4])),
            style = coordinates,
        )
        val drawn = report.frame
        val gpu = report.gpuMilliseconds?.let { String.format(Locale.US, "%.1f ms", it) } ?: "n/a"
        BasicText(
            String.format(
                Locale.US,
                "%s  planned at %.2f, tiles of %d\ntiles %d drawn, %d on their way\nin memory %d tiles, %.0f MB\nlabels %d  pins %d\nCPU %.1f ms  GPU %s  %.0f fps",
                if (drawn.isSpherical) "globe" else "plane", report.planningZoom, drawn.targetZoom,
                drawn.tiles.toInt(), report.pendingTiles.toInt(),
                drawn.residentTiles.toInt(), drawn.residentMegabytes,
                drawn.labels.toInt(), drawn.pins.toInt(),
                frame.cpuMillis, gpu, frame.framesPerSecond,
            ),
            style = diagnostics,
        )
    }
    if (panel.showsZoomBadge && report != null) {
        BasicText(
            String.format(Locale.US, "%.2f", report.camera[2]),
            // Above the panel's lines, which may run the view's width.
            Modifier.align(Alignment.TopEnd).padding(top = (panel.topPadding / REFERENCE_DENSITY - 44f).coerceAtLeast(4f).dp, end = 12.dp).background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(10.dp)).padding(horizontal = 10.dp, vertical = 4.dp),
            style = TextStyle(color = Color.White, fontSize = 26.sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold),
        )
    }
}
