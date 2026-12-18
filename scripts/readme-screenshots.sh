#!/usr/bin/env bash
# Copyright (c) 2025-2026 Artem Bobkin.
# SPDX-License-Identifier: MIT
#
# Takes the README's pictures on a connected phone: the views of the Swift
# engine's README (../ImmersiveMap/Tools/ReadmeFrames/frames.json), each from a
# cold start of the demo app, into Assets/readme-<name>.avif.
#
#   ./gradlew :app:installDebug           # the demo with the intent bridge
#   scripts/readme-screenshots.sh         # every view
#   scripts/readme-screenshots.sh rome    # the views whose name holds "rome"
#
# Each view is drawn in landscape, the map in the middle of the screen at the
# Swift frames' shape (2400 x 1720 pixels, 1200 x 860 points) and at the density
# that makes it 860 points tall, so a view frames the place as the Swift and web
# pictures do. The map is cut out of the screen by its bounds, which the app logs
# with the line that says the view is settled, and written by avifenc as the
# Swift tool writes its frames. The phone must be unlocked. Its internet goes
# through the Mac's proxy on port 10808, reversed here.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
FRAMES="$HERE/../ImmersiveMap/Tools/ReadmeFrames/frames.json"
OUT="$HERE/Assets"
ONLY="${1:-}"
ADB=(adb -d)
APP=io.github.artembobkin.immersivemap.demo
TIMEOUT=${READMEFRAMES_TIMEOUT:-120}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT"
command -v avifenc >/dev/null || { echo "No avifenc: brew install libavif" >&2; exit 1; }
"${ADB[@]}" reverse tcp:10808 tcp:10808 >/dev/null
if "${ADB[@]}" shell dumpsys window | grep -q "isKeyguardShowing=true"; then
  echo "The phone is locked: unlock it and run again." >&2
  exit 1
fi

# One line per view: name, then the extras of `am start`, quoted for the phone's shell.
python3 -I - "$FRAMES" "$ONLY" > "$WORK/views" <<'PY'
import json, math, sys
frames, only = json.load(open(sys.argv[1])), sys.argv[2]
for f in frames:
    if only and only not in f["name"]:
        continue
    camera = [f.get("latitude", 0), f.get("longitude", 0), f.get("zoom", 2),
              math.radians(f.get("bearing", 0)), math.radians(f.get("pitch", 0))]
    extras = ["--es camera " + ",".join(f"{v:.6f}" for v in camera),
              "--ez relief true --ez clean true --ez landscape true",
              "--ef aspect 1.3953488 --ef mapHeightPoints 860"]
    if f.get("theme") == "night":
        extras.append("--ez night true")
    if f.get("pins"):
        pins = ";".join(f'{p["id"]},{p["latitude"]},{p["longitude"]},{p["image"]}' for p in f["pins"])
        extras.append(f"--es pins '{pins}'")
    for m in f.get("sceneModels", []):
        # Android reads no USDZ: the app carries the same model as OBJ (models/spot.obj).
        extras.append(f'--es spot {m["latitude"]},{m["longitude"]},{m.get("headingDegrees", 0)},{m.get("fitDiameterMeters", 0)}')
    width = 2400 if f.get("layout") == "full" else 1600
    print(f["name"], width, " ".join(extras), sep="\t")
PY

while IFS=$'\t' read -r -u 3 name width extras; do
  "${ADB[@]}" shell am force-stop "$APP"
  "${ADB[@]}" logcat -c
  "${ADB[@]}" shell "am start -W -n $APP/.MainActivity $extras" >/dev/null
  bounds=""
  for _ in $(seq "$TIMEOUT"); do
    sleep 1
    bounds=$("${ADB[@]}" logcat -d -s ImmersiveMapDemo:I | sed -n 's/.*settled \([0-9]* [0-9]* [0-9]* [0-9]*\).*/\1/p' | tail -1)
    [ -n "$bounds" ] && break
  done
  if [ -z "$bounds" ]; then
    echo "$name: did not settle in ${TIMEOUT} s, skipped" >&2
    continue
  fi
  read -r x y w h <<<"$bounds"
  "${ADB[@]}" exec-out screencap -p > "$WORK/$name.png"
  # The map's own rectangle, scaled down to the Swift tool's width when wider, the height kept even.
  ffmpeg -loglevel error -y -i "$WORK/$name.png" \
    -vf "crop=$w:$h:$x:$y,scale='trunc(min($width,iw)/2)*2':-2:flags=lanczos" "$WORK/$name-map.png"
  avifenc --qcolor 70 --speed 4 --yuv 420 --ignore-exif --ignore-xmp "$WORK/$name-map.png" "$OUT/$name.avif" >/dev/null
  echo "$name: ${w}x${h} at $x,$y"
done 3< "$WORK/views"
"${ADB[@]}" shell am force-stop "$APP"
