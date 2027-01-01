#!/bin/bash
# encode.sh <jpg_dir> <audio.wav> <out.mp4>
set -e
T=$(mktemp); for f in "$(realpath "$1")"/[1-6]_*.jpg; do echo "file '$f'"; echo "duration 0.0416666667"; done > "$T"
ffmpeg -v error -y -r 24 -f concat -safe 0 -i "$T" -i "$2" -map 0:v -map 1:a -vf "fps=24,format=yuv420p" -c:v libx264 -preset medium -crf 20 -maxrate 10M -bufsize 20M -c:a aac -b:a 256k -shortest -movflags +faststart "$3"; rm "$T"
