#!/usr/bin/env bash
# sprites -> talking-head frames -> mix -> parallel render -> final mp4   (about 12 min on 4 cores)
set -euo pipefail
cd "$(dirname "$0")"
PY=venv/bin/python; OUT=${1:-out/final_reel.mp4}
rm -f work/parts/*.mp4
for w in 0 1 2 3; do T=1 $PY scripts/matte.py $w 4 & done; wait
PYTHONPATH=scripts $PY -c "import json;from shots import CO;json.dump([c[:5] for c in CO],open('work/co.json','w'))"
node scripts/sprites.js
for i in 1 2 3 4 5 6; do $PY scripts/thx.py $i & done; wait
$PY scripts/mix.py
N=$(PYTHONPATH=scripts $PY -c "from shots import END;print(round(END*30))")
seq 0 135 $((N-1)) | awk -v n=$N '{e=$1+135; print $1, (e>n?n:e)}' | xargs -P 4 -L 1 $PY scripts/render.py
ls "$PWD"/work/parts/*.mp4 | sort | sed "s#^#file '#;s#\$#'#" > work/cat.txt
ffmpeg -y -v error -f concat -safe 0 -i work/cat.txt -i work/mix.wav -map 0:v -map 1:a -c:v libx264 -preset medium -crf 18 \
  -profile:v high -pix_fmt yuv420p -maxrate 24M -bufsize 36M -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 320k -ar 48000 -movflags +faststart "$OUT"
ffprobe -v error -show_entries stream=codec_name,width,height,duration,nb_frames -of compact "$OUT"
