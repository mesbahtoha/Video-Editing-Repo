#!/usr/bin/env bash
# One-time setup (Ubuntu). Needs ffmpeg with rubberband, node + playwright (chromium).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw work/{thf,parts,cap,co} audio/sfx assets out/scenes models/{dn,omni,esrgan}
command -v ffmpeg >/dev/null || { apt-get update && apt-get install -y ffmpeg; }
ldconfig -p | grep -q libEGL || apt-get install -y libegl1 libgles2     # mediapipe needs these
[ -d venv ] || python3 -m venv venv
venv/bin/pip install -q -r requirements.txt
SX=https://github.com/k2-fsa/sherpa-onnx/releases/download
[ -f models/dn/dpdfnet2_48khz_hr.onnx ] || curl -fL -o models/dn/dpdfnet2_48khz_hr.onnx $SX/speech-enhancement-models/dpdfnet2_48khz_hr.onnx
N=sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12
[ -d models/omni/$N ] || curl -fL $SX/asr-models/$N.tar.bz2 | tar xj -C models/omni
[ -f models/face_landmarker.task ] || curl -fL -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
[ -f models/rvm.onnx ] || curl -fL -o models/rvm.onnx https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx
if [ ! -d models/esrgan/models ]; then
  curl -fL -o models/esrgan/r.zip https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip
  (cd models/esrgan && unzip -q r.zip && rm r.zip)
fi
for i in 1 2 3 4 5 6; do [ -f audio/v$i.wav ] || ffmpeg -y -v error -i audio/v$i.flac -c:a pcm_f32le audio/v$i.wav; done
[ -f work/tl.json ] || cp example/*.json work/
echo "setup done"
