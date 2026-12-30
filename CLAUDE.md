# Historical Bangla Reel: reusable edit pipeline

Purpose: edit the next talking-head + AI-scene Reel (1080x1920, 30fps) by changing **data**, not rewriting code.
Reply to the user in Bangla. Read this file first; open a script only when you must change it.

## Quick start for the next video (read this, skip re-reading the scripts)
Edit data only, in this order. Look at stills before the full render; one full render takes about 10 min on 4 cores.
1. `./setup.sh`. Put clips at `raw/c1.mp4..cN.mp4` and convert each to constant 30 fps (`ffmpeg -i in -an -vf fps=30 -crf 10`); take the audio from the original files. Collage at `raw/grid.jpg`.
2. For N clips other than 6, change the `(1,2,3,4,5,6)` tuples in scripts/ and the loop in `render.sh`.
3. `panels.py` -> `sr.py 1..8` -> `scenes.py`; `gaze.py N` per clip; `voice.py`; set `cuts` in `ctc.py`; `ctc.py` -> `words.py`.
4. `script_data.py`: `G` (captions), `BLOCKS`, `EXC`, `BEATS`. Run `timeline.py`; aim for 1:36-1:50.
5. `shots.py`: `SH`, `CO`, `IMP`, `WHIP`, `HIT`, `END`. Music source points and SFX times are in `mix.py`.
6. `./render.sh out/final.mp4` runs matte, talking head, sprites, mix, render and export.
7. Check: loudness -14 LUFS, eyes (`eyes.py`), contact sheet, captions against the spoken words.
Reuse to save credits: `assets/bg_raw.png` (camp background) and everything in `audio/sfx/`.
Finished examples: `reference/ertugrul_ghazi_reel_1080p.mp4` (this pipeline) and `reference/final_reel_1080p.mp4` (Fatih).

## What changes per video
| File | What to edit |
|---|---|
| `scripts/script_data.py` | `G` caption groups (text + word indexes), `RANGE` used source range per clip, `BEATS` pauses |
| `scripts/shots.py` | `SH` shot list, `CO` gold callouts, `END` length |
| `scripts/mix.py` | music `seg(...)` arrangement, `bump(...)` swells, `put(...)` SFX times |
| `scripts/render.py` | `IMP` impact shakes, `WHIP` whip-pan times |
| `scripts/ctc.py` | `cuts` (split long clips at silences, 13-16 s each) |
| `scripts/sr.py` | collage panel coordinates (`scripts/slice.py` prints the edges) |

Everything else (grade, embers, caption style, ducking, limiter) is the house style the user approved. Keep it.
`example/` holds the finished `tl.json`, `words.json`, `co.json`; `reference/` holds the approved video. `raw/`, `audio/` and `assets/` are this video's inputs: replace them for a new one, but reuse `audio/sfx/` to save ElevenLabs credits.

## Steps
```
./setup.sh                                  # once per machine
# put clips at raw/c1.mp4..c4.mp4, collage at raw/grid.jpg
for i in 1 2 3 4; do ffmpeg -y -i raw/c$i.mp4 -ac 1 -ar 48000 audio/raw$i.wav
  ffmpeg -y -i raw/c$i.mp4 -ac 1 -ar 16000 -af "highpass=f=80,afftdn=nr=12" work/a$i.wav; done
venv/bin/python scripts/slice.py ; venv/bin/python scripts/sr.py 1 2 3 4 5 6 7 8   # assets/wide_0N.png
venv/bin/python scripts/scenes.py                                                   # 1080x1920 crops
for i in 1 2 3 4; do venv/bin/python scripts/gaze.py $i; done                       # face landmarks
venv/bin/python scripts/voice.py                                                    # denoise, EQ, compress
venv/bin/python scripts/ctc.py ; venv/bin/python scripts/words.py                   # word timings
# fix spelling + group words in script_data.py, then:
venv/bin/python scripts/timeline.py                                                 # work/tl.json, prints caption times
# write shots.py from those times; add audio/sfx/*.mp3; then:
venv/bin/python scripts/render.py still 0.7 20 45                                   # cheap look check -> work/st_*.jpg
./render.sh out/final_reel.mp4
venv/bin/python scripts/eyes.py             # eye strips; run before deleting work/parts
```
The scripts assume 4 clips. For another count, change the `(1,2,3,4)` tuples and loops.
For a small change, re-run `render.py START END` only for the 135-frame chunks it touches, then the final ffmpeg command of `render.sh`.

## Added in the Ertugrul video (6 clips, new background)
- Labelled collage: `scripts/panels.py` cuts panels and inpaints the titles; then `sr.py` upscales `assets/panel_0N.png`.
- `raw/cN.mp4` are first converted to constant 30 fps, so frame = int(source time * 30).
- `script_data.py`: `BLOCKS` = story order (a clip may be split and moved), `EXC` = removed source spans, float word times are allowed.
- Background: `scripts/matte.py WORKER N` (RobustVideoMatting ONNX, GitHub release v1.0.0 `rvm_resnet50_fp32.onnx` -> `models/rvm.onnx`; 4 workers with T=1 take about 7 min). `thx.py` adds a solid face/beard mask and clean edge colour, `render.py: plate()/th()` composites over `assets/bg_raw.png` with light wrap, rim light and parallax.
- Order: timeline -> shots -> matte (all workers) -> thx 1..6 -> sprites -> mix -> render. A new talking-head range needs matte + thx again.
- `CO` has a 6th value: the y position. Check that a title does not cover a face.
- Speed is 1.18 here (`timeline.py`, `thx.py`, `mix.py`).
- A few ElevenLabs free generations at once can be refused as "busy"; nothing is charged.

## Osman Ghazi video (3 clips, branch claude/osman-ghazi-reel)
- Scene numbers in `shots.py`: 1-8 = Osman art, 11-18 = the Ertugrul `wide_01..08` reused as B-roll. To rebuild: copy `assets/wide_0N.png` to `assets/wide_1N.png`, copy `assets/osman/panel_0N.png` over `assets/panel_0N.png`, then run `sr.py`.
- The raw clips are not in git. They were mirrored selfies: `hflip` makes shirt text readable. An HLG .mov needs tone mapping; `GAIN` in `render.py` matches its exposure.
- `SPEED` lives in `script_data.py` only. `cuts.py` finds the ASR split points. `gazeq.py` reports off-lens looks, `check_words.py` re-reads the final mix.
- Do not re-render parts while the final ffmpeg export is running: it corrupts the export.

## User preferences
- Moustache: remove only loose hair over the lip, never make it small. `stache.py` closes dark strands with nearby real skin. Do not paint colour there: v1 did, and the user saw it as fake.
- Eyes on the lens only. Cover off-camera or downward looks with a scene; normal blinks are fine.
- Keep the salam at the end, then a 3-4 s closing scene with the music's last hit. Check the end of each clip before setting `RANGE`: here the salam was first cut by mistake and then added by hand to `tl.json`, so re-running `timeline.py` with this `RANGE` drops it.
- Solemn ney/oud/daf music only; no pop, trap or EDM. Voice always clearly on top.
- A visual change every 3-5 s; callouts must not cover faces.

## Lessons (do not rediscover)
- Whisper large-v3 int8 on CPU: too slow, no timestamps. The omnilingual CTC model gives near-perfect Bangla and 20 ms timings. Numbers may be missing: time them from audio energy.
- Never use ffmpeg `drawtext` for Bangla; captions are Chromium PNG sprites.
- ncnn Real-ESRGAN: use `.clone()` on the input Mat and turn fp16/bf16 off, or the output is corrupt.
- Voice speed 1.15x with `rubberband` (formants preserved). `mix.py` measures and removes its latency.
- Limiter target -14 LUFS, peak -1.5 dB. Music sits about 19 dB under the voice.
- Keep embers off the face; keep scene windows `h` >= 0.6 or upscaling shows.
- ElevenLabs: 60 s of music cost 900 credits and all SFX about 177. Loop the music by bars. A free plan may not cover commercial use.
- GitHub refuses files over 100 MB, so the full-quality export (177 MB) is not here.

## ElevenLabs prompts (the results are in `audio/sfx/`)
Music, `eleven_music_v2_5`, 60 s, instrumental, 70 BPM: "Solemn, high-tension historical Ottoman documentary underscore. Slow 70 BPM in a Hijaz makam mood. Opens with a haunting breathy solo ney flute over a very low dark drone, sparse oud phrases. Deep Ottoman daf, bendir and davul war drums join by ten seconds with low suspenseful cello and bass strings, forming a steady ominous marching pulse. In the last third it rises to a grand, majestic, victorious climax, then resolves to a quiet reflective ney and drone. No synth beats, no trap, no EDM, no pop, no modern drum kit."

SFX, `eleven_text_to_sound_v3`, saved as `audio/sfx/<name>.mp3`:
- cannon 5s: Thunderous medieval bombard cannon blast, huge low-end explosion, long rolling distant rumble tail
- boom 4s: Deep sub-bass boom, single heavy low impact with long dark decaying tail
- riser 3s: Low tension riser, dark strings and rumble swelling steadily to a sudden stop
- chain 6s: Massive heavy iron chain links dragging and clanking slowly, over lapping harbor water
- ship 8s: Large wooden ship hull creaking and groaning, thick ropes straining under tension, night wind
- harbor 7s: Quiet harbor waves lapping against stone at dawn, soft eerie wind, distant wood creak
- breach 6s: Massive stone wall and gate collapsing, heavy boulders crashing, debris falling, fire embers crackling after
- horn 5s: Deep ancient war horn blast, single long majestic low brass note, large open valley echo
- whoosh 1.2s: Soft low-pitched airy whoosh passing by, smooth, muffled, short
- wind 8s: Distant cold wind howling over high stone battlements, low steady gusts
