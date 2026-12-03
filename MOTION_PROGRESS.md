# Motion AI: milestones

The engineering log of [Motion AI](MOTION.md), newest first. Numbers are from a MacBook Air M2 at 1080p with the internal reference model; the open-data model will be measured the same way. The source of each number is the internal progress log entry of the same date.

| Version | Date | Summary |
|---|---|---|
| 1.0.1-beta | 2026-12-03 | iPhone: motion fields copied out of VideoToolbox, a search that never answers is abandoned and the session recreated |
| 1.0-beta | 2026-12-01 | Public package is Motion AI only: three stages, dissolve fallback, contention guard, bundled open-data model |


## Every frame size (2026-12-03)

**How.** 1.3.0 only swapped two-byte sizes in place, so frames under 1024 px a side (720p: 90 cells high) were refused. The reshape now re-encodes the spec: it walks the protobuf from the top, descends only into the length-delimited fields that hold a size to change, writes the new varints and recomputes every enclosing length. Any frame up to 3840 wide with both sides a multiple of 8 works; letterboxed films can be fed without padding.

**Measured** (MacBook Air M2, 2x skip-one on the same 59.94 FPS handheld clip, scaled):

| Size | Blend (Y / edge / steady) | Motion AI (Y / edge / steady) | AI pairs | Neural Engine p50 | Made frames, p50 / p95 |
|---|---|---|---|---|---|
| 1280 x 720 | 33.73 / 21.34 / 28.95 dB | **40.73 / 27.73 / 37.54 dB** | 120 / 120 | 0.4 ms | 7.3 / 9.1 ms |
| 1920 x 1080 | 33.53 / 20.47 / 28.73 dB | **41.07 / 27.06 / 37.85 dB** | 120 / 120 | 0.8 ms | 9.0 / 12.2 ms |
| 2560 x 1440 | 33.46 / 19.99 / 28.66 dB | **41.19 / 26.66 / 38.03 dB** | 120 / 120 | 1.4 ms | 16.3 / 16.9 ms |
| 3840 x 2160 | 33.36 / 19.25 / 28.56 dB | **41.38 / 25.43 / 38.14 dB** | 120 / 120 | 3.2 ms | 31.6 / 45.2 ms |

A 1920 x 800 letterboxed 23.976 FPS scene in film mode: 116 of 120 pairs AI frames (2 late, 2 busy). 1080p results are the same as before (gameplay skip-one 38.09 dB).

## 4K frames (2026-12-03)

**How.** The model is convolutions only (no reshape, no fixed-size op), so its weights work at any raster. Its spec stores the 1080p raster (135 x 240 cells) in the feature descriptions and in every tensor type of the program. On load, `MotionAIModel` writes a copy of the package with those sizes changed to the session's (270 x 480 for 4K), compiles it and caches it. Both sizes are two-byte varints, so no message length changes; the result reshapes back to the original byte for byte. Any frame of at least 1024 px a side (cells >= 128) works this way, 1440p included. The AI's grace after the stage's decision grows with the frame (4K: x 2.5).

**Measured** (MacBook Air M2, a 3840 x 2160 59.94 FPS handheld clip):

| Mode | Blend (Y / edge / steady) | Motion AI (Y / edge / steady) | AI pairs | Made frames, p50 / p95 |
|---|---|---|---|---|
| 2x skip-one | 33.36 / 19.25 / 28.56 dB | **41.38 / 25.43 / 38.14 dB** | 120 / 120 | 31.6 / 45.2 ms |
| Film 60 phases | 31.92 / 19.36 / 30.20 dB | **35.75 / 21.09 / 33.26 dB** | 67 / 70 | 51.2 / 123.6 ms |
| Film 120 phases | 32.50 / 20.44 / 32.55 dB | **35.22 / 21.89 / 34.32 dB** | 60 / 70 (9 fades) | 50.8 / 257.7 ms |

Neural Engine 2.7 to 3.7 ms per pair (p50). On this M2 only 2x keeps close to real time at 4K; the film modes take longer than a 24 FPS frame (41.7 ms), so they suit faster chips or offline conversion. 1080p is unchanged (38.09 dB skip-one).

## Film 120: 24 -> 120 FPS (2026-12-03)

**How.** 120 / 24 = 5: every source frame is shown, then the frames at t = 0.2, 0.4, 0.6 and 0.8. One pair's work now runs five passes (0.2, 0.4, 0.5, 0.6, 0.8; the t = 0.5 pass keeps the pair work and its frame is not shown). The phase-own grid scratch and the refiner's per-frame slots went from three to five; the Neural Engine prediction is still one per pair. 2x (38.09 dB) and film 60 (34.74 dB) are unchanged.

**Measured** (MacBook Air M2, 1080p, `motion-bench --film120`, same 60 FPS clips and scoring as film 60):

| Clip | Time-weighted blend (Y / edge / steady) | Motion AI (Y / edge / steady) | Made frames, p50 / p95 |
|---|---|---|---|
| Handheld camera, 59.94 FPS | 31.72 / 21.45 / 31.72 dB | **34.26 / 23.02 / 33.35 dB** | 19.9 / 24.4 ms |
| Fast-cut music video, 60 FPS | 24.49 / 15.61 / 24.61 dB | **25.97** / 14.74 / **24.77** dB | 25.4 / 30.2 ms |

Inside the 41.7 ms of a 24 FPS pair with room to spare. On a 10 s 23.976 FPS drama scene, 231 of 240 pairs were AI frames, 9 dissolves held for fades.

## Film mode: 24 -> 60 FPS (2026-12-03)

**Why.** Movies and series are 24 FPS (23.976). On a 60 Hz screen the usual 3:2 pulldown shows frames for 50 and 33 ms by turns, which judders on pans. 60 / 24 = 2.5 made frames per source frame, at uneven phases the 2x and 4x modes do not make.

**How.** Output frame n sits at source time 0.4 n. After an even source frame the pair makes t = 0.4 and 0.8; after an odd one, t = 0.2 and 0.6 (the odd source frame itself is not shown). The motion-field stage compiles its per-phase kernels for 0.2, 0.4, 0.6 and 0.8 and runs three passes per pair (the t = 0.5 pass still does the pair work: cut, rejection, HUD state). The refiner's compose already takes any t. 2x and 4x output is unchanged (same skip-one result on a gameplay recording, 38.09 dB both).

**Measured** (MacBook Air M2, 1080p, `motion-bench --film`: on a 60 FPS clip, frames i and i + 5 form the pair and the real frames i + 1 ... i + 4 score t = 0.2 ... 0.8; the gap is twice a real 24 FPS step):

| Clip | Time-weighted blend (Y / edge / steady) | Motion AI (Y / edge / steady) | Made frames, p50 / p95 |
|---|---|---|---|
| Handheld camera, 59.94 FPS | 31.72 / 21.45 / 29.92 dB | **34.75 / 23.26 / 32.47 dB** | 14.8 / 18.3 ms |
| Fast-cut music video, 60 FPS | 24.49 / 15.61 / 22.74 dB | **25.97** / 14.73 / **23.34** dB | 17.4 / 21.3 ms |

A real 24 FPS pair leaves 41.7 ms for the work; the pairs above take under half of it. On a 30 s 23.976 FPS drama scene (letterboxed, padded to 1080p) 710 of 719 pairs were AI frames, 9 were dissolves held for fades. Fast motion with large gaps (the music video's edges) is the weak case, as in the skip-one test.

## iPhone: no more stalled motion search (2026-12-03)

**Problem.** On iPhone the engine stopped making frames a few seconds in: every pair timed out and the caller turned frame generation off. The motion vector buffers returned by VideoToolbox were kept past the search (for the pair's fields and the next pair's seeds), which held VideoToolbox's own small output pool; the next search then waited for a free buffer forever. Macs have a larger pool, so it never showed there.

**Fix.** The vectors are copied into the engine's own buffer pool right away (a few thousand vectors, microseconds). As a safety net, a pair still inside the search 250 ms after its deadline is abandoned, a fresh `VTMotionEstimationSession` is created and the engine continues (`searchRecoveries`, `onEvent` report it). Made frames are byte-identical to 1.0-beta on Mac at 2x and 4x, and timing is unchanged.

## Public package: Motion AI only (2026-12-01)

- The package is now the whole Motion AI chain: stage 1 (motion field, GPU), stage 2 (LayeredMix refiner, Neural Engine), stage 3 (soft OBMC compose, GPU), behind one API (`MotionAI`).
- The model loads from the package's `Resources/` folder (compiled on first use) or from `MFG_AI_MODEL`.
- The package bundles `MotionAI-LayeredMix-open`, trained from random initialization on CC0 procedural scenes and CC BY 3.0 Blender films only (see [DATASETS.md](DATASETS.md)).

## Live check after the contention guard (2026-12-01)

- Camera and map session: 3,445 AI pairs, 76 held (73 fades, 2 while loading, 1 late). Neural Engine 1.1 / 1.5 ms (p50 / p95), made frame 11.4 / 13.5 ms typical. The guard never engaged.
- An earlier session the same morning: Neural Engine 0.8 / 1.4 ms, the guard never engaged.

## Neural Engine contention guard (2026-11-30 → 12-01)

**Problem.** In a live session the prediction went from about 1.4 ms to 5.3 / 5.6 ms (p50 / p95) and 203 of 214 pairs missed their deadline, so nearly every frame was a dissolve. The same build gave 1.4 ms half an hour earlier; it reproduced offline while macOS background services held the Neural Engine. Not a code regression.

**Fix** (`ANEContentionGuard`): when more than 25 % of the last 60 AI pairs are late or busy, the caller shows native real frames (no pair submitted, no added latency). A probe prediction every 15 native frames, off the frame path, times the Neural Engine; 3 probes in a row under 3 ms resume Motion AI. Quick re-entries double the probes needed, up to 12.

## Dissolve instead of a second warp (2026-11-30)

Motion AI becomes the only engine that draws frames. A pair it does not deliver in time (late, busy, loading, a fade) is the plain dissolve of the two real frames, from a deferred buffer that costs nothing on the pairs the AI covers; cuts and rejected pairs repeat the real frame. A model that cannot run is reported (`unavailableReason`) so the caller can show native frames.

## Live stream (2026-11-30)

A 1080p console stream over a long-distance internet route (Wi-Fi 5 GHz), open-world walk:

| | **Motion AI** |
|---|---|
| Made frame, p50 / p95 | **11.10 / 13.70 ms** |
| GPU time per made frame | **7.55 ms** |
| Repeated frames | **0** |
| AI frames that came late | 2 of 4,596 pairs |

Crops of poles, wires, fences and the minimap were clean.

## Live-paced timing (2026-11-30)

Offline, live-paced chain, medians of 3 rounds, p50 / p95:

| | **Motion AI** |
|---|---|
| 30 → 60 FPS | **12.86 / 14.95 ms** |
| 30 → 120 FPS | **19.21 / 23.40 ms** |

What made it fast: the anchored search committed first, the resolve at the head of the compose buffer, and the pack reading the stage's fields directly. The stretch target (1 ms under at 60 FPS) was missed; the remaining gate is the midpoint grid finishing about 0.84 ms after the prediction.

## Wired into the live engine (2026-11-30)

The live chain's AI frames are bit-identical to the offline bench on 1,465 of 1,466 evaluation pairs (the exception is a fade pair, which goes to the dissolve path by design). A race in which a compose could bind the previous pair's grid was found and fixed (the compose now waits until every grid of its own pair is known).

## The shipping chain (2026-11-30)

The chain that ships: stage 1's own midpoint grid as the geometry, the frozen LayeredMix heads, and the soft OBMC compose with the gated fast forms. Y-PSNR on live 60 FPS recordings (skip-one, 66.7 ms gap):

| | Steady sections | Key moments | Regression windows |
|---|---|---|---|
| **Motion AI** | **32.12 dB** | **26.59 dB** | **26.04 dB** |

No rings, HUD clean. Still open: the close-range large-motion mosaic is softened but present, close to what the two endpoint frames can tell.

## What did not work (2026-11-30)

- A residual head on the model and a classical dense-flow refinement seeded by stage 1 both failed: most of the apparent headroom came from an oracle that fitted against the true middle frame, which the two endpoints alone cannot reach.
- A per-subcell secondary-motion bank passed the Neural Engine timing gate but did not beat the single-bank model on quality.

## Warm-up prediction (2026-11-30)

A dummy prediction on separate tensors, started when the pack buffer is committed, brought the paced Neural Engine p50 from 2.0 to 1.7 ms and the made frame p50 down by 0.42 ms (30 → 60) and 0.49 ms (30 → 120), bit-exact.

## LayeredMix passes the Neural Engine timing gate (2026-11-29)

The LayeredMix architecture (random weights, before training) ran with every op on the Neural Engine, paced prediction p95 2.1 ms, and fit the 4x budget. A competing architecture failed the gate (paced p95 3.3 to 3.6 ms). LayeredMix was then trained.
