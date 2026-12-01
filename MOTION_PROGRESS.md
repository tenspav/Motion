# Motion FrameGen: progress log

The engineering log of the [Motion engine](MOTION.md), newest first. Every Motion experiment adds an entry with its numbers.

Motion has its own version number, separate from the FramePortal app it ships in. It keeps the `-beta` tag until Motion is visually clean enough for **v1.0**.

| Motion | Shipped in FramePortal | Summary |
|---|---|---|
| **v0.8-beta + pop-up guard** | v2.1.33, v2.1.34 (current) | Pop-up guard on by default, exclusive refiner mode (dissolve instead of a second warp); geometry of the live Motion AI engine on Mac |
| v0.8-beta | v2.1.13 to v2.1.32 | Fade and exposure guard, fewer GPU drains (−0.6 to −1.1 ms p50, bit-identical), phase-split 4x behind a switch; later: minimap panel mask and the refiner hook for Motion AI |
| v0.7-beta | v2.1.0 | Non-blocking admission, clean repeat at hard cuts, true midpoint times, side proof fixes the subtitle square |
| v0.6-beta | v1.14.0 | Pass 3 on by default and 1.3 ms (p95 3.1 ms) cheaper than v0.5's; pair-local subtitle guard replaces the overlay lock |
| v0.5-beta | v1.12.0 | Faster pipeline (fused upsample + warp, no CPU waits), occlusion only when proven, soft upsample and per-pixel overlay lock |
| v0.4-beta | v1.10.0 | Frame-border handling, learned static-HUD mask |
| v0.3-beta | (branch only) | Dense anchored fields splatted to the midpoint, context-ring matching, temporal seeding |
| v0.2-beta | v1.9.4 | 5×5 match window, guarded vector median, confidence fallback |
| v0.1-beta | v1.8.0 | First engine: VT 16×16 motion, per-pixel selection, YCbCr warp |

How the numbers are measured:
- **Live:** a 3-minute 1080p session on a MacBook Air M2 with FrameGen at 60 FPS, analyzed from the session's perf trace.
  - Generated frame time: p50 / p95.
  - Missed 60 Hz slots: refreshes with no new frame.
  - Arrival → screen: from the network to the glass, p50 / p95.
  - Late frames: generated frames that missed their slot (the real frame was shown instead).
  - Memory slope: footprint minus the Instant Replay buffer.
- **Real footage (`motion-bench`):** a 22-second 1080p30 HDR gameplay recording (Clip A, driving). Frames i and i+2 make a midpoint, which is scored against the real frame i+1.
  - Y-PSNR covers the whole picture.
  - Edge PSNR covers strong-gradient pixels only: lines, poles, signs and silhouettes.
  - The gap is twice the live 30 → 60 step, so this is a harsh test.
- **Synthetic (an in-app bench, not in this repo):** a camera pan, an occluding object and a static HUD, scored against the exact truth.

## Current standing

| | Apple FrameGen | Motion v0.2-beta | Motion v0.4-beta | Motion v0.6-beta | **Motion v0.8-beta** |
|---|---|---|---|---|---|
| Real footage Y-PSNR | 28.17 dB | 27.85 dB | 28.66 dB | 29.39 dB | **29.43 dB** |
| Real footage edge PSNR | 26.61 dB | 24.81 dB | 26.06 dB | 26.68 dB | **26.72 dB** |
| Steadiness (all pixels) | 24.72 dB | 24.48 dB | 25.23 dB | 25.81 dB | **25.81 dB** |
| Generated frame p50 / p95 (offline bench) | 14.5 / 15.3 ms | ~11 / 15 ms | 12.0 / 13.9 ms | 13.3 / 15.4 ms | **12.68 / 15.35 ms** |
| Synthetic HUD pixels wrong | 2.58 % | 7.6 % | **0.00 %** | **0.00 %** | **0.00 %** |
| Live generated frame p50 / p95 | 22.4 / 26.0 ms | 9.0 / 11.7 ms (11.3 / 21.1 with 60 FPS recording) | not measured | not measured | **11.50 / 14.50 ms** (2026-11-30) |

**Motion AI on top of the v0.8 geometry** (live: same session setup as the v0.8 row; quality: live 60 FPS gameplay recordings, stride 2, Y-PSNR):

| | Motion v0.8 | **Motion AI (r7 LayeredMix)** |
|---|---|---|
| Live made frame p50 / p95 | 11.50 / 14.50 ms | **11.10 / 13.70 ms** |
| Live GPU time per made frame | 8.55 ms | **7.55 ms** |
| Steady sections / key moments / regression windows | 31.97 / 26.10 / 25.65 dB | **32.12 / 26.59 / 26.04 dB** |
| Pop-up box, guard on (mean / worst pair) | 25.01 / 19.53 dB | **26.23 / 20.07 dB** |

**Verdict:** the v0.8 geometry with the pop-up guard is the front half of every live frame. In FramePortal on Mac (v2.1.33 and later) Motion AI is the only live engine: it beats v0.8 on quality and speed, pairs it cannot deliver in time are a plain dissolve, and since v2.1.34 the app falls back to native 30 FPS while macOS holds the Neural Engine. On iOS, and in this repository without a refiner, the geometry makes every frame by itself.

---

## FramePortal v2.1.34: Neural Engine contention guard (2026-12-01)

App side only; `MotionFrameGen.swift` is unchanged by it.

**Problem.** A live test right after v2.1.33 showed the Motion AI prediction at 5.3 / 5.6 ms (p50 / p95) instead of about 1.4 ms, and 203 of 214 pairs late, so nearly every made frame was a dissolve (a ghostly 60 FPS). The same binary had run at 1.4 ms half an hour earlier; offline runs reproduced it while macOS background services were busy on the Neural Engine. Not a code regression: the Neural Engine is shared.

**Fix.**
- **Detect:** when the late + busy share of the last 60 AI pairs (at least 30) is over 25 %, the Neural Engine counts as contended.
- **While contended:** the app does not submit pairs at all; the real frame goes out at once (native 30 FPS). No dissolve, no wait on the engine, zero added latency.
- **Probe:** one warm-up plus timed prediction every 15 native frames, on the Neural Engine queue, off the frame path, never shown. 3 probes in a row under 3.0 ms resume Motion AI; a re-entry within 900 pairs doubles the probe count (up to 12).
- Logged on enter, recover and probes; one notice per session; a HUD tag while paused. Unit-tested as a pure state machine.

---

## FramePortal v2.1.33: Motion AI only, pop-up guard on by default (2026-11-30)

### Pop-up guard

**Problem.** Opening the map and panning it while info boxes fade in or out broke the box text into an 8 px mosaic, under both Motion v0.8 and Motion AI (shared geometry). The brightness under a fading box changes, so every raw match there is poor and the cheapest one is an unrelated look-alike far away.

**Fix** (see [MOTION.md](MOTION.md#since-frameportal-v2133-pop-up-guard)): an outlier vector that fails the forward-backward check falls back to the zero or the camera vector, only on pairs whose field mostly follows the camera pan (gate 0.75; map pairs read 0.76 to 0.85, drives 0.28 to 0.76). The guarded selection is its own pipeline, so pairs under the gate run exactly the previous kernels.

| Pop-up box PSNR, mean / worst pair | Guard off | **Guard on** |
|---|---|---|
| Motion v0.8 | 20.55 / 12.79 dB | **25.01 / 19.53 dB** |
| Motion AI | 21.82 / 16.22 dB | **26.23 / 20.07 dB** |

The regular quality suites (v0.8 and Motion AI) are unchanged. Timing against v2.1.32, 30 → 60 FPS, same-round median: p50 −0.42 / p95 +0.09 ms, inside the noise band.

### Motion AI as the only live engine on Mac

- The refiner hook gains `exclusive`: with it, the engine shows no warp of its own. Pairs the refiner does not deliver (late, error, busy, loading, unsupported, fade) are the plain dissolve (1 − t)·A + t·B; cuts and rejected pairs repeat A, as before.
- A fade is one dissolve run, from its first fade pair to 8 pairs after its last: never AI and dissolve alternating. The fade hysteresis is a pure function (`aiFadeStep`) with its own test.
- `fadeHeld(pair:)` and `repeated(pair:)` report held and repeated pairs, so the app can count them.
- No refiner, or a non-exclusive one that declines: byte-identical to v0.8, as before.

---

## Motion AI: a Neural Engine refiner on Motion's fields (2026-11-24 to 2026-11-30)

Motion AI is a second engine that plugs into Motion through the `MotionPairRefiner` hook (see [MOTION.md](MOTION.md#refiner-hook-motion-ai-interface)). It reuses Motion's VideoToolbox fields, anchored fields, static-HUD state, subtitle mask and final midpoint grid, runs a small model on the Neural Engine, and warps the made frame on the GPU. Motion's own frame stays the per-pair fallback. **The model and its weights are not in this repository**; this log records the architecture and the measurements only.

### Live test (2026-11-30)

A live PS5 stream over a long-distance internet route (Wi-Fi 5 GHz), walking through a game world, Motion AI against Motion v0.8 in the same session setup:

| | Motion v0.8 | **Motion AI** |
|---|---|---|
| Made frame p50 / p95 | 11.50 / 14.50 ms | **11.10 / 13.70 ms** |
| GPU time | 8.55 ms | **7.55 ms** |
| Repeated frames | | **0** |
| Late fallbacks to v0.8 | | 2 of 4,596 pairs |

Poles, wires, fences and the minimap stayed clean in the crops. Pop-up UI boxes (a map's info boxes) still broke up on AI frames (and on v0.8 frames: shared geometry). The pop-up guard fixed both, and Motion AI became the only live Mac engine in v2.1.33 (entry above).

### How it got there

| Step | What changed | Measured |
|---|---|---|
| Timing gate (stand-in model) | Guides → VideoToolbox → Metal pack → Core ML on the Neural Engine → Metal resolve + warp, every tensor a zero-copy FP16 IOSurface | 13 / 13 compute ops on the Neural Engine; prediction alone p50 0.55-0.59 / p95 0.75-0.81 ms; ANE in the chain p50 0.82-1.31 / p95 1.13-1.79 ms (quiet machine, 30 Hz pacing) |
| First live build (2026-11-24) | Model runs in parallel with Motion's own tail; Motion's frame is shown if the AI frame is more than 3 ms late | AI on 98 % of the pairs; made frame 12.58 / 16.99 ms vs v0.8 12.68 / 14.95 ms (p50 / p95, same round) |
| LayeredMix model + Motion's midpoint geometry | Motion's final midpoint grid drives the AI warp; the model blends layers | Steadiness 31.60 dB vs v0.8 31.97 dB on the eval clip; made frame 11.77 / 12.91 ms vs v0.8 13.93 / 15.75 ms (30 → 60), 15.18 / 16.95 vs 22.97 / 26.58 ms (30 → 120) |
| Speed pass | Anchored search first, one resolve + warp buffer, the pack reads the raw fields; Motion's warps deferred and committed only on a fallback | Live path vs v0.8: −0.38 / −0.36 ms (p50 / p95) at 30 → 60, −1.42 / −2.43 ms at 30 → 120, faster in every round |
| Subtitle and fade handling | Subtitle hold pass on AI frames (opt in); a fade-guard pair keeps the next 8 pairs on v0.8 | Engine switches inside the fade windows: 25 → 6 |
| Round 7 model gate (LayeredMix) | Every op on the Neural Engine; paced Neural Engine p95 2.1 ms | Made frame 8.4 ms p50 vs v0.8 11.0 ms in the gate run; the 4x mode fits |
| Soft overlapped warp | The AI warp applied per 3×3 neighbour vector and blended with v0.8's tent, plus v0.8's border handling | Y steady / moments / windows 32.12 / 26.59 / 26.04 vs v0.8 31.97 / 26.10 / 25.65 dB |
| Live path trim | Anchors committed first, resolve at the head of the warp buffer, raw-field pack | Live-paced chain, medians of 3 rounds: 30 → 60 12.86 / 14.95 vs v0.8 13.34 / 15.27 ms; 30 → 120 19.21 / 23.40 vs 19.50 / 25.62 ms, faster in every round |

With no refiner set, Motion's output is byte-identical to v0.8 (60 and 120 FPS digests), and so is a forced fallback.

---

## Motion v0.8-beta: minimap panel mask (2026-11-29)

The lower-left panel box (x 30-450, y 820-1050 at 1080p) keeps the zero vector, with no moving override and no hole pull, while the previous pair saw at least 6 static-edge cells inside it. World shadows seen through a translucent minimap panel then cross-fade instead of warping. `MFG_PANEL=0` turns it off. PSNR equal on the bench clips, about +0.1 ms.

---

## Motion v0.8-beta: fade and exposure guard (2026-11-24)

Based on the v0.8 speedups below (`MFG_PRE`, `MFG_SPLIT`, `MFG_HUDSKIP`, `MFG_REORDER` on). Switches: see the `MFG_FADE` rows in [MOTION.md](MOTION.md). All on by default: they pass the gates.

**Problem (Rec 5, 60 FPS, real and made frames alternating):** Motion assumes constant brightness, and its cut detector only catches hard cuts.
- Tunnel exit at 58.97 s (a fade in from grey, then exposure rising): dark blotches in the bright tunnel mouth and a shredded minimap fading in.
- Map close at 195.18 s: the whole map is warped across the fade (the roads vanish, dark blocks at the edges).
- Rec 6: dark specks on a static map (about 10.9 s) and black blotches on the map-close fade (about 11.0 s).
- The real frames are clean at all these moments. The bench reproduces every one of them from the real frames alone.

**What it does.** While VideoToolbox searches, the luma relation of the two guides is measured per zone (16×9 zones, every 4th guide px, CPU: about 0.55 ms, overlapped with the search).
1. **Trigger:** the median zone mean change (over 0.03, and over 0.3 of the picture's std) or the median zone log contrast ratio (over 0.15), with 60 % of the zones agreeing. A still picture (pooled zero-motion correlation of at least 0.97) triggers at 0.01 / 0.04.
2. **Cross-fade:** an endpoint is flat, the zones still match at zero motion (correlation of at least 0.90), or it is a still-picture fade. The made frame is (1 − t)·A + t·B. A fade to or from a flat picture keeps the cross-fade, although the cut detector calls it a hard cut.
3. **Otherwise (a moving fade, such as the tunnel exit):** B's guide is normalized to A per zone (gain and offset), the searches are redone on it, and zones that changed their own way (a HUD fading in) blend toward the cross-fade.
4. **Static picture** (add-on, no fade): when half of the zones did not change, the interior static zones take the A/B blend instead of the warp.

**Gates** (dB: Y / edge / steady; digests vs the v0.8 base):

| Bench | v0.8 base | v0.8 + fade guard | Digest |
|---|---|---|---|
| Clip A 300 | 29.40 / 26.69 / 25.81 | **29.43 / 26.72 / 25.81** | changed: one pair (117, a big white sign and flash) triggers; the 4 static pairs are identical |
| Rec 1 @100 s, 300, every pair | 38.06 / 33.57 | 38.06 / 33.57 | identical `fe690cdad934208e` |
| Rec 7 @2 s (stride 2, 120) | 30.79 / 27.05 | 30.79 / 27.05 | identical |
| Rec 7 @26 s (a fade) | 31.73 / 24.86 / 28.67 | **32.04 / 24.88 / 28.79** | changed (27 fade pairs) |
| Rec 7 @52 s (skip 1) | 30.35 / 26.07 | 30.35 / 26.07 | identical |
| Rec 7 @78 s | 31.54 / 24.83 | 31.54 / 24.83 | identical |
| Synthetic (pan, object, HUD) | 25.7 / 19.4 dB, 0.00 % HUD | 25.7 / 19.4 dB, 0.00 % HUD | |
| Rec 5 @58.5 s, stride 2, 40 (fade to grey, tunnel) | 36.16 / 28.19 / 35.21 | **40.22 / 28.97 / 36.72** | (50/50 blend: 35.80) |
| Rec 5 @194.4 s, stride 2, 40 (map close) | 36.83 / 31.37 / 36.65 | **41.93 / 32.80 / 39.24** | (50/50 blend: 42.21) |
| Rec 6 @10.8 s, every pair: dark-speck pixels per made frame | 621 / 494 / 2121 / 990 / 2743 / 12060 / 4563 | **0 in all 12 pairs** | |

**Cost** (Clip A 300, Motion only, 4 interleaved rounds each, order reversed every other round; mean of the round p50 / p95):

| Build | Made p50 | Made p95 | GPU p50 |
|---|---|---|---|
| v2.1.0 | 13.27 ms | 16.21 ms | 9.41 ms |
| v0.8 base (speedups on) | 12.76 ms | 15.37 ms | 8.96 ms |
| v0.8 + fade guard | **12.68 ms** | **15.35 ms** | 8.99 ms |

The guard costs nothing measurable on pairs without a fade (−0.08 ms, inside the noise; gate ≤ +0.3 ms). A warped fade pair pays a second VideoToolbox search (about +2.5 ms) and a cross-fade or blend pass. The v0.8 speedups are present and still gain about 0.5 ms p50 over v2.1.0.

**Visual check** (crops: A, recorded made frame or true middle frame, before, after, B): the tunnel exit (blotches and minimap gone), map close at 195.1 / 195.18 s (roads kept, no dark blocks), the Rec 6 static map and its close (no specks or blotches), the scored fade-to-grey and map pairs, and a normal driving pair (identical).

**Still open:**
- The first pair of a fade-in from flat grey scores lower than the old output (tunnel stride-2 pair 12: 49.6 → 42.6 dB). The true middle frame is still almost flat, and the cross-fade already shows the scene at half strength. It is visually clean.
- On the map close the cross-fade is still 0.3 dB under the plain 50/50 blend over the whole stretch.
- Not checked live yet.
- The trigger thresholds come from four recordings. A slow exposure ramp under 0.15 log contrast per pair, with motion, is not caught; it is left to the normal warp.
- The car halo is not addressed.

---


## Motion v0.8-beta: fewer drains, phase-split 4x (2026-11-24)

Bench clip: Clip A (driving, 300 midpoints, Motion only). Interleaved A/B on the M2, 4 rounds per set, every other round in reversed order. Ranges are [min-max] over the rounds. Runs that overlapped a live stream were stopped and discarded. Other offline benches shared the machine, so single runs vary by about ±0.6 ms p50.

### 60 FPS: what ships on by default

| Switch | Parity (Clip A digest) | Frame p50 ms | Frame p95 ms | GPU p50 ms |
|---|---|---|---|---|
| v2.1.0 (base), set 1 / set 2 | `2df0f73d39e14499` | 13.46 [13.24-13.50] / 13.71 [12.77-14.06] | 16.23 / 20.18 | 9.56 / 9.82 |
| v0.8, all switches off | exact | 13.59 [13.24-13.77] / 13.14 [12.54-13.71] | 16.74 / 16.47 | 9.72 / 9.43 |
| `MFG_PRE` alone | exact | 13.20 [12.37-14.36] | 18.13 | 8.79 |
| `MFG_SPLIT` alone | exact | 13.26 [12.73-13.85] | 18.51 | 9.37 |
| `MFG_HUDSKIP` alone | exact | 13.09 [12.59-13.53] | 17.63 | 9.14 |
| `MFG_REORDER` alone | exact | 13.82 [13.12-14.13] | 18.52 | 10.00 |
| `MFG_PRE` + `MFG_HUDSKIP` | exact | 12.96 [12.46-13.75] | 17.86 | 8.96 |
| **All four (new default)**, set 1 / set 2 | exact | **12.89 [12.63-13.83] / 12.61 [12.51-15.13]** | 17.72 / **15.93** | 9.07 / **8.86** |

- **Result:** −0.6 to −1.1 ms p50 and about −0.7 ms GPU p50 against v2.1.0, bit-identical. Quality is unchanged: 29.40 / 26.69 / 25.81 dB on Clip A, 38.06 / 33.57 dB on Rec 1 (from 100 s, 300 pairs, every pair; digest `fe690cdad934208e` with and without the four switches), synthetic 26.1 / 19.5 dB with 0.00 % HUD error.
- **Most of the gain is `MFG_PRE`:** the clears, the subtitle seed pre-test and the anchored search's zero and temporal-seed scores run while VideoToolbox searches.
- **`MFG_REORDER` alone measured slower** (GPU 10.00 ms), but it helps in combination. It is kept on with the others because the four-switch set is the fastest measured configuration in both sets.
- **Target missed:** 10.5 / 12.0 ms p50 / p95. The best set is at 12.6 ms p50. About 2.3 ms of that is the VideoToolbox wait and 0.5 ms the guide. The warp (`mfg_upwarp`, 4.4-4.7 ms) is limited by latency and occupancy (768 threads for the glyph kernel), not by texture layout. A plain 2×2 warp kernel takes 0.24 ms.

### 60 FPS: measured, left off

| Switch | Result |
|---|---|
| `MFG_AEXIT` (per-row early exit in the anchored match) | Not exact: digest `095f409998635451`. Slower: GPU 10.12 ms. |
| `MFG_REACH` (P1: measured vertical reach) | Not bit-identical (`011610ab34c63d85`), same dB to 0.01 on Clip A and Rec 1, synthetic HUD 0.00 %. With the four switches: 12.79 [12.26-13.57] / 16.11 ms, GPU 8.94: no faster than without it. 4x: 27.02 / 24.46 dB, deterministic (`6bc34c7d4a420fc0` in 4 runs, with and without the four switches). One earlier 4x run with the four switches, under heavy machine load, gave 26.99 / 24.41 dB and one failed pair (`566a07ecb80446ce`, 447 frames); not reproduced, cause unknown. Off until explained and checked live. |

The quality trades from the paused section (`MFG_SUBALL=0`, `MFG_PRING=0`, `MFG_APROP=2 MFG_STEPS=4,1`, `MFG_SOFTC=2`, `MFG_SOFTTOP=2`) all miss the 29.40 / 26.69 / 25.81 dB gate. None ships.

### 120 FPS (4x mode)

150 pairs, 3 rounds: one round before a live stream, two after. Pair = admission → all three phases. First = admission → t = 0.25 delivered.

| Config | 4x digest | Pair p50 ms | Pair p95 ms | GPU p50 ms | First phase p50 / p95 ms |
|---|---|---|---|---|---|
| v2.1.0 | (no 4x digest; per-t dB identical) | 26.13 [23.31-26.24] | 33.34 | 20.72 | = pair |
| v0.8 default | `54c8e3affe6e3de0` | 24.90 [23.40-26.09] | 31.24 | 20.71 | 24.81 / 31.18 |
| `MFG_PHASE` | exact | **23.48 [22.97-26.01]** | 31.02 | 20.09 | **14.29 / 19.18** |
| `MFG_SPLAT3` | exact | 26.00 [23.89-27.96] | 32.90 | 21.04 | 25.91 / 32.41 |
| `MFG_PHASE` + the four switches | exact | 24.48 [23.60-25.56] | 33.13 | 19.67 | 14.43 / 19.53 |
| `MFG_PHASE` + `MFG_SPLAT3` + the four | exact | 27.84 [25.50-27.90] | 40.27 | 21.64 | 17.23 / 29.91 |

- Every config gives 27.02 / 24.46 dB.
- **`MFG_PHASE`:** the first made frame arrives about 10 ms earlier (14.3 vs 24.8 ms p50) at no pair cost. It stays **off** until the live 120 Hz check of the phased presentation in the app, which is **pending**.
- **`MFG_SPLAT3`** (one splat traversal for all phases) is exact but 1-3 ms slower: three splat targets per thread raise register pressure more than the saved traversals gain. Off.

### Not done

- **P1 provenance** (steady / A-only / B-only through the bins): not started.
- **Live 120 Hz check** of the phase delivery: pending.

---


## Motion v0.7-beta (v2.1.0, 2026-11-24): live admission, cuts, side proof

Inputs: the independent v0.6 audit and the live 720p59.7 recording Rec 2 (10,025 frames). Bench machine: MacBook Air M2, shared with other GPU work; benches run interleaved, and the run order alone moved p50 by ±0.9 ms.

| | Apple | Motion v0.6-beta | **Motion v0.7-beta** |
|---|---|---|---|
| Clip A Y / edge / steady (300 midpoints) | 28.17 / 26.61 / 24.72 dB | 29.39 / 26.68 / 25.81 dB | **29.40 / 26.69 / 25.81 dB** |
| Frame p50 / p95, same order (v0.6 first, 3 rounds) | 14.5 / 15.3 ms | 12.51-12.66 / 14.66-18.91 ms | 13.22-14.13 / 19.16-22.84 ms |
| Frame p50 / p95, reversed order (v0.7 first) | | 13.53 / 18.38 ms | 12.65 / 18.10 ms |
| GPU p50 (same three rounds) | | 8.66-8.74 ms | 9.14-10.17 ms (reversed order: 8.81 vs 9.63) |
| Synthetic Y / object / HUD wrong | 19.6 dB / 26.1 dB / 2.58 % | 26.1 / 19.4 dB / 0.00 % | **26.1 / 19.5 dB / 0.00 %** |
| 4x per t (0.25 / 0.5 / 0.75), Y dB | | 27.16 / 26.55 / 27.34 | 27.18 / 26.54 / 27.33 |
| 4x pair p50 / p95, GPU p50 / p95 | | 22.62 / 35.07, 18.41 / 29.15 ms | 20.51 / 30.37, 16.39 / 25.20 ms |
| Rec 1 @01:45 (every pair, 300) | | 38.06 / 33.56 dB | 38.06 / 33.57 dB |
| Rec 2 replay: cuts / repeats / skips (5296 real pairs) | | 0 / 0 / 1 | 2 / 1 / 0 |

Cost: no measurable change; the 10.5 / 12.0 ms target is **missed** (see P2).

### P0: live smoothness

- **Non-blocking admission.** `trySubmit` / `trySubmit4` answer `.busy` at once while a pair holds the engine (the live path shows the real frame instead of waiting up to 250 ms). The pair state (last guide, temporal-seed parity, HUD buffers, pools, a generation id) lives on one serial owner queue; the state flips before the commit, so the completion that releases the slot can never race it. The 250 ms timer is an off-path watchdog: it reports a timeout, resets the seeds and keeps the slot until the GPU work really retires. 30 busy pairs in a row count as one watchdog timeout in the app. Both endpoints are validated, and a failed guide command buffer stops the pair before VideoToolbox.
- **Hard scene cuts → clean repeat.** Guide texture change ≥ 0.45, histogram distance ≥ 0.45 and ≥ 5 % of cells costing over 0.04: every made frame of the pair is an exact copy of A, seeds reset. Replay of Rec 2: exactly the two map → menu cuts (107.4 s and 117.9 s, real frames 6407 / 7034); nothing on the Clip A clip (max 0.62 / 0.39).
- **Skipped pairs.** The 572 real → real pairs in Rec 2 are not rejections: the engine rejects 1 of 5,296 pairs in a faithful replay (43.6 dB agreement with the recorded made frames), and the file has a frame every 10 ticks (16.7 ms) at those places: they are sharp made frames the forensic classifier labelled real. A rejected pair is now a clean repeat of A instead of a skip (`MFG_REJECT=skip` for v0.6).
- **True midpoint times.** Made frames are stamped halfway between the two real frames' actual times (they arrive 30-37 ms apart), for display and recording; 4x at t of the actual gap. A fixed "newer − 16.7 ms" could fall before the older frame and be dropped by the recorder.

### P1: picture

- **Side proof (on).** A proven one-sided cell now carries the cost of the background vector it actually uses (it carried the cheaper rejected vector's cost, so the fade and the soft upsample treated it as a confident match), and the 1-ring pull no longer hands a proven one-sided cell an unproven vector. This removes the 8-px light square left of the first subtitle letter at Rec 1 @01:45, which was not glyph leakage: it stays with `MFG_HOLE=0`, `MFG_GGROW=0`, `MFG_GLYPH=0`, `MFG_SOFT=0` and the footprint mask, and goes only with the proof. +0.01 dB Clip A, +0.1 dB synthetic object.
- **Footprint mask (`MFG_GFOOT`, off):** no visible change, −0.02 dB on Rec 1.
- **`MFG_SOFTS`:** 0.06 is the value behind the reference triplet; 0.12 gives 29.42 / 26.72 / 25.82 but −0.3 dB on the synthetic object. Unchanged.
- **x420:** 60 Clip A midpoints decoded 10-bit had 146.9 M non-canonical words (all of them); now 0 (+0.01 dB).
- **Not fixed:** the palm entering at the right edge (153.97 s) is still a semi-transparent smear: an object entering the frame has no match in A, so no vector carries it (the anchored search may not leave the frame). The building patch at 77.5 s and the pillar at 17.75 s look the same as v0.6 in the replay.

### P2: speed (missed)

Exact early exit in the selection (`MFG_SELX`): bit-identical but 0.1 ms slower (texture-latency bound, SIMD divergence). Threadgroup sweeps of `mfg_upwarp` (16×16 4.45 ms best of 6 shapes), `mfg_select` and `mfg_anchor_prop`: the defaults stay. Stage GPU ms (MFG_PROFILE): anchor 1.35 + 3 × 0.65, select 1.44, glyph 0.30, gfinal + gridfix 0.14, warp 4.45.

### P3: 120 FPS (toggle, off by default)

`crossPen` samples the phase's own path and steady glyph pixels blend 1 − t : t (identical at t = 0.5). Not done: one splat traversal for all phases, independent phase emission.

---

## Motion v0.6-beta: experimental 120 FPS (4x mode) (2026-11-24)

Three made frames per real pair (t = 0.25, 0.5, 0.75) for 120 Hz displays, off by default (the app settings, shown only at 120 Hz). Pair-level work runs once; splat, select, grid fix and the warp run per t from time-specialised kernels.

**60 FPS path unchanged:** with the 4x code in, the Clip A bench gives the same dB on every one of the 300 midpoints, and the first 120 dumped midpoints are byte-identical PNGs.

Clip A, 4x bench, 150 pairs (frames i and i+4, scored against the real i+1..i+3; four times the live 30 → 120 step):

| t | Motion Y / edge | Plain blend (1 − t)·A + t·B, Y / edge |
|---|---|---|
| 0.25 | 27.16 / 24.63 dB | 25.38 / 22.80 dB |
| 0.50 | 26.55 / 24.07 dB | 24.69 / 22.59 dB |
| 0.75 | 27.34 / 24.67 dB | 25.42 / 22.76 dB |

Whole pair (three made frames, 1080p, MacBook Air M2, five runs): p50 20.5-22.1 ms, p95 27.3-29.6 ms; GPU p50 / p95 about 17 / 25 ms. The pair must finish within the 33 ms real-frame period, so the cost guard falls back to 60 FPS when the median over 24 pairs passes 25 ms or 6 pairs pass 30 ms. A first try with 20 / 25 ms tripped within 17-23 pairs on this machine; at 25 / 30 ms the replayed guard does not trip on the Clip A clip. 4K would cost about four times as much and is expected to fall back on an M2.

Visual (Rec 1 @01:45, pair 72): the three frames step evenly between A and B, the subtitle stays whole in all three; the small ghost left of the first letter (see v0.6 below) shows at t = 0.25 / 0.5 / 0.75 too.

Not checked: live presentation on a 120 Hz display (no session run), recording with 4x on (the recording stays 60 FPS by design).

---

## Motion v0.6-beta (v1.14.0): Pass 3 by default, subtitle guard (2026-11-24)

Bench: Clip A, 300 midpoints, three interleaved rounds against the v0.5 binary (MacBook Air M2, background load from the network client and a browser). dB are identical in every round; the times are the means of the three rounds.

| Build | Y / edge / steady (dB) | Frame p50 / p95 (ms) | GPU p50 / p95 (ms) |
|---|---|---|---|
| v0.5 default (P3 off) | 28.83 / 26.21 / 25.44 | 10.89 / 12.68 | 7.38 / 9.17 |
| v0.5 P3=7 | 29.41 / 26.67 / 25.82 | 14.51 / 18.47 | 10.96 / 14.79 |
| **v0.6 default** | **29.39 / 26.68 / 25.81** | **13.25 / 15.36** | **9.63 / 11.60** |
| v0.6, subtitle guard off (`MFG_GLYPH=0`) | 29.40 / 26.70 / 25.82 | 12.44 / 14.39 | 8.79 / 10.70 |
| v0.6, shadow retry on (`MFG_SHADOW=1`) | 29.39 / 26.69 / 25.81 | 13.32 / 15.36 | 9.69 / 11.62 |

Gates: Y ≥ 29.36 and edge ≥ 26.62 (the v0.5 P3=7 values minus 0.05) pass. Synthetic HUD pixels wrong: 0.00 % (Y 26.1 dB, as v0.5 P3=7). Cost: missed (target +1.0 / +1.5 ms over the v0.5 default, measured +2.4 / +2.7).

### What changed

- **Soft upsample in registers.** v0.5 gathered up to 10 merged vectors per pixel in a dynamically indexed array; the spilled registers made the warp stage about 4 ms slower than the hard pick. v0.6 streams the 3×3 cells into at most three entries (a cell joins an entry within `max(2 px, 0.3 |v|)` on the same side), scores them at the pixel and warps the three strongest. Tried and dropped: a fixed 9-slot array (as slow), one thread per 2×2 pixels sharing the gather (slower: less parallelism). Cost scale 0.12 (was 0.06) and unchanged-pixel rule 0.004 (was 0.012): +0.04 dB. Two entries instead of three: −0.03 dB, 0.1 ms faster, more 8-px blocks on shadowed road.
- **Pair-local subtitle guard (`MFG_GLYPH`, replaces the overlay lock).** Per pair, in the lower band of the picture (70-98 % of the height): bright strokes next to dark edges are seeds. A seed is steady (same place, same shape in A and B, not explained by the local world motion), an onset (in B only) or an offset (in A only). Seeds must group (three 8-px bins of 7 along the row) to count; the mask grows over unchanged pixels and bright strokes near a seed bin. Steady pixels take the plain blend, offset pixels take A; a warp never samples a glyph pixel of a frame that holds it (anti-copy: that side is dropped; both sides: the blend). No stacked duplicates in the checked frames. The world vector is the VideoToolbox vector that best explains a 4×4 patch (zero excluded): with the zero vector allowed, every steady subtitle was "explained" and the guard found nothing; with any vector allowed, road grain made false seeds (−0.5 dB). Rows that cannot reach a glyph run a copy of the warp kernel compiled without the guard; the band rows run the guarded kernel only within 48 px of a glyph row of this pair (indirect dispatch). Cost: about 0.85 ms p50 (seeds 0.29 ms, mask 0.13 ms, warp +0.4 ms).
- **Shadow-over-road zero-mean retry (`MFG_SHADOW`, replaces `MFG_CMATCH`).** A cell whose winner and best-supported neighbour vector differ by more than 1 px and whose windows differ in mean brightness retries both with a zero-mean match; the alternative is admitted only if it is better by a margin, correlates (≥ 0.75) and passes a forward-backward check. Admitted cells keep both endpoints and are not stamped as 8×8 blocks. **Left off:** neutral on the Clip A bench (±0.01 dB), no visible change in the palm-shadow crops (it admits almost no cell at these thresholds; looser thresholds were also neutral), +0.1 ms.
- **Frame-edge fade (`MFG_EDGE`)**, unchanged from v0.5, on.
- **`MFG_SOFTK`:** the coordinator's run of `MFG_P3=7 MFG_SOFTK=0` on the v0.5 binary gave the exact P3=7 numbers. In this run the switch does reach the kernel on the fused path (60 midpoints, v0.5 binary: 30.01 → 29.86 dB), so the identical result most likely means the variable never got into the bench's environment. In v0.6 the register-only soft path always uses the 3×3 tent; `MFG_SOFTK` applies only to the v0.5 loop (`MFG_SOFTV2=0`).

### Visual checks (rows a / live / v0.5 default / v0.5 P3=7 / v0.6 / b)

| Clip | Verdict |
|---|---|
| Rec 1 @01:45, frames 288 / 292 / 296: palm shadows, subtitle, minimap, trunk | Minimap and trunk as clean as P3=7. Subtitle whole, no duplicate line; a faint outline and a 4-px dark square can stay left of the first letter ("I") over the moving shadow, where P3=7 is clean. Palm shadows over road: soft, a few weak cell edges left (P3=7 has slightly fewer). |
| Rec 1 @01:15 | Same as P3=7 (35.34 vs 35.38 dB, edge 31.17 vs 31.03). |
| Rec 3 @00:20 and @01:25 | Same as P3=7 (35.44 / 35.52 vs 35.45 / 35.50 dB). Wall texture clean. |
| Rec 4 @00:40 (roof, marquee) | Same as P3=7 (26.94 vs 26.95 dB). |

### Still open

- Cost: +2.4 ms p50 over the v0.5 default. The soft upsample itself is about 1.0 ms, the subtitle guard 0.85 ms, the rest is the frame-edge fade and the larger kernel.
- The first letter of a subtitle line over moving shadow (see above).

---

## Motion v0.5-beta (v1.12.0): faster pipeline, proven occlusion (2026-11-23)

### Pass 1: same output, less time

Each step kept the output (Clip A 28.66 / 26.06 / 25.23 dB; the per-frame values match to 0.001 dB). GPU stage times on an M2, 1080p:

| Step | Before | After |
|---|---|---|
| Anchored search: distinct-vector list in threadgroup memory, 8×8 groups, options as pipeline constants | 2.16 ms | 1.33 ms |
| Upsample: nearest cell from the four already read, duplicate vectors scored once, early exit | 1.57 ms | |
| Fused upsample + warp (`mfg_upwarp`, `MFG_FUSE=0` for the staged path) | 1.57 + 0.75 ms | about 1.97 ms |
| Propagation: unrolled 8-neighbour de-duplication | 0.70 ms | 0.63 ms |
| CPU: no waits (guides start both motion searches, buffers made while they run), one-pass field statistics | 0.29 ms post | 0.26 ms, overlapped |
| Whole pair, GPU | 8.1 ms | 6.8 ms |
| Generated frame p50 / p95 (offline bench, quiet machine) | 11.8 / 14.4 ms | 10.4 / 12-13 ms |

The 9-9.5 ms target was not reached. Finding: taking the nearest cell's vector only (no per-pixel choice among four) is faster (0.58 ms warp) and even scores higher (28.75 / 26.17), but its output differs, so it was left out of Pass 1.

### Pass 2: quality

Clip A, 300 midpoints:

| Variant (`MFG_P2`) | Y-PSNR | Edge PSNR | Steadiness |
|---|---|---|---|
| v0.4 (`MFG_V04=1`) | 28.66 | 26.06 | 25.23 |
| proven occlusion only (1) | 28.78 | 26.19 | 25.35 |
| + interpolated fade cost (3) | 28.80 | 26.21 | 25.34 |
| + bilinear vector candidate (7) | 28.84 | 26.23 | 25.39 |
| **default: occlusion + bilinear + sub-pixel + 1-ring pull (85)** | **28.83** | **26.21** | **25.44** |
| 87 (85 + interpolated fade cost) | 28.86 | 26.25 | 25.44 |

Synthetic bench (default): HUD pixels wrong 0.00 %. The interpolated fade cost (bit 2) blurs the synthetic object (−1.7 dB, HUD 0.10 % wrong), so it stays off. The unique-match margin (bit 8) measured worse (28.49 / 25.95) and added blocks on the roof lights, so it stays off. The 1-ring pull costs 0.10 ms. The edge PSNR target of 26.6 was not reached.

Visual checks, real frames fed back in, v0.4 and v0.5 crops side by side with the recorded frame:
- **Rec 1 @01:45 (priority):** the dark block above the minimap is nearly gone (a faint smudge), the block left of the subtitle is mostly gone, and dark dropout blocks along the bottom edge are fewer. The 8-px stair steps on fast palm shadows remain, and so do the grey blocks on the right-edge trunk. Two frames later both versions are badly broken (subtitle letters missing, text fragments copied below it). **Not clean: reduced, not gone.**
- **Rec 1 @01:15:** no regression.
- **Rec 3 @00:20:** left-edge blocks slightly reduced; road patches about the same.
- **Rec 3 @01:25:** blocks along the minimap's bottom edge slightly reduced, still visible.
- **Rec 4 @00:40 (roof lights):** the ghost of the fourth light is reduced. In the frame with the largest motion, dark fragments between the lights remain, slightly fewer.

Open:
- Fast shadows over road: 8-px stair steps and blocks.
- Moving subtitles over moving background: broken text in some frames.
- Contrast-adjusted matching and a per-pixel HUD lock: not attempted.
- The live cost while recording: not measured.

### Pass 3: soft upsample, overlay lock, frame-edge fade

Design: see "v0.5 Pass 3" in [MOTION.md](MOTION.md). Each change sits behind a bit of `MFG_P3`. **Shipped off by default (`MFG_P3=0`)**: the cost misses the 60 FPS deadline at p95 on an M2 (table below).

Clip A, 300 midpoints:

| Variant (`MFG_P3`) | Y-PSNR | Edge PSNR | Steadiness |
|---|---|---|---|
| Pass 2 (0) | 28.83 | 26.21 | 25.44 |
| frame-edge fade + soft upsample (5) | 29.45 | 26.74 | 25.87 |
| **default: + overlay lock (7)** | **29.41** | **26.67** | **25.82** |
| soft upsample on the 2×2 cells only (`MFG_SOFTK=0`) | about 29.27 | 26.56 | 25.69 |
| + contrast-adjusted match (15) | neutral to −0.02 | | |
| + HUD cells' moving vector (39) | +0.09 | | |

Synthetic bench (60 runs): Y-PSNR 25.6 → 26.1 dB, object 18.7 → 19.4 dB, HUD pixels wrong 0.00 %. While the HUD mask is still learning (30 runs) the soft upsample first raised HUD errors to 32 %; the unchanged-pixel rule (`MFG_SOFTH`) brought them to 7.7 % (Pass 2: 12.1 %).

Root causes found:
- **Stair steps:** a hard per-pixel pick among only the 2×2 surrounding cells, plus a per-cell fade cost. Fixed by the soft upsample.
- **Subtitle breakup:** the warp sampled locked text (often with the other side outside the frame at the bottom edge, where the border branch fell back to B). The semi-transparent first letter differs slightly between frames, so it needed the weak-lock rule.
- **Edge and trunk blocks:** the border branch. Border pixels had no confidence fade, so a bad one-sided sample was shown at full strength. The fallback cost was not the cause.
- **Nearest-cell upsample** (the 0.58 ms option from Pass 1): not adopted. It only speeds up the hard path, which the soft upsample replaces wherever cells disagree.

Cost, GPU stage times on an M2, 1080p (machine busy, load 5-8, so the absolute numbers are high; the differences hold across runs):

| Stage | Pass 2 | Pass 3 |
|---|---|---|
| Overlay lock | | 0.55 ms |
| Select (+ lock dilation) | 1.38 ms | 1.65 ms |
| Upsample + warp | 2.41 ms | 5.47-5.70 ms |
| Generated frame p50 (synthetic bench) | 6.3-7.5 ms | 11.3-11.6 ms |

#### Pass 3 cost per bit (merge check)

Clip A, 300 midpoints, interleaved runs on the same (busy) M2, made frame p50 / p95 and GPU p50 / p95:

| `MFG_P3` | Y / edge / steady (dB) | Frame ms | GPU ms |
|---|---|---|---|
| 0 (Pass 2, shipped default) | 28.83 / 26.21 / 25.44 | 11.0 / 12.8 | 7.3 / 8.7 |
| 1 (soft upsample) | 29.42 / 26.70 / 25.92 | 13.6 / 16.3 | 9.8 / 12.3 |
| 3 (+ overlay lock) | 29.41 / 26.65 / 25.91 | 14.7 / 18.3 | 11.0 / 14.2 |
| 7 (+ frame-edge fade) | 29.41 / 26.67 / 25.82 | 15.7 / 19.0 | 11.7 / 15.0 |

The soft upsample carries the whole score gain; the lock and the edge fade are what clear the subtitle and edge blocks visually. 19 ms p95 misses the 16.7 ms deadline at 60 FPS, so Pass 3 is off by default in v0.5-beta. Next (v0.6): make the soft upsample and the lock cheaper, then turn Pass 3 on.

Visual checks, real frames fed back in, rows A, live recording, v0.4, v0.5 Pass 2, v0.5 Pass 3, B:
- **Rec 1 @01:45, frames 288 / 292 / 296 (priority):** the bottom-edge blocks, the stair steps on the palm shadows, the grey blocks on the right-edge trunk and the minimap-edge blocks are gone; the road shadows are soft and continuous. The subtitle is whole in all three frames (the first letter "I" included) and no text is copied below it. Left: a faint smear on the trunk in 292 and soft ghosting on the fastest shadows. **Clean in the checked frames.**
- **Rec 1 @01:15:** no regression; the subtitle and minimap are clean, the small specks on the dirt from v0.4 / Pass 2 are gone.
- **Rec 3 @00:20:** no regression; the block patches inside the dark car body are gone.
- **Rec 3 @01:25:** the blocks along the minimap's bottom edge and right of it are gone; a soft grey smear remains under the minimap, where the frame changes most.
- **Rec 4 @00:40 (roof lights):** the dark fragments between the lights are gone and the outlines are cleaner than v0.4 and Pass 2. A thin halo stays at the fourth light.

Open:
- The cost: the soft upsample takes about 3 ms more on the GPU. `MFG_SOFTK=0` saves about 2 ms for −0.15 dB.
- The live cost (playing and while recording at 60 FPS): not measured.
- Soft smears remain where the frame changes most (no vector explains it): a blend, not a block.

---

## Motion v0.4-beta (app v1.10.0): frame borders and static HUD (2026-11-23)

Changes:
- **Frame borders:**
  - A motion vector whose endpoint leaves the frame is scored and warped from the in-frame side only; the edge row is never clamp-sampled.
  - Near the border, the match window skips taps outside the frame.
- **Static-HUD mask:**
  - Each guide pixel keeps two long-term means (about 1 s): brightness and edge strength.
  - An edge that persists in both means and in both current frames counts as static HUD.
  - A per-cell mask switches on and off with hysteresis.
  - Masked cells keep the zero vector, and no splat may cross into or out of them.
  - The mask learns only while the camera moves, so a still cutscene background is not mistaken for HUD.

Results, Clip A (300 midpoints): Y-PSNR 28.66 dB, edge PSNR 26.06 dB, 12.0 / 13.9 ms. That is about 0.6 to 0.9 ms more than v0.3. Synthetic HUD pixels wrong: 13.1 % (v0.3) → 0.00 %.

Live clip review (1080p60 recording of a v0.2 session, real frames fed back in):
- **Bottom edge under the car's shadow:** large blotches → a few grey 8-px blocks.
- **Minimap:** the icons and the distance text stay intact, where v0.2 smeared them.

Finding: Clip A's minimap is not static. The map scrolls 1-3 px a frame, so only its border and text are locked.

Open:
- Translucent or shadow layers over fast road: no single vector fits both layers.
- Repeated objects (roof lights, railings): a ghost copy in some frames.
- A thin lower sign pole.
- The live cost while recording.

## Motion v0.3-beta (branch only): dense anchored fields (2026-11-23)

The per-pixel winner-take-all choice among VideoToolbox block vectors was the weak point. v0.3 adds dense fields:
- **Dense fields:** A→B and B→A fields are built on a 4 px grid. Candidates come from the VideoToolbox blocks, then propagation and sub-pixel steps refine them.
- **Matching:** a 3×3 window 2 px apart, plus an 8-tap context ring 14 px out, so dark or flat areas are decided by their surroundings.
- **Temporal seeding:** the previous pair's fields are extra candidates, which cuts frame-to-frame jitter.
- **Splatting:** the fields are splatted to the midpoint. Forward-backward-consistent splats rank first, so thin foreground objects (poles, sign edges) keep their own motion.

| Step | Y-PSNR | Edge PSNR | p50 |
|---|---|---|---|
| v0.2 | 27.85 | 24.81 | ~11 ms |
| + splatted anchored fields, consistency rule | 28.29 | 25.69 | |
| + context ring | 28.52 | 25.87 | |
| + temporal seed | 28.64 | 26.04 | 15-18 ms |
| + 4 px field grid (same quality, search 7 → under 4 ms) | **28.67** | **26.03** | **11.1 ms** |

Measured neutral or worse, and removed:
- census cost, extra local candidates, splat pull, a zero-vector rule;
- a stronger smoothness prior (λ 0.002: Y 28.49);
- regional cost smoothing, a guide tone curve.

Neural Engine hybrid (not kept): a small quarter-res refinement net runs in 2.2 / 3.3 ms on the ANE, but it needs a trained model and does not fit on top of v0.4's budget yet.

## Motion v0.2-beta (app v1.9.4): cleaner selection on real footage (2026-11-23)

Changes:
- The match window grew from a 5-tap cross to a 5×5 grid 2 px apart (18×18 full-res pixels).
- A guarded 3×3 vector median runs before the warp.
- Low-confidence pixels fade to a 50/50 blend.
- New real-footage benchmark (now `motion-bench`).

Real footage, 300 midpoints (Motion alone):

| Variant | Y-PSNR | Edge PSNR | p50 |
|---|---|---|---|
| v1.9.3 baseline (5-tap cross, no median) | 27.61 dB | 24.19 dB | 7.9 ms |
| + 3×3 median | 27.67 | 24.25 | 9.3 |
| + 3×3 window (2 px) | 27.71 | 24.52 | 9.1 |
| + 5×5 window (2 px) | 27.77 | 24.70 | 9.1 |
| + 5×5 window + confidence fallback (**shipped**) | **27.85** | **24.81** | 9.7 |
| + 2 propagation passes | 27.80 | 24.86 | 15.3 |
| VT 4×4 blocks, multi-pass | 26.79 | 25.12 | 25.7 (VT alone 15 ms) |
| VT 4×4 blocks, single pass | 26.55 | 24.27 | 23.2 |
| 5×5 neighbouring blocks as candidates | 27.53 | 24.01 | 11.0 |
| Own GPU block matcher (16×16 full-res) as extra candidates | 27.24 | 24.23 | 10.2 (removed) |
| Stronger prior toward the block field (λ 0.002 to 0.004) | 27.14 to 27.59 | 24.34 to 24.49 | 9.2 |
| Apple FrameGen (reference) | 28.17 | 26.61 | 14.8 |
| 50/50 blend (reference) | 26.17 | 24.13 | |

What we learned:
- The VideoToolbox 16×16 field is very noisy in flat areas such as the sky.
- Adding candidates made results *worse*. The weak point is the per-pixel winner-take-all choice, not missing candidates: with more choices, a wrong vector matches a small window by accident more often.
- 4×4 blocks give the sharpest edges, but VideoToolbox needs 15 ms for them, which is too slow for 60 FPS.

Visual notes from the fast road sign at midpoint 100:
- **Baseline:** the arrow and "ONLY" were torn apart, the pole was missing, power lines were doubled, and the minimap "N" vanished.
- **v1.9.4:** the arrow and "ONL" are readable again, the pole is partly back, and the truck edges are cleaner.
- **Still visible:** tearing on the sign edges and fragments at the pole base.

Memory: an offline run of the Motion engine over the whole clip stayed flat at 69 MB.

## Live A/B on PS5, Motion v0.1-beta (app v1.9.3, 2026-11-23)

These are 3-minute 1080p60 live sessions, same day, same network conditions class:

| | Apple FrameGen | Motion v0.1-beta |
|---|---|---|
| Generated frame time p50 / p95 | 22.4 / 26.0 ms | 9.0 / 11.7 ms |
| Late frames (real shown instead) | 922 | 1 |
| Missed 60 Hz slots | 9.8 % | 1.8 % |
| Arrival → screen p50 / p95 | 76.4 / 96.5 ms | 66.7 / 84.3 ms |
| Decoded → render start p50 | 43.1 ms | 26.6 ms |
| Commit → glass p50 | 16.2 ms | 32.3 ms |
| Memory slope after warm-up | +2.6 MB/min | +13.4 MB/min (footprint minus replay, includes a live 1080p → 1440p output switch) |

Player feedback: Motion feels noticeably smoother and snappier, but it has too many jitters and artifacts around edges and motion. Apple stays the default.

Open questions from this run:
- Commit → glass is two refreshes with Motion.
- The memory slope needs a long run with no output-size change.

## Motion v0.1-beta (app v1.8.0): baseline (2026-11-23)

- **Pipeline:** half-res guides, then VT 16×16 multi-pass in both directions, then per-pixel selection among 19 candidates (5-tap cross SAD, zero-vector bias, occlusion side choice), then a full-res YCbCr warp.

Synthetic bench, 1080p, 60 runs:

| | Y-PSNR | Object PSNR | HUD pixels wrong | p50 / p95 |
|---|---|---|---|---|
| Motion | 27.0 dB | 19.8 dB | 2.61 % | 6.3 / 18.2 ms |
| Apple FrameGen | 19.6 dB | 26.1 dB | 2.58 % (with static preserve) | 15.3 / 16.4 ms |
| 50/50 blend | 24.4 dB | 14.1 dB | 0.00 % | |
