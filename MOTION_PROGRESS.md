# Motion AI: milestones

The engineering log of [Motion AI](MOTION.md), newest first. Numbers are from a MacBook Air M2 at 1080p with the internal reference model; the open-data model will be measured the same way. The source of each number is the internal progress log entry of the same date.

| Version | Date | Summary |
|---|---|---|
| **1.0-beta** | 2026-12-01 | Public package is Motion AI only: three stages, dissolve fallback, contention guard; open-data model in training |

Earlier hand-tuned releases built the motion-field stage (stage 1); they are not covered here.

## Public package: Motion AI only (2026-12-01)

- The package is now the whole Motion AI chain: stage 1 (motion field, GPU), stage 2 (LayeredMix refiner, Neural Engine), stage 3 (soft OBMC compose, GPU), behind one API (`MotionAI`).
- The model loads from the package's `Resources/` folder (compiled on first use) or from `MFG_AI_MODEL`.
- TODO(model): the clean open-data model `MotionAI-LayeredMix-open` is still training. Until it ships, `MotionAI` dissolves every pair and reports why; model tests skip.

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

| | Hand-tuned warp | **Motion AI** |
|---|---|---|
| Made frame, p50 / p95 | 11.50 / 14.50 ms | **11.10 / 13.70 ms** |
| GPU time per made frame | 8.55 ms | **7.55 ms** |
| Repeated frames | | **0** |
| AI frames that came late | | 2 of 4,596 pairs |

Crops of poles, wires, fences and the minimap were clean.

## Faster than the hand-tuned warp in every round (2026-11-30)

Offline, live-paced chain, medians of 3 rounds, p50 / p95:

| | Hand-tuned warp | **Motion AI** |
|---|---|---|
| 30 → 60 FPS | 13.34 / 15.27 ms | **12.86 / 14.95 ms** |
| 30 → 120 FPS | 19.50 / 25.62 ms | **19.21 / 23.40 ms** |

Every round was faster at both rates. What made it: the anchored search committed first, the resolve at the head of the compose buffer, and the pack reading the stage's fields directly. The stretch target (1 ms under at 60 FPS) was missed; the remaining gate is the midpoint grid finishing about 0.84 ms after the prediction.

## Wired into the live engine (2026-11-30)

The live chain's AI frames are bit-identical to the offline bench on 1,465 of 1,466 evaluation pairs (the exception is a fade pair, which goes to the dissolve path by design). A race in which a compose could bind the previous pair's grid was found and fixed (the compose now waits until every grid of its own pair is known).

## First chain that beats the hand-tuned warp on quality and speed (2026-11-30)

The chain that ships: stage 1's own midpoint grid as the geometry, the frozen LayeredMix heads, and the soft OBMC compose with the gated fast forms. Y-PSNR on live 60 FPS recordings (skip-one, 66.7 ms gap):

| | Steady sections | Key moments | Regression windows |
|---|---|---|---|
| Hand-tuned warp | 31.97 dB | 26.10 dB | 25.65 dB |
| **Motion AI** | **32.12 dB** | **26.59 dB** | **26.04 dB** |

No rings, HUD clean. Still open: the close-range large-motion mosaic is softened but present, close to what the two endpoint frames can tell.

## What did not work (2026-11-30)

- A residual head on the model and a classical dense-flow refinement seeded by stage 1 both failed: most of the apparent headroom came from an oracle that fitted against the true middle frame, which the two endpoints alone cannot reach.
- A per-subcell secondary-motion bank passed the Neural Engine timing gate but did not beat the single-bank model on quality.

## Warm-up prediction (2026-11-30)

A dummy prediction on separate tensors, started when the pack buffer is committed, brought the paced Neural Engine p50 from 2.0 to 1.7 ms and the made frame p50 down by 0.42 ms (30 → 60) and 0.49 ms (30 → 120), bit-exact.

## LayeredMix passes the Neural Engine timing gate (2026-11-29)

The LayeredMix architecture (random weights, before training) ran with every op on the Neural Engine, paced prediction p95 2.1 ms, and fit the 4x budget. A competing architecture failed the gate (paced p95 3.3 to 3.6 ms). LayeredMix was then trained.
