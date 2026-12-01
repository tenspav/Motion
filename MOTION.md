# Motion AI: design notes

Motion AI is a real-time frame-generation engine for Apple silicon. It turns a 30 FPS stream into 60 FPS (or 120 FPS) by building new frames between every two real frames. Three stages run per pair: the **motion-field stage** on the GPU, the **LayeredMix refiner** on the Neural Engine, and the **soft OBMC compose** on the GPU. This file describes each stage, the guards, the timeline of a pair and the tuning switches. Milestones: [MOTION_PROGRESS.md](MOTION_PROGRESS.md).

| File | Holds |
|---|---|
| `Sources/Motion/MotionAI.swift` | The public API (`MotionAI`): two frames and a phase in, the made frame out |
| `Sources/Motion/MotionFieldStage.swift` | Stage 1: guides, motion search, anchored fields, midpoint grid, pair decisions, the dissolve path, the refiner hook |
| `Sources/Motion/MotionAIRefiner.swift` | Stage 2: the candidate pack, the Core ML model on zero-copy tensors, deadlines, accounting, the contention guard driver |
| `Sources/Motion/MotionLayeredMix.swift` | Stage 2 to 3: the model's select / field, then the soft OBMC compose (Metal) |
| `Sources/Motion/MotionAIGuards.swift` | Pure state: `ANEContentionGuard`, `MotionAIStats`, `MotionAIAvailability` |
| `Sources/Motion/MotionAIModel.swift` | Model lookup (`Resources/` or `MFG_AI_MODEL`), compile on first use, cache |

## In plain English

Two frames arrive 33 ms apart. Motion AI works out how each part of the picture moved between them, then draws the picture partway along that movement. The made frame is shown between the two real ones, so the display gets a new image every refresh.

The hard parts:
- **Things that don't move** (HUD, minimap, button prompts) must stay perfectly still.
- **Things that appear or disappear** behind a moving object (occlusion) have no match in one of the two frames.
- **Thin fast objects** (poles, signs, power lines) are smaller than a motion block and easy to tear.
- **Flat areas** (sky, walls) match any motion, so a naive search picks random vectors that flicker.

Stage 1 is classical motion estimation with hand-designed guards: it finds where things went. Stage 2 is a small learned model: per 8×8 cell it decides which of the candidate motions to trust and how to mix the warped layers. Stage 3 draws the frame from both.

## Stage 1: motion field (GPU)

```
real frame A ─┐
real frame B ─┤
              ▼
   mfg_guide                 half-res 8-bit luma guides (A and B)
              │
              ▼
   VTMotionEstimationSession  16×16 blocks on the guide (32×32 full-res), multi-pass,
   (hardware, VideoToolbox)   both directions (A→B and B→A), run concurrently
              │
              ▼
   mfg_anchor / propagation   dense anchored fields A→B and B→A on a 4 px grid
              │
              ▼
   mfg_splat / mfg_select     forward splat to the midpoint, per-pixel candidate choice
   mfg_gridfix                cell-level clean-up: the final midpoint grid (d, cost, side)
              │
              ├──> candidate pack and midpoint grid ──> stages 2 and 3
              └──> pair decision: made · cut (repeat A) · rejected (repeat A) · fade (dissolve)
```

The decoded frames are never converted to RGB. Everything reads the decoder's own bi-planar YCbCr buffers (8-bit, or 10-bit `x420` in HDR) and writes the made frame in the same format. Only the guides used for motion search are 8-bit half-res luma.

**Anchored fields (A→B and B→A), on a 4 px grid of the half-res guide.**
- Every cell tests the VideoToolbox block vectors around it and the previous pair's vectors (temporal seed).
- Propagation steps (4 px, then 1 px) and sub-pixel steps refine the result; a parabola through the ±0.5 px costs refines confident winners.
- The match uses a 3×3 window 2 px apart plus an 8-tap context ring 14 px out, so flat or dark areas are decided by their surroundings instead of by look-alike texture far away.

**Splat and selection.**
- Each field is forward-splatted to the midpoint. Forward-backward-consistent vectors rank first, then the one furthest from the camera motion, so thin foreground objects keep their own motion.
- Per guide pixel, the candidates (zero, the VideoToolbox vectors of the 3×3 blocks in both fields, the splatted vectors) are scored by a centre-weighted SAD between A at `m + t·d` and B at `m − (1 − t)·d` over a 5×5 grid of taps 2 px apart, plus a small prior toward the local block field. The cheapest wins.
- A midpoint cell whose match cost is over 0.08 tries the vectors its 8 neighbours chose (static-HUD cells excluded).

**Occlusion, only when proven.** When no candidate explains both frames, the pixel is background seen from one side. It is one-sided only when one end of the background vector clearly lands on the foreground (foreground match under 0.04, the other end 0.02 worse); otherwise it keeps its cheapest two-sided match and fades toward the 50/50 blend. The cell's side flag travels in the midpoint grid.

**Frame borders.** A vector whose endpoint leaves the frame is scored from the in-frame side only, and the match window skips taps outside the frame.

**Static HUD.**
- Long-term means (about 1 s) of the guide and of its edge strength find edges that stay put while the camera moves. A per-cell hysteresis mask keeps those cells on the zero vector, and no splat crosses into or out of them.
- **Panel mask:** the lower-left panel box (x 30-450, y 820-1050 at 1080p, a typical minimap footprint) keeps the zero vector while the previous pair saw at least 6 static-edge cells inside it.
- A pixel identical in both frames gets a small zero-vector bonus; a pixel that did not change keeps the zero vector even when its match window reaches the moving world.

**Subtitle guard (pair-local).** In the lower band, bright strokes next to dark edges that the local world motion does not explain are glyph seeds: steady (in A and B), onset (B only) or offset (A only). Grouped seeds make a mask; steady glyph pixels take the plain blend, offset pixels take A, and no warp samples a glyph pixel of a frame that holds it.

**Pop-up guard.** A box fading in or out over a panning map changes the brightness under it, so the raw match there pairs unrelated look-alikes far away. On pairs whose motion field mostly follows one camera pan, a pixel whose best vector is costly, lies far from both the zero and the camera vector and fails the forward-backward check against the anchored fields takes the zero or the camera vector, whichever matches better. A real mover passes the check.

**Pair decisions.**
- **Hard cut:** guide texture change, histogram distance and the share of costly cells over their thresholds: every made frame of the pair is a clean copy of A.
- **Rejected pair:** more than 30 % unreliable cells: a clean copy of A.
- **Fade and exposure:** while VideoToolbox searches, the A/B luma relation is measured on the guides (CPU, 16×9 zones, off the critical path). A fade pair and the next 8 pairs are kept off the refiner and dissolve, so a fade runs on one path from start to end (`aiFadeStep`, a pure function with its own test).

**4x (30 → 120 FPS).** Guides, both motion searches, the anchored fields, the subtitle mask and the static-HUD evidence run once per pair. Splat, select and grid fix run once per phase, from kernels specialised with t (A sampled at m + t·d, B at m − (1 − t)·d). With t = 0.5 the kernels compile to the 60 FPS code.

## Stage 2: LayeredMix refiner (Neural Engine)

**The pack** (`motionPackCandidatesRaw`, Metal) runs right after the stage's first splat, in a command buffer of its own. Per 8×8 cell of the frame (a 240 × 135 raster at 1080p) it writes three Float16 tensors:
- `luma` (16 channels): the mean luma of the cell's eight 2×4 bins in A and in B.
- `vectors` (24): 12 candidate vectors in full-res px / 512: per direction, the VideoToolbox field at the cell and its four neighbours, then the anchored field.
- `evidence` (28): the endpoint match and the validity of each candidate, the mean A/B difference of the cell, and a host guide (zero).

**The model** (`layered-mix-v1`, every op on the Neural Engine) returns `mode0_logits` and `mode1_logits` (12 each: a score per candidate), `mix4` (20: per 4×4 subcell, weights of the primary and secondary warps from A and B and of the unwarped blend), `detail4` (4) and `protection4` (12). The full contract is in the [README](README.md#model).

**Zero copy.** Every tensor is an IOSurface (`OneComponent16Half`, W × C·H) that Core ML sees as an `MLMultiArray` and Metal as an `r16Float` texture; the outputs are bound as output backings. One prediction per pair.

**Warm-up.** When the pack buffer is committed, a prediction on separate zero tensors starts on the same queue, so the real prediction finds the Neural Engine awake. It touches nothing the pair uses.

**Resolve** (`lmSelect`, `lmField`, Metal). Per cell, per direction: mode 0 is the valid candidate with the highest `mode0_logits` (lowest slot wins ties), mode 1 the valid one with the highest `mode1_logits` more than 2 px from mode 0 (else mode 0 again); no valid candidate means stationary. Per subcell, the mixture, detail and protection are expanded to their own textures.

**One pair at a time.** The refiner is taken when the pack is encoded and given back when the composes retire or the pair is given up. A pair that finds it still held by a late prediction is `busy` and dissolves.

## Stage 3: soft OBMC compose (GPU)

**Preparation, before the model answers.** After each phase's grid fix, still in stage 1's command buffer:
- `lmClass`: each grid cell's 3×3 neighbourhood goes to one of three lists: entries that all merge (same side, per-axis spread under max(2 px, 0.3 × the shortest vector), or under 16 guide px) and stay inside the edge margins for any mix of them; inside the margins; the rest. `lmArgs` turns the counts into indirect dispatch arguments.
- `lmEntries`: per guide pixel, the 3×3 cells around it (a tent 1.5 cells wide) merge into at most three entries (vectors within the merge distance on the same side, as their weighted mean). Cells of the first list take one entry directly.
- Then a shared event value is signalled; the compose of that phase waits for it on the GPU, so at 4x the t = 0.25 compose overlaps the stage's later phases.

**Compose** (`lmWarpSoft`, then `lmWarpSoftEdge` on the third list by indirect dispatch). Per guide pixel (its 2×2 luma pixels and its chroma texel):
- Each entry is scored at the pixel (an entry leaving the frame: max(0.04, its cost); a zero vector: −0.004; others 0) and weighted tent × exp(−(c − c_min) / 0.06).
- Per entry, the primary pair moves along the entry's vector and the secondary pair stays the model's mode 1. The four taps and the unwarped blend U are mixed with the model's `mix4` weights times the phase factors (1 − t, t, 1 − t, t). U fades out on well-matched entries that move at least 16 guide px.
- The detail term is added (× 4t(1 − t), gated by the tap contrast) and the result is clamped to the taps' range.
- Near the frame border, an entry whose endpoint leaves the 8 px (luma) / 4 px (chroma) margin takes the one-sided edge tap instead; the frame pass skips this and the edge cells are redone with it, bit-identical with a one-pass form.
- Chroma uses the mixture averaged over the four luma positions. 10-bit output is written as canonical `x420` codes, rounded once.

## Timeline of a pair

```
CPU   admit ─ guides ─ VT search (both directions) ─ encode ─────────────── decide ── deliver
GPU          guides        anchors ─ splat ─ [pack] ─ select / grid fix ─ [prep k] ─────── [resolve ─ compose k]
ANE                                  warm-up ─ prediction ───────────────┘
```

1. Stage 1 admits the pair (or answers busy), builds the guides and starts both motion searches.
2. The anchored search, the first splat and the pack are committed; the warm-up prediction starts.
3. When the pack retires, the real prediction runs while stage 1 selects and fixes its grids; each grid fix is followed by that phase's compose preparation.
4. When both the prediction and all grids are in, one command buffer resolves the model's outputs and composes every made frame.
5. Stage 1 decides the pair. If the AI frames are done, or finish within 6 ms (12 ms at 4x), they are delivered. Otherwise the dissolve from the deferred buffer goes out; a cut or a rejected pair repeats A.

## Guards in the AI path

- **Dissolve, never a second warp.** The refiner hook is exclusive: stage 1 shows no warp of its own. Every pair the AI does not deliver (late, error, busy, loading, fade, unsupported) is the plain dissolve (1 − t)·A + t·B, written by the deferred buffer; cuts and rejected pairs still repeat A. One look, no switching between two engines' artefacts.
- **Neural Engine contention guard** (`ANEContentionGuard`, pure, tested). When more than 25 % of the last 60 AI pairs (at least 30 in the window) were late or found the refiner busy, `shouldShowNative()` returns true and the caller shows the real frames without submitting pairs: no dissolves, no added latency. Every 15th native frame a probe prediction (warm-up then timed, on the warm-up tensors, never shown) times the Neural Engine. 3 probes in a row under 3 ms resume Motion AI; a re-entry within 900 pairs of a recovery doubles the probes needed (up to 12).
- **No usable model** (`MotionAIAvailability`). No model, a model without the `layered-mix-v1` outputs, or a frame size that is not 8 × the model's raster: `unavailableReason` is set after the first pair, and the caller should show native frames.

## Accounting

`MotionAI.stats` (process-wide): pairs delivered by the AI, held pairs by reason (`late`, `error`, `busy`, `loading`, `unsupported`, `fade`, `cut`), Neural Engine time p50 / p95 over the last 600 predictions, the wait after stage 1 decided, and the contention guard's entries. `MotionAILog.handler` receives load, late-pair (first 20, then every 100th) and guard lines.

## Tuning switches

Environment variables for A/B runs. The defaults are what ships.

**Motion AI**

| Variable | Default | Meaning |
|---|---|---|
| `MFG_AI_MODEL` | | Path to an `.mlpackage` or `.mlmodelc` used instead of the bundled model. |
| `MFG_AI_BUDGET` | 6 / 12 | Grace in ms after stage 1 decided the pair (2x / 4x). A negative value dissolves every pair (bench). |
| `MFG_ANE_GUARD` | 1 | `0` turns the Neural Engine contention guard off. |
| `MFG_AI_ANE_DELAY` | | Bench: `MS@FROM-TO` adds MS to every prediction between FROM and TO seconds (simulated contention). |
| `MFG_AI_FADE` | hold | `hold` keeps a fade pair and the next `MFG_AI_FADEHOLD` (8) pairs on the dissolve path; `ai` sends fade pairs to the model too (measured 5.9 dB below the cross-fade on fade pairs); `0` decides per pair. |
| `MFG_AI_PACKTG` | 32x8 | Threadgroup of the pack kernel. |
| `MFG_AITRACE` | 0 | `1`: per-pair milestone trace (`MotionFieldStage.aiTraceCSV()`). |

**Stage 1**

| Variable | Default | Meaning |
|---|---|---|
| `MFG_BLOCK` | 16 | VT block size on the guide: 16 or 4. |
| `MFG_MULTIPASS` | 1 | VT multi-pass motion search. |
| `MFG_VT2` | 1 | Both VideoToolbox directions; 0 reuses one, negated. |
| `MFG_SAD9` | 2 | Match window: 0 = 5-tap cross, 1 = 3×3, 2 = 5×5 (2 px spacing). |
| `MFG_LAMBDA` | 0.0004 | Prior toward the local block field. |
| `MFG_SPLAT`, `MFG_GRID`, `MFG_TSEED`, `MFG_PRING` | 1, 4, 1, 1 | Anchored fields splatted to the midpoint; their grid in guide px; the previous pair's fields as candidates; the context ring. |
| `MFG_BORDER`, `MFG_HUD`, `MFG_PANEL` | 1 | Frame-border handling; static-HUD mask; panel mask. |
| `MFG_OCC` | 1 | One-sided sampling only when proven (`MFG_OCCE` 0.04 / `MFG_OCCM` 0.02). |
| `MFG_SUBPIX`, `MFG_HOLE` | 1 | Sub-pixel fit (`MFG_SUBC` 0.04); 1-ring pull over `MFG_HOLEC` (0.08). |
| `MFG_GLYPH` | 1 | Subtitle guard. `MFG_GBAND` 0.70,0.98 (rows, share of the height) and the seed thresholds `MFG_GSTROKE`, `MFG_GBRIGHT`, `MFG_GCENTER`, `MFG_GSHAPE`, `MFG_GWORLD`, `MFG_GMOVE`, `MFG_GBINS`. |
| `MFG_POPT` | 0.001 | Pop-up guard trigger cost (0 = off). `MFG_POPM` 1 (margin), `MFG_POPR` 20 (outlier distance, guide px), `MFG_POPS` 0.75 (pan-share gate), `MFG_POPTOL` 4, `MFG_POPLOG=1` prints the pan share per pair. |
| `MFG_CUT` | 1 | Hard cut → repeat A. `MFG_CUTS` 0.45, `MFG_CUTH` 0.45, `MFG_CUTP` 0.05; `MFG_CUTLOG=1` prints the evidence. |
| `MFG_REJECT` | | A pair over 30 % bad cells repeats A; `skip` completes it with nil instead. |
| `MFG_FADE` | 1 | Fade and exposure detection (`MFG_FADEM` 0.03, `MFG_FADER` 0.15, `MFG_FADEA` 0.6, still-picture thresholds `MFG_FADEM2`, `MFG_FADER2`, `MFG_FADEC2`); `MFG_FADELOG=1` prints fade pairs. |
| `MFG_Q10` | 1 | 10-bit made frames as canonical `x420` codes. |
| `MFG_PRE`, `MFG_SPLIT`, `MFG_HUDSKIP`, `MFG_REORDER` | 1 | Scheduling: early clears and seed scores, early anchored commit, skipped HUD reads, fewer GPU drains. Bit-identical. |
| `MFG_SRC`, `MFG_DUMPSRC` | | Load the stage shader source from a file / write it out. |
| `MFG_TG` | | Threadgroup shape per kernel, e.g. `mfg_anchor=8x8,mfg_upwarp=32x4`. |
| `MFG_VERBOSE` | 0 | `1`: print shader compile errors. |

## Benchmarks

```bash
# Any 30 FPS recording (the AI path needs 1080p): frames i and i + 2 make a midpoint, scored against frame i + 1
swift run -c release motion-bench clip.mp4 --count 300 [--no-apple] [--start S]
swift test   # guards (pure), shader builds, the stage on the GPU, the no-model path; model tests skip without a model
```
