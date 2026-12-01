# Model card: MotionAI-LayeredMix-open

| | |
|---|---|
| File | `Sources/Motion/Resources/MotionAI-LayeredMix-open.mlpackage` (Core ML, FP16, about 76 KB) |
| Architecture | LayeredMix, about 28K parameters, 24 ops (conv, add, mul, relu, sigmoid), every op on the Apple Neural Engine |
| Contract | `layered-mix-v1`, inputs `luma` / `vectors` / `evidence`, outputs `mode0_logits` / `mode1_logits` / `mix4` / `detail4` / `protection4`, all `[1, C, 135, 240]` at 1080p (see README, "Model") |
| Initialization | Random |
| Training data | CC0 procedural scenes and CC BY 3.0 Blender Foundation films only. See [DATASETS.md](DATASETS.md) |
| License | MIT (weights), with the dataset attributions in DATASETS.md |

## What it does

For every 8 × 8 cell of a 1080p frame pair, the model scores 12 candidate motion vectors per direction (from the motion-field stage), picks a primary and a secondary motion, and outputs per-4 × 4 mixing weights and a small detail term. The Metal compose stage turns those into the made frame. The same prediction serves the 0.25, 0.5 and 0.75 phases at 4x.

## Training

- Inputs are built from decoded low-latency HEVC Main 10 endpoints with shutter blur, exposure flicker and grain, so the model sees real compression artifacts.
- The loss includes a smoothness term across 8 px cell borders.
- Checkpoint selection used only clean held-out data (separate generated scenes and the whole *Sintel* title). The final test used other generated scenes and *Tears of Steel*.

## Results on the clean test set (64 encoded pairs)

| | Y-PSNR | Strong-edge PSNR |
|---|---|---|
| All test pairs | 30.36 dB | 32.18 dB |
| Generated scenes | 30.37 dB | |
| *Tears of Steel* | 30.31 dB | |

## Known limitations

- Static text with no host guide is about 1 dB weaker than the previous training round.
- On the hardest thin structures (trusses, wires) and very close fast passes, some cell steps and doubled thin edges remain.
- Training used an optical-flow stand-in for the motion-field stage. On a Mac the model is fed VideoToolbox candidates.
