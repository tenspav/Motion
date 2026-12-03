<p align="center">
  <img src="assets/icon.svg" width="140" alt="Motion AI icon">
</p>

<h1 align="center">Motion AI</h1>

<p align="center">
  <b>Real-time 30 → 60 FPS frame generation for Apple silicon: Metal on the GPU, a small model on the Neural Engine.</b>
</p>

<p align="center">
  <img alt="Swift 6" src="https://img.shields.io/badge/Swift-6-F05138?logo=swift&logoColor=white">
  <img alt="platforms" src="https://img.shields.io/badge/platforms-macOS%2026%20%7C%20iOS%2026-lightgrey">
  <img alt="stages" src="https://img.shields.io/badge/stages-Metal%20%2B%20Core%20ML-orange">
  <img alt="Neural Engine" src="https://img.shields.io/badge/Neural%20Engine-LayeredMix-blueviolet">
  <img alt="model" src="https://img.shields.io/badge/model-open--data%2C%20training%20in%20progress-yellow">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
</p>

<p align="center">
  <a href="#what-it-does">What it does</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#latency-budget">Latency</a> ·
  <a href="#guards">Guards</a> ·
  <a href="#api">API</a> ·
  <a href="#model">Model</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#datasets--credits">Credits</a>
</p>

---

## What it does

A game stream arrives at 30 frames per second. Motion AI draws a new frame between every two real ones, so the screen gets a fresh picture every 16.7 ms instead of every 33 ms. Feed it two decoded frames and a phase; it gives back the made frame, in the same pixel format, in about 11 ms on a MacBook Air M2.

- Works on the decoded frames as they are: 8-bit and 10-bit HDR bi-planar YCbCr (`420v`, `420f`, `x420`), no RGB round trip, zero-copy model tensors.
- Never blocks the caller: one pair at a time, a busy pair is refused at once.
- Never shows a broken frame: a pair the AI cannot finish in time is a plain dissolve of the two real frames; a hard cut repeats the real frame.
- Optional 30 → 120 FPS mode (three frames per pair) for 120 Hz displays.
- Any frame size up to 3840 wide with both sides a multiple of 8: 720p, 1080p, 1440p, 4K, letterboxed 1920 × 800 (the model is reshaped to the frame size on first use).
- Film modes: 24 → 60 FPS for movies and series on 60 Hz screens, 24 → 120 FPS on 120 Hz screens (also 23.976 → 59.94 / 119.88), evenly spaced in time.

## Architecture

Three stages per pair of real frames. Stages 1 and 3 run on the GPU (Metal), stage 2 on the Apple Neural Engine (Core ML).

```
 real frame A ──┐
                ├─> 1. motion-field stage                                    GPU (Metal)
 real frame B ──┘      guides ─> VideoToolbox motion search (A→B, B→A)
                       ─> anchored dense fields ─> midpoint splat / select / grid fix
                       guards: static HUD · panel mask · subtitles · fades · pop-up boxes · cuts
                         │                                  │
                         │ candidate pack (8×8 cells)       │ midpoint grid per made frame
                         ▼                                  │
                    2. LayeredMix refiner                   │               Neural Engine (Core ML)
                       per cell: two motion modes,          │
                       per 4×4 subcell: layer mixture       │
                         │                                  ▼
                         └──────────────> 3. soft OBMC compose               GPU (Metal)
                                             ─> made frame (t = 0.5, or 0.25 / 0.5 / 0.75)
```

| Stage | Runs on | What it does |
|---|---|---|
| **1. Motion field** | GPU + VideoToolbox motion estimator | Half-res luma guides, hardware block motion in both directions, dense anchored fields at 4 px, forward-backward checks, a splat to the midpoint and a per-pixel choice. Decides the pair: made, hard cut, unreliable, fade. Writes the midpoint grid every made frame is drawn along. |
| **2. LayeredMix refiner** | Neural Engine | A pack of the stage's candidates (pooled luma, 12 candidate vectors, their match evidence) goes to a small model. It picks two motion modes per 8×8 cell and a per-4×4 mixture of the warped layers, the unwarped blend and a detail term. A warm-up prediction keeps the Neural Engine awake. |
| **3. Soft OBMC compose** | GPU | Per pixel, the 3×3 midpoint-grid cells around it merge into up to three entries (overlapped block motion compensation). Each entry is warped with the model's mixture and the results are blended by how well they match. Cells are sorted beforehand, so coherent cells take a single-entry path and only cells near the frame edge pay for the edge handling. |

The prediction starts as soon as the pack is done, and the stage-3 preparation of each phase runs as soon as its grid is ready, so the Neural Engine and the GPU work in parallel. Every tensor is an IOSurface seen by Core ML as an `MLMultiArray` and by Metal as a texture: nothing is copied. The design notes are in [MOTION.md](MOTION.md); the milestones in [MOTION_PROGRESS.md](MOTION_PROGRESS.md).

## Latency budget

Measured on a MacBook Air M2 at 1080p with the internal reference model (see [Model](#model) and the sources under [Benchmarks](#benchmarks)):

| Step | Budget / measured |
|---|---|
| ⚡ Made frame, live, p50 / p95 | **11.10 / 13.70 ms** [1] · 11.4 / 13.5 ms typical [2] |
| 🧠 Neural Engine prediction, p50 / p95 | **1.1 / 1.5 ms** [2] (0.8 / 1.4 ms in another session [3]) |
| ⏱️ Deadline for the AI frame | 6 ms after stage 1 has decided the pair (12 ms at 30 → 120); after that the pair is a dissolve |
| 🖥️ GPU time per made frame | **7.55 ms** [1] |
| 🎯 Frame slot at 60 FPS | 16.7 ms |

The made-frame time runs from the second real frame to the finished made frame. A late AI frame never delays the stream: the dissolve of the two real frames goes out instead.

## Guards

| Guard | When | What the viewer gets |
|---|---|---|
| **Dissolve** | The AI frame is not done 6 ms after stage 1 decided the pair (12 ms at 4x), the model is still loading, the refiner is still busy with a late pair, or the pair is a fade | The plain dissolve (1 − t)·A + t·B of the two real frames: no second engine, no half-finished frame |
| **Hard cut / unreliable pair** | Stage 1 sees a scene cut, or more than 30 % of the picture has no reliable match | The first real frame, repeated |
| **Fade and exposure** | Brightness changes across the frame | The pair and the next 8 pairs stay on the dissolve path, so a fade is one smooth cross-fade |
| **Pop-up boxes** | A box fades in or out over a panning map or menu | Stage 1 puts outlier vectors that fail the forward-backward check back on the zero or camera vector |
| **Static HUD, panel, subtitles** | Minimaps, icons, prompts, subtitle text | Stage 1 keeps them on the zero vector or blends them in place; the compose reads that through the midpoint grid |
| **Neural Engine contention** | More than 25 % of the last 60 AI pairs were late or found the refiner busy | `shouldShowNative()` returns true: show the real frames only (no dissolves, no added latency). A probe prediction every 15 native frames, off the frame path, times the Neural Engine; 3 probes in a row under 3 ms resume Motion AI |
| **No usable model** | No model, a model without the expected outputs, or a frame size that is not a multiple of 8 | `unavailableReason` says why; pairs dissolve meanwhile, so show native frames |

Why the contention guard exists: macOS background work can hold the Neural Engine for minutes. In one live session the prediction went from about 1.4 ms to 5.3 / 5.6 ms (p50 / p95) and 203 of 214 pairs missed their deadline [4].

## API

```swift
import Motion

guard let motion = MotionAI(width: 1920, height: 1080) else { return }   // nil: no Metal device or bad size
try motion.start()                       // starts motion estimation and the background model load

// For each new decoded frame `cur`, with the previous one in `prev`:
if motion.shouldShowNative() {
    // The Neural Engine is busy with system work: show `cur` as is, submit nothing.
} else {
    motion.frame(prev: prev, cur: cur, phase: 0.5) { made, error in
        // `made` is the frame halfway between prev and cur, in the same pixel format.
        // motion.lastOutcome: .ai, .dissolve or .repeated. MotionAI.isBusy(error): the previous pair is still running.
    }
}

if let why = motion.unavailableReason { print("Motion AI off: \(why)") }   // e.g. no model bundled yet
motion.end()
```

- `MotionAI(width:height:rate:)`: `.x2` (one frame per pair, t = 0.5), `.x4` (t = 0.25, 0.5, 0.75 for 120 Hz) `.film` (24 → 60 FPS) or `.film120` (24 → 120 FPS), see below.
- `frame(prev:cur:phase:completion:)`: one made frame at a phase the rate makes. `interpolate(prev:cur:completion:)` is t = 0.5; `interpolate4(prev:cur:completion:)` returns all three 4x frames in order from one pair's work.
- `shouldShowNative()`: call once per real frame before submitting (the Neural Engine contention guard).
- `MotionAI.stats`: AI pairs, held pairs by reason, Neural Engine p50 / p95. `MotionAILog.handler` receives the engine's log lines.
- `MotionAI.loadModel()` loads the model now (blocking); otherwise the first pair starts the load and pairs dissolve until it is ready.

**Film mode (24 → 60 FPS).** 60 / 24 = 2.5, so the made frames alternate between two sets. Number the source frames 0, 1, 2, ... and call `interpolateFilm` for every pair:

```swift
let motion = MotionAI(width: 1920, height: 1080, rate: .film)!
// k = index of `prev` in the film
if k % 2 == 0 { show(prev) }                     // even source frame: shown as is
motion.interpolateFilm(prev: prev, cur: cur, odd: k % 2 == 1) { frames, error in
    // even k: t = 0.4 and 0.8; odd k: t = 0.2 and 0.6. Show both, in order, one per 60 Hz refresh.
}
```

Five frames per two source frames, all evenly spaced at 1/60 s. Odd source frames are never shown directly (their moment falls between two refreshes). Letterboxed films can be fed as they are (e.g. 1920 × 800) or padded to 16:9.

**Film 120 (24 → 120 FPS).** `MotionAI(width:height:rate: .film120)`: show every source frame, then the four frames `interpolateFilm` returns (t = 0.2, 0.4, 0.6, 0.8; `odd` is ignored), one per 120 Hz refresh. About 20 to 25 ms per pair on a MacBook Air M2 at 1080p, inside the 41.7 ms a 24 FPS pair leaves.

Frames must be IOSurface-backed, Metal-compatible bi-planar YCbCr `CVPixelBuffer`s, which is what video decoders give you. The completion runs on a Metal callback queue; keep `prev` and `cur` alive until it fires.

Add the package:

```swift
dependencies: [
    .package(url: "https://github.com/tenspav/Motion", branch: "main"),
],
targets: [
    .target(name: "YourApp", dependencies: ["Motion"]),
]
```

**Requirements:** an Apple silicon Mac with macOS 26 or an iPhone / iPad with iOS 26, Xcode 26 (Swift 6).

## Model

Motion AI loads `Sources/Motion/Resources/MotionAI-LayeredMix-open.mlpackage` (a SwiftPM resource) and compiles it on first use; the compiled model is cached in the user's Caches folder. `MFG_AI_MODEL=/path/to/model.mlpackage` overrides it for experiments.

The package ships **`MotionAI-LayeredMix-open`**, a 28K-parameter FP16 model trained from random initialization on open data only: CC0 procedural scenes made for this project and CC BY 3.0 Blender Foundation films, encoded and decoded through low-latency HEVC like a real stream. Every op runs on the Neural Engine. Clone the repo and the full engine works with no extra download. See the [model card](MODEL_CARD.md) and [DATASETS.md](DATASETS.md).

The engine binds this contract (`layered-mix-v1`). Every tensor is Float16 with shape `[1, C, H, W]`, H × W = frame size / 8 (135 × 240 for 1920 × 1080). The bundled model is convolutions only, so the engine reshapes it to the session's frame size on first use (cached; any size up to 3840 wide with both sides a multiple of 8, e.g. 1280 × 720, 2560 × 1440, 3840 × 2160):

| Input | C | Contents |
|---|---|---|
| `luma` | 16 | Per 8×8 cell, the mean luma (normalized code values: 8-bit / 255, 10-bit / 1023) of its eight 2×4 bins: A in 0-7, B in 8-15 |
| `vectors` | 24 | 12 candidate vectors (x, y) in full-res px / 512, zero when invalid: channels 2k, 2k + 1. k 0-5 = A → B, 6-11 = B → A; within each, the motion-estimation field at the cell, its left, right, up and down neighbours, then the anchored field |
| `evidence` | 28 | 0-11: per candidate, the \|A − B\| luma match at its two endpoints (1 when invalid); 12-23: per candidate, valid (1) or not (0); 24: mean \|A − B\| of the 8 bins; 25-27: host guide (zero) |

| Output | C | Contents |
|---|---|---|
| `mode0_logits` | 12 | Per cell, a score per candidate; the best valid one per direction is the primary motion |
| `mode1_logits` | 12 | Per cell, a score per candidate; the best valid one more than 2 px from the primary is the secondary motion |
| `mix4` | 20 | Per 4×4 subcell s (TL, TR, BL, BR): channels 5s + k, k = weights of A primary, B primary, A secondary, B secondary, unwarped blend |
| `detail4` | 4 | Per subcell s: a detail term in 10-bit code units, scaled by 4t(1 − t) and clamped to the taps' range |
| `protection4` | 12 | Per subcell s: channels 3s + k (bound by the engine; the compose does not apply it) |

Compute units: `cpuAndNeuralEngine`. Every op must run on the Neural Engine to meet the budget.

## Benchmarks

**Bundled open-data model vs the internal reference model** (MacBook Air M2, 1080p, 30 → 60 FPS, live-paced offline chain on a 300-pair gameplay recording, 3 alternating rounds, medians; the desktop was busy, so compare the columns, not the absolute times):

| | Internal reference model | **MotionAI-LayeredMix-open** |
|---|---|---|
| Ops on the Neural Engine | 24 / 24 | **24 / 24** |
| Neural Engine prediction, p50 / p95 | 1.0 / 1.7 ms | **1.0 / 1.6 ms** |
| Made frame, p50 / p95 | 12.6 / 30.6 ms | **11.7 / 28.3 ms** |

The tables below were measured earlier with the internal reference model, which uses the same architecture and contract. The source of each number is the internal progress log, entry given in brackets.

**Live stream** (a 1080p console stream over a long-distance internet route, Wi-Fi 5 GHz, open-world walk) [1]:

| | **Motion AI** |
|---|---|
| ⚡ Made frame, p50 / p95 | **11.10 / 13.70 ms** |
| 🖥️ GPU time per made frame | **7.55 ms** |
| 🔁 Repeated frames | **0** |
| ⏱️ AI frames that came late | 2 of 4,596 pairs |

A later live session (camera and map) [2]: 3,445 AI pairs, 76 held (73 fades, 2 while loading, 1 late), Neural Engine 1.1 / 1.5 ms, made frame 11.4 / 13.5 ms typical, contention guard never engaged.

**Picture quality** (live 60 FPS recordings; real frames k and k + 2 make a midpoint scored against real frame k + 1, a 66.7 ms gap, twice the live step; Y-PSNR, higher is better) [5]:

| | Steady sections | Key moments | Regression windows |
|---|---|---|---|
| **Motion AI** | **32.12 dB** | **26.59 dB** | **26.04 dB** |

**Offline made-frame time**, live-paced chain, medians of 3 rounds, p50 / p95 [6]:

| | **Motion AI** |
|---|---|
| 30 → 60 FPS | **12.86 / 14.95 ms** |
| 30 → 120 FPS | **19.21 / 23.40 ms** |

**Neural Engine gate** (the model architecture before training, paced like a live stream) [7]: every op on the Neural Engine, paced prediction p95 2.1 ms. A warm-up prediction at pack time later brought the paced p50 from 2.0 to 1.7 ms [8].

Sources (internal progress log): [1] 2026-11-30 16:25 · [2] 2026-12-01 09:35 · [3] 2026-12-01 08:05 · [4] 2026-11-30 23:55 · [5] 2026-11-30 06:45 and 07:35 · [6] 2026-11-30, live chain faster in every round · [7] 2026-11-29 21:29 · [8] 2026-11-30 02:52.

Run it yourself:

```bash
swift build -c release
swift run -c release motion-bench your-clip.mp4 --count 300   # any 30 FPS recording; the AI path needs 1080p
swift run -c release motion-bench your-clip.mp4 --no-apple    # Motion AI only
swift test
```

`motion-bench` rebuilds every frame i + 1 from frames i and i + 2, scores it (Y-PSNR, edge PSNR, steadiness), times it, counts each pair's outcome (AI, dissolve, repeat) and runs Apple's `VTLowLatencyFrameInterpolation` next to it. Without a model every made frame is a dissolve, and the bench says so.

## Datasets & Credits

The bundled model is trained only on open data (full list, licenses and SHA-256 hashes in [DATASETS.md](DATASETS.md)):

- Original procedural scenes generated for this project, dedicated CC0 1.0.
- *Big Buck Bunny* (Sunflower 1080p60 edition), CC BY 3.0, © 2008 Blender Foundation / www.bigbuckbunny.org; Sunflower edition © 2013 Janus B. Kristensen.
- *Sintel*, CC BY 3.0, © Blender Foundation / www.sintel.org.
- *Tears of Steel*, CC BY 3.0, (CC) Blender Foundation / mango.blender.org.

- The numbers above come from gameplay recordings of console streams captured for testing (named by what they show, such as "city drive" and "open-world walk"). None of this footage is included; game footage belongs to its publishers.
- The block motion search is Apple's VideoToolbox motion estimator, and the model runs through Apple's Core ML. Everything else is Metal and Swift in this repository.

This section is updated whenever footage used for benchmarks or training changes.

## License

MIT for the code and the bundled model weights. See [LICENSE](LICENSE). The training data attributions in [DATASETS.md](DATASETS.md) travel with the model.
