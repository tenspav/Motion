<p align="center">
  <img src="assets/icon.svg" width="140" alt="Motion icon">
</p>

<h1 align="center">Motion</h1>

<p align="center">
  <b>Real-time 30 → 60 FPS frame generation for Apple silicon, built for live game streaming.</b>
</p>

<p align="center">
  <img alt="Swift 6" src="https://img.shields.io/badge/Swift-6-F05138?logo=swift&logoColor=white">
  <img alt="platforms" src="https://img.shields.io/badge/platforms-macOS%2026%20%7C%20iOS%2026-lightgrey">
  <img alt="engine" src="https://img.shields.io/badge/engine-Metal%20%2B%20VideoToolbox-orange">
  <img alt="geometry" src="https://img.shields.io/badge/geometry-v0.8--beta-yellow">
  <img alt="Motion AI" src="https://img.shields.io/badge/Motion%20AI-r7%20LayeredMix-blueviolet">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
</p>

<p align="center">
  <a href="#what-it-does">What it does</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#measured">Measured</a> ·
  <a href="#milestones">Milestones</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmark-it-yourself">Bench</a> ·
  <a href="#datasets--credits">Credits</a>
</p>

---

## What it does

A game stream arrives at 30 frames per second. Motion draws a new frame between every two real ones, so the screen gets a fresh picture every 16.7 ms instead of every 33 ms. It works out how each part of the picture moved, then draws the picture halfway along that movement, in about 11 ms on a MacBook Air M2.

It is the frame-generation engine of the FramePortal Remote Play client (current build **v2.1.34**), where it runs in two layers:

| Layer | What it is | In this repo |
|---|---|---|
| **Motion geometry** (v0.8-beta) | Hardware motion search (VideoToolbox) plus Metal shaders: dense motion fields, per-pixel selection, static-HUD lock, subtitle, fade and pop-up guards, YCbCr warp. Hand-designed, no trained weights. | ✅ Full source, one Swift file |
| **Motion AI** (r7 LayeredMix) | A small model on the **Neural Engine** that takes Motion's own fields and midpoint grid and decides how to mix the warped layers, then a soft overlapped warp on the GPU. FramePortal's only live engine on Mac since v2.1.33. | Interface only (`MotionPairRefiner`). The model is **not distributed** |

Motion works on its own: with no refiner attached, it builds, runs and makes every frame by itself.

- Works on the decoded frames as they are: 8-bit and 10-bit HDR bi-planar YCbCr (`420v`, `420f`, `x420`), no RGB round trip, no extra copy.
- Never blocks the caller: a busy pair is refused at once (`trySubmit`), so a stream never waits on frame generation.
- Hard scene cuts repeat the real frame instead of ghosting two scenes together.
- Optional 30 → 120 FPS mode (three frames per pair) for 120 Hz displays.

## How it works

```
 real frame A ──┐
                ├─> 1. guides ─> 2. VideoToolbox motion search (A→B and B→A)
 real frame B ──┘                  │
                                   ├─> 3. anchored dense fields + propagation              (Metal)
                                   ├─> 4. splat to the midpoint, per-pixel select, grid fix (Metal)
                                   │       guards: static HUD · subtitles · fades · pop-up boxes · cuts
                                   │
                                   ├─> 5a. Motion geometry: soft upsample + YCbCr warp      (Metal)  ─┐
                                   └─> 5b. optional refiner (Motion AI):                              ├─> made frame
                                           pack ─> Neural Engine ─> layered warp            (GPU)    ─┘
```

1. **Guides.** Small luma guides of both frames, built on the GPU.
2. **Find the motion.** The hardware motion estimator measures how 16×16 blocks moved, in both directions, while the GPU prepares the next steps in parallel.
3. **Refine it.** Metal shaders build dense anchored fields at 4 px, check them forwards and backwards, and keep each object on its own motion.
4. **Decide per pixel.** The fields are splatted to the midpoint and each pixel picks its best vector. Guards step in where motion search is known to fail:
   - **Static HUD:** minimap, icons and prompts are learned over time and locked in place.
   - **Subtitles:** glyphs in the lower band are never torn by world motion.
   - **Fades and exposure changes:** a clean cross-fade, or a search redone on brightness-matched guides.
   - **Pop-up boxes over a panning map:** outlier vectors fall back to the zero or camera vector (on by default).
   - **Hard cuts:** the real frame is repeated.
5. **Draw the frame.** Both real frames are warped halfway and blended; areas visible in only one frame use that frame. When a refiner is attached, the refiner draws it from the same fields instead.

The shader-by-shader design is in [MOTION.md](MOTION.md). Every experiment, with its numbers, is in [MOTION_PROGRESS.md](MOTION_PROGRESS.md).

## Measured

All numbers are measured on a **MacBook Air M2** at 1080p. Clips are gameplay recordings captured for testing, named by what they show.

### Live stream: Motion AI vs Motion geometry alone

A live 1080p console stream over a long-distance internet route (Wi-Fi 5 GHz), an open-world walk, same session setup (2026-11-30):

| | Motion v0.8 (geometry alone) | **Motion AI** |
|---|---|---|
| ⚡ Made frame, p50 / p95 | 11.50 / 14.50 ms | **11.10 / 13.70 ms** |
| 🖥️ GPU time per made frame | 8.55 ms | **7.55 ms** |
| 🔁 Repeated frames | | **0** |
| ⏱️ AI frames that came late | | 2 of 4,596 pairs |

### Picture quality: Motion AI vs Motion v0.8

Live 60 FPS recordings (a city drive and others) in which real and made frames alternate. Real frames k and k + 2 make a midpoint scored against the real frame k + 1: a 66.7 ms gap, twice the live step, so this is a harsh test. Y-PSNR, higher is better.

| | Steady sections | Key moments | Regression windows |
|---|---|---|---|
| Motion v0.8 | 31.97 dB | 26.10 dB | 25.65 dB |
| **Motion AI** | **32.12 dB** | **26.59 dB** | **26.04 dB** |

Offline made-frame time on the same machine, live-paced chain, medians of 3 rounds (p50 / p95):

| | Motion v0.8 | **Motion AI** |
|---|---|---|
| 30 → 60 FPS | 13.34 / 15.27 ms | **12.86 / 14.95 ms** |
| 30 → 120 FPS | 19.50 / 25.62 ms | **19.21 / 23.40 ms** |

### Pop-up guard (on by default since FramePortal v2.1.33)

Info boxes fading in over a panning map broke up into an 8 px mosaic in both engines. PSNR inside the box, mean / worst pair:

| | Guard off | **Guard on** |
|---|---|---|
| Motion v0.8 | 20.55 / 12.79 dB | **25.01 / 19.53 dB** |
| Motion AI | 21.82 / 16.22 dB | **26.23 / 20.07 dB** |

The guard only runs on pairs whose motion field mostly follows one camera pan (a map or menu scrolling as one picture). The regular quality suites are unchanged, and the made-frame time stayed inside the run-to-run noise band (30 → 60 FPS, p50 −0.42 / p95 +0.09 ms).

### Motion geometry vs Apple's interpolator

Against `VTLowLatencyFrameInterpolation` on a 1080p30 HDR city-drive recording (frames 1 and 3 rebuild frame 2):

| | Motion v0.8 | Apple |
|---|---|---|
| ⚡ Made frame p50 / p95 (offline) | **12.7 / 15.4 ms** | 14.8 / 16.7 ms |
| 🖼️ Overall picture (Y-PSNR) | **29.43 dB** | 28.17 dB |
| 📏 Thin edges (edge PSNR) | **26.72 dB** | 26.61 dB |
| 🎞️ Steadiness, frame to frame | **25.81 dB** | 24.72 dB |
| 🧠 Neural Engine | 0 % | not documented |

## Milestones

> **v0.8-beta, Motion geometry (2026-11-24).** Fade and exposure guard (tunnel exit 36.16 → 40.22 dB, map close 36.83 → 41.93 dB), 0.6 to 1.1 ms faster p50 at bit-identical output, then the minimap panel mask and the `MotionPairRefiner` hook.

> **Motion AI r7 LayeredMix (2026-11-29 → 11-30).** A Neural Engine model on Motion's own fields and midpoint grid. It passed its M2 timing gate with every op on the Neural Engine, beat v0.8 on quality (steady 31.97 → 32.12 dB), then on speed in a live stream (p95 14.50 → 13.70 ms, GPU 8.55 → 7.55 ms).

> **Motion AI only + pop-up guard (FramePortal v2.1.33, 2026-11-30).** Motion AI becomes the single live engine on Mac. A pair it does not deliver in time (late, busy, a fade) is a plain dissolve of the two real frames instead of a second engine's warp; cuts still repeat the real frame. The pop-up guard is on by default (box worst pair 12.79 → 19.53 dB on v0.8, 16.22 → 20.07 dB on Motion AI).

> **Neural Engine contention guard (FramePortal v2.1.34, 2026-12-01).** When macOS background work holds the Neural Engine, the prediction stretched from about 1.4 ms to 5.3 / 5.6 ms (p50 / p95) and 203 of 214 pairs missed their deadline. FramePortal now shows the native 30 FPS frames when more than 25 % of recent AI pairs are late, times a probe prediction every 15 native frames off the frame path, and resumes Motion AI after 3 probes in a row under 3 ms. No added latency, and no minutes of ghostly dissolves while the Neural Engine is busy.

Full changelog:

| Version | Date | Highlights |
|---|---|---|
| **FramePortal v2.1.34** | 2026-12-01 | Neural Engine contention guard (in the app's Motion AI integration; the geometry engine is unchanged) |
| **FramePortal v2.1.33** | 2026-11-30 | Pop-up guard on by default; exclusive refiner mode (dissolve instead of a second warp); fade hysteresis as a pure, tested step |
| **Motion AI r7** | 2026-11-30 | Live: 11.10 / 13.70 ms vs v0.8 11.50 / 14.50 ms, GPU 7.55 vs 8.55 ms, 0 repeats |
| v0.8-beta (update) | 2026-11-29 | `MotionPairRefiner` hook (no refiner: byte-identical), minimap panel mask, `swift test` smoke tests |
| v0.8-beta | 2026-11-24 | Fade / exposure guard, fewer GPU drains, 120 FPS phase split |
| v0.7-beta | 2026-11-24 | Never-blocking `trySubmit`, clean repeat at hard cuts, subtitle side proof, canonical 10-bit `x420` |
| v0.6-beta | 2026-11-24 | Soft upsample, frame-edge fade and subtitle guard on by default; experimental 120 FPS |
| v0.5-beta | 2026-11-23 | Fused upsample + warp, no CPU waits, proven occlusion only |
| v0.4-beta | 2026-11-23 | Clean frame borders, static HUD locked in place; first public release |
| v0.1 to v0.3 | 2026-11-23 | VideoToolbox motion + per-pixel selection, 5×5 match window, dense anchored fields |

**Still open:** a soft mosaic on very large close-range motion (close to what two endpoint frames can tell), halos around fast cars, see-through layers over fast motion, very thin fast poles.

## Quick start

**Requirements:** an Apple silicon Mac with macOS 26 or an iPhone / iPad with iOS 26, and Xcode 26 (Swift 6). Frames must be IOSurface-backed, Metal-compatible bi-planar YCbCr `CVPixelBuffer`s, which is what video decoders give you.

Add the package:

```swift
// Package.swift
dependencies: [
    .package(url: "https://github.com/tenspav/Motion", branch: "main"),
],
targets: [
    .target(name: "YourApp", dependencies: ["Motion"]),
]
```

or copy [`Sources/Motion/MotionFrameGen.swift`](Sources/Motion/MotionFrameGen.swift) into your project: the engine is that one file.

```swift
import Motion

guard let motion = MotionInterpolator(width: 1920, height: 1080) else { return }   // nil: no Metal device
try motion.start()

// For each new decoded frame `cur`, with the previous one in `prev`:
let admission = motion.trySubmit(prev: prev, cur: cur) { made, error in
    // `made` is the frame halfway between prev and cur, in the same pixel format.
    // At a hard scene cut it is a clean copy of prev (see motion.lastOutcome).
    // Show it halfway between the two real frames' times.
}
if admission == .busy {
    // The previous pair is still running: show the real frame and try again with the next one.
}

motion.end()
```

The completion runs on a Metal callback queue; keep `prev` and `cur` alive until it fires. `interpolate(prev:cur:completion:)` does the same but reports busy as an error, and `interpolate4(prev:cur:completion:)` makes the three 30 → 120 FPS frames.

### Plugging in your own refiner

`motion.refiner` takes any `MotionPairRefiner`. It receives the pair's textures, Motion's VideoToolbox and anchored fields, the static-HUD state, the subtitle mask and Motion's final midpoint grid, and writes the made frame itself. Return `false` from `begin` to leave a pair to Motion. Set `exclusive` to `true` to have Motion show a plain dissolve instead of its own warp on the pairs your refiner does not deliver. The call order and every input are documented in [MOTION.md](MOTION.md#refiner-hook-motion-ai-interface).

## Benchmark it yourself

```bash
swift build -c release
swift run -c release motion-bench your-clip.mp4 --count 300   # any 30 FPS recording up to 1080p
swift run -c release motion-bench your-clip.mp4 --no-apple    # time Motion only
swift test                                                    # GPU smoke tests
```

`motion-bench` rebuilds every frame i + 1 from frames i and i + 2, scores it (Y-PSNR, edge PSNR, steadiness) and times it, next to Apple's interpolator. The tests check a synthetic pan, that a declining refiner leaves the output byte-identical, that an exclusive refiner's skipped pair is the 50/50 dissolve, and the fade hysteresis. Tuning switches for A/B runs are environment variables, listed in [MOTION.md](MOTION.md#tuning-switches) (for example `MFG_POPT=0` turns the pop-up guard off).

## Datasets & Credits

**Motion geometry (this repository)** is hand-designed: classic motion estimation plus Metal shaders, with no trained weights. Its numbers come from gameplay recordings of console streams captured for testing (named here by what they show, such as "city drive" and "open-world walk") and from a synthetic scene generated in code. None of this footage is included; game footage belongs to its publishers.

**Motion AI (not in this repository)** was trained and evaluated on:
- Gameplay recordings captured for testing, the same kind of footage as above (not included).
- Test streams from **Xiph.org Video Test Media** ([media.xiph.org/video/derf](https://media.xiph.org/video/derf/)). Thanks to Xiph.org and the content owners.
- Test streams from the **UVG dataset** (Ultra Video Group, Tampere University; [ultravideo.fi](https://ultravideo.fi/dataset.html)), licensed CC BY-NC. Credit: A. Mercat, M. Viitanen and J. Vanne, "UVG dataset: 50/120fps 4K sequences for video codec analysis and development", ACM MMSys 2020. Because of the non-commercial license, no UVG footage and nothing trained on it is distributed here.

The block motion search is Apple's VideoToolbox motion estimator; everything else is Metal and Swift in this repository. This section is updated whenever footage used for benchmarks or training changes.

## License

MIT. See [LICENSE](LICENSE). The Motion AI model and its weights are not part of this repository and are not distributed.
