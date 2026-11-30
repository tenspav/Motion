<p align="center">
  <img src="assets/icon.svg" width="160" alt="Motion icon">
</p>

<h1 align="center">Motion</h1>

<p align="center">
  <b>Real-time 30 → 60 FPS frame generation for Apple silicon, fast enough for live play.</b><br>
  One Swift file: VideoToolbox motion search + Metal shaders, on the decoded YCbCr frames as they are.<br>
  Plus an open hook for a Neural Engine refiner (Motion AI).
</p>

<p align="center">
  <img alt="version" src="https://img.shields.io/badge/version-v0.8--beta-yellow">
  <img alt="platform" src="https://img.shields.io/badge/platform-macOS%2026%20%7C%20iOS%2026-lightgrey">
  <img alt="engine" src="https://img.shields.io/badge/engine-Metal%20%2B%20VideoToolbox-orange">
  <img alt="neural engine" src="https://img.shields.io/badge/Neural%20Engine-0%25-blueviolet">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
</p>

---

## Motion vs Apple (MacBook Air M2)

Apple ships its own interpolator, `VTLowLatencyFrameInterpolation`. On a 1080p30 HDR gameplay recording (Clip A, driving):

| | Motion v0.8-beta | Apple |
|---|---|---|
| ⚡ Time to make one frame (p50 / p95) | **12.7 / 15.4 ms**\* | 14.8 / 16.7 ms |
| 🖼️ Overall picture quality (Y-PSNR) | **29.43 dB** | 28.17 dB |
| 📏 Thin edges: poles, signs, outlines | **26.72 dB** | 26.61 dB |
| 🎞️ Steadiness, frame to frame | **25.81 dB** | 24.72 dB |
| 🧠 Neural Engine | **0 %** | — |
| 🎨 Formats | 8-bit and 10-bit HDR YCbCr, no RGB round trip | — |

The test is harsh on purpose: frames 1 and 3 rebuild frame 2, twice the motion of a live 30 → 60 step (a plain 50/50 blend scores 26.17 / 24.13 dB).
\* Fade guard on, mean of 4 interleaved rounds of 300 frames; v0.7-beta measured 13.3 / 16.2 ms in the same rounds. Apple's numbers are from an earlier run on the same clip.

| Live, 3 minutes at 60 FPS | Missed 60 Hz frames | Generated frames that arrived late |
|---|---|---|
| Motion | **1.8 %** | **1** |
| Apple | 9.8 % | 922 |

(Live numbers from an earlier Motion version, v0.1-beta. Motion v0.8-beta live, 2026-11-30: 11.50 / 14.50 ms per made frame, p50 / p95.)

## Milestone: Motion AI (2026-11-30)

> **Motion AI** is a second engine that plugs into Motion through the `MotionPairRefiner` hook. It reuses Motion's own motion fields, static-HUD state, subtitle mask and midpoint grid, runs a small model on the **Neural Engine**, and warps the frame on the GPU. Motion's own frame stays the fallback for every pair. In a live PS5 stream test it made frames faster than Motion v0.8:

| Live PS5 stream, 2026-11-30 | Motion v0.8-beta | Motion AI |
|---|---|---|
| ⚡ Made frame p50 / p95 | 11.50 / 14.50 ms | **11.10 / 13.70 ms** |
| 🖥️ GPU time per made frame | 8.55 ms | **7.55 ms** |
| 🔁 Repeated frames | | **0** |
| ⏱️ Late, fell back to v0.8 | | 2 of 4,596 pairs |

Poles, wires, fences and the minimap stayed clean. Pop-up UI boxes still break up on AI frames, so **Motion v0.8 stays the default** and Motion AI is an opt-in beta.

**What is in this repo:** the refiner interface (`MotionPairRefiner`, `MotionRefineInputs`) and the per-pair fallback logic, documented in [MOTION.md](MOTION.md#refiner-hook-motion-ai-interface). **What is not:** the Motion AI model and its weights. With no refiner set, Motion's output is byte-identical (a test checks this). The full Motion AI log is in [MOTION_PROGRESS.md](MOTION_PROGRESS.md#motion-ai-a-neural-engine-refiner-on-motions-fields-2026-11-24-to-2026-11-30).

## What's new in v0.8-beta

> **Fade and exposure guard:** while the motion search runs, Motion compares the two frames' brightness in 16×9 zones (about 0.55 ms on the CPU, off the critical path). On a fade it makes a clean cross-fade, or redoes the search on brightness-matched guides. Pairs without a fade give exactly the same output as before.

| Scene | v0.7-beta | v0.8-beta |
|---|---|---|
| 🚇 Tunnel exit (fade from grey, rising exposure) | 36.16 dB | **40.22 dB** (+4.1) |
| 🗺️ Closing a full-screen map | 36.83 dB | **41.93 dB** (+5.1) |
| 📍 Static map, dark-speck pixels per frame | up to 12,060 | **0** (12 of 12 pairs) |

> **Minimap panel mask:** a translucent minimap panel in the lower-left corner is held still while it is detected, so world shadows seen through it cross-fade instead of tearing (same PSNR, about +0.1 ms).

> **Fewer GPU drains, same pixels:** clears, the subtitle pre-test and the first search scores now overlap the hardware motion search; HUD reads are skipped when nothing is masked; two kernels are reordered. Output is bit-identical to v0.7, **0.6 to 1.1 ms faster** at p50.

| Where the time goes (GPU, 1080p, M2) | ms |
|---|---|
| Anchored search + 3 propagation steps | 1.35 + 3 × 0.65 |
| Per-pixel selection (`mfg_select`) | 1.44 |
| Subtitle guard | 0.30 |
| Final grid + grid fix | 0.14 |
| Fused upsample + warp (`mfg_upwarp`) | 4.4 to 4.7 |
| Waiting on the hardware motion search | ~2.3 |

## Milestones and changelog

| Version | Date | Highlights |
|---|---|---|
| **Motion AI** (milestone, not a release) | 2026-11-30 | Live PS5 test: 11.10 / 13.70 ms vs v0.8 11.50 / 14.50 ms, GPU 7.55 vs 8.55 ms, 0 repeats. Opt-in beta; weights not included |
| **v0.8-beta** (update) | 2026-11-29 | Refiner hook `MotionPairRefiner` with per-pair fallback (no refiner: byte-identical); minimap panel mask; smoke tests (`swift test`) |
| **v0.8-beta** | 2026-11-24 | Fade / exposure guard, fewer GPU drains (0.6 to 1.1 ms faster p50, bit-identical), 120 FPS phase split (first frame 14.3 vs 24.8 ms p50, off by default) |
| v0.7-beta | 2026-11-24 | Never-blocking `trySubmit`, **clean repeat at hard cuts** (no ghost of two scenes), side-proof **subtitle fix**, canonical 10-bit `x420` |
| v0.6-beta | 2026-11-24 | Soft upsample, frame-edge fade and subtitle guard on by default; experimental 120 FPS (3 frames per pair, ~25 ms at 1080p) |
| v0.5-beta | 2026-11-23 | Faster pipeline (fused upsample + warp, no CPU waits), proven occlusion |
| v0.4-beta | 2026-11-23 | Clean frame borders, static HUD locked in place; first public release |
| v0.3-beta | 2026-11-23 | Dense anchored fields splatted to the midpoint (not released on its own) |
| v0.2-beta | 2026-11-23 | 5×5 match window, guarded vector median, confidence fallback |
| v0.1-beta | 2026-11-23 | First engine: VideoToolbox 16×16 motion, per-pixel selection, YCbCr warp |

**Still in progress:** halos around fast cars, slow exposure ramps with motion, see-through layers over fast motion (a car's shadow, a translucent minimap), rows of identical objects, very thin fast poles.

## How it works

1. **Find the motion.** The hardware motion estimator measures how blocks of the picture moved between the two frames, in both directions.
2. **Refine it per pixel.** Metal shaders build dense motion fields, check them forwards and backwards, and keep objects on their own motion. Static HUD elements are learned over time and locked in place.
3. **Draw the middle frame.** Both real frames are warped halfway and blended. Areas only visible in one frame use that frame. Uncertain pixels fade to a soft blend instead of tearing.

The full shader-by-shader design is in [MOTION.md](MOTION.md). Every experiment, with its numbers, is in [MOTION_PROGRESS.md](MOTION_PROGRESS.md).

## Requirements

- Apple silicon Mac with macOS 26, or iPhone / iPad with iOS 26
- Swift 6 toolchain (Xcode 26)
- Frames as bi-planar YCbCr `CVPixelBuffer`s (`420v`, `420f`, `x420`), IOSurface-backed and Metal-compatible. Video decoders give you these.

## Use it

Add the package (`https://github.com/tenspav/Motion`), or copy [`Sources/Motion/MotionFrameGen.swift`](Sources/Motion/MotionFrameGen.swift) into your project.

```swift
import Motion

guard let motion = MotionInterpolator(width: 1920, height: 1080) else { return }   // nil: no Metal device
try motion.start()

// For each new decoded frame `cur`, with the previous one in `prev`:
let admission = motion.trySubmit(prev: prev, cur: cur) { made, error in
    // made: the frame halfway between prev and cur, in the same pixel format.
    // At a hard scene cut it is a clean copy of prev (see motion.lastOutcome).
    // Show it halfway between the two real frames' times.
}
if admission == .busy {
    // The previous pair is still running: show the real frame only and try again with the next one.
}

motion.end()
```

`interpolate(prev:cur:completion:)` does the same but reports busy as an error. The completion runs on a Metal callback queue. Keep `prev` and `cur` alive until it fires.

## Benchmark it yourself

```bash
swift run -c release motion-bench your-clip.mp4 --count 300
swift test   # GPU smoke tests: a synthetic pan, and a declining refiner gives byte-identical output
```

This works with any 30 FPS recording up to 1080p. Add `--no-apple` to time Motion only. Tuning switches for A/B tests are environment variables, listed in [MOTION.md](MOTION.md#tuning-switches).

## Datasets & Credits

**Motion (this repository)** is hand-designed: classic motion estimation plus Metal shaders, with no trained weights. Its quality and speed numbers come from recordings of PS5 gameplay streams captured for testing (labelled neutrally here: "Clip A" is a driving clip, "Rec 1" to "Rec 7" are other gameplay recordings) and from a synthetic test scene generated in code. None of this footage is included. Game footage belongs to its publishers.

**Motion AI (not in this repository)** was trained and evaluated on:
- PS5 gameplay recordings captured for testing (the same kind of footage as above; not included).
- Test streams from **Xiph.org Video Test Media** ([media.xiph.org/video/derf](https://media.xiph.org/video/derf/)). Thanks to Xiph.org and the content owners.
- Test streams from the **UVG dataset** (Ultra Video Group, Tampere University; [ultravideo.fi](https://ultravideo.fi/dataset.html)), licensed CC BY-NC. Credit: A. Mercat, M. Viitanen and J. Vanne, "UVG dataset: 50/120fps 4K sequences for video codec analysis and development", ACM MMSys 2020. Because of the non-commercial license, no UVG footage and nothing trained on it is shipped in this repository.

The motion estimation itself comes from Apple's VideoToolbox motion estimator; everything else is Metal and Swift in this repository.

This section is kept up to date whenever footage used for benchmarks or training is added or changed.

## License

MIT. See [LICENSE](LICENSE).
