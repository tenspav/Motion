import Foundation
import AVFoundation
import CoreVideo
import QuartzCore
import VideoToolbox
import Motion

// motion-bench: Motion AI vs Apple's VTLowLatencyFrameInterpolation on a real 30 FPS recording.
//
// Skip-one test: frames i and i+2 make a midpoint, which is scored against the real frame i+1. The gap is twice a
// live 30 -> 60 step, so it is a harsh test with the same failure modes.
//   Y-PSNR      whole picture (luma, video range)
//   edge PSNR   strong-gradient pixels only: thin lines, poles, signs, silhouettes
//   steady      PSNR of the frame-to-frame change of the error (low = shimmer / wobble)
// Motion AI's outcome per pair is counted: AI frame, dissolve (late, busy, loading, fade) or repeat (cut).
// Without a model (MotionAIModel.isBundled false and MFG_AI_MODEL unset) every made frame is a dissolve.
//
// usage: motion-bench CLIP.mp4 [--count N] [--start S] [--no-apple]
//
// --film (rate .film, 24 -> 60 FPS phases) on a 60 FPS clip: frames i and i+5 are the pair, the real frames i+1..i+4
// sit at t = 0.2, 0.4, 0.6, 0.8 and score the made frames (even pass: 0.4 / 0.8, odd pass: 0.2 / 0.6). The gap is
// twice a real 24 FPS step. Compared with the time-weighted blend of the pair.
// --film-out OUT.mp4 on a 24 FPS clip: the real 24 -> 60 cadence written as a 60 FPS H.264 file to watch.
// --film120 with either: rate .film120 (24 -> 120 FPS: all four phases per pair, a 120 FPS file).

let args = Array(CommandLine.arguments.dropFirst())
func opt(_ k: String) -> String? { args.firstIndex(of: k).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }

guard #available(macOS 26.0, *) else { print("needs macOS 26"); exit(1) }
guard let path = args.first, !path.hasPrefix("--") else {
    print("usage: motion-bench CLIP.mp4 [--count N] [--start S] [--no-apple]")
    exit(1)
}
let count = Int(opt("--count") ?? "300") ?? 300
let start = Double(opt("--start") ?? "0") ?? 0
let useApple = !args.contains("--no-apple")
let f120 = args.contains("--film120")
let filmTruth = args.contains("--film") || (f120 && opt("--film-out") == nil)
let filmOut = opt("--film-out")

/// Blocks until a completion-style call returns.
func wait<T>(_ body: (@escaping @Sendable (T?, Error?) -> Void) -> Void) -> T? {
    let sem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var out: T?
    body { v, _ in out = v; sem.signal() }
    sem.wait()
    return out
}

func percentile(_ v: [Double], _ p: Double) -> Double {
    guard !v.isEmpty else { return 0 }
    let s = v.sorted()
    return s[min(s.count - 1, Int(Double(s.count - 1) * p / 100 + 0.5))]
}

/// Luma plane as 0...1 floats (8- or 10-bit, video range).
func luma(_ b: CVPixelBuffer) -> [Float] {
    CVPixelBufferLockBaseAddress(b, .readOnly); defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
    let w = CVPixelBufferGetWidth(b), h = CVPixelBufferGetHeight(b)
    let stride = CVPixelBufferGetBytesPerRowOfPlane(b, 0), base = CVPixelBufferGetBaseAddressOfPlane(b, 0)!
    let f = CVPixelBufferGetPixelFormatType(b)
    let ten = f == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || f == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
    let full = f == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange || f == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
    var out = [Float](repeating: 0, count: w * h)
    for y in 0..<h {
        let row = base.advanced(by: y * stride)
        for x in 0..<w {
            var v = ten ? Float(row.assumingMemoryBound(to: UInt16.self)[x] >> 6) / 1023
                        : Float(row.assumingMemoryBound(to: UInt8.self)[x]) / 255
            if full { v = 16.0 / 255 + v * 219 / 255 }
            out[y * w + x] = v
        }
    }
    return out
}

/// Strong luma gradient in the true frame.
func edges(_ y: [Float], _ w: Int, _ h: Int) -> [Bool] {
    var e = [Bool](repeating: false, count: y.count)
    for r in 1..<(h - 1) {
        for c in 1..<(w - 1) {
            let k = r * w + c
            let gx = y[k + 1] - y[k - 1], gy = y[k + w] - y[k - w]
            e[k] = gx * gx + gy * gy > 0.06 * 0.06
        }
    }
    return e
}

struct Score {
    var se = 0.0, n = 0, ese = 0.0, en = 0
    var prevErr: [Float]?, jse = 0.0, jn = 0
    mutating func add(_ got: [Float], _ truth: [Float], _ edge: [Bool]) {
        var err = [Float](repeating: 0, count: truth.count)
        for k in 0..<truth.count {
            let d = got[k] - truth[k]
            err[k] = d
            se += Double(d * d); n += 1
            if edge[k] { ese += Double(d * d); en += 1 }
            if let p = prevErr { let j = Double(d - p[k]); jse += j * j; jn += 1 }
        }
        prevErr = err
    }
    static func db(_ e: Double, _ n: Int) -> Double { 10 * log10(1 / max(e / Double(max(n, 1)), 1e-12)) }
    var line: String { String(format: "%6.2f dB  %6.2f dB  %6.2f dB", Self.db(se, n), Self.db(ese, en), Self.db(jse, jn)) }
}

/// Apple's low-latency interpolator (8-bit input in its own layout; frames are copied into it).
@available(macOS 26.0, *)
final class AppleInterpolator: @unchecked Sendable {
    private let processor = VTFrameProcessor()
    private let config: VTLowLatencyFrameInterpolationConfiguration
    private var srcPool: CVPixelBufferPool?, dstPool: CVPixelBufferPool?
    private var transfer: VTPixelTransferSession?

    init?(width: Int, height: Int) {
        guard VTLowLatencyFrameInterpolationConfiguration.isSupported,
              let c = VTLowLatencyFrameInterpolationConfiguration(frameWidth: width, frameHeight: height, numberOfInterpolatedFrames: 1)
        else { return nil }
        config = c
        do { try processor.startSession(configuration: c) } catch { return nil }
        CVPixelBufferPoolCreate(nil, nil, c.sourcePixelBufferAttributes as CFDictionary, &srcPool)
        CVPixelBufferPoolCreate(nil, nil, c.destinationPixelBufferAttributes as CFDictionary, &dstPool)
        VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &transfer)
    }

    private func copy(_ b: CVPixelBuffer) -> CVPixelBuffer? {
        guard let srcPool, let transfer else { return nil }
        var o: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, srcPool, &o)
        guard let o, VTPixelTransferSessionTransferImage(transfer, from: b, to: o) == noErr else { return nil }
        return o
    }

    /// Converts both frames first (as a live pipeline would), then times only the interpolation.
    func midpoint(_ a: CVPixelBuffer, _ b: CVPixelBuffer, pts: Int64) -> (CVPixelBuffer?, Double) {
        guard let ca = copy(a), let cb = copy(b), let dstPool else { return (nil, 0) }
        var out: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, dstPool, &out)
        let t = { (us: Int64) in CMTime(value: us, timescale: 1_000_000) }
        guard let out,
              let p = VTFrameProcessorFrame(buffer: ca, presentationTimeStamp: t(pts)),
              let c = VTFrameProcessorFrame(buffer: cb, presentationTimeStamp: t(pts + 66_666)),
              let d = VTFrameProcessorFrame(buffer: out, presentationTimeStamp: t(pts + 33_333)),
              let params = VTLowLatencyFrameInterpolationParameters(sourceFrame: c, previousFrame: p, interpolationPhase: [0.5], destinationFrames: [d])
        else { return (nil, 0) }
        let t0 = CACurrentMediaTime()
        let r: CVPixelBuffer? = wait { (done: @escaping @Sendable (CVPixelBuffer?, Error?) -> Void) in
            processor.process(parameters: params) { _, err in done(err == nil ? out : nil, err) }
        }
        return (r, (CACurrentMediaTime() - t0) * 1000)
    }

    func end() { processor.endSession() }
}

// MARK: - run

let asset = AVURLAsset(url: URL(fileURLWithPath: path))
guard let track = try await asset.loadTracks(withMediaType: .video).first, let reader = try? AVAssetReader(asset: asset) else {
    print("cannot open \(path)"); exit(1)
}
reader.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 600), duration: .positiveInfinity)
let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
    kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
    kCVPixelBufferMetalCompatibilityKey as String: true])
output.alwaysCopiesSampleData = false
reader.add(output)
guard reader.startReading() else { print("reader failed"); exit(1) }
func nextFrame() -> CVPixelBuffer? { output.copyNextSampleBuffer().flatMap { CMSampleBufferGetImageBuffer($0) } }

guard let first = nextFrame() else { print("no frames"); exit(1) }
let W = CVPixelBufferGetWidth(first), H = CVPixelBufferGetHeight(first)
if filmTruth || filmOut != nil {
    guard let m = MotionAI(width: W, height: H, rate: f120 ? .film120 : .film) else { print("Motion AI film rate unavailable"); exit(1) }
    do { try MotionAI.loadModel() } catch { print("Motion AI model: \(error) (made frames will be dissolves)") }
    try m.start()
    MotionAI.resetStats()
    var outcomes: [String: Int] = [:], ms: [Double] = []
    func film(_ a: CVPixelBuffer, _ b: CVPixelBuffer, odd: Bool) -> [CVPixelBuffer]? {
        let t0 = CACurrentMediaTime()
        let o: [CVPixelBuffer]? = wait { (done: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) in
            m.interpolateFilm(prev: a, cur: b, odd: odd, completion: done)
        }
        ms.append((CACurrentMediaTime() - t0) * 1000)
        outcomes["\(m.lastOutcome)", default: 0] += 1
        return o
    }
    if let filmOut {
        // 24 -> 60: source k even -> show k, (k,k+1) @ 0.4, 0.8; k odd -> (k,k+1) @ 0.2, 0.6.
        let url = URL(fileURLWithPath: filmOut); try? FileManager.default.removeItem(at: url)
        let w = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let inp = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: W, AVVideoHeightKey: H,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 20_000_000]])
        inp.expectsMediaDataInRealTime = false
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: nil)
        w.add(inp); w.startWriting(); w.startSession(atSourceTime: .zero)
        var n: Int64 = 0
        func put(_ b: CVPixelBuffer) {
            while !inp.isReadyForMoreMediaData { usleep(1000) }
            ad.append(b, withPresentationTime: CMTime(value: n, timescale: f120 ? 120 : 60)); n += 1
        }
        var a = first, k = 0
        while k < count, let b = nextFrame() {
            let odd = k % 2 == 1
            if !odd || f120 { put(a) }
            for f in film(a, b, odd: odd) ?? Array(repeating: a, count: f120 ? 4 : 2) { put(f) }
            a = b; k += 1
        }
        inp.markAsFinished()
        let sem = DispatchSemaphore(value: 0); w.finishWriting { sem.signal() }; sem.wait()
        print("wrote \(filmOut): \(k) source frames -> \(n) frames at \(f120 ? 120 : 60) FPS")
    } else {
        var win: [CVPixelBuffer] = [first]
        var sBlend = Score(), sMotion = Score(), k = 0
        while k < count {
            while win.count < 6, let f = nextFrame() { win.append(f) }
            guard win.count == 6 else { break }
            let la = luma(win[0]), lb = luma(win[5])
            for odd in f120 ? [false] : [false, true] {
                let ts: [Float] = f120 ? [0.2, 0.4, 0.6, 0.8] : odd ? [0.2, 0.6] : [0.4, 0.8]
                let idx = f120 ? [1, 2, 3, 4] : odd ? [1, 3] : [2, 4]
                let outs = film(win[0], win[5], odd: odd)
                for q in 0..<ts.count {
                    let truth = luma(win[idx[q]]), e = edges(truth, W, H), t = ts[q]
                    let blend = zip(la, lb).map { (1 - t) * $0 + t * $1 }
                    sBlend.add(blend, truth, e)
                    sMotion.add(outs.map { luma($0[q]) } ?? blend, truth, e)
                }
                k += 1
            }
            win.removeFirst(5)
        }
        print("=== film\(f120 ? " 120" : "") phases (t = 0.2 / 0.4 / 0.6 / 0.8 vs real frames, gap 5 frames): \(k) pairs, \(W)x\(H), Motion AI \(MotionAI.version) ===")
        print("               Y-PSNR    edge PSNR   steady      p50 ms   p95 ms")
        print("blend (t)    " + sBlend.line)
        print("Motion AI    " + sMotion.line + String(format: "  %7.2f  %7.2f", percentile(ms, 50), percentile(ms, 95)))
    }
    m.end()
    print("model: \(MotionAI.modelStatus); pairs: " + outcomes.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", "))
    print("motion-ai: \(MotionAI.stats.summary)")
    exit(0)
}
guard let motion = MotionAI(width: W, height: H) else { print("Motion AI unavailable on this device"); exit(1) }
do { try MotionAI.loadModel() } catch { print("Motion AI model: \(error) (made frames will be dissolves)") }
try motion.start()
MotionAI.resetStats()
let apple = useApple ? AppleInterpolator(width: W, height: H) : nil
if useApple && apple == nil { print("Apple interpolator unavailable (it supports up to 1080p); running Motion AI only") }

var window: [CVPixelBuffer] = [first]
while window.count < 3, let f = nextFrame() { window.append(f) }
var sBlend = Score(), sMotion = Score(), sApple = Score()
var msMotion: [Double] = [], msApple: [Double] = []
var outcomes: [String: Int] = [:]
var i = 0
while window.count == 3 && i < count {
    let (a, t, b) = (window[0], window[1], window[2])
    let truth = luma(t), la = luma(a), lb = luma(b)
    let edge = edges(truth, W, H)
    let blend = zip(la, lb).map { 0.5 * ($0 + $1) }
    sBlend.add(blend, truth, edge)

    let t0 = CACurrentMediaTime()
    let made: CVPixelBuffer? = wait { (done: @escaping @Sendable (CVPixelBuffer?, Error?) -> Void) in
        motion.interpolate(prev: a, cur: b, completion: done)
    }
    msMotion.append((CACurrentMediaTime() - t0) * 1000)
    outcomes["\(motion.lastOutcome)", default: 0] += 1
    sMotion.add(made.map(luma) ?? blend, truth, edge)       // a skipped pair counts as the plain blend

    if let apple {
        let (ao, ms) = apple.midpoint(a, b, pts: Int64(i) * 66_666)
        if let ao { msApple.append(ms); sApple.add(luma(ao), truth, edge) }
    }
    window.removeFirst()
    if let f = nextFrame() { window.append(f) }
    i += 1
}
motion.end(); apple?.end()

print("=== \(URL(fileURLWithPath: path).lastPathComponent): \(i) skip-one midpoints, \(W)x\(H), Motion AI \(MotionAI.version) ===")
print("model: \(MotionAI.modelStatus)\(motion.unavailableReason.map { " (\($0))" } ?? ""); pairs: " + outcomes.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", "))
print("motion-ai: \(MotionAI.stats.summary)")
print("               Y-PSNR    edge PSNR   steady      p50 ms   p95 ms")
func row(_ name: String, _ s: Score, _ ms: [Double]) {
    let t = ms.isEmpty ? "      -        -" : String(format: "%7.2f  %7.2f", percentile(ms, 50), percentile(ms, 95))
    print(name.padding(toLength: 13, withPad: " ", startingAt: 0) + s.line + "  " + t)
}
row("50/50 blend", sBlend, [])
row("Motion AI", sMotion, msMotion)
if apple != nil { row("Apple", sApple, msApple) }
