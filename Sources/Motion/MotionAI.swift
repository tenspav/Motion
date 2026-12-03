import Foundation
import CoreVideo
import Metal

/// Motion AI: real-time frame generation on Apple silicon. Feed two real frames, get the made frame between them.
///
/// Three stages per pair:
/// 1. GPU (Metal): the motion-field stage (`MotionFieldStage`): half-res guides, VideoToolbox motion estimation in
///    both directions, an anchored search, the midpoint splat / selection / grid fix, and the pair decisions (hard
///    cut, unreliable pair, fade guard, pop-up guard).
/// 2. Neural Engine (Core ML): the LayeredMix refiner reads a pack of the stage's candidates and picks, per 8 x 8 cell,
///    two motion modes and a per-subcell mixture.
/// 3. GPU (Metal): soft OBMC compose of every made frame along the stage's midpoint grid with the model's mixture.
///
/// Guards: a pair the AI does not deliver in time (late, busy, model loading, a fade) is a plain dissolve of the two
/// real frames; a hard cut or an unreliable pair repeats the first frame; while macOS keeps the Neural Engine busy,
/// `shouldShowNative()` asks the caller to show real frames only until probes see it free again.
///
/// One pair at a time. Frames are IOSurface-backed 420v (8-bit) or x420 (10-bit) buffers; the made frame comes back
/// in the same format. The model is reshaped to the session's frame size on first use (1024 px a side up to 3840 x
/// 2160, both multiples of 8; one size loaded at a time, process-wide).
@available(macOS 26.0, iOS 26.0, *)
public final class MotionAI: @unchecked Sendable {
    /// Frames made per real pair: one (t = 0.5, 30 -> 60 FPS), three (t = 0.25, 0.5, 0.75, 30 -> 120 FPS), or the
    /// film cadence (24 -> 60 FPS, also 23.976 -> 59.94): two shown frames per pair, t = 0.4 / 0.8 after an even
    /// source frame and t = 0.2 / 0.6 after an odd one (`interpolateFilm`), or film 120 (24 -> 120 FPS, also
    /// 23.976 -> 119.88): four shown frames per pair, t = 0.2, 0.4, 0.6, 0.8.
    public enum Rate: Sendable { case x2, x4, film, film120 }
    /// What the last completed pair produced.
    public enum Outcome: Sendable {
        /// Motion AI's own frame(s).
        case ai
        /// A plain dissolve of the two real frames (late, busy, loading, fade, or the model is unavailable).
        case dissolve
        /// The first real frame repeated (hard cut, or too many unreliable pixels).
        case repeated
    }

    public static var version: String { MotionAIVersion.current }

    public let width: Int, height: Int, rate: Rate
    private let stage: MotionFieldStage
    private let hook = MotionAIHook()

    /// Nil when there is no Metal device, the size is not a multiple of 4 or wider than 3840, or the 4x / film passes
    /// cannot be built.
    public init?(width: Int, height: Int, rate: Rate = .x2) {
        guard let s = MotionFieldStage(size: MotionFieldStage.Size(width, height), fourX: rate == .x4, film: rate == .film,
                                         film120: rate == .film120),
              rate != .film || s.film, rate != .film120 || s.film120 else { return nil }
        self.width = width; self.height = height; self.rate = rate
        MotionAIRefiner.want(width: width, height: height)
        stage = s
        stage.refiner = hook
    }

    /// Starts the session (motion estimation) and the background model load (Core ML, compiled on first use).
    public func start() throws {
        try stage.start()
        if let d = MTLCreateSystemDefaultDevice() { _ = MotionAIRefiner.shared(device: d) }
    }
    /// Ends the session. In-flight completions may still arrive.
    public func end() { stage.end() }

    /// Loads the model now (blocking, up to 2 minutes). Throws when there is no model or it cannot load.
    public static func loadModel() throws {
        guard let d = MTLCreateSystemDefaultDevice() else { throw MotionAIRefiner.Failure("no Metal device") }
        _ = try MotionAIRefiner.load(device: d)
    }
    /// "off" / "loading" / "ready" / "failed: ...".
    public static var modelStatus: String { MotionAIRefiner.status }

    /// Why this session cannot make AI frames (no model, a model without the `layered-mix-v1` outputs, or a frame
    /// size the model does not take); nil while ready or still loading. Known after the first pair. While set, every
    /// pair is a dissolve: show native frames instead.
    public var unavailableReason: String? {
        if let r = hook.unavailable { return r }
        let s = MotionAIRefiner.status
        return s.hasPrefix("failed") ? "model " + s : nil
    }

    /// Call once per real source frame, before submitting it: true = the Neural Engine is contended, show this frame
    /// as is and do not submit the pair. A probe runs every 15 such frames; Motion AI resumes on its own.
    public func shouldShowNative() -> Bool { MotionAIRefiner.nativeForANE() }
    /// True while the ANE contention guard holds Motion AI off.
    public static var aneContended: Bool { MotionAIRefiner.contended }

    /// Process-wide counters: pairs delivered, pairs held and why, ANE time p50 / p95.
    public static var stats: MotionAIStats { MotionAIRefiner.stats }
    public static func resetStats() { MotionAIRefiner.resetStats() }

    /// What the last completed pair produced.
    public var lastOutcome: Outcome {
        switch stage.lastOutcome {
        case .cut, .rejected: return .repeated
        case .made: return stage.lastRefined ? .ai : .dissolve
        }
    }

    /// The made frame at t = 0.5 between `prev` and `cur` (rate `.x2` or `.x4`). Asynchronous; one pair at a time: a
    /// call while a pair is in flight completes at once with a busy error (`MotionAI.isBusy`).
    public func interpolate(prev: CVPixelBuffer, cur: CVPixelBuffer, completion: @escaping @Sendable (CVPixelBuffer?, Error?) -> Void) {
        if rate == .film || rate == .film120 {
            filmSubmit(prev: prev, cur: cur, odd: false) { outs, err in completion(outs.map { $0[$0.count / 2] }, err) }
        } else if rate == .x4 {
            stage.interpolate4(prev: prev, cur: cur) { outs, err in completion(outs.map { $0[1] }, err) }
        } else {
            stage.interpolate(prev: prev, cur: cur, completion: completion)
        }
    }
    /// Rate `.x4`: the frames at t = 0.25, 0.5 and 0.75, in that order, from one pair's work.
    public func interpolate4(prev: CVPixelBuffer, cur: CVPixelBuffer, completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) {
        stage.interpolate4(prev: prev, cur: cur, completion: completion)
    }
    /// Rate `.film` (24 -> 60 FPS): the two frames to show after `prev`, in order. `odd` false when `prev` is an even
    /// source frame (0, 2, 4, ...: show `prev`, then t = 0.4 and 0.8), true when it is odd (do not show `prev`; show
    /// t = 0.2 and 0.6). Five output frames per two source frames, evenly spaced in time. At a cut or an unreliable
    /// pair both frames are `prev` repeated.
    ///
    /// Rate `.film120` (24 -> 120 FPS): show every source frame, then the four frames this returns (t = 0.2, 0.4, 0.6,
    /// 0.8, in order, one per 120 Hz refresh); `odd` is ignored.
    public func interpolateFilm(prev: CVPixelBuffer, cur: CVPixelBuffer, odd: Bool, completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) {
        filmSubmit(prev: prev, cur: cur, odd: odd) { outs, err in
            completion(outs.map { $0.count == 5 ? [$0[0], $0[1], $0[3], $0[4]] : [$0[0], $0[2]] }, err)
        }
    }
    private func filmSubmit(prev: CVPixelBuffer, cur: CVPixelBuffer, odd: Bool, completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) {
        let a: MotionFieldStage.Admission
        switch rate {
        case .film: a = stage.trySubmitFilm(prev: prev, cur: cur, odd: odd, completion: completion)
        case .film120: a = stage.trySubmitFilm120(prev: prev, cur: cur, completion: completion)
        default: return completion(nil, NSError(domain: "Motion", code: 4, userInfo: [NSLocalizedDescriptionKey: "film frames need rate .film or .film120"]))
        }
        if a == .busy { completion(nil, MotionFieldStage.busyError) }
    }
    /// The made frame at `phase` between `prev` (0) and `cur` (1): 0.5 at rate `.x2`; 0.25, 0.5 or 0.75 at `.x4`;
    /// 0.2, 0.4, 0.5, 0.6 or 0.8 at `.film` and `.film120`.
    /// Other phases complete with an error.
    public func frame(prev: CVPixelBuffer, cur: CVPixelBuffer, phase: Float, completion: @escaping @Sendable (CVPixelBuffer?, Error?) -> Void) {
        if rate == .film120, let k = [Float(0.2): 0, 0.4: 1, 0.5: 2, 0.6: 3, 0.8: 4][phase] {
            return filmSubmit(prev: prev, cur: cur, odd: false) { outs, err in completion(outs.map { $0[k] }, err) }
        }
        if rate == .film {
            let even: [Float: Int] = [0.4: 0, 0.5: 1, 0.8: 2], odd: [Float: Int] = [0.2: 0, 0.6: 2]
            if let k = even[phase] { return filmSubmit(prev: prev, cur: cur, odd: false) { outs, err in completion(outs.map { $0[k] }, err) } }
            if let k = odd[phase] { return filmSubmit(prev: prev, cur: cur, odd: true) { outs, err in completion(outs.map { $0[k] }, err) } }
        }
        let phases: [Float] = rate == .x4 ? [0.25, 0.5, 0.75] : rate == .film || rate == .film120 ? [] : [0.5]
        guard let k = phases.firstIndex(of: phase) else {
            return completion(nil, NSError(domain: "Motion", code: 4, userInfo: [NSLocalizedDescriptionKey: "phase \(phase) not made at this rate"]))
        }
        if rate == .x4 {
            stage.interpolate4(prev: prev, cur: cur) { outs, err in completion(outs.map { $0[k] }, err) }
        } else {
            stage.interpolate(prev: prev, cur: cur, completion: completion)
        }
    }

    /// True for the busy error (a pair still in flight).
    public static func isBusy(_ e: Error?) -> Bool { MotionFieldStage.isBusy(e) }
}
