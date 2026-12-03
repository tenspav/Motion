import Foundation

/// Motion AI's version (bench header, `MotionAI.version`). Stays `-beta` until the open-data model ships.
public enum MotionAIVersion {
    public static let current = "1.1.0-beta"
}

/// Motion AI log lines (model load, held pairs, the ANE contention guard). Nil (default): no logging.
public enum MotionAILog {
    nonisolated(unsafe) public static var handler: (@Sendable (String) -> Void)?
    static func log(_ s: String) { handler?(s) }
}

/// No-model safety: a model that cannot run would make every pair a dissolve for the whole session. Once the model is
/// known to be unusable, `MotionAI.unavailableReason` says why, so the caller can show native frames instead. While it
/// is still loading, pairs dissolve.
public enum MotionAIAvailability {
    /// Why the session cannot use Motion AI (nil: ready, or still loading).
    /// - failed: the load error, if the load failed.
    /// - loaded: the model is loaded; live: it carries the live contract; fits: it takes this stream size.
    public static func offReason(failed: String?, loaded: Bool, live: Bool, fits: Bool) -> String? {
        if let failed { return "model failed to load: \(failed)" }
        guard loaded else { return nil }
        if !live { return "model is not the \(MotionAIModel.contract) contract" }
        if !fits { return "frame size not supported by the model" }
        return nil
    }
}

/// The first of two racing sides wins (the ANE result vs its deadline): `claim` is true exactly once.
public final class FirstWins: @unchecked Sendable {
    private let lock = NSLock()
    private var taken = false
    public init() {}
    public func claim() -> Bool { lock.lock(); defer { lock.unlock() }; if taken { return false }; taken = true; return true }
}

/// Motion AI per-pair accounting: ANE time of the pairs it ran, and every pair it did not deliver and why. Such a pair
/// is shown as a dissolve of the two real frames (a cut: the real frame repeated).
public struct MotionAIStats: Equatable, Sendable {
    public enum Held: String, CaseIterable, Sendable {
        /// ANE answered after the deadline, or the prediction / warp failed: dissolve.
        case late, error
        /// The refiner still held by a previous late pair, the model still loading or unavailable, or a pair the AI
        /// path does not cover (frame size, 4x without its grids, phase split, profiling): dissolve.
        case busy, loading, unsupported
        /// A fade / exposure pair (the fade guard's plan) or one of the hysteresis pairs after it: dissolve.
        case fade
        /// A hard cut or an unreliable pair: the real frame repeated (a pair the AI never took also counts under the
        /// reason it was held).
        case cut
    }
    public private(set) var used = 0
    public private(set) var held: [Held: Int] = [:]
    public private(set) var aneMs: [Double] = []
    /// How long the stage waited for the AI frames after the motion field decided the pair (0 = already done), pairs
    /// that used them.
    public private(set) var waitMs: [Double] = []
    public static let window = 600
    /// The ANE contention guard's part of the summary (ANEContentionGuard.summarySuffix; empty when it never engaged).
    public var aneBusy = ""

    public init() {}
    public mutating func ran(aneMs ms: Double) {
        aneMs.append(ms)
        if aneMs.count > Self.window { aneMs.removeFirst(aneMs.count - Self.window) }
    }
    public mutating func waited(ms: Double) {
        waitMs.append(ms)
        if waitMs.count > Self.window { waitMs.removeFirst(waitMs.count - Self.window) }
    }
    public mutating func usedAI() { used += 1 }
    public mutating func hold(_ h: Held) { held[h, default: 0] += 1 }
    public var heldTotal: Int { held.values.reduce(0, +) }
    public var p50: Double? { Self.pct(aneMs, 50) }
    public var p95: Double? { Self.pct(aneMs, 95) }
    static func pct(_ v: [Double], _ p: Double) -> Double? {
        guard !v.isEmpty else { return nil }
        let s = v.sorted()
        return s[min(s.count - 1, max(0, Int((p / 100 * Double(s.count - 1)).rounded())))]
    }
    /// "ANE 1.1/2.9 ms, AI 1200, held 3 (late 2, busy 1)"
    public var summary: String {
        let ane = p50.map { String(format: "ANE %.1f/%.1f ms", $0, p95 ?? 0) } ?? "ANE -"
        let parts = Held.allCases.compactMap { f in held[f].map { "\(f.rawValue) \($0)" } }
        let wait = Self.pct(waitMs, 50).map { String(format: ", wait %.1f/%.1f ms", $0, Self.pct(waitMs, 95) ?? 0) } ?? ""
        return "\(ane)\(wait), AI \(used), held \(heldTotal)" + (parts.isEmpty ? "" : " (\(parts.joined(separator: ", ")))") + aneBusy
    }
}

/// ANE contention guard. macOS background work on the Neural Engine can stretch Motion AI's prediction from about
/// 1.5 ms to 5-6 ms for minutes; most pairs then miss their deadline and every one is a dissolve. While the ANE is
/// contended the caller shows native real frames only (`MotionAI.shouldShowNative()` true: do not submit the pair), so
/// there is no dissolve and no added latency. Every `probeEvery`-th native frame a probe prediction (off the frame
/// path, never shown) times the ANE; `recoverProbes` probes in a row under `probeOkMs` resume Motion AI. Pure state
/// machine; the refiner drives it.
public struct ANEContentionGuard: Equatable, Sendable {
    public struct Config: Equatable, Sendable {
        /// Pairs the AI was asked for (delivered, late or busy), newest last (~2 s at a 30 FPS source).
        public var window = 60
        /// No verdict before this many pairs in the window (a fresh session or just after recovery).
        public var minPairs = 30
        /// Late (and busy) share of the window above which the ANE counts as contended.
        public var enterLateShare = 0.25
        /// While contended: one probe every this many native frames (~0.5 s).
        public var probeEvery = 15
        /// A probe under this ANE time counts as healthy (healthy p50 ~1.4 ms, contended 5-6 ms).
        public var probeOkMs = 3.0
        /// Healthy probes in a row that resume Motion AI (doubled per quick re-entry, at most `maxRecoverProbes`).
        public var recoverProbes = 3
        public var maxRecoverProbes = 12
        /// Re-entering within this many pairs after a recovery is a flap: the next recovery needs more probes.
        public var flapPairs = 900
        public init() {}
    }
    public enum Mode: String, Equatable, Sendable { case healthy, contended }
    public enum Event: Equatable, Sendable {
        /// Entered contended: the window's late share, its ANE p50 (if any prediction ended in the window).
        case entered(lateShare: Double, aneMs: Double?)
        /// Recovered: the last probe's ANE time, the probes run while contended, the frames shown native.
        case recovered(probeMs: Double, probes: Int, nativeFrames: Int)
    }

    public let config: Config
    public private(set) var mode: Mode = .healthy
    /// Times contended was entered, frames shown native, probes run (this session).
    public private(set) var entries = 0, nativeFrames = 0, probes = 0
    /// The last probe's ANE time (nil: none yet in this contended spell).
    public private(set) var lastProbeMs: Double?
    private var outcomes: [Bool] = []          // true = late / busy
    private var lateCount = 0
    private var aneMs: [Double] = []
    private var ticks = 0, okStreak = 0, spellProbes = 0, spellNative = 0
    private var probePending = false
    private var pairsSinceRecover: Int?        // nil: never recovered
    private var flaps = 0

    public init(config: Config = Config()) { self.config = config }

    public var contended: Bool { mode == .contended }
    /// Healthy probes in a row needed to resume now.
    public var requiredProbes: Int { min(config.maxRecoverProbes, config.recoverProbes << min(flaps, 4)) }
    /// Late share of the current window (nil: fewer than `minPairs`).
    public var lateShare: Double? { outcomes.count >= config.minPairs ? Double(lateCount) / Double(outcomes.count) : nil }

    /// An AI pair's ANE prediction time (healthy or not; for the entry log).
    public mutating func ane(ms: Double) {
        aneMs.append(ms)
        if aneMs.count > config.window { aneMs.removeFirst(aneMs.count - config.window) }
    }

    /// A pair the AI was asked for: delivered (late false) or missed its deadline / found the ANE still busy (true).
    /// Ignored while contended (pairs still in flight at entry). Returns `.entered` when this pair tips the window.
    public mutating func pair(late: Bool) -> Event? {
        guard mode == .healthy else { return nil }
        outcomes.append(late); if late { lateCount += 1 }
        if outcomes.count > config.window { if outcomes.removeFirst() { lateCount -= 1 } }
        if let p = pairsSinceRecover { pairsSinceRecover = p + 1 }
        guard let share = lateShare, share > config.enterLateShare else { return nil }
        if let p = pairsSinceRecover, p <= config.flapPairs { flaps += 1 } else { flaps = 0 }
        mode = .contended; entries += 1
        ticks = 0; okStreak = 0; spellProbes = 0; spellNative = 0; probePending = false; lastProbeMs = nil
        return .entered(lateShare: share, aneMs: MotionAIStats.pct(aneMs, 50))
    }

    /// A source frame while contended (shown native). True: start a probe now (call `probe(ms:)` with its result).
    public mutating func tick() -> Bool {
        guard mode == .contended else { return false }
        nativeFrames += 1; spellNative += 1; ticks += 1
        guard !probePending, ticks >= config.probeEvery else { return false }
        ticks = 0; probePending = true
        return true
    }

    /// A probe's ANE time (nil: it could not run, e.g. a late pair still holds the refiner, or it failed).
    public mutating func probe(ms: Double?) -> Event? {
        guard mode == .contended, probePending else { return nil }
        probePending = false; ticks = 0              // the next probe `probeEvery` frames after this answer
        guard let ms else { return nil }
        probes += 1; spellProbes += 1; lastProbeMs = ms
        okStreak = ms < config.probeOkMs ? okStreak + 1 : 0
        guard okStreak >= requiredProbes else { return nil }
        mode = .healthy
        outcomes.removeAll(); lateCount = 0; aneMs.removeAll(); pairsSinceRecover = 0
        return .recovered(probeMs: ms, probes: spellProbes, nativeFrames: spellNative)
    }

    /// "ANE contended (late 74%, ANE 5.3 ms) -> native until it recovers" / "ANE recovered (probe 1.4 ms, ...)".
    public static func describe(_ e: Event) -> String {
        switch e {
        case let .entered(share, ms):
            return String(format: "ANE contended (late %.0f%%%@) -> native until it recovers", share * 100,
                          ms.map { String(format: ", ANE %.1f ms", $0) } ?? "")
        case let .recovered(ms, n, native):
            return String(format: "ANE recovered (probe %.1f ms, %d probes, %d frames native) -> Motion AI", ms, n, native)
        }
    }
    /// ", ANE busy 2x (native 430)" for the stats summary; empty when it never engaged.
    public var summarySuffix: String {
        entries == 0 ? "" : ", ANE busy \(entries)x (native \(nativeFrames)\(contended ? ", now" : ""))"
    }
}
