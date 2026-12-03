import Foundation
import CoreML
import CoreVideo
import Metal
import QuartzCore

/// Motion AI, stage 2: the LayeredMix refiner on the Apple Neural Engine (Core ML), and the hand-off to stage 3.
///
/// - The pack (`motionPackCandidatesRaw`) reads the motion-field stage's fields (motion-estimation fields A -> B and
///   B -> A, anchored fields) right after the stage's first splat, in a command buffer of its own: per 8 x 8 cell the
///   pooled luma of both frames, 12 candidate vectors and their match evidence.
/// - The ANE runs the LayeredMix heads on it, with a warm-up prediction on separate zero tensors started when the
///   pack buffer is committed.
/// - Meanwhile the stage finishes its midpoint grid of every made frame (splat, select, grid fix, the static-HUD and
///   panel masks included); after each grid fix the cell lists and entries of that phase are prepared, still during
///   the ANE.
/// - After both: the LayeredMix select / field, then per made frame the soft OBMC compose (stage 3,
///   `LayeredMixAdapter.encodeWarp`): t = 0.5, or 0.25 / 0.5 / 0.75 at 4x.
/// - The stage still decides every pair (classify, fade guard, hard-cut repeat). A pair whose AI frames are late or
///   fail is a plain dissolve of A and B from a deferred buffer.
///
/// Zero-copy: every model tensor is an IOSurface (OneComponent16Half, W x C·H) seen by Metal as r16Float and by
/// Core ML as an MLMultiArray; outputs land in their own surfaces (output backings). One prediction per pair.
final class MotionAIRefiner: @unchecked Sendable {
    struct Failure: Error, CustomStringConvertible { let description: String; init(_ s: String) { description = s } }

    static func log(_ s: String) { MotionAILog.log(s) }

    // MARK: shared instance, loaded in the background

    private enum State { case idle, loading, ready(MotionAIRefiner), failed(String) }
    private static let stateLock = NSLock()
    nonisolated(unsafe) private static var state: State = .idle
    /// The raster (frame size / 8) the next load is for; nil = the model's own (1920 x 1080 for the bundled one).
    nonisolated(unsafe) private static var wanted: (w: Int, h: Int)?

    /// A session at `width` x `height` is about to run: the model is loaded for that size (the bundled model is pure
    /// convolution, so `MotionAIModel` reshapes its inputs; any size of at least 1024 x 1024 up to the stage's limit,
    /// both multiples of 8, plus the model's own). A loaded model of another size is dropped and reloaded.
    static func want(width: Int, height: Int) {
        guard width % 8 == 0, height % 8 == 0 else { return }
        stateLock.withLock {
            let w = (width / 8, height / 8)
            wanted = w
            if case .ready(let r) = state, r.RW != w.0 || r.RH != w.1 { state = .idle }
        }
    }

    /// The shared refiner when it is loaded for this device; the first call starts the load (nil until ready).
    static func shared(device: MTLDevice) -> MotionAIRefiner? {
        stateLock.lock(); defer { stateLock.unlock() }
        switch state {
        case .ready(let r): return r.device === device ? r : nil
        case .loading, .failed: return nil
        case .idle:
            state = .loading
            let raster = wanted
            DispatchQueue.global(qos: .userInitiated).async {
                let t0 = CACurrentMediaTime()
                do {
                    let r = try MotionAIRefiner(device: device, raster: raster)
                    stateLock.withLock { state = .ready(r) }
                    log(String(format: "motion-ai: %@ ready in %.0f ms (raster %dx%d, contract %@, live %@)", r.modelURL.lastPathComponent,
                               (CACurrentMediaTime() - t0) * 1000, r.RW, r.RH, LayeredMixAdapter.contract, r.live ? "yes" : "no"))
                } catch {
                    stateLock.withLock { state = .failed("\(error)") }
                    log("motion-ai: model unavailable: \(error)")
                }
            }
            return nil
        }
    }
    /// Synchronous load (benches, tests): the shared instance, loading it now if needed.
    static func load(device: MTLDevice) throws -> MotionAIRefiner {
        if let r = shared(device: device) { return r }
        let deadline = CACurrentMediaTime() + 120
        while CACurrentMediaTime() < deadline {
            let s = stateLock.withLock { state }
            switch s {
            case .ready(let r): return r
            case .failed(let e): throw Failure(e)
            default: usleep(20_000)
            }
        }
        throw Failure("model load timed out")
    }
    /// Why a session cannot use Motion AI at `width` x `height` (`r`: what `shared` returned): a failed load, a model
    /// without the live contract, or a frame size it does not take. nil: ready, or still loading (pairs dissolve).
    static func offReason(_ r: MotionAIRefiner?, width: Int, height: Int) -> String? {
        let failed: String? = { if case .failed(let e) = stateLock.withLock({ state }) { return e }; return nil }()
        return MotionAIAvailability.offReason(failed: failed, loaded: r != nil, live: r?.live ?? false,
                                              fits: r?.fits(width: width, height: height) ?? true)
    }
    /// "ready" / "loading" / "off" / "failed: ...".
    static var status: String {
        switch stateLock.withLock({ state }) {
        case .idle: return "off"; case .loading: return "loading"; case .ready: return "ready"; case .failed(let e): return "failed: \(e)"
        }
    }

    // MARK: accounting (one session streams at a time: process-wide)

    private static let statsLock = NSLock()
    nonisolated(unsafe) private static var statsV = MotionAIStats()
    nonisolated(unsafe) private static var logged = 0
    nonisolated(unsafe) private static var aneGuard = ANEContentionGuard()
    static var stats: MotionAIStats { statsLock.withLock { var s = statsV; s.aneBusy = aneGuard.summarySuffix; return s } }
    static func resetStats() { statsLock.withLock { statsV = MotionAIStats(); logged = 0; aneGuard = ANEContentionGuard() } }
    /// A pair the AI did not deliver (shown as a dissolve of the two real frames, a cut as the real frame repeated);
    /// late and error pairs are logged (the first 20, then every 100th).
    static func held(_ f: MotionAIStats.Held, pair: Int, _ detail: String = "") {
        let (n, ev): (Int?, ANEContentionGuard.Event?) = statsLock.withLock {
            statsV.hold(f)
            // ANE contention guard: a late pair (not a forced one) or a refiner still held by one.
            let ev = guardOn && ((f == .late && detail != "forced") || f == .busy) ? aneGuard.pair(late: true) : nil
            guard f == .late || f == .error else { return (nil, ev) }
            logged += 1
            return (logged <= 20 || logged % 100 == 0 ? logged : nil, ev)
        }
        if let n { log("motion-ai: pair \(pair) held, dissolve (\(f.rawValue)\(detail.isEmpty ? "" : ", " + detail)) [\(n) logged]; \(stats.summary)") }
        if let ev { contentionEvent(ev) }
    }
    private static func ran(aneMs: Double) { statsLock.withLock { statsV.ran(aneMs: aneMs); if guardOn { aneGuard.ane(ms: aneMs) } } }
    fileprivate static func waited(ms: Double) { statsLock.withLock { statsV.waited(ms: ms) } }
    private static func used() {
        let (s, ev): (MotionAIStats?, ANEContentionGuard.Event?) = statsLock.withLock {
            statsV.usedAI()
            return (statsV.used % 1800 == 0 ? statsV : nil, guardOn ? aneGuard.pair(late: false) : nil)
        }
        if let s { log("motion-ai: \(s.summary)") }
        if let ev { contentionEvent(ev) }
    }

    // MARK: ANE contention guard (ANEContentionGuard; process-wide like the stats)

    /// MFG_ANE_GUARD=0: off (every pair asked of the AI).
    static let guardOn = ProcessInfo.processInfo.environment["MFG_ANE_GUARD"] != "0"
    /// The ANE is contended: the caller shows native real frames (no pair submitted).
    static var contended: Bool { statsLock.withLock { aneGuard.contended } }
    /// The last probe's ANE time while contended.
    static var contentionProbeMs: Double? { statsLock.withLock { aneGuard.contended ? aneGuard.lastProbeMs : nil } }
    private static func contentionEvent(_ e: ANEContentionGuard.Event) {
        log("motion-ai: \(ANEContentionGuard.describe(e)); \(stats.summary)")
    }
    /// Once per source frame before a pair is submitted: true = the ANE is contended, show this frame native (do not
    /// submit it). Starts a probe when the guard asks for one.
    static func nativeForANE() -> Bool {
        guard guardOn else { return false }
        let (native, probe): (Bool, Bool) = statsLock.withLock { aneGuard.contended ? (true, aneGuard.tick()) : (false, false) }
        guard native else { return false }
        if probe {
            let r: MotionAIRefiner? = { if case .ready(let r) = stateLock.withLock({ state }) { return r }; return nil }()
            if let r { r.probe { ms in probed(ms) } } else { probed(nil) }
        }
        return true
    }
    private static func probed(_ ms: Double?) {
        let (ev, n): (ANEContentionGuard.Event?, Int) = statsLock.withLock { (aneGuard.probe(ms: ms), aneGuard.probes) }
        if let ev { contentionEvent(ev) }
        else if let ms, n <= 20 || n % 20 == 0 { log(String(format: "motion-ai: ANE probe %.1f ms (still contended) [%d]", ms, n)) }
        else if ms == nil { log("motion-ai: ANE probe skipped (refiner busy or prediction failed)") }
    }
    /// MFG_AI_ANE_DELAY = "MS@FROM-TO" (bench, simulated contention): MS added to every ANE prediction (pairs and
    /// probes) between FROM and TO seconds after the first one. Unset live.
    private static let simDelay: (ms: Double, from: Double, to: Double)? = {
        guard let v = ProcessInfo.processInfo.environment["MFG_AI_ANE_DELAY"] else { return nil }
        let p = v.split(whereSeparator: { "@-".contains($0) }).compactMap { Double($0) }
        return p.count == 3 ? (p[0], p[1], p[2]) : p.count == 1 ? (p[0], 0, .infinity) : nil
    }()
    nonisolated(unsafe) private static var simT0: CFTimeInterval?
    fileprivate static func simulateContention() {
        guard let d = simDelay else { return }
        let now = CACurrentMediaTime()
        let t0 = statsLock.withLock { if simT0 == nil { simT0 = now }; return simT0! }
        if now - t0 >= d.from, now - t0 < d.to { usleep(UInt32(d.ms * 1000)) }
    }

    /// Grace after the motion-field stage decided the pair (its selections and grid fixes retired), MFG_AI_BUDGET ms:
    /// AI frames not done by then give way to the dissolve. The AI still has its resolve and composes to do at that
    /// point (about 2 ms of GPU at 2x, 5 at 4x on an M2).
    /// Larger frames: the composes scale with the pixels, the grace with half of that (4K: x 2.5).
    static func budgetMs(phases: Int, cells: Int = 240 * 135) -> Double {
        if let b = Double(ProcessInfo.processInfo.environment["MFG_AI_BUDGET"] ?? "") { return b }
        let scale = 1 + 0.5 * max(0, Double(cells) / Double(240 * 135) - 1)
        return (phases >= 5 ? 16 : phases == 3 ? 12 : 6) * scale
    }

    // MARK: instance

    let device: MTLDevice
    let modelURL: URL
    private let model: MLModel
    private let queue: MTLCommandQueue
    private let cache: CVMetalTextureCache
    /// Packed raster (135 x 240 at 1080p: one texel per 8 x 8 luma block).
    let RW: Int, RH: Int
    private let inputs: [AITensor], outputs: [AITensor]
    private let inFeatures: MLFeatureProvider
    private let options: MLPredictionOptions
    /// ANE warm-up: the same model on zero tensors of its own (inputs and output backings), so it touches nothing a
    /// pair uses; one prediction when a pair's pack buffer is committed, ahead of the real one on the same queue.
    private let warmTensors: [AITensor]
    private let warmIn: MLFeatureProvider
    private let warmOptions: MLPredictionOptions
    private let aneQueue = DispatchQueue(label: "motion.ai.ane", qos: .userInteractive)
    private let psoPack: [Bool: MTLComputePipelineState]  // key: 10-bit
    /// MFG_AI_PACKTG = "WxH": the pack's threadgroup (profile); default 32x8.
    static let packTG: (Int, Int) = {
        let v = (ProcessInfo.processInfo.environment["MFG_AI_PACKTG"] ?? "").split(separator: "x").compactMap { Int($0) }
        return v.count == 2 ? (v[0], v[1]) : (32, 8)
    }()
    /// The LayeredMix adapter (nil: the model does not carry the `layered-mix-v1` outputs).
    let layeredMix: LayeredMixAdapter?
    /// The live chain runs: a `layered-mix-v1` model.
    var live: Bool { layeredMix != nil }
    /// Per made frame: a copy slot of the stage's final midpoint grid (rgba16Float RW x RH).
    private let mids: [MTLTexture]
    /// The stage's buffer signals `base + k + 1` once made frame k's midpoint grid is prepared (after its grid fix);
    /// that frame's compose waits for it on the GPU, so at 4x the t = 0.25 compose overlaps the stage's later
    /// phases. Set from the CPU when the stage gives a pair up before that.
    private let midEvent: MTLSharedEvent
    private var pairN: UInt64 = 0

    private let zeroGuide: MTLTexture
    private let busyLock = NSLock()
    private var busy = false

    /// Model inputs (name, channels); the raster is read from the model's `luma` input.
    static let inputSpec = [("luma", 16), ("vectors", 24), ("evidence", 28)]
    struct FieldGrid { var cellSize: SIMD2<UInt32>; var origin: SIMD2<Float>; var vectorScale: SIMD2<Float> }
    struct FieldLayout { var coarseA, coarseB, anchorA, anchorB: FieldGrid }

    /// Compiles the pack kernels only (tests: shader check without a model).
    static func compileKernels(device: MTLDevice) throws {
        for ten in [false, true] {
            let l = try device.makeLibrary(source: "#define AI_TEN_BIT \(ten ? 1 : 0)\n" + Self.packShaders, options: nil)
            guard let f = l.makeFunction(name: "motionPackCandidatesRaw") else { throw Failure("kernel motionPackCandidatesRaw") }
            _ = try device.makeComputePipelineState(function: f)
        }
    }

    private init(device: MTLDevice, raster: (w: Int, h: Int)?) throws {
        guard let src = MotionAIModel.url() else { throw Failure("\(MotionAIModel.name) not found (no model in Resources/, MFG_AI_MODEL unset)") }
        let url = try MotionAIModel.compiled(src, raster: raster)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        cfg.allowLowPrecisionAccumulationOnGPU = true
        self.device = device; modelURL = src
        model = try MLModel(contentsOf: url, configuration: cfg)
        guard let q = device.makeCommandQueue() else { throw Failure("command queue") }
        queue = q
        var c: CVMetalTextureCache?
        CVMetalTextureCacheCreate(nil, nil, device, nil, &c)
        guard let c else { throw Failure("texture cache") }
        cache = c
        let desc = model.modelDescription
        let ls = desc.inputDescriptionsByName["luma"]?.multiArrayConstraint?.shape.map(\.intValue) ?? []
        guard ls.count == 4 else { throw Failure("no [1, C, H, W] input `luma`") }
        RH = ls[2]; RW = ls[3]
        func tensor(_ n: String, _ ch: Int, _ d: MLFeatureDescription?) throws -> AITensor {
            guard let d, d.type == .multiArray, let mc = d.multiArrayConstraint, mc.dataType == .float16 else { throw Failure("\(n): not a Float16 multiarray") }
            let s = mc.shape.map(\.intValue)
            guard s.isEmpty || s == [1, ch, ls[2], ls[3]] else { throw Failure("\(n): shape \(s)") }
            return try AITensor(name: n, shape: [1, ch, ls[2], ls[3]], cache: c)
        }
        guard LayeredMixAdapter.matches(outputNames: desc.outputDescriptionsByName.keys) else {
            throw Failure("outputs \(desc.outputDescriptionsByName.keys.sorted()) are not the \(LayeredMixAdapter.contract) contract")
        }
        let oSpec = LayeredMixAdapter.outputSpec
        inputs = try Self.inputSpec.map { try tensor($0.0, $0.1, desc.inputDescriptionsByName[$0.0]) }
        outputs = try oSpec.map { try tensor($0.0, $0.1, desc.outputDescriptionsByName[$0.0]) }
        layeredMix = try LayeredMixAdapter(device: device, CW: ls[3], CH: ls[2])
        inFeatures = try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues: inputs.map { ($0.name, MLFeatureValue(multiArray: $0.array)) }))
        options = MLPredictionOptions()
        options.outputBackings = Dictionary(uniqueKeysWithValues: outputs.map { ($0.name, $0.array as Any) })
        let wi = try Self.inputSpec.map { try tensor($0.0, $0.1, desc.inputDescriptionsByName[$0.0]) }
        let wo = try oSpec.map { try tensor($0.0, $0.1, desc.outputDescriptionsByName[$0.0]) }
        for t in wi + wo {
            CVPixelBufferLockBaseAddress(t.pb, []); memset(CVPixelBufferGetBaseAddress(t.pb), 0, CVPixelBufferGetDataSize(t.pb)); CVPixelBufferUnlockBaseAddress(t.pb, [])
        }
        warmTensors = wi + wo
        warmIn = try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues: wi.map { ($0.name, MLFeatureValue(multiArray: $0.array)) }))
        warmOptions = MLPredictionOptions()
        warmOptions.outputBackings = Dictionary(uniqueKeysWithValues: wo.map { ($0.name, $0.array as Any) })

        func pso(_ tenBit: Bool) throws -> MTLComputePipelineState {
            let l = try device.makeLibrary(source: "#define AI_TEN_BIT \(tenBit ? 1 : 0)\n" + Self.packShaders, options: nil)
            guard let f = l.makeFunction(name: "motionPackCandidatesRaw") else { throw Failure("kernel motionPackCandidatesRaw") }
            return try device.makeComputePipelineState(function: f)
        }
        psoPack = [true: try pso(true), false: try pso(false)]
        func tex(_ f: MTLPixelFormat, _ w: Int, _ h: Int, _ storage: MTLStorageMode = .private) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]; d.storageMode = storage
            guard let t = device.makeTexture(descriptor: d) else { throw Failure("texture") }
            return t
        }
        let rw = RW, rh = RH
        mids = try (0..<5).map { _ in try tex(.rgba16Float, rw, rh) }
        zeroGuide = try tex(.rgba16Float, 1, 1, .shared)
        guard let ev = device.makeSharedEvent() else { throw Failure("event") }
        midEvent = ev
        var z = [UInt16](repeating: 0, count: 4)
        zeroGuide.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &z, bytesPerRow: 8)
        // The first predictions on the ANE carry its one-time setup: run them now, not on the first pair.
        for _ in 0..<3 { _ = try model.prediction(from: inFeatures, options: options) }
        _ = try model.prediction(from: warmIn, options: warmOptions)
    }

    /// The model's raster is frame / 8 (1920 x 1080 for a 240 x 135 model).
    func fits(width: Int, height: Int) -> Bool { width == RW * 8 && height == RH * 8 }

    /// One pair at a time: taken when a pair's pack is encoded, given back when its composes retired, it was given
    /// up, or a late prediction finally returned.
    func tryAcquire() -> Bool { busyLock.withLock { if busy { return false }; busy = true; return true } }
    func release() { busyLock.withLock { busy = false } }

    /// The pack (zero host guide) into the stage's encoder (after its first splat). The caller holds the refiner
    /// (tryAcquire). False: nothing encoded.
    @available(macOS 26.0, iOS 26.0, *)
    func encodePack(_ e: MTLComputeCommandEncoder, _ p: MotionRefineInputs) -> Bool {
        guard let pack = psoPack[p.tenBit] else { return false }
        var part: UInt32 = 0
        // Motion-estimation field: 16 x 16 guide blocks = 32 full-res px; anchors: 4 guide px = 8 full-res px;
        // guide px -> full res: x2.
        let g2 = Float(2)
        let vc = UInt32((Double(p.guide.width) / Double(p.va.width)).rounded()) * 2
        let vt = FieldGrid(cellSize: SIMD2(vc, vc), origin: .zero, vectorScale: SIMD2(g2, g2))
        let an = FieldGrid(cellSize: SIMD2(UInt32(p.grid * 2), UInt32(p.grid * 2)), origin: .zero, vectorScale: SIMD2(g2, g2))
        var layout = FieldLayout(coarseA: vt, coarseB: vt, anchorA: an, anchorB: an)
        e.setTexture(p.yA, index: 0); e.setTexture(p.yB, index: 1); e.setTexture(p.va, index: 2); e.setTexture(p.vb, index: 3)
        e.setTexture(p.fA, index: 4); e.setTexture(p.fB, index: 5)
        for (i, t) in inputs.enumerated() { e.setTexture(t.tex, index: 6 + i) }
        // Host guide: zero (the static HUD and the panel mask reach the compose through the stage's midpoint grid).
        e.setTexture(zeroGuide, index: 9)
        e.setBytes(&layout, length: MemoryLayout<FieldLayout>.stride, index: 0)
        e.setBytes(&part, length: 4, index: 1)
        let (tw, th) = Self.packTG
        e.setComputePipelineState(pack)
        e.dispatchThreadgroups(MTLSize(width: (RW + tw - 1) / tw, height: (RH + th - 1) / th, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        return true
    }

    /// The stage's midpoint grid of made frame k, in the stage's buffer after its grid fix: the cell lists and entries
    /// of phase t (own encoder), then the event value this frame's compose waits for.
    @available(macOS 26.0, iOS 26.0, *)
    func encodeMid(_ cmd: MTLCommandBuffer, phase k: Int, t: Float, mid: MTLTexture, lumaSize: SIMD2<Int>, run: PairRun?) -> Bool {
        guard let lm = layeredMix, k < mids.count, mid.width == mids[k].width, mid.height == mids[k].height, mid.pixelFormat == mids[k].pixelFormat else { return false }
        // The stage's own grid, read in place: the stage does not write it again before this pair retires (one pair at
        // a time); a late AI side may still read it while the next pair runs, but its frames are not used.
        guard let run, let ec = cmd.makeComputeCommandEncoder() else { return false }
        lm.encodePrep(ec, mid: mid, slot: k, phase: t, lumaSize: lumaSize)
        ec.endEncoding()
        cmd.encodeSignalEvent(midEvent, value: run.base + UInt64(k) + 1)
        // Last: the composes are encoded only once every grid of this pair is known (here or after the ANE, whichever
        // comes later), so they never bind a grid of another pair.
        run.setMid(k, mid)
        return true
    }

    /// One pair's AI run: its midpoint-grid event values, the result of the resolve + composes, and the stage's wait
    /// for it (first answer wins).
    final class PairRun: @unchecked Sendable {
        /// Event values: made frame k's midpoint grid is in at `base + k + 1`; `n` the last.
        let base, n: UInt64
        private let event: MTLSharedEvent
        private let lock = NSLock()
        private var result: Bool?
        private var waiter: (@Sendable (Bool) -> Bool)?
        private var waitStart: CFTimeInterval?
        private var midBad = false
        /// This pair's midpoint grids (the stage's textures), per made frame, and the compose encoding waiting for them.
        private var midTex: [MTLTexture?]
        private var go: (([MTLTexture]?) -> Void)?
        init(base: UInt64, frames: Int, event: MTLSharedEvent) {
            self.base = base; n = base + UInt64(frames); self.event = event; midTex = Array(repeating: nil, count: frames)
        }
        /// Runs `go` once the ANE is done and every grid is known (nil: the stage gave them up).
        private func fire() {
            let x: (([MTLTexture]?) -> Void, [MTLTexture]?)? = lock.withLock {
                guard let g = go, midBad || !midTex.contains(where: { $0 == nil }) else { return nil }
                go = nil; return (g, midBad ? nil : midTex.map { $0! })
            }
            if let x { x.0(x.1) }
        }
        /// Made frame k's midpoint grid (encoded and signalled in the stage's buffer).
        func setMid(_ k: Int, _ t: MTLTexture) { lock.withLock { if k < midTex.count { midTex[k] = t } }; fire() }
        /// The ANE is done: encode the composes now if the grids are known, else when the last one is.
        func whenMids(_ g: @escaping ([MTLTexture]?) -> Void) { lock.withLock { go = g }; fire() }
        /// The stage gave the pair up before its midpoint grids were in (or their preparation failed): release the
        /// waiting composes (their frames are not used).
        func abortMid() {
            lock.withLock { midBad = true }
            if event.signaledValue < n { event.signaledValue = n }
            fire()
        }
        /// The AI side finished (true: the AI frames are complete).
        func complete(_ ok: Bool) {
            let (w, t0, good): ((@Sendable (Bool) -> Bool)?, CFTimeInterval?, Bool) = lock.withLock {
                result = ok && !midBad; let x = waiter; waiter = nil; return (x, waitStart, result!)
            }
            let now = CACurrentMediaTime()
            if let w, w(good), good, let t0 { MotionAIRefiner.waited(ms: (now - t0) * 1000) }
        }
        /// The stage decided the pair: the AI answer now if it is in, else when it comes, at most `graceMs` later.
        func wait(graceMs: Double, pair: Int, deliver: @escaping @Sendable (Bool) -> Void) {
            let race = FirstWins()
            // Bench (MFG_AI_BUDGET < 0): every pair dissolves, whatever the AI side does.
            if graceMs < 0 { MotionAIRefiner.held(.late, pair: pair, "forced"); return deliver(false) }
            let once: @Sendable (Bool) -> Bool = { ok in guard race.claim() else { return false }; deliver(ok); return true }
            let r: Bool? = lock.withLock { if let r = result { return r }; waiter = once; waitStart = CACurrentMediaTime(); return nil }
            if let r { if r { MotionAIRefiner.waited(ms: 0) }; _ = once(r); return }
            DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + graceMs / 1000) {
                if race.claim() { MotionAIRefiner.held(.late, pair: pair, String(format: "AI not done %.1f ms after the motion field decided", graceMs)); deliver(false) }
            }
        }
    }

    /// Starts the AI side: the warm-up prediction now (the pack buffer `cmd` is about to be committed), the real one
    /// when `cmd` retired, then the resolve and, once the stage's buffer signalled its midpoint grids (`encodeMid`,
    /// a GPU-side wait), the composes into the AI frames. Releases the refiner when the AI side is over, whatever the
    /// stage does meanwhile.
    @available(macOS 26.0, iOS 26.0, *)
    func start(after cmd: MTLCommandBuffer, _ pl: MotionRefineInputs, pair: Int) -> PairRun {
        let frames = min(pl.yOs.count, mids.count)
        let run = PairRun(base: pairN, frames: frames, event: midEvent)   // one pair at a time (held): no race
        pairN = run.n
        func fail(_ detail: String) { release(); Self.held(.error, pair: pair, detail); run.complete(false) }
        // The resolve and the composes in one buffer, encoded once the ANE is done and this pair's grids are known:
        // the resolve first (it needs only the ANE outputs), then each compose waits on the GPU for its grid's event.
        func composes(_ m: [MTLTexture]?) {
            guard let m else { release(); return run.complete(false) }
            guard let lm = layeredMix, let c = queue.makeCommandBuffer(), let e = c.makeComputeCommandEncoder() else { return fail("command buffer") }
            lm.encodeResolve(e, vectors: inputs[1].tex, evidence: inputs[2].tex, outputs: outputs.map(\.tex))
            e.endEncoding()
            for k in 0..<frames {
                c.encodeWaitForEvent(midEvent, value: run.base + UInt64(k) + 1)
                guard let w = c.makeComputeCommandEncoder() else { return fail("encoder") }
                lm.encodeWarp(w, yA: pl.yA, yB: pl.yB, cA: pl.cA, cB: pl.cB, yO: pl.yOs[k], cO: pl.cOs[k], phase: pl.phases[k],
                              tenBit: pl.tenBit, mid: m[k], slot: k)
                w.endEncoding()
            }
            c.addCompletedHandler { [self] cb in
                _ = pl
                if MotionFieldStage.aiTrace { MotionFieldStage.aiMark(pair, "warp.gpuS", cb.gpuStartTime); MotionFieldStage.aiMark(pair, "warp.gpuE", cb.gpuEndTime) }
                release()
                if let err = cb.error { Self.held(.error, pair: pair, "compose: \(err)"); return run.complete(false) }
                run.complete(true)
            }
            c.commit()
        }
        nonisolated(unsafe) let wIn = warmIn, wOpt = warmOptions
        aneQueue.async { [self] in _ = try? model.prediction(from: wIn, options: wOpt) }
        cmd.addCompletedHandler { [self] cb in
            if let err = cb.error { return fail("pack: \(err)") }
            aneQueue.async { [self] in
                let t0 = CACurrentMediaTime()
                MotionFieldStage.aiMark(pair, "ane.s", t0)
                do { _ = try model.prediction(from: inFeatures, options: options) } catch { return fail("prediction: \(error)") }
                Self.simulateContention()
                MotionFieldStage.aiMark(pair, "ane.e")
                Self.ran(aneMs: (CACurrentMediaTime() - t0) * 1000)
                run.whenMids(composes)
            }
        }
        return run
    }
    /// A pair delivered with the AI frames.
    static func delivered() { used() }

    /// ANE contention probe (never shown, off the frame path): on the ANE queue, the warm-up prediction then a timed
    /// one, both on the warm-up tensors (the same model and shapes as a pair, nothing a pair uses). Skipped (nil) while
    /// a late pair still holds the refiner.
    func probe(_ done: @escaping @Sendable (Double?) -> Void) {
        guard tryAcquire() else { return done(nil) }
        nonisolated(unsafe) let wIn = warmIn, wOpt = warmOptions
        aneQueue.async { [self] in
            _ = try? model.prediction(from: wIn, options: wOpt)
            let t0 = CACurrentMediaTime()
            let ok = (try? model.prediction(from: wIn, options: wOpt)) != nil
            Self.simulateContention()
            let ms = (CACurrentMediaTime() - t0) * 1000
            release()
            done(ok ? ms : nil)
        }
    }

    /// The candidate pack: per 8 x 8 cell of the frame (raster = frame / 8), into the model's three input tensors
    /// (r16Float views, W x C·H). AI_TEN_BIT 1 reads 10-bit x420 words (r16Unorm), 0 the 8-bit 420v planes (r8Unorm).
    ///
    /// - luma (16): the 8 pooled 2 x 4 bins of the cell in A (0-7) and in B (8-15).
    /// - vectors (24): 12 candidates (x, y) / 512 in full-res px: A -> B then B -> A, each the motion-estimation field
    ///   at the cell and its left / right / up / down neighbours, then the anchored field.
    /// - evidence (28): per candidate the |A - B| luma match along it (0-11) and its validity (12-23); the mean
    ///   |A - B| of the pooled bins (24); the host guide's three channels (25-27, zero).
    static let packShaders = """
    #include <metal_stdlib>
    using namespace metal;

    constexpr sampler motionLinear(coord::normalized, address::clamp_to_edge, filter::linear);
    constant float decodedLumaScale = AI_TEN_BIT ? 65535.0f / (64.0f * 1023.0f) : 1.0f;
    constant int2 neighbors[5] = {int2(0, 0), int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};

    struct MotionFieldGrid {
        uint2 cellSize;
        float2 origin;
        float2 vectorScale;
    };

    struct MotionFieldLayout {
        MotionFieldGrid coarseA;
        MotionFieldGrid coarseB;
        MotionFieldGrid anchorA;
        MotionFieldGrid anchorB;
    };

    float2 sampleUV(float2 p, float2 imageSize) {
        return (p + 0.5f) / imageSize;
    }

    void putPlane(texture2d<half, access::write> surface, uint2 p, uint c, uint planeHeight,
                  float value) {
        surface.write(half4(half(value)), uint2(p.x, p.y + c * planeHeight));
    }

    float pooledLuma(texture2d<float, access::sample> image, float2 start, float2 size) {
        // Each bilinear tap averages a 2x2 region of the 2x4 bin.
        float upper = image.sample(motionLinear, sampleUV(start + float2(0.5f, 0.5f), size)).r;
        float lower = image.sample(motionLinear, sampleUV(start + float2(0.5f, 2.5f), size)).r;
        return (upper + lower) * (0.5f * decodedLumaScale);
    }

    // A field value at p: the motion-estimation field (rg16Float, valid 1) or the anchored field (rgba16Float, valid
    // where finite), in full-res px; invalid beyond 512 px.
    float3 readRaw(texture2d<float, access::read> field, float2 p, constant MotionFieldGrid& grid,
                   int2 neighbor, bool anchor) {
        int2 xy = int2(floor((p - grid.origin + 0.5f) / float2(grid.cellSize))) + neighbor;
        if (any(xy < 0) || xy.x >= int(field.get_width()) || xy.y >= int(field.get_height())) {
            return float3(0.0f);
        }
        float2 v = field.read(uint2(xy)).xy;
        float z = anchor ? (all(isfinite(v)) ? 1.0f : 0.0f) : 1.0f;
        float2 displacement = v * grid.vectorScale;
        if (!all(isfinite(displacement)) || !isfinite(z) || z <= 0.0f ||
            any(abs(displacement) > 512.0f)) {
            return float3(0.0f);
        }
        return float3(displacement, 1.0f);
    }

    kernel void motionPackCandidatesRaw(
        texture2d<float, access::sample> a [[texture(0)]],
        texture2d<float, access::sample> b [[texture(1)]],
        texture2d<float, access::read> flowA [[texture(2)]],
        texture2d<float, access::read> flowB [[texture(3)]],
        texture2d<float, access::read> anchorA [[texture(4)]],
        texture2d<float, access::read> anchorB [[texture(5)]],
        texture2d<half, access::write> luma [[texture(6)]],
        texture2d<half, access::write> vectors [[texture(7)]],
        texture2d<half, access::write> evidence [[texture(8)]],
        texture2d<float, access::sample> protectionGuides [[texture(9)]],
        constant MotionFieldLayout& layout [[buffer(0)]],
        constant uint& part [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]) {
        uint2 packedSize = uint2(a.get_width(), a.get_height()) / 8;
        if (any(gid >= packedSize)) return;
        float2 size = 8.0f * float2(packedSize);
        float2 p = 8.0f * float2(gid);
        float2 midpoint = p + 3.5f;
        float difference = 0.0f;

        // part 0: everything; 1: all but the two anchor candidates (no anchor read); 2: the anchor candidates only.
        if (part != 2) {
        for (uint row = 0; row < 2; ++row) {
            for (uint col = 0; col < 4; ++col) {
                uint c = row * 4 + col;
                float2 start = p + float2(2 * col, 4 * row);
                float ya = pooledLuma(a, start, size);
                float yb = pooledLuma(b, start, size);
                putPlane(luma, gid, c, packedSize.y, ya);
                putPlane(luma, gid, c + 8, packedSize.y, yb);
                difference += abs(ya - yb) / 8.0f;
            }
        }
        putPlane(evidence, gid, 24, packedSize.y, difference);
        float3 guides = saturate(protectionGuides.sample(motionLinear, sampleUV(midpoint, size)).rgb);
        putPlane(evidence, gid, 25, packedSize.y, guides.r);
        putPlane(evidence, gid, 26, packedSize.y, guides.g);
        putPlane(evidence, gid, 27, packedSize.y, guides.b);
        }

        for (uint c = 0; c < 12; ++c) {
            bool forward = c < 6;
            uint i = c % 6;
            if ((part == 1 && i == 5) || (part == 2 && i != 5)) continue;
            float3 field;
            if (i == 5) {
                field = forward ? readRaw(anchorA, midpoint, layout.anchorA, int2(0), true)
                                : readRaw(anchorB, midpoint, layout.anchorB, int2(0), true);
            } else {
                field = forward ? readRaw(flowA, midpoint, layout.coarseA, neighbors[i], false)
                                : readRaw(flowB, midpoint, layout.coarseB, neighbors[i], false);
            }
            float2 halfForward = (forward ? 0.5f : -0.5f) * field.xy;
            float2 pa = midpoint - halfForward;
            float2 pb = midpoint + halfForward;
            bool valid = field.z > 0.0f && all(pa >= 0.0f) && all(pb >= 0.0f) &&
                         all(pa <= size - 1.0f) && all(pb <= size - 1.0f);
            float cost = 1.0f;
            if (valid) {
                float y0 = a.sample(motionLinear, sampleUV(pa, size)).r;
                float y1 = b.sample(motionLinear, sampleUV(pb, size)).r;
                cost = abs(y0 - y1) * decodedLumaScale;
            }
            float2 flow = valid ? field.xy / 512.0f : float2(0.0f);
            putPlane(vectors, gid, 2 * c, packedSize.y, flow.x);
            putPlane(vectors, gid, 2 * c + 1, packedSize.y, flow.y);
            putPlane(evidence, gid, c, packedSize.y, cost);
            putPlane(evidence, gid, 12 + c, packedSize.y, float(valid));
        }
    }
    """
}

/// One model tensor on an IOSurface: Core ML view (MLMultiArray, Float16) and Metal view (r16Float, W x C·H).
final class AITensor {
    let name: String, C: Int, H: Int, W: Int
    let pb: CVPixelBuffer
    let array: MLMultiArray
    let tex: MTLTexture
    private let keep: CVMetalTexture
    init(name: String, shape: [Int], cache: CVMetalTextureCache) throws {
        self.name = name
        W = shape[shape.count - 1]; H = shape[shape.count - 2]; C = shape.dropLast(2).reduce(1, *)
        var p: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferMetalCompatibilityKey as String: true, kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        guard CVPixelBufferCreate(nil, W, C * H, kCVPixelFormatType_OneComponent16Half, attrs as CFDictionary, &p) == kCVReturnSuccess,
              let p, CVPixelBufferGetIOSurface(p) != nil else { throw MotionAIRefiner.Failure("\(name): IOSurface allocation") }
        pb = p
        let a = MLMultiArray(pixelBuffer: p, shape: shape.map { NSNumber(value: $0) })
        guard a.dataType == .float16, a.shape.map(\.intValue) == shape, a.pixelBuffer.map({ $0 === p }) ?? false
        else { throw MotionAIRefiner.Failure("\(name): MLMultiArray over the IOSurface refused") }
        array = a
        var t: CVMetalTexture?
        guard CVMetalTextureCacheCreateTextureFromImage(nil, cache, p, nil, .r16Float, W, C * H, 0, &t) == kCVReturnSuccess,
              let t, let mt = CVMetalTextureGetTexture(t) else { throw MotionAIRefiner.Failure("\(name): Metal view") }
        keep = t; tex = mt
    }
}

/// The stage's refiner hook for Motion AI: takes every pair it can cover while the model is loaded; every other pair
/// is counted (MotionAIRefiner.stats). `exclusive`: the stage shows no warp of its own (dissolve / repeat).
@available(macOS 26.0, iOS 26.0, *)
final class MotionAIHook: MotionPairRefiner, @unchecked Sendable {
    private let lock = NSLock()
    private var held: MotionAIRefiner?
    private var inputs: MotionRefineInputs?
    private var run: MotionAIRefiner.PairRun?
    private var phases = 1

    var exclusive: Bool { true }
    func fadeHeld(pair: Int) { MotionAIRefiner.held(.fade, pair: pair) }
    /// Set once the model is known to be unusable for this stream (MotionAIRefiner.offReason).
    var unavailable: String? { lock.withLock { offReason } }
    private var offReason: String?

    func begin(pair: Int, device: MTLDevice, width: Int, height: Int, phases n: Int, eligible: Bool) -> Bool {
        let shared = MotionAIRefiner.shared(device: device)      // the first pair starts the load
        if let why = MotionAIRefiner.offReason(shared, width: width, height: height) {
            lock.withLock { if offReason == nil { offReason = why } }
            MotionAIRefiner.held(.unsupported, pair: pair)
            return false
        }
        guard eligible else { MotionAIRefiner.held(.unsupported, pair: pair); return false }
        guard let r = shared else { MotionAIRefiner.held(.loading, pair: pair); return false }
        guard r.live, r.fits(width: width, height: height), n == 1 || n == 3 || n == 5 else { MotionAIRefiner.held(.unsupported, pair: pair); return false }
        guard r.tryAcquire() else { MotionAIRefiner.held(.busy, pair: pair); return false }
        lock.withLock { held = r; inputs = nil; run = nil; phases = n }
        return true
    }
    func encode(_ cmd: MTLCommandBuffer, _ i: MotionRefineInputs) -> Bool {
        guard let r = lock.withLock({ held }) else { return false }
        guard i.yOs.count == i.phases.count, i.cOs.count == i.phases.count, let e = cmd.makeComputeCommandEncoder() else {
            lock.withLock { held = nil }; r.release(); return false
        }
        let ok = r.encodePack(e, i)
        e.endEncoding()
        guard ok else { lock.withLock { held = nil }; r.release(); return false }
        lock.withLock { inputs = i }
        return true
    }
    func attach(_ cmd: MTLCommandBuffer, pair: Int) {
        lock.withLock {
            guard let r = held, let i = inputs else { return }
            run = r.start(after: cmd, i, pair: pair)
        }
    }
    func encodeMid(_ cmd: MTLCommandBuffer, phase k: Int, mid: MTLTexture, last: Bool) {
        let (r, i, pr) = lock.withLock { (held, inputs, run) }
        guard let r, let i, let pr, k < i.phases.count else { return }
        if !r.encodeMid(cmd, phase: k, t: i.phases[k], mid: mid, lumaSize: SIMD2(i.yOs[k].width, i.yOs[k].height), run: pr) {
            MotionAIRefiner.held(.error, pair: -1, "midpoint grid preparation")
            pr.abortMid()
        }
    }
    func cancel(made: Bool) {
        let (r, pr): (MotionAIRefiner?, MotionAIRefiner.PairRun?) = lock.withLock { let x = (held, run); held = nil; inputs = nil; run = nil; return x }
        guard let r else { return }
        // A started AI side releases the refiner itself when it ends (its midpoint input is given up here, if the
        // stage never encoded it).
        if let pr { pr.abortMid() } else { r.release() }
        if made { MotionAIRefiner.held(.error, pair: -1, "stage pair failed") }
    }
    func repeated(pair: Int) {
        // A cut / rejected pair (the AI's run, if it had taken it, was cancelled just before): the real frame repeats.
        MotionAIRefiner.held(.cut, pair: pair)
    }
    func refine(pair: Int, deliver: @escaping @Sendable (Bool) -> Void) {
        let (r, pr, n): (MotionAIRefiner?, MotionAIRefiner.PairRun?, Int) = lock.withLock { let x = (held, run, phases); held = nil; inputs = nil; run = nil; return x }
        guard let pr else { r?.release(); return deliver(false) }
        pr.wait(graceMs: MotionAIRefiner.budgetMs(phases: n, cells: r.map { $0.RW * $0.RH } ?? 240 * 135), pair: pair) { ok in
            if ok { MotionAIRefiner.delivered() }
            deliver(ok)
        }
    }
}
