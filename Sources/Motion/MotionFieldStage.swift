import Foundation
import CoreVideo
import VideoToolbox
import Metal
import QuartzCore

/// Motion AI, stage 1: the motion-field stage on the GPU. Builds the pair's fields, the per-cell midpoint grid every
/// made frame is warped along, and the pair decisions (hard cut, unreliable pair, fade guard, pop-up guard). With the
/// LayeredMix refiner attached (`MotionAI`), stages 2 and 3 (Neural Engine refiner, soft OBMC compose) make the frame;
/// a pair they do not deliver is a plain dissolve of A and B. The stage's own compose path (no refiner) is kept for
/// tests and measurements:
///   half-res 8-bit luma guides (Metal) -> VTMotionEstimationSession 16×16 multi-pass, both directions (concurrent)
///   -> per-pixel candidate selection at guide resolution (19 candidates: 3×3 blocks of each field + zero, 5-tap SAD
///      on the guides, zero-vector bias = static HUD stays put) -> full-res warp of the decoded YCbCr planes
///      (10-bit x420 kept, no RGB round trip): both endpoints blended where they agree, one side only where they don't
///      (occlusion: no double images). A hard scene cut, or a pair with too many unreliable pixels, gives a
///      clean copy of the first frame (no ghost blend).
/// Vector convention (measured 2026-11-23, synthetic pan): motion(of: B, comparedTo: A) = v in guide pixels with
/// B(p) ≈ A(p + v); a static HUD box reads 0.
@available(macOS 26.0, iOS 26.0, *)
final class MotionFieldStage: @unchecked Sendable {
    /// Frame size in pixels (this file is self-contained: no dependency outside Apple's frameworks).
    public struct Size: Equatable, Sendable, CustomStringConvertible {
        public var width: Int, height: Int
        public init(_ width: Int, _ height: Int) { self.width = width; self.height = height }
        public var description: String { "\(width)x\(height)" }
    }

    /// Stage revision (bench header).
    public static let engineVersion = MotionAIVersion.current
    let size: Size
    let guide: Size
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let psoSelectPop: MTLComputePipelineState?
    private let psoGuide, psoNeg, psoSelect, psoAnchor, psoAnchorProp, psoSplat, psoUpsample, psoSmooth, psoRefine, psoWarpY, psoWarpC, psoEma, psoUpwarp, psoGridFix, psoGSeed, psoGFinal, psoUpwarpNG, psoGArgs: MTLComputePipelineState
    /// The anchored search and the subtitle seeds split around the motion search (MFG_PRE); 4x splat of all
    /// three phases in one traversal (MFG_SPLAT3).
    private let psoAnchorPre, psoAnchorPost, psoGSeedPre, psoGSeedPost: MTLComputePipelineState
    private let psoSplat3: MTLComputePipelineState?
    /// Fade guard: B's guide brightness-normalized to A (per zone), and the cross-fade / per-zone blend of the made frame.
    private let psoLNorm, psoFadeMix: MTLComputePipelineState
    /// Fade guard scratch: a copy of the warped planes (per-zone blend reads them back), made on first use per format.
    private var fadeScratch: (y: MTLTexture, c: MTLTexture)?
    /// MFG_PRE scratch: per field cell and side, the zero and temporal-seed scores (2 float4); per band guide px, the
    /// subtitle seed pre-test (1 = strokes here). hudAny: per static-HUD buffer, "a cell is masked" (MFG_HUDSKIP).
    private let aPre: [MTLBuffer], gFlag: MTLBuffer, hudAny: MTLBuffer
    /// 4x phase split (MFG_PHASE): per phase, its own midpoint grid and grid-fix scratch.
    private var gridMid4: [MTLTexture] = [], gridFix4: [MTLTexture] = []
    /// 4x with the refiner (Motion AI): the t = 0.25 / 0.75 phases' own P3_HUDPX scratch, so the three stage warps can
    /// run after all three selections (the deferred warp buffer).
    private var gridAlt4: [MTLTexture] = []
    private var cache: CVMetalTextureCache?
    /// Owner queue. Replaced by `recoverSearch` when a search never answered.
    private var session: VTMotionEstimationSession
    private var guidePool: CVPixelBufferPool?
    private var outPool: CVPixelBufferPool?
    private var outFormat: OSType = 0
    private let midTex: MTLTexture
    /// Vector field after the 3×3 median clean-up (what the warp reads).
    private let smoothTex: MTLTexture
    /// Dense anchored fields A -> B, B -> A (+ propagation scratch) and their midpoint splat buffers.
    private let fTmp: MTLTexture, fTmpB: MTLTexture, gridMid: MTLTexture, gridFix: MTLTexture
    /// Subtitle guard (P3_GLYPH), per guide px (its 2×2 luma px): seed bits and the final glyph mask (bits 0-3: glyph
    /// in A, 4-7: glyph in B), and per 8×4 guide px bin of the band: any seed (horizontal grouping).
    private let gSeed: MTLTexture, gMask: MTLTexture, gBins: MTLBuffer, gAny: MTLBuffer, gArgs: MTLBuffer, gAnyCache: MTLBuffer
    /// Guide rows of the subtitle band [top, bottom).
    private let band: SIMD2<Int32>
    /// P3_HUDPX: per midpoint cell, the moving vector a static-HUD cell gave up (flag in .w).
    private let gridAlt: MTLTexture
    /// Two sets of anchored fields, alternating per pair: the previous pair's set seeds this pair's search.
    private let fAs: [MTLTexture], fBs: [MTLTexture]
    private var par = 0, hasPrev = false
    private var fA: MTLTexture { fAs[par] }
    private var fB: MTLTexture { fBs[par] }
    private let gridSize: Size
    private let splatA: MTLBuffer, splatB: MTLBuffer
    /// One made frame of a pair: its time t and the kernels / splat buffers specialised for it. The 60 FPS path is
    /// the single t = 0.5 pass; the 4x mode (30 -> 120 FPS) adds t = 0.25 and 0.75 passes, which share the pair's
    /// work (guides, motion search, anchored fields, subtitle mask, static-HUD evidence) and redo splat, select,
    /// grid fix and the fused warp only.
    private struct TPass { let t: Float; let splat, select, gridFix, upwarp, upwarpNG: MTLComputePipelineState; let spA, spB: MTLBuffer
        /// Pop-up guard: the selection with the guard compiled in, used only on pairs over the pan-share gate.
        var selectPop: MTLComputePipelineState? = nil }
    private var pass1: [TPass] = [], pass4: [TPass]?
    /// Film mode (24 -> 60 FPS): two pass lists, even gaps t = 0.4 / 0.5 / 0.8, odd gaps t = 0.2 / 0.5 / 0.6. The t = 0.5
    /// pass keeps the pair work (cut, rejection, HUD state); its frame is not shown by a 24 -> 60 caller.
    private var passFilm: [[TPass]]?
    /// Film 120 (24 -> 120 FPS): t = 0.2, 0.4, 0.5, 0.6, 0.8 per pair (0.5 does the pair work and is not shown).
    private var passFilm120: [TPass]?
    /// True when the 4x passes were built (init with fourX) and the configuration runs the fused path.
    public var fourX: Bool { pass4 != nil }
    /// True when the film passes were built (init with film).
    public var film: Bool { passFilm != nil }
    /// True when the 24 -> 120 FPS passes were built (init with film120).
    public var film120: Bool { passFilm120 != nil }
    /// Static HUD state per selection cell (float2: evidence level, mask on), two buffers alternating per pair.
    private let hudS: [MTLBuffer]
    /// Long-term means per guide px (float2): the guide, and its gradient magnitude. A static edge keeps its gradient
    /// in the mean of the guide; moving texture averages out of it but not out of the mean gradient.
    private let emaBuf: MTLBuffer
    private var hudPar = 0, hudClear = true, hudPairs = 0
    private let badCount: MTLBuffer
    private var last: (pb: CVPixelBuffer, guide: CVPixelBuffer)?
    private(set) var started = false
    /// The last completed pair was a hard scene cut: its made frame is a clean copy of A (no ghost blend).
    public private(set) var lastPairWasCut = false
    /// Fade guard: the last completed pair was a global fade / exposure change, its made frame a clean cross-fade.
    public private(set) var lastPairFaded = false
    private var pairs = 0
    /// Pixels (fraction) above the photometric threshold that make a pair be skipped.
    static let rejectFraction: Float = 0.30

    /// Bench-only phase timing (guide ms, motion ms).
    nonisolated(unsafe) static var trace = false
    nonisolated(unsafe) static var phase: [(Double, Double)] = []
    nonisolated(unsafe) static var gpu: [Double] = []
    nonisolated(unsafe) static var profile = ProcessInfo.processInfo.environment["MFG_PROFILE"] == "1"
    nonisolated(unsafe) static var stageMs: [String: [Double]] = [:]
    /// Bench only (MFG_FIELDDUMP=DIR, with `trace`): per pair, the guides, the raw VideoToolbox fields, the anchored
    /// fields and the midpoint grid of each made frame to DIR. Format: docs/MOTION_FIELDDUMP.md. Never used live.
    nonisolated(unsafe) static var fieldDump = ProcessInfo.processInfo.environment["MFG_FIELDDUMP"].flatMap { $0.isEmpty ? nil : $0 }
    /// Bench-only: 1 = occlusion side map, 2 = chosen x vector, in the luma output.
    nonisolated(unsafe) static var debugView: Int32 = 0
    /// Motion block size on the half-res guide: 16×16 (32×32 full-res) or 4×4 (8×8 full-res). VideoToolbox offers
    /// no 8×8. Env MFG_BLOCK=4 / 16 overrides (bench A/B).
    nonisolated(unsafe) static var smallBlocks = ProcessInfo.processInfo.environment["MFG_BLOCK"].map { $0 == "4" } ?? false
    /// 3×3 vector median on the selected field before the warp (MFG_SMOOTH=0 turns it off for A/B).
    /// Candidate block radius (1 = 3×3 blocks, 2 = 5×5) and match window (0 = 5-tap cross, 1 = 3×3 at 2 px,
    /// 2 = 5×5 at 2 px: default, measured best on real gameplay footage).
    nonisolated(unsafe) static var candRadius = Int32(ProcessInfo.processInfo.environment["MFG_NB"] ?? (splat ? "0" : "1")) ?? 1
    /// Smoothness prior per guide px of distance from the local block field (MFG_LAMBDA, bench A/B).
    nonisolated(unsafe) static var lambda = Float(ProcessInfo.processInfo.environment["MFG_LAMBDA"] ?? "0.0004") ?? 0.0004
    /// Propagation passes after the selection (MFG_REFINE): each pixel also tries its neighbours' chosen vectors and
    /// ±1 px around its own, so thin objects (poles, lines, sign edges) pick up the vector of the object they belong to.
    nonisolated(unsafe) static var refinePasses = Int(ProcessInfo.processInfo.environment["MFG_REFINE"] ?? "0") ?? 0
    /// Low-confidence pixels (match cost from .x to .y) fade to a plain 50/50 blend: soft ghost instead of a tear.
    nonisolated(unsafe) static var fallback: SIMD2<Float> = {
        let e = ProcessInfo.processInfo.environment
        return SIMD2(Float(e["MFG_FB0"] ?? "0.03") ?? 0.03, Float(e["MFG_FB1"] ?? "0.08") ?? 0.08)
    }()
    nonisolated(unsafe) static var wideSAD = Int32(ProcessInfo.processInfo.environment["MFG_SAD9"] ?? "2") ?? 2
    /// Multi-pass motion search (MFG_MULTIPASS=0 for single pass).
    nonisolated(unsafe) static var multiPass = ProcessInfo.processInfo.environment["MFG_MULTIPASS"] != "0"
    /// Bench: size of the last motion field (cells) and pixels changed by the median.
    nonisolated(unsafe) static var lastField = Size(0, 0)
    nonisolated(unsafe) static var smooth = ProcessInfo.processInfo.environment["MFG_SMOOTH"] == "1"
    /// Splat candidates (MFG_SPLAT=0 off): anchored propagation passes, splat cost cap.
    nonisolated(unsafe) static var splat = ProcessInfo.processInfo.environment["MFG_SPLAT"] != "0"
    nonisolated(unsafe) static var anchorPasses = Int(ProcessInfo.processInfo.environment["MFG_APROP"] ?? "3") ?? 3
    nonisolated(unsafe) static var splatMaxCost = Float(ProcessInfo.processInfo.environment["MFG_SMAX"] ?? "0.05") ?? 0.05
    /// Anchored propagation step per pass, in field cells (MFG_STEPS, comma list; MFG_APROP passes).
    nonisolated(unsafe) static var propSteps: [Int32] = (ProcessInfo.processInfo.environment["MFG_STEPS"] ?? "4,2,1").split(separator: ",").compactMap { Int32($0) }
    /// Guide tone curve: video-range luma to 0...1, then ^MFG_GPOW (< 1 lifts dark detail so shadows still match).
    nonisolated(unsafe) static var guidePow = Float(ProcessInfo.processInfo.environment["MFG_GPOW"] ?? "1") ?? 1
    /// A consistent splat whose midpoint cost is under this wins outright (MFG_SHARD, 0 = off).
    nonisolated(unsafe) static var splatHard = Float(ProcessInfo.processInfo.environment["MFG_SHARD"] ?? "0.06") ?? 0.06
    /// Anchored match window: 3×3 taps MFG_ATAP guide px apart + 8-tap context ring MFG_ATAP2 px out (0 = none);
    /// sub-pixel steps on every propagation pass (MFG_SUBALL=1) or only the step-1 pass.
    nonisolated(unsafe) static var subAll = Int32(ProcessInfo.processInfo.environment["MFG_SUBALL"] ?? "1") ?? 1
    nonisolated(unsafe) static var anchorTap = Float(ProcessInfo.processInfo.environment["MFG_ATAP"] ?? "2") ?? 2
    nonisolated(unsafe) static var anchorTap2 = Float(ProcessInfo.processInfo.environment["MFG_ATAP2"] ?? "14") ?? 14
    /// Both VideoToolbox motion searches (B -> A and A -> B, MFG_VT2=1) or only B -> A, its negation standing in
    /// for A -> B (the anchored A -> B search refines it anyway).
    nonisolated(unsafe) static var bothVT = ProcessInfo.processInfo.environment["MFG_VT2"] != "0"
    /// Seed the anchored search with the previous pair's fields (MFG_TSEED): steadier vectors pair to pair.
    nonisolated(unsafe) static var temporalSeed = ProcessInfo.processInfo.environment["MFG_TSEED"] != "0"
    /// Context ring in the propagation passes as well (MFG_PRING=1) or only in the initial search.
    nonisolated(unsafe) static var propRing = ProcessInfo.processInfo.environment["MFG_PRING"] != "0"
    nonisolated(unsafe) static var oneSide = ProcessInfo.processInfo.environment["MFG_ONESIDE"] == "1"
    /// Frame borders (MFG_BORDER=0 off): match windows skip taps outside the frame instead of clamp-sampling the edge
    /// row, an anchored match may not leave the frame, and a midpoint vector with one endpoint outside (content
    /// scrolling in or out) is judged one-sided and warped from the in-frame side only, without the fallback blend.
    nonisolated(unsafe) static var border = ProcessInfo.processInfo.environment["MFG_BORDER"] != "0"
    /// Static HUD mask (MFG_HUD=0 off): per field cell, a hysteresis state of "a static edge is here" (HUD panel border,
    /// text, icons, the player car outline: edges that survive in the long-term mean of the guide). Masked cells keep the
    /// zero vector unless a good moving match clearly beats it, no splat crosses into or out of them, and vectors whose
    /// path crosses one are penalised: the translucent minimap over a moving road keeps its border and the road stays out.
    nonisolated(unsafe) static var hud = ProcessInfo.processInfo.environment["MFG_HUD"] != "0"
    /// Field cell size in guide px for the anchored fields and the midpoint selection (MFG_GRID, 1 to 4, default 4: the context-ringed
    /// matching window keeps quality equal to grid 2 at a third of the cost); mfg_upsample brings it back to guide px.
    nonisolated(unsafe) static var grid = max(1, min(4, Int(ProcessInfo.processInfo.environment["MFG_GRID"] ?? "4") ?? 4))
    /// Quality changes, a bit mask (MFG_P2, default 85; MFG_V04=1 = none, the earliest output). Bits:
    /// 1 occlusion only when proven (MFG_OCC), 2 bilinear fade cost in the upsample (MFG_UPZ, off: blurs object edges on the synthetic bench), 4 bilinear vector
    /// candidate and one-sided cells reconsidered per pixel (MFG_UPSIDE), 8 unique-match margin for splat overrides
    /// (MFG_MARGIN, off: measured worse), 16 parabolic sub-pixel fit (MFG_SUBPIX), 64 1-ring pull for poor midpoint
    /// cells (MFG_HOLE). A per-feature switch (=0 / =1) overrides its bit.
    nonisolated(unsafe) static var p2: Int32 = {
        let e = ProcessInfo.processInfo.environment
        var m = Int32(e["MFG_P2"] ?? (e["MFG_V04"] == "1" ? "0" : "85")) ?? 85
        for (k, b) in [("MFG_OCC", 1), ("MFG_UPZ", 2), ("MFG_UPSIDE", 4), ("MFG_MARGIN", 8), ("MFG_SUBPIX", 16), ("MFG_HOLE", 64)] as [(String, Int32)] {
            if e[k] == "0" { m &= ~b } else if e[k] == "1" { m |= b }
        }
        return m
    }()
    /// 1-ring pull: midpoint cells with a match cost over this try their neighbours' vectors (MFG_HOLEC).
    nonisolated(unsafe) static var holeCost = Float(ProcessInfo.processInfo.environment["MFG_HOLEC"] ?? "0.08") ?? 0.08
    nonisolated(unsafe) static var subC = Float(ProcessInfo.processInfo.environment["MFG_SUBC"] ?? "0.04") ?? 0.04
    nonisolated(unsafe) static var upZ = Int32(ProcessInfo.processInfo.environment["MFG_UPZM"] ?? "1") ?? 1
    nonisolated(unsafe) static var occE = Float(ProcessInfo.processInfo.environment["MFG_OCCE"] ?? "0.04") ?? 0.04
    nonisolated(unsafe) static var occM = Float(ProcessInfo.processInfo.environment["MFG_OCCM"] ?? "0.02") ?? 0.02
    /// Upsample and warp in one pass (MFG_FUSE=0: the staged upsample -> field texture -> warp path, which the debug
    /// views, MFG_REFINE and MFG_SMOOTH always use). Same output either way.
    nonisolated(unsafe) static var fuse = ProcessInfo.processInfo.environment["MFG_FUSE"] != "0"
    /// Pass 3 picture fixes, a bit mask (MFG_P3; MFG_V04=1 or MFG_P3=0 = the Pass 2 output).
    /// Bits: 1 soft upsample (MFG_SOFT), 2 pair-local subtitle guard (MFG_GLYPH; replaces an earlier overlay lock),
    /// 4 frame-edge fix (MFG_EDGE), 8 shadow-over-road zero-mean retry (MFG_SHADOW; replaces an earlier MFG_CMATCH),
    /// 32 static-HUD cells offer their moving vector (MFG_HUDPX). Fused path only.
    nonisolated(unsafe) static var p3: Int32 = {
        let e = ProcessInfo.processInfo.environment
        var m = Int32(e["MFG_P3"] ?? "7") ?? 7
        for (k, b) in [("MFG_SOFT", 1), ("MFG_GLYPH", 2), ("MFG_EDGE", 4), ("MFG_SHADOW", 8), ("MFG_HUDPX", 32)] as [(String, Int32)] {
            if e[k] == "0" { m &= ~b } else if e[k] == "1" { m |= b }
        }
        return m
    }()
    /// Pass 3 tuning (bench A/B): soft-upsample cost scale; spare.
    nonisolated(unsafe) static var p3f: SIMD4<Float> = {
        let e = ProcessInfo.processInfo.environment
        func f(_ k: String, _ d: Float) -> Float { Float(e[k] ?? "") ?? d }
        return SIMD4(f("MFG_SOFTS", 0.06), 0, 0, 0)
    }()
    /// Subtitle / pop-up UI band of the subtitle guard, as fractions of the frame height (MFG_GBAND "top,bottom").
    nonisolated(unsafe) static var glyphBand: SIMD2<Float> = {
        let p = (ProcessInfo.processInfo.environment["MFG_GBAND"] ?? "0.70,0.98").split(separator: ",").compactMap { Float($0) }
        return p.count == 2 && p[0] < p[1] ? SIMD2(max(0, p[0]), min(1, p[1])) : SIMD2(0.70, 0.98)
    }()

    /// Side proof (on; MFG_PROOF=0 off): a one-sided cell keeps the cost of its own vector, and the 1-ring pull does not
    /// hand a proven one-sided cell a vector without proof.
    nonisolated(unsafe) static var sideProof = ProcessInfo.processInfo.environment["MFG_PROOF"] != "0"

    /// 10-bit made frames hold canonical x420 codes (MFG_Q10=0: the raw 16-bit interpolated words).
    nonisolated(unsafe) static var quant10 = ProcessInfo.processInfo.environment["MFG_Q10"] != "0"

    // Speed and 120 FPS switches. Each one leaves the made frames bit-identical (checked with
    // --digest); see MOTION.md for the measured effect.
    /// Pair work that does not need the motion search (buffer clears, the subtitle seed pre-test, the anchored
    /// search's zero and temporal-seed scores) runs in its own command buffer while VideoToolbox searches (MFG_PRE).
    nonisolated(unsafe) static var preVT = ProcessInfo.processInfo.environment["MFG_PRE"] != "0"
    /// The pair's command buffer is committed right after the anchored search is encoded, the rest follows in a
    /// second one: the GPU starts while the CPU still encodes (MFG_SPLIT).
    nonisolated(unsafe) static var splitCommit = ProcessInfo.processInfo.environment["MFG_SPLIT"] != "0"
    /// Anchored match: exact early exit per row of the window (MFG_AEXIT).
    nonisolated(unsafe) static var anchorExit = ProcessInfo.processInfo.environment["MFG_AEXIT"] == "1"
    /// Static-HUD reads skipped while the previous pair's mask holds no masked cell (MFG_HUDSKIP).
    nonisolated(unsafe) static var hudSkip = ProcessInfo.processInfo.environment["MFG_HUDSKIP"] != "0"
    /// Minimap panel (MFG_PANEL=0 off, v2.1.25): the lower-left panel box (x 30-450, y 820-1050 at 1080p, a typical
    /// minimap footprint) is hard-masked (zero vector, no moving override) while the previous pair saw at least 6
    /// static-edge cells inside it: world shadows seen through the translucent panel cross-fade instead of warping.
    nonisolated(unsafe) static var panel = ProcessInfo.processInfo.environment["MFG_PANEL"] != "0"
    /// 4x: one splat traversal per direction for all three phases (MFG_SPLAT3).
    nonisolated(unsafe) static var splat3 = ProcessInfo.processInfo.environment["MFG_SPLAT3"] == "1"
    /// 4x: each phase in its own command buffer, delivered as soon as it is done, t = 0.25 first (MFG_PHASE).
    nonisolated(unsafe) static var phaseSplit = ProcessInfo.processInfo.environment["MFG_PHASE"] == "1"
    /// Bench only (`--eval --live-ai`): the refiner also runs on pairs that dump their fields (MFG_FIELDDUMP), so the
    /// live Motion AI path can be compared with the eval's own warp of the same pair. Off live.
    nonisolated(unsafe) static var refineWhileDumping = false
    /// Motion AI subtitle guard (MFG_AI_GLYPH=1; off by default, about 0.3 ms): the glyph passes run on AI pairs too
    /// (the refiner holds text px).
    /// Motion AI around fades (MFG_AI_FADE): default "hold": a fade / exposure pair (the fade guard's plan) and the
    /// next `aiFadeHoldN` pairs stay with this engine, so a fade runs on one path (no per-pair AI / stage-warp switching
    /// inside it); "ai": fade pairs go to the refiner too (measured 5.9 dB below the stage's cross-fade on fade pairs);
    /// "0": per pair (fade pairs alone to this engine). The stage's own compose path keeps its cross-fade.
    /// With an exclusive refiner (live Motion AI, v2.1.33) the held pairs are all plain dissolves: a fade is one dissolve
    /// run from its first fade pair to `aiFadeHoldN` pairs after its last, never AI / dissolve alternating.
    nonisolated(unsafe) static var aiFadeMode = ProcessInfo.processInfo.environment["MFG_AI_FADE"] ?? "hold"
    nonisolated(unsafe) static var aiFadeHoldN = Int(ProcessInfo.processInfo.environment["MFG_AI_FADEHOLD"] ?? "") ?? 8
    /// One pair of the fade hysteresis (pure): may the refiner take it, and the hold left for the next pair.
    static func aiFadeStep(mode: String, fadePair: Bool, hold: Int, holdN: Int) -> (refinerOK: Bool, hold: Int) {
        switch mode {
        case "ai": return (true, hold)
        case "0": return (!fadePair, hold)
        default:
            if fadePair { return (false, holdN) }
            if hold > 0 { return (false, hold - 1) }
            return (true, 0)
        }
    }
    nonisolated(unsafe) static var aiGlyphHold = ["1", "prev"].contains(ProcessInfo.processInfo.environment["MFG_AI_GLYPH"] ?? "")
    /// MFG_AI_GLYPH=prev: a refined pair's glyph passes run after its AI frames are out (idle GPU), and the next
    /// pair's hold reads that mask; its found flag is copied to `gAnyCache` (CPU visible) wherever a mask is made.
    nonisolated(unsafe) static var aiGlyphPrev = ProcessInfo.processInfo.environment["MFG_AI_GLYPH"] == "prev"
    nonisolated(unsafe) static var aiPackWait = ProcessInfo.processInfo.environment["MFG_AI_PACKWAIT"] == "1"
    nonisolated(unsafe) static var aiPackOwn = ProcessInfo.processInfo.environment["MFG_AI_PACKOWN"] == "1"
    nonisolated(unsafe) static var aiPrepSplit = ProcessInfo.processInfo.environment["MFG_AI_PREPSPLIT"] == "1"
    /// Bench only (MFG_AITRACE=1): per pair, host times of the pair's milestones (submit, run, buffers' GPU start /
    /// end, ANE, AI warp, decision, delivery), for the Motion AI timeline. Off: one Bool test per milestone.
    nonisolated(unsafe) static var aiTrace = ProcessInfo.processInfo.environment["MFG_AITRACE"] == "1"
    private static let aiTraceLock = NSLock()
    nonisolated(unsafe) private static var aiTraceRows: [Int: [String: CFTimeInterval]] = [:]
    public static func aiMark(_ pair: Int, _ key: String, _ t: CFTimeInterval = CACurrentMediaTime()) {
        guard aiTrace, pair >= 0 else { return }
        aiTraceLock.withLock { aiTraceRows[pair, default: [:]][key] = t }
    }
    /// Bench: every pair's milestones (ms after its submit) as CSV rows `pair,key,ms`.
    /// Every mark of pairs >= `from`, ms after that pair's earliest mark (dev self-test: a pair that never got far).
    public static func aiTraceRaw(from: Int) -> [String] {
        let rows = aiTraceLock.withLock { aiTraceRows }
        return rows.filter { $0.key >= from }.sorted(by: { $0.key < $1.key }).map { p, r in
            let t0 = r.values.min() ?? 0
            return "\(p): " + r.sorted(by: { $0.value < $1.value }).map { String(format: "%@ %.1f", $0.key as NSString, ($0.value - t0) * 1000) }.joined(separator: ", ")
        }
    }
    public static func aiTraceCSV() -> String {
        let rows = aiTraceLock.withLock { aiTraceRows }
        var out = "pair,key,ms\n"
        for (p, r) in rows.sorted(by: { $0.key < $1.key }) {
            guard let t0 = r["in"] else { continue }
            for (k, t) in r.sorted(by: { $0.value < $1.value }) { out += String(format: "%d,%@,%.4f\n", p, k as NSString, (t - t0) * 1000) }
        }
        return out
    }
    /// The milestones, ms after the pair's submit: per key, the median and p95 over pairs >= `from`.
    public static func aiTraceSummary(from: Int) -> [(String, Double, Double)] {
        let rows = aiTraceLock.withLock { aiTraceRows }
        var v: [String: [Double]] = [:]
        for (p, r) in rows where p >= from { guard let t0 = r["in"] else { continue }; for (k, t) in r { v[k, default: []].append((t - t0) * 1000) } }
        return v.map { k, a in let s = a.sorted(); return (k, s[s.count / 2], s[min(s.count - 1, Int(Double(s.count) * 0.95))]) }.sorted { $0.1 < $1.1 }
    }
    /// Fewer GPU barriers (MFG_REORDER): the subtitle mask is grouped while the fields are splatted, the warp's
    /// indirect grids and the long-term means update run next to the grid fix, so the warp follows with no extra drain.
    nonisolated(unsafe) static var reorder = ProcessInfo.processInfo.environment["MFG_REORDER"] != "0"
    /// Subtitle-guard reach from the measured vertical motion instead of a fixed 48 guide px (MFG_REACH).
    nonisolated(unsafe) static var measReach = ProcessInfo.processInfo.environment["MFG_REACH"] == "1"
    /// Bench: MFG_RT (soft-upsample ablations), read once.
    nonisolated(unsafe) static var rtMode = Int32(ProcessInfo.processInfo.environment["MFG_RT"] ?? "0") ?? 0

    static var isSupported: Bool { MTLCreateSystemDefaultDevice() != nil }
    /// The 4x passes need the fused, splatted grid path (the default configuration).
    static var canFourX: Bool { fuse && splat && grid > 1 && refinePasses == 0 && !smooth && debugView == 0 }

    public convenience init?(width: Int, height: Int) { self.init(size: Size(width, height)) }

    public init?(size: Size, fourX: Bool = false, film: Bool = false, film120: Bool = false) {
        guard size.width % 4 == 0, size.height % 4 == 0, size.width <= 3840,
              let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { return nil }
        self.size = size
        guide = Size(size.width / 2, size.height / 2)
        device = dev; queue = q
        var extraPSO: [(Float, [MTLComputePipelineState])] = []
        var extraPop: [MTLComputePipelineState?] = []
        do {
            let lopt = MTLCompileOptions(); lopt.preprocessorMacros = ["SOFTN": NSNumber(value: Int(ProcessInfo.processInfo.environment["MFG_SOFTN"] ?? "") ?? 10)]
            // Bench: MFG_SRC = a shader file to compile instead of the built-in source (MFG_DUMPSRC writes the built-in one).
            if let p = ProcessInfo.processInfo.environment["MFG_DUMPSRC"] { try? Self.shaders.write(toFile: p, atomically: true, encoding: .utf8) }
            let src = ProcessInfo.processInfo.environment["MFG_SRC"].flatMap { try? String(contentsOfFile: $0, encoding: .utf8) } ?? Self.shaders
            let lib = try dev.makeLibrary(source: src, options: lopt)
            let fc = MTLFunctionConstantValues()
            var bo = Self.border
            fc.setConstantValue(&bo, type: .bool, index: 0)
            var ws = Self.wideSAD
            fc.setConstantValue(&ws, type: .int, index: 1)
            var t1 = Self.anchorTap, t2 = Self.anchorTap2, pr = Self.propRing, sa = Self.subAll != 0
            fc.setConstantValue(&t1, type: .float, index: 2); fc.setConstantValue(&t2, type: .float, index: 3)
            fc.setConstantValue(&pr, type: .bool, index: 4); fc.setConstantValue(&sa, type: .bool, index: 5)
            var p2 = Self.p2, oe = Self.occE, om = Self.occM
            fc.setConstantValue(&p2, type: .int, index: 6)
            fc.setConstantValue(&oe, type: .float, index: 7); fc.setConstantValue(&om, type: .float, index: 8)
            var uz = Self.upZ; fc.setConstantValue(&uz, type: .int, index: 9)
            var sc = Self.subC; fc.setConstantValue(&sc, type: .float, index: 10)
            var p3 = Self.p3; fc.setConstantValue(&p3, type: .int, index: 11)
            let env = ProcessInfo.processInfo.environment
            func cf(_ v: Float, _ i: Int) { var x = v; fc.setConstantValue(&x, type: .float, index: i) }
            func ci(_ v: Int32, _ i: Int) { var x = v; fc.setConstantValue(&x, type: .int, index: i) }
            func cb(_ v: Bool, _ i: Int) { var x = v; fc.setConstantValue(&x, type: .bool, index: i) }
            func ef(_ k: String, _ d: Float) -> Float { Float(env[k] ?? "") ?? d }
            func ei(_ k: String, _ d: Int32) -> Int32 { Int32(env[k] ?? "") ?? d }
            cf(Self.p3f.x, 12)
            // Subtitle guard: stroke strength, same centre, same shape, world-patch margin, bins, world motion.
            cf(ef("MFG_GSTROKE", 0.035), 13); cf(ef("MFG_GCENTER", 0.012), 14); cf(ef("MFG_GSHAPE", 0.025), 15)
            cb(env["MFG_SOFTSIDE"] != "0", 16)
            ci(ei("MFG_P3DBG", 0), 17)
            ci(ei("MFG_SOFTZ", 0), 18)
            cb(env["MFG_SOFTK"] != "0", 19)
            cb(env["MFG_SOFTZS"] != "0", 20)
            cf(ef("MFG_SOFTM", 2), 21)
            ci(ei("MFG_SOFTC", 0), 22)
            cf(ef("MFG_GWORLD", 0.02), 23); ci(ei("MFG_GBINS", 3), 24); cf(ef("MFG_GMOVE", 2), 25)
            // Shadow retry: trigger (raw cost, mean change), admission (correlation, zero-mean cost, margin).
            cf(ef("MFG_SHE", 0.025), 26); cf(ef("MFG_SHMD", 0.015), 27)
            cf(ef("MFG_SOFTH", 0.004), 28)
            cf(ef("MFG_SHCORR", 0.75), 29); cf(ef("MFG_SHEZ", 0.012), 30); cf(ef("MFG_SHMARGIN", 0.004), 31)
            ci(ei("MFG_SOFTFAST", 1), 32)
            cf(ef("MFG_SHTEX", 0.012), 33)
            cb(env["MFG_GONSET"] != "0", 34)
            ci(ei("MFG_SHFB", 1), 35)
            cf(ef("MFG_SOFTKMIN", 0), 36)
            cf(ef("MFG_GBRIGHT", 0.45), 37)
            cb(env["MFG_SOFTV2"] != "0", 38); ci(ei("MFG_SOFTTOP", 3), 39); cf(ef("MFG_SOFTMR", 0.3), 40); cb(false, 41); cb(env["MFG_GFINE"] == "1", 42); cb(env["MFG_GGROW"] != "0", 43)
            // Threadgroup shape per kernel (bench sweep: MFG_TG="mfg_anchor=16x8,mfg_upwarp=32x4"; default 16×16).
            let tgEnv = (ProcessInfo.processInfo.environment["MFG_TG"] ?? "").split(separator: ",").reduce(into: [String: MTLSize]()) {
                let kv = $1.split(separator: "="), wh = kv.count == 2 ? kv[1].split(separator: "x").compactMap { Int($0) } : []
                if wh.count == 2 { $0[String(kv[0])] = MTLSize(width: wh[0], height: wh[1], depth: 1) }
            }
            var tgs: [ObjectIdentifier: MTLSize] = [:]
            var tHalf: Float = 0.5, pairWork = true
            fc.setConstantValue(&tHalf, type: .float, index: 44); fc.setConstantValue(&pairWork, type: .bool, index: 45)
            cb(Self.sideProof, 46); cb(env["MFG_GFOOT"] == "1", 47); cb(env["MFG_SELX"] == "1", 48)
            // Split phases of the anchored search / subtitle seeds (0 = whole kernel, 1 = before the motion
            // search, 2 = after it), exact early exit of the anchored match, HUD-read skip; spare bench constants.
            ci(0, 49); ci(0, 50); cb(Self.anchorExit, 51); cb(Self.hudSkip, 52)
            for k in 53...56 { cb(env["MFG_X\(k)"] == "1", k) }
            cf(ef("MFG_XF57", 0), 57); cb(Self.measReach, 58); cb(Self.panel, 59)
            // Pop-up guard (on by default since v2.1.33; MFG_POPT=0 turns it off): poor-match outlier cells fall back to the zero or camera vector (trigger cost, margin, outlier distance).
            var popOff: Float = 0; fc.setConstantValue(&popOff, type: .float, index: 60); cf(ef("MFG_POPM", 1), 61); cf(ef("MFG_POPR", 20), 62); cf(ef("MFG_POPS", 0.75), 63)
            // The pop-up guard's selection: the same constants with MFG_POPT at index 60 (nil when off).
            func psoPop() throws -> MTLComputePipelineState? {
                guard Self.popOn else { return nil }
                var t = Self.popT; fc.setConstantValue(&t, type: .float, index: 60)
                defer { var z: Float = 0; fc.setConstantValue(&z, type: .float, index: 60) }
                return try pso("mfg_select")
            }
            func pso(_ n: String) throws -> MTLComputePipelineState {
                let p = try dev.makeComputePipelineState(function: lib.makeFunction(name: n, constantValues: fc))
                if let t = tgEnv[n] ?? Self.defaultTG[n] { tgs[ObjectIdentifier(p)] = t }
                if env["MFG_PSOINFO"] == "1" { print("pso \(n): maxThreads \(p.maxTotalThreadsPerThreadgroup), simd \(p.threadExecutionWidth), static tg mem \(p.staticThreadgroupMemoryLength)") }
                return p
            }
            psoGuide = try pso("mfg_guide"); psoNeg = try pso("mfg_neg"); psoSelect = try pso("mfg_select"); psoSelectPop = try psoPop(); psoAnchor = try pso("mfg_anchor"); psoUpsample = try pso("mfg_upsample"); psoAnchorProp = try pso("mfg_anchor_prop"); psoSplat = try pso("mfg_splat"); psoSmooth = try pso("mfg_smooth"); psoRefine = try pso("mfg_refine"); psoWarpY = try pso("mfg_warp_y"); psoWarpC = try pso("mfg_warp_c"); psoEma = try pso("mfg_ema"); psoUpwarp = try pso("mfg_upwarp"); psoGridFix = try pso("mfg_gridfix"); psoGSeed = try pso("mfg_gseed"); psoGFinal = try pso("mfg_gfinal"); psoGArgs = try pso("mfg_gargs")
            psoLNorm = try pso("mfg_lnorm"); psoFadeMix = try pso("mfg_fademix")
            var ng = true; fc.setConstantValue(&ng, type: .bool, index: 41)
            psoUpwarpNG = try pso("mfg_upwarp")
            let extraT: [Float] = !Self.canFourX ? [] : film || film120 ? [0.2, 0.4, 0.6, 0.8] : fourX ? [0.25, 0.75] : []
            for t in extraT {
                var tv = t, pw = false, g = false
                fc.setConstantValue(&tv, type: .float, index: 44); fc.setConstantValue(&pw, type: .bool, index: 45)
                fc.setConstantValue(&g, type: .bool, index: 41)
                let k = [try pso("mfg_splat"), try pso("mfg_select"), try pso("mfg_gridfix"), try pso("mfg_upwarp")]
                extraPop.append(try psoPop())
                g = true; fc.setConstantValue(&g, type: .bool, index: 41)
                extraPSO.append((t, k + [try pso("mfg_upwarp")]))
            }
            if fourX && !film && !film120 && Self.canFourX {
                var th: Float = 0.5, pw = true, g = false
                fc.setConstantValue(&th, type: .float, index: 44); fc.setConstantValue(&pw, type: .bool, index: 45)
                fc.setConstantValue(&g, type: .bool, index: 41)
                psoSplat3 = try pso("mfg_splat3")
            } else { psoSplat3 = nil }
            // Before / after the motion search (MFG_PRE): the same kernels, split.
            var tHalf2: Float = 0.5, pairWork2 = true, ng2 = false
            fc.setConstantValue(&tHalf2, type: .float, index: 44); fc.setConstantValue(&pairWork2, type: .bool, index: 45)
            fc.setConstantValue(&ng2, type: .bool, index: 41)
            ci(1, 49); ci(1, 50)
            psoAnchorPre = try pso("mfg_anchor"); psoGSeedPre = try pso("mfg_gseed")
            ci(2, 49); ci(2, 50)
            psoAnchorPost = try pso("mfg_anchor"); psoGSeedPost = try pso("mfg_gseed")
            ci(0, 49); ci(0, 50)
            session = try VTMotionEstimationSession(width: UInt32(guide.width), height: UInt32(guide.height),
                                                    motionVectorSize: Self.smallBlocks ? .blockSize4x4 : .blockSize16x16, useMultiPassSearch: Self.multiPass, label: "Motion")
            tg = tgs
        } catch {
            if ProcessInfo.processInfo.environment["MFG_VERBOSE"] == "1" { print("Motion init: \(error)") }
            return nil
        }
        let md = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: guide.width, height: guide.height, mipmapped: false)
        md.usage = [.shaderRead, .shaderWrite]; md.storageMode = .private
        guard let t = dev.makeTexture(descriptor: md), let t2 = dev.makeTexture(descriptor: md),
              let b = dev.makeBuffer(length: 8, options: .storageModeShared) else { return nil }
        midTex = t; smoothTex = t2; badCount = b
        let ld = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Uint, width: guide.width, height: guide.height, mipmapped: false)
        ld.usage = [.shaderRead, .shaderWrite]; ld.storageMode = .private
        band = SIMD2(Int32((Float(guide.height) * Self.glyphBand.x).rounded(.down)), Int32((Float(guide.height) * Self.glyphBand.y).rounded(.up)))
        guard let lt = dev.makeTexture(descriptor: ld), let lt3 = dev.makeTexture(descriptor: ld),
              let gbuf = dev.makeBuffer(length: max(4, ((guide.width + 7) / 8) * ((Int(band.y - band.x) + 3) / 4) * 4), options: .storageModePrivate) else { return nil }
        guard let ganyb = dev.makeBuffer(length: 16, options: .storageModePrivate),
              let gargs = dev.makeBuffer(length: 48, options: .storageModePrivate),
              let gcache = dev.makeBuffer(length: 16, options: .storageModeShared) else { return nil }
        gSeed = lt; gMask = lt3; gBins = gbuf; gAny = ganyb; gArgs = gargs; gAnyCache = gcache
        gridSize = Size((guide.width + Self.grid - 1) / Self.grid, (guide.height + Self.grid - 1) / Self.grid)
        let gd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: gridSize.width, height: gridSize.height, mipmapped: false)
        gd.usage = [.shaderRead, .shaderWrite]; gd.storageMode = .private
        guard let a1 = dev.makeTexture(descriptor: gd), let a2 = dev.makeTexture(descriptor: gd), let a3 = dev.makeTexture(descriptor: gd),
              let a4 = dev.makeTexture(descriptor: gd), let a5 = dev.makeTexture(descriptor: gd),
              let a6 = dev.makeTexture(descriptor: gd), let a7 = dev.makeTexture(descriptor: gd), let a8 = dev.makeTexture(descriptor: gd),
              let a9 = dev.makeTexture(descriptor: gd),
              let s1 = dev.makeBuffer(length: gridSize.width * gridSize.height * 4, options: .storageModePrivate),
              let s2 = dev.makeBuffer(length: gridSize.width * gridSize.height * 4, options: .storageModePrivate),
              let h1 = dev.makeBuffer(length: guide.width * guide.height * 8, options: .storageModePrivate),
              let h2 = dev.makeBuffer(length: guide.width * guide.height * 8, options: .storageModePrivate),
              let em = dev.makeBuffer(length: guide.width * guide.height * 8, options: .storageModePrivate) else { return nil }
        fAs = [a1, a6]; fBs = [a2, a7]; fTmp = a3; fTmpB = a5; gridMid = a4; gridFix = a8; gridAlt = a9; splatA = s1; splatB = s2; hudS = [h1, h2]; emaBuf = em
        guard let p1 = dev.makeBuffer(length: gridSize.width * gridSize.height * 32, options: .storageModePrivate),
              let p2 = dev.makeBuffer(length: gridSize.width * gridSize.height * 32, options: .storageModePrivate),
              let gfl = dev.makeBuffer(length: max(16, guide.width * Int(band.y - band.x)), options: .storageModePrivate),
              let ha = dev.makeBuffer(length: 16, options: .storageModePrivate) else { return nil }
        aPre = [p1, p2]; gFlag = gfl; hudAny = ha
        let mid = TPass(t: 0.5, splat: psoSplat, select: psoSelect, gridFix: psoGridFix, upwarp: psoUpwarp, upwarpNG: psoUpwarpNG, spA: s1, spB: s2, selectPop: psoSelectPop)
        pass1 = [mid]
        if !extraPSO.isEmpty {
            var q: [TPass] = []
            for (i, (t, k)) in extraPSO.enumerated() {
                guard let a = dev.makeBuffer(length: s1.length, options: .storageModePrivate), let b = dev.makeBuffer(length: s1.length, options: .storageModePrivate) else { return nil }
                q.append(TPass(t: t, splat: k[0], select: k[1], gridFix: k[2], upwarp: k[3], upwarpNG: k[4], spA: a, spB: b, selectPop: i < extraPop.count ? extraPop[i] : nil))
            }
            if q.count == 4 {
                if film { passFilm = [[q[1], mid, q[3]], [q[0], mid, q[2]]] }
                if film120 { passFilm120 = [q[0], q[1], mid, q[2], q[3]] }
            } else { pass4 = [q[0], mid, q[1]] }
            // Phase split / refiner: every phase but t = 0.5 keeps its own grid scratch (t = 0.5 uses the engine's).
            for _ in 0..<q.count {
                guard let x = dev.makeTexture(descriptor: gd), let y = dev.makeTexture(descriptor: gd), let z = dev.makeTexture(descriptor: gd) else { return nil }
                gridMid4.append(x); gridFix4.append(y); gridAlt4.append(z)
            }
        }
        CVMetalTextureCacheCreate(nil, nil, dev, nil, &cache)
    }

    public func start() throws {
        // 8-bit one-component guides, laid out as the motion session wants them (extended rows), Metal-writable.
        var a = session.sourcePixelBufferAttributes.reduce(into: [String: Any]()) { $0[$1.key] = $1.value }
        a[kCVPixelBufferPixelFormatTypeKey as String] = kCVPixelFormatType_OneComponent8
        a[kCVPixelBufferWidthKey as String] = guide.width
        a[kCVPixelBufferHeightKey as String] = guide.height
        a[kCVPixelBufferMetalCompatibilityKey as String] = true
        a[kCVPixelBufferIOSurfacePropertiesKey as String] = [String: Any]()
        var p: CVPixelBufferPool?
        CVPixelBufferPoolCreate(nil, nil, a as CFDictionary, &p)
        guard let p else { throw NSError(domain: "Motion", code: 1, userInfo: [NSLocalizedDescriptionKey: "no guide pool"]) }
        guidePool = p
        started = true
    }

    public func end() {
        owner.async { [self] in started = false; last = nil; outPool = nil; hasPrev = false; hudClear = true; generation &+= 1 }
    }

    /// Admission of a pair: `trySubmit` never waits. `.busy`: the previous pair still holds the engine (its GPU work
    /// has not retired); show the real frame and try again with the next one. The completion is then not called.
    public enum Admission: Sendable { case accepted, busy }
    /// What the last completed pair produced: a made frame, a clean repeat of A at a hard scene cut, or a clean repeat
    /// of A for a pair with too many unreliable pixels (`rejectFraction`).
    public enum PairOutcome: Sendable { case made, cut, rejected }
    public private(set) var lastOutcome: PairOutcome = .made
    /// Off-path watchdog: a pair not completed this long after admission reports a timeout error to its caller. Its
    /// slot stays held (its scratch buffers may still be in use by the GPU) until the work really retires; until then
    /// `trySubmit` answers `.busy`, and the next admitted pair starts without the temporal seeds.
    public var watchdogMs = 250
    /// The Motion AI refiner on the pair's own fields (LayeredMix on the Neural Engine): nil = this stage alone.
    public var refiner: MotionPairRefiner?
    /// The last delivered frame came from the refiner (false for this engine's frame, a cut repeat, a fallback).
    public private(set) var lastRefined = false

    /// Midpoint of (prev, cur) as a new buffer in the decoder's own format (420v / x420), attachments from `cur`.
    /// Asynchronous: returns at once; the guides, the motion search, the GPU passes and the completion run on their
    /// own (pair state on one serial owner queue). One pair at a time: a call made while a pair is in flight gets the
    /// completion (nil, busy error) right away (use `trySubmit` to tell busy apart without an error).
    /// At a hard cut or an unreliable pair the made frame is a clean copy of `prev` (see `lastOutcome`).
    public func interpolate(prev: CVPixelBuffer, cur: CVPixelBuffer, completion: @escaping @Sendable (CVPixelBuffer?, Error?) -> Void) {
        if trySubmit(prev: prev, cur: cur, completion: completion) == .busy { completion(nil, Self.busyError) }
    }

    /// Non-blocking form of `interpolate`: `.busy` returns at once (completion not called).
    public func trySubmit(prev: CVPixelBuffer, cur: CVPixelBuffer, completion: @escaping @Sendable (CVPixelBuffer?, Error?) -> Void) -> Admission {
        submit(prev: prev, cur: cur, passes: pass1) { outs, err in completion(outs?.first, err) }
    }

    /// 4x mode (30 -> 120 FPS): the frames at t = 0.25, 0.5 and 0.75 of (prev, cur), in that order, from one pair's
    /// motion work. Needs `fourX` (init with fourX: true); without it the completion gets an error (no silent
    /// one-frame result).
    public func interpolate4(prev: CVPixelBuffer, cur: CVPixelBuffer, completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) {
        if trySubmit4(prev: prev, cur: cur, completion: completion) == .busy { completion(nil, Self.busyError) }
    }
    /// `onPhase` (MFG_PHASE): each made frame as soon as it is done, in order (index 0 = t 0.25), before the
    /// completion; not called for a skipped or failed pair. Without the phase split all three arrive together.
    public func trySubmit4(prev: CVPixelBuffer, cur: CVPixelBuffer, onPhase: (@Sendable (Int, CVPixelBuffer) -> Void)? = nil,
                           completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) -> Admission {
        guard let p4 = pass4 else { completion(nil, Self.err("4x passes not built")); return .accepted }
        return submit(prev: prev, cur: cur, passes: p4, onPhase: onPhase, completion: completion)
    }

    /// Film mode (24 -> 60 FPS, init with film: true): one pair's work makes three frames, in t order. `odd` false (the
    /// gap after an even source frame): t = 0.4, 0.5, 0.8; `odd` true: t = 0.2, 0.5, 0.6. A 24 -> 60 caller shows the
    /// even source frame, then frames 0 and 2 of the even gap, then frames 0 and 2 of the odd gap (the odd source
    /// frame itself is never on screen: 60 / 24 = 2.5 output frames per source frame).
    public func trySubmitFilm(prev: CVPixelBuffer, cur: CVPixelBuffer, odd: Bool,
                              completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) -> Admission {
        guard let pf = passFilm else { completion(nil, Self.err("film passes not built")); return .accepted }
        return submit(prev: prev, cur: cur, passes: pf[odd ? 1 : 0], completion: completion)
    }

    /// Film 120 (24 -> 120 FPS, init with film120: true): five frames from one pair's work, t = 0.2, 0.4, 0.5, 0.6, 0.8
    /// in that order. A 24 -> 120 caller shows each source frame, then frames 0, 1, 3 and 4 (t = 0.5 is not on the
    /// 1/120 s grid; it is made because that pass does the pair work).
    public func trySubmitFilm120(prev: CVPixelBuffer, cur: CVPixelBuffer, completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) -> Admission {
        guard let pf = passFilm120 else { completion(nil, Self.err("film 120 passes not built")); return .accepted }
        return submit(prev: prev, cur: cur, passes: pf, completion: completion)
    }
    /// True when 4x phases are delivered one by one (`onPhase` before the completion).
    public var phasesSplit: Bool { pass4 != nil && Self.phaseSplit && !Self.profile && gridMid4.count == 2 }

    public static let busyError = NSError(domain: "Motion", code: 3, userInfo: [NSLocalizedDescriptionKey: "previous pair still running"])
    public static func isBusy(_ e: Error?) -> Bool { (e as NSError?).map { $0.domain == "Motion" && $0.code == 3 } ?? false }

    private func submit(prev: CVPixelBuffer, cur: CVPixelBuffer, passes: [TPass], onPhase: (@Sendable (Int, CVPixelBuffer) -> Void)? = nil,
                        completion: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) -> Admission {
        guard inflight.wait(timeout: .now()) == .success else { return .busy }
        let tIn = CACurrentMediaTime()
        let j = Job(prev: prev, cur: cur, passes: passes, done: completion)
        j.onPhase = onPhase; j.tIn = tIn
        // The slot is released only when the pair's work has really finished (GPU retired or never started).
        j.release = { [inflight] in inflight.signal() }
        owner.async { [self] in
            j.gen = generation
            let wd = watchdogMs
            owner.asyncAfter(deadline: .now() + .milliseconds(wd)) { [self] in
                guard !j.retired else { return }
                // Stuck pair: report the timeout now; the slot stays held until the work retires. The next pair
                // starts fresh (its seeds would come from fields this pair may not have finished).
                generation &+= 1; hasPrev = false; hudClear = true
                j.deliver(nil, NSError(domain: NSPOSIXErrorDomain, code: Int(ETIMEDOUT), userInfo: [NSLocalizedDescriptionKey: "pair timed out"]))
                // Still inside the VideoToolbox search well past the deadline: it may never answer (iPhone, 2026-12-01).
                // Free the slot and start a fresh search session instead of holding the engine for good.
                owner.asyncAfter(deadline: .now() + .milliseconds(Self.searchAbandonMs)) { [self] in
                    guard j.abandonIfSearching() else { return }
                    recoverSearch()
                    j.release()
                }
            }
            prepare(j, tIn)
        }
        return .accepted
    }

    /// First half of a pair (owner queue): validation, guides, both motion searches, output buffers and textures.
    private func prepare(_ j: Job, _ tIn: CFTimeInterval) {
        let prev = j.prev, cur = j.cur
        let fmt = CVPixelBufferGetPixelFormatType(cur)
        let tenBit = fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        // Both endpoints: same size, same format, two planes.
        guard started, let cache, let guidePool,
              [prev, cur].allSatisfy({ CVPixelBufferGetWidth($0) == size.width && CVPixelBufferGetHeight($0) == size.height
                  && CVPixelBufferGetPlaneCount($0) == 2 && CVPixelBufferGetPixelFormatType($0) == fmt }) else { return j.finish(nil, Self.err("unsupported frame")) }
        if outPool == nil || outFormat != fmt { outPool = Self.pool(fmt, size); outFormat = fmt }
        guard let outPool else { return j.finish(nil, Self.err("output pool")) }
        pairs &+= 1
        j.index = pairs - 1
        if pairs % 120 == 0 { CVMetalTextureCacheFlush(cache, 0) }   // drop stale plane textures (footprint)
        let yFmt: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm, cFmt: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm

        // Guides: reuse prev's when it was the last cur.
        guard let cmd0 = queue.makeCommandBuffer() else { return j.finish(nil, Self.err("command buffer")) }
        func makeGuide(_ pb: CVPixelBuffer) -> CVPixelBuffer? {
            var g: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, guidePool, &g)
            guard let g, let y = tex(j, pb, 0, yFmt), let gt = guideTex(j, g), let e = cmd0.makeComputeCommandEncoder() else { return nil }
            e.setTexture(y, index: 0); e.setTexture(gt, index: 1); var gp = Self.guidePow; e.setBytes(&gp, length: 4, index: 0)
            dispatch(e, psoGuide, guide)
            e.endEncoding()
            return g
        }
        let gA: CVPixelBuffer
        if let l = last, l.pb === prev { gA = l.guide } else if let g = makeGuide(prev) { gA = g } else { return j.finish(nil, Self.err("guide")) }
        guard let gB = makeGuide(cur) else { return j.finish(nil, Self.err("guide")) }
        last = (cur, gB)
        if Self.trace && Self.fieldDump != nil { j.gpbA = gA; j.gpbB = gB }
        let tg0 = CACurrentMediaTime()
        if Self.trace { Self.stageMs["cpu.pre", default: []].append((tg0 - tIn) * 1000) }

        // Once the guides are done, both motion searches run (concurrently); the pair continues on the owner queue
        // when they and the frame textures below are ready, on whichever side gets there last.
        let ses = session
        let ra = CVReadOnlyPixelBuffer(unsafeBuffer: gA), rb = CVReadOnlyPixelBuffer(unsafeBuffer: gB)
        cmd0.addCompletedHandler { [self] cb in
            let tg1 = CACurrentMediaTime()
            if Self.aiTrace { Self.aiMark(j.index, "guide.gpuS", cb.gpuStartTime); Self.aiMark(j.index, "guide.gpuE", cb.gpuEndTime); Self.aiMark(j.index, "guide.cb", tg1) }
            if let e = cb.error {                                    // never hand a failed guide to the motion search
                j.error = e
                if j.arrive() { owner.async { [self] in run(j) } }
                return
            }
            Task.detached(priority: .userInitiated) { [self] in
                // Fade guard (MFG_FADE): the A/B luma relation is measured while the searches run (off the critical
                // path). On a fade or an exposure change that is warped, the searches are redone with B's guide
                // normalized to A's brightness, zone by zone (fade pairs only).
                func plan() {
                    guard Self.fade else { return }
                    let ts = CACurrentMediaTime()
                    let p = Self.fadePlan(Self.lumaRelation(gA, gB))
                    if Self.trace { let d = (CACurrentMediaTime() - ts) * 1000; owner.async { Self.stageMs["cpu.fade", default: []].append(d) } }
                    j.fade = p
                    if Self.fadeLog && p.trigger { print("pair \(j.index) " + p.log) }
                }
                // vB's camera median and level (the anchored search's seed), here while A -> B may still run.
                var xs: [Float] = [], ys: [Float] = []
                func stats() { if let v = j.vB { let f = Self.fieldStats(v, &xs, &ys); j.fs = f; if Self.popOn { j.pan = Self.panShare(v, f.median) } } }
                func search(_ rb: CVReadOnlyPixelBuffer, first: Bool) async throws {
                    if !Self.bothVT {                                       // one search; A -> B candidates = -vB
                        async let fB = ses.motion(of: rb, comparedTo: ra)
                        if first { j.cut = Self.cutScore(gA, gB); plan() }  // while the search runs
                        let mb = try await fB
                        j.vB = mb.motionVector.withUnsafeBuffer { Self.ownedField($0) }
                        stats()
                    } else {
                        async let fB = ses.motion(of: rb, comparedTo: ra)   // B(p) ≈ A(p + vB)
                        async let fA = ses.motion(of: ra, comparedTo: rb)   // A(p) ≈ B(p + vA)
                        if first { j.cut = Self.cutScore(gA, gB); plan() }  // while the searches run
                        let mb = try await fB
                        j.vB = mb.motionVector.withUnsafeBuffer { Self.ownedField($0) }
                        stats()
                        let ma = try await fA
                        j.vA = ma.motionVector.withUnsafeBuffer { Self.ownedField($0) }
                    }
                }
                if Self.simHang == j.index { try? await Task.sleep(nanoseconds: 3_000_000_000) }   // bench: a search that hangs
                do {
                    try await search(rb, first: true)
                    if let p = j.fade, p.trigger && !p.whole && Self.fadeNorm, let gn = await normalizeGuide(gB, p) {
                        j.gbN = gn
                        try await search(CVReadOnlyPixelBuffer(unsafeBuffer: gn), first: false)
                    }
                } catch { j.error = error }
                let tm1 = CACurrentMediaTime()
                guard j.searchDone() else { return }                  // abandoned (recoverSearch): its slot is free already
                Self.aiMark(j.index, "vt.e", tm1)
                if Self.trace { Self.phase.append(((tg1 - tg0) * 1000, (tm1 - tg1) * 1000)) }
                if j.arrive() { owner.async { [self] in run(j) } }
            }
        }
        cmd0.commit()

        // While the guides and the motion search run: the output buffer and the plane textures.
        for _ in j.passes {
            var outPB: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, outPool, &outPB)
            guard let out = outPB, let y = tex(j, out, 0, yFmt), let c = tex(j, out, 1, cFmt) else { break }
            j.outs.append(out); j.yOs.append(y); j.cOs.append(c)
        }
        if j.outs.count == j.passes.count {
            j.ga = guideTex(j, gA); j.gb = guideTex(j, gB)
            j.yA = tex(j, prev, 0, yFmt); j.cA = tex(j, prev, 1, cFmt); j.yB = tex(j, cur, 0, yFmt); j.cB = tex(j, cur, 1, cFmt)
            // MFG_PRE: what does not need the motion fields runs on the GPU while VideoToolbox searches.
            if Self.preVT && !Self.profile && Self.splat && Self.grid > 1 { j.pre = encodePre(j) }
        }
        if j.arrive() { run(j) }
    }

    /// One pair in flight: its buffers, textures and the motion search results. `pending` counts the two halves
    /// (frame textures, motion search) still running. `finish` retires the pair (releases the engine slot) and
    /// delivers its result unless the watchdog already reported a timeout.
    private final class Job: @unchecked Sendable {
        let prev: CVPixelBuffer, cur: CVPixelBuffer
        let passes: [TPass]
        private let done: @Sendable ([CVPixelBuffer]?, Error?) -> Void
        var release: () -> Void = {}
        var gen: UInt64 = 0
        var keep: [CVMetalTexture] = []
        var vA: CVPixelBuffer?, vB: CVPixelBuffer?, error: Error?
        /// Camera median and motion level of vB, measured on the motion-search task as soon as vB is in.
        var fs: (median: SIMD2<Float>, level: Float)?
        /// Pop-up guard: the pair's camera pan share (with `fs`).
        var pan: Float = 0
        /// Hard-cut evidence from the guides (`cutScore`): (structure change, brightness-histogram distance).
        var cut = SIMD2<Float>(0, 0)
        var outs: [CVPixelBuffer] = []
        var yOs: [MTLTexture] = [], cOs: [MTLTexture] = []
        /// Admission time, the before-search command buffer ran (MFG_PRE), the pair's outcome and first error
        /// (set by the first completed command buffer), the per-phase delivery (MFG_PHASE).
        var tIn: CFTimeInterval = 0, pre = false, outcome: PairOutcome = .made, failed: Error?
        var onPhase: (@Sendable (Int, CVPixelBuffer) -> Void)?
        var ga, gb, yA, cA, yB, cB: MTLTexture?
        /// MFG_FIELDDUMP: the pair's index (0 = first pair since init) and its guide buffers.
        var index = 0
        var gpbA, gpbB: CVPixelBuffer?
        /// Fade guard: the pair's brightness plan (set before the motion search) and B's normalized guide, if any.
        var fade: FadePlan?
        var gbN: CVPixelBuffer?
        private var pending = 2, delivered = false, isRetired = false, searching = true, abandoned = false
        /// The motion search answered (false: the pair was abandoned meanwhile; drop its result).
        func searchDone() -> Bool { lock.lock(); defer { lock.unlock() }; searching = false; return !abandoned }
        /// Still waiting on VideoToolbox (no GPU work of this pair can be pending): retire it without its result.
        func abandonIfSearching() -> Bool {
            lock.lock(); defer { lock.unlock() }
            guard searching, !isRetired else { return false }
            abandoned = true; isRetired = true
            return true
        }
        private let lock = NSLock()
        init(prev: CVPixelBuffer, cur: CVPixelBuffer, passes: [TPass], done: @escaping @Sendable ([CVPixelBuffer]?, Error?) -> Void) {
            self.prev = prev; self.cur = cur; self.passes = passes; self.done = done
        }
        /// True for the side that completes the pair's preparation.
        func arrive() -> Bool { lock.lock(); defer { lock.unlock() }; pending -= 1; return pending == 0 }
        var retired: Bool { lock.lock(); defer { lock.unlock() }; return isRetired }
        /// The result to the caller, once (a late completion after a watchdog timeout is dropped).
        func deliver(_ pbs: [CVPixelBuffer]?, _ e: Error?) {
            lock.lock(); let first = !delivered; delivered = true; lock.unlock()
            if first { done(pbs, e) }
        }
        /// One made frame of a 4x pair, ahead of the completion (dropped once a result went out, e.g. a timeout).
        func phase(_ k: Int, _ pb: CVPixelBuffer) {
            lock.lock(); let live = !delivered; lock.unlock()
            if live { onPhase?(k, pb) }
        }
        /// The work is over: release the slot first (state is already published), then deliver.
        func finish(_ pbs: [CVPixelBuffer]?, _ e: Error?) {
            MotionFieldStage.aiMark(index, "out")
            lock.lock(); let r = !isRetired; isRetired = true; lock.unlock()
            if r { release() }
            deliver(pbs, e)
        }
    }
    private let inflight = DispatchSemaphore(value: 1)
    /// Serial owner of the pair state (last guide, temporal-seed parity, HUD buffers, generation, pools).
    private let owner = DispatchQueue(label: "motion.owner", qos: .userInteractive)
    private var generation: UInt64 = 0

    private func tex(_ j: Job, _ pb: CVPixelBuffer, _ plane: Int, _ f: MTLPixelFormat) -> MTLTexture? {
        var t: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, cache!, pb, nil, f, CVPixelBufferGetWidthOfPlane(pb, plane),
                                                  CVPixelBufferGetHeightOfPlane(pb, plane), plane, &t)
        guard let t else { return nil }
        j.keep.append(t)
        return CVMetalTextureGetTexture(t)
    }
    private func guideTex(_ j: Job, _ g: CVPixelBuffer) -> MTLTexture? {
        var t: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, cache!, g, nil, .r8Unorm, guide.width, guide.height, 0, &t)
        guard let t else { return nil }
        j.keep.append(t)
        return CVMetalTextureGetTexture(t)
    }

    /// Blit clears of a pair (splat buffers, subtitle bins, static-HUD state on a reset, the HUD-masked flag of the
    /// buffer this pair's selection writes).
    private func encodeFills(_ cmd: MTLCommandBuffer, _ j: Job, _ glyph: Bool) {
        guard let bl = cmd.makeBlitCommandEncoder() else { return }
        if Self.splat { for tp in j.passes { bl.fill(buffer: tp.spA, range: 0..<tp.spA.length, value: 0); bl.fill(buffer: tp.spB, range: 0..<tp.spB.length, value: 0) } }
        if glyph { bl.fill(buffer: gBins, range: 0..<gBins.length, value: 0); bl.fill(buffer: gAny, range: 0..<16, value: 0); bl.fill(buffer: gAny, range: 4..<8, value: 0xFF) }
        if hudClear { for b in hudS { bl.fill(buffer: b, range: 0..<b.length, value: 0) }; bl.fill(buffer: hudAny, range: 0..<16, value: 0) }
        else {
            bl.fill(buffer: hudAny, range: (1 - hudPar) * 4..<(2 - hudPar) * 4, value: 0)
            bl.fill(buffer: hudAny, range: (3 - hudPar) * 4..<(4 - hudPar) * 4, value: 0)     // minimap panel count
        }
        bl.endEncoding()
    }

    /// MFG_PRE: the pair work that does not need the motion fields, committed while VideoToolbox searches: the
    /// clears, the subtitle seed pre-test, and the anchored search's zero-vector and temporal-seed scores (the same
    /// arithmetic as the whole kernel; the after-search kernels read them back in the original candidate order).
    private func encodePre(_ j: Job) -> Bool {
        guard let ga = j.ga, let gb = j.gb, let yA = j.yA, let yB = j.yB, let cmd = queue.makeCommandBuffer() else { return false }
        let glyph = (Self.p3 & 2) != 0 && band.y > band.x
        encodeFills(cmd, j, glyph)
        guard let e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent) else { return false }
        if glyph {
            var bandRows = band, blkG = SIMD2<Float>(16, 16)
            e.setTexture(yA, index: 0); e.setTexture(yB, index: 1); e.setTexture(ga, index: 2); e.setTexture(gSeed, index: 3)
            e.setTexture(ga, index: 4); e.setTexture(gb, index: 5)
            e.setBuffer(gBins, offset: 0, index: 0); e.setBytes(&bandRows, length: 8, index: 1); e.setBytes(&blkG, length: 8, index: 2)
            e.setBuffer(gFlag, offset: 0, index: 3)
            dispatch(e, psoGSeedPre, Size(guide.width, Int(band.y - band.x)))
        }
        let po = 1 - par
        let G = Float(Self.grid)
        let sides: [(S: MTLTexture, D: MTLTexture, ps: MTLTexture, po: MTLTexture, k: Int)] =
            [(ga, gb, fAs[po], fBs[po], 0), (gb, ga, fBs[po], fAs[po], 1)].filter { !(Self.oneSide && $0.k == 0) }
        for sd in sides {
            var ap = AnchorParams(blk: SIMD2(16, 16), glob: .zero, lam: Self.lambda, step: 0, g: G)
            ap.temporal = hasPrev && Self.temporalSeed ? 1 : 0
            e.setTexture(sd.S, index: 0); e.setTexture(sd.D, index: 1); e.setTexture(sd.S, index: 2); e.setTexture(sd.S, index: 3)
            e.setTexture(fTmp, index: 4); e.setTexture(sd.ps, index: 5); e.setTexture(sd.po, index: 6)
            e.setBytes(&ap, length: MemoryLayout<AnchorParams>.stride, index: 0); e.setBuffer(aPre[sd.k], offset: 0, index: 1)
            let t = tg[ObjectIdentifier(psoAnchorPre)] ?? MTLSize(width: 16, height: 16, depth: 1)
            e.setThreadgroupMemoryLength((t.width * t.height * 22 * 4 + 15) / 16 * 16, index: 0)
            dispatch(e, psoAnchorPre, gridSize)
        }
        e.endEncoding()
        cmd.addCompletedHandler { cb in _ = j.keep; if Self.aiTrace { Self.aiMark(j.index, "pre.gpuS", cb.gpuStartTime); Self.aiMark(j.index, "pre.gpuE", cb.gpuEndTime) } }
        cmd.commit()
        return true
    }

    /// Completion order of a pair's command buffers (MFG_PHASE: one per phase): handler k runs after handler k - 1.
    private final class Steps: @unchecked Sendable {
        let s: [DispatchSemaphore]
        init(_ n: Int) { s = (0..<n).map { _ in DispatchSemaphore(value: 0) } }
        func wait(_ k: Int) { if k > 0 { _ = s[k - 1].wait(timeout: .now() + 2) } }
        func done(_ k: Int) { s[k].signal() }
    }

    /// Second half of a pair: both motion fields are in. Encodes and commits the GPU passes.
    private func run(_ j: Job) {
        let tm1 = CACurrentMediaTime()
        Self.aiMark(j.index, "in", j.tIn); Self.aiMark(j.index, "run", tm1)
        let prev = j.prev, cur = j.cur
        guard j.gen == generation else { return j.finish(nil, Self.err("stale pair")) }   // ended / timed out meanwhile
        guard let vBpb = j.vB else { return j.finish(nil, j.error ?? Self.err("motion")) }
        let vApb = j.vA
        guard j.outs.count == j.passes.count, let ga = j.ga, let gbRaw = j.gb,
              let vb = tex(j, vBpb, 0, .rg16Float), let va = vApb.flatMap({ tex(j, $0, 0, .rg16Float) }) ?? negField(vb.width, vb.height),
              let yA = j.yA, let cA = j.cA, let yB = j.yB, let cB = j.cB,
              var cmd = queue.makeCommandBuffer()
        else { return j.finish(nil, Self.err("textures")) }
        let glyph = (Self.p3 & 2) != 0 && band.y > band.x
        // Fade guard: B's normalized guide for every cost below (the long-term HUD means keep the raw one); the
        // before-search work used the raw guide, so it is redone here.
        let gbN = j.gbN.flatMap { guideTex(j, $0) }
        let gb = gbN ?? gbRaw
        let pre = j.pre && gbN == nil
        let fadePlan = j.fade.flatMap { $0.trigger || $0.staticOnly ? $0 : nil }
        let fadeWhole = fadePlan.map { $0.trigger && $0.whole && Self.fadeXF } ?? false
        let fadeW: [Float]? = fadeWhole ? nil : fadePlan.flatMap { ($0.staticOnly || Self.fadeBlend) && $0.anyBlend ? $0.w : nil }
        if !pre { encodeFills(cmd, j, glyph) }
        var hudOn: Int32 = Self.hud ? (Self.debugView == 1 ? (ProcessInfo.processInfo.environment["MFG_HUDDBG"] == "1" ? 3 : 2) : 1) : 0
        if hudClear { hudPairs = 0 }
        hudPairs += 1
        if hudOn != 0 && hudPairs < 48 { hudOn |= 4 }        // the long-term means are still settling: no evidence yet
        // One concurrent encoder: independent dispatches (the A and B sides) overlap, barriers mark the dependencies.
        guard var e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent) else { return j.finish(nil, Self.err("encoder")) }
        func barrier() { e.memoryBarrier(scope: [.textures, .buffers]) }
        let prof = Self.profile
        // Bench profiling (MFG_PROFILE=1): each stage in its own command buffer, GPU ms per stage.
        func cut(_ name: String) {
            guard prof else { return barrier() }
            e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            Self.stageMs[name, default: []].append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
            cmd = queue.makeCommandBuffer()!; e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        }
        /// A finished command buffer of this pair and the next one (MFG_SPLIT / MFG_PHASE).
        func nextBuffer() -> Bool {
            e.endEncoding()
            guard let c = queue.makeCommandBuffer(), let ne = c.makeComputeCommandEncoder(dispatchType: .concurrent) else { return false }
            cmd = c; e = ne
            return true
        }
        var early: MTLCommandBuffer?                       // MFG_SPLIT: the anchored search, committed at once
        if vApb == nil {
            e.setTexture(vb, index: 0); e.setTexture(va, index: 1)
            dispatch(e, psoNeg, Size(vb.width, vb.height))
            barrier()
        }
        memset(badCount.contents(), 0, 8)                     // bad (> 0.06) and poor (fading) cells
        var bandRows = band
        // Refiner (Motion AI): asked first, so a pair it takes leaves out what only this engine's warps read: the
        // subtitle guard (seeds, grouped mask, warp grids) goes to the deferred fallback warp buffer and the HUD means
        // update to a buffer committed once the pair is decided; neither feeds the selection or the grid fix.
        let np = j.passes.count
        let phased = np == 3 && j.passes[0].t == 0.25 && Self.phaseSplit && !prof && gridMid4.count == 2
        let aiPath = Self.splat && Self.grid > 1 && Self.fuse && Self.refinePasses == 0 && !Self.smooth && Self.debugView == 0
        var aiBegun = false, aiAsked = false, glyphDefer = false, emaDefer = false
        var aiIn: (ri: MotionRefineInputs, outs: [CVPixelBuffer])?
        func glyphSeedPass() {
            // Subtitle guard seeds (band rows only), concurrent with the anchored search: strokes in A and B, the
            // VideoToolbox field as the local world motion.
            var blkG = SIMD2<Float>(Float(guide.width) / Float(vb.width), Float(guide.height) / Float(vb.height))
            e.setTexture(yA, index: 0); e.setTexture(yB, index: 1); e.setTexture(vb, index: 2); e.setTexture(gSeed, index: 3)
            e.setTexture(ga, index: 4); e.setTexture(gb, index: 5)
            e.setBuffer(gBins, offset: 0, index: 0); e.setBytes(&bandRows, length: 8, index: 1); e.setBytes(&blkG, length: 8, index: 2)
            e.setBuffer(gFlag, offset: 0, index: 3)
            dispatch(e, pre ? psoGSeedPost : psoGSeed, Size(guide.width, Int(band.y - band.x)))
            if prof { cut("glyph") }
        }
        // The refiner's decision and the subtitle seeds: right after the anchored search's first buffer is committed
        // (MFG_SPLIT: the GPU starts the anchors before this CPU work), else here, before the anchors.
        func askAI() {
            guard !aiAsked else { return }
            aiAsked = true
            // Fade hysteresis: a fade pair arms the hold; the hold counts down on the pairs after it.
            let fadeOK: Bool
            (fadeOK, aiFadeHold) = Self.aiFadeStep(mode: Self.aiFadeMode, fadePair: fadePlan != nil, hold: aiFadeHold, holdN: Self.aiFadeHoldN)
            if !fadeOK { refiner?.fadeHeld(pair: j.index) }   // counted apart; an exclusive refiner's pair dissolves
            aiBegun = fadeOK && refiner?.begin(pair: j.index, device: device, width: size.width, height: size.height, phases: np,
                                     eligible: (np == 1 || (np >= 3 && gridMid4.count >= np - 1 && gridAlt4.count >= np - 1)) && !phased && aiPath && !prof
                                         && ((Self.trace ? Self.fieldDump : nil) == nil || Self.refineWhileDumping)) ?? false
            if aiBegun, let r = refiner {
                // The refiner's outputs and inputs; its pack's first part (everything but the anchor candidates) in a
                // buffer of its own now, on the GPU next to the anchored search.
                var os: [CVPixelBuffer] = [], ys: [MTLTexture] = [], cs: [MTLTexture] = []
                for _ in 0..<np {
                    var o: CVPixelBuffer?
                    if let pool = outPool { CVPixelBufferPoolCreatePixelBuffer(nil, pool, &o) }
                    guard let o, let yO = tex(j, o, 0, yA.pixelFormat), let cO = tex(j, o, 1, cA.pixelFormat) else { break }
                    os.append(o); ys.append(yO); cs.append(cO)
                }
                if os.count == np {
                    let reoG = Self.reorder && !prof && Self.splat && Self.fuse
                    let ri = MotionRefineInputs(yA: yA, cA: cA, yB: yB, cB: cB, yOs: ys, cOs: cs, va: va, vb: vb, fA: fA, fB: fB, gA: ga, gB: gb,
                                                hud: hudS[hudPar], hudOn: hudOn != 0, cells: gridSize, grid: Self.grid, guide: guide,
                                                glyphMask: glyph && reoG ? gMask : nil, glyphAny: glyph && reoG ? (Self.aiGlyphPrev ? gAnyCache : gAny) : nil, band: band,
                                                phases: j.passes.map(\.t))
                    aiIn = (ri, os)
                    if let c = queue.makeCommandBuffer(), r.encodeEarly(c, ri) {
                        if Self.aiTrace { let ix = j.index; c.addCompletedHandler { cb in Self.aiMark(ix, "pk1.gpuS", cb.gpuStartTime); Self.aiMark(ix, "pk1.gpuE", cb.gpuEndTime) } }
                        c.commit()
                    }
                } else { r.cancel(made: false); aiBegun = false }
            }
            glyphDefer = glyph && aiBegun && Self.reorder; emaDefer = aiBegun && Self.reorder && Self.hud
            if glyph && !glyphDefer { glyphSeedPass() }
        }
        let askLater = Self.splat && Self.splitCommit && !prof
        if !askLater { askAI() }
        if Self.trace { Self.lastField = Size(vb.width, vb.height) }
        var blk = SIMD2<Float>(Float(guide.width) / Float(vb.width), Float(guide.height) / Float(vb.height))   // guide px per vector cell
        let fs = j.fs ?? Self.fieldStats(vBpb, &medX, &medY)
        var glob = fs.median
        let pan: Float = !Self.popOn ? 0 : (j.fs != nil ? j.pan : Self.panShare(vBpb, glob))
        if Self.popOn && ProcessInfo.processInfo.environment["MFG_POPLOG"] == "1" { print(String(format: "popguard pair %d pan %.3f glob %.1f,%.1f", j.index, pan, glob.x, glob.y)) }
        // Bench (MFG_FIELDDUMP): guides and raw VideoToolbox fields now (CPU), GPU fields copied out in the encoding
        // order (each made frame's midpoint grid right after its selection, before a later phase reuses the scratch)
        // and written by the last completion. Off: nothing below runs and the encoding is unchanged.
        let dumpDir = Self.trace ? Self.fieldDump : nil
        var dumpBufs: [(path: String, buf: MTLBuffer)] = []
        if let dir = dumpDir {
            for (n, pb) in [("gA", j.gpbA), ("gB", j.gpbB), ("vB", Optional(vBpb)), ("vA", vApb)] {
                guard let pb else { continue }
                let g = n.hasPrefix("g")
                Self.dumpPlane(pb, bytesPerPx: g ? 1 : 4, to: String(format: "%@/%05d-%@-%dx%d.%@", dir, j.index, n,
                               CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb), g ? "u8" : "f16"))
            }
        }
        /// MFG_FIELDDUMP: an rgba16Float texture into a shared buffer (rows packed), in the command order.
        func dumpCopy(_ t: MTLTexture, _ name: String) {
            guard let dir = dumpDir, t.pixelFormat == .rgba16Float,
                  let b = device.makeBuffer(length: t.width * t.height * 8, options: .storageModeShared) else { return }
            e.endEncoding()
            if let bl = cmd.makeBlitCommandEncoder() {
                bl.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: t.width, height: t.height, depth: 1),
                        to: b, destinationOffset: 0, destinationBytesPerRow: t.width * 8, destinationBytesPerImage: t.width * t.height * 8)
                bl.endEncoding()
                dumpBufs.append((String(format: "%@/%05d-%@-%dx%d.h4", dir, j.index, name, t.width, t.height), b))
            }
            e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        }
        func dumpSel(_ tp: TPass, _ s: MTLTexture) {
            guard dumpDir != nil else { return }
            if dumpBufs.isEmpty && Self.splat { dumpCopy(fA, "fA"); dumpCopy(fB, "fB") }
            dumpCopy(s, tp.t == 0.5 ? "mid" : String(format: "mid%03d", Int((tp.t * 100).rounded())))
            // The static-HUD cell state the selection just wrote (float2 per grid cell, .y > 0.5 = masked).
            if tp.t == 0.5 && Self.hud, let dir = dumpDir {
                let n = gridSize.width * gridSize.height * 8
                guard let b = device.makeBuffer(length: n, options: .storageModeShared) else { return }
                e.endEncoding()
                if let bl = cmd.makeBlitCommandEncoder() {
                    bl.copy(from: hudS[1 - hudPar], sourceOffset: 0, to: b, destinationOffset: 0, size: n)
                    bl.endEncoding()
                    dumpBufs.append((String(format: "%@/%05d-hud-%dx%d.f2", dir, j.index, gridSize.width, gridSize.height), b))
                }
                e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
            }
        }
        // A still camera makes the whole scene "static": the HUD evidence holds until the picture moves again.
        if hudOn != 0 && fs.level < 1.5 { hudOn |= 8 }
        var opt = SIMD2<Int32>(Self.candRadius, Self.wideSAD)
        var lam = Self.lambda
        var G = Float(Self.grid)
        var splatSides: [(F: MTLTexture, sgn: Float)] = []
        if Self.splat {
            // Dense anchored fields A -> B and B -> A on the grid, propagated, splatted to the midpoint.
            // Ping-pong so that the last pass lands in F.
            let n = Self.anchorPasses
            let sides: [(S: MTLTexture, D: MTLTexture, vs: MTLTexture, vd: MTLTexture, F: MTLTexture, T: MTLTexture, g: SIMD2<Float>, sgn: Float, buf: MTLBuffer)] =
                [(ga, gb, va, vb, fA, fTmp, -glob, -1, splatA), (gb, ga, vb, va, fB, fTmpB, glob, 1, splatB)].filter { !(Self.oneSide && $0.sgn < 0) }
            for sd in sides {
                var ap = AnchorParams(blk: blk, glob: sd.g, lam: lam, step: 0, g: G)
                ap.temporal = hasPrev && Self.temporalSeed ? 1 : 0
                let po = 1 - par
                e.setTexture(sd.sgn < 0 ? fAs[po] : fBs[po], index: 5); e.setTexture(sd.sgn < 0 ? fBs[po] : fAs[po], index: 6)
                e.setTexture(sd.S, index: 0); e.setTexture(sd.D, index: 1); e.setTexture(sd.vs, index: 2); e.setTexture(sd.vd, index: 3)
                e.setTexture(n % 2 == 1 ? sd.T : sd.F, index: 4)
                e.setBytes(&ap, length: MemoryLayout<AnchorParams>.stride, index: 0); e.setBuffer(aPre[sd.sgn < 0 ? 0 : 1], offset: 0, index: 1)
                let t = tg[ObjectIdentifier(psoAnchor)] ?? MTLSize(width: 16, height: 16, depth: 1)
                e.setThreadgroupMemoryLength((t.width * t.height * 22 * 4 + 15) / 16 * 16, index: 0)
                dispatch(e, pre ? psoAnchorPost : psoAnchor, gridSize)
            }
            if Self.splitCommit && !prof {
                let c0 = cmd
                guard nextBuffer() else { return j.finish(nil, Self.err("command buffer")) }
                Self.aiMark(j.index, "early.commit")
                if Self.aiTrace { let ix = j.index; c0.addCompletedHandler { cb in Self.aiMark(ix, "anch.gpuS", cb.gpuStartTime); Self.aiMark(ix, "anch.gpuE", cb.gpuEndTime) } }
                c0.commit(); early = c0
                askAI()
            }
            for k in 0..<n {
                cut(k == 0 ? "anchor0" : "anchorP")
                for sd in sides {
                    var ap = AnchorParams(blk: blk, glob: sd.g, lam: lam, step: Self.propSteps[k % Self.propSteps.count], g: G)
                    let src = (n - k) % 2 == 1 ? sd.T : sd.F, dst = src === sd.T ? sd.F : sd.T
                    e.setTexture(sd.S, index: 0); e.setTexture(sd.D, index: 1); e.setTexture(src, index: 2); e.setTexture(dst, index: 3)
                    e.setBytes(&ap, length: MemoryLayout<AnchorParams>.stride, index: 0)
                    dispatch(e, psoAnchorProp, gridSize)
                }
            }
            cut(n == 0 ? "anchor0" : "anchorP")
            splatSides = sides.map { ($0.F, $0.sgn) }
        }
        askAI()
        var fb = Self.fallback
        func splatPass(_ tp: TPass) {
            for sd in splatSides {
                var spp = SIMD4<Float>(glob.x, glob.y, sd.sgn, Self.splatMaxCost)
                e.setTexture(sd.F, index: 0); e.setBuffer(sd.sgn < 0 ? tp.spA : tp.spB, offset: 0, index: 0); e.setBytes(&spp, length: 16, index: 1)
                e.setBytes(&G, length: 4, index: 2)
                e.setTexture(sd.F === fA ? fB : fA, index: 1)
                e.setBuffer(hudS[hudPar], offset: 0, index: 3); e.setBytes(&hudOn, length: 4, index: 4)
                e.setBuffer(hudAny, offset: hudPar * 4, index: 5); e.setBuffer(gAny, offset: 12, index: 8)
                dispatch(e, tp.splat, gridSize)
            }
            cut("splat")
        }
        // 4x (MFG_SPLAT3): both fields splatted to all three phases in one traversal each.
        func splat3Pass(_ ps: [TPass], _ k3: MTLComputePipelineState) {
            for sd in splatSides {
                var spp = SIMD4<Float>(glob.x, glob.y, sd.sgn, Self.splatMaxCost)
                e.setTexture(sd.F, index: 0); e.setBytes(&spp, length: 16, index: 1); e.setBytes(&G, length: 4, index: 2)
                e.setTexture(sd.F === fA ? fB : fA, index: 1)
                e.setBuffer(hudS[hudPar], offset: 0, index: 3); e.setBytes(&hudOn, length: 4, index: 4)
                e.setBuffer(hudAny, offset: hudPar * 4, index: 5)
                for (i, ix) in [0, 6, 7].enumerated() { e.setBuffer(sd.sgn < 0 ? ps[i].spA : ps[i].spB, offset: 0, index: ix) }
                e.setBuffer(gAny, offset: 12, index: 8)
                dispatch(e, k3, gridSize)
            }
            cut("splat")
        }
        /// Selection (and grid fix) of one made frame into the grid scratch gm / gx; returns the field the warp reads.
        func selectPass(_ tp: TPass, _ gm: MTLTexture, _ gx: MTLTexture, alt: MTLTexture? = nil, after: (() -> Void)? = nil) -> MTLTexture {
            let selSize = Self.splat ? gridSize : guide
            var selOut = Self.splat && Self.grid > 1 ? gm : midTex
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(vb, index: 2); e.setTexture(va, index: 3)
            e.setTexture(selOut, index: 4)
            e.setBytes(&blk, length: 8, index: 0)
            e.setBuffer(badCount, offset: 0, index: 1)
            var spOn = SIMD4<Float>(Self.splat ? 1 : 0, pan, Self.splat ? G : 1, Self.splatHard)
            e.setTexture(fA, index: 5); e.setTexture(fB, index: 6)
            e.setBuffer(tp.spA, offset: 0, index: 5); e.setBuffer(tp.spB, offset: 0, index: 6); e.setBytes(&spOn, length: 16, index: 7)
            e.setBytes(&glob, length: 8, index: 2)
            e.setBytes(&opt, length: 8, index: 3)
            e.setBytes(&lam, length: 4, index: 4)
            e.setBuffer(hudS[hudPar], offset: 0, index: 8); e.setBuffer(hudS[1 - hudPar], offset: 0, index: 9); e.setBytes(&hudOn, length: 4, index: 10)
            e.setBuffer(emaBuf, offset: 0, index: 11)
            e.setBuffer(hudAny, offset: hudPar * 4, index: 12); e.setBuffer(hudAny, offset: (1 - hudPar) * 4, index: 13)
            e.setTexture(alt ?? gridAlt, index: 7)
            dispatch(e, pan >= Self.popS ? (tp.selectPop ?? tp.select) : tp.select, selSize)
            if selOut === gm && ((Self.p2 & 64) != 0 || (Self.p3 & 8) != 0) {
                cut("select")
                after?()
                var th = SIMD2<Float>(Self.holeCost, 0.06)
                e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(gm, index: 2); e.setTexture(gx, index: 3)
                e.setTexture(fA, index: 4); e.setTexture(fB, index: 5)
                e.setBytes(&G, length: 4, index: 0); e.setBuffer(hudS[hudPar], offset: 0, index: 1); e.setBytes(&hudOn, length: 4, index: 2)
                e.setBytes(&th, length: 8, index: 3); e.setBuffer(hudAny, offset: hudPar * 4, index: 4)
                dispatch(e, tp.gridFix, gridSize)
                selOut = gx
            } else if let after { barrier(); after() }
            return selOut
        }
        /// Previous-mask mode: the glyph found flag into the CPU-visible copy the next pair's hold reads (own blit).
        func cacheGlyphFlag(_ c: MTLCommandBuffer) {
            guard let b = c.makeBlitCommandEncoder() else { return }
            b.copy(from: gAny, sourceOffset: 0, to: gAnyCache, destinationOffset: 0, size: 16)
            b.endEncoding()
        }
        func gfinalPass() {                              // grouped, grown glyph mask (seeds written long before)
            e.setTexture(yA, index: 0); e.setTexture(yB, index: 1); e.setTexture(gSeed, index: 2); e.setTexture(gMask, index: 3)
            e.setBuffer(gBins, offset: 0, index: 0); e.setBytes(&bandRows, length: 8, index: 1); e.setBuffer(gAny, offset: 0, index: 2)
            dispatch(e, psoGFinal, Size(guide.width, Int(band.y - band.x)))
            if prof { cut("gfinal") }
        }
        // The warp's row split: rows that cannot reach the subtitle band run the plain kernel. With MFG_REACH the
        // whole frame goes through the indirect grids (the reach is only known on the GPU).
        let wsplit = glyph ? (Self.measReach ? 0 : max(0, min(guide.height, Int(band.x) - 48))) : guide.height
        var argsDone = false
        func gargsPass() {
            let t = tg[ObjectIdentifier(j.passes[0].upwarp)] ?? MTLSize(width: 16, height: 16, depth: 1)
            var n = SIMD4<UInt32>(UInt32((guide.width + t.width - 1) / t.width), UInt32(t.height), UInt32(wsplit), UInt32(guide.height))
            // VideoToolbox candidates' largest |dy| (1/16 guide px) and the largest phase share (1/16).
            let share = j.passes.map { max($0.t, 1 - $0.t) }.max() ?? 0.5                 // 0.5 -> 8, 0.75 -> 12, 0.8 -> 13
            var rr = SIMD2<UInt32>(UInt32((max(Self.maxAbsY(vBpb), vApb.map(Self.maxAbsY) ?? 0) * 16).rounded(.up)), UInt32((share * 16).rounded(.up)))
            e.setComputePipelineState(psoGArgs)
            e.setBuffer(gAny, offset: 0, index: 0); e.setBuffer(gArgs, offset: 0, index: 1); e.setBytes(&n, length: 16, index: 2)
            e.setBytes(&rr, length: 8, index: 3)
            e.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        }
        func emaPass() {
            // After the selection (it read the mean of the previous pairs): fold the newer frame in, ~1 s time constant.
            var rate: Float = hudClear ? 1 : 1.0 / 32
            e.setTexture(gbRaw, index: 0); e.setBuffer(emaBuf, offset: 0, index: 0); e.setBytes(&rate, length: 4, index: 1)
            dispatch(e, psoEma, guide)
        }
        // An exclusive refiner (Motion AI's LayeredMix refiner): this engine shows no warp of its
        // own. Every made frame it would warp (a pair the refiner declined, or the deferred buffer of a pair whose
        // refined frames are late or failed) is the plain dissolve (1 - t)·A + t·B instead; cuts still repeat A.
        let dissolveOnly = refiner?.exclusive ?? false
        func dissolvePass(_ pi: Int, _ tp: TPass) {
            let yO = j.yOs[pi], cO = j.cOs[pi]
            e.setTexture(yA, index: 0); e.setTexture(yB, index: 1); e.setTexture(yA, index: 2); e.setTexture(yO, index: 3)
            e.setTexture(cA, index: 4); e.setTexture(cB, index: 5); e.setTexture(cA, index: 6); e.setTexture(cO, index: 7)
            var fp = SIMD4<Float>(tp.t, Self.quant10 && yO.pixelFormat == .r16Unorm ? 1 : 0, 1, 0)
            var w: [Float] = [0]
            var z = SIMD4<UInt32>(UInt32(FadePlan.zx), UInt32(FadePlan.zy), UInt32(cO.width), UInt32(cO.height))
            e.setBytes(&fp, length: 16, index: 0); e.setBytes(&w, length: 4, index: 1); e.setBytes(&z, length: 16, index: 2)
            dispatch(e, psoFadeMix, Size(cO.width, cO.height))
        }
        func warpPass(_ pi: Int, _ tp: TPass, _ selOut: MTLTexture, alt: MTLTexture? = nil) {
        if dissolveOnly { return dissolvePass(pi, tp) }
        let yO = j.yOs[pi], cO = j.cOs[pi]
        let fused = Self.fuse && selOut !== midTex && Self.refinePasses == 0 && !Self.smooth && Self.debugView == 0
        if fused {
            cut(selOut === gridFix ? "gridfix" : "select")
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(selOut, index: 2)
            e.setTexture(yA, index: 3); e.setTexture(yB, index: 4); e.setTexture(yO, index: 5)
            e.setTexture(cA, index: 6); e.setTexture(cB, index: 7); e.setTexture(cO, index: 8)
            e.setBytes(&G, length: 4, index: 0); e.setBytes(&fb, length: 8, index: 1)
            e.setTexture(gMask, index: 9); e.setTexture(alt ?? gridAlt, index: 11)
            var bandUse = glyph ? band : SIMD2<Int32>(0, 0)
            e.setBytes(&bandUse, length: 8, index: 2)
            var rt = Self.rtMode
            e.setBytes(&rt, length: 4, index: 3); e.setBuffer(gAny, offset: 0, index: 4)
            var q10: Int32 = Self.quant10 && yO.pixelFormat == .r16Unorm ? 1 : 0; e.setBytes(&q10, length: 4, index: 6)
            // Rows whose warp cannot reach the subtitle band (more than 48 guide px above it) run a copy of the
            // kernel compiled without the glyph code: its registers and lookups cost about 0.8 ms over the frame.
            let split = wsplit
            var off: Int32 = 0
            if split > 0 {
                e.setBytes(&off, length: 4, index: 5)
                dispatch(e, tp.upwarpNG, Size(guide.width, split))
            }
            if split < guide.height {
                off = Int32(split); e.setBytes(&off, length: 4, index: 5)
                if glyph {
                    // The band rows run the glyph kernel only when this pair found a glyph (anyG); otherwise the
                    // same rows run the plain copy. gargs writes both indirect grids (one of them empty).
                    let t = tg[ObjectIdentifier(tp.upwarp)] ?? MTLSize(width: 16, height: 16, depth: 1)
                    if !argsDone { gargsPass(); barrier() }
                    e.setBytes(&G, length: 4, index: 0); e.setBytes(&fb, length: 8, index: 1); e.setBytes(&bandUse, length: 8, index: 2)
                    e.setComputePipelineState(tp.upwarp)
                    e.setBuffer(gArgs, offset: 36, index: 5)
                    e.dispatchThreadgroups(indirectBuffer: gArgs, indirectBufferOffset: 0, threadsPerThreadgroup: t)
                    e.setComputePipelineState(tp.upwarpNG)
                    e.setBuffer(gArgs, offset: 40, index: 5)
                    e.dispatchThreadgroups(indirectBuffer: gArgs, indirectBufferOffset: 12, threadsPerThreadgroup: t)
                    e.setBuffer(gArgs, offset: 44, index: 5)
                    e.dispatchThreadgroups(indirectBuffer: gArgs, indirectBufferOffset: 24, threadsPerThreadgroup: t)
                } else {
                    dispatch(e, tp.upwarp, Size(guide.width, guide.height - split))
                }
            }
        } else if selOut !== midTex {
            cut(selOut === gridFix ? "gridfix" : "select")
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(selOut, index: 2); e.setTexture(midTex, index: 3)
            e.setBytes(&G, length: 4, index: 0)
            dispatch(e, psoUpsample, guide)
        }
        if !fused {
        cut("upsample")
        var field = midTex, spare = smoothTex
        for k in 0..<Self.refinePasses {
            var step = Int32([8, 4, 2, 1][k % 4])
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(field, index: 2); e.setTexture(spare, index: 3)
            e.setBytes(&step, length: 4, index: 0); e.setBytes(&lam, length: 4, index: 1); e.setBytes(&opt, length: 8, index: 2)
            dispatch(e, psoRefine, guide)
            swap(&field, &spare)
            barrier()
        }
        if Self.smooth {
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(field, index: 2); e.setTexture(spare, index: 3)
            dispatch(e, psoSmooth, guide)
            swap(&field, &spare)
        }
        cut("smooth")
        e.setTexture(yA, index: 0); e.setTexture(yB, index: 1); e.setTexture(Self.debugView == 5 ? fA : Self.debugView == 6 ? fB : field, index: 2); e.setTexture(yO, index: 3)
        var dbg = Self.debugView >= 5 ? 5 : Self.debugView
        e.setBytes(&dbg, length: 4, index: 0)
        e.setBytes(&fb, length: 8, index: 1)
        dispatch(e, psoWarpY, size)
        e.setTexture(cA, index: 0); e.setTexture(cB, index: 1); e.setTexture(field, index: 2); e.setTexture(cO, index: 3)
        dispatch(e, psoWarpC, guide)
        }
        }   // warpPass

        /// Fade guard: the whole made frame becomes the cross-fade (1 - t)·A + t·B, or the zones that changed apart
        /// from the global brightness relation (a HUD fading in, a local exposure jump) blend toward it.
        func fadeMixPass(_ pi: Int, _ tp: TPass) {
            guard fadeWhole || fadeW != nil, fadePlan != nil, !dissolveOnly else { return }
            let yO = j.yOs[pi], cO = j.cOs[pi]
            var srcY = yO, srcC = cO
            // The cross-fade over the whole frame (also a static picture with every zone static): no copy of the warp.
            let mixWhole = fadeWhole || (fadeW?.allSatisfy { $0 >= 1 } ?? false)
            if mixWhole { barrier() } else {
                if fadeScratch == nil || fadeScratch!.y.pixelFormat != yO.pixelFormat {
                    let dy = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: yO.pixelFormat, width: yO.width, height: yO.height, mipmapped: false)
                    let dc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: cO.pixelFormat, width: cO.width, height: cO.height, mipmapped: false)
                    dy.usage = [.shaderRead]; dc.usage = [.shaderRead]; dy.storageMode = .private; dc.storageMode = .private
                    if let ty = device.makeTexture(descriptor: dy), let tc = device.makeTexture(descriptor: dc) { fadeScratch = (ty, tc) }
                }
                guard let sc = fadeScratch else { return }
                e.endEncoding()
                if let bl = cmd.makeBlitCommandEncoder() { bl.copy(from: yO, to: sc.y); bl.copy(from: cO, to: sc.c); bl.endEncoding() }
                e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
                srcY = sc.y; srcC = sc.c
            }
            e.setTexture(yA, index: 0); e.setTexture(yB, index: 1); e.setTexture(srcY, index: 2); e.setTexture(yO, index: 3)
            e.setTexture(cA, index: 4); e.setTexture(cB, index: 5); e.setTexture(srcC, index: 6); e.setTexture(cO, index: 7)
            var fp = SIMD4<Float>(tp.t, Self.quant10 && yO.pixelFormat == .r16Unorm ? 1 : 0, mixWhole ? 1 : 0, 0)
            var w = fadeW ?? [0]
            var z = SIMD4<UInt32>(UInt32(FadePlan.zx), UInt32(FadePlan.zy), UInt32(cO.width), UInt32(cO.height))
            e.setBytes(&fp, length: 16, index: 0); e.setBytes(&w, length: w.count * 4, index: 1); e.setBytes(&z, length: 16, index: 2)
            dispatch(e, psoFadeMix, Size(cO.width, cO.height))
        }

        // The made frames. 60 FPS: t = 0.5 alone. 4x: 0.25, 0.5, 0.75 in that order, one command buffer for all;
        // with MFG_PHASE one command buffer per phase, t = 0.25 first: the midpoint's selection runs first (its bad /
        // poor counts decide a cut or a rejected pair before any phase is shown), then 0.25 is selected and warped
        // and delivered while 0.5 and 0.75 are still on the GPU.
        var segs: [MTLCommandBuffer] = [], segPhases: [[Int]] = []
        // MFG_REORDER: gfinal next to the splat, gargs and the means update next to the grid fix (no extra barriers).
        let reo = Self.reorder && !prof && Self.splat && Self.fuse
        var emaDone = false
        if reo && glyph && !glyphDefer { gfinalPass() }
        func afterSel(_ last: Bool) -> (() -> Void)? {
            guard reo else { return nil }
            return {
                if glyph && !argsDone && !glyphDefer { gargsPass(); argsDone = true }
                if last && Self.hud && !emaDefer { emaPass(); emaDone = true }
            }
        }
        // Refiner (Motion AI; 60 FPS and fused 4x pairs, no fade guard, not profiling or dumping): its pack right after
        // the first splat, when the fields are final, in a command buffer of its own committed at once; its ANE
        // prediction then runs while this engine's selections and grid fixes are on the GPU. After each grid fix the
        // refiner copies this engine's midpoint grid (`encodeMid`, its own encoder), and this engine's warps go to a
        // deferred buffer (`deferred`) that is only committed when the refiner's frames do not come (late, failed):
        // this engine's frames stay the per-pair fallback without costing GPU time on the pairs the refiner covers.
        var refining: MotionPairRefiner?, refOuts: [CVPixelBuffer] = []
        /// The refiner gave the pair up before its pack went out: the deferred work runs inline after all (the
        /// subtitle guard's inputs are untouched; its mask is read by the warp only).
        func undefer() {
            if glyphDefer { barrier(); glyphSeedPass(); barrier(); gfinalPass() }
            glyphDefer = false; emaDefer = false
        }
        func refinerPass() -> Bool {
            guard aiBegun, let r = refiner, let (ri, os) = aiIn else { return true }
            // The pack (its anchor part, or all of it) in its own encoder at the end of this buffer (committed at once,
            // the ANE starts when it retires).
            e.endEncoding()
            if Self.aiPackOwn {
                // Profile (MFG_AI_PACKOWN): the anchors' propagation committed alone, the pack in a buffer of its own.
                if Self.aiTrace { let ix = j.index; cmd.addCompletedHandler { cb in Self.aiMark(ix, "prop.gpuS", cb.gpuStartTime); Self.aiMark(ix, "prop.gpuE", cb.gpuEndTime) } }
                cmd.commit()
                if Self.aiPackWait { cmd.waitUntilCompleted() }
                guard let c = queue.makeCommandBuffer() else { r.cancel(made: false); return false }
                cmd = c
            }
            guard r.encode(cmd, ri) else {
                guard let ne = cmd.makeComputeCommandEncoder(dispatchType: .concurrent) else { return false }
                e = ne; undefer(); return true
            }
            let c0 = cmd
            guard let c = queue.makeCommandBuffer(), let ne = c.makeComputeCommandEncoder(dispatchType: .concurrent) else { r.cancel(made: false); return false }
            cmd = c; e = ne
            r.attach(c0, pair: j.index)
            Self.aiMark(j.index, "pack.commit")
            if Self.aiTrace { let ix = j.index; c0.addCompletedHandler { cb in Self.aiMark(ix, "pack.gpuS", cb.gpuStartTime); Self.aiMark(ix, "pack.gpuE", cb.gpuEndTime) } }
            c0.commit()
            if Self.aiPackWait { c0.waitUntilCompleted() }
            refining = r; refOuts = os
            return true
        }
        var deferred: [(pi: Int, tp: TPass, s: MTLTexture, alt: MTLTexture?)] = [], deferredWarp: MTLCommandBuffer?
        var midLater: [(pi: Int, s: MTLTexture)] = []
        if Self.splat && np == 3 && Self.splat3, let k3 = psoSplat3 { splat3Pass(j.passes, k3) }
        let splatEach = Self.splat && !(np == 3 && Self.splat3 && psoSplat3 != nil)
        let midIndex = j.passes.firstIndex { $0.t == 0.5 } ?? 0
        if phased {
            if splatEach { for tp in j.passes { splatPass(tp) } }
            let s1 = selectPass(j.passes[1], gridMid, gridFix, after: afterSel(false))
            dumpSel(j.passes[1], s1)
            if glyph && !reo { gfinalPass() }
            barrier()
            let s0 = selectPass(j.passes[0], gridMid4[0], gridFix4[0])
            dumpSel(j.passes[0], s0)
            warpPass(0, j.passes[0], s0); fadeMixPass(0, j.passes[0])
            segs.append(cmd); segPhases.append([0])
            guard nextBuffer() else { return j.finish(nil, Self.err("command buffer")) }
            warpPass(1, j.passes[1], s1); fadeMixPass(1, j.passes[1])
            segs.append(cmd); segPhases.append([1])
            guard nextBuffer() else { return j.finish(nil, Self.err("command buffer")) }
            let s2 = selectPass(j.passes[2], gridMid4[1], gridFix4[1], after: afterSel(true))
            dumpSel(j.passes[2], s2)
            warpPass(2, j.passes[2], s2); fadeMixPass(2, j.passes[2])
        } else {
            for (pi, tp) in j.passes.enumerated() {
                if pi > 0 { barrier() }
                // The refiner's pack first: it reads the fields, not the splat, so the first splat (next buffer) can
                // overlap it on the GPU and the ANE starts one splat earlier.
                if pi == 0 && refiner != nil { guard refinerPass() else { return j.finish(nil, Self.err("command buffer")) } }
                if splatEach { splatPass(tp) }
                // With the refiner at 4x each phase keeps its own grid scratch until the deferred warps (t = 0.5 the
                // engine's own, as MFG_PHASE does).
                let own = refining != nil && np >= 3 && tp.t != 0.5
                let slot = pi < midIndex ? pi : pi - 1                      // 4x / film: 0 -> 0, 2 -> 1; film 120: 0, 1, -, 2, 3
                let gs = own ? (gridMid4[slot], gridFix4[slot], gridAlt4[slot]) : (gridMid, gridFix, gridAlt)
                let s = selectPass(tp, gs.0, gs.1, alt: gs.2, after: afterSel(pi == np - 1))
                if glyph && pi == 0 && !reo { gfinalPass() }
                dumpSel(tp, s)
                if let r = refining, Self.aiPrepSplit && np == 1 {
                    midLater.append((pi, s))
                    deferred.append((pi, tp, s, gs.2))
                } else if let r = refining {
                    e.endEncoding()
                    r.encodeMid(cmd, phase: pi, mid: s, last: pi == np - 1)
                    guard let ne = cmd.makeComputeCommandEncoder(dispatchType: .concurrent) else { r.cancel(made: false); return j.finish(nil, Self.err("encoder")) }
                    e = ne
                    deferred.append((pi, tp, s, gs.2))
                } else {
                    warpPass(pi, tp, s); fadeMixPass(pi, tp)
                }
            }
        }
        var emaLater: MTLCommandBuffer?
        if emaDefer && refining != nil && !emaDone {
            // The HUD means update of a pair the refiner took: its own buffer, committed when the pair is decided
            // (before the slot is released, so the next pair's selection reads it).
            let main = cmd, me = e
            guard let c = queue.makeCommandBuffer(), let ce = c.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                refining?.cancel(made: false); return j.finish(nil, Self.err("command buffer"))
            }
            cmd = c; e = ce
            emaPass()
            e.endEncoding()
            cmd = main; e = me
            emaLater = c; emaDone = true
        }
        if Self.hud && !emaDone {
            barrier()
            emaPass()
        }
        hudClear = false
        if prof { cut("warp") }
        e.endEncoding()
        // Previous-mask mode: a mask made in this pair's own buffers hands its found flag to the next pair's hold.
        if Self.aiGlyphPrev && glyph && !glyphDefer { cacheGlyphFlag(cmd) }
        segs.append(cmd); segPhases.append(phased ? [2] : Array(0..<np))
        var prepBuf: MTLCommandBuffer?
        if let r = refining, !midLater.isEmpty, let c = queue.makeCommandBuffer() {
            // MFG_AI_PREPSPLIT (profile): the refiner's grid copy and lists in a buffer of their own after the selections.
            for m in midLater { r.encodeMid(c, phase: m.pi, mid: m.s, last: m.pi == np - 1) }
            if Self.aiTrace { let ix = j.index; c.addCompletedHandler { cb in Self.aiMark(ix, "prep.gpuS", cb.gpuStartTime); Self.aiMark(ix, "prep.gpuE", cb.gpuEndTime) } }
            prepBuf = c
        }
        var glyphBuf: MTLCommandBuffer?, glyphLater: MTLCommandBuffer?
        if glyphDefer, refining != nil, Self.aiGlyphPrev, let g = queue.makeCommandBuffer(), let ge = g.makeComputeCommandEncoder(dispatchType: .concurrent) {
            // Previous-mask mode: this pair's mask for the next pair's hold, committed once this pair's AI frames are
            // out (a fallback makes it in the deferred buffer instead).
            let main = cmd
            cmd = g; e = ge
            glyphSeedPass(); barrier(); gfinalPass()
            e.endEncoding()
            cacheGlyphFlag(g)
            cmd = main
            if Self.aiTrace { let ix = j.index; g.addCompletedHandler { cb in Self.aiMark(ix, "glyph.gpuS", cb.gpuStartTime); Self.aiMark(ix, "glyph.gpuE", cb.gpuEndTime) } }
            glyphLater = g
        } else if glyphDefer, let r = refining, Self.aiGlyphHold {
            // Subtitle guard of a refined pair: seeds and grouped mask in a buffer of their own after the selections
            // (the GPU does it while the ANE predicts), signalled for the refiner's hold pass.
            let main = cmd
            guard let g = queue.makeCommandBuffer(), let ge = g.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                r.cancel(made: false); return j.finish(nil, Self.err("command buffer"))
            }
            cmd = g; e = ge
            glyphSeedPass(); barrier(); gfinalPass()
            e.endEncoding()
            cmd = main
            r.encodeGlyph(g)
            if Self.aiTrace { let ix = j.index; g.addCompletedHandler { cb in Self.aiMark(ix, "glyph.gpuS", cb.gpuStartTime); Self.aiMark(ix, "glyph.gpuE", cb.gpuEndTime) } }
            glyphBuf = g; glyphDefer = false
        }
        if !deferred.isEmpty {
            // This engine's warps of a refined pair: encoded now (their inputs stay untouched until the pair retires),
            // committed only if the refiner's frames do not come.
            let main = cmd
            Self.aiMark(j.index, "w.enc0")
            defer { Self.aiMark(j.index, "w.enc1") }
            guard let w = queue.makeCommandBuffer(), let we = w.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                refining?.cancel(made: false); return j.finish(nil, Self.err("command buffer"))
            }
            cmd = w; e = we
            // (A dissolve reads no glyph mask: the subtitle guard runs here only to hand its flag to the next pair.)
            if glyphDefer && (!dissolveOnly || Self.aiGlyphPrev) { glyphSeedPass(); barrier(); gfinalPass(); barrier() }
            for d in deferred { warpPass(d.pi, d.tp, d.s, alt: d.alt); fadeMixPass(d.pi, d.tp) }
            e.endEncoding()
            if Self.aiGlyphPrev && glyphDefer { cacheGlyphFlag(w) }
            cmd = main
            deferredWarp = w
        }
        let total = Float(Self.splat ? gridSize.width * gridSize.height : guide.width * guide.height), counter = badCount
        let tc = CACurrentMediaTime()
        if Self.trace { Self.stageMs["cpu.post", default: []].append((tc - tm1) * 1000) }
        // Pair state moves on before the commit: the completion releases the slot, and the next pair must see it.
        if Self.splat { par = 1 - par; hasPrev = true }
        hudPar = 1 - hudPar

        let first = early ?? segs[0], steps = Steps(segs.count), tIn = j.tIn
        for (k, seg) in segs.enumerated() {
            let last = k == segs.count - 1, phases = segPhases[k]
            seg.addCompletedHandler { [self] cb in
                if Self.aiTrace { Self.aiMark(j.index, "main\(k).gpuS", cb.gpuStartTime); Self.aiMark(j.index, "main\(k).gpuE", cb.gpuEndTime); Self.aiMark(j.index, "main\(k).cb") }
                steps.wait(k)
                defer { steps.done(k) }
                _ = j.keep
                if j.failed == nil, let err = cb.error ?? (k == 0 ? early?.error : nil) { j.failed = err }
                if k == 0 && j.failed == nil {
                    let cnt = counter.contents().assumingMemoryBound(to: UInt32.self)
                    let bad = Float(cnt[0]) / total, poor = Float(cnt[1]) / total
                    j.outcome = Self.classify(bad: bad, poor: poor, cut: j.cut)
                    // A fade pair's cross-fade is clean even where nothing matched, and a fade to or from a flat
                    // picture (black, grey) reads as a hard cut but is a fade; any other hard cut still repeats A.
                    if fadeWhole && (j.outcome == .rejected || (j.outcome == .cut && fadePlan?.flat == true)) { j.outcome = .made }
                    if Self.cutLog { print(String(format: "pair %d bad %.4f poor %.4f struct %.3f hist %.3f -> %@", pairs, bad, poor, j.cut.x, j.cut.y, "\(j.outcome)")) }
                }
                let outcome = j.outcome
                if j.failed == nil && !(Self.rejectSkips && outcome == .rejected) {
                    // A refined pair's made frames are only written later (refiner or deferred warp): nothing per phase.
                    for p in phases where !(deferredWarp != nil && outcome == .made) {
                        let o = j.outs[p]
                        // A hard cut (or nothing reliable to interpolate): every made frame of the pair is a clean copy of A.
                        if outcome != .made && !Self.copyPlanes(from: prev, to: o) { j.failed = Self.err("copy"); break }
                        CVBufferPropagateAttachments(cur, o)
                        if Self.trace && p == 0 { Self.stageMs["phase0", default: []].append((CACurrentMediaTime() - tIn) * 1000) }
                        j.phase(p, o)
                    }
                }
                guard last else { return }
                let refinePath = j.failed == nil && outcome == .made && refining != nil && !refOuts.isEmpty
                if !refinePath { emaLater?.commit() }
                if let dir = dumpDir {
                    for d in dumpBufs { try? Data(bytes: d.buf.contents(), count: d.buf.length).write(to: URL(fileURLWithPath: d.path)) }
                    Self.dumpIndex(dir, String(format: "%d,%@,%.4f,%.4f,%d,%d,%d,%d,%d,%d\n", j.index, j.failed == nil ? "\(outcome)" : "failed",
                                               glob.x, glob.y, size.width, size.height, guide.width, guide.height, gridSize.width, gridSize.height))
                }
                if Self.trace {
                    Self.gpu.append((cb.gpuEndTime - first.gpuStartTime) * 1000)
                    Self.stageMs["lat.start", default: []].append((first.gpuStartTime - tc) * 1000)
                    Self.stageMs["lat.done", default: []].append((CACurrentMediaTime() - cb.gpuEndTime) * 1000)
                }
                if let err = j.failed {
                    owner.async { [self] in hasPrev = false }
                    lastOutcome = outcome
                    refining?.cancel(made: true)
                    return j.finish(nil, err)
                }
                if outcome != .made {
                    // The next pair starts without the temporal seeds of this one.
                    owner.async { [self] in hasPrev = false }
                    refining?.cancel(made: false)
                    (refining ?? refiner)?.repeated(pair: j.index)   // counted whether the refiner took the pair or not
                    if Self.rejectSkips && outcome == .rejected { lastOutcome = outcome; lastRefined = false; return j.finish(nil, nil) }
                }
                lastOutcome = outcome
                lastPairWasCut = outcome == .cut
                lastPairFaded = fadeWhole && outcome == .made
                if lastPairFaded { owner.async { [self] in hasPrev = false } }   // the fields of a fade seed nothing
                if outcome == .made, let r = refining, !refOuts.isEmpty {
                    let outs = j.outs, ros = refOuts, w = deferredWarp
                    Self.aiMark(j.index, "decided")
                    r.refine(pair: j.index) { [self] used in
                        Self.aiMark(j.index, used ? "ai.out" : "fallback")
                        emaLater?.commit()
                        if used {
                            glyphLater?.commit()
                            for ro in ros { CVBufferPropagateAttachments(cur, ro) }
                            lastRefined = true
                            return j.finish(ros, nil)
                        }
                        lastRefined = false
                        guard let w else { return j.finish(outs, nil) }
                        // Fallback: this engine's own warps, now.
                        w.addCompletedHandler { [self] cb in
                            _ = j.keep
                            if Self.aiTrace { Self.aiMark(j.index, "w.gpuS", cb.gpuStartTime); Self.aiMark(j.index, "w.gpuE", cb.gpuEndTime) }
                            if let err = cb.error { owner.async { [self] in hasPrev = false }; return j.finish(nil, err) }
                            for o in outs { CVBufferPropagateAttachments(cur, o) }
                            j.finish(outs, nil)
                        }
                        w.commit()
                    }
                    return
                }
                lastRefined = false
                j.finish(j.outs, nil)
            }
        }
        Self.aiMark(j.index, "commit")
        for s in segs { s.commit() }
        glyphBuf?.commit()
        prepBuf?.commit()
    }

    // MARK: helpers

    /// -vB as the A -> B block field when only one motion search runs (MFG_VT2=0).
    private var negTex: MTLTexture?
    private func negField(_ w: Int, _ h: Int) -> MTLTexture? {
        if let t = negTex, t.width == w, t.height == h { return t }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
        negTex = device.makeTexture(descriptor: d)
        return negTex
    }

    /// Threadgroup shapes that differ from 16×16 (measured on an M2).
    static let defaultTG: [String: MTLSize] = ["mfg_anchor": MTLSize(width: 8, height: 8, depth: 1)]
    private let tg: [ObjectIdentifier: MTLSize]

    private func dispatch(_ e: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ s: Size) {
        e.setComputePipelineState(p)
        let t = tg[ObjectIdentifier(p)] ?? MTLSize(width: 16, height: 16, depth: 1)
        e.dispatchThreadgroups(MTLSize(width: (s.width + t.width - 1) / t.width, height: (s.height + t.height - 1) / t.height, depth: 1),
                               threadsPerThreadgroup: t)
    }

    private static func pool(_ fmt: OSType, _ s: Size) -> CVPixelBufferPool? {
        let a: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: fmt, kCVPixelBufferWidthKey as String: s.width,
                                kCVPixelBufferHeightKey as String: s.height, kCVPixelBufferMetalCompatibilityKey as String: true,
                                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        var p: CVPixelBufferPool?
        CVPixelBufferPoolCreate(nil, [kCVPixelBufferPoolMinimumBufferCountKey as String: 3] as CFDictionary, a as CFDictionary, &p)
        return p
    }

    /// MFG_FIELDDUMP: one plane of a CPU-readable pixel buffer to a file, rows packed (no row padding).
    static func dumpPlane(_ pb: CVPixelBuffer, bytesPerPx: Int, to path: String) {
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
        var d = Data(capacity: w * h * bytesPerPx)
        for y in 0..<h { d.append(Data(bytes: base.advanced(by: y * rb), count: w * bytesPerPx)) }
        try? d.write(to: URL(fileURLWithPath: path))
    }
    /// MFG_FIELDDUMP: one line of DIR/pairs.csv (header written with the first line).
    private static let dumpLock = NSLock()
    static func dumpIndex(_ dir: String, _ line: String) {
        dumpLock.lock(); defer { dumpLock.unlock() }
        let path = dir + "/pairs.csv"
        if !FileManager.default.fileExists(atPath: path) {
            try? "pair,outcome,glob_x,glob_y,frame_w,frame_h,guide_w,guide_h,grid_w,grid_h\n".write(toFile: path, atomically: true, encoding: .utf8)
        }
        guard let h = FileHandle(forWritingAtPath: path) else { return }
        h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close()
    }

    /// Median vector of a motion field (rg16Float, guide px): the camera motion. Occluded pixels take the candidate
    /// nearest to it as background. And the mean vector length (guide px), on the same sampled grid: forward driving
    /// has a near-zero median but a large mean. One locked pass; xs / ys are reusable scratch.
    static func fieldStats(_ pb: CVPixelBuffer, _ xs: inout [Float], _ ys: inout [Float]) -> (median: SIMD2<Float>, level: Float) {
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return (.zero, 0) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
        // 4×4 blocks give a 16× larger field: sample a grid of about 8k cells (the median does not need them all).
        let step = max(1, Int((Double(w * h) / 8192).squareRoot().rounded(.up)))
        xs.removeAll(keepingCapacity: true); ys.removeAll(keepingCapacity: true)
        var sum: Float = 0
        for y in stride(from: step / 2, to: h, by: step) {
            let row = base.advanced(by: y * rb).assumingMemoryBound(to: Float16.self)
            for x in stride(from: step / 2, to: w, by: step) {
                let vx = Float(row[2 * x]), vy = Float(row[2 * x + 1])
                xs.append(vx); ys.append(vy)
                sum += (vx * vx + vy * vy).squareRoot()
            }
        }
        guard !xs.isEmpty else { return (.zero, 0) }
        let level = sum / Float(xs.count)
        xs.sort(); ys.sort()
        return (SIMD2(xs[xs.count / 2], ys[ys.count / 2]), level)
    }
    /// Pop-up guard: share of the VideoToolbox field (same sparse grid as `fieldStats`) within MFG_POPTOL (4) guide px of the
    /// camera median. A map or menu panning as one picture reads near 1; a drive (perspective, parallax) far less.
    static func panShare(_ pb: CVPixelBuffer, _ med: SIMD2<Float>) -> Float {
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return 0 }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
        let step = max(1, Int((Double(w * h) / 8192).squareRoot().rounded(.up)))
        var n = 0, k = 0
        for y in stride(from: step / 2, to: h, by: step) {
            let row = base.advanced(by: y * rb).assumingMemoryBound(to: Float16.self)
            for x in stride(from: step / 2, to: w, by: step) {
                let dx = Float(row[2 * x]) - med.x, dy = Float(row[2 * x + 1]) - med.y
                n += 1; if dx * dx + dy * dy <= Self.popTol { k += 1 }
            }
        }
        return n > 0 ? Float(k) / Float(n) : 0
    }
    /// Pop-up guard on (MFG_POPT > 0; default 0.001 since v2.1.33, only on pairs over the MFG_POPS pan-share gate): this pair's `panShare`, for the selection (sp.y); bench paths keep their own.
    nonisolated(unsafe) static var popT = Float(ProcessInfo.processInfo.environment["MFG_POPT"] ?? "0.001") ?? 0.001
    nonisolated(unsafe) static var popOn = popT > 0
    nonisolated(unsafe) static var popS = Float(ProcessInfo.processInfo.environment["MFG_POPS"] ?? "") ?? 0.75
    private var benchPan: Float = 0
    nonisolated(unsafe) static var popTol: Float = { let r = Float(ProcessInfo.processInfo.environment["MFG_POPTOL"] ?? "") ?? 4; return r * r }()
    private var medX: [Float] = [], medY: [Float] = []
    /// Motion AI fade hysteresis: pairs left on this engine after the last fade pair (owner queue).
    private var aiFadeHold = 0

    /// Largest |vertical component| of a VideoToolbox field (guide px), every cell (MFG_REACH).
    static func maxAbsY(_ pb: CVPixelBuffer) -> Float {
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return 0 }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
        var m: Float = 0
        for y in 0..<h {
            let row = base.advanced(by: y * rb).assumingMemoryBound(to: Float16.self)
            for x in 0..<w { m = max(m, abs(Float(row[2 * x + 1]))) }
        }
        return m
    }

    private static func err(_ m: String) -> NSError { NSError(domain: "Motion", code: 2, userInfo: [NSLocalizedDescriptionKey: m]) }

    // MARK: fades and exposure changes (motion-fade)

    /// Fade guard (MFG_FADE=0 off). The block matching assumes constant brightness: on a fade (map or menu fading
    /// out, a scene fading in) or an exposure change (tunnel exit) it picks wrong vectors and the made frame shows
    /// dark blotches and shredded HUD. Before the motion search the A/B luma relation is measured per zone on the
    /// guides (CPU, sparse); a pair whose global brightness or contrast changed past the trigger is a fade pair:
    /// - MFG_FNORM: B's guide is normalized to A (gain / offset per zone, bilinear) for the motion search and every
    ///   guide cost after it;
    /// - MFG_FXF: an endpoint is flat (fade from / to black or grey) or the content did not move (zero-motion
    ///   correlation high): the made frame is the clean cross-fade (1 - t)·A + t·B;
    /// - MFG_FBLEND: zones whose change departs from the global relation (HUD fading in) blend toward the cross-fade.
    /// Pairs under the trigger are untouched (bit-identical made frames).
    nonisolated(unsafe) static var fade = ProcessInfo.processInfo.environment["MFG_FADE"] != "0"
    nonisolated(unsafe) static var fadeNorm = ProcessInfo.processInfo.environment["MFG_FNORM"] != "0"
    nonisolated(unsafe) static var fadeXF = ProcessInfo.processInfo.environment["MFG_FXF"] != "0"
    nonisolated(unsafe) static var fadeBlend = ProcessInfo.processInfo.environment["MFG_FBLEND"] != "0"
    /// Bench: one line per fade pair (MFG_FADELOG=1; =2 every pair).
    nonisolated(unsafe) static var fadeLog = ProcessInfo.processInfo.environment["MFG_FADELOG"] != nil
    nonisolated(unsafe) static var fadeLogAll = ProcessInfo.processInfo.environment["MFG_FADELOG"] == "2"
    /// Trigger (guide units 0...1): global mean change, |log| of the contrast (std) ratio. Flat endpoint std,
    /// zero-motion correlation for the cross-fade.
    nonisolated(unsafe) static var fadeT: SIMD4<Float> = {
        let e = ProcessInfo.processInfo.environment
        func f(_ k: String, _ d: Float) -> Float { Float(e[k] ?? "") ?? d }
        return SIMD4(f("MFG_FADEM", 0.03), f("MFG_FADER", 0.15), f("MFG_FADEFLAT", 0.02), f("MFG_FADEC", 0.90))
    }()
    /// Still-picture fade trigger: mean change, |log| contrast ratio, and the zero-motion correlation it needs.
    nonisolated(unsafe) static var fadeT2: SIMD3<Float> = {
        let e = ProcessInfo.processInfo.environment
        func f(_ k: String, _ d: Float) -> Float { Float(e[k] ?? "") ?? d }
        return SIMD3(f("MFG_FADEM2", 0.01), f("MFG_FADER2", 0.04), f("MFG_FADEC2", 0.97))
    }()
    /// Static-picture rule (MFG_FSTATIC): share of static zones that turns it on, RMS difference of a static zone.
    nonisolated(unsafe) static var fadeStatic = ProcessInfo.processInfo.environment["MFG_FSTATIC"] != "0"
    nonisolated(unsafe) static var fadeS: SIMD2<Float> = {
        let e = ProcessInfo.processInfo.environment
        func f(_ k: String, _ d: Float) -> Float { Float(e[k] ?? "") ?? d }
        return SIMD2(f("MFG_STATN", 0.5), f("MFG_STATD", 0.006))
    }()
    /// Mean-change trigger: the median zone change must also exceed this share of the global std (MFG_FADEMS).
    nonisolated(unsafe) static var fadeMS = Float(ProcessInfo.processInfo.environment["MFG_FADEMS"] ?? "") ?? 0.3
    /// Share of zones that must move with the median change for the trigger (MFG_FADEA).
    nonisolated(unsafe) static var fadeAgree = Float(ProcessInfo.processInfo.environment["MFG_FADEA"] ?? "") ?? 0.6
    /// Zone blend ramp on the departure from the global relation (MFG_FADEB0 -> MFG_FADEB1).
    nonisolated(unsafe) static var fadeB: SIMD2<Float> = {
        let e = ProcessInfo.processInfo.environment
        func f(_ k: String, _ d: Float) -> Float { Float(e[k] ?? "") ?? d }
        return SIMD2(f("MFG_FADEB0", 0.25), f("MFG_FADEB1", 0.60))
    }()

    /// Per zone (FadePlan.zx × zy over the guide) sums of A, B, A², B², A·B on a sparse grid (every 4th guide px).
    struct LumaRelation {
        static let zones = FadePlan.zx * FadePlan.zy
        var n = [Float](repeating: 0, count: zones), sa = [Float](repeating: 0, count: zones), sb = [Float](repeating: 0, count: zones)
        var saa = [Float](repeating: 0, count: zones), sbb = [Float](repeating: 0, count: zones), sab = [Float](repeating: 0, count: zones)
    }

    /// What the fade guard does with a pair.
    struct FadePlan: Sendable {
        static let zx = 16, zy = 9
        /// A fade / exposure pair (over the trigger); the whole made frame is the cross-fade.
        var trigger = false, whole = false
        /// No fade, but a static picture: `w` marks the static interior zones (MFG_FSTATIC).
        var staticOnly = false
        /// An endpoint is flat (std under MFG_FADEFLAT): a fade to or from black / grey.
        var flat = false
        /// Per zone: normalization of B to A (gain, offset) and the blend weight toward the cross-fade.
        var norm: [SIMD2<Float>] = [], w: [Float] = []
        var anyBlend: Bool { w.contains { $0 > 0 } }
        var log = ""
    }

    static func lumaRelation(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> LumaRelation {
        var r = LumaRelation()
        CVPixelBufferLockBaseAddress(a, .readOnly); CVPixelBufferLockBaseAddress(b, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(b, .readOnly); CVPixelBufferUnlockBaseAddress(a, .readOnly) }
        guard let pa = CVPixelBufferGetBaseAddress(a), let pb = CVPixelBufferGetBaseAddress(b) else { return r }
        let w = min(CVPixelBufferGetWidth(a), CVPixelBufferGetWidth(b)), h = min(CVPixelBufferGetHeight(a), CVPixelBufferGetHeight(b))
        let ra = CVPixelBufferGetBytesPerRow(a), rb = CVPixelBufferGetBytesPerRow(b)
        let zx = FadePlan.zx, zy = FadePlan.zy
        guard w > 4, h > 4 else { return r }
        let xz = (0..<w).map { min($0 * zx / w, zx - 1) }
        for y in stride(from: 2, to: h, by: 4) {
            let la = pa.advanced(by: y * ra).assumingMemoryBound(to: UInt8.self), lb = pb.advanced(by: y * rb).assumingMemoryBound(to: UInt8.self)
            let zr = min(y * zy / h, zy - 1) * zx
            var x = 2
            while x < w {
                // One zone run at a time: integer sums, then one store.
                let z = xz[x]
                var n = 0, s1 = 0, s2 = 0, s11 = 0, s22 = 0, s12 = 0
                while x < w && xz[x] == z {
                    let u = Int(la[x]), v = Int(lb[x])
                    n += 1; s1 += u; s2 += v; s11 += u * u; s22 += v * v; s12 += u * v
                    x += 4
                }
                let k = zr + z
                r.n[k] += Float(n); r.sa[k] += Float(s1) / 255; r.sb[k] += Float(s2) / 255
                r.saa[k] += Float(s11) / 65025; r.sbb[k] += Float(s22) / 65025; r.sab[k] += Float(s12) / 65025
            }
        }
        return r
    }

    static func fadePlan(_ r: LumaRelation) -> FadePlan {
        var p = FadePlan()
        let N = r.n.reduce(0, +)
        guard N > 0 else { return p }
        let mA = r.sa.reduce(0, +) / N, mB = r.sb.reduce(0, +) / N
        let sdA = max(0, r.saa.reduce(0, +) / N - mA * mA).squareRoot(), sdB = max(0, r.sbb.reduce(0, +) / N - mB * mB).squareRoot()
        let eps: Float = 0.01
        let nz = r.n.count
        // Per zone: mean change, log contrast ratio, zero-motion correlation, normalization of B to A.
        var dmz = [Float](repeating: 0, count: nz), lrz = dmz, corr = dmz
        var norm = [SIMD2<Float>](repeating: SIMD2(1, 0), count: nz)
        var live: [Int] = []
        for k in 0..<nz where r.n[k] > 0 {
            live.append(k)
            let n = r.n[k], a = r.sa[k] / n, b = r.sb[k] / n
            let va = max(0, r.saa[k] / n - a * a), vb = max(0, r.sbb[k] / n - b * b), cv = r.sab[k] / n - a * b
            let flatA = va < 1e-4, flatB = vb < 1e-4
            corr[k] = flatA && flatB ? 1 : (flatA || flatB ? 0 : cv / (va * vb).squareRoot())
            let g = min(4, max(0.25, (va.squareRoot() + eps) / (vb.squareRoot() + eps)))
            norm[k] = SIMD2(g, a - g * b)
            dmz[k] = b - a; lrz[k] = log((vb.squareRoot() + eps) / (va.squareRoot() + eps))
        }
        guard !live.isEmpty else { return p }
        defer { if !p.trigger && fadeStatic { staticZones(r, &p) } }
        // A fade or an exposure change moves most zones the same way; content (a white sign sweeping in, a flash
        // in one corner) moves a few zones a lot. Trigger on the median zone change, with most zones agreeing.
        func median(_ v: [Float]) -> Float { let s = live.map { v[$0] }.sorted(); return s[s.count / 2] }
        let mdm = median(dmz), mlr = median(lrz)
        let T = fadeT, A = fadeAgree
        let agreeM = Float(live.filter { dmz[$0] * mdm > 0 && abs(dmz[$0]) >= 0.5 * T.x }.count) / Float(live.count)
        let agreeR = Float(live.filter { lrz[$0] * mlr > 0 && abs(lrz[$0]) >= 0.5 * T.y }.count) / Float(live.count)
        // A mean change also has to be large against the picture's contrast: a high-contrast pattern panning moves
        // zone means by chance (the synthetic checker pan: 0.06 against a std of 0.27), a fade moves them all.
        let mOK = abs(mdm) > Self.fadeMS * max(sdA, sdB)
        p.trigger = (abs(mdm) > T.x && agreeM >= A && mOK) || (abs(mlr) > T.y && agreeR >= A)
        // A still picture with a slow fade (map or menu closing, 33 ms pairs): a smaller change, but the content
        // matches at zero motion almost everywhere.
        let T2 = fadeT2
        // Only zones with texture count here (flat water or sky neither fades in contrast nor proves a match), and
        // the correlation is pooled (cov / sd·sd summed over them).
        var still = false
        // All zones (a picture fading to flat grey or black: most zones lose their texture together)...
        if !p.trigger {
            let agM = Float(live.filter { dmz[$0] * mdm > 0 && abs(dmz[$0]) >= 0.5 * T2.x }.count) / Float(live.count)
            let agR = Float(live.filter { lrz[$0] * mlr > 0 && abs(lrz[$0]) >= 0.5 * T2.y }.count) / Float(live.count)
            if (abs(mdm) > T2.x && agM >= A) || (abs(mlr) > T2.y && agR >= A) {
                var cs: Float = 0
                for k in live { cs += r.n[k] * corr[k] }
                still = cs / N >= T2.z
                p.trigger = still
            }
        }
        // ...or the textured zones only (a map over flat water fading as a whole).
        if !p.trigger {
            var tex: [Int] = [], cs: Float = 0, ss: Float = 0
            for k in live {
                let n = r.n[k], a = r.sa[k] / n, b = r.sb[k] / n
                let va = max(0, r.saa[k] / n - a * a), vb = max(0, r.sbb[k] / n - b * b)
                guard max(va, vb) > 1e-4 else { continue }
                tex.append(k); cs += n * (r.sab[k] / n - a * b); ss += n * (va * vb).squareRoot()
            }
            if !tex.isEmpty {
                let tdm = tex.map { dmz[$0] }.sorted()[tex.count / 2], tlr = tex.map { lrz[$0] }.sorted()[tex.count / 2]
                let agM = Float(tex.filter { dmz[$0] * tdm > 0 && abs(dmz[$0]) >= 0.5 * T2.x }.count) / Float(tex.count)
                let agR = Float(tex.filter { lrz[$0] * tlr > 0 && abs(lrz[$0]) >= 0.5 * T2.y }.count) / Float(tex.count)
                if (abs(tdm) > T2.x && agM >= A) || (abs(tlr) > T2.y && agR >= A) {
                    still = ss > 0 && cs / ss >= T2.z
                    p.trigger = still
                }
            }
        }
        guard p.trigger || fadeLog else { return p }
        var corrSum: Float = 0
        p.w = [Float](repeating: 0, count: nz)
        for k in live {
            corrSum += r.n[k] * corr[k]
            // Departure from the common relation: a zone that changed its own way (HUD fading in).
            let d = abs(lrz[k] - mlr) + 2 * abs(dmz[k] - mdm)
            p.w[k] = p.trigger ? min(1, max(0, (d - fadeB.x) / (fadeB.y - fadeB.x))) : 0
        }
        p.norm = norm
        let corrAvg = corrSum / N
        let flat = min(sdA, sdB) < T.z
        p.whole = p.trigger && (flat || corrAvg >= T.w || still)
        p.flat = flat
        p.log = String(format: "fade %@ mA %.3f mB %.3f sdA %.3f sdB %.3f mdm %+.3f/%.2f mlr %+.3f/%.2f corr %.3f flat %d whole %d blend %d/%d maxw %.2f",
                       p.trigger ? "ON " : "off", mA, mB, sdA, sdB, mdm, agreeM, mlr, agreeR, corrAvg, flat ? 1 : 0, p.whole ? 1 : 0,
                       p.w.filter { $0 > 0 }.count, nz, p.w.max() ?? 0)
        if fadeLogAll && !p.trigger { print(p.log) }
        return p
    }

    /// Static picture (MFG_FSTATIC): a map or menu left open. When at least `MFG_STATN` of the zones did not change
    /// (RMS A/B difference on the guide under `MFG_STATD`), the zones that are static with their four neighbours
    /// take the plain A/B blend instead of the warp: a wrong nonzero vector there copies dark specks.
    static func staticZones(_ r: LumaRelation, _ p: inout FadePlan) {
        let zx = FadePlan.zx, zy = FadePlan.zy, nz = zx * zy, S = fadeS
        var st = [Bool](repeating: false, count: nz)
        for k in 0..<nz where r.n[k] > 0 {
            let n = r.n[k]
            st[k] = max(0, (r.saa[k] - 2 * r.sab[k] + r.sbb[k]) / n) < S.y * S.y
        }
        let share = Float(st.filter { $0 }.count) / Float(nz)
        guard share >= S.x else { return }
        var w = [Float](repeating: 0, count: nz), any = false
        for y in 0..<zy { for x in 0..<zx where st[y * zx + x] {
            // Interior only: the bilinear weight then never reaches a zone that moved.
            let nb = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)].allSatisfy { $0.0 < 0 || $0.0 >= zx || $0.1 < 0 || $0.1 >= zy || st[$0.1 * zx + $0.0] }
            if nb { w[y * zx + x] = 1; any = true }
        } }
        guard any else { return }
        p.w = w; p.staticOnly = true
        if fadeLog { p.log = String(format: "static %.2f of zones, %d interior", share, w.filter { $0 > 0 }.count); print(p.log) }
    }

    /// B's guide normalized to A (per zone gain / offset, bilinear between zone centres) into a new guide buffer.
    private final class TexKeep: @unchecked Sendable { var t: [CVMetalTexture] = [] }
    private func normalizeGuide(_ g: CVPixelBuffer, _ plan: FadePlan) async -> CVPixelBuffer? {
        guard let guidePool, let cache, plan.norm.count == FadePlan.zx * FadePlan.zy else { return nil }
        var o: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, guidePool, &o)
        let keep = TexKeep()
        func t(_ pb: CVPixelBuffer) -> MTLTexture? {
            var ct: CVMetalTexture?
            CVMetalTextureCacheCreateTextureFromImage(nil, cache, pb, nil, .r8Unorm, guide.width, guide.height, 0, &ct)
            guard let ct else { return nil }
            keep.t.append(ct)
            return CVMetalTextureGetTexture(ct)
        }
        guard let o, let ti = t(g), let to = t(o), let cmd = queue.makeCommandBuffer(), let e = cmd.makeComputeCommandEncoder() else { return nil }
        var nt = plan.norm
        var z = SIMD4<UInt32>(UInt32(FadePlan.zx), UInt32(FadePlan.zy), UInt32(guide.width), UInt32(guide.height))
        e.setTexture(ti, index: 0); e.setTexture(to, index: 1)
        e.setBytes(&nt, length: nt.count * 8, index: 0); e.setBytes(&z, length: 16, index: 1)
        dispatch(e, psoLNorm, guide)
        e.endEncoding()
        let ok: Bool = await withCheckedContinuation { c in
            cmd.addCompletedHandler { cb in _ = keep.t; c.resume(returning: cb.error == nil) }
            cmd.commit()
        }
        return ok ? o : nil
    }

    // MARK: hard scene cuts

    // MARK: motion search recovery

    /// A pair still in its VideoToolbox search this long after the watchdog fired is abandoned (`recoverSearch`).
    nonisolated(unsafe) static var searchAbandonMs = 250
    /// Bench (MFG_VT_HANG=N): pair N's search does not answer for 3 s.
    static let simHang = Int(ProcessInfo.processInfo.environment["MFG_VT_HANG"] ?? "") ?? -1
    /// Searches abandoned so far (process-wide), and a hook for the app log.
    nonisolated(unsafe) public static var searchRecoveries = 0
    nonisolated(unsafe) public static var onEvent: (@Sendable (String) -> Void)?
    /// Owner queue: a new VTMotionEstimationSession with the same settings (the old one is left to finish or not).
    private func recoverSearch() {
        Self.searchRecoveries += 1
        let ok: Bool
        if let s = try? VTMotionEstimationSession(width: UInt32(guide.width), height: UInt32(guide.height),
                                                  motionVectorSize: Self.smallBlocks ? .blockSize4x4 : .blockSize16x16,
                                                  useMultiPassSearch: Self.multiPass, label: "Motion") { session = s; ok = true } else { ok = false }
        generation &+= 1; hasPrev = false; last = nil
        Self.onEvent?("motion: search did not answer; \(ok ? "new" : "could not create a new") VideoToolbox session (\(Self.searchRecoveries) this run)")
    }

    // MARK: VideoToolbox fields we own

    /// The motion vector buffer is VideoToolbox's, valid only inside `withUnsafeBuffer`. Keeping it (the pair's fields,
    /// temporal seeds) held VT's own small output pool: on iPhone the next search then waited for a free buffer forever
    /// (the pair wedged, FrameGen turned off after three). A copy into our pool (a few thousand vectors, microseconds).
    static func ownedField(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src), fmt = CVPixelBufferGetPixelFormatType(src)
        let pool: CVPixelBufferPool? = fieldPoolLock.withLock {
            if let p = fieldPool, fieldPoolKey == [w, h, Int(fmt)] { return p }
            var p: CVPixelBufferPool?
            let a: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: fmt, kCVPixelBufferWidthKey as String: w,
                                    kCVPixelBufferHeightKey as String: h, kCVPixelBufferMetalCompatibilityKey as String: true,
                                    kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
            CVPixelBufferPoolCreate(nil, nil, a as CFDictionary, &p)
            fieldPool = p; fieldPoolKey = [w, h, Int(fmt)]
            return p
        }
        var dst: CVPixelBuffer?
        guard let pool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dst) == kCVReturnSuccess, let dst else { return nil }
        CVPixelBufferLockBaseAddress(src, .readOnly); CVPixelBufferLockBaseAddress(dst, [])
        defer { CVPixelBufferUnlockBaseAddress(dst, []); CVPixelBufferUnlockBaseAddress(src, .readOnly) }
        guard let s = CVPixelBufferGetBaseAddress(src), let d = CVPixelBufferGetBaseAddress(dst) else { return nil }
        let rs = CVPixelBufferGetBytesPerRow(src), rd = CVPixelBufferGetBytesPerRow(dst), n = min(rs, rd)
        for y in 0..<h { memcpy(d.advanced(by: y * rd), s.advanced(by: y * rs), n) }
        CVBufferPropagateAttachments(src, dst)
        return dst
    }
    private static let fieldPoolLock = NSLock()
    nonisolated(unsafe) private static var fieldPool: CVPixelBufferPool?
    nonisolated(unsafe) private static var fieldPoolKey: [Int] = []

    /// Bench: one line per pair with the cut evidence (MFG_CUTLOG=1).
    nonisolated(unsafe) static var cutLog = ProcessInfo.processInfo.environment["MFG_CUTLOG"] == "1"
    /// A rejected pair is skipped (completion(nil, nil), the earlier behaviour) instead of a clean repeat (MFG_REJECT=skip).
    nonisolated(unsafe) static var rejectSkips = ProcessInfo.processInfo.environment["MFG_REJECT"] == "skip"
    /// Hard-cut thresholds (MFG_CUT=0 off): texture change and brightness-histogram distance of the guides (0...1
    /// each), and the share of grid cells whose best match is poor (cost over 0.04: they fade toward the plain blend,
    /// the ghost). All three: a fade or a flash changes the histogram but still matches; fast motion matches poorly
    /// but keeps its histogram and texture. Measured: two map-to-menu cuts in a 10 000-frame session pass, none of
    /// the 300 Clip A benchmark pairs comes near (max 0.62 / 0.39).
    nonisolated(unsafe) static var cutOn = ProcessInfo.processInfo.environment["MFG_CUT"] != "0"
    nonisolated(unsafe) static var cutStruct = Float(ProcessInfo.processInfo.environment["MFG_CUTS"] ?? "") ?? 0.45
    nonisolated(unsafe) static var cutHist = Float(ProcessInfo.processInfo.environment["MFG_CUTH"] ?? "") ?? 0.45
    nonisolated(unsafe) static var cutPoor = Float(ProcessInfo.processInfo.environment["MFG_CUTP"] ?? "") ?? 0.05

    /// Pair outcome from the GPU counters (bad: cells over the occlusion threshold, poor: cells that fade) and the
    /// guide evidence (x: structure change, y: histogram distance).
    static func classify(bad: Float, poor: Float, cut: SIMD2<Float>) -> PairOutcome {
        if cutOn && cut.x >= cutStruct && cut.y >= cutHist && poor >= cutPoor { return .cut }
        return bad > rejectFraction ? .rejected : .made
    }

    /// Cut evidence from the two 8-bit guides, on a sparse grid (every 4th guide px): x = relative change of the
    /// mean gradient (texture appearing or vanishing), y = brightness-histogram distance (32 bins, 0 = same, 1 =
    /// disjoint). Camera motion barely changes either; a cut to another scene or a full-screen menu changes both.
    static func cutScore(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> SIMD2<Float> {
        func stats(_ pb: CVPixelBuffer, _ h: inout [Float]) -> Float {
            CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return 0 }
            let w = CVPixelBufferGetWidth(pb), ht = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
            var g: Float = 0, n: Float = 0
            for y in stride(from: 2, to: ht - 4, by: 4) {
                let row = base.advanced(by: y * rb).assumingMemoryBound(to: UInt8.self)
                let dn = base.advanced(by: (y + 4) * rb).assumingMemoryBound(to: UInt8.self)
                for x in stride(from: 2, to: w - 4, by: 4) {
                    let v = row[x]
                    h[Int(v >> 3)] += 1
                    g += Float(abs(Int(row[x + 4]) - Int(v)) + abs(Int(dn[x]) - Int(v)))
                    n += 1
                }
            }
            for k in 0..<32 { h[k] /= max(n, 1) }
            return g / max(n, 1)
        }
        var ha = [Float](repeating: 0, count: 32), hb = ha
        let ea = stats(a, &ha), eb = stats(b, &hb)
        var d: Float = 0
        for k in 0..<32 { d += abs(ha[k] - hb[k]) }
        return SIMD2(abs(ea - eb) / max(max(ea, eb), 1), 0.5 * d)
    }

    /// Clean repeat: `to` becomes a copy of `from` (same size and format, both planes).
    static func copyPlanes(from: CVPixelBuffer, to: CVPixelBuffer) -> Bool {
        CVPixelBufferLockBaseAddress(from, .readOnly); CVPixelBufferLockBaseAddress(to, [])
        defer { CVPixelBufferUnlockBaseAddress(to, []); CVPixelBufferUnlockBaseAddress(from, .readOnly) }
        guard CVPixelBufferGetPlaneCount(from) == CVPixelBufferGetPlaneCount(to) else { return false }
        for p in 0..<CVPixelBufferGetPlaneCount(from) {
            guard let s = CVPixelBufferGetBaseAddressOfPlane(from, p), let d = CVPixelBufferGetBaseAddressOfPlane(to, p) else { return false }
            let rs = CVPixelBufferGetBytesPerRowOfPlane(from, p), rd = CVPixelBufferGetBytesPerRowOfPlane(to, p)
            let h = min(CVPixelBufferGetHeightOfPlane(from, p), CVPixelBufferGetHeightOfPlane(to, p))
            if rs == rd { memcpy(d, s, rs * h); continue }
            for y in 0..<h { memcpy(d.advanced(by: y * rd), s.advanced(by: y * rs), min(rs, rd)) }
        }
        return true
    }

    struct AnchorParams { var blk: SIMD2<Float>; var glob: SIMD2<Float>; var lam: Float; var step: Int32; var g: Float
                          var tap: Float = MotionFieldStage.anchorTap; var tap2: Float = MotionFieldStage.anchorTap2
                          var subAll: Int32 = MotionFieldStage.subAll; var temporal: Int32 = 0
                          var pring: Int32 = MotionFieldStage.propRing ? 1 : 0 }

    private final class MotionBox: @unchecked Sendable { var vA: CVPixelBuffer?; var vB: CVPixelBuffer?; var error: Error? }

    // MARK: shaders

    static let shaders = """
    #include <metal_stdlib>
    using namespace metal;
    constexpr sampler lc(coord::pixel, address::clamp_to_edge, filter::linear);
    constant bool kBorder [[function_constant(0)]];         // border-aware matching (MFG_BORDER)
    constant int kSad [[function_constant(1)]];             // selection match window (MFG_SAD9), fixed per pipeline
    // Anchored search, fixed per pipeline so the tap offsets and loops compile to constants: tap spacing (MFG_ATAP),
    // ring radius (MFG_ATAP2), ring in propagation (MFG_PRING), sub-pixel steps every pass (MFG_SUBALL).
    constant float kTap [[function_constant(2)]];
    constant float kTap2 [[function_constant(3)]];
    constant bool kPring [[function_constant(4)]];
    constant bool kSubAll [[function_constant(5)]];
    // Quality changes (bit set = on; MFG_P2 / the per-feature switches, see MOTION.md).
    constant int kP2 [[function_constant(6)]];
    constant float kOccE [[function_constant(7)]];          // proven occlusion: foreground match under this (MFG_OCCE)
    constant float kOccM [[function_constant(8)]];          // ... and the other end this much worse (MFG_OCCM)
    constant int kUpZ [[function_constant(9)]];             // P2_UPZ cost: 1 bilinear cells, 2 the pixel's own, 3 max
    constant float kSubC [[function_constant(10)]];         // P2_SUBPIX: only winners under this cost (MFG_SUBC)
    #define P2_OCC 1
    #define P2_UPZ 2
    #define P2_UPSIDE 4
    #define P2_MARGIN 8
    #define P2_SUBPIX 16
    #define P2_HOLE 64
    // Pass 3 (MFG_P3 / per-feature switches, see MOTION.md).
    constant int kP3 [[function_constant(11)]];
    constant float kSoftS [[function_constant(12)]];        // soft upsample: cost scale (MFG_SOFTS)
    constant float kGStroke [[function_constant(13)]];      // subtitle guard: min paired stroke strength (MFG_GSTROKE)
    constant float kGCenter [[function_constant(14)]];      // subtitle guard: same centre, max |A - B| (MFG_GCENTER)
    constant float kGShape [[function_constant(15)]];       // subtitle guard: same shape, max |sA - sB| (MFG_GSHAPE)
    constant bool kSoftSide [[function_constant(16)]];      // soft upsample across occlusion cells too (MFG_SOFTSIDE)
    constant int kP3Dbg [[function_constant(17)]];          // bench: 1 = glyph mask white, 2 = soft-blended px white
    constant int kSoftZ [[function_constant(18)]];          // soft upsample fade cost: 0 cell, 1 pixel, 2 mean, 3 max (MFG_SOFTZ)
    constant bool kSoftK [[function_constant(19)]];         // soft upsample over 3×3 cells, tent 1.5 cells (MFG_SOFTK)
    constant bool kSoftZS [[function_constant(20)]];        // soft upsample: one vector, cells' fade costs blended (MFG_SOFTZS)
    constant float kSoftM [[function_constant(21)]];        // soft upsample: vectors this close (guide px) merge (MFG_SOFTM)
    constant int kSoftC [[function_constant(22)]];          // soft upsample score: 0 upCost (14 taps), 1 sad9, 2 5-tap cross (MFG_SOFTC)
    constant float kGWorld [[function_constant(23)]];       // subtitle guard: screen patch beats the world patch by this MAE (MFG_GWORLD)
    constant int kGBins [[function_constant(24)]];          // subtitle guard: seeds in at least this many horizontal bins (MFG_GBINS)
    constant float kGMove [[function_constant(25)]];        // subtitle guard: local world motion of at least this (native px, MFG_GMOVE)
    constant float kShE [[function_constant(26)]];          // shadow retry trigger: raw cost (MFG_SHE)
    constant float kShMD [[function_constant(27)]];         // shadow retry trigger: |mean change| (MFG_SHMD)
    constant float kSoftH [[function_constant(28)]];        // soft upsample: an unchanged pixel (zero vector below this cost) stays hard (MFG_SOFTH)
    constant float kShCorr [[function_constant(29)]];       // shadow retry: min correlation (MFG_SHCORR)
    constant float kShEz [[function_constant(30)]];         // shadow retry: max zero-mean cost (MFG_SHEZ)
    constant float kShMargin [[function_constant(31)]];     // shadow retry: min margin over the incumbent (MFG_SHMARGIN)
    constant int kSoftFast [[function_constant(32)]];       // soft upsample cost cuts (MFG_SOFTFAST): 1 early-exit bound, 2 drop low-weight cells
    constant float kShTex [[function_constant(33)]];        // shadow retry: min texture, min(sqrt(vA), sqrt(vB)) (MFG_SHTEX)
    constant bool kGOnset [[function_constant(34)]];        // subtitle guard: glyphs in one frame only (onset / disappearing) (MFG_GONSET)
    constant int kShFB [[function_constant(35)]];           // shadow retry forward-backward check: 0 off, 1 either end, 2 both (MFG_SHFB)
    constant float kSoftKMin [[function_constant(36)]];     // soft upsample: entries under this weight are dropped (MFG_SOFTKMIN)
    constant float kGBright [[function_constant(37)]];      // subtitle guard: a seed needs a guide px at least this bright nearby (MFG_GBRIGHT)
    constant bool kSoftV2 [[function_constant(38)]];        // soft upsample, register-only form with at most kSoftTop warps (MFG_SOFTV2)
    constant int kSoftTop [[function_constant(39)]];        // soft upsample v2: entries warped per pixel, 1 to 3 (MFG_SOFTTOP)
    constant float kSoftMR [[function_constant(40)]];       // soft upsample v2: merge radius also this fraction of the vector length (MFG_SOFTMR)
    constant bool kNoGlyph [[function_constant(41)]];       // mfg_upwarp copy without the subtitle guard (rows out of its reach)
    constant bool kGFine [[function_constant(42)]];         // subtitle guard anti-copy per luma px instead of per guide px (MFG_GFINE)
    constant bool kGGrow [[function_constant(43)]];         // steady glyph grow over unchanged px near seed bins (MFG_GGROW)
    #ifndef SOFTN
    #define SOFTN 10
    #endif
    // Made-frame time t between A (0) and B (1), MFG 4x mode (120 FPS): A is sampled at m + t·d, B at m − (1 − t)·d,
    // A and B blend (1 − t) : t. kT = 0.5 compiles to exactly the 60 FPS midpoint code. kPairWork: this pass also
    // updates the per-pair state (static-HUD evidence, bad-match count); the extra 4x passes do not.
    constant float kT [[function_constant(44)]];
    constant bool kPairWork [[function_constant(45)]];
    // Occlusion side proof and cost stay with the vector that proved them (MFG_PROOF).
    constant bool kSideProof [[function_constant(46)]];
    // Subtitle anti-copy tests every texel of a sample's bilinear footprint (MFG_GFOOT).
    constant bool kGFoot [[function_constant(47)]];
    // Exact early exit of the selection's 5×5 window (MFG_SELX=1; off: bit-identical but 0.1 ms slower on an M2).
    constant bool kSelExit [[function_constant(48)]];
    // The anchored search / subtitle seeds split around the motion search (0 whole, 1 before, 2 after; MFG_PRE),
    // exact early exit of the anchored match (MFG_AEXIT), static-HUD reads skipped while no cell is masked (MFG_HUDSKIP).
    constant int kAPhase [[function_constant(49)]];
    constant int kGPhase [[function_constant(50)]];
    constant bool kAExit [[function_constant(51)]];
    constant bool kHudSkip [[function_constant(52)]];
    constant bool kX53 [[function_constant(53)]];           // spare bench switches (MFG_X53 ... MFG_X56, MFG_XF57)
    constant bool kX54 [[function_constant(54)]];
    constant bool kX55 [[function_constant(55)]];
    constant bool kX56 [[function_constant(56)]];
    constant float kXF57 [[function_constant(57)]];
    constant bool kPanel [[function_constant(59)]];
    constant float kPopT [[function_constant(60)]];
    constant float kPopM [[function_constant(61)]];
    constant float kPopR [[function_constant(62)]];
    constant float kPopS [[function_constant(63)]];
    // Minimap panel box, in guide-size fractions.
    inline bool inPanel(float2 m, float2 gsz) {
        float2 f = m / gsz;
        return f.x >= 30.0 / 1920.0 && f.x <= 450.0 / 1920.0 && f.y >= 820.0 / 1080.0 && f.y <= 1050.0 / 1080.0;
    }
    constant bool kReach [[function_constant(58)]];         // Measured subtitle-guard reach (MFG_REACH)
    #define TA (kT)
    #define TB (1.0 - kT)
    #define BLT(a, b) (kT == 0.5 ? 0.5 * ((a) + (b)) : mix((a), (b), kT))
    #define P3_SOFT 1
    #define P3_GLYPH 2
    #define P3_EDGE 4
    #define P3_SHADOW 8
    #define P3_HUDPX 32
    inline bool inF(float2 p, float2 s) { return all(p >= 0.0) && all(p <= s); }
    // Both windows (radius r around pa and pb) entirely inside the frame: the per-tap checks can be skipped.
    inline bool inW(float2 pa, float2 pb, float r, float2 s) { return all(min(pa, pb) >= r) && all(max(pa, pb) <= s - r); }

    // Y plane (full res) -> 8-bit half-res luma guide (2×2 box via one bilinear tap at the shared corner).
    kernel void mfg_neg(texture2d<float, access::read> v [[texture(0)]], texture2d<float, access::write> o [[texture(1)]],
                        uint2 id [[thread_position_in_grid]]) {
        if (id.x >= o.get_width() || id.y >= o.get_height()) return;
        o.write(-v.read(id), id);
    }

    // Fade guard: B's guide normalized to A, per zone (gain, offset) interpolated between zone centres.
    inline float2 zoneUV(uint2 id, uint4 z) {
        return clamp((float2(id) + 0.5) * float2(z.xy) / float2(z.zw) - 0.5, float2(0), float2(z.xy) - 1.0);
    }
    kernel void mfg_lnorm(texture2d<float, access::read> g [[texture(0)]], texture2d<float, access::write> o [[texture(1)]],
                          constant float2 *go [[buffer(0)]], constant uint4 &z [[buffer(1)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= z.z || id.y >= z.w) return;
        float2 f = zoneUV(id, z); uint2 i0 = uint2(f), i1 = min(i0 + 1, z.xy - 1); f -= float2(i0);
        float2 v = mix(mix(go[i0.y * z.x + i0.x], go[i0.y * z.x + i1.x], f.x), mix(go[i1.y * z.x + i0.x], go[i1.y * z.x + i1.x], f.x), f.y);
        o.write(float4(clamp(g.read(id).r * v.x + v.y, 0.0, 1.0)), id);
    }
    // Fade guard: the made frame (or the zones weighted by wz) becomes the cross-fade (1 - t)·A + t·B. One thread per
    // chroma sample and its 2×2 luma px; p = (t, q10, whole, -), z = (zones x, y, chroma w, h).
    kernel void mfg_fademix(texture2d<float, access::read> ya [[texture(0)]], texture2d<float, access::read> yb [[texture(1)]],
                            texture2d<float, access::read> yw [[texture(2)]], texture2d<float, access::write> yo [[texture(3)]],
                            texture2d<float, access::read> ca [[texture(4)]], texture2d<float, access::read> cb [[texture(5)]],
                            texture2d<float, access::read> cw [[texture(6)]], texture2d<float, access::write> co [[texture(7)]],
                            constant float4 &p [[buffer(0)]], constant float *wz [[buffer(1)]], constant uint4 &z [[buffer(2)]],
                            uint2 id [[thread_position_in_grid]]) {
        if (id.x >= z.z || id.y >= z.w) return;
        float w = 1.0;
        if (p.z == 0) {
            float2 f = zoneUV(id, z); uint2 i0 = uint2(f), i1 = min(i0 + 1, z.xy - 1); f -= float2(i0);
            w = mix(mix(wz[i0.y * z.x + i0.x], wz[i0.y * z.x + i1.x], f.x), mix(wz[i1.y * z.x + i0.x], wz[i1.y * z.x + i1.x], f.x), f.y);
            if (w <= 0.002) return;                          // the warp stays
        }
        #define FQ10(v) (p.y != 0 ? clamp(rint((v) * (65535.0 / 64.0)), 0.0, 1023.0) * (64.0 / 65535.0) : (v))
        float t = p.x;
        for (uint qi = 0; qi < 4; qi++) {
            uint2 q = id * 2 + uint2(qi & 1, qi >> 1);
            float x = mix(ya.read(q).r, yb.read(q).r, t);
            if (w < 1.0) x = mix(yw.read(q).r, x, w);
            yo.write(float4(FQ10(x)), q);
        }
        float2 c = mix(ca.read(id).rg, cb.read(id).rg, t);
        if (w < 1.0) c = mix(cw.read(id).rg, c, w);
        co.write(float4(FQ10(c), 0, 1), id);
        #undef FQ10
    }

    kernel void mfg_guide(texture2d<float, access::sample> y [[texture(0)]], texture2d<float, access::write> g [[texture(1)]],
                          constant float &gp [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= g.get_width() || id.y >= g.get_height()) return;
        float v = clamp((y.sample(lc, float2(id) * 2.0 + 1.0).r - 0.0627) * 1.1644, 0.0, 1.0);
        g.write(float4(pow(v, gp)), id);
    }

    // 5-tap cross SAD between A at pa and B at pb (guide pixels, bilinear = half-pel).
    // 3×3 taps 2 guide px apart (a 5×5 support = 10×10 full-res): steadier on flat / repetitive areas and thin lines.
    inline float sad9(texture2d<float, access::sample> a, texture2d<float, access::sample> b, float2 pa, float2 pb) {
        float s = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            float2 o = float2(i, j) * 2.0;
            float w = (i == 0 && j == 0) ? 0.2 : 0.1;
            s += w * fabs(a.sample(lc, pa + o).r - b.sample(lc, pb + o).r);
        }
        return s;
    }

    // 5×5 taps 2 guide px apart (9×9 guide = 18×18 full-res support), centre-weighted.
    constant float kW25 = (1.0 + 4.0 * 0.5 + 4.0 * (1.0 / 3.0) + 4.0 * 0.2 + 8.0 * (1.0 / 6.0) + 4.0 * (1.0 / 9.0)) * 1.0001;   // Σw of sad25, rounded up: s / kW25 never exceeds s / Σw (kSelExit)
    inline float sad25(texture2d<float, access::sample> a, texture2d<float, access::sample> b, float2 pa, float2 pb) {
        float s = 0, ws = 0;
        for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
            float2 o = float2(i, j) * 2.0;
            float w = 1.0 / (1.0 + float(i * i + j * j));
            s += w * fabs(a.sample(lc, pa + o).r - b.sample(lc, pb + o).r); ws += w;
        }
        return s / ws;
    }

    // Match window near the frame edge (3×3 taps 3 px apart, about the 5×5 window's reach): taps outside the frame on
    // either side are skipped, not clamp-sampled from the edge row.
    inline float sadP(texture2d<float, access::sample> a, texture2d<float, access::sample> b, float2 pa, float2 pb, float2 sz) {
        float s = 0, ws = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            float2 o = float2(i, j) * 3.0;
            if (!(inF(pa + o, sz) && inF(pb + o, sz))) continue;
            float w = 1.0 / (1.0 + float(i * i + j * j));
            s += w * fabs(a.sample(lc, pa + o).r - b.sample(lc, pb + o).r); ws += w;
        }
        return ws > 0 ? s / ws : 1.0;
    }

    inline float sad5(texture2d<float, access::sample> a, texture2d<float, access::sample> b, float2 pa, float2 pb) {
        // Centre-weighted: near a HUD edge the outer taps reach the moving background, the centre tap decides.
        const float2 o[5] = { float2(0, 0), float2(1.5, 0), float2(-1.5, 0), float2(0, 1.5), float2(0, -1.5) };
        const float w[5] = { 0.4, 0.15, 0.15, 0.15, 0.15 };
        float s = 0;
        for (int i = 0; i < 5; i++) s += w[i] * fabs(a.sample(lc, pa + o[i]).r - b.sample(lc, pb + o[i]).r);
        return s;
    }

    // P3_SHADOW: illumination-tolerant statistics of a midpoint vector on a 5-point cross (taps 2 guide px apart),
    // in float. delta_i = b_i - a_i; x = mean delta, y = Ez = mean |delta_i - mean delta| (the zero-mean cost),
    // z = corr = cov / sqrt(vA vB + eps), w = min(sqrt(vA), sqrt(vB)) (texture). Correspondence only: the warp never
    // applies the mean change or a gain to the displayed pixels.
    inline float4 zmStats(texture2d<float, access::sample> a, texture2d<float, access::sample> b, float2 pa, float2 pb) {
        const float2 o[5] = { float2(0, 0), float2(2, 0), float2(-2, 0), float2(0, 2), float2(0, -2) };
        float va[5], vb[5], ma = 0, mb = 0;
        for (int i = 0; i < 5; i++) { va[i] = a.sample(lc, pa + o[i]).r; vb[i] = b.sample(lc, pb + o[i]).r; ma += va[i]; mb += vb[i]; }
        ma *= 0.2; mb *= 0.2;
        float md = mb - ma, ez = 0, cv = 0, sa = 0, sb = 0;
        for (int i = 0; i < 5; i++) {
            float da = va[i] - ma, db = vb[i] - mb;
            ez += fabs(db - da); cv += da * db; sa += da * da; sb += db * db;
        }
        return float4(md, 0.2 * ez, cv / sqrt(sa * sb + 1e-8), sqrt(0.2 * min(sa, sb)));
    }

    // Zero-mean cost of a vector at guide px m (P3_SHADOW pixels in the soft upsample).
    inline float zmCost(texture2d<float, access::sample> ga, texture2d<float, access::sample> gb, float2 m, float2 d) {
        return zmStats(ga, gb, m + TA * d, m - TB * d).y;
    }

    // A vector whose path (endpoints and quarter points) crosses a static-edge cell carries content through the HUD
    // layer (road pulled into the minimap, a panel border torn open): penalised.
    inline float crossPen(device const float2 *hud, int2 gs, float G, float2 m, float2 d) {
        const float f[4] = { TA, 0.5 * TA, -0.5 * TB, -TB };       // the phase's own path (t = 0.5: 0.5, 0.25, -0.25, -0.5)
        for (int k = 0; k < 4; k++) {
            int2 c = clamp(int2((m + f[k] * d) / G), int2(0), gs - 1);
            if (hud[c.y * gs.x + c.x].y > 0.5) return 0.03;
        }
        return 0.0;
    }

    // Midpoint candidate cost. kBorder: a vector with one endpoint outside the frame (content scrolling in or out)
    // has no two-sided evidence; it is judged by its distance from the local motion, just above a good match, and
    // the warp then samples the in-frame side only.
    inline float candCost(texture2d<float, access::sample> a, texture2d<float, access::sample> b, float2 m, float2 d,
                          int mode, float2 vref) {
        float2 pa = m + TA * d, pb = m - TB * d;
        float2 sz = float2(a.get_width(), a.get_height());
        if (kBorder && !inW(pa, pb, 4.0, sz)) {
            bool ia = inF(pa, sz), ib = inF(pb, sz);
            if (!ia && !ib) return 1.0;
            if (!ia || !ib) {
                // One endpoint outside: test the same vector just inside the frame (shifted so the outside endpoint
                // lands 4 px in), as the scrolling content around it moves coherently; small one-sided penalty.
                float2 po = ia ? pb : pa;
                float2 sh = clamp(po, float2(4.0), sz - 4.0) - po;
                float2 qa = pa + sh, qb = pb + sh;
                if (!(inF(qa, sz) && inF(qb, sz))) return 1.0;
                return sadP(a, b, qa, qb, sz) + 0.004 + 0.0005 * length(sh);
            }
            return sadP(a, b, pa, pb, sz);
        }
        return mode == 2 ? sad25(a, b, pa, pb) : mode != 0 ? sad9(a, b, pa, pb) : sad5(a, b, pa, pb);
    }

    // Per guide pixel m: best displacement d (A(x + d) = B(x)); midpoint samples A at m + d/2 and B at m - d/2.
    // Candidates: zero, vB of the 3×3 blocks around m, -vA of the 3×3 blocks around m. Small |d| bias keeps static
    // HUD / text on the zero vector. Out: (d.x, d.y, cost, side) ; side 0 = blend, 1 = A only, 2 = B only.
    kernel void mfg_select(texture2d<float, access::sample> ga [[texture(0)]], texture2d<float, access::sample> gb [[texture(1)]],
                           texture2d<float, access::read> vb [[texture(2)]], texture2d<float, access::read> va [[texture(3)]],
                           texture2d<half, access::write> mid [[texture(4)]], constant float2 &blk [[buffer(0)]],
                           device atomic_uint *bad [[buffer(1)]], constant float2 &glob [[buffer(2)]], constant int2 &opt [[buffer(3)]], constant float &lam [[buffer(4)]],
                           texture2d<half, access::read> fa [[texture(5)]], texture2d<half, access::read> fb [[texture(6)]],
                           device const uint *spA [[buffer(5)]], device const uint *spB [[buffer(6)]], constant float4 &sp [[buffer(7)]],
                           device const float2 *hudP [[buffer(8)]], device float2 *hudN [[buffer(9)]], constant int &hudOn [[buffer(10)]],
                           device const float2 *ema [[buffer(11)]], texture2d<half, access::write> alt [[texture(7)]],
                           device const uint *hudAnyP [[buffer(12)]], device atomic_uint *hudAnyN [[buffer(13)]],
                           uint2 id [[thread_position_in_grid]]) {
        // kHudSkip: no cell of the previous mask is on, so no crossing can be penalised (crossPen would return 0).
        const bool hudX = hudOn != 0 && (!kHudSkip || hudAnyP[0] != 0);
        #define CROSS(d) (hudX ? crossPen(hudP, int2(gs), sp.z, m, d) : 0.0)
        #define SAD(pa, pb) (kSad == 2 ? sad25(ga, gb, pa, pb) : kSad != 0 ? sad9(ga, gb, pa, pb) : sad5(ga, gb, pa, pb))
        float2 gs = float2(mid.get_width(), mid.get_height());
        if (id.x >= uint(gs.x) || id.y >= uint(gs.y)) return;
        float2 m = (float2(id) + 0.5) * sp.z;                     // grid cell centre in guide px
        int2 cells = int2(vb.get_width(), vb.get_height());
        int2 c0 = int2(m / blk);
        // Local prior: the block field at m (bilinear between block centres). Flat / aperture areas tie on SAD, the
        // prior then keeps the vector of their own block instead of a neighbour's.
        float2 cf = m / blk - 0.5;
        int2 i0 = clamp(int2(floor(cf)), int2(0), cells - 1), i1 = clamp(i0 + 1, int2(0), cells - 1);
        float2 fr = clamp(cf - floor(cf), 0.0, 1.0);
        float2 vloc = mix(mix(float2(vb.read(uint2(i0)).rg), float2(vb.read(uint2(i1.x, i0.y)).rg), fr.x),
                          mix(float2(vb.read(uint2(i0.x, i1.y)).rg), float2(vb.read(uint2(i1)).rg), fr.x), fr.y);
        float2 best = float2(0);
        float bestCost = SAD(m, m) - 0.004;                    // zero-vector bias (static HUD)
        // Neighbouring blocks mostly agree: test each distinct vector once (quarter-pel tolerance). Gathered first,
        // then scored in one loop (one inlined cost path keeps the kernel small).
        // Kept small (half precision, 20 entries): large per-thread arrays spill and slow the whole kernel.
        half2 seen[20]; half sc[20]; uchar fl[20]; int n = 1;   // fl: 1 = consistent splat, 2 = block vector (prior)
        int R = clamp(opt.x, -1, 2);
        seen[0] = half2(0); sc[0] = half(bestCost); fl[0] = 0;
        // Splatted candidates: dense endpoint vectors projected to the midpoint, foreground first. A thin pole's own
        // vector lands where the pole is at the midpoint (the symmetric match alone ties with the background there).
        if (sp.x > 0) {
            uint W = mid.get_width();
            for (int t = 0; t < 5; t++) {
                const int2 o5[5] = { int2(0, 0), int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
                int2 q = clamp(int2(id) + o5[t], int2(0), int2(gs) - 1);
                uint qi = uint(q.y) * W + uint(q.x);
                for (int sd = 0; sd < 2; sd++) {
                    uint key = sd == 0 ? spA[qi] : spB[qi];
                    if (key == 0) continue;
                    uint src = key & 0xFFFFFu;
                    uint2 sxy = uint2(src % W, src / W);
                    float2 d = sd == 0 ? -float2(fa.read(sxy).xy) : float2(fb.read(sxy).xy);
                    uchar cons = key >= (2048u << 20) ? 1 : 0;
                    int dq = -1;
                    for (int q2 = 0; q2 < n; q2++) if (all(fabs(float2(seen[q2]) - d) < 0.25)) { dq = q2; break; }
                    if (dq >= 0) { fl[dq] |= cons; continue; }
                    if (n >= 20) continue;
                    seen[n] = half2(d); fl[n] = cons; n++;
                }
            }
        }
        for (int j = -R; j <= R; j++) for (int i = -R; i <= R; i++) {
            int2 c = clamp(c0 + int2(i, j), int2(0), cells - 1);
            float2 cands[2] = { float2(vb.read(uint2(c)).rg), -float2(va.read(uint2(c)).rg) };
            for (int k = 0; k < 2; k++) {
                float2 d = cands[k];
                if (all(fabs(d) < 0.25)) continue;                       // zero already tested
                bool dup = false;
                for (int q = 1; q < n; q++) if (all(fabs(float2(seen[q]) - d) < 0.25)) { dup = true; break; }
                if (dup || n >= 20) continue;
                seen[n] = half2(d); fl[n] = 2; n++;
            }
        }
        float2 cbest = float2(0); float ccost = (fl[0] & 1) ? bestCost : 1e9;   // best forward-backward consistent splat
        float2 mbest = float2(0); float mcost = 1e9;            // P3_HUDPX: best moving vector, HUD crossing not penalised
        // Exact early exit (kSelExit): the 5×5 window stops once its partial sum, with this candidate's penalties
        // added in the same order, already reaches the score it would have to beat (bestCost, or ccost for a consistent
        // splat). Every term is non-negative, so such a candidate can never win; its score is recomputed in full only
        // if the occlusion test below reads it (bit q of ex).
        bool canExit = kSelExit && kSad == 2 && !(kP3 & P3_HUDPX) && !(kP2 & P2_MARGIN);
        uint ex = 0;
        float2 szG = float2(ga.get_width(), ga.get_height());
        for (int q = 1; q < n; q++) {
            float2 d = float2(seen[q]);
            float cr = CROSS(d), lt = (fl[q] & 2) ? lam * min(distance(d, vloc), 12.0) : 0.0;
            float2 pa = m + TA * d, pb = m - TB * d;
            if (canExit && (!kBorder || inW(pa, pb, 4.0, szG))) {
                float bnd = (fl[q] & 1) ? max(bestCost, ccost) : bestCost;
                float sx = 0, wx = 0; bool out = false;
                for (int j = -2; j <= 2 && !out; j++) {
                    for (int i = -2; i <= 2; i++) {
                        float2 o = float2(i, j) * 2.0;
                        float w = 1.0 / (1.0 + float(i * i + j * j));
                        sx += w * fabs(ga.sample(lc, pa + o).r - gb.sample(lc, pb + o).r); wx += w;
                    }
                    if (j < 2 && sx / kW25 + cr + lt >= bnd) out = true;
                }
                if (out) { ex |= 1u << q; sc[q] = half(bnd); continue; }
                float cost = sx / wx + cr + lt;
                sc[q] = half(cost);
                if (cost < bestCost) { bestCost = cost; best = d; }
                if ((fl[q] & 1) && cost < ccost) { ccost = cost; cbest = d; }
                continue;
            }
            float c1 = candCost(ga, gb, m, d, kSad, vloc);
            float cost = c1 + cr + lt;
            if ((kP3 & P3_HUDPX) && c1 < mcost) { mcost = c1; mbest = d; }
            sc[q] = half(cost);
            if (cost < bestCost) { bestCost = cost; best = d; }
            if ((fl[q] & 1) && cost < ccost) { ccost = cost; cbest = d; }
        }
        // A consistent splat that matches well enough is the occupancy at the midpoint: it wins over a cheaper vector
        // that pairs two unrelated look-alike areas (dark road under the player's car).
        float preBest = bestCost;
        bool ovr = sp.w > 0 && ccost < sp.w;
        if (ovr && (kP2 & P2_MARGIN)) {
            // Unique-match margin (repeated roof lights, railings): a splat of the wrong period is consistent too.
            // It may override a cheaper vector more than 1.5 guide px away only while that one is not clearly
            // better: C_splat - C_far <= max(0.004, 0.15 C_far).
            float cfar = 1e9;
            for (int q = 0; q < n; q++) if (distance(float2(seen[q]), cbest) > 1.5) cfar = min(cfar, float(sc[q]));
            if (ccost - cfar > max(0.004, 0.15 * cfar)) ovr = false;
        }
        if (ovr) { best = cbest; bestCost = ccost; }
        // Static HUD: evidence "a static edge is here", rising slowly and falling fast (after a settling period for the
        // long-term means); the mask turns on at 0.75 and off below 0.35. A masked cell keeps the zero vector unless
        // a good moving match clearly beats it (the player's car shifting, a cloud edge entering flat sky).
        bool masked = false, stE = false;
        half4 altv = half4(0);                                 // P3_HUDPX: the moving vector a masked cell gave up
        if (hudOn != 0) {
            uint hi = id.y * uint(gs.x) + id.x;
            float2 h = hudP[hi], hn = h;
            float zc = float(sc[0]) + 0.004;
            // Static edge: the long-term mean of the guide keeps most of the mean gradient magnitude here (HUD panel
            // border, text, the player's car outline). Flat areas have no gradient, moving texture averages out.
            int2 gmax = int2(ga.get_width() - 1, ga.get_height() - 1);
            int GW = gmax.x + 1, cnt = 0;
            for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
                int2 q = clamp(int2(m) + int2(i, j) * 2, int2(1), gmax - 1);
                int k = q.y * GW + q.x;
                float2 gm = 0.5 * float2(ema[k + 1].x - ema[k - 1].x, ema[k + GW].x - ema[k - GW].x);
                float g = length(gm);
                float2 pq = float2(q) + 0.5;                       // and both frames show it now (not an oscillation)
                bool now = fabs(ga.sample(lc, pq).r - ema[k].x) < 0.12 && fabs(gb.sample(lc, pq).r - ema[k].x) < 0.12;
                if (g > 0.02 && g > 0.6 * ema[k].y && now) cnt++;
            }
            bool st = cnt >= 2 && (hudOn & 4) == 0;
            stE = st;
            if ((hudOn & 8) == 0) {                              // the camera moves: static edges mean HUD
                hn.x = clamp(h.x + (st ? 1.0 / 16.0 : -0.25), 0.0, 1.0);
                hn.y = hn.x >= 0.75 ? 1.0 : (hn.x < 0.35 ? 0.0 : h.y);
            }
            const bool box = kPanel && inPanel(m, float2(ga.get_width(), ga.get_height()));
            if (kPairWork && box && hn.y > 0.5) atomic_fetch_add_explicit(hudAnyN + 2, 1u, memory_order_relaxed);
            if (kPairWork) hudN[hi] = hn;
            if (kPairWork && kHudSkip && hn.y > 0.5) atomic_store_explicit(hudAnyN, 1u, memory_order_relaxed);
            if ((box && hudAnyP[2] >= 6u) || (h.y > 0.5 && !(preBest < 0.03 && zc > preBest + 0.03))) {
                masked = true; best = float2(0); bestCost = zc;
            }
        }
        // Pop-up guard: a pop-up box fading in or out over a panning map changes the brightness under it, so every
        // raw match there is poor and the cheapest one is an unrelated look-alike far away (8 px mosaic). A poor cell
        // whose vector is an outlier (far from both the zero vector and the camera motion) takes the zero vector
        // (static box text, cross-faded) or the camera vector (the map seen through the box), whichever matches
        // better, when that one is not much worse than the outlier.
        bool popFB = true;
        if (kPopT > 0 && sp.y >= kPopS && !masked && distance(best, glob) > kPopR && length(best) > kPopR) {
            // Forward-backward: the anchored fields at the two endpoints send the vector back (A side: F_A ≈ -d,
            // B side: F_B ≈ d), within 1 px + 5 %. A real mover passes; a look-alike paired by chance does not.
            float tol = 1.0 + 0.05 * length(best);
            int2 fh = int2(fa.get_width() - 1, fa.get_height() - 1);
            float2 qa = m + TA * best, qb = m - TB * best;
            bool okA = distance(float2(fa.read(uint2(clamp(int2(qa / sp.z), int2(0), fh))).xy), -best) < tol;
            bool okB = distance(float2(fb.read(uint2(clamp(int2(qb / sp.z), int2(0), fh))).xy), best) < tol;
            popFB = okA && okB;
        }
        if (kPopT > 0 && !masked && !popFB && bestCost > kPopT) {
            float cz = float(sc[0]) + 0.004;
            float cg = candCost(ga, gb, m, glob, kSad, vloc);
            float2 pick = cz <= cg ? float2(0) : glob;
            float pc = min(cz, cg);
            if (pc <= bestCost + kPopM) { best = pick; bestCost = pc; }
        }
        // Occlusion: no vector fits both ends, so the midpoint pixel is background seen from one side only.
        // Take the two most different good candidates (foreground f, background g). For a guess g, one of its two
        // endpoint samples lands on the foreground; that sample is explained by f (it moved with f between frames).
        // The guess whose foreground sample is best explained wins; keep the other endpoint only.
        float side = 0;
        const float T = 0.06;
        // HUD edge: the cross taps reach the moving background, but the pixel itself did not change: keep it still.
        if (masked) {}
        else if (bestCost > T && fabs(ga.sample(lc, m).r - gb.sample(lc, m).r) < 0.008) { best = float2(0); }
        else if (bestCost > T) {
            // Scores skipped by the early exit, in full (identical arithmetic to the main loop).
            for (int q = 1; q < n; q++) if ((ex >> q) & 1) {
                float2 d = float2(seen[q]);
                sc[q] = half(candCost(ga, gb, m, d, kSad, vloc) + CROSS(d) + ((fl[q] & 2) ? lam * min(distance(d, vloc), 12.0) : 0.0));
            }
            // g = candidate nearest the camera motion, f = cheapest candidate clearly different from g.
            float2 g = float2(0); float gd = 1e9, gc = bestCost;
            for (int q = 0; q < n; q++) { float dd = distance(float2(seen[q]), glob); if (dd < gd) { gd = dd; g = float2(seen[q]); gc = float(sc[q]); } }
            float2 f = g; float altCost = 1e9;
            for (int q = 0; q < n; q++) if (distance(float2(seen[q]), g) > 1.5 && float(sc[q]) < altCost) { altCost = float(sc[q]); f = float2(seen[q]); }
            float2 cheap = best;
            best = g;
            side = 1;
            bool proven = false;
            if (altCost < 1e8) {
                float2 qa = m + TA * g, rb = m - TB * g;
                float eA = SAD(qa, qa - f);              // A's sample moved with f: foreground there, use B
                float eB = SAD(rb + f, rb);              // B's sample moved with f: foreground there, use A
                side = eA < eB ? 2 : 1;
                // Proven occlusion: one end of g clearly lands on the foreground f, and f explains it well.
                proven = min(eA, eB) < kOccE && max(eA, eB) > min(eA, eB) + kOccM;
            }
            // Unresolved bad match (P2_OCC): no proof that one side is covered. A one-sided sample along the camera
            // motion then pastes unrelated content (a dark shadow block on fast road); keep the cheapest two-sided
            // match instead, and let the low-confidence fade decide.
            if ((kP2 & P2_OCC) && !proven) { best = cheap; side = 0; }
            // P1_PROOF: the cost travels with the vector that won (the one-sided background g keeps its own score).
            else if (kSideProof) bestCost = max(bestCost, gc);
            if (kPairWork) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed);
        }
        // P3_HUDPX: a cell left on the zero vector (static HUD, or moving vectors penalised for crossing it) offers
        // its best moving vector; each pixel then decides by its own match (the road between subtitle lines moves).
        if (kP3 & P3_HUDPX) alt.write(all(fabs(best) < 0.25) && mcost < float(sc[0]) && hudOn != 0 ? half4(half2(mbest), half(mcost), 1) : altv, id);
        if (((hudOn & 3) == 2 && masked) || ((hudOn & 3) == 3 && stE)) side = 3;          // bench: FG_DEBUG_VIEW=1 shows the mask (MFG_HUDDBG=1: the evidence) white
        if (kPairWork && bestCost > 0.04) atomic_fetch_add_explicit(bad + 1, 1u, memory_order_relaxed);   // poor: fades toward the blend
        mid.write(half4(half2(best), half(bestCost), half(side)), id);
        #undef SAD
        #undef CROSS
    }

    // Midpoint grid, 1-ring pull (P2_HOLE): a cell whose match is poor (a hole in the splat, a wrong block vector on
    // fast road) tries the vectors its 8 neighbours chose. It takes the best one that clearly improves its own cost;
    // a pull that matches well also clears an occlusion side. Static-HUD cells keep their zero vector.
    // P3_SHADOW first: a two-sided cell with a poor raw match where the neighbourhood carries a distinct road vector
    // (a shadow or light sweeping over the road changes the brightness between the frames, so the raw match prefers a
    // vector that follows the shadow) scores 2 candidates, the incumbent and that road vector, by the zero-mean cost.
    // An admitted cell gets side 4: both original endpoints warped and blended with the road vector, no fade to the
    // plain blend, and no 8-px stamp in the upsample. Its .z keeps the raw cost (the zero-mean score never enters the
    // raw-cost fields).
    kernel void mfg_gridfix(texture2d<float, access::sample> ga [[texture(0)]], texture2d<float, access::sample> gb [[texture(1)]],
                            texture2d<half, access::read> gi [[texture(2)]], texture2d<half, access::write> go [[texture(3)]],
                            texture2d<half, access::read> fa [[texture(4)]], texture2d<half, access::read> fbf [[texture(5)]],
                            constant float &G [[buffer(0)]], device const float2 *hudP [[buffer(1)]], constant int &hudOn [[buffer(2)]],
                            constant float2 &thr [[buffer(3)]], device const uint *hudAnyP [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
        int2 hi = int2(gi.get_width() - 1, gi.get_height() - 1);
        if (int(id.x) > hi.x || int(id.y) > hi.y) return;
        half4 c = gi.read(id);
        float c0 = float(c.z);
        int2 gs = hi + 1;
        const bool hudX = hudOn != 0 && (!kHudSkip || hudAnyP[0] != 0);
        float2 m = (float2(id) + 0.5) * G, own = float2(c.xy);
        bool masked = (hudX && hudP[id.y * uint(gs.x) + id.x].y > 0.5)
                   || (kPanel && hudOn != 0 && hudAnyP[2] >= 6u && inPanel(m, float2(ga.get_width(), ga.get_height())));
        if ((kP3 & P3_SHADOW) && !masked && c.w == 0 && c0 >= kShE) {
            // The locally supported road vector: the neighbours' vector that most of the 8 share (within 1 px), at
            // least 3 of them, moving, and distinct from the incumbent.
            float2 nv[8];
            for (int k = 0, t = 0; k < 9; k++) {
                if (k == 4) continue;
                nv[t++] = float2(gi.read(uint2(clamp(int2(id) + int2(k % 3 - 1, k / 3 - 1), int2(0), hi))).xy);
            }
            int bs = 0; float2 alt = own;
            for (int k = 0; k < 8; k++) {
                if (distance(nv[k], own) <= 1.0 || length(nv[k]) < 1.0) continue;
                int sup = 0;
                for (int q = 0; q < 8; q++) sup += distance(nv[q], nv[k]) <= 1.0 ? 1 : 0;
                if (sup > bs) { bs = sup; alt = nv[k]; }
            }
            float2 gsz = float2(ga.get_width(), ga.get_height());
            float2 qa = m + TA * alt, qb = m - TB * alt;
            if (bs >= 3 && inW(qa, qb, 3.0, gsz) && inW(m + TA * own, m - TB * own, 3.0, gsz)) {
                float4 si = zmStats(ga, gb, m + TA * own, m - TB * own), sa = zmStats(ga, gb, qa, qb);
                bool flagged = max(fabs(si.x), fabs(sa.x)) >= kShMD && sa.w >= kShTex;
                bool admit = flagged && sa.z >= kShCorr && sa.y <= kShEz && si.y - sa.y >= kShMargin;
                if (admit && kShFB > 0) {
                    // Forward-backward: the anchored fields at the two endpoints send the road vector back
                    // (A side: F_A(x) ≈ -d, B side: F_B(x) ≈ d), within 1 px + 5 %.
                    float tol = 1.0 + 0.05 * length(alt);
                    int2 fh = int2(fa.get_width() - 1, fa.get_height() - 1);
                    bool okA = distance(float2(fa.read(uint2(clamp(int2(qa / G), int2(0), fh))).xy), -alt) < tol;
                    bool okB = distance(float2(fbf.read(uint2(clamp(int2(qb / G), int2(0), fh))).xy), alt) < tol;
                    admit = kShFB == 2 ? (okA && okB) : (okA || okB);
                }
                if (kP3Dbg == 11 && flagged) admit = false;
                if (admit) {
                    float raw = candCost(ga, gb, m, alt, kSad, alt);
                    go.write(half4(half2(alt), half(raw), 4), id);
                    return;
                }
            }
        }
        if (!(kP2 & P2_HOLE) || masked || c0 <= thr.x) { go.write(c, id); return; }
        float2 tried[8]; int nt = 0;
        float bc = c0, bt = min(c0 - 0.002, c0 * 0.85); float2 best = own; bool hit = false;
        for (int k = 0; k < 9; k++) {
            if (k == 4) continue;
            float2 d = float2(gi.read(uint2(clamp(int2(id) + int2(k % 3 - 1, k / 3 - 1), int2(0), hi))).xy);
            if (all(fabs(d - own) < 0.25)) continue;
            bool dup = false;
            for (int q = 0; q < nt; q++) if (all(fabs(tried[q] - d) < 0.25)) { dup = true; break; }
            if (dup) continue;
            tried[nt++] = d;
            float cost = candCost(ga, gb, m, d, kSad, d) + (hudX ? crossPen(hudP, gs, G, m, d) : 0.0);
            if (cost < bt && cost < bc) { bc = cost; best = d; hit = true; }
        }
        if (!hit) { go.write(c, id); return; }
        // P1_PROOF: a proven one-sided cell is not handed a different vector that brings no proof of its own.
        if (kSideProof && (c.w == 1 || c.w == 2) && bc > thr.y) { go.write(c, id); return; }
        go.write(half4(half2(best), half(bc), (c.w == 0 || bc <= thr.y) ? half(0) : c.w), id);
    }

    // Anchored dense field S -> D at guide resolution: F(x) with S(x) ≈ D(x + F). Unlike the midpoint match, a pixel
    // of a thin foreground object in S only matches D where that object went: no tie with the background vector.
    struct AnchorParams { float2 blk; float2 glob; float lam; int step; float g; float tap; float tap2; int subAll; int temporal; int pring; };
    // Anchored match cost: 3×3 taps `tap` guide px apart around S's position (cached in sv[0..8]), centre-weighted,
    // plus (tap2 > 0) a context ring of 8 taps tap2 px out (sv[9..16]), weighted like the whole inner window.
    // Returns early (≥ bound) once the inner part alone cannot beat `bound`.
    // kAExit: also stops after each row of the inner window and after each half of the ring once the partial
    // cost is surely over the bound (by 1e-6, far more than a rounding step at these costs): such a candidate loses
    // in every caller (all of them only test cost + pen < bc with bound = bc - pen), so 1e9 stands in for its cost.
    inline float sadS(thread const float *sv, texture2d<float, access::sample> D, float2 pd, float tp, float tp2, float bound, float2 ps) {
        if (kBorder && !inF(pd, float2(D.get_width(), D.get_height()))) return 1.0;   // a match may not leave the frame
        float r = 0; int t = 0;
        const float bx = bound + 1e-6;
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float w = 1.0 / (1.0 + float(i * i + j * j));
                r += w * fabs(sv[t] - D.sample(lc, pd + float2(i, j) * tp).r); t++;
            }
            if (kAExit && tp2 > 0 && j < 1 && r * (1.0 / (1.0 + 2.0 + 4.0 / 3.0)) * 0.5 >= bx) return 1e9;
        }
        r *= 1.0 / (1.0 + 2.0 + 4.0 / 3.0);                             // Σw
        if (tp2 <= 0) return r;
        r *= 0.5;
        if (r >= bound) return r;
        float c = 0;
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                if (i == 0 && j == 0) continue;
                c += fabs(sv[t] - D.sample(lc, pd + float2(i, j) * tp2).r); t++;
            }
            if (kAExit && j == -1 && r + c * (0.5 / 8.0) >= bx) return 1e9;
        }
        return r + c * (0.5 / 8.0);
    }
    // MFG_PRE: both values sadS can return for a candidate, x = the inner part alone (returned when it reaches the
    // bound), y = the whole cost (the same arithmetic as sadS).
    inline float2 sadParts(thread const float *sv, texture2d<float, access::sample> D, float2 pd, float tp, float tp2) {
        if (kBorder && !inF(pd, float2(D.get_width(), D.get_height()))) return float2(1.0);
        float r = 0; int t = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            float w = 1.0 / (1.0 + float(i * i + j * j));
            r += w * fabs(sv[t] - D.sample(lc, pd + float2(i, j) * tp).r); t++;
        }
        r *= 1.0 / (1.0 + 2.0 + 4.0 / 3.0);
        if (tp2 <= 0) return float2(r);
        r *= 0.5;
        float c = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) continue;
            c += fabs(sv[t] - D.sample(lc, pd + float2(i, j) * tp2).r); t++;
        }
        return float2(r, r + c * (0.5 / 8.0));
    }
    inline void loadS(thread float *sv, texture2d<float, access::sample> S, float2 m, float tp, float tp2) {
        int t = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) sv[t++] = S.sample(lc, m + float2(i, j) * tp).r;
        if (tp2 > 0) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) if (i != 0 || j != 0) sv[t++] = S.sample(lc, m + float2(i, j) * tp2).r;
    }
    // Field cells are P.g guide px apart (cell centre m = (id + 0.5) * g). Candidates: zero, camera motion, 3×3 blocks
    // of both VT fields (distinct ones only), with a pull toward the local block field.
    kernel void mfg_anchor(texture2d<float, access::sample> S [[texture(0)]], texture2d<float, access::sample> D [[texture(1)]],
                           texture2d<float, access::read> vs [[texture(2)]], texture2d<float, access::read> vd [[texture(3)]],
                           texture2d<half, access::write> F [[texture(4)]], constant AnchorParams &P [[buffer(0)]],
                           texture2d<half, access::read> ps [[texture(5)]], texture2d<half, access::read> po [[texture(6)]],
                           device float4 *pre [[buffer(1)]], threadgroup half2 *triedTG [[threadgroup(0)]],
                           uint2 id [[thread_position_in_grid]], uint tix [[thread_index_in_threadgroup]]) {
        if (id.x >= F.get_width() || id.y >= F.get_height()) return;
        float2 m = (float2(id) + 0.5) * P.g;
        float sv[17]; loadS(sv, S, m, kTap, kTap2);
        uint pix = 2 * (id.y * F.get_width() + id.x);
        if (kAPhase == 1) {
            // Before the motion search: the zero vector's cost and both temporal seeds' (inner, whole) costs.
            float2 tA = 0, tB = 0;
            if (P.temporal != 0) {
                tA = sadParts(sv, D, m + float2(ps.read(id).xy), kTap, kTap2);
                tB = sadParts(sv, D, m - float2(po.read(id).xy), kTap, kTap2);
            }
            pre[pix] = float4(sadS(sv, D, m, kTap, kTap2, 1e9, m), tA, tB.x);
            pre[pix + 1] = float4(tB.y, 0, 0, 0);
            return;
        }
        int2 cells = int2(vs.get_width(), vs.get_height());
        int2 c0 = int2(m / P.blk);
        float2 cf = m / P.blk - 0.5;
        int2 i0 = clamp(int2(floor(cf)), int2(0), cells - 1), i1 = clamp(i0 + 1, int2(0), cells - 1);
        float2 fr = clamp(cf - floor(cf), 0.0, 1.0);
        float2 vloc = mix(mix(float2(vs.read(uint2(i0)).rg), float2(vs.read(uint2(i1.x, i0.y)).rg), fr.x),
                          mix(float2(vs.read(uint2(i0.x, i1.y)).rg), float2(vs.read(uint2(i1)).rg), fr.x), fr.y);
        // Distinct-vector list in threadgroup memory: a per-thread array with a dynamic index would live in slow
        // per-thread memory or take registers the match loop needs (texture latency is what limits this kernel).
        threadgroup half2 *tried = triedTG + tix * 22;
        int nt = 0;
        float2 best = float2(0);
        float4 pr0 = kAPhase == 2 ? pre[pix] : float4(0), pr1 = kAPhase == 2 ? pre[pix + 1] : float4(0);
        float bc = (kAPhase == 2 ? pr0.x : sadS(sv, D, m, kTap, kTap2, 1e9, m)) - 0.004;
        tried[nt++] = half2(0);
        for (int k = -3; k < 18; k++) {
            float2 d;
            if (k < -1) {                                   // previous pair: same side, and the other side reversed
                if (P.temporal == 0) continue;
                d = k == -3 ? float2(ps.read(id).xy) : -float2(po.read(id).xy);
            }
            else if (k < 0) d = P.glob;
            else {
                int2 c = clamp(c0 + int2((k >> 1) % 3 - 1, (k >> 1) / 3 - 1), int2(0), cells - 1);
                d = (k & 1) ? -float2(vd.read(uint2(c)).rg) : float2(vs.read(uint2(c)).rg);
            }
            bool dup = false;
            for (int q = 0; q < nt; q++) if (all(fabs(float2(tried[q]) - d) < 0.25)) { dup = true; break; }
            if (dup) continue;
            tried[nt++] = half2(d);
            float pen = P.lam * min(distance(d, vloc), 12.0);
            float raw;
            if (kAPhase == 2 && k < -1) {
                // The seed's scores from before the search, returned as sadS would with this bound.
                float2 pp = k == -3 ? pr0.yz : float2(pr0.w, pr1.x);
                raw = pp.x >= bc - pen ? pp.x : pp.y;
            } else raw = sadS(sv, D, m + d, kTap, kTap2, bc - pen, m);
            float cost = raw + pen;
            if (cost < bc) { bc = cost; best = d; }
        }
        F.write(half4(half2(best), half(bc), 0), id);
    }

    // Propagation on an anchored field: the 8 cells `step` away (distinct vectors only) and, on the step-1 pass (or
    // every pass with subAll), ±0.5 px around the winner (sub-pixel).
    kernel void mfg_anchor_prop(texture2d<float, access::sample> S [[texture(0)]], texture2d<float, access::sample> D [[texture(1)]],
                                texture2d<half, access::read> Fi [[texture(2)]], texture2d<half, access::write> Fo [[texture(3)]],
                                constant AnchorParams &P [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
        int2 hi = int2(Fi.get_width() - 1, Fi.get_height() - 1);
        if (int(id.x) > hi.x || int(id.y) > hi.y) return;
        float2 m = (float2(id) + 0.5) * P.g;
        half4 c = Fi.read(id);
        float2 own = float2(c.xy), best = own;
        float bc = float(c.z);
        float sv[17]; bool loaded = false;
        const float t2 = kPring ? kTap2 : 0.0;     // context ring in the propagation passes too?
        if (!kPring) { loadS(sv, S, m, kTap, t2); loaded = true; bc = sadS(sv, D, m + own, kTap, t2, 1e9, m); }
        float2 cd[8];                               // the 8 neighbours, distinct-vector test on registers
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int kk = k < 4 ? k : k + 1;
            cd[k] = float2(Fi.read(uint2(clamp(int2(id) + int2(kk % 3 - 1, kk / 3 - 1) * P.step, int2(0), hi))).xy);
        }
        uint tried = 0;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float2 d = cd[k];
            bool dup = all(fabs(own - d) < 0.25);
            #pragma unroll
            for (int q = 0; q < k; q++) dup = dup || (((tried >> q) & 1) && all(fabs(cd[q] - d) < 0.25));
            if (dup) continue;
            tried |= 1u << k;
            if (!loaded) { loadS(sv, S, m, kTap, t2); loaded = true; }
            float pen = P.lam * min(distance(d, own), 12.0);
            float cost = sadS(sv, D, m + d, kTap, t2, bc - pen, m) + pen;
            if (cost < bc) { bc = cost; best = d; }
        }
        if (P.step == 1 || kSubAll) {
            if (!loaded) loadS(sv, S, m, kTap, t2);
            const float2 sub[4] = { float2(0.5, 0), float2(-0.5, 0), float2(0, 0.5), float2(0, -0.5) };
            float2 b0 = best;
            // P2_SUBPIX on the last pass: the four offsets are scored in full, then a parabola per axis through
            // (-0.5, 0, +0.5) gives a sub-pixel minimum (bounded to ±0.5) for a confident winner on an edge; it is
            // kept only if its own resampled cost is lower.
            bool fit = (kP2 & P2_SUBPIX) && P.step == 1 && bc < kSubC;
            float cs[4];
            for (int k = 0; k < 4; k++) {
                float2 d = b0 + sub[k];
                float raw = sadS(sv, D, m + d, kTap, t2, fit ? 1e9 : bc - 0.002, m);
                cs[k] = raw;
                float cost = raw + 0.002;
                if (cost < bc) { bc = cost; best = d; }
            }
            if (fit) {
                float c0 = sadS(sv, D, m + b0, kTap, t2, 1e9, m);
                float2 o = 0;
                float dx = cs[0] - 2.0 * c0 + cs[1], dy = cs[2] - 2.0 * c0 + cs[3];
                if (dx > 0.004) o.x = clamp(0.25 * (cs[1] - cs[0]) / dx, -0.5, 0.5);
                if (dy > 0.004) o.y = clamp(0.25 * (cs[3] - cs[2]) / dy, -0.5, 0.5);
                if (any(fabs(o) > 0.06)) {
                    float2 d = b0 + o;
                    float cost = sadS(sv, D, m + d, kTap, t2, bc, m);
                    if (cost < bc) { bc = cost; best = d; }
                }
            }
        }
        Fo.write(half4(half2(best), half(bc), 0), id);
    }

    // Forward splat of an anchored field to the midpoint (nearest pixel). Collisions: the vector most different from
    // the camera motion wins (foreground / HUD over background), key = priority << 20 | source index.
    // P.z: midpoint vector d = P.z * F (A side -1, B side +1); P.w: max match cost to splat.
    // Forward-backward check first: a source pixel whose vector the other side's field does not send back (it is
    // covered at the other end, e.g. road sliding under the player's car) ranks below every consistent one.
    kernel void mfg_splat(texture2d<half, access::read> F [[texture(0)]], device atomic_uint *sp [[buffer(0)]],
                          constant float4 &P [[buffer(1)]], constant float &G [[buffer(2)]],
                          texture2d<half, access::read> Fo [[texture(1)]], device const float2 *hud [[buffer(3)]],
                          constant int &hudOn [[buffer(4)]], device const uint *hudAnyP [[buffer(5)]], device atomic_uint *reach [[buffer(8)]],
                          uint2 id [[thread_position_in_grid]]) {
        uint W = F.get_width(), H = F.get_height();
        if (id.x >= W || id.y >= H) return;
        half4 c = F.read(id);
        if (float(c.z) > P.w) return;
        float2 v = float2(c.xy);
        // MFG_REACH: the largest vertical component a splatted vector can bring into the selection, 1/16 px.
        if (kReach) atomic_fetch_max_explicit(reach, uint(ceil(fabs(v.y) * 16.0)), memory_order_relaxed);
        float2 t = ((float2(id) + 0.5) * G + (P.z < 0 ? TA : TB) * v) / G;   // A side (P.z < 0) moves t of its way, B side 1 - t              // target cell
        if (any(t < 0.0) || t.x >= float(W) || t.y >= float(H)) return;
        float2 d = P.z * v;
        int2 o = int2(floor(((float2(id) + 0.5) * G + v) / G));
        bool cons = false;
        if (all(o >= 0) && o.x < int(W) && o.y < int(H)) cons = distance(float2(Fo.read(uint2(o)).xy), -v) < 1.0 + 0.05 * length(v);
        uint pr = (cons ? 2048u : 1u) + uint(clamp(distance(d, P.xy) * 16.0, 0.0, 2046.0));
        uint2 q = uint2(t);
        if (hudOn != 0 && (!kHudSkip || hudAnyP[0] != 0) && (hud[id.y * W + id.x].y > 0.5 || hud[q.y * W + q.x].y > 0.5)) return;   // static HUD
        atomic_fetch_max_explicit(&sp[q.y * W + q.x], (pr << 20) | (id.y * W + id.x), memory_order_relaxed);
    }

    // 4x (MFG_SPLAT3): mfg_splat for t = 0.25, 0.5 and 0.75 in one traversal (same arithmetic per phase, the phase
    // times as compile-time constants like the per-phase kernels), into sp0 / sp1 / sp2.
    kernel void mfg_splat3(texture2d<half, access::read> F [[texture(0)]], device atomic_uint *sp0 [[buffer(0)]],
                           constant float4 &P [[buffer(1)]], constant float &G [[buffer(2)]],
                           texture2d<half, access::read> Fo [[texture(1)]], device const float2 *hud [[buffer(3)]],
                           constant int &hudOn [[buffer(4)]], device const uint *hudAnyP [[buffer(5)]],
                           device atomic_uint *sp1 [[buffer(6)]], device atomic_uint *sp2 [[buffer(7)]], device atomic_uint *reach [[buffer(8)]],
                           uint2 id [[thread_position_in_grid]]) {
        uint W = F.get_width(), H = F.get_height();
        if (id.x >= W || id.y >= H) return;
        half4 c = F.read(id);
        if (float(c.z) > P.w) return;
        float2 v = float2(c.xy);
        // MFG_REACH: the largest vertical component a splatted vector can bring into the selection, 1/16 px.
        if (kReach) atomic_fetch_max_explicit(reach, uint(ceil(fabs(v.y) * 16.0)), memory_order_relaxed);
        float2 d = P.z * v;
        int2 o = int2(floor(((float2(id) + 0.5) * G + v) / G));
        bool cons = false;
        if (all(o >= 0) && o.x < int(W) && o.y < int(H)) cons = distance(float2(Fo.read(uint2(o)).xy), -v) < 1.0 + 0.05 * length(v);
        uint pr = (cons ? 2048u : 1u) + uint(clamp(distance(d, P.xy) * 16.0, 0.0, 2046.0));
        bool hudX = hudOn != 0 && (!kHudSkip || hudAnyP[0] != 0);
        bool srcHud = hudX && hud[id.y * W + id.x].y > 0.5;
        uint key = (pr << 20) | (id.y * W + id.x);
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const float ta = k == 0 ? 0.25 : k == 1 ? 0.5 : 0.75, tb = 1.0 - ta;
            float2 t = ((float2(id) + 0.5) * G + (P.z < 0 ? ta : tb) * v) / G;
            if (any(t < 0.0) || t.x >= float(W) || t.y >= float(H)) continue;
            uint2 q = uint2(t);
            if (srcHud || (hudX && hud[q.y * W + q.x].y > 0.5)) continue;
            device atomic_uint *sp = k == 0 ? sp0 : k == 1 ? sp1 : sp2;
            atomic_fetch_max_explicit(&sp[q.y * W + q.x], key, memory_order_relaxed);
        }
    }

    // Grid field (cells G guide px apart) -> per guide pixel: where the 4 surrounding cells disagree, each pixel takes
    // the one whose vector matches it best (3×3 symmetric SAD), so object outlines follow the pixels, not the grid.
    // Upsample cost of one cell's vector at m: 0.5 sad9 + 0.5 sad5 (the shared centre tap read once), summed in the
    // same order as the two windows on their own. Exits early (returning a value ≥ bound) once the sad9 part alone
    // cannot get under `bound`: every term is non-negative, so the partial sum is a lower bound of the full cost.
    inline float upCost(texture2d<float, access::sample> ga, texture2d<float, access::sample> gb, float2 m, float2 d, float bound) {
        float2 pa = m + TA * d, pb = m - TB * d;
        float c0 = fabs(ga.sample(lc, pa).r - gb.sample(lc, pb).r);
        float s9 = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            float2 o = float2(i, j) * 2.0;
            float w = (i == 0 && j == 0) ? 0.2 : 0.1;
            s9 += w * ((i == 0 && j == 0) ? c0 : fabs(ga.sample(lc, pa + o).r - gb.sample(lc, pb + o).r));
        }
        if (s9 * 0.5 >= bound) return s9 * 0.5;
        const float2 o5[4] = { float2(1.5, 0), float2(-1.5, 0), float2(0, 1.5), float2(0, -1.5) };
        float s5 = 0.4 * c0;
        for (int i = 0; i < 4; i++) s5 += 0.15 * fabs(ga.sample(lc, pa + o5[i]).r - gb.sample(lc, pb + o5[i]).r);
        return s9 * 0.5 + 0.5 * s5;
    }

    // Grid field -> vector of guide pixel id (see mfg_upsample). The nearest cell is one of the 4 surrounding ones;
    // identical vectors are scored once (first-wins tie order kept), the nearest one first as the early-exit bound.
    inline half4 upPick(texture2d<float, access::sample> ga, texture2d<float, access::sample> gb, texture2d<half, access::read> q,
                        float G, uint2 id) {
        int2 hi = int2(q.get_width() - 1, q.get_height() - 1);
        float2 m = float2(id) + 0.5;
        float2 u = m / G - 0.5;
        int2 c0 = int2(floor(u));
        half4 v[4]; int k = 0;
        for (int j = 0; j <= 1; j++) for (int i = 0; i <= 1; i++) v[k++] = q.read(uint2(clamp(c0 + int2(i, j), int2(0), hi)));
        int2 cn = int2(floor(u + 0.5)) - c0;                         // 0 or 1 per axis
        int ni = cn.y * 2 + cn.x;
        half4 near = v[ni];
        bool same = true;
        for (int t = 0; t < 4; t++) if (any(fabs(float2(v[t].xy) - float2(near.xy)) >= 0.25) || v[t].w != near.w) same = false;
        // P2_UPZ: the fade cost follows the pixel, not the cell: the four cells' costs interpolated bilinearly
        // (side-0 cells only), so a poor cell fades in smoothly instead of as an 8 px block.
        float2 fr = clamp(u - float2(c0), 0.0, 1.0);
        float zb = float(near.z);
        if (kP2 & P2_UPZ) {
            float zs = 0, ws = 0;
            for (int t = 0; t < 4; t++) {
                float w = (t & 1 ? fr.x : 1.0 - fr.x) * (t & 2 ? fr.y : 1.0 - fr.y);
                if (v[t].w == 0) { zs += w * float(v[t].z); ws += w; }
            }
            if (ws > 0) zb = zs / ws;
        }
        if (same) return (kP2 & P2_UPZ) && near.w == 0 ? half4(near.xy, half(zb), near.w) : near;
        // Side 4 (P3_SHADOW): a two-sided cell scored by the zero-mean cost, never stamped as a one-sided tile.
        bool nOne = near.w != 0 && near.w != 4;
        if (nOne && !(kP2 & P2_UPSIDE)) return near;
        float2 gsz = float2(ga.get_width(), ga.get_height());
        // Score of candidate t; the lowest score wins, ties go to the lowest index (the original loop order).
        int bi = -1; float bc = 1e9;
        for (int r = 0; r < 4; r++) {
            int t = r == 0 ? ni : (r <= ni ? r - 1 : r);             // nearest first, then the others in order
            if (v[t].w != 0 && v[t].w != 4) continue;
            bool dup = false;                                        // an identical vector at a lower index scores the same
            for (int s = 0; s < t; s++) if (v[s].w == v[t].w && all(v[s].xy == v[t].xy)) { dup = true; break; }
            if (dup) continue;
            float2 d = float2(v[t].xy);
            bool z = all(fabs(d) < 0.25);
            float c;
            if (kBorder && !(inF(m + TA * d, gsz) && inF(m - TB * d, gsz))) c = 0.04 + 0.002 * distance(d, float2(near.xy));   // one-sided: keep the nearest cell's choice
            else {
                // Exit bound with a small margin: only a partial sum that is surely worse than the best so far exits.
                float bnd = bi < 0 ? 1e9 : bc + (z ? 0.004 : 0.0) + 1e-5;
                c = v[t].w == 4 ? zmCost(ga, gb, m, d) : upCost(ga, gb, m, d, bnd);
            }
            if (z) c -= 0.004;
            if (c < bc || (c == bc && t < bi)) { bc = c; bi = t; }
        }
        if (!(kP2 & (P2_UPZ | P2_UPSIDE))) return bi < 0 ? near : v[bi];
        // P2_UPSIDE: the bilinear blend of the side-0 cells' vectors is one more candidate (a smooth field such as
        // fast road keeps its gradient instead of stair-stepping between cells), and a pixel of a one-sided cell
        // takes a two-sided vector when it matches well here.
        half4 r = bi < 0 ? near : v[bi];
        if (kP2 & P2_UPSIDE) {
            float2 vs = 0; float ws = 0;
            for (int t = 0; t < 4; t++) {
                float w = (t & 1 ? fr.x : 1.0 - fr.x) * (t & 2 ? fr.y : 1.0 - fr.y);
                if (v[t].w == 0) { vs += w * float2(v[t].xy); ws += w; }
            }
            if (ws > 0) {
                float2 d = vs / ws;
                if (inF(m + TA * d, gsz) && inF(m - TB * d, gsz)) {
                    float c = upCost(ga, gb, m, d, bi < 0 ? 1e9 : bc - 1e-4);
                    if (c < bc - 1e-4) { bc = c; r = half4(half2(d), 0, 0); bi = 4; }
                }
            }
            if (nOne) {
                if (bi < 0 || bc > 0.06) return near;            // nothing two-sided fits: keep the occlusion side
                return half4(r.xy, half(bc), 0);
            }
        }
        if (bi < 0) return near;
        return half4(r.xy, (kP2 & P2_UPZ) ? half(kUpZ == 1 ? zb : (kUpZ == 2 ? bc : max(zb, bc))) : r.z, r.w);
    }

    kernel void mfg_upsample(texture2d<float, access::sample> ga [[texture(0)]], texture2d<float, access::sample> gb [[texture(1)]],
                             texture2d<half, access::read> q [[texture(2)]], texture2d<half, access::write> mid [[texture(3)]],
                             constant float &G [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= mid.get_width() || id.y >= mid.get_height()) return;
        mid.write(upPick(ga, gb, q, G, id), id);
    }

    // 3×3 vector median on the selected field: a pixel whose vector disagrees with its neighbours (ties in flat or
    // repetitive areas flip between candidates frame to frame = shimmer) takes the vector closest to all 9. Guarded:
    // only when that vector matches this pixel nearly as well (static HUD keeps its zero vector, real motion edges
    // keep theirs), and never on occlusion pixels (their side choice is per pixel).
    kernel void mfg_smooth(texture2d<float, access::sample> ga [[texture(0)]], texture2d<float, access::sample> gb [[texture(1)]],
                           texture2d<half, access::read> mid [[texture(2)]], texture2d<half, access::write> outv [[texture(3)]],
                           uint2 id [[thread_position_in_grid]]) {
        int2 hi = int2(mid.get_width() - 1, mid.get_height() - 1);
        if (int(id.x) > hi.x || int(id.y) > hi.y) return;
        half4 c = mid.read(id);
        if (c.w != 0) { outv.write(c, id); return; }
        float2 v[9]; int k = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++)
            v[k++] = float2(mid.read(uint2(clamp(int2(id) + int2(i, j), int2(0), hi))).xy);
        int bi = 4; float bs = 1e9;
        for (int a = 0; a < 9; a++) {
            float s = 0;
            for (int b = 0; b < 9; b++) { float2 d = fabs(v[a] - v[b]); s += d.x + d.y; }
            if (s < bs) { bs = s; bi = a; }
        }
        float2 med = v[bi];
        if (all(fabs(med - v[4]) < 0.25)) { outv.write(c, id); return; }
        float2 m = float2(id) + 0.5;
        float cost = sad5(ga, gb, m + TA * med, m - TB * med);
        if (cost <= float(c.z) + 0.006) outv.write(half4(half2(med), half(cost), 0), id);
        else outv.write(c, id);
    }

    // Propagation: own vector, the vectors chosen `step` guide px away (8 directions) and ±1 px around its own;
    // lowest SAD with a small pull toward its own vector wins. Occlusion pixels keep their side and vector.
    kernel void mfg_refine(texture2d<float, access::sample> ga [[texture(0)]], texture2d<float, access::sample> gb [[texture(1)]],
                           texture2d<half, access::read> mid [[texture(2)]], texture2d<half, access::write> outv [[texture(3)]],
                           constant int &step [[buffer(0)]], constant float &lam [[buffer(1)]], constant int2 &opt [[buffer(2)]],
                           uint2 id [[thread_position_in_grid]]) {
        int2 hi = int2(mid.get_width() - 1, mid.get_height() - 1);
        if (int(id.x) > hi.x || int(id.y) > hi.y) return;
        half4 c = mid.read(id);
        if (c.w != 0) { outv.write(c, id); return; }
        float2 m = float2(id) + 0.5, own = float2(c.xy), best = own;
        #define SADR(pa, pb) (opt.y == 2 ? sad25(ga, gb, pa, pb) : opt.y != 0 ? sad9(ga, gb, pa, pb) : sad5(ga, gb, pa, pb))
        float bc = SADR(m + TA * own, m - TB * own);
        if (all(fabs(own) < 0.25)) bc -= 0.004;                         // keep the static-HUD bias
        float2 cand[12]; int n = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) continue;
            cand[n++] = float2(mid.read(uint2(clamp(int2(id) + int2(i, j) * step, int2(0), hi))).xy);
        }
        cand[n++] = own + float2(1, 0); cand[n++] = own - float2(1, 0); cand[n++] = own + float2(0, 1); cand[n++] = own - float2(0, 1);
        for (int k = 0; k < n; k++) {
            float2 d = cand[k];
            if (all(fabs(d - own) < 0.25)) continue;
            float cost = SADR(m + TA * d, m - TB * d) + lam * min(distance(d, own), 12.0);
            if (all(fabs(d) < 0.25)) cost -= 0.004;
            if (cost < bc) { bc = cost; best = d; }
        }
        #undef SADR
        outv.write(half4(half2(best), half(bc), 0), id);
    }

    kernel void mfg_ema(texture2d<float, access::sample> g [[texture(0)]], device float2 *M [[buffer(0)]],
                        constant float &rate [[buffer(1)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= g.get_width() || id.y >= g.get_height()) return;
        uint i = id.y * g.get_width() + id.x;
        float2 p = float2(id) + 0.5;
        float2 gr = 0.5 * float2(g.sample(lc, p + float2(1, 0)).r - g.sample(lc, p - float2(1, 0)).r,
                                 g.sample(lc, p + float2(0, 1)).r - g.sample(lc, p - float2(0, 1)).r);
        M[i] = mix(M[i], float2(g.sample(lc, p).r, length(gr)), rate);
    }

    inline bool inside(float2 p, float2 s) { return all(p >= 0.0) && all(p <= s); }
    // P3_EDGE: weight of a sample by its distance inside the frame (0 at the edge or outside, 1 from M px in).
    inline float edgeW(float2 p, float2 s, float M) { return clamp(min(min(p.x, p.y), min(s.x - p.x, s.y - p.y)) / M, 0.0, 1.0); }

    // Warp of one luma pixel (full res; v in guide px, ×2 here) / one CbCr texel (guide res) with field value v.
    // Warp before the low-confidence fade; f = the fade amount (toward the plain blend at the pixel).
    // rej (subtitle guard, anti-copy): bit 1 = the A sample lands on a glyph of A, bit 2 = the B sample on a glyph of
    // B; a rejected side is dropped and the other valid world sample taken (neither: A at the pixel).
    // Side 4 (P3_SHADOW, admitted shadow cell): both endpoints, no fade.
    inline float warpY0(texture2d<float, access::sample> ya, texture2d<float, access::sample> yb, float4 v, uint2 id, float2 s, float2 fb, thread float &f, uint rej) {
        float2 p = float2(id) + 0.5, d = v.xy * 2.0;
        float2 pa = p + TA * d, pb = p - TB * d;
        bool okA = inside(pa, s) && !(rej & 1), okB = inside(pb, s) && !(rej & 2);
        float a = ya.sample(lc, pa).r, b = yb.sample(lc, pb).r;
        float o = (v.w == 1 || !okB) && okA ? a : ((v.w == 2 || !okA) && okB ? b : (okA && okB ? BLT(a, b) :
                  rej ? BLT(ya.sample(lc, p).r, yb.sample(lc, p).r) : ya.sample(lc, p).r));   // both glyph-rejected: the plain blend
        if ((kP3 & P3_EDGE) && v.w == 0 && !inW(pa, pb, 8.0, s)) {   // the side leaving the frame fades out over 8 px
            float wa = okA ? edgeW(pa, s, 8.0) : 0.0, wb = okB ? edgeW(pb, s, 8.0) : 0.0;
            if (kT != 0.5) { wa *= TB; wb *= TA; }
            if (wa + wb > 0) o = (wa * a + wb * b) / (wa + wb);
        }
        f = v.w == 0 && (!kBorder || (okA && okB) || (kP3 & P3_EDGE)) ? smoothstep(fb.x, fb.y, v.z) : 0.0;
        if (kP3Dbg == 4) { f = 0; return (rej & 1) ? 1.0 : (rej & 2) ? 0.6 : 0.0; }
        return o;
    }
    // The plain blend at the pixel (the low-confidence fade target); A alone at a glyph onset (B's glyph stays out).
    inline float plainY(texture2d<float, access::sample> ya, texture2d<float, access::sample> yb, uint2 id, bool onset) {
        float2 p = float2(id) + 0.5;
        return onset ? ya.sample(lc, p).r : BLT(ya.sample(lc, p).r, yb.sample(lc, p).r);
    }
    inline float warpY(texture2d<float, access::sample> ya, texture2d<float, access::sample> yb, float4 v, uint2 id, float2 s, float2 fb, uint rej, bool onset) {
        float k; float o = warpY0(ya, yb, v, id, s, fb, k, rej);
        if (k > 0) o = mix(o, plainY(ya, yb, id, onset), k);
        return o;
    }
    inline float2 warpC0(texture2d<float, access::sample> ca, texture2d<float, access::sample> cb, float4 v, uint2 id, float2 s, float2 fb, thread float &f, uint rej) {
        float2 p = float2(id) + 0.5, d = v.xy;
        float2 pa = p + TA * d, pb = p - TB * d;
        bool okA = inside(pa, s) && !(rej & 1), okB = inside(pb, s) && !(rej & 2);
        float2 a = ca.sample(lc, pa).rg, b = cb.sample(lc, pb).rg;
        float2 o = (v.w == 1 || !okB) && okA ? a : ((v.w == 2 || !okA) && okB ? b : (okA && okB ? BLT(a, b) :
                   rej ? BLT(ca.sample(lc, p).rg, cb.sample(lc, p).rg) : ca.sample(lc, p).rg));
        if ((kP3 & P3_EDGE) && v.w == 0 && !inW(pa, pb, 4.0, s)) {
            float wa = okA ? edgeW(pa, s, 4.0) : 0.0, wb = okB ? edgeW(pb, s, 4.0) : 0.0;
            if (kT != 0.5) { wa *= TB; wb *= TA; }
            if (wa + wb > 0) o = (wa * a + wb * b) / (wa + wb);
        }
        f = v.w == 0 && (!kBorder || (okA && okB) || (kP3 & P3_EDGE)) ? smoothstep(fb.x, fb.y, v.z) : 0.0;
        return o;
    }
    inline float2 plainC(texture2d<float, access::sample> ca, texture2d<float, access::sample> cb, uint2 id, bool onset) {
        float2 p = float2(id) + 0.5;
        return onset ? ca.sample(lc, p).rg : BLT(ca.sample(lc, p).rg, cb.sample(lc, p).rg);
    }
    inline float2 warpC(texture2d<float, access::sample> ca, texture2d<float, access::sample> cb, float4 v, uint2 id, float2 s, float2 fb, uint rej, bool onset) {
        float k; float2 o = warpC0(ca, cb, v, id, s, fb, k, rej);
        if (k > 0) o = mix(o, plainC(ca, cb, id, onset), k);
        return o;
    }

    // Full-res luma: guide vectors are in guide pixels (half res): ×2 here.
    kernel void mfg_warp_y(texture2d<float, access::sample> ya [[texture(0)]], texture2d<float, access::sample> yb [[texture(1)]],
                           texture2d<half, access::read> mid [[texture(2)]], texture2d<float, access::write> yo [[texture(3)]],
                           constant int &dbg [[buffer(0)]], constant float2 &fb [[buffer(1)]], uint2 id [[thread_position_in_grid]]) {
        float2 s = float2(yo.get_width(), yo.get_height());
        if (dbg == 1) { float4 v = float4(mid.read(id / 2)); yo.write(float4(0.1 + 0.3 * v.w + (v.z > 0.06 ? 0.1 : 0)), id); return; }
        if (dbg == 2) { float4 v = float4(mid.read(id / 2)); yo.write(float4(0.5 + v.x / 50.0), id); return; }
        if (dbg == 3) { float4 v = float4(mid.read(id / 2)); yo.write(float4(0.06 + min(length(v.xy) / 30.0, 0.9)), id); return; }
        if (dbg == 4) { float4 v = float4(mid.read(id / 2)); yo.write(float4(0.06 + min(float(v.z) * 10.0, 0.9)), id); return; }
        if (dbg == 5) { float4 v = float4(mid.read(id / 4)); yo.write(float4(0.06 + min(length(v.xy) / 30.0, 0.9)), id); return; }
        if (id.x >= uint(s.x) || id.y >= uint(s.y)) return;
        float4 v = float4(mid.read(min(id / 2, uint2(mid.get_width() - 1, mid.get_height() - 1))));
        yo.write(float4(warpY(ya, yb, v, id, s, fb, 0, false)), id);
    }

    // Chroma plane is at guide resolution: vectors apply as-is.
    kernel void mfg_warp_c(texture2d<float, access::sample> ca [[texture(0)]], texture2d<float, access::sample> cb [[texture(1)]],
                           texture2d<half, access::read> mid [[texture(2)]], texture2d<float, access::write> co [[texture(3)]],
                           constant float2 &fb [[buffer(1)]], uint2 id [[thread_position_in_grid]]) {
        float2 s = float2(co.get_width(), co.get_height());
        if (id.x >= uint(s.x) || id.y >= uint(s.y)) return;
        co.write(float4(warpC(ca, cb, float4(mid.read(id)), id, s, fb, 0, false), 0, 1), id);
    }

    // Subtitle guard (P3_GLYPH), pair-local: subtitle / pop-up text inside the configured band (rows band.x to
    // band.y of the guide), found in this pair alone (separate from the learned static-HUD mask), on normalized luma.
    // Stroke test: on the H and V axes at radii 1 and 2 px, dl = I(p) - I(p - r axis), dr = I(p) - I(p + r axis); with
    // the same nonzero sign, strength = sign(dl) min(|dl|, |dr|) (the strongest of the four).
    inline float strokeS(texture2d<float, access::sample> t, float2 p) {
        float c = t.sample(lc, p).r, best = 0;
        for (int ax = 0; ax < 2; ax++) for (int r = 1; r <= 2; r++) {
            float2 o = ax == 0 ? float2(r, 0) : float2(0, r);
            float dl = 1.1644 * (c - t.sample(lc, p - o).r), dr = 1.1644 * (c - t.sample(lc, p + o).r);
            if (dl * dr > 0) { float st = sign(dl) * min(fabs(dl), fabs(dr)); if (fabs(st) > fabs(best)) best = st; }
        }
        return best;
    }
    // Seeds, one thread per guide px of the band (its 2×2 luma px). Bits per luma px q: q = glyph in A, 4 + q = glyph
    // in B, 8 + q = the same glyph in both (steady: shown as the blend of A and B at the same screen position).
    //   Steady: paired strokes (same sign, both at least kGStroke), same centre (|A - B| <= kGCenter), same shape
    //   (|sA - sB| <= kGShape), and the screen-space patch beats the world-displaced patch by kGWorld (MAE).
    //   Otherwise (kGOnset: a glyph appearing, fading or leaving): a stroke of one frame that the world motion does
    //   not bring from the other frame (no same-sign stroke there) and whose patch it does not explain (MAE over
    //   kGWorld) is a glyph of that frame.
    // The world motion is the largest VideoToolbox vector of the 3×3 blocks around (B(p) ≈ A(p + v)); under kGMove
    // native px nothing is seeded (a still picture needs no guard).
    kernel void mfg_gseed(texture2d<float, access::sample> ya [[texture(0)]], texture2d<float, access::sample> yb [[texture(1)]],
                          texture2d<float, access::read> vb [[texture(2)]], texture2d<uint, access::write> S [[texture(3)]],
                          texture2d<float, access::read> ga [[texture(4)]], texture2d<float, access::read> gb [[texture(5)]],
                          device atomic_uint *bins [[buffer(0)]], constant int2 &band [[buffer(1)]], constant float2 &blk [[buffer(2)]],
                          device uchar *flag [[buffer(3)]], uint2 tid [[thread_position_in_grid]]) {
        uint2 id = uint2(tid.x, tid.y + uint(band.x));
        if (id.x >= S.get_width() || int(id.y) >= band.y) return;
        // MFG_PRE: kGPhase 1 runs the tests below that need no motion (before the search) and flags the px that
        // pass them; kGPhase 2 (after the search) runs only the flagged px, from the strokes on.
        uint fi = tid.y * S.get_width() + tid.x;
        if (kGPhase == 2 && flag[fi] == 0) return;
        if (kGPhase != 2) {
            int2 gh = int2(ga.get_width() - 1, ga.get_height() - 1);
            float lo = 1, hv = 0;
            for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
                uint2 g = uint2(clamp(int2(id) + int2(i, j), int2(0), gh));
                float r = ga.read(g).r, r2 = gb.read(g).r;
                lo = min(lo, min(r, r2)); hv = max(hv, max(r, r2));
            }
            // Flat, or nothing bright (overlay text is bright over a dark shadow): no glyph here. Most band px stop here.
            if (hv - lo < kGStroke || hv < kGBright) { S.write(uint4(0), id); if (kGPhase == 1) flag[fi] = 0; return; }
        }
        // Strokes first (most band px have none), then the world motion only where needed.
        float sA[4], sB[4]; bool anyS = false;
        for (uint q = 0; q < 4; q++) {
            float2 p = float2(id * 2 + uint2(q & 1, q >> 1)) + 0.5;
            sA[q] = strokeS(ya, p); sB[q] = strokeS(yb, p);
            anyS = anyS || max(fabs(sA[q]), fabs(sB[q])) >= kGStroke;
        }
        if (!anyS) { S.write(uint4(0), id); if (kGPhase == 1) flag[fi] = 0; return; }
        if (kGPhase == 1) { flag[fi] = 1; return; }
        int2 cells = int2(vb.get_width(), vb.get_height());
        int2 c0 = int2((float2(id) + 0.5) / blk);
        // World motion: the vector that best explains the 4×4 luma patch (B(p) ≈ A(p + dw)) among the 3×3 VideoToolbox
        // blocks around, refined by ±0.5 px. A vector that merely exists nearby is not enough: grain and texture then
        // look "unexplained" and seed everywhere.
        float2 dw = 0; float wB = 1e9;
        // Only moving candidates (at least kGMove): a glyph patch itself matches best on the zero vector.
        float2 tried[9]; int nt = 0;
        for (int k = 0; k < 13; k++) {
            float2 d;
            if (k < 9) {
                d = 2.0 * vb.read(uint2(clamp(c0 + int2(k % 3 - 1, k / 3 - 1), int2(0), cells - 1))).rg;
                if (length(d) < kGMove) continue;
                bool dup = false;
                for (int t = 0; t < nt; t++) dup = dup || all(fabs(tried[t] - d) < 0.25);
                if (dup) continue;
                tried[nt++] = d;
            } else {
                const float2 o4[4] = { float2(0.5, 0), float2(-0.5, 0), float2(0, 0.5), float2(0, -0.5) };
                d = dw + o4[k - 9];
            }
            float e = 0;
            for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) {
                float2 p = float2(int2(id * 2) + int2(i, j)) + 0.5;
                e += fabs(yb.sample(lc, p).r - ya.sample(lc, p + d).r);
            }
            if (e < wB) { wB = e; dw = d; }
            if (k == 8 && nt == 0) break;
        }
        if (nt == 0) { S.write(uint4(0), id); return; }              // a still picture here needs no guard
        uint st = 0, onA = 0, onB = 0;
        for (uint q = 0; q < 4; q++) {
            float2 p = float2(id * 2 + uint2(q & 1, q >> 1)) + 0.5;
            bool paired = sA[q] * sB[q] > 0 && min(fabs(sA[q]), fabs(sB[q])) >= kGStroke;
            if (paired && 1.1644 * fabs(ya.sample(lc, p).r - yb.sample(lc, p).r) <= kGCenter && fabs(sA[q] - sB[q]) <= kGShape) st |= 1u << q;
            else if (kGOnset) {
                // One frame only: a strong bright stroke (overlay text is bright over a dark shadow); weak or dark
                // strokes are road grain far more often than a glyph appearing.
                float h = 0.5 * kGStroke, ks = 3.0 * kGStroke;
                float la = 1.1644 * (ya.sample(lc, p).r - 0.0627), lb = 1.1644 * (yb.sample(lc, p).r - 0.0627);
                sB[q] = lb >= 0.5 ? sB[q] : 0.0; sA[q] = la >= 0.5 ? sA[q] : 0.0;
                if (sB[q] >= ks) {
                    float sw = strokeS(ya, p + dw);                  // A's content that the world motion brings here
                    if (!(sw * sB[q] > 0 && fabs(sw) >= h)) onB |= 1u << q;
                }
                if (sA[q] >= ks) {
                    float sw = strokeS(yb, p - dw);
                    if (!(sw * sA[q] > 0 && fabs(sw) >= h)) onA |= 1u << q;
                }
            }
        }
        if ((st | onA | onB) != 0) {
            // Patch check over the 4×4 luma px: screen-space |A - B| against the best world explanation.
            float scr = 0, wA = 0;
            for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) {
                float2 p = float2(int2(id * 2) + int2(i, j)) + 0.5;
                float a = ya.sample(lc, p).r;
                scr += fabs(a - yb.sample(lc, p).r); wA += fabs(a - yb.sample(lc, p - dw).r);
            }
            scr *= 1.1644 / 16.0; wA *= 1.1644 / 16.0; float wBn = wB * 1.1644 / 16.0;
            // The screen-space patch must itself match (a glyph and its shadow stay put): fast grain or texture
            // matches neither way and must not pass as "unexplained by the world".
            if (min(wA, wBn) < scr + kGWorld || scr > 2.5 * kGCenter) st = 0;
            if (wBn < kGWorld) onB = 0;
            if (wA < kGWorld) onA = 0;
        }
        uint bits = (st | onA) | ((st | onB) << 4) | (st << 8);
        S.write(uint4(bits), id);
        if (bits != 0) {
            uint bw = (S.get_width() + 7) / 8;
            atomic_store_explicit(&bins[(id.y - uint(band.x)) / 4 * bw + id.x / 8], 1u, memory_order_relaxed);
        }
    }

    // Final glyph mask: seeds count only where seeds lie in at least kGBins of the 7 horizontal bins (8 guide px wide)
    // around (over three bin rows), so an isolated road marking or light never triggers; then grown by at most one
    // luma px (a steady glyph only onto px where A and B agree, kGCenter), never over the whole box.
    // Indirect grids for the rows [split, H) of the fused warp: the glyph kernel runs only on the threadgroup rows
    // within kGReach guide px of a glyph row of this pair, the plain copy on the rest (above and below). args:
    // three grids (glyph, plain above, plain below) then their first rows. p = (tg cols, tg height, split, H).
    // kReach (MFG_REACH): the reach is measured instead of the fixed 48 guide px: the largest vertical vector
    // component the warp can use (anchored fields as splatted, anyG[3], and the VideoToolbox fields, rr.x; 1/16 px)
    // times the largest phase share (rr.y / 16), plus 2 px for the bilinear footprint; p.z is then 0 (whole frame).
    kernel void mfg_gargs(device const uint *anyG [[buffer(0)]], device uint *args [[buffer(1)]], constant uint4 &p [[buffer(2)]],
                          constant uint2 &rr [[buffer(3)]]) {
        uint th = p.y, nAll = (p.w - p.z + th - 1) / th;
        uint g0 = nAll, g1 = nAll;                                 // glyph threadgroup rows [g0, g1)
        uint R = kReach ? (max(anyG[3], rr.x) * rr.y + 255) / 256 + 2 : 48;
        if (anyG[0] != 0) {
            uint y0 = anyG[1] > p.z + R ? anyG[1] - R : p.z, y1 = anyG[2] + R + 1;
            g0 = min(nAll, (y0 - p.z) / th); g1 = min(nAll, (y1 - p.z + th - 1) / th);
        }
        if (g1 <= g0) { g0 = nAll; g1 = nAll; }
        args[0] = p.x; args[1] = g1 - g0; args[2] = 1;
        args[3] = p.x; args[4] = g0; args[5] = 1;
        args[6] = p.x; args[7] = nAll - g1; args[8] = 1;
        args[9] = p.z + g0 * th; args[10] = p.z; args[11] = p.z + g1 * th;
    }

    kernel void mfg_gfinal(texture2d<float, access::read> ya [[texture(0)]], texture2d<float, access::read> yb [[texture(1)]],
                           texture2d<uint, access::read> S [[texture(2)]], texture2d<uint, access::write> M [[texture(3)]],
                           device const uint *bins [[buffer(0)]], constant int2 &band [[buffer(1)]], device atomic_uint *anyG [[buffer(2)]],
                           uint2 tid [[thread_position_in_grid]]) {
        uint2 id = uint2(tid.x, tid.y + uint(band.x));
        int W = int(S.get_width());
        if (int(id.x) >= W || int(id.y) >= band.y) return;
        uint nb[9]; uint any = 0;
        for (int k = 0; k < 9; k++) {
            int2 g = int2(id) + int2(k % 3 - 1, k / 3 - 1);
            nb[k] = (g.x >= 0 && g.x < W && g.y >= band.x && g.y < band.y) ? S.read(uint2(g)).r : 0u;
            any |= nb[k];
        }
        // Unchanged px next to a glyph seed bin (8 guide px wide, the bin either side: kGGrow) join the steady
        // glyph: a lone stroke such as a leading "I" seeds poorly (a world vector can map it onto the next stem).
        // Blending an unchanged px costs at most |A - B| / 2, so the grow is safe off the glyph too.
        int bw = (W + 7) / 8, nby = (band.y - band.x + 3) / 4, by = (int(id.y) - band.x) / 4, bx = int(id.x) / 8, cnt = 0;
        bool stNear = (any >> 8) != 0;
        if (kGGrow && !stNear) for (int x = max(0, bx - 1); x <= min(bw - 1, bx + 1); x++) stNear = stNear || bins[by * bw + x] != 0;
        if (any == 0 && !stNear) { M.write(uint4(0), id); return; }
        for (int x = max(0, bx - 3); x <= min(bw - 1, bx + 3); x++) {
            uint o = 0;
            for (int y = max(0, by - 1); y <= min(nby - 1, by + 1); y++) o |= bins[y * bw + x];
            cnt += o != 0 ? 1 : 0;
        }
        if (cnt < kGBins) { M.write(uint4(0), id); return; }
        uint out = 0;
        int hx = int(ya.get_width()) - 1, hy = int(ya.get_height()) - 1;
        for (int q = 0; q < 4; q++) {
            int qx = q & 1, qy = q >> 1;
            uint own = ((nb[4] >> q) & 1u) | (((nb[4] >> (4 + q)) & 1u) << 1) | (((nb[4] >> (8 + q)) & 1u) << 2);
            if (own == 0) {
                uint g = 0;                                           // classes of the luma px within 1 px
                for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
                    int nx = qx + i, ny = qy + j;                     // local luma px, -1 to 2
                    int k = ((ny + 2) / 2) * 3 + (nx + 2) / 2;        // guide neighbour (0 to 2 per axis)
                    uint b = nb[k], qq = uint((ny & 1) * 2 + (nx & 1));
                    g |= ((b >> qq) & 1u) | (((b >> (4 + qq)) & 1u) << 1) | (((b >> (8 + qq)) & 1u) << 2);
                }
                if ((g & 4) || stNear) {
                    uint2 p = uint2(clamp(int2(id * 2) + int2(qx, qy), int2(0), int2(hx, hy)));
                    // Unchanged, or a bright stroke px both frames hold (anti-aliased glyph edges over a moving
                    // background change by a few percent; the bright core is what a world vector would copy).
                    float la = ya.read(p).r, lb = yb.read(p).r, dl = 1.1644 * fabs(la - lb);
                    bool bright = (min(la, lb) - 0.0627) * 1.1644 >= kGBright && dl <= 0.06;
                    own = dl <= kGCenter || (stNear && bright) ? 7u : (g & 3);
                } else own = g & 3;
            }
            out |= ((own & 1u) << q) | (((own >> 1) & 1u) << (4 + q)) | (((own >> 2) & 1u) << (8 + q));
        }
        M.write(uint4(out), id);
        if (out != 0) {
            atomic_store_explicit(anyG, 1u, memory_order_relaxed);
            atomic_fetch_min_explicit(anyG + 1, id.y, memory_order_relaxed); atomic_fetch_max_explicit(anyG + 2, id.y, memory_order_relaxed);
        }
    }
    // Glyph classes of the luma px at native position pn (bit 1 glyph in A, 2 in B, 4 steady), 0 outside the band.
    inline uint gAt(texture2d<uint, access::read> M, int2 band, float2 pn) {
        int2 n = int2(floor(pn)), g = n >> 1;
        if (g.y < band.x || g.y >= band.y || g.x < 0 || g.x >= int(M.get_width())) return 0;
        uint b = M.read(uint2(g)).r, q = uint((n.y & 1) * 2 + (n.x & 1));
        return ((b >> q) & 1u) | (((b >> (4 + q)) & 1u) << 1) | (((b >> (8 + q)) & 1u) << 2);
    }
    // kGFoot: glyph classes of every texel of the bilinear footprint at pn (the sampler reads the 2×2 texels
    // around pn - 0.5), not just the texel under pn: a dark outline texel next to the sample can carry half the weight.
    inline uint gFoot(texture2d<uint, access::read> M, int2 band, float2 pn) {
        if (!kGFoot) return gAt(M, band, pn);
        float2 b = floor(pn - 0.5) + 0.5;
        return gAt(M, band, b) | gAt(M, band, b + float2(1, 0)) | gAt(M, band, b + float2(0, 1)) | gAt(M, band, b + float2(1, 1));
    }
    // Anti-copy: rejection bits of a luma warp's two samples (luma px px, vector v in guide px).
    inline uint rejY(texture2d<uint, access::read> M, int2 band, uint2 px, float2 v) {
        if (band.y <= band.x) return 0;
        float2 p = float2(px) + 0.5;
        return ((gFoot(M, band, p + 2.0 * TA * v) & 5u) ? 1u : 0u) | ((gFoot(M, band, p - 2.0 * TB * v) & 6u) ? 2u : 0u);   // a steady glyph is in both frames
    }
    // Chroma texel (guide px) c: a sample whose guide px (kGFoot: any texel of its bilinear footprint) holds any glyph
    // of that frame is rejected.
    inline uint cHit(texture2d<uint, access::read> M, int2 band, float2 q, uint mask) {
        int W = int(M.get_width());
        int2 t0 = kGFoot ? int2(floor(q - 0.5)) : int2(floor(q));
        int n = kGFoot ? 4 : 1;
        for (int k = 0; k < n; k++) {
            int2 t = t0 + int2(k & 1, k >> 1);
            if (t.y >= band.x && t.y < band.y && t.x >= 0 && t.x < W && (M.read(uint2(t)).r & mask)) return 1u;
        }
        return 0u;
    }
    inline uint rejC(texture2d<uint, access::read> M, int2 band, uint2 c, float2 v) {
        if (band.y <= band.x) return 0;
        float2 p = float2(c) + 0.5;
        return cHit(M, band, p + TA * v, 0xF0Fu) | (cHit(M, band, p - TB * v, 0xFF0u) << 1);
    }

    // Upsample and warp fused (the shipping path): one thread per guide pixel picks its vector and writes its 2×2
    // luma block and its CbCr texel, so the per-pixel field never goes through memory.
    // Subtitle guard ownership, on both planes: a steady glyph px is the blend of A and B at the same screen position;
    // a glyph px of A that is not steady (disappearing or changing) holds frame A intact; a glyph px of B only
    // (onset) is warped from A only (A's state is what the made frame shows); every other px is warped normally,
    // but a sample that lands on a glyph of its frame is rejected for the other valid world sample (anti-copy).
    kernel void mfg_upwarp(texture2d<float, access::sample> ga [[texture(0)]], texture2d<float, access::sample> gb [[texture(1)]],
                           texture2d<half, access::read> q [[texture(2)]],
                           texture2d<float, access::sample> ya [[texture(3)]], texture2d<float, access::sample> yb [[texture(4)]],
                           texture2d<float, access::write> yo [[texture(5)]],
                           texture2d<float, access::sample> ca [[texture(6)]], texture2d<float, access::sample> cb [[texture(7)]],
                           texture2d<float, access::write> co [[texture(8)]], texture2d<uint, access::read> M [[texture(9)]],
                           texture2d<half, access::read> alt [[texture(11)]],
                           constant float &G [[buffer(0)]], constant float2 &fb [[buffer(1)]], constant int2 &bandIn [[buffer(2)]],
                           constant int &rt [[buffer(3)]], device const uint *anyG [[buffer(4)]], device const int &rowOff [[buffer(5)]], constant int &q10 [[buffer(6)]],
                           uint2 tid [[thread_position_in_grid]]) {
        uint2 id = uint2(tid.x, tid.y + uint(rowOff));
        // 10-bit output (q10) written as canonical x420 codes (low 6 bits zero), as the decoder's own frames.
        #define Q10(v) (q10 != 0 ? clamp(rint((v) * (65535.0 / 64.0)), 0.0, 1023.0) * (64.0 / 65535.0) : (v))
        float2 cs = float2(co.get_width(), co.get_height());
        if (id.x >= uint(cs.x) || id.y >= uint(cs.y)) return;
        float2 s = float2(yo.get_width(), yo.get_height());
        int2 band = (kP3 & P3_GLYPH) && !kNoGlyph && anyG[0] != 0 ? bandIn : int2(0);   // no glyph this pair: no lookups at all
        // Own glyph classes per luma px: fixed (steady: blend; glyph of A: A) or onset (B only: A side only).
        uint gm = (int(id.y) >= band.x && int(id.y) < band.y) ? M.read(id).r : 0u;
        uint stq = (gm >> 8) & 15u, aq = gm & 15u & ~stq, bq = (gm >> 4) & 15u & ~stq & ~aq;
        uint fixq = stq | aq;
        if (kP3Dbg == 1 && (kP3 & P3_GLYPH)) {
            for (uint k = 0; k < 4; k++) yo.write(float4(((stq >> k) & 1) ? 1.0 : ((aq >> k) & 1) ? 0.75 : ((bq >> k) & 1) ? 0.45 : 0.08), id * 2 + uint2(k & 1, k >> 1));
            co.write(float4(0.5, 0.5, 0, 1), id); return;
        }
        // Chroma texel: a steady glyph px in it = blend, else a glyph of A = A, else an onset px = A side only.
        bool cFix = fixq != 0, cOnset = !cFix && bq != 0;
        float2 cFixV = stq != 0 ? BLT(ca.read(id).rg, cb.read(id).rg) : ca.read(id).rg;
        float oy[4] = { 0, 0, 0, 0 }; float2 oc = 0;
        if (fixq == 15u) {
            for (uint k = 0; k < 4; k++) { uint2 p = id * 2 + uint2(k & 1, k >> 1); yo.write(float4(Q10(((stq >> k) & 1) ? BLT(ya.read(p).r, yb.read(p).r) : ya.read(p).r)), p); }
            co.write(float4(Q10(cFixV), 0, 1), id);
            return;
        }
        bool done = false;
        if ((kP3 & P3_SOFT) && kSoftV2 && rt != 1) {
            // Soft upsample, register form (same idea as the loop below, in a few registers): the 3×3 cells around the
            // pixel with a tent 1.5 cells wide stream into at most 3 entries (a cell joins an entry whose vector is
            // within kSoftM px on the same side, as their weighted mean; a fourth distinct vector is dropped). Each
            // entry is scored at the pixel, weighted bw * exp(-(c - c_min) / kSoftS), and the kSoftTop (2) strongest
            // are warped. The loop form keeps up to 10 entries in a dynamically indexed array: spilled registers made the whole
            // pass about 4 ms slower than the hard pick.
            int2 hi = int2(q.get_width() - 1, q.get_height() - 1);
            float2 m = float2(id) + 0.5, u = m / G - 0.5;
            int2 cbs = int2(floor(u + 0.5)) - 1;
            float4 e0 = 0, e1 = 0, e2 = 0; float b0 = 0, b1 = 0, b2 = 0;
            bool side = false, zm = false;
            for (int k = 0; k < 9; k++) {
                int2 cc = cbs + int2(k % 3, k / 3);
                float2 dd = fabs(u - float2(cc));
                float b = max(0.0, 1.0 - dd.x / 1.5) * max(0.0, 1.0 - dd.y / 1.5);
                if (b <= 0) continue;
                float4 e = float4(q.read(uint2(clamp(cc, int2(0), hi))));
                side = side || (e.w != 0 && e.w != 4); zm = zm || e.w == 4;
                if (b0 > 0 && e0.w == e.w && all(fabs(e0.xy - e.xy) < max(kSoftM, kSoftMR * length(e.xy)))) { e0.xyz = (e0.xyz * b0 + e.xyz * b) / (b0 + b); b0 += b; }
                else if (b1 > 0 && e1.w == e.w && all(fabs(e1.xy - e.xy) < max(kSoftM, kSoftMR * length(e.xy)))) { e1.xyz = (e1.xyz * b1 + e.xyz * b) / (b1 + b); b1 += b; }
                else if (b2 > 0 && e2.w == e.w && all(fabs(e2.xy - e.xy) < max(kSoftM, kSoftMR * length(e.xy)))) { e2.xyz = (e2.xyz * b2 + e.xyz * b) / (b2 + b); b2 += b; }
                else if (b0 <= 0) { e0 = e; b0 = b; }
                else if (b1 <= 0) { e1 = e; b1 = b; }
                else if (b2 <= 0) { e2 = e; b2 = b; }
            }
            if (!side || kSoftSide) {
                float2 gsz = float2(ga.get_width(), ga.get_height());
                float c0 = 0, c1 = 1e9, c2 = 1e9;
                float w0 = b0, w1 = b1, w2 = b2;
                if (b1 > 0 && rt != 5) {
                    for (int t = 0; t < 3; t++) {
                        float bt = t == 0 ? b0 : t == 1 ? b1 : b2;
                        if (bt <= 0) continue;
                        float4 e = t == 0 ? e0 : t == 1 ? e1 : e2;
                        float2 d = e.xy;
                        float c;
                        if (kBorder && !(inF(m + TA * d, gsz) && inF(m - TB * d, gsz))) c = (kP3 & P3_EDGE) ? max(0.04, e.z) : 0.04;
                        else if (zm) c = zmCost(ga, gb, m, d);
                        else c = (kSoftC == 1 ? sad9(ga, gb, m + TA * d, m - TB * d) : kSoftC == 2 ? sad5(ga, gb, m + TA * d, m - TB * d) : upCost(ga, gb, m, d, 1e9))
                                 - (all(fabs(d) < 0.25) ? 0.004 : 0.0);
                        if (t == 0) c0 = c; else if (t == 1) c1 = c; else c2 = c;
                    }
                    float cmin = min(c0, min(c1, c2));
                    w0 = b0 * exp(-(c0 - cmin) / kSoftS); w1 = b1 * exp(-(c1 - cmin) / kSoftS); w2 = b2 > 0 ? b2 * exp(-(c2 - cmin) / kSoftS) : 0.0;
                    // An unchanged pixel that wins on the zero vector keeps it alone (static HUD before the mask learns it).
                    int z0 = (all(fabs(e0.xy) < 0.25) && e0.w == 0) ? 0 : (all(fabs(e1.xy) < 0.25) && e1.w == 0) ? 1 : (b2 > 0 && all(fabs(e2.xy) < 0.25) && e2.w == 0) ? 2 : -1;
                    float cz = z0 == 0 ? c0 : z0 == 1 ? c1 : c2;
                    if (z0 >= 0 && cz <= cmin && cz < kSoftH) { w0 = z0 == 0 ? 1.0 : 0.0; w1 = z0 == 1 ? 1.0 : 0.0; w2 = z0 == 2 ? 1.0 : 0.0; }
                }
                // Order: the kSoftTop (2 or 3) strongest entries.
                if (w1 > w0) { float4 te = e0; e0 = e1; e1 = te; float tw = w0; w0 = w1; w1 = tw; }
                if (w2 > w1) { float4 te = e1; e1 = e2; e2 = te; float tw = w1; w1 = w2; w2 = tw; }
                if (w1 > w0) { float4 te = e0; e0 = e1; e1 = te; float tw = w0; w0 = w1; w1 = tw; }
                if (kSoftTop < 3 || b2 <= 0) w2 = 0;
                if (kSoftTop < 2 || rt == 6) { w1 = 0; w2 = 0; }
                float ws = w0 + w1 + w2, k1 = w0 / ws, k2 = w1 / ws, k3 = w2 / ws;
                if (k3 < kSoftKMin) k3 = 0;
                if (k2 < kSoftKMin) { k2 = 0; k3 = 0; }
                float kn = k1 + k2 + k3;
                float kf[4] = { 0, 0, 0, 0 }, kfc = 0;
                for (int t = 0; t < 3; t++) {
                    float k = t == 0 ? k1 : t == 1 ? k2 : k3;
                    if (k <= 0) continue;
                    float4 e = t == 0 ? e0 : t == 1 ? e1 : e2;
                    // Anti-copy per guide px (kGFine: per luma px): two mask reads per entry, shared by both planes.
                    uint rjb = rejC(M, band, id, e.xy);
                    for (uint j = 0; j < 2; j++) for (uint i = 0; i < 2; i++) {
                        uint qi = j * 2 + i; uint2 p = id * 2 + uint2(i, j);
                        if ((fixq >> qi) & 1) continue;
                        float f = 0;
                        float o = warpY0(ya, yb, e, p, s, fb, f, (kGFine ? rejY(M, band, p, e.xy) : rjb) | (((bq >> qi) & 1) ? 2u : 0u));
                        oy[qi] += k * (1.0 - f) * o; kf[qi] += k * f;
                    }
                    if (!cFix) {
                        float fc = 0;
                        float2 cc2 = warpC0(ca, cb, e, id, cs, fb, fc, rjb | (cOnset ? 2u : 0u));
                        oc += k * (1.0 - fc) * cc2; kfc += k * fc;
                    }
                }
                for (uint qi = 0; qi < 4; qi++) {
                    uint2 p = id * 2 + uint2(qi & 1, qi >> 1);
                    if (kf[qi] > 0 && !((fixq >> qi) & 1)) oy[qi] += kf[qi] * plainY(ya, yb, p, (bq >> qi) & 1);
                    oy[qi] = kP3Dbg == 2 ? 1.0 : oy[qi] / kn;
                }
                if (!cFix) { if (kfc > 0) oc += kfc * plainC(ca, cb, id, cOnset); oc /= kn; }
                done = true;
            }
        }
        if ((kP3 & P3_SOFT) && !kSoftV2 && rt != 1) {
            // Soft upsample (P3_SOFT): where the surrounding cells disagree and their vectors match this pixel about
            // equally well, a hard per-pixel pick leaves the cell grid's 8-px staircase in the picture (each side
            // samples different content). Each cell's warp is weighted by its spatial weight and by how well its
            // vector matches here (exp(-(c - c_min) / kSoftS)): a clear winner stays a hard edge (object outlines), a
            // near tie becomes a smooth cross-fade (overlapped block motion compensation).
            // Static-HUD cells (P3_HUDPX) also offer the moving vector they gave up.
            // Entries: distinct (vector, fade cost, side) with their summed spatial weight. kSoftK = 1: the 3×3 cells
            // around the pixel with a tent 1.5 cells wide, so a vector that matches well reaches past its own cell.
            int2 hi = int2(q.get_width() - 1, q.get_height() - 1);
            float2 m = float2(id) + 0.5, u = m / G - 0.5;
            int2 c0 = int2(floor(u));
            float2 fr = clamp(u - float2(c0), 0.0, 1.0);
            float4 v[SOFTN]; float bw[SOFTN]; int n = 0; bool side = false, zdiff = false, zm = false;
            int K = kSoftK ? 3 : 2;
            int2 cbase = kSoftK ? int2(floor(u + 0.5)) - 1 : c0;
            for (int jj = 0; jj < K; jj++) for (int ii = 0; ii < K; ii++) {
                int2 cc = cbase + int2(ii, jj);
                float wg;
                if (kSoftK) { float2 dd = fabs(u - float2(cc)); wg = max(0.0, 1.0 - dd.x / 1.5) * max(0.0, 1.0 - dd.y / 1.5); }
                else wg = (ii ? fr.x : 1.0 - fr.x) * (jj ? fr.y : 1.0 - fr.y);
                if (wg <= 0) continue;
                uint2 cl = uint2(clamp(cc, int2(0), hi));
                for (int h = 0; h < 2; h++) {
                    float4 e;
                    if (h == 0) e = float4(q.read(cl));
                    else {
                        if (!(kP3 & P3_HUDPX)) break;
                        half4 a = alt.read(cl);
                        if (a.w <= 0) break;
                        e = float4(float2(a.xy), float(a.z), 0);
                    }
                    side = side || (e.w != 0 && e.w != 4);
                    zm = zm || e.w == 4;
                    int r = -1;
                    for (int t = 0; t < n; t++) if (all(fabs(v[t].xy - e.xy) < kSoftM) && v[t].w == e.w) { r = t; break; }
                    // Same vector (within kSoftM px: warping with the mean vector ≈ blending the two warps): one entry,
                    // vector and fade cost the weighted means of the cells' (no 8-px fade steps).
                    if (r >= 0) {
                        zdiff = zdiff || any(v[r].xyz != e.xyz);
                        v[r].xyz = (v[r].xyz * bw[r] + e.xyz * wg) / (bw[r] + wg); bw[r] += wg;
                    }
                    else if (n < SOFTN) { v[n] = e; bw[n] = wg; n++; }
                }
            }
            bool same = n == 1 && (!zdiff || !kSoftZS);
            if (kP3Dbg == 3) { for (uint k = 0; k < 4; k++) yo.write(float4(n > 1 ? 1.0 : 0.0), id * 2 + uint2(k & 1, k >> 1)); co.write(float4(0.5, 0.5, 0, 1), id); return; }
            if (!same && (!side || kSoftSide)) {
                float2 gsz = float2(ga.get_width(), ga.get_height());
                float w[SOFTN], cmin = 1e9; int z0 = -1;
                if (n > 1 && rt != 3) {
                    // Score order: the entry with the largest spatial weight first (a tight early-exit bound).
                    float bsum = 0; int i0 = 0;
                    for (int t = 0; t < n; t++) { bsum += bw[t]; if (bw[t] > bw[i0]) i0 = t; }
                    for (int r = 0; r < n; r++) {
                        int t = r == 0 ? i0 : (r <= i0 ? r - 1 : r);
                        float2 d = v[t].xy;
                        float c;
                        if ((kSoftFast & 2) && bw[t] < 0.04 * bsum) c = 1e9;           // a sliver of a far cell
                        else if (kBorder && !(inF(m + TA * d, gsz) && inF(m - TB * d, gsz))) c = (kP3 & P3_EDGE) ? max(0.04, v[t].z) : 0.04;
                        else if (zm) c = zmCost(ga, gb, m, d);
                        else {
                            float bnd = (kSoftFast & 1) && cmin < 1e8 ? cmin + 4.0 * kSoftS : 1e9;
                            c = kSoftC == 1 ? sad9(ga, gb, m + TA * d, m - TB * d) : kSoftC == 2 ? sad5(ga, gb, m + TA * d, m - TB * d) : upCost(ga, gb, m, d, bnd);
                            if (c >= bnd) c = 1e9;                                     // surely under 2 % of the weight
                            else c -= all(fabs(d) < 0.25) ? 0.004 : 0.0;
                        }
                        w[t] = c; cmin = min(cmin, c);
                        if (all(fabs(d) < 0.25) && v[t].w == 0) z0 = t;
                    }
                }
                // A pixel that did not change between the frames and wins on the zero vector (static HUD before the
                // mask has learned it, a still background) keeps it alone: the soft mix would pull in moving content.
                if (rt == 3) { for (int t = 0; t < n; t++) w[t] = 0; cmin = 0; }
                bool zh = n > 1 && z0 >= 0 && w[z0] <= cmin && w[z0] < kSoftH;
                float ws = 0;
                for (int t = 0; t < n; t++) { w[t] = zh ? (t == z0 ? 1.0 : 0.0) : n > 1 ? (w[t] > 1e8 ? 0.0 : bw[t] * exp(-(w[t] - cmin) / kSoftS)) : 1.0; ws += w[t]; }
                // Σ k_t ((1 - f_t) o_t + f_t blend) = Σ k_t (1 - f_t) o_t + (Σ k_t f_t) blend: the plain blend once.
                float kn = 0, kf[4] = { 0, 0, 0, 0 }, kfc = 0;
                for (int t = 0; t < n; t++) {
                    float k = w[t] / ws;
                    if (k < kSoftKMin || (rt == 2 && k < 0.5)) continue;
                    kn += k;
                    for (uint j = 0; j < 2; j++) for (uint i = 0; i < 2; i++) {
                        uint qi = j * 2 + i; uint2 p = id * 2 + uint2(i, j);
                        if ((fixq >> qi) & 1) continue;
                        uint rj = rejY(M, band, p, v[t].xy) | (((bq >> qi) & 1) ? 2u : 0u);
                        float f = 0;
                        float o = warpY0(ya, yb, v[t], p, s, fb, f, rj);
                        oy[qi] += k * (1.0 - f) * o; kf[qi] += k * f;
                    }
                    if (!cFix) {
                        float fc = 0;
                        float2 c2 = warpC0(ca, cb, v[t], id, cs, fb, fc, rejC(M, band, id, v[t].xy) | (cOnset ? 2u : 0u));
                        oc += k * (1.0 - fc) * c2; kfc += k * fc;
                    }
                }
                for (uint qi = 0; qi < 4; qi++) {
                    uint2 p = id * 2 + uint2(qi & 1, qi >> 1);
                    if (kf[qi] > 0 && !((fixq >> qi) & 1)) oy[qi] += kf[qi] * plainY(ya, yb, p, (bq >> qi) & 1);
                    oy[qi] = kP3Dbg == 2 ? 1.0 : oy[qi] / kn;
                }
                if (!cFix) { if (kfc > 0) oc += kfc * plainC(ca, cb, id, cOnset); oc /= kn; }
                done = true;
            }
        }
        if (!done) {
            float4 v = float4(upPick(ga, gb, q, G, id));
            for (uint j = 0; j < 2; j++) for (uint i = 0; i < 2; i++) {
                uint qi = j * 2 + i; uint2 p = id * 2 + uint2(i, j);
                if ((fixq >> qi) & 1) continue;
                bool on = (bq >> qi) & 1;
                oy[qi] = warpY(ya, yb, v, p, s, fb, rejY(M, band, p, v.xy) | (on ? 2u : 0u), on);
            }
            if (!cFix) oc = warpC(ca, cb, v, id, cs, fb, rejC(M, band, id, v.xy) | (cOnset ? 2u : 0u), cOnset);
        }
        for (uint qi = 0; qi < 4; qi++) {
            uint2 p = id * 2 + uint2(qi & 1, qi >> 1);
            if ((fixq >> qi) & 1) oy[qi] = ((stq >> qi) & 1) ? BLT(ya.read(p).r, yb.read(p).r) : ya.read(p).r;
            yo.write(float4(Q10(oy[qi])), p);
        }
        co.write(float4(Q10(cFix ? cFixV : oc), 0, 1), id);
        #undef Q10
    }

    """
}


// MARK: bench only: the anchored search alone (ANE gate)

@available(macOS 26.0, iOS 26.0, *)
extension MotionFieldStage {
    /// Bench only (`--ane-gate`): the stage's anchored search with none of the engine's other pair work, so a
    /// standalone AI chain can feed slot 5 of the real pack with the production fields. Same kernels, function
    /// constants, parameters, threadgroups, MFG_PRE split and temporal seeds (fAs / fBs ping-pong, `hasPrev`) as
    /// `encodePre` + `run`; the engine's guides, motion session and pairs are not used. Never called live, and an
    /// instance used for this must not also run `interpolate` (both drive the same seed parity).
    /// Before the motion search: the zero-vector and temporal-seed scores of both sides (nil when the configuration
    /// runs the whole kernel after the search, as `run` then does). Committed by the caller.
    /// `into`: encode into the caller's command buffer (its queue orders it before the post part; anchor fusion)
    /// instead of a new one on this engine's queue. Same encoding either way.
    func benchAnchorsPre(ga: MTLTexture, gb: MTLTexture, into: MTLCommandBuffer? = nil) -> MTLCommandBuffer? {
        guard Self.preVT && !Self.profile && Self.splat && Self.grid > 1, let cmd = into ?? queue.makeCommandBuffer(),
              let e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent) else { return nil }
        let po = 1 - par
        let G = Float(Self.grid)
        let sides: [(S: MTLTexture, D: MTLTexture, ps: MTLTexture, po: MTLTexture, k: Int)] =
            [(ga, gb, fAs[po], fBs[po], 0), (gb, ga, fBs[po], fAs[po], 1)].filter { !(Self.oneSide && $0.k == 0) }
        for sd in sides {
            var ap = AnchorParams(blk: SIMD2(16, 16), glob: .zero, lam: Self.lambda, step: 0, g: G)
            ap.temporal = hasPrev && Self.temporalSeed ? 1 : 0
            e.setTexture(sd.S, index: 0); e.setTexture(sd.D, index: 1); e.setTexture(sd.S, index: 2); e.setTexture(sd.S, index: 3)
            e.setTexture(fTmp, index: 4); e.setTexture(sd.ps, index: 5); e.setTexture(sd.po, index: 6)
            e.setBytes(&ap, length: MemoryLayout<AnchorParams>.stride, index: 0); e.setBuffer(aPre[sd.k], offset: 0, index: 1)
            let t = tg[ObjectIdentifier(psoAnchorPre)] ?? MTLSize(width: 16, height: 16, depth: 1)
            e.setThreadgroupMemoryLength((t.width * t.height * 22 * 4 + 15) / 16 * 16, index: 0)
            dispatch(e, psoAnchorPre, gridSize)
        }
        e.endEncoding()
        return cmd
    }

    /// After the motion search (guide textures, VideoToolbox fields rg16Float guide px, vB's buffer for the camera
    /// median): the anchored search of both sides plus the propagation passes into `cmd`, as `run` encodes them
    /// (`pre`: `benchAnchorsPre` ran for this pair). Returns this pair's fields A -> B, B -> A (rgba16Float on the
    /// selection grid, guide px) and moves the seed parity on, as `run` does at its commit.
    /// `glob`: the camera median `fieldStats(vB).median`, when the caller already has it (computed off the critical
    /// path, anchor fusion); nil computes it here as before.
    func benchAnchors(_ cmd: MTLCommandBuffer, ga: MTLTexture, gb: MTLTexture, va: MTLTexture, vb: MTLTexture, vB: CVPixelBuffer,
                      pre: Bool, glob given: SIMD2<Float>? = nil) -> (fA: MTLTexture, fB: MTLTexture)? {
        guard Self.splat, let e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent) else { return nil }
        let blk = SIMD2<Float>(Float(guide.width) / Float(vb.width), Float(guide.height) / Float(vb.height))
        let glob = given ?? Self.fieldStats(vB, &medX, &medY).median
        benchPan = Self.popOn ? Self.panShare(vB, glob) : 0
        let G = Float(Self.grid), lam = Self.lambda
        let n = Self.anchorPasses
        let sides: [(S: MTLTexture, D: MTLTexture, vs: MTLTexture, vd: MTLTexture, F: MTLTexture, T: MTLTexture, g: SIMD2<Float>, sgn: Float)] =
            [(ga, gb, va, vb, fA, fTmp, -glob, -1), (gb, ga, vb, va, fB, fTmpB, glob, 1)].filter { !(Self.oneSide && $0.sgn < 0) }
        for sd in sides {
            var ap = AnchorParams(blk: blk, glob: sd.g, lam: lam, step: 0, g: G)
            ap.temporal = hasPrev && Self.temporalSeed ? 1 : 0
            let po = 1 - par
            e.setTexture(sd.sgn < 0 ? fAs[po] : fBs[po], index: 5); e.setTexture(sd.sgn < 0 ? fBs[po] : fAs[po], index: 6)
            e.setTexture(sd.S, index: 0); e.setTexture(sd.D, index: 1); e.setTexture(sd.vs, index: 2); e.setTexture(sd.vd, index: 3)
            e.setTexture(n % 2 == 1 ? sd.T : sd.F, index: 4)
            e.setBytes(&ap, length: MemoryLayout<AnchorParams>.stride, index: 0); e.setBuffer(aPre[sd.sgn < 0 ? 0 : 1], offset: 0, index: 1)
            let t = tg[ObjectIdentifier(psoAnchor)] ?? MTLSize(width: 16, height: 16, depth: 1)
            e.setThreadgroupMemoryLength((t.width * t.height * 22 * 4 + 15) / 16 * 16, index: 0)
            dispatch(e, pre ? psoAnchorPost : psoAnchor, gridSize)
        }
        for k in 0..<n {
            e.memoryBarrier(scope: [.textures, .buffers])
            for sd in sides {
                var ap = AnchorParams(blk: blk, glob: sd.g, lam: lam, step: Self.propSteps[k % Self.propSteps.count], g: G)
                let src = (n - k) % 2 == 1 ? sd.T : sd.F, dst = src === sd.T ? sd.F : sd.T
                e.setTexture(sd.S, index: 0); e.setTexture(sd.D, index: 1); e.setTexture(src, index: 2); e.setTexture(dst, index: 3)
                e.setBytes(&ap, length: MemoryLayout<AnchorParams>.stride, index: 0)
                dispatch(e, psoAnchorProp, gridSize)
            }
        }
        e.endEncoding()
        let out = (fA, fB)
        par = 1 - par; hasPrev = true
        return out
    }
    /// Selection grid of the anchored fields (cells) and its cell size in guide px.
    var benchAnchorGrid: (cells: Size, grid: Int) { (gridSize, Self.grid) }

    /// Bench only (`--ane-gate`): the stage's pair work after the anchored search up to and including
    /// the grid fix, for every made frame, and none of its warp or blend: the splat buffer clears, the static-HUD
    /// state, the splat of both fields, the selection, the grid fix and the long-term means update, encoded as `run`
    /// encodes them (same kernels, function constants, bindings, barriers and MFG_REORDER placement; t = 0.5 alone, or
    /// t = 0.25, 0.5, 0.75 with the 4x passes, each phase in its own grid scratch as MFG_PHASE does). Not run: the fade
    /// guard (its normalized guide), the subtitle guard (seeds and mask; only the warp reads them), the warp, the fade
    /// mix, the cut / reject decision (`badCount` is written but not read). `fields`: this pair's `benchAnchors`
    /// result; `glob` / `level`: `fieldStats(vB)`. Returns each phase's midpoint grid (rgba16Float on the selection
    /// grid, the dumped `mid`: .xy = d guide px, .z cost, .w side), valid once `cmd` retired. Never called live; an
    /// instance used for this runs `benchAnchors` too and never `interpolate`.
    /// `profile`: each stage in its own command buffer on this engine's queue, waited, GPU ms into `stageMs`
    /// ("stage.fills", "stage.splat", "stage.select", "stage.gridfix"); `cmd` is then only used for the fills.
    /// `parallel` (4x): the three phases' splats, then selections, then grid fixes run side by side (one barrier per
    /// stage instead of per phase). Same output: only the t = 0.5 pass does pair work (kPairWork: HUD state, counts),
    /// the others read nothing a sibling phase writes, and the means update still follows every selection.
    func benchMidpoint(_ cmd: MTLCommandBuffer, ga: MTLTexture, gb: MTLTexture, va: MTLTexture, vb: MTLTexture,
                       fields: (fA: MTLTexture, fB: MTLTexture), glob given: SIMD2<Float>, level: Float, phases: Int,
                       profile: Bool = false, parallel: Bool = false) -> [MTLTexture]? {
        guard Self.splat, Self.grid > 1, Self.fuse, Self.refinePasses == 0, !Self.smooth, Self.debugView == 0 else { return nil }
        let passes: [TPass], grids: [(gm: MTLTexture, gx: MTLTexture)]
        if phases == 3 {
            guard let p4 = pass4, gridMid4.count == 2 else { return nil }
            passes = p4; grids = [(gridMid4[0], gridFix4[0]), (gridMid, gridFix), (gridMid4[1], gridFix4[1])]
        } else if phases == 1 {
            passes = pass1; grids = [(gridMid, gridFix)]
        } else { return nil }
        let (fA, fB) = fields
        // Fills (encodeFills without the subtitle bins: the subtitle guard is not run).
        guard let bl = cmd.makeBlitCommandEncoder() else { return nil }
        for tp in passes { bl.fill(buffer: tp.spA, range: 0..<tp.spA.length, value: 0); bl.fill(buffer: tp.spB, range: 0..<tp.spB.length, value: 0) }
        if hudClear { for b in hudS { bl.fill(buffer: b, range: 0..<b.length, value: 0) }; bl.fill(buffer: hudAny, range: 0..<16, value: 0) }
        else {
            bl.fill(buffer: hudAny, range: (1 - hudPar) * 4..<(2 - hudPar) * 4, value: 0)
            bl.fill(buffer: hudAny, range: (3 - hudPar) * 4..<(4 - hudPar) * 4, value: 0)
        }
        bl.endEncoding()
        var cmd = cmd
        if profile {
            cmd.commit(); cmd.waitUntilCompleted()
            Self.stageMs["stage.fills", default: []].append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
            guard let c = queue.makeCommandBuffer() else { return nil }
            cmd = c
        }
        var hudOn: Int32 = Self.hud ? 1 : 0
        if hudClear { hudPairs = 0 }
        hudPairs += 1
        if hudOn != 0 && hudPairs < 48 { hudOn |= 4 }
        if hudOn != 0 && level < 1.5 { hudOn |= 8 }
        memset(badCount.contents(), 0, 8)
        guard var e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent) else { return nil }
        func barrier() { e.memoryBarrier(scope: [.textures, .buffers]) }
        func cut(_ name: String) {
            guard profile else { return barrier() }
            e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            Self.stageMs[name, default: []].append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
            cmd = queue.makeCommandBuffer()!; e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        }
        var glob = given, blk = SIMD2<Float>(Float(guide.width) / Float(vb.width), Float(guide.height) / Float(vb.height))
        var opt = SIMD2<Int32>(Self.candRadius, Self.wideSAD), lam = Self.lambda, G = Float(Self.grid)
        let splatSides: [(F: MTLTexture, sgn: Float)] = [(fA, -1), (fB, 1)].filter { !(Self.oneSide && $0.sgn < 0) }
        let reo = Self.reorder && !profile
        var emaDone = false
        func emaPass() {
            var rate: Float = hudClear ? 1 : 1.0 / 32
            e.setTexture(gb, index: 0); e.setBuffer(emaBuf, offset: 0, index: 0); e.setBytes(&rate, length: 4, index: 1)
            dispatch(e, psoEma, guide)
        }
        var outs: [MTLTexture] = []
        let par = parallel && !profile && passes.count > 1
        func splat(_ tp: TPass) {
            for sd in splatSides {
                var spp = SIMD4<Float>(glob.x, glob.y, sd.sgn, Self.splatMaxCost)
                e.setTexture(sd.F, index: 0); e.setBuffer(sd.sgn < 0 ? tp.spA : tp.spB, offset: 0, index: 0); e.setBytes(&spp, length: 16, index: 1)
                e.setBytes(&G, length: 4, index: 2)
                e.setTexture(sd.F === fA ? fB : fA, index: 1)
                e.setBuffer(hudS[hudPar], offset: 0, index: 3); e.setBytes(&hudOn, length: 4, index: 4)
                e.setBuffer(hudAny, offset: hudPar * 4, index: 5); e.setBuffer(gAny, offset: 12, index: 8)
                dispatch(e, tp.splat, gridSize)
            }
        }
        func select(_ tp: TPass, _ gm: MTLTexture) {
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(vb, index: 2); e.setTexture(va, index: 3)
            e.setTexture(gm, index: 4)
            e.setBytes(&blk, length: 8, index: 0)
            e.setBuffer(badCount, offset: 0, index: 1)
            var spOn = SIMD4<Float>(1, benchPan, G, Self.splatHard)
            e.setTexture(fA, index: 5); e.setTexture(fB, index: 6)
            e.setBuffer(tp.spA, offset: 0, index: 5); e.setBuffer(tp.spB, offset: 0, index: 6); e.setBytes(&spOn, length: 16, index: 7)
            e.setBytes(&glob, length: 8, index: 2)
            e.setBytes(&opt, length: 8, index: 3)
            e.setBytes(&lam, length: 4, index: 4)
            e.setBuffer(hudS[hudPar], offset: 0, index: 8); e.setBuffer(hudS[1 - hudPar], offset: 0, index: 9); e.setBytes(&hudOn, length: 4, index: 10)
            e.setBuffer(emaBuf, offset: 0, index: 11)
            e.setBuffer(hudAny, offset: hudPar * 4, index: 12); e.setBuffer(hudAny, offset: (1 - hudPar) * 4, index: 13)
            e.setTexture(gridAlt, index: 7)
            dispatch(e, benchPan >= Self.popS ? (tp.selectPop ?? tp.select) : tp.select, gridSize)
        }
        func gridfix(_ tp: TPass, _ gm: MTLTexture, _ gx: MTLTexture) {
            var th = SIMD2<Float>(Self.holeCost, 0.06)
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(gm, index: 2); e.setTexture(gx, index: 3)
            e.setTexture(fA, index: 4); e.setTexture(fB, index: 5)
            e.setBytes(&G, length: 4, index: 0); e.setBuffer(hudS[hudPar], offset: 0, index: 1); e.setBytes(&hudOn, length: 4, index: 2)
            e.setBytes(&th, length: 8, index: 3); e.setBuffer(hudAny, offset: hudPar * 4, index: 4)
            dispatch(e, tp.gridFix, gridSize)
        }
        let fix = (Self.p2 & 64) != 0 || (Self.p3 & 8) != 0
        if par {
            for tp in passes { splat(tp) }
            barrier()
            for (pi, tp) in passes.enumerated() { select(tp, grids[pi].gm) }
            barrier()
            if Self.hud { emaPass(); emaDone = true }
            for (pi, tp) in passes.enumerated() {
                if fix { gridfix(tp, grids[pi].gm, grids[pi].gx) }
                outs.append(fix ? grids[pi].gx : grids[pi].gm)
            }
        }
        for (pi, tp) in passes.enumerated() where !par {
            if pi > 0 { barrier() }
            // run: splatPass
            for sd in splatSides {
                var spp = SIMD4<Float>(glob.x, glob.y, sd.sgn, Self.splatMaxCost)
                e.setTexture(sd.F, index: 0); e.setBuffer(sd.sgn < 0 ? tp.spA : tp.spB, offset: 0, index: 0); e.setBytes(&spp, length: 16, index: 1)
                e.setBytes(&G, length: 4, index: 2)
                e.setTexture(sd.F === fA ? fB : fA, index: 1)
                e.setBuffer(hudS[hudPar], offset: 0, index: 3); e.setBytes(&hudOn, length: 4, index: 4)
                e.setBuffer(hudAny, offset: hudPar * 4, index: 5); e.setBuffer(gAny, offset: 12, index: 8)
                dispatch(e, tp.splat, gridSize)
            }
            cut("stage.splat")
            // run: selectPass
            let (gm, gx) = grids[pi]
            var selOut = gm
            e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(vb, index: 2); e.setTexture(va, index: 3)
            e.setTexture(selOut, index: 4)
            e.setBytes(&blk, length: 8, index: 0)
            e.setBuffer(badCount, offset: 0, index: 1)
            var spOn = SIMD4<Float>(1, benchPan, G, Self.splatHard)
            e.setTexture(fA, index: 5); e.setTexture(fB, index: 6)
            e.setBuffer(tp.spA, offset: 0, index: 5); e.setBuffer(tp.spB, offset: 0, index: 6); e.setBytes(&spOn, length: 16, index: 7)
            e.setBytes(&glob, length: 8, index: 2)
            e.setBytes(&opt, length: 8, index: 3)
            e.setBytes(&lam, length: 4, index: 4)
            e.setBuffer(hudS[hudPar], offset: 0, index: 8); e.setBuffer(hudS[1 - hudPar], offset: 0, index: 9); e.setBytes(&hudOn, length: 4, index: 10)
            e.setBuffer(emaBuf, offset: 0, index: 11)
            e.setBuffer(hudAny, offset: hudPar * 4, index: 12); e.setBuffer(hudAny, offset: (1 - hudPar) * 4, index: 13)
            e.setTexture(gridAlt, index: 7)
            dispatch(e, benchPan >= Self.popS ? (tp.selectPop ?? tp.select) : tp.select, gridSize)
            let last = pi == passes.count - 1
            if (Self.p2 & 64) != 0 || (Self.p3 & 8) != 0 {
                cut("stage.select")
                if reo && last && Self.hud { emaPass(); emaDone = true }
                var th = SIMD2<Float>(Self.holeCost, 0.06)
                e.setTexture(ga, index: 0); e.setTexture(gb, index: 1); e.setTexture(gm, index: 2); e.setTexture(gx, index: 3)
                e.setTexture(fA, index: 4); e.setTexture(fB, index: 5)
                e.setBytes(&G, length: 4, index: 0); e.setBuffer(hudS[hudPar], offset: 0, index: 1); e.setBytes(&hudOn, length: 4, index: 2)
                e.setBytes(&th, length: 8, index: 3); e.setBuffer(hudAny, offset: hudPar * 4, index: 4)
                dispatch(e, tp.gridFix, gridSize)
                selOut = gx
                cut("stage.gridfix")
            } else if reo && last && Self.hud { barrier(); emaPass(); emaDone = true }
            outs.append(selOut)
        }
        if Self.hud && !emaDone { barrier(); emaPass() }
        e.endEncoding()
        if profile { cmd.commit(); cmd.waitUntilCompleted(); Self.stageMs["stage.ema", default: []].append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000) }
        hudClear = false
        hudPar = 1 - hudPar
        return outs
    }
}

/// The refiner hook on a pair's own fields (Motion AI's LayeredMix refiner): asked for every pair, encodes its pack into the
/// pair's command buffer after this engine's first splat, gets this engine's midpoint grid of every made frame after
/// its grid fix, and finishes the pair's frames once that buffer retired. This engine's frames are the fallback
/// whenever it declines, fails or is late (its warps then run from a deferred buffer); with an `exclusive` refiner
/// that fallback is a plain dissolve of A and B instead (no warp of this engine is shown). One pair at a time.
@available(macOS 26.0, iOS 26.0, *)
protocol MotionPairRefiner: AnyObject, Sendable {
    /// Take this pair (`phases` made frames: 1, or 3 for 4x)? `eligible` false: a pair the refiner cannot cover (fade
    /// guard, phase split, profiling). False = this engine alone (the refiner records why).
    func begin(pair: Int, device: MTLDevice, width: Int, height: Int, phases: Int, eligible: Bool) -> Bool
    /// The pair's buffer `cmd` (no encoder open) holds every input: encode what the refiner needs in it (an event
    /// signal; the refiner's own work goes to its own buffers). False: nothing encoded, refiner released.
    func encode(_ cmd: MTLCommandBuffer, _ i: MotionRefineInputs) -> Bool
    /// Optional, right after `begin` (before the anchored search is done): encode into `cmd` (no encoder open, committed
    /// by the caller) the part of `encode` that does not read the anchored fields `fA` / `fB`. True: `encode` then does
    /// the rest only.
    func encodeEarly(_ cmd: MTLCommandBuffer, _ i: MotionRefineInputs) -> Bool
    /// The buffer holding `encode`'s work, before its commit (the refiner may start on its completion). The rest of
    /// this engine's pair runs in later buffers.
    func attach(_ cmd: MTLCommandBuffer, pair: Int)
    /// This engine's final midpoint grid of made frame `phase` (rgba16Float on the selection grid: d guide px, cost,
    /// side) is encoded in `cmd`, no encoder open: encode what the refiner takes from it into `cmd` (own encoders).
    /// `last`: the pair's last one (the refiner may then wait for `cmd`).
    func encodeMid(_ cmd: MTLCommandBuffer, phase: Int, mid: MTLTexture, last: Bool)
    /// Optional: the subtitle guard's glyph mask (`MotionRefineInputs.glyphMask`) is complete at the end of `cmd` (no
    /// encoder open; committed after this pair's last selection buffer).
    func encodeGlyph(_ cmd: MTLCommandBuffer)
    /// The pair ends without the refiner's frames (failed, or a cut / rejected repeat). `made`: it was a fallback.
    func cancel(made: Bool)
    /// True: this engine shows no warped frame of its own while this refiner is attached: a pair the refiner does not
    /// deliver (declined, fade, late, failed) is the plain dissolve of A and B (cuts and rejected pairs repeat A).
    var exclusive: Bool { get }
    /// Optional: a fade / exposure pair (or a hysteresis pair after one) kept off the refiner; `begin` is not asked.
    func fadeHeld(pair: Int)
    /// Optional: a pair ended as a cut / rejected repeat of A, whether the refiner had taken it (then right after
    /// `cancel(made: false)`) or not.
    func repeated(pair: Int)
    /// This engine's pair is decided (made): deliver(true) = use the refiner's frames (the ones `encode` got);
    /// false = this engine's own (its deferred warps are then committed).
    func refine(pair: Int, deliver: @escaping @Sendable (Bool) -> Void)
}
@available(macOS 26.0, iOS 26.0, *)
extension MotionPairRefiner {
    func encodeEarly(_ cmd: MTLCommandBuffer, _ i: MotionRefineInputs) -> Bool { false }
    func encodeGlyph(_ cmd: MTLCommandBuffer) {}
    var exclusive: Bool { false }
    func fadeHeld(pair: Int) {}
    func repeated(pair: Int) {}
}

/// What a refiner reads from a pair, and its own output planes (8-bit 420v or 10-bit x420 views), one per made frame.
@available(macOS 26.0, iOS 26.0, *)
struct MotionRefineInputs: @unchecked Sendable {
    public var yA, cA, yB, cB: MTLTexture
    public var yOs, cOs: [MTLTexture]
    /// VideoToolbox fields (rg16Float, guide px): A -> B and B -> A.
    public var va, vb: MTLTexture
    /// Anchored fields (rgba16Float on the selection grid, guide px).
    public var fA, fB: MTLTexture
    /// The engine's guides of the pair (r8Unorm, guide size; B's normalized one under the fade guard).
    public var gA, gB: MTLTexture
    /// Static-HUD state, float2 per grid cell (.y > 0.5: the cell is held as HUD); `hudOn` false: none.
    public var hud: MTLBuffer
    public var hudOn: Bool
    public var cells: MotionFieldStage.Size, grid: Int, guide: MotionFieldStage.Size
    /// Subtitle guard: glyph classes per guide px (r16Uint, band rows) and its found-flag buffer; nil = off.
    public var glyphMask: MTLTexture?, glyphAny: MTLBuffer?
    public var band: SIMD2<Int32>
    /// Phase t of every made frame (0.5, or 0.25 / 0.5 / 0.75).
    public var phases: [Float]
    public var tenBit: Bool { yA.pixelFormat == .r16Unorm }
}

