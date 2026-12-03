import XCTest
import CoreML
import CoreVideo
import Metal
@testable import Motion

/// Motion AI: the guards (pure), the shader builds, the no-model path, and (when a model is present) the model
/// contract and a 1080p AI frame.
@available(macOS 26.0, iOS 26.0, *)
final class MotionAITests: XCTestCase {

    // MARK: pure state

    func testANEGuardEntersAndRecovers() {
        var g = ANEContentionGuard()
        var entered: ANEContentionGuard.Event?
        for _ in 0..<g.config.minPairs { entered = g.pair(late: true) ?? entered }
        guard case .entered(let share, _)? = entered else { return XCTFail("guard did not enter") }
        XCTAssertEqual(share, 1, accuracy: 1e-9)
        XCTAssertTrue(g.contended)
        var recovered: ANEContentionGuard.Event?
        for _ in 0..<(g.config.probeEvery * g.requiredProbes) {
            if g.tick() { recovered = g.probe(ms: 1.0) ?? recovered }
        }
        guard case .recovered(_, let probes, let native)? = recovered else { return XCTFail("guard did not recover") }
        XCTAssertEqual(probes, 3)
        XCTAssertEqual(native, g.config.probeEvery * 3)
        XCTAssertFalse(g.contended)
    }

    func testANEGuardSlowProbeKeepsNative() {
        var g = ANEContentionGuard()
        for _ in 0..<g.config.minPairs { _ = g.pair(late: true) }
        for _ in 0..<(g.config.probeEvery * 10) { if g.tick() { XCTAssertNil(g.probe(ms: 5.5)) } }
        XCTAssertTrue(g.contended)
        XCTAssertEqual(g.probes, 10)
    }

    func testANEGuardStaysHealthyUnderShare() {
        var g = ANEContentionGuard()
        for i in 0..<200 { XCTAssertNil(g.pair(late: i % 5 == 0)) }      // 20 % late: under the 25 % entry share
        XCTAssertFalse(g.contended)
    }

    func testStatsSummary() {
        var s = MotionAIStats()
        s.ran(aneMs: 1.2); s.ran(aneMs: 1.4); s.usedAI(); s.hold(.late); s.hold(.busy)
        XCTAssertEqual(s.heldTotal, 2)
        XCTAssertTrue(s.summary.hasPrefix("ANE 1."), s.summary)
        XCTAssertTrue(s.summary.contains("AI 1, held 2 (late 1, busy 1)"), s.summary)
    }

    func testAvailability() {
        XCTAssertNil(MotionAIAvailability.offReason(failed: nil, loaded: false, live: false, fits: true))
        XCTAssertNotNil(MotionAIAvailability.offReason(failed: "x", loaded: false, live: false, fits: true))
        XCTAssertNotNil(MotionAIAvailability.offReason(failed: nil, loaded: true, live: false, fits: true))
        XCTAssertNotNil(MotionAIAvailability.offReason(failed: nil, loaded: true, live: true, fits: false))
        XCTAssertNil(MotionAIAvailability.offReason(failed: nil, loaded: true, live: true, fits: true))
    }

    func testFirstWins() {
        let r = FirstWins()
        XCTAssertTrue(r.claim()); XCTAssertFalse(r.claim())
    }

    func testModelPlaceholder() {
        XCTAssertEqual(MotionAIModel.name, "MotionAI-LayeredMix-open")
        if ProcessInfo.processInfo.environment["MFG_AI_MODEL"] == nil {
            XCTAssertEqual(MotionAIModel.url() != nil, MotionAIModel.isBundled)
        }
    }

    // MARK: shaders (compile only)

    func testKernelsCompile() throws {
        guard let d = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        XCTAssertNoThrow(try MotionAIRefiner.compileKernels(device: d))
        XCTAssertNoThrow(try LayeredMixAdapter(device: d))
    }

    // MARK: reshaping

    /// The bundled model reshapes to 4K and back byte for byte, and to smaller sizes (shorter varints, re-encoded).
    func testModelReshape() throws {
        guard let u = MotionAIModel.bundledURL, u.pathExtension == "mlpackage" else { throw XCTSkip("no bundled .mlpackage") }
        let d = try Data(contentsOf: u.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel"))
        let own = try XCTUnwrap(MotionAIModel.nativeRaster(d))
        XCTAssertEqual(own.w, 240); XCTAssertEqual(own.h, 135)
        let big = try MotionAIModel.reshaped(d, from: own, to: (480, 270))
        XCTAssertEqual(big.count, d.count)
        let r = try XCTUnwrap(MotionAIModel.nativeRaster(big))
        XCTAssertEqual(r.w, 480); XCTAssertEqual(r.h, 270)
        XCTAssertEqual(try MotionAIModel.reshaped(big, from: r, to: own), d)
        for (w, h) in [(160, 90), (320, 180), (80, 45), (240, 100)] {          // 720p, 1440p, 360p, 1920 x 800
            let x = try MotionAIModel.reshaped(d, from: own, to: (w, h))
            let r = try XCTUnwrap(MotionAIModel.nativeRaster(x))
            XCTAssertEqual(r.w, w); XCTAssertEqual(r.h, h)
        }
        XCTAssertThrowsError(try MotionAIModel.reshaped(d, from: own, to: (0, 45)))
    }

    // MARK: no model

    /// Without a model every pair is the plain dissolve of A and B, and the session says why.
    func testNoModelDissolves() throws {
        guard MotionAIModel.url() == nil else { throw XCTSkip("a model is present") }
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        XCTAssertThrowsError(try MotionAI.loadModel())
        let w = 640, h = 360
        let m = try XCTUnwrap(MotionAI(width: w, height: h))
        try m.start(); defer { m.end() }
        let a = Self.frame(w, h, dx: 0), b = Self.frame(w, h, dx: 6)
        let made = try make(m, a, b)
        XCTAssertEqual(m.lastOutcome, .dissolve)
        XCTAssertNotNil(m.unavailableReason)
        XCTAssertLessThanOrEqual(Self.worstFromDissolve(made, a, b), 1)
    }

    // MARK: with a model (skipped when absent)

    static func modelOrSkip() throws -> URL {
        guard let u = MotionAIModel.url() else {
            throw XCTSkip("no Motion AI model: add Resources/\(MotionAIModel.name).mlpackage or set MFG_AI_MODEL")
        }
        return u
    }

    /// The model follows the contract the engine binds: Float16 [1, C, H, W] tensors, the inputs and outputs below.
    func testModelContract() throws {
        let src = try Self.modelOrSkip()
        let model = try MLModel(contentsOf: try MotionAIModel.compiled(src))
        let d = model.modelDescription
        let luma = try XCTUnwrap(d.inputDescriptionsByName["luma"]?.multiArrayConstraint?.shape.map(\.intValue))
        XCTAssertEqual(luma.count, 4)
        let (H, W) = (luma[2], luma[3])
        for (name, c) in MotionAIRefiner.inputSpec {
            let mc = try XCTUnwrap(d.inputDescriptionsByName[name]?.multiArrayConstraint, name)
            XCTAssertEqual(mc.dataType, .float16, name)
            XCTAssertEqual(mc.shape.map(\.intValue), [1, c, H, W], name)
        }
        for (name, c) in LayeredMixAdapter.outputSpec {
            let mc = try XCTUnwrap(d.outputDescriptionsByName[name]?.multiArrayConstraint, name)
            XCTAssertEqual(mc.dataType, .float16, name)
            let s = mc.shape.map(\.intValue)
            XCTAssertTrue(s.isEmpty || s == [1, c, H, W], "\(name): \(s)")
        }
    }

    /// A 1080p pan through the whole chain: once the model is loaded, pairs come back as AI frames.
    func testAIFrame1080p() throws {
        _ = try Self.modelOrSkip()
        try MotionAI.loadModel()
        let w = 1920, h = 1080
        let m = try XCTUnwrap(MotionAI(width: w, height: h))
        try m.start(); defer { m.end() }
        MotionAI.resetStats()
        var ai = 0
        for k in 0..<8 {
            _ = try make(m, Self.frame(w, h, dx: 6 * k), Self.frame(w, h, dx: 6 * k + 6))
            if m.lastOutcome == .ai { ai += 1 }
        }
        XCTAssertNil(m.unavailableReason)
        XCTAssertGreaterThan(ai, 0, MotionAI.stats.summary)
    }

    // MARK: helpers

    func make(_ m: MotionAI, _ a: CVPixelBuffer, _ b: CVPixelBuffer) throws -> CVPixelBuffer {
        let done = expectation(description: "made frame")
        nonisolated(unsafe) var out: CVPixelBuffer?
        nonisolated(unsafe) var err: Error?
        m.interpolate(prev: a, cur: b) { made, e in out = made; err = e; done.fulfill() }
        wait(for: [done], timeout: 10)
        XCTAssertNil(err)
        return try XCTUnwrap(out)
    }

    /// A textured 8-bit 420v frame, IOSurface-backed, panned `dx` px to the left.
    static func frame(_ w: Int, _ h: Int, dx: Int) -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                                    kCVPixelBufferMetalCompatibilityKey as String: true]
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, attrs as CFDictionary, &pb)
        let b = pb!
        CVPixelBufferLockBaseAddress(b, [])
        let y = CVPixelBufferGetBaseAddressOfPlane(b, 0)!.assumingMemoryBound(to: UInt8.self)
        let ys = CVPixelBufferGetBytesPerRowOfPlane(b, 0)
        for r in 0..<h { for c in 0..<w {
            let x = c + dx
            let v = 64 + ((x / 16 + r / 16) % 2) * 96 + ((x * 7 + r * 13) % 23)
            y[r * ys + c] = UInt8(min(235, v))
        } }
        let uv = CVPixelBufferGetBaseAddressOfPlane(b, 1)!.assumingMemoryBound(to: UInt8.self)
        let uvs = CVPixelBufferGetBytesPerRowOfPlane(b, 1)
        for r in 0..<(h / 2) { for c in 0..<(w / 2) { uv[r * uvs + 2 * c] = 128; uv[r * uvs + 2 * c + 1] = UInt8(100 + (c + dx / 2) % 40) } }
        CVPixelBufferUnlockBaseAddress(b, [])
        return b
    }

    /// Largest luma difference between `made` and the 50/50 dissolve of `a` and `b`.
    static func worstFromDissolve(_ made: CVPixelBuffer, _ a: CVPixelBuffer, _ b: CVPixelBuffer) -> Int {
        for x in [a, b, made] { CVPixelBufferLockBaseAddress(x, .readOnly) }
        defer { for x in [a, b, made] { CVPixelBufferUnlockBaseAddress(x, .readOnly) } }
        func y(_ x: CVPixelBuffer) -> (UnsafePointer<UInt8>, Int) {
            (UnsafePointer(CVPixelBufferGetBaseAddressOfPlane(x, 0)!.assumingMemoryBound(to: UInt8.self)), CVPixelBufferGetBytesPerRowOfPlane(x, 0))
        }
        let (ya, sa) = y(a), (yb, sb) = y(b), (ym, sm) = y(made)
        var worst = 0
        for r in 0..<CVPixelBufferGetHeight(made) { for c in 0..<CVPixelBufferGetWidth(made) {
            let want = (Int(ya[r * sa + c]) + Int(yb[r * sb + c])) / 2
            worst = max(worst, abs(Int(ym[r * sm + c]) - want))
        } }
        return worst
    }
}
