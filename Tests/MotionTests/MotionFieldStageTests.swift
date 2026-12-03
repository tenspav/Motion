import XCTest
import CoreVideo
import Metal
@testable import Motion

/// Motion-field stage smoke tests on the GPU: a synthetic pan through the stage, with and without a refiner that
/// declines every pair.
@available(macOS 26.0, iOS 26.0, *)
final class MotionFieldStageTests: XCTestCase {
    static let w = 640, h = 360, shift = 6

    /// A textured 8-bit 420v frame, IOSurface-backed, panned `dx` px to the left.
    static func frame(dx: Int) -> CVPixelBuffer {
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

    /// FNV-1a over both planes' visible bytes.
    static func digest(_ b: CVPixelBuffer) -> UInt64 {
        CVPixelBufferLockBaseAddress(b, .readOnly); defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        var hsh: UInt64 = 0xcbf29ce484222325
        for p in 0..<CVPixelBufferGetPlaneCount(b) {
            let base = CVPixelBufferGetBaseAddressOfPlane(b, p)!.assumingMemoryBound(to: UInt8.self)
            let rs = CVPixelBufferGetBytesPerRowOfPlane(b, p)
            let rowBytes = CVPixelBufferGetWidthOfPlane(b, p) * (p == 0 ? 1 : 2)
            for r in 0..<CVPixelBufferGetHeightOfPlane(b, p) { for c in 0..<rowBytes { hsh = (hsh ^ UInt64(base[r * rs + c])) &* 0x100000001b3 } }
        }
        return hsh
    }

    final class DecliningRefiner: MotionPairRefiner, @unchecked Sendable {
        var asked = 0
        func begin(pair: Int, device: MTLDevice, width: Int, height: Int, phases: Int, eligible: Bool) -> Bool { asked += 1; return false }
        func encode(_ cmd: MTLCommandBuffer, _ i: MotionRefineInputs) -> Bool { false }
        func attach(_ cmd: MTLCommandBuffer, pair: Int) {}
        func encodeMid(_ cmd: MTLCommandBuffer, phase: Int, mid: MTLTexture, last: Bool) {}
        func cancel(made: Bool) {}
        func refine(pair: Int, deliver: @escaping @Sendable (Bool) -> Void) { deliver(false) }
    }

    /// An exclusive refiner that declines every pair: the engine then shows the plain dissolve of A and B.
    final class ExclusiveDecliningRefiner: MotionPairRefiner, @unchecked Sendable {
        var exclusive: Bool { true }
        func begin(pair: Int, device: MTLDevice, width: Int, height: Int, phases: Int, eligible: Bool) -> Bool { false }
        func encode(_ cmd: MTLCommandBuffer, _ i: MotionRefineInputs) -> Bool { false }
        func attach(_ cmd: MTLCommandBuffer, pair: Int) {}
        func encodeMid(_ cmd: MTLCommandBuffer, phase: Int, mid: MTLTexture, last: Bool) {}
        func cancel(made: Bool) {}
        func refine(pair: Int, deliver: @escaping @Sendable (Bool) -> Void) { deliver(false) }
    }

    /// Runs one pair through a fresh engine and returns the made frame's digest.
    func run(refiner: MotionPairRefiner?) throws -> UInt64 { Self.digest(try make(refiner: refiner)) }

    /// Runs one pair through a fresh engine and returns the made frame.
    func make(refiner: MotionPairRefiner?) throws -> CVPixelBuffer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        let m = try XCTUnwrap(MotionFieldStage(width: Self.w, height: Self.h))
        m.refiner = refiner
        try m.start(); defer { m.end() }
        let a = Self.frame(dx: 0), b = Self.frame(dx: Self.shift)
        let done = expectation(description: "made frame")
        nonisolated(unsafe) var out: CVPixelBuffer?
        nonisolated(unsafe) var err: Error?
        m.interpolate(prev: a, cur: b) { made, e in out = made; err = e; done.fulfill() }
        wait(for: [done], timeout: 10)
        XCTAssertNil(err)
        let made = try XCTUnwrap(out)
        XCTAssertEqual(CVPixelBufferGetWidth(made), Self.w)
        XCTAssertEqual(CVPixelBufferGetHeight(made), Self.h)
        XCTAssertEqual(CVPixelBufferGetPixelFormatType(made), kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        return made
    }

    /// Film mode (24 -> 60 FPS): each pass list makes three frames in t order, and the outer phases differ.
    func testFilmPassesMakeThreeFrames() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        let m = try XCTUnwrap(MotionFieldStage(size: MotionFieldStage.Size(Self.w, Self.h), film: true))
        XCTAssertTrue(m.film)
        XCTAssertFalse(m.fourX)
        try m.start(); defer { m.end() }
        let a = Self.frame(dx: 0), b = Self.frame(dx: Self.shift)
        for odd in [false, true] {
            let done = expectation(description: "film frames")
            nonisolated(unsafe) var out: [CVPixelBuffer]?
            nonisolated(unsafe) var err: Error?
            _ = m.trySubmitFilm(prev: a, cur: b, odd: odd) { o, e in out = o; err = e; done.fulfill() }
            wait(for: [done], timeout: 10)
            XCTAssertNil(err)
            let o = try XCTUnwrap(out)
            XCTAssertEqual(o.count, 3)
            for f in o { XCTAssertEqual(CVPixelBufferGetWidth(f), Self.w); XCTAssertEqual(CVPixelBufferGetHeight(f), Self.h) }
            if m.lastOutcome == .made { XCTAssertNotEqual(Self.digest(o[0]), Self.digest(o[2]), "t = \(odd ? 0.2 : 0.4) and \(odd ? 0.6 : 0.8) came out the same") }
        }
    }

    /// Film 120 (24 -> 120 FPS): five frames per pair, the four shown ones all different.
    func testFilm120PassesMakeFiveFrames() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        let m = try XCTUnwrap(MotionFieldStage(size: MotionFieldStage.Size(Self.w, Self.h), film120: true))
        XCTAssertTrue(m.film120)
        try m.start(); defer { m.end() }
        let done = expectation(description: "film 120 frames")
        nonisolated(unsafe) var out: [CVPixelBuffer]?
        nonisolated(unsafe) var err: Error?
        _ = m.trySubmitFilm120(prev: Self.frame(dx: 0), cur: Self.frame(dx: Self.shift)) { o, e in out = o; err = e; done.fulfill() }
        wait(for: [done], timeout: 10)
        XCTAssertNil(err)
        let o = try XCTUnwrap(out)
        XCTAssertEqual(o.count, 5)
        if m.lastOutcome == .made { XCTAssertEqual(Set([0, 1, 3, 4].map { Self.digest(o[$0]) }).count, 4) }
    }

    func testPanMakesAFrame() throws {
        _ = try run(refiner: nil)
    }

    func testDecliningRefinerIsByteIdentical() throws {
        let plain = try run(refiner: nil)
        let r = DecliningRefiner()
        let hooked = try run(refiner: r)
        XCTAssertGreaterThan(r.asked, 0, "the refiner was never asked")
        XCTAssertEqual(plain, hooked)
    }

    func testExclusiveRefinerFallbackIsDissolve() throws {
        let made = try make(refiner: ExclusiveDecliningRefiner())
        let a = Self.frame(dx: 0), b = Self.frame(dx: Self.shift)
        for x in [a, b, made] { CVPixelBufferLockBaseAddress(x, .readOnly) }
        defer { for x in [a, b, made] { CVPixelBufferUnlockBaseAddress(x, .readOnly) } }
        func y(_ x: CVPixelBuffer) -> (UnsafePointer<UInt8>, Int) {
            (UnsafePointer(CVPixelBufferGetBaseAddressOfPlane(x, 0)!.assumingMemoryBound(to: UInt8.self)), CVPixelBufferGetBytesPerRowOfPlane(x, 0))
        }
        let (ya, sa) = y(a), (yb, sb) = y(b), (ym, sm) = y(made)
        var worst = 0
        for r in 0..<Self.h { for c in 0..<Self.w {
            let want = (Int(ya[r * sa + c]) + Int(yb[r * sb + c])) / 2
            worst = max(worst, abs(Int(ym[r * sm + c]) - want))
        } }
        XCTAssertLessThanOrEqual(worst, 1, "made frame is not the 50/50 dissolve")
    }

    func testFadeHysteresis() {
        // Default mode: a fade pair holds the refiner off for `holdN` more pairs.
        var hold = 0, ok = true
        (ok, hold) = MotionFieldStage.aiFadeStep(mode: "", fadePair: true, hold: hold, holdN: 2); XCTAssertFalse(ok)
        (ok, hold) = MotionFieldStage.aiFadeStep(mode: "", fadePair: false, hold: hold, holdN: 2); XCTAssertFalse(ok)
        (ok, hold) = MotionFieldStage.aiFadeStep(mode: "", fadePair: false, hold: hold, holdN: 2); XCTAssertFalse(ok)
        (ok, hold) = MotionFieldStage.aiFadeStep(mode: "", fadePair: false, hold: hold, holdN: 2); XCTAssertTrue(ok)
        XCTAssertTrue(MotionFieldStage.aiFadeStep(mode: "ai", fadePair: true, hold: 0, holdN: 2).refinerOK)
        XCTAssertFalse(MotionFieldStage.aiFadeStep(mode: "0", fadePair: true, hold: 0, holdN: 2).refinerOK)
    }
}
