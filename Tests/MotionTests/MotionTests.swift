import XCTest
import CoreVideo
import Metal
@testable import Motion

/// Smoke tests on the GPU: a synthetic pan through the engine, with and without a refiner that declines every pair.
@available(macOS 26.0, iOS 26.0, *)
final class MotionTests: XCTestCase {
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

    /// Runs one pair through a fresh engine and returns the made frame's digest.
    func run(refiner: MotionPairRefiner?) throws -> UInt64 {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        let m = try XCTUnwrap(MotionInterpolator(width: Self.w, height: Self.h))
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
        return Self.digest(made)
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
}
