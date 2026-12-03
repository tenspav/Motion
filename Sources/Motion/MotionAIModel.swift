import Foundation
import CoreML

/// The LayeredMix model Motion AI runs on the Neural Engine.
///
/// Lookup order:
/// 1. `MFG_AI_MODEL`: a path to an `.mlpackage` or `.mlmodelc` (local experiments; nothing is copied).
/// 2. `Sources/Motion/Resources/MotionAI-LayeredMix-open.mlpackage`, shipped with the package as a SwiftPM resource.
///
/// An `.mlpackage` is compiled on first use and the compiled model is cached under the user's Caches directory
/// (`MotionAI/`), keyed by the package's size and modification date.
public enum MotionAIModel {
    /// Resource name of the bundled model (without extension).
    public static let name = "MotionAI-LayeredMix-open"
    /// The input / output contract the engine expects (see README "Model").
    public static let contract = "layered-mix-v1"

    /// The bundled model, if the package ships one.
    public static var bundledURL: URL? {
        for ext in ["mlpackage", "mlmodelc"] {
            if let u = Bundle.module.url(forResource: name, withExtension: ext, subdirectory: "Resources") { return u }
            if let u = Bundle.module.url(forResource: name, withExtension: ext) { return u }
        }
        return nil
    }
    /// True when the package ships the model in `Resources/`.
    public static var isBundled: Bool { bundledURL != nil }

    /// The model to load: `MFG_AI_MODEL` when it points at an existing file, else the bundled one.
    public static func url() -> URL? {
        if let p = ProcessInfo.processInfo.environment["MFG_AI_MODEL"], FileManager.default.fileExists(atPath: p) {
            return URL(fileURLWithPath: p)
        }
        return bundledURL
    }

    struct Failure: Error, CustomStringConvertible { let description: String; init(_ s: String) { description = s } }

    // MARK: reshaping (pure convolution model)

    /// Two-byte protobuf varint (128 ... 16383).
    private static func varint2(_ v: Int) -> [UInt8]? { (128..<16384).contains(v) ? [UInt8(0x80 | (v & 0x7F)), UInt8(v >> 7)] : nil }
    private static func value2(_ b: [UInt8], _ i: Int) -> Int? { b[i] & 0x80 != 0 && b[i + 1] & 0x80 == 0 ? Int(b[i] & 0x7F) | Int(b[i + 1]) << 7 : nil }
    /// The model's raster from its first `[1, C, H, W]` feature shape (packed int64: 0A 06 01 C H H W W).
    static func nativeRaster(_ d: Data) -> (w: Int, h: Int)? {
        let b = [UInt8](d)
        var i = 0
        while i + 8 <= b.count {
            if b[i] == 0x0A, b[i + 1] == 0x06, b[i + 2] == 0x01, let h = value2(b, i + 4), let w = value2(b, i + 6) { return (w, h) }
            i += 1
        }
        return nil
    }
    /// The spec with every H and W of the feature descriptions (packed shapes) and of the program's tensor types
    /// (dimension constants 0A 03 08 <varint>) changed to `to`. Byte lengths stay the same (two-byte varints on both
    /// sides), so no enclosing message length changes. The weights do not depend on the size (convolutions only).
    static func reshaped(_ d: Data, from: (w: Int, h: Int), to: (w: Int, h: Int)) throws -> Data {
        guard let oh = varint2(from.h), let ow = varint2(from.w), let nh = varint2(to.h), let nw = varint2(to.w) else {
            throw Failure("the model cannot be reshaped to \(to.w * 8) x \(to.h * 8) (frames of 1024 to 131064 px a side)")
        }
        var b = [UInt8](d)
        var shapes = 0, dims = [0, 0]
        var i = 0
        while i + 8 <= b.count {
            if b[i] == 0x0A, b[i + 1] == 0x06, b[i + 2] == 0x01, Array(b[i + 4..<i + 8]) == oh + ow {
                b.replaceSubrange(i + 4..<i + 8, with: nh + nw); shapes += 1; i += 8; continue
            }
            if b[i] == 0x0A, b[i + 1] == 0x03, b[i + 2] == 0x08 {
                let v = Array(b[i + 3..<i + 5])
                if v == oh { b.replaceSubrange(i + 3..<i + 5, with: nh); dims[0] += 1; i += 5; continue }
                if v == ow { b.replaceSubrange(i + 3..<i + 5, with: nw); dims[1] += 1; i += 5; continue }
            }
            i += 1
        }
        guard shapes > 0, dims[0] > 0, dims[0] == dims[1] else { throw Failure("unexpected model layout (shapes \(shapes), dims \(dims))") }
        return Data(b)
    }

    /// A loadable compiled model for `src`: `src` itself when it is an `.mlmodelc`, else the cached compile of it
    /// (compiled now when missing or stale). `raster` (frame size / 8): a copy of the package with its inputs and
    /// outputs reshaped to that size (`reshaped`), compiled and cached the same way; nil or the model's own size: as is.
    static func compiled(_ src: URL, raster: (w: Int, h: Int)? = nil) throws -> URL {
        if src.pathExtension == "mlmodelc" { return src }
        let fm = FileManager.default
        if let raster {
            let spec = src.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
            let b = try Data(contentsOf: spec)
            if let own = nativeRaster(b), own.w != raster.w || own.h != raster.h {
                let r = try reshaped(b, from: own, to: raster)
                let attrs = try fm.attributesOfItem(atPath: spec.path)
                let stamp = "\((attrs[.size] as? NSNumber)?.int64Value ?? 0)-\(Int((attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0))"
                let dir = try fm.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
                    .appendingPathComponent("MotionAI", isDirectory: true)
                try fm.createDirectory(at: dir, withIntermediateDirectories: true)
                let pkg = dir.appendingPathComponent("\(src.deletingPathExtension().lastPathComponent)-\(stamp)-\(raster.w * 8)x\(raster.h * 8).mlpackage")
                if !fm.fileExists(atPath: pkg.path) {
                    let tmp = dir.appendingPathComponent(UUID().uuidString + ".mlpackage")
                    try fm.copyItem(at: src, to: tmp)
                    try r.write(to: tmp.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel"))
                    do { try fm.moveItem(at: tmp, to: pkg) } catch { try? fm.removeItem(at: tmp) }
                }
                return try compiled(pkg)
            }
        }
        let attrs = try fm.attributesOfItem(atPath: src.path)
        let stamp = "\((attrs[.size] as? NSNumber)?.int64Value ?? 0)-\(Int((attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0))"
        let dir = try fm.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("MotionAI", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let dst = dir.appendingPathComponent("\(src.deletingPathExtension().lastPathComponent)-\(stamp).mlmodelc")
        if fm.fileExists(atPath: dst.path) { return dst }
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var r: Result<URL, Error>?
        Task.detached { do { r = .success(try await MLModel.compileModel(at: src)) } catch { r = .failure(error) }; sem.signal() }
        sem.wait()
        let tmp = try r!.get()
        do {
            try fm.moveItem(at: tmp, to: dst)
        } catch {
            if fm.fileExists(atPath: dst.path) { return dst }     // another process compiled it meanwhile
            return tmp
        }
        return dst
    }
}
