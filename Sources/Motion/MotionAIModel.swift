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

    private static func varint(_ b: [UInt8], _ i: inout Int, _ end: Int) -> UInt64? {
        var v: UInt64 = 0, shift: UInt64 = 0
        while i < end, shift < 64 {
            let x = b[i]; i += 1
            v |= UInt64(x & 0x7F) << shift
            if x & 0x80 == 0 { return v }
            shift += 7
        }
        return nil
    }
    private static func varintBytes(_ v: UInt64) -> [UInt8] {
        var v = v, o: [UInt8] = []
        repeat { var x = UInt8(v & 0x7F); v >>= 7; if v != 0 { x |= 0x80 }; o.append(x) } while v != 0
        return o
    }

    /// The model's raster from its first `[1, C, H, W]` feature shape (a packed int64 field: 0A len 01 C H W).
    static func nativeRaster(_ d: Data) -> (w: Int, h: Int)? {
        let b = [UInt8](d)
        var i = 0
        while i + 8 <= b.count {
            if b[i] == 0x0A, b[i + 2] == 0x01, (4...8).contains(Int(b[i + 1])) {
                var k = i + 3, end = i + 2 + Int(b[i + 1])
                if varint(b, &k, end) != nil, let h = varint(b, &k, end), let w = varint(b, &k, end), k == end, h > 1, w > 1 { return (Int(w), Int(h)) }
            }
            i += 1
        }
        return nil
    }

    /// The spec with every H and W of the feature descriptions (packed shapes 0A len 01 C H W) and of the program's
    /// tensor types (dimension constants 0A 03 08 <varint>) changed to `to`. The message is re-encoded with the new
    /// lengths (a value may take fewer or more bytes than before). The weights do not depend on the size (convolutions
    /// only). `from` must be the spec's own raster with both values of at least 128 (two-byte varints, so the patterns
    /// are unambiguous); `to`: 1 ... 16383 cells a side.
    static func reshaped(_ d: Data, from: (w: Int, h: Int), to: (w: Int, h: Int)) throws -> Data {
        guard (128..<16384).contains(from.w), (128..<16384).contains(from.h), (1..<16384).contains(to.w), (1..<16384).contains(to.h) else {
            throw Failure("the model cannot be reshaped from \(from.w * 8) x \(from.h * 8) to \(to.w * 8) x \(to.h * 8)")
        }
        let b = [UInt8](d)
        let oh = varintBytes(UInt64(from.h)), ow = varintBytes(UInt64(from.w))
        var subs: [Int: UInt64] = [:]
        var shapes = 0, dims = [0, 0]
        var i = 0
        while i + 8 <= b.count {
            if b[i] == 0x0A, b[i + 1] == 0x06, b[i + 2] == 0x01, Array(b[i + 4..<i + 8]) == oh + ow {
                subs[i + 4] = UInt64(to.h); subs[i + 6] = UInt64(to.w); shapes += 1; i += 8; continue
            }
            if b[i] == 0x0A, b[i + 1] == 0x03, b[i + 2] == 0x08 {
                let v = Array(b[i + 3..<i + 5])
                if v == oh { subs[i + 3] = UInt64(to.h); dims[0] += 1; i += 5; continue }
                if v == ow { subs[i + 3] = UInt64(to.w); dims[1] += 1; i += 5; continue }
            }
            i += 1
        }
        guard shapes > 0, dims[0] > 0, dims[0] == dims[1] else { throw Failure("unexpected model layout (shapes \(shapes), dims \(dims))") }
        var hit = 0
        guard let out = rewrite(b, 0, b.count, subs, &hit, message: true), hit == subs.count else {
            throw Failure("model spec could not be re-encoded (\(hit) of \(subs.count) sizes found)")
        }
        return Data(out)
    }

    /// Re-encodes b[s..<e] as a message (or, `message` false or not parseable as one, a packed varint run) with the
    /// varints starting at the keys of `subs` replaced; length-delimited fields that hold a replacement are re-encoded
    /// with their new length, the others copied. `hit` counts the replacements made.
    private static func rewrite(_ b: [UInt8], _ s: Int, _ e: Int, _ subs: [Int: UInt64], _ hit: inout Int, message: Bool) -> [UInt8]? {
        if message {
            var out: [UInt8] = [], i = s, h = 0
            var ok = true
            while i < e {
                let t0 = i
                guard let tag = varint(b, &i, e), tag >> 3 != 0 else { ok = false; break }
                out += b[t0..<i]
                switch tag & 7 {
                case 0:
                    let v0 = i
                    guard varint(b, &i, e) != nil else { ok = false; break }
                    if let n = subs[v0] { out += varintBytes(n); h += 1 } else { out += b[v0..<i] }
                case 1:
                    guard i + 8 <= e else { ok = false; break }
                    out += b[i..<i + 8]; i += 8
                case 5:
                    guard i + 4 <= e else { ok = false; break }
                    out += b[i..<i + 4]; i += 4
                case 2:
                    guard let len = varint(b, &i, e), i + Int(len) <= e else { ok = false; break }
                    let cs = i, ce = i + Int(len)
                    if subs.keys.contains(where: { $0 >= cs && $0 < ce }) {
                        var hh = 0
                        guard let c = rewrite(b, cs, ce, subs, &hh, message: true) ?? rewrite(b, cs, ce, subs, &hh, message: false) else { ok = false; break }
                        out += varintBytes(UInt64(c.count)); out += c; h += hh
                    } else {
                        out += varintBytes(len); out += b[cs..<ce]
                    }
                    i = ce
                default: ok = false
                }
                if !ok { break }
            }
            let want = subs.keys.filter { $0 >= s && $0 < e }.count
            if ok, i == e, h == want { hit += h; return out }
            if s == 0 && e == b.count { return nil }
            return nil
        }
        var out: [UInt8] = [], i = s, h = 0
        while i < e {
            let v0 = i
            guard varint(b, &i, e) != nil else { return nil }
            if let n = subs[v0] { out += varintBytes(n); h += 1 } else { out += b[v0..<i] }
        }
        guard h == subs.keys.filter({ $0 >= s && $0 < e }).count else { return nil }
        hit += h
        return out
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
