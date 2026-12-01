import Foundation
import CoreML

/// The LayeredMix model Motion AI runs on the Neural Engine.
///
/// Lookup order:
/// 1. `MFG_AI_MODEL`: a path to an `.mlpackage` or `.mlmodelc` (local experiments; nothing is copied).
/// 2. `Sources/Motion/Resources/MotionAI-LayeredMix-open.mlpackage`, shipped with the package as a SwiftPM resource.
///
/// TODO(model): the clean open-data model is still being trained. Until it is added under `Resources/`, `isBundled` is
/// false and `MotionAI` reports `unavailableReason` (pairs dissolve; callers should show native frames).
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

    struct Failure: Error, CustomStringConvertible { let description: String }

    /// A loadable compiled model for `src`: `src` itself when it is an `.mlmodelc`, else the cached compile of it
    /// (compiled now when missing or stale).
    static func compiled(_ src: URL) throws -> URL {
        if src.pathExtension == "mlmodelc" { return src }
        let fm = FileManager.default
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
