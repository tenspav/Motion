import Foundation
import Metal

/// Motion AI, stages 2 and 3 on the GPU side: the LayeredMix host adapter (contract `layered-mix-v1`).
///
/// The model (Neural Engine) reads the packed candidates (`motionPackCandidatesRaw`: luma 16, vectors 24, evidence 28
/// at frame / 8) and returns per-cell mode logits and a per-subcell mixture. This adapter turns them into a field, then
/// composes every made frame with a soft overlapped (OBMC) warp along the motion-field stage's midpoint grid:
///
/// - select (per 8 x 8 cell): full-span vectors = `vectors` x 512 (slots 0-4 the motion-estimation field at the cell
///   and its left / right / up / down neighbours, slot 5 the anchored field), six A -> B then six B -> A; validity =
///   evidence[12 + 6 dir + k]. Mode 0 = highest valid `mode0_logits` (lowest slot wins ties); mode 1 = highest valid
///   `mode1_logits` whose vector is more than 2 luma px from mode 0, else mode 0 again; no valid slot = stationary
///   taps. Stored in guide px (full-span / 2).
/// - field (per 4 x 4 subcell, TL TR BL BR = channel group s): mix4 (A0 B0 A1 B1 U at 5 s + k), detail4 (s),
///   protection4 max of (3 s + k).
/// - compose (per chroma px, its 2 x 2 luma px): the stage's midpoint grid (rgba16Float, one texel per 8 x 8 cell:
///   d guide px, cost, side) is upsampled softly: the 3 x 3 cells around the guide px with a tent 1.5 cells wide merge
///   into at most 3 entries, weighted by tent x exp(-(score - best) / 0.06). Per entry, the primary pair moves along
///   the entry's vector, the secondary pair stays the model's mode 1; the model's 4-tap mixture x phase factors
///   (1 - t, t, 1 - t, t) plus the unwarped blend U (faded out on well-matched entries moving at least `uMag` guide
///   px), the detail term x 4 t (1 - t) / 1023 clamped to the tap envelope. Near the frame border the one-sided edge
///   tap replaces an entry whose endpoint leaves the 8 px (luma) / 4 px (chroma) margin. Chroma uses the mixture
///   averaged over the 4 luma positions. 10-bit x420 codes / 1023, rounded once.
/// - gating: each phase's cells are sorted into lists before the ANE result (they need only the grid): cells whose
///   entries merge into one and stay inside the margins take a single-entry path; the frame pass skips the edge tap,
///   and the edge cells are redone with it (indirect dispatch). Bit-identical with the one-pass form.
final class LayeredMixAdapter: @unchecked Sendable {
    static let outputSpec = [("mode0_logits", 12), ("mode1_logits", 12), ("mix4", 20), ("detail4", 4), ("protection4", 12)]
    static let contract = MotionAIModel.contract
    /// The contract is chosen by the model's output names.
    static func matches(outputNames: some Sequence<String>) -> Bool {
        let n = Set(outputNames)
        return outputSpec.allSatisfy { n.contains($0.0) }
    }

    struct Params { var CW, CH: UInt32; var t: Float; var pad: UInt32 }
    struct Failure: Error, CustomStringConvertible { let description: String; init(_ s: String) { description = s } }

    /// Compose constants: unwarped-blend fade-out from this many guide px of entry motion (smoothstep from half of
    /// it), and the cost ramp of that fade (vp.w: smoothstep(vp.w / 2, vp.w, entry cost)).
    static let uMag: UInt32 = 16
    static let costRamp = SIMD4<Float>(0.03, 0.08, 0.03, 0.03)
    /// Gate: cells whose entries spread less than this many guide px per axis take the single-entry path (approximate).
    static let gate: Float = 16

    let CW: Int, CH: Int
    private let device: MTLDevice
    private let psoSelect, psoField, psoClass, psoArgs, psoEntries: MTLComputePipelineState
    private let psoWarp, psoWarpEdge: [Bool: MTLComputePipelineState]      // key: 10-bit
    /// Per cell: (A0, B0), (A1, B1) in guide px. Per subcell: (mix A0 B0 A1 B1), (mix U, detail, protection, 0).
    let t0, t1, m4, ex: MTLTexture
    /// Per phase slot: list counters, the three cell lists, indirect args, list sizes, per-cell class.
    private var slots: [Int: (cnt: MTLBuffer, lists: MTLBuffer, args: MTLBuffer, n: MTLBuffer, cls: MTLBuffer)] = [:]
    /// Per phase slot: the merged entries of every guide px (E0..E2, rgba32Float).
    private var entries: [Int: [MTLTexture]] = [:]

    init(device: MTLDevice, CW: Int = 240, CH: Int = 135) throws {
        self.CW = CW; self.CH = CH; self.device = device
        func lib(_ ten: Bool, _ extra: String = "") throws -> MTLLibrary {
            try device.makeLibrary(source: "#define LM_TEN_BIT \(ten ? 1 : 0)\n" + extra + Self.shaders, options: nil)
        }
        func pso(_ l: MTLLibrary, _ n: String) throws -> MTLComputePipelineState {
            guard let f = l.makeFunction(name: n) else { throw Failure("kernel \(n)") }
            return try device.makeComputePipelineState(function: f)
        }
        let l8 = try lib(false), l10 = try lib(true)
        psoSelect = try pso(l8, "lmSelect"); psoField = try pso(l8, "lmField")
        psoClass = try pso(l8, "lmClass"); psoArgs = try pso(l8, "lmArgs"); psoEntries = try pso(l8, "lmEntries")
        psoWarp = [false: try pso(l8, "lmWarpSoft"), true: try pso(l10, "lmWarpSoft")]
        psoWarpEdge = [false: try pso(l8, "lmWarpSoftEdge"), true: try pso(l10, "lmWarpSoftEdge")]
        func tex(_ w: Int, _ h: Int) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
            guard let t = device.makeTexture(descriptor: d) else { throw Failure("texture") }
            return t
        }
        t0 = try tex(CW, CH); t1 = try tex(CW, CH); m4 = try tex(2 * CW, 2 * CH); ex = try tex(2 * CW, 2 * CH)
    }

    private func dispatch(_ e: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ w: Int, _ h: Int) {
        e.setComputePipelineState(p)
        e.dispatchThreadgroups(MTLSize(width: (w + 15) / 16, height: (h + 15) / 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    }

    /// Once per pair, after the prediction: select both modes and expand the subcell field. `outputs` in `outputSpec`
    /// order (r16Float views, W x C·H). Ends with a texture barrier.
    func encodeResolve(_ e: MTLComputeCommandEncoder, vectors: MTLTexture, evidence: MTLTexture, outputs: [MTLTexture]) {
        var p = Params(CW: UInt32(CW), CH: UInt32(CH), t: 0.5, pad: 0)
        e.setTexture(vectors, index: 0); e.setTexture(evidence, index: 1); e.setTexture(outputs[0], index: 2); e.setTexture(outputs[1], index: 3)
        e.setTexture(t0, index: 4); e.setTexture(t1, index: 5)
        e.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
        dispatch(e, psoSelect, CW, CH)
        e.setTexture(outputs[2], index: 0); e.setTexture(outputs[3], index: 1); e.setTexture(outputs[4], index: 2)
        e.setTexture(m4, index: 3); e.setTexture(ex, index: 4)
        e.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
        dispatch(e, psoField, 2 * CW, 2 * CH)
        e.memoryBarrier(scope: .textures)
    }

    /// Compose flags (vf.x): lowCostNoU (16384), the only flag the lean compose reads.
    static let lowCostNoU: UInt32 = 16384
    private var vf: SIMD4<UInt32> { SIMD4(Self.lowCostNoU, 0, 3, Self.uMag) }
    /// ru: (bilinear 0, primary only 1, minimum entry share 0, 0).
    private var ru: SIMD4<Float> { SIMD4(0, 1, 0, 0) }

    /// Preparation that needs only the midpoint grid `mid` of phase slot `slot` (so it runs before the ANE result):
    /// the cell lists, then the merged entries of every guide px.
    func encodePrep(_ e: MTLComputeCommandEncoder, mid: MTLTexture, slot: Int, phase: Float, lumaSize: SIMD2<Int>) {
        let b = buffers(slot)
        e.setTexture(mid, index: 0); e.setBuffer(b.cnt, offset: 0, index: 0); e.setBuffer(b.lists, offset: 0, index: 1)
        var cp = SIMD4<Float>(phase, Self.gate, Float(lumaSize.x), Float(lumaSize.y)), cu = SIMD4<UInt32>(UInt32(CW), UInt32(CH), UInt32(CW * CH), 0)
        e.setBytes(&cp, length: 16, index: 2); e.setBytes(&cu, length: 16, index: 3); e.setBuffer(b.cls, offset: 0, index: 4)
        dispatch(e, psoClass, CW, CH)
        e.setComputePipelineState(psoArgs)
        e.setBuffer(b.cnt, offset: 0, index: 0); e.setBuffer(b.args, offset: 0, index: 1); e.setBuffer(b.n, offset: 0, index: 2)
        e.dispatchThreads(MTLSize(width: 3, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 3, height: 1, depth: 1))

        let E = entryTextures(slot, lumaSize.x / 2, lumaSize.y / 2)
        var p = Params(CW: UInt32(CW), CH: UInt32(CH), t: phase, pad: 0)
        var r = ru
        e.setTexture(mid, index: 12)
        for k in 0..<3 { e.setTexture(E[k], index: 15 + k) }
        e.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0); e.setBytes(&r, length: 16, index: 1)
        e.setBuffer(b.cls, offset: 0, index: 7)
        dispatch(e, psoEntries, lumaSize.x / 2, lumaSize.y / 2)
    }

    /// One made frame at phase t into yO / cO (x420 r16Unorm views when `tenBit`, else 420v r8Unorm / rg8Unorm), from
    /// the prepared entries of `slot` (`encodePrep`, same phase) and the resolved field (`encodeResolve`).
    func encodeWarp(_ e: MTLComputeCommandEncoder, yA: MTLTexture, yB: MTLTexture, cA: MTLTexture, cB: MTLTexture,
                    yO: MTLTexture, cO: MTLTexture, phase: Float, tenBit: Bool, mid: MTLTexture, slot: Int) {
        var p = Params(CW: UInt32(CW), CH: UInt32(CH), t: phase, pad: 0)
        var r = ru, f = vf, vp = Self.costRamp
        let E = entryTextures(slot, cO.width, cO.height)
        e.setTexture(yA, index: 0); e.setTexture(yB, index: 1); e.setTexture(cA, index: 2); e.setTexture(cB, index: 3)
        e.setTexture(yO, index: 4); e.setTexture(cO, index: 5)
        e.setTexture(t1, index: 7); e.setTexture(m4, index: 8); e.setTexture(ex, index: 9)
        e.setTexture(mid, index: 12)
        for k in 0..<3 { e.setTexture(E[k], index: 15 + k) }
        e.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0); e.setBytes(&r, length: 16, index: 1)
        e.setBytes(&f, length: 16, index: 3); e.setBytes(&vp, length: 16, index: 4)
        dispatch(e, psoWarp[tenBit]!, cO.width, cO.height)
        // The edge cells (list 2) again, with the edge tap.
        let b = buffers(slot)
        e.setBuffer(b.n, offset: 0, index: 6); e.setBuffer(b.lists, offset: 2 * CW * CH * 4, index: 5)
        e.setComputePipelineState(psoWarpEdge[tenBit]!)
        e.dispatchThreadgroups(indirectBuffer: b.args, indirectBufferOffset: 2 * 12, threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// The slot's last list sizes (cells: single entry, interior, edge), valid after the buffer completed.
    func listCounts(slot: Int) -> [UInt32] {
        guard let b = slots[slot] else { return [] }
        let q = b.n.contents().assumingMemoryBound(to: UInt32.self)
        return [q[0], q[1], q[2]]
    }

    private func entryTextures(_ slot: Int, _ w: Int, _ h: Int) -> [MTLTexture] {
        if let t = entries[slot], t[0].width == w, t[0].height == h { return t }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .private
        let t = (0..<3).map { _ in device.makeTexture(descriptor: d)! }
        entries[slot] = t
        return t
    }

    private func buffers(_ k: Int) -> (cnt: MTLBuffer, lists: MTLBuffer, args: MTLBuffer, n: MTLBuffer, cls: MTLBuffer) {
        if let b = slots[k] { return b }
        let cnt = device.makeBuffer(length: 16, options: .storageModeShared)!
        memset(cnt.contents(), 0, 16)
        let b = (cnt, device.makeBuffer(length: 3 * CW * CH * 4, options: .storageModePrivate)!,
                 device.makeBuffer(length: 48, options: .storageModePrivate)!, device.makeBuffer(length: 16, options: .storageModeShared)!,
                 device.makeBuffer(length: CW * CH, options: .storageModePrivate)!)
        slots[k] = b
        return b
    }

    static let shaders = """
    #include <metal_stdlib>
    using namespace metal;
    struct LMParams { uint CW, CH; float t; uint pad; };
    constexpr sampler lmLin(coord::pixel, address::clamp_to_edge, filter::linear);
    constexpr sampler lmNear(coord::pixel, address::clamp_to_edge, filter::nearest);
    // Decoded codes / 1023: x420 words (code << 6) seen as r16Unorm; 420v r8Unorm as is.
    constant float lmScale = LM_TEN_BIT ? 65535.0f / (64.0f * 1023.0f) : 1.0f;
    inline float lmOut(float v) { return LM_TEN_BIT ? rint(clamp(v * 1023.0f, 0.0f, 1023.0f)) * (64.0f / 65535.0f) : saturate(v); }
    inline float lmGet(texture2d<half, access::read> s, uint2 p, uint c, uint h) { return float(s.read(uint2(p.x, p.y + c * h)).r); }
    inline float2 lmVec(texture2d<half, access::read> v, uint2 p, uint c, uint h) {
        return 512.0f * float2(lmGet(v, p, 2 * c, h), lmGet(v, p, 2 * c + 1, h));
    }

    kernel void lmSelect(texture2d<half, access::read> vectors [[texture(0)]], texture2d<half, access::read> evidence [[texture(1)]],
                         texture2d<half, access::read> mode0 [[texture(2)]], texture2d<half, access::read> mode1 [[texture(3)]],
                         texture2d<half, access::write> t0 [[texture(4)]], texture2d<half, access::write> t1 [[texture(5)]],
                         constant LMParams &p [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= p.CW || id.y >= p.CH) return;
        uint h = p.CH;
        float2 prim[2], sec[2];
        for (uint dir = 0; dir < 2; dir++) {
            float best = -INFINITY; int bi = -1;
            for (uint k = 0; k < 6; k++) {
                uint c = 6 * dir + k;
                float s = lmGet(mode0, id, c, h);
                if (lmGet(evidence, id, 12 + c, h) > 0.5f && s > best) { best = s; bi = int(k); }
            }
            float2 a = bi >= 0 ? lmVec(vectors, id, 6 * dir + uint(bi), h) : float2(0.0f);
            float2 b = a;
            if (bi >= 0) {
                float best1 = -INFINITY;
                for (uint k = 0; k < 6; k++) {
                    uint c = 6 * dir + k;
                    if (lmGet(evidence, id, 12 + c, h) <= 0.5f) continue;
                    float2 v = lmVec(vectors, id, c, h);
                    float s = lmGet(mode1, id, c, h);
                    if (length(v - a) > 2.0f && s > best1) { best1 = s; b = v; }
                }
            }
            prim[dir] = 0.5f * a; sec[dir] = 0.5f * b;          // guide px
        }
        t0.write(half4(half2(prim[0]), half2(prim[1])), id);
        t1.write(half4(half2(sec[0]), half2(sec[1])), id);
    }

    kernel void lmField(texture2d<half, access::read> mx [[texture(0)]], texture2d<half, access::read> dt [[texture(1)]],
                        texture2d<half, access::read> pr [[texture(2)]],
                        texture2d<half, access::write> m4 [[texture(3)]], texture2d<half, access::write> ex [[texture(4)]],
                        constant LMParams &p [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= 2 * p.CW || id.y >= 2 * p.CH) return;
        uint2 c = id / 2;
        uint s = (id.y % 2) * 2 + (id.x % 2), h = p.CH;
        float prot = max(max(lmGet(pr, c, 3 * s, h), lmGet(pr, c, 3 * s + 1, h)), lmGet(pr, c, 3 * s + 2, h));
        m4.write(half4(lmGet(mx, c, 5 * s, h), lmGet(mx, c, 5 * s + 1, h), lmGet(mx, c, 5 * s + 2, h), lmGet(mx, c, 5 * s + 3, h)), id);
        ex.write(half4(lmGet(mx, c, 5 * s + 4, h), lmGet(dt, c, s, h), prot, 0.0h), id);
    }

    // The one-sided edge tap of one pixel, from the compose's own taps a (A at pa) and b (B at pb); u = the plain
    // blend, aP = A at the pixel. kind: 1 one-sided cell, 2 frame-edge pixel, 0 otherwise.
    inline bool lmIn(float2 p, float2 s) { return all(p >= 0.0f) && all(p <= s); }
    inline float lmEdgeW(float2 p, float2 s, float M) { return clamp(min(min(p.x, p.y), min(s.x - p.x, s.y - p.y)) / M, 0.0f, 1.0f); }
    template <typename T>
    inline T lmEdgeTap(T a, T b, T u, T aP, float2 pa, float2 pb, float2 s, float side, float cost, float t, float M, thread uint &kind) {
        bool okA = lmIn(pa, s), okB = lmIn(pb, s);
        T o = (side == 1.0f || !okB) && okA ? a : ((side == 2.0f || !okA) && okB ? b : (okA && okB ? mix(a, b, t) : aP));
        bool edge = side == 0.0f && !(all(min(pa, pb) >= M) && all(max(pa, pb) <= s - M));
        if (edge) {
            float wa = okA ? lmEdgeW(pa, s, M) : 0.0f, wb = okB ? lmEdgeW(pb, s, M) : 0.0f;
            if (t != 0.5f) { wa *= 1.0f - t; wb *= t; }
            if (wa + wb > 0.0f) o = (wa * a + wb * b) / (wa + wb);
        }
        kind = side != 0.0f ? 1u : (edge ? 2u : 0u);
        return side == 0.0f ? mix(o, u, smoothstep(0.03f, 0.08f, cost)) : o;
    }
    inline bool lmMerge(float4 a, float4 e) { return a.w == e.w && all(fabs(a.xy - e.xy) < max(2.0f, 0.3f * length(e.xy))); }
    inline void lmAdd(thread float4 &e0, thread float4 &e1, thread float4 &e2, thread float &b0, thread float &b1, thread float &b2, float4 e, float b) {
        if (b0 > 0.0f && lmMerge(e0, e)) { e0.xyz = (e0.xyz * b0 + e.xyz * b) / (b0 + b); b0 += b; }
        else if (b1 > 0.0f && lmMerge(e1, e)) { e1.xyz = (e1.xyz * b1 + e.xyz * b) / (b1 + b); b1 += b; }
        else if (b2 > 0.0f && lmMerge(e2, e)) { e2.xyz = (e2.xyz * b2 + e.xyz * b) / (b2 + b); b2 += b; }
        else if (b0 <= 0.0f) { e0 = e; b0 = b; }
        else if (b1 <= 0.0f) { e1 = e; b1 = b; }
        else if (b2 <= 0.0f) { e2 = e; b2 = b; }
    }
    // Scores and shares of merged entries with tent weights b. An entry leaving the (guide) frame scores max(0.04, its
    // cost), a zero vector -0.004, others 0; weights b exp(-(c - cmin) / 0.06). kind 0 (one merged entry): no scores.
    inline void lmSoftScore(constant float4 &ru, constant LMParams &p, float2 csz, uint2 id, const int kind, thread float4 &e0, thread float4 &e1, thread float4 &e2,
                            float b0, float b1, float b2, thread float &k0, thread float &k1, thread float &k2) {
        float t = p.t;
        if (kind != 0 && b1 > 0.0f) {
            float2 m = float2(id) + 0.5f;
            #define LM_C(e) (!(lmIn(m + t * (e).xy, csz) && lmIn(m - (1.0f - t) * (e).xy, csz)) ? max(0.04f, (e).z) : (all(fabs((e).xy) < 0.25f) ? -0.004f : 0.0f))
            float c0 = LM_C(e0), c1 = LM_C(e1), c2 = b2 > 0.0f ? LM_C(e2) : 1e9f;
            #undef LM_C
            float cm = min(c0, min(c1, c2));
            b0 *= exp(-(c0 - cm) / 0.06f); b1 *= exp(-(c1 - cm) / 0.06f); b2 = b2 > 0.0f ? b2 * exp(-(c2 - cm) / 0.06f) : 0.0f;
        }
        float ws = b0 + b1 + b2;
        k0 = b0 / ws; k1 = b1 / ws; k2 = b2 / ws;
        // ru.z: entries under this share are dropped (the strongest always stays), the rest renormalized.
        if (ru.z > 0.0f) {
            float km = max(k0, max(k1, k2));
            k0 = k0 < ru.z && k0 < km ? 0.0f : k0; k1 = k1 < ru.z && k1 < km ? 0.0f : k1; k2 = k2 < ru.z && k2 < km ? 0.0f : k2;
            float kn = k0 + k1 + k2; k0 /= kn; k1 /= kn; k2 /= kn;
        }
    }
    // The entries of guide px id: the 3x3 cells around (tent 1.5 cells), merged. kind 0: one entry, the running
    // tent-weighted mean of the 9 cells (the merge's own arithmetic when they all merge); 20: merged, unscored (the
    // shares are the raw tent weights).
    inline void lmSoftEntries(texture2d<half, access::read> mv, constant float4 &ru, constant LMParams &p, float2 csz, uint2 id, const int kind,
                              thread float4 &e0, thread float4 &e1, thread float4 &e2, thread float &k0, thread float &k1, thread float &k2) {
        uint2 cmax = uint2(p.CW - 1, p.CH - 1);
        e0 = 0.0f; e1 = 0.0f; e2 = 0.0f; float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        {
            int2 hi = int2(cmax);
            float2 u = (float2(id) + 0.5f) / 4.0f - 0.5f;
            int2 cbs = int2(floor(u + 0.5f)) - 1;
            if (kind == 0) {
                for (int k = 0; k < 9; k++) {
                    int2 cc = cbs + int2(k % 3, k / 3);
                    float2 dd = fabs(u - float2(cc));
                    float b = max(0.0f, 1.0f - dd.x / 1.5f) * max(0.0f, 1.0f - dd.y / 1.5f);
                    if (b <= 0.0f) continue;
                    float4 e = float4(mv.read(uint2(clamp(cc, int2(0), hi))));
                    if (b0 > 0.0f) { e0.xyz = (e0.xyz * b0 + e.xyz * b) / (b0 + b); b0 += b; } else { e0 = e; b0 = b; }
                }
            } else {
                for (int k = 0; k < 9; k++) {
                    int2 cc = cbs + int2(k % 3, k / 3);
                    float2 dd = fabs(u - float2(cc));
                    float b = max(0.0f, 1.0f - dd.x / 1.5f) * max(0.0f, 1.0f - dd.y / 1.5f);
                    if (b <= 0.0f) continue;
                    lmAdd(e0, e1, e2, b0, b1, b2, float4(mv.read(uint2(clamp(cc, int2(0), hi)))), b);
                }
            }
        }
        if (kind == 20) { k0 = b0; k1 = b1; k2 = b2; return; }
        lmSoftScore(ru, p, csz, id, kind, e0, e1, e2, b0, b1, b2, k0, k1, k2);
    }
    #define LM_SOFT_ARGS texture2d<float, access::sample> yA, texture2d<float, access::sample> yB, texture2d<float, access::sample> cA, texture2d<float, access::sample> cB, \
        texture2d<float, access::write> yO, texture2d<float, access::write> cO, texture2d<float, access::read> t1, \
        texture2d<float, access::sample> m4, texture2d<float, access::sample> ex, constant float4 &ru, texture2d<half, access::read> mv, \
        constant uint4 &vf, constant float4 &vp, constant LMParams &p, texture2d<float, access::read> E0, texture2d<float, access::read> E1, \
        texture2d<float, access::read> E2
    #define LM_SOFT_PASS yA, yB, cA, cB, yO, cO, t1, m4, ex, ru, mv, vf, vp, p, E0, E1, E2
    // One guide px (its 2 x 2 luma px and its chroma px) from the prepared entries E0..E2. withEdge: the edge tap where
    // an entry's endpoint leaves the margins (false: the frame pass, whose edge cells are redone with it).
    inline void lmSoftBody(LM_SOFT_ARGS, uint2 id, const bool withEdge) {
        float t = p.t, s = lmScale;
        const bool prim = ru.y > 0.5f, lowU = (vf.x & 16384u) != 0;
        float4 ph = float4(1.0f - t, t, 1.0f - t, t);
        uint2 cmax = uint2(p.CW - 1, p.CH - 1);
        float2 ysz = float2(yO.get_width(), yO.get_height()), csz = float2(cO.get_width(), cO.get_height());
        float4 e0, e1, e2; float k0, k1, k2;
        {
            // Entries from lmEntries (E0..E2: xyz, share; E1 / E2 only written where E0's share is under 1).
            float4 q = E0.read(id); e0 = float4(q.xyz, 0.0f); e1 = 0.0f; e2 = 0.0f;
            float b0 = fabs(q.w), b1 = 0.0f, b2 = 0.0f;
            if (q.w < 0.0f) { float4 q1 = E1.read(id), q2 = E2.read(id); e1 = float4(q1.xyz, 0.0f); b1 = q1.w; e2 = float4(q2.xyz, 0.0f); b2 = q2.w; }
            lmSoftScore(ru, p, csz, id, -1, e0, e1, e2, b0, b1, b2, k0, k1, k2);
        }
        // Entry weights' unwarped-blend factor (lowCostNoU), per entry.
        float um = vf.w > 0 ? float(vf.w) : 0.0f;
        #define LM_UF(e) (lowU ? mix(1.0f, smoothstep(0.5f * vp.w, vp.w, (e).z), um > 0.0f ? smoothstep(0.5f * um, um, length((e).xy)) : 1.0f) : 1.0f)
        float uf0 = LM_UF(e0), uf1 = LM_UF(e1), uf2 = LM_UF(e2);
        #undef LM_UF
        float4 wc4 = 0.0f; float wcu = 0.0f;
        for (uint j = 0; j < 2; j++) for (uint i = 0; i < 2; i++) {
            uint2 P = id * 2 + uint2(i, j);
            float2 pf = float2(P) + 0.5f;
            uint2 c = min(P / 8, cmax);
            float4 d1 = t1.read(c) * 2.0f;
            float a1 = 0.0f, bb1 = 0.0f;
            if (prim) { a1 = s * yA.sample(lmLin, pf - t * d1.xy).r; bb1 = s * yB.sample(lmLin, pf - (1.0f - t) * d1.zw).r; }
            float aP = s * yA.sample(lmLin, pf).r;
            float u = mix(aP, s * yB.sample(lmLin, pf).r, t);
            float4 w = m4.sample(lmLin, pf / 4.0f) * ph;
            float wu = ex.sample(lmLin, pf / 4.0f).x;
            float dt = ex.sample(lmNear, pf / 4.0f).y / 1023.0f * 4.0f * t * (1.0f - t);
            float y = 0.0f;
            for (int k = 0; k < 3; k++) {
                float kk = k == 0 ? k0 : k == 1 ? k1 : k2;
                if (kk <= 0.0f) continue;
                float4 e = k == 0 ? e0 : k == 1 ? e1 : e2;
                float wuk = wu * (k == 0 ? uf0 : k == 1 ? uf1 : uf2);
                float2 dq = 2.0f * e.xy, pa = pf + t * dq, pb = pf - (1.0f - t) * dq;
                float a0 = s * yA.sample(lmLin, pa).r, b0s = s * yB.sample(lmLin, pb).r;
                float4 tk = prim ? float4(a0, b0s, a1, bb1) : float4(a0, b0s, a0, b0s);
                float swk = w.x + w.y + w.z + w.w + wuk;
                float yk = swk > 1e-3f ? (dot(w, tk) + wuk * u) / swk : u;
                float lo = min(min(min(tk.x, tk.y), min(tk.z, tk.w)), u), hv = max(max(max(tk.x, tk.y), max(tk.z, tk.w)), u);
                yk = clamp(yk + dt * clamp((hv - lo) * 8.0f, 0.0f, 1.0f), lo, hv);
                if (withEdge && !(all(min(pa, pb) >= 8.0f) && all(max(pa, pb) <= ysz - 8.0f))) {
                    uint kd;
                    float y8 = lmEdgeTap(a0, b0s, u, aP, pa, pb, ysz, 0.0f, e.z, t, 8.0f, kd);
                    if (kd == 2u) yk = y8;
                }
                y += kk * yk;
            }
            yO.write(float4(lmOut(y)), P);
            wc4 += 0.25f * w; wcu += 0.25f * wu;
        }
        float2 pc = float2(id) + 0.5f;
        uint2 c = min(id / 4, cmax);
        float4 d1 = t1.read(c);
        float2 aPc = s * cA.sample(lmLin, pc).rg;
        float2 u = mix(aPc, s * cB.sample(lmLin, pc).rg, t);
        float2 a1 = 0.0f, bb1 = 0.0f;
        if (prim) { a1 = s * cA.sample(lmLin, pc - t * d1.xy).rg; bb1 = s * cB.sample(lmLin, pc - (1.0f - t) * d1.zw).rg; }
        float2 o = 0.0f;
        for (int k = 0; k < 3; k++) {
            float kk = k == 0 ? k0 : k == 1 ? k1 : k2;
            if (kk <= 0.0f) continue;
            float4 e = k == 0 ? e0 : k == 1 ? e1 : e2;
            float wuk = wcu * (k == 0 ? uf0 : k == 1 ? uf1 : uf2);
            float2 pa = pc + t * e.xy, pb = pc - (1.0f - t) * e.xy;
            float2 a0 = s * cA.sample(lmLin, pa).rg, b0s = s * cB.sample(lmLin, pb).rg;
            float2 x1 = prim ? a1 : a0, y1 = prim ? bb1 : b0s;
            float swk = wc4.x + wc4.y + wc4.z + wc4.w + wuk;
            float2 ok = swk > 1e-3f ? (wc4.x * a0 + wc4.y * b0s + wc4.z * x1 + wc4.w * y1 + wuk * u) / swk : u;
            if (withEdge && !(all(min(pa, pb) >= 4.0f) && all(max(pa, pb) <= csz - 4.0f))) {
                uint kd;
                float2 o8 = lmEdgeTap(a0, b0s, u, aPc, pa, pb, csz, 0.0f, e.z, t, 4.0f, kd);
                if (kd == 2u) ok = o8;
            }
            o += kk * ok;
        }
        cO.write(float4(lmOut(o.x), lmOut(o.y), 0.0f, 0.0f), id);
    }

    // The frame pass: every guide px, no edge tap.
    kernel void lmWarpSoft(texture2d<float, access::sample> yA [[texture(0)]], texture2d<float, access::sample> yB [[texture(1)]],
                           texture2d<float, access::sample> cA [[texture(2)]], texture2d<float, access::sample> cB [[texture(3)]],
                           texture2d<float, access::write> yO [[texture(4)]], texture2d<float, access::write> cO [[texture(5)]],
                           texture2d<float, access::read> t1 [[texture(7)]],
                           texture2d<float, access::sample> m4 [[texture(8)]], texture2d<float, access::sample> ex [[texture(9)]],
                           constant float4 &ru [[buffer(1)]],
                           texture2d<half, access::read> mv [[texture(12)]], constant uint4 &vf [[buffer(3)]], constant float4 &vp [[buffer(4)]],
                           texture2d<float, access::read> E0 [[texture(15)]], texture2d<float, access::read> E1 [[texture(16)]], texture2d<float, access::read> E2 [[texture(17)]],
                           constant LMParams &p [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= cO.get_width() || id.y >= cO.get_height()) return;
        lmSoftBody(LM_SOFT_PASS, id, false);
    }
    // The edge cells (list 2 of lmClass) again with the edge tap: one indirect dispatch, 32 threads = 2 cells of 4 x 4
    // guide px each.
    kernel void lmWarpSoftEdge(texture2d<float, access::sample> yA [[texture(0)]], texture2d<float, access::sample> yB [[texture(1)]],
                               texture2d<float, access::sample> cA [[texture(2)]], texture2d<float, access::sample> cB [[texture(3)]],
                               texture2d<float, access::write> yO [[texture(4)]], texture2d<float, access::write> cO [[texture(5)]],
                               texture2d<float, access::read> t1 [[texture(7)]],
                               texture2d<float, access::sample> m4 [[texture(8)]], texture2d<float, access::sample> ex [[texture(9)]],
                               constant float4 &ru [[buffer(1)]],
                               texture2d<half, access::read> mv [[texture(12)]], constant uint4 &vf [[buffer(3)]], constant float4 &vp [[buffer(4)]],
                               texture2d<float, access::read> E0 [[texture(15)]], texture2d<float, access::read> E1 [[texture(16)]], texture2d<float, access::read> E2 [[texture(17)]],
                               constant LMParams &p [[buffer(0)]], device const uint *list [[buffer(5)]], device const uint *cnt [[buffer(6)]],
                               uint tg [[threadgroup_position_in_grid]], uint li [[thread_index_in_threadgroup]]) {
        uint n = tg * 2 + li / 16;
        if (n >= cnt[2]) return;
        uint c = list[n], q = li % 16;
        uint2 id = uint2(c & 0xffffu, c >> 16) * 4 + uint2(q % 4, q / 4);
        if (id.x >= cO.get_width() || id.y >= cO.get_height()) return;
        lmSoftBody(LM_SOFT_PASS, id, true);
    }
    // The entries and shares of every guide px into E0..E2 (rgba32Float: xyz, share). Cells of list 0 (`cls` bit 2)
    // take one entry (the merge's running mean, exact); the others are merged and left unscored (the scores depend on
    // the phase: the warp applies them). E0.w < 0 marks a px with more than one entry (E1 / E2 written).
    kernel void lmEntries(texture2d<half, access::read> mv [[texture(12)]], constant float4 &ru [[buffer(1)]], constant LMParams &p [[buffer(0)]],
                          texture2d<float, access::write> E0 [[texture(15)]], texture2d<float, access::write> E1 [[texture(16)]],
                          texture2d<float, access::write> E2 [[texture(17)]], device const uchar *cls [[buffer(7)]], uint2 id [[thread_position_in_grid]]) {
        float2 csz = float2(E0.get_width(), E0.get_height());
        if (id.x >= E0.get_width() || id.y >= E0.get_height()) return;
        float4 e0, e1, e2; float k0, k1, k2;
        uint ck = cls[min(id.y / 4, p.CH - 1) * p.CW + min(id.x / 4, p.CW - 1)];
        bool one = (ck & 4u) != 0;
        if (one) lmSoftEntries(mv, ru, p, csz, id, 0, e0, e1, e2, k0, k1, k2);
        else lmSoftEntries(mv, ru, p, csz, id, 20, e0, e1, e2, k0, k1, k2);
        bool multi = k1 > 0.0f;
        E0.write(float4(e0.xyz, multi ? -k0 : k0), id);
        if (multi) { E1.write(float4(e1.xyz, k1), id); E2.write(float4(e2.xyz, k2), id); }
    }

    // One thread per guide cell: its 3 x 3 entries (the cells every guide px of it blends) -> list 0 when they all
    // merge (same side, per-axis spread under max(2, 0.3 |e|min), so every running mean stays within the merge
    // distance of each entry) or spread under cp.y (the gate, approximate), and every warped position of the cell
    // stays inside the edge margins (8 luma px, 4 chroma px) for any convex mix of them; list 1 inside the margins;
    // list 2 otherwise. cp = (t, gate threshold, luma w, luma h); cu.z = list capacity.
    kernel void lmClass(texture2d<half, access::read> mv [[texture(0)]], device atomic_uint *cnt [[buffer(0)]],
                        device uint *lists [[buffer(1)]], constant float4 &cp [[buffer(2)]], constant uint4 &cu [[buffer(3)]],
                        device uchar *cls [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
        if (id.x >= cu.x || id.y >= cu.y) return;
        int2 hi = int2(cu.x - 1, cu.y - 1);
        float2 lo = 1e9f, hv = -1e9f; float ml = 1e9f, w0 = 0.0f; bool same = true;
        for (int k = 0; k < 9; k++) {
            float4 e = float4(mv.read(uint2(clamp(int2(id) - 1 + int2(k % 3, k / 3), int2(0), hi))));
            if (k == 0) w0 = e.w; else same = same && e.w == w0;
            lo = min(lo, e.xy); hv = max(hv, e.xy); ml = min(ml, length(e.xy));
        }
        float2 sp = hv - lo;
        bool one = same && (all(sp < max(2.0f, 0.3f * ml)) || (cp.y > 0.0f && all(sp < cp.y)));
        float t = cp.x;
        float2 ysz = cp.zw, csz = cp.zw * 0.5f;
        float2 f0 = float2(id) * 8.0f + 0.5f, f1 = f0 + 7.0f;          // luma px centres of the cell
        float2 aL = f0 + 2.0f * t * lo, aH = f1 + 2.0f * t * hv, bL = f0 - 2.0f * (1.0f - t) * hv, bH = f1 - 2.0f * (1.0f - t) * lo;
        float2 g0 = float2(id) * 4.0f + 0.5f, g1 = g0 + 3.0f;          // chroma px
        float2 cL = g0 + t * lo, cH = g1 + t * hv, dL = g0 - (1.0f - t) * hv, dH = g1 - (1.0f - t) * lo;
        // (half a px of slack: merged means round, and a position exactly on the margin must still go to list 2)
        bool in = all(min(aL, bL) >= 8.5f) && all(max(aH, bH) <= ysz - 8.5f) && all(min(cL, dL) >= 4.5f) && all(max(cH, dH) <= csz - 4.5f);
        uint kind = one && in ? 0u : in ? 1u : 2u;
        cls[id.y * cu.x + id.x] = uchar(kind | (one ? 4u : 0u));
        uint i = atomic_fetch_add_explicit(&cnt[kind], 1u, memory_order_relaxed);
        lists[kind * cu.z + i] = id.x | (id.y << 16);
    }
    // Counts -> indirect threadgroup counts (2 cells per group) and the kernels' counts; counters back to 0.
    kernel void lmArgs(device atomic_uint *cnt [[buffer(0)]], device uint *args [[buffer(1)]], device uint *nOut [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
        if (i >= 3) return;
        uint n = atomic_load_explicit(&cnt[i], memory_order_relaxed);
        args[i * 3] = (n + 1) / 2; args[i * 3 + 1] = 1; args[i * 3 + 2] = 1;
        nOut[i] = n;
        atomic_store_explicit(&cnt[i], 0u, memory_order_relaxed);
    }
    """
}
