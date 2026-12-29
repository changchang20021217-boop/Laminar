// SPDX-License-Identifier: MPL-2.0
#include "laminar/laminar_engine.h"
#include "laminar_shaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <wrl/client.h>

namespace laminar {

namespace {

using Microsoft::WRL::ComPtr;

constexpr uint32_t kMaxLevels        = 6;
constexpr uint32_t kMaxColorSlots    = 3; // Up to 3 (curr, prev, prev2) per level as needed
constexpr uint32_t kCensusRingSize   = 2; // curr, prev (t-1)
constexpr uint32_t kQueryRingSize    = 6;
constexpr uint32_t kMaxTimedPasses   = 96;
constexpr uint32_t kScdAccumElements = 1024;

inline uint32_t DivUp(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

inline uint32_t BytesPerPixel(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_R8_UNORM:           return 1;
        case DXGI_FORMAT_R8G8_UNORM:         return 2;
        case DXGI_FORMAT_R16_FLOAT:          return 2;
        case DXGI_FORMAT_R8G8B8A8_UNORM:     return 4;
        case DXGI_FORMAT_R10G10B10A2_UNORM:  return 4;
        case DXGI_FORMAT_R32_UINT:           return 4;
        case DXGI_FORMAT_R16G16_FLOAT:       return 4;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return 8;
        default:                             return 4;
    }
}

struct Tex2D {
    ComPtr<ID3D11Texture2D>           tex;
    ComPtr<ID3D11ShaderResourceView>  srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    uint32_t                          width  = 0;
    uint32_t                          height = 0;
    DXGI_FORMAT                       format = DXGI_FORMAT_UNKNOWN;

    uint64_t ByteSize() const {
        return static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * BytesPerPixel(format);
    }

    bool Create(ID3D11Device* device, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                uint32_t miscFlags, uint64_t& vramAccum, std::string& outError) {
        width  = w;
        height = h;
        format = fmt;

        D3D11_TEXTURE2D_DESC td{};
        td.Width              = w;
        td.Height             = h;
        td.MipLevels          = 1;
        td.ArraySize          = 1;
        td.Format             = fmt;
        td.SampleDesc.Count   = 1;
        td.Usage              = D3D11_USAGE_DEFAULT;
        td.BindFlags          = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        td.MiscFlags          = miscFlags;

        HRESULT hr = device->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            outError = "CreateTexture2D failed";
            return false;
        }
        hr = device->CreateShaderResourceView(tex.Get(), nullptr, srv.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            outError = "CreateShaderResourceView failed";
            return false;
        }
        hr = device->CreateUnorderedAccessView(tex.Get(), nullptr, uav.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            outError = "CreateUnorderedAccessView failed";
            return false;
        }

        vramAccum += ByteSize();
        return true;
    }

    void Reset() {
        uav.Reset();
        srv.Reset();
        tex.Reset();
        width  = 0;
        height = 0;
        format = DXGI_FORMAT_UNKNOWN;
    }
};

// Constant buffer structs matching HLSL cbuffer layouts (16-byte aligned).
struct alignas(16) CBPrep {
    uint32_t dstDims[2];
    uint32_t srcDims[2];
    float    invSrcTexDims[2];
    uint32_t transfer;
    float    sdrWhiteNits;
    uint32_t frameIndex;
    uint32_t forceReset;
    uint32_t hasPrev2;
    uint32_t writeCensus;
    float    aaOffset;
};

struct alignas(16) CBDis {
    uint32_t dims[2];
    float    invDims[2];
    uint32_t parentDims[2];
    float    parentScale[2];
    uint32_t numIters;
    uint32_t sameLevelInit;
    uint32_t useTemporal;
    uint32_t enableThinSeed;
    uint32_t hasForward;
    uint32_t levelIndex;
    float    zeroBias;
    uint32_t hasPrev2;
};

struct alignas(16) CBCpm {
    uint32_t dims[2];
    float    invDims[2];
    uint32_t parentDims[2];
    float    parentScale[2];
    uint32_t jfaStep;
    uint32_t passFlags;
    uint32_t hasForward;
    float    zeroBias;
};

struct alignas(16) CBLk {
    uint32_t dims[2];
    float    invDims[2];
    uint32_t srcFlowDims[2];
    float    srcToDstScale[2];
    uint32_t numIters;
    uint32_t upsampleInput;
    uint32_t hasPrev2;
    float    zeroBias;
};

struct alignas(16) CBFlatProp {
    uint32_t dims[2];
    float    invDims[2];
    uint32_t fwdDims[2];
    float    toFwdScale[2];
    uint32_t numLdsIters;
    uint32_t passFlags;
    uint32_t hasForward;
    uint32_t hasPrev2;
};

struct alignas(16) CBUpsample {
    uint32_t fullDims[2];
    float    invFullDims[2];
    uint32_t coarseDims[2];
    float    coarseToFullScale[2];
    uint32_t auxDims[2];
    float    invAuxDims[2];
    uint32_t hasPrev2;
    uint32_t hasUiHistory;
    float    zeroBias;
    uint32_t synthFwdFromBwd;
};

struct alignas(16) CBKalmanDis {
    uint32_t fullSize[2];
    uint32_t levelSize[2];
    uint32_t prevLevelSize[2];
    uint32_t gridSize[2];

    uint32_t level;
    uint32_t patchSize;
    uint32_t patchStride;
    uint32_t firstFrame;

    uint32_t parity;
    int32_t  wtaRadius;
    float    invLevelScale;
    float    obsR;

    float    qProcess;
    float    qPriorMin;
    float    qPriorMax;
    float    maxStep;

    float    globalHuber;
    float    globalRObs;
    float    globalQLin;
    float    globalQTrans;

    uint32_t transfer;
    float    sdrWhiteNits;
    uint32_t flags;
    uint32_t pad0;
};

struct KalmanAffineStateCpu {
    float thetaU[4];
    float thetaV[4];
    float cov0[4];
    float cov1[4];
};

struct QuerySlot {
    ComPtr<ID3D11Query>                                  disjoint;
    std::array<ComPtr<ID3D11Query>, kMaxTimedPasses + 1> stamps;
    std::vector<std::string>                             passNames;
    bool                                                 inFlight = false;
};

} // namespace

struct Engine::Impl {
    ComPtr<ID3D11Device>        device;
    ComPtr<ID3D11DeviceContext> ctx;
    Config                      cfg{};
    ShaderSet                   shaders;
    std::string                 lastError;
    bool                        initialized = false;

    uint32_t                         numLevels = 0;
    uint32_t                         scdLevel  = 0;
    std::array<uint32_t, kMaxLevels> levelW{};
    std::array<uint32_t, kMaxLevels> levelH{};
    std::array<uint32_t, kMaxLevels> colorSlotCount{}; // 1 = L1 scratch on Fast/Bal; 2 or 3 ring otherwise
    bool                             hasCensusL1 = false;

    // Feature pyramid ring buffers (trimmed per preset/backend for <80 MB 1440p Balanced VRAM!).
    std::array<std::array<Tex2D, kMaxLevels>, kMaxColorSlots>  featColor;
    std::array<std::array<Tex2D, kMaxLevels>, kCensusRingSize> featCensus;

    // Ping-pong compact L0 history (.r = uiPersist, .g = prevY -> next frame's prev2Y).
    // Written directly by Stage6_UpsamplePack, eliminating Stage1_SnapshotHistL0 & outAuxPacket!
    std::array<Tex2D, 2> histL0;

    // Solver intermediate buffers (L2..L_top, plus L1 only for Quality preset).
    // Backward runs AFTER forward, eliminating redundant flowBwdL2 & costBwdL2 allocations!
    std::array<Tex2D, kMaxLevels> flowPing;
    std::array<Tex2D, kMaxLevels> flowPong;
    std::array<Tex2D, kMaxLevels> costPing;
    std::array<Tex2D, kMaxLevels> costPong;
    std::array<Tex2D, kMaxLevels> temporalFlow;

    // L2 forward flow & aux, plus Quality-only L1 aux, plus compact R8_UNORM flat propagation weights.
    Tex2D                flowFwdL2;
    Tex2D                auxL2;
    Tex2D                auxL1; // Allocated ONLY when preset == Quality
    std::array<Tex2D, 2> propWeightL2;
    std::array<Tex2D, 2> propWeightL1; // Allocated ONLY when preset == Quality

    // Final public output packet (v0.3.1: dense FlowBackward + FlowForward + FrameMeta; no external AuxMask).
    Tex2D outFlowBackward;
    Tex2D outFlowForwardFull;

    // GPU-Optimized Kalman-DIS++ + WTA resources (allocated only when backend == Backend::KalmanDis).
    uint32_t                                                  kdisNumLevels = 0;
    uint32_t                                                  kdisPatchSize = 12;
    uint32_t                                                  kdisPatchStride = 6;
    std::array<uint32_t, kMaxLevels>                          kdisLevelW{};
    std::array<uint32_t, kMaxLevels>                          kdisLevelH{};
    std::array<uint32_t, kMaxLevels>                          kdisGridW{};
    std::array<uint32_t, kMaxLevels>                          kdisGridH{};
    std::array<std::array<Tex2D, kMaxLevels>, 2>              koptLumaGrad;
    std::array<ComPtr<ID3D11Buffer>, kMaxLevels>              koptPatchBuf;
    std::array<ComPtr<ID3D11ShaderResourceView>, kMaxLevels>  koptPatchSrv;
    std::array<ComPtr<ID3D11UnorderedAccessView>, kMaxLevels> koptPatchUav;
    std::array<Tex2D, kMaxLevels>                             kdisDenseFlow;  // L1..L5 RGBA16F
    Tex2D                                                     kdisDenseFlow0; // L0 RG16F (8.3 MB)
    Tex2D                                                     kdisDenseInfo0; // L0 R16F  (4.1 MB)
    std::array<Tex2D, 2>                                      koptUiPersist;  // Ping-pong L0 R8_UNORM static HUD mask (4.1 MB)
    ComPtr<ID3D11Buffer>                                      kdisAffineBuf;
    ComPtr<ID3D11ShaderResourceView>                          kdisAffineSrv;
    ComPtr<ID3D11UnorderedAccessView>                         kdisAffineUav;

    // Metadata & SCD buffers (frameMetaBuf has 3 elements: [0]=curr, [1]=prev, [2]=dupInfo).
    ComPtr<ID3D11Buffer>              scdAccumBuf;
    ComPtr<ID3D11ShaderResourceView>  scdAccumSrv;
    ComPtr<ID3D11UnorderedAccessView> scdAccumUav;

    ComPtr<ID3D11Buffer>              frameMetaBuf;
    ComPtr<ID3D11ShaderResourceView>  frameMetaSrv;
    ComPtr<ID3D11UnorderedAccessView> frameMetaUav;
    ComPtr<ID3D11Buffer>              frameMetaStaging;

    // Dynamic constant buffer & sampler.
    ComPtr<ID3D11Buffer>       cbuffer;
    ComPtr<ID3D11SamplerState> linearClamp;

    // Temporal state counters.
    uint64_t frameIndex      = 0;
    bool     hasPrev         = false;
    bool     hasPrev2        = false;
    bool     hasTemporalFlow = false;
    uint64_t vramBytes       = 0;

    // Timestamp query ring for profiling.
    std::array<QuerySlot, kQueryRingSize> queryRing;
    uint32_t                              queryWriteIdx = 0;
    uint32_t                              queryReadIdx  = 0;
    uint32_t                              queryActive   = 0;
    QuerySlot*                            curQuerySlot  = nullptr;
    std::deque<FrameTiming>               completedTimings;

    uint32_t CurColorSlot(uint32_t L) const {
        return static_cast<uint32_t>(frameIndex % colorSlotCount[L]);
    }
    uint32_t PrevColorSlot(uint32_t L) const {
        return static_cast<uint32_t>((frameIndex + colorSlotCount[L] - 1u) % colorSlotCount[L]);
    }
    uint32_t Prev2ColorSlot(uint32_t L) const {
        return static_cast<uint32_t>((frameIndex + 2u * colorSlotCount[L] - 2u) % colorSlotCount[L]);
    }

    void UnbindComputeResources() {
        ID3D11UnorderedAccessView* nullUavs[8] = {};
        ID3D11ShaderResourceView*  nullSrvs[12] = {};
        ctx->CSSetUnorderedAccessViews(0, 8, nullUavs, nullptr);
        ctx->CSSetShaderResources(0, 12, nullSrvs);
    }

    template <typename T>
    void UpdateCB(const T& data) {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(ctx->Map(cbuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            std::memcpy(mapped.pData, &data, sizeof(T));
            ctx->Unmap(cbuffer.Get(), 0);
        }
        ID3D11Buffer* cb = cbuffer.Get();
        ctx->CSSetConstantBuffers(0, 1, &cb);
    }

    void StampPass(const char* passName) {
        if (!curQuerySlot) {
            return;
        }
        if (curQuerySlot->passNames.size() < kMaxTimedPasses) {
            curQuerySlot->passNames.emplace_back(passName);
            ctx->End(curQuerySlot->stamps[curQuerySlot->passNames.size()].Get());
        }
    }

    bool TryResolveOldestQuery(bool waitForCompletion) {
        if (queryActive == 0) {
            return false;
        }
        QuerySlot& slot = queryRing[queryReadIdx];
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
        HRESULT hr = S_FALSE;
        for (;;) {
            hr = ctx->GetData(slot.disjoint.Get(), &disj, sizeof(disj), 0);
            if (hr == S_OK) {
                break;
            }
            if (!waitForCompletion || hr != S_FALSE) {
                return false;
            }
            Sleep(0);
        }

        const size_t nPasses = slot.passNames.size();
        std::vector<uint64_t> ts(nPasses + 1, 0);
        for (size_t i = 0; i <= nPasses; ++i) {
            while (ctx->GetData(slot.stamps[i].Get(), &ts[i], sizeof(uint64_t), 0) == S_FALSE) {
                Sleep(0);
            }
        }

        FrameTiming ft{};
        if (!disj.Disjoint && disj.Frequency > 0 && nPasses > 0) {
            const double invFreqMs = 1000.0 / static_cast<double>(disj.Frequency);
            ft.totalMs = static_cast<double>(ts[nPasses] - ts[0]) * invFreqMs;
            ft.passes.reserve(nPasses);
            for (size_t i = 0; i < nPasses; ++i) {
                PassTiming pt;
                pt.name = slot.passNames[i];
                pt.ms   = static_cast<double>(ts[i + 1] - ts[i]) * invFreqMs;
                ft.passes.push_back(std::move(pt));
            }
        }
        completedTimings.push_back(std::move(ft));

        slot.passNames.clear();
        slot.inFlight = false;
        queryReadIdx  = (queryReadIdx + 1u) % kQueryRingSize;
        queryActive--;
        return true;
    }

    void BeginFrameTiming() {
        curQuerySlot = nullptr;
        if (!cfg.enableProfiling) {
            return;
        }
        while (queryActive > 0 && TryResolveOldestQuery(false)) {}
        if (queryActive == kQueryRingSize) {
            TryResolveOldestQuery(true);
        }
        QuerySlot& slot = queryRing[queryWriteIdx];
        slot.passNames.clear();
        slot.inFlight = true;
        ctx->Begin(slot.disjoint.Get());
        ctx->End(slot.stamps[0].Get());
        curQuerySlot = &slot;
    }

    void EndFrameTiming() {
        if (!curQuerySlot) {
            return;
        }
        ctx->End(curQuerySlot->disjoint.Get());
        queryWriteIdx = (queryWriteIdx + 1u) % kQueryRingSize;
        queryActive++;
        curQuerySlot = nullptr;
    }

    void DispatchCS(ID3D11ComputeShader* cs,
                    uint32_t tgX, uint32_t tgY,
                    const std::initializer_list<ID3D11ShaderResourceView*>& srvs,
                    const std::initializer_list<ID3D11UnorderedAccessView*>& uavs,
                    const char* passName) {
        UnbindComputeResources();
        ID3D11SamplerState* samp = linearClamp.Get();
        ctx->CSSetSamplers(0, 1, &samp);
        ctx->CSSetShader(cs, nullptr, 0);

        if (srvs.size() > 0) {
            std::array<ID3D11ShaderResourceView*, 12> s{};
            uint32_t i = 0;
            for (auto* v : srvs) {
                if (i < 12) s[i++] = v;
            }
            ctx->CSSetShaderResources(0, i, s.data());
        }
        if (uavs.size() > 0) {
            std::array<ID3D11UnorderedAccessView*, 8> u{};
            uint32_t i = 0;
            for (auto* v : uavs) {
                if (i < 8) u[i++] = v;
            }
            ctx->CSSetUnorderedAccessViews(0, i, u.data(), nullptr);
        }

        ctx->Dispatch(tgX, tgY, 1);
        StampPass(passName);
        UnbindComputeResources();
    }

    // ------------------------------------------------------------------------
    // Shared Coarse (topL & L3) Edge-Stopping + Photometrically-Verified 1D-Stripe
    // Propagation. Reuses propWeightL2[0..1] strictly within [0..w-1, 0..h-1]
    // (0 extra VRAM!), carrying 2D-corner velocities across flat & 1D periodic
    // regions before descending the pyramid! Even dispatch count finishes in flowA.
    // ------------------------------------------------------------------------
    void RunFlatPropagationCoarse(uint32_t level, bool backward, Tex2D& flowA, Tex2D& flowB, uint32_t numDispatches) {
        if (numLevels <= level || numDispatches < 2u) {
            return;
        }
        const uint32_t w     = levelW[level];
        const uint32_t h     = levelH[level];
        const uint32_t tmplC = backward ? CurColorSlot(level)  : PrevColorSlot(level);
        const uint32_t targC = backward ? PrevColorSlot(level) : CurColorSlot(level);
        const char* passName = (level >= 4u)
            ? (backward ? "Stage2B_FlatProp_Top_Bwd" : "Stage2B_FlatProp_Top_Fwd")
            : (backward ? "Stage3B_FlatProp_L3_Bwd"  : "Stage3B_FlatProp_L3_Fwd");

        auto dispatchTileCoarse = [&](uint32_t ldsIters, uint32_t flags,
                                      Tex2D& srcF, Tex2D* srcW, Tex2D& dstF, Tex2D& dstW) {
            CBFlatProp cb{};
            cb.dims[0]     = w;
            cb.dims[1]     = h;
            cb.invDims[0]  = 1.0f / float(w);
            cb.invDims[1]  = 1.0f / float(h);
            cb.numLdsIters = ldsIters;
            cb.passFlags   = flags;
            UpdateCB(cb);

            DispatchCS(shaders.flatPropTile.Get(), DivUp(w, 16u), DivUp(h, 16u),
                       {srcF.srv.Get(),
                        srcW ? srcW->srv.Get() : nullptr,
                        nullptr,
                        featColor[tmplC][level].srv.Get(),
                        featColor[targC][level].srv.Get(),
                        frameMetaSrv.Get()},
                       {dstF.uav.Get(), dstW.uav.Get()},
                       passName);
        };

        // bit0=initWeights, bit1=inlineCoarseAux; bit2=enable1DStripeMode on topL (L>=4) only so
        // 2D-corner waves cross 512px+ periodic structures while L3/L2/L1 stay strictly edge-stopping on HUD/cel borders!
        const uint32_t sFlag = (level >= 4u) ? 4u : 0u;
        dispatchTileCoarse(8u, 3u | sFlag, flowA, nullptr,           flowB, propWeightL2[0]);
        dispatchTileCoarse(8u, sFlag,      flowB, &propWeightL2[0],  flowA, propWeightL2[1]);
        if (numDispatches >= 4u) {
            dispatchTileCoarse(8u, sFlag,  flowA, &propWeightL2[1], flowB, propWeightL2[0]);
            dispatchTileCoarse(8u, sFlag,  flowB, &propWeightL2[0], flowA, propWeightL2[1]);
        }
    }

    // ------------------------------------------------------------------------
    // Shared v0.2/v0.3 Stage 4B/5B: Full-Occupancy 18x18 LDS 1-Pixel-Step Geodesic
    // Wavefront Flat Propagation (~0.04 ms @ 1080p L2!). Even number of
    // dispatches starts in flowA and finishes back in flowA!
    // ------------------------------------------------------------------------
    void RunFlatPropagation(uint32_t level, Tex2D& flowA, Tex2D& flowB, Tex2D& auxTex) {
        auto& wBufs = (level == 1u) ? propWeightL1 : propWeightL2;
        const uint32_t w = levelW[level];
        const uint32_t h = levelH[level];
        const uint32_t curC  = CurColorSlot(level);
        const uint32_t prevC = PrevColorSlot(level);

        const char* passName = (level == 1u) ? "Stage5B_FlatProp_L1" : "Stage4B_FlatProp_L2";

        auto dispatchTile = [&](uint32_t ldsIters, uint32_t flags,
                                Tex2D& srcF, Tex2D* srcW, Tex2D& dstF, Tex2D& dstW) {
            CBFlatProp cb{};
            cb.dims[0]     = w;
            cb.dims[1]     = h;
            cb.invDims[0]  = 1.0f / float(w);
            cb.invDims[1]  = 1.0f / float(h);
            cb.numLdsIters = ldsIters;
            cb.passFlags   = flags;
            UpdateCB(cb);

            DispatchCS(shaders.flatPropTile.Get(), DivUp(w, 16u), DivUp(h, 16u),
                       {srcF.srv.Get(),
                        srcW ? srcW->srv.Get() : nullptr,
                        auxTex.srv.Get(),
                        featColor[curC][level].srv.Get(),
                        featColor[prevC][level].srv.Get(),
                        frameMetaSrv.Get()},
                       {dstF.uav.Get(), dstW.uav.Get()},
                       passName);
        };

        // 4 dispatches x 8 LDS 1px steps = 32 L2 px (128 full-res px) exact 1px-step reach (~0.045 ms @ 1080p)!
        // For L1 (Quality), L2 already propagated flat regions, so 2 dispatches (16 L1 px) suffice!
        if (level == 1u) {
            dispatchTile(8u, 1u, flowA, nullptr,   flowB, wBufs[0]);
            dispatchTile(8u, 0u, flowB, &wBufs[0], flowA, wBufs[1]);
        } else {
            dispatchTile(8u, 1u, flowA, nullptr,   flowB, wBufs[0]);
            dispatchTile(8u, 0u, flowB, &wBufs[0], flowA, wBufs[1]);
            dispatchTile(8u, 0u, flowA, &wBufs[1], flowB, wBufs[0]);
            dispatchTile(8u, 0u, flowB, &wBufs[0], flowA, wBufs[1]);
        }
    }

    // ------------------------------------------------------------------------
    // Shared v0.2 Stage 5B (Quality Only): L1 AuxMask Synchronization
    // ------------------------------------------------------------------------
    void RunRefineAuxL1(Tex2D& flowL1, bool hasForward) {
        const uint32_t w = levelW[1];
        const uint32_t h = levelH[1];
        const uint32_t curC1   = CurColorSlot(1u);
        const uint32_t prevC1  = PrevColorSlot(1u);
        const uint32_t prev2C1 = Prev2ColorSlot(1u);

        CBFlatProp cb{};
        cb.dims[0]       = w;
        cb.dims[1]       = h;
        cb.invDims[0]    = 1.0f / float(w);
        cb.invDims[1]    = 1.0f / float(h);
        cb.fwdDims[0]    = levelW[2];
        cb.fwdDims[1]    = levelH[2];
        cb.toFwdScale[0] = float(levelW[2]) / float(w);
        cb.toFwdScale[1] = float(levelH[2]) / float(h);
        cb.hasForward    = hasForward ? 1u : 0u;
        cb.hasPrev2      = hasPrev2 ? 1u : 0u;
        UpdateCB(cb);

        DispatchCS(shaders.refineAuxL1.Get(), DivUp(w, 16u), DivUp(h, 16u),
                   {flowL1.srv.Get(),
                    flowFwdL2.srv.Get(),
                    auxL2.srv.Get(),
                    featColor[curC1][1].srv.Get(),
                    featColor[prevC1][1].srv.Get(),
                    featColor[prev2C1][1].srv.Get(),
                    frameMetaSrv.Get()},
                   {auxL1.uav.Get()},
                   "Stage5B_RefineAux_L1");
    }

    // ------------------------------------------------------------------------
    // Variant A: Laminar-DIS++ solver dispatch (Forward first, Backward second!)
    // ------------------------------------------------------------------------
    uint32_t RunDisSolver(uint32_t curCen, uint32_t prevCen,
                          ID3D11ShaderResourceView*& outFinestFlowSrv,
                          ID3D11ShaderResourceView*& outFinestAuxSrv,
                          uint32_t& outFinestLevel) {
        const uint32_t topL      = numLevels - 1u;
        const uint32_t baseIters = (cfg.preset == Preset::Fast) ? 2u : (cfg.preset == Preset::Balanced ? 3u : 4u);
        const bool     runFwd    = (cfg.preset != Preset::Fast);
        const bool     refineL1  = (cfg.preset == Preset::Quality);
        const float    zeroBias  = 0.0007f;

        auto runDirection = [&](bool backward) {
            const uint32_t tmplCen = backward ? curCen  : prevCen;
            const uint32_t targCen = backward ? prevCen : curCen;

            const uint32_t topTmplC  = backward ? CurColorSlot(topL)  : PrevColorSlot(topL);
            const uint32_t topTargC  = backward ? PrevColorSlot(topL) : CurColorSlot(topL);
            const uint32_t topPrev2C = Prev2ColorSlot(topL);

            // Coarse seed on top level (pass exact fullToCoarseScale in parentScale for competing prevGlobalMv).
            {
                CBDis cb{};
                cb.dims[0] = levelW[topL];
                cb.dims[1] = levelH[topL];
                cb.invDims[0] = 1.0f / float(levelW[topL]);
                cb.invDims[1] = 1.0f / float(levelH[topL]);
                cb.parentDims[0] = levelW[0];
                cb.parentDims[1] = levelH[0];
                float dirSign = backward ? 1.0f : -1.0f;
                cb.parentScale[0] = dirSign * float(levelW[topL]) / float(levelW[0]);
                cb.parentScale[1] = dirSign * float(levelH[topL]) / float(levelH[0]);
                cb.useTemporal = (backward && hasTemporalFlow) ? 1u : 0u;
                cb.levelIndex  = topL;
                cb.zeroBias    = zeroBias;
                UpdateCB(cb);

                DispatchCS(shaders.disCoarseSeed.Get(), DivUp(levelW[topL], 8u), DivUp(levelH[topL], 8u),
                           {featColor[topTmplC][topL].srv.Get(), featCensus[tmplCen][topL].srv.Get(),
                            featColor[topTargC][topL].srv.Get(), featCensus[targCen][topL].srv.Get(),
                            nullptr, temporalFlow[topL].srv.Get(), frameMetaSrv.Get()},
                           {flowPing[topL].uav.Get()},
                           backward ? "DIS_CoarseSeed_Bwd" : "DIS_CoarseSeed_Fwd");
            }

            // Refine top level (sameLevelInit = 1) + lightweight top-level 2D-corner/1D-stripe propagation.
            {
                CBDis cb{};
                cb.dims[0] = levelW[topL];
                cb.dims[1] = levelH[topL];
                cb.invDims[0] = 1.0f / float(levelW[topL]);
                cb.invDims[1] = 1.0f / float(levelH[topL]);
                cb.parentDims[0] = levelW[topL];
                cb.parentDims[1] = levelH[topL];
                cb.parentScale[0] = 1.0f;
                cb.parentScale[1] = 1.0f;
                cb.numIters      = backward ? baseIters : std::max(2u, baseIters - 1u);
                cb.sameLevelInit = 1u;
                cb.useTemporal   = (backward && hasTemporalFlow) ? 1u : 0u;
                cb.levelIndex    = topL;
                cb.zeroBias      = zeroBias;
                cb.hasPrev2      = (backward && hasPrev2) ? 1u : 0u;
                UpdateCB(cb);

                DispatchCS(shaders.disRefine.Get(), DivUp(levelW[topL], 8u), DivUp(levelH[topL], 8u),
                           {featColor[topTmplC][topL].srv.Get(), featCensus[tmplCen][topL].srv.Get(),
                            featColor[topTargC][topL].srv.Get(), featCensus[targCen][topL].srv.Get(),
                            flowPing[topL].srv.Get(), temporalFlow[topL].srv.Get(),
                            frameMetaSrv.Get(), featColor[topPrev2C][topL].srv.Get()},
                           {flowPong[topL].uav.Get()},
                           backward ? "DIS_Refine_Top_Bwd" : "DIS_Refine_Top_Fwd");
                RunFlatPropagationCoarse(topL, backward, flowPong[topL], flowPing[topL], backward ? 4u : 2u);
                if (backward) {
                    ctx->CopyResource(temporalFlow[topL].tex.Get(), flowPong[topL].tex.Get());
                }
            }

            // Descend topL - 1 -> L2.
            for (int L = static_cast<int>(topL) - 1; L >= 2; --L) {
                const uint32_t uL = static_cast<uint32_t>(L);
                const uint32_t pL = uL + 1u;
                const uint32_t tmplC  = backward ? CurColorSlot(uL)  : PrevColorSlot(uL);
                const uint32_t targC  = backward ? PrevColorSlot(uL) : CurColorSlot(uL);
                const uint32_t prev2C = Prev2ColorSlot(uL);

                CBDis cb{};
                cb.dims[0]        = levelW[uL];
                cb.dims[1]        = levelH[uL];
                cb.invDims[0]     = 1.0f / float(levelW[uL]);
                cb.invDims[1]     = 1.0f / float(levelH[uL]);
                cb.parentDims[0]  = levelW[pL];
                cb.parentDims[1]  = levelH[pL];
                cb.parentScale[0] = float(levelW[uL]) / float(levelW[pL]);
                cb.parentScale[1] = float(levelH[uL]) / float(levelH[pL]);
                cb.numIters       = backward ? baseIters : std::max(2u, baseIters - 1u);
                cb.sameLevelInit  = 0u;
                cb.useTemporal    = (backward && hasTemporalFlow) ? 1u : 0u;
                // Keep thinSeed on both Bwd & Fwd at L2 (plus Bwd L3) so FB consistency never disoccludes thin bars!
                cb.enableThinSeed = (uL == 2u || (backward && uL == 3u)) ? 1u : 0u;
                cb.levelIndex     = uL;
                cb.zeroBias       = zeroBias;
                cb.hasPrev2       = (backward && hasPrev2) ? 1u : 0u;
                UpdateCB(cb);

                const char* passLabel = (uL == 2u)
                    ? (backward ? "DIS_Refine_L2_Bwd" : "DIS_Refine_L2_Fwd")
                    : (backward ? "DIS_Refine_Coarse_Bwd" : "DIS_Refine_Coarse_Fwd");

                DispatchCS(shaders.disRefine.Get(), DivUp(levelW[uL], 8u), DivUp(levelH[uL], 8u),
                           {featColor[tmplC][uL].srv.Get(), featCensus[tmplCen][uL].srv.Get(),
                            featColor[targC][uL].srv.Get(), featCensus[targCen][uL].srv.Get(),
                            flowPong[pL].srv.Get(), temporalFlow[uL].srv.Get(),
                            frameMetaSrv.Get(), featColor[prev2C][uL].srv.Get()},
                           {flowPong[uL].uav.Get()},
                           passLabel);
                if (uL == 3u) {
                    RunFlatPropagationCoarse(3u, backward, flowPong[3], flowPing[3], backward ? 4u : 2u);
                }
                if (backward && uL > 2u) {
                    ctx->CopyResource(temporalFlow[uL].tex.Get(), flowPong[uL].tex.Get());
                }
            }
        };

        // 1. Forward FIRST (writes median directly into flowFwdL2, eliminating flowBwdL2!).
        const uint32_t curC2  = CurColorSlot(2u);
        const uint32_t prevC2 = PrevColorSlot(2u);
        if (runFwd) {
            runDirection(false);
            CBDis cb{};
            cb.dims[0]    = levelW[2];
            cb.dims[1]    = levelH[2];
            cb.invDims[0] = 1.0f / float(levelW[2]);
            cb.invDims[1] = 1.0f / float(levelH[2]);
            UpdateCB(cb);
            DispatchCS(shaders.disEdgeMedian.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                       {flowPong[2].srv.Get(), featColor[prevC2][2].srv.Get()},
                       {flowFwdL2.uav.Get()},
                       "DIS_EdgeMedian_Fwd_L2");
        }

        // 2. Backward SECOND -> final raw L2 backward flow is directly in flowPong[2]!
        runDirection(true);

        // 3. L2 Forward-Backward consistency + 4-factor Confidence + background-biased hole fill.
        {
            CBDis cb{};
            cb.dims[0]     = levelW[2];
            cb.dims[1]     = levelH[2];
            cb.invDims[0]  = 1.0f / float(levelW[2]);
            cb.invDims[1]  = 1.0f / float(levelH[2]);
            cb.hasForward  = runFwd ? 1u : 0u;
            cb.levelIndex  = 2u;
            cb.zeroBias    = zeroBias;
            UpdateCB(cb);

            DispatchCS(shaders.disConsistencyFill.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                       {flowPong[2].srv.Get(), flowFwdL2.srv.Get(),
                        featColor[curC2][2].srv.Get(), featCensus[curCen][2].srv.Get(),
                        featColor[prevC2][2].srv.Get(), featCensus[prevCen][2].srv.Get(),
                        frameMetaSrv.Get()},
                       {flowPing[2].uav.Get(), auxL2.uav.Get()},
                       "DIS_ConsistencyFill_L2");
        }

        // 4. v0.2 Edge-Stopping Flat Interior Propagation at L2 (flowPing[2] <-> flowPong[2] -> flowPing[2]).
        RunFlatPropagation(2u, flowPing[2], flowPong[2], auxL2);

        // 5. L2 Edge-aware vector median polish (flowPing[2] -> flowPong[2]).
        {
            CBDis cb{};
            cb.dims[0]    = levelW[2];
            cb.dims[1]    = levelH[2];
            cb.invDims[0] = 1.0f / float(levelW[2]);
            cb.invDims[1] = 1.0f / float(levelH[2]);
            UpdateCB(cb);

            DispatchCS(shaders.disEdgeMedian.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                       {flowPing[2].srv.Get(), featColor[curC2][2].srv.Get()},
                       {flowPong[2].uav.Get()},
                       "DIS_EdgeMedian_L2");
            ctx->CopyResource(temporalFlow[2].tex.Get(), flowPong[2].tex.Get());
        }

        if (refineL1) {
            const uint32_t curC1   = CurColorSlot(1u);
            const uint32_t prevC1  = PrevColorSlot(1u);
            const uint32_t prev2C1 = Prev2ColorSlot(1u);

            CBDis cb{};
            cb.dims[0]        = levelW[1];
            cb.dims[1]        = levelH[1];
            cb.invDims[0]     = 1.0f / float(levelW[1]);
            cb.invDims[1]     = 1.0f / float(levelH[1]);
            cb.parentDims[0]  = levelW[2];
            cb.parentDims[1]  = levelH[2];
            cb.parentScale[0] = float(levelW[1]) / float(levelW[2]);
            cb.parentScale[1] = float(levelH[1]) / float(levelH[2]);
            cb.numIters       = 3u;
            cb.sameLevelInit  = 0u;
            cb.useTemporal    = hasTemporalFlow ? 1u : 0u;
            cb.enableThinSeed = 0u;
            cb.levelIndex     = 1u;
            cb.zeroBias       = zeroBias;
            cb.hasPrev2       = hasPrev2 ? 1u : 0u;
            UpdateCB(cb);

            DispatchCS(shaders.disRefine.Get(), DivUp(levelW[1], 8u), DivUp(levelH[1], 8u),
                       {featColor[curC1][1].srv.Get(), nullptr,
                        featColor[prevC1][1].srv.Get(), nullptr,
                        flowPong[2].srv.Get(), temporalFlow[1].srv.Get(),
                        frameMetaSrv.Get(), featColor[prev2C1][1].srv.Get()},
                       {flowPing[1].uav.Get()},
                       "DIS_Refine_L1");

            DispatchCS(shaders.disEdgeMedian.Get(), DivUp(levelW[1], 16u), DivUp(levelH[1], 16u),
                       {flowPing[1].srv.Get(), featColor[curC1][1].srv.Get()},
                       {flowPong[1].uav.Get()},
                       "DIS_EdgeMedian_L1");

            // v0.2 Quality L1 Aux Synchronization + L1 Flat Propagation!
            RunRefineAuxL1(flowPong[1], runFwd);
            RunFlatPropagation(1u, flowPong[1], flowPing[1], auxL1);
            ctx->CopyResource(temporalFlow[1].tex.Get(), flowPong[1].tex.Get());

            outFinestFlowSrv = flowPong[1].srv.Get();
            outFinestAuxSrv  = auxL1.srv.Get();
            outFinestLevel   = 1u;
        } else {
            outFinestFlowSrv = flowPong[2].srv.Get();
            outFinestAuxSrv  = auxL2.srv.Get();
            outFinestLevel   = 2u;
        }
        return outFinestLevel;
    }

    // ------------------------------------------------------------------------
    // Variant B (CPM) & Variant A+B Fusion (CPM-LK) solver dispatch
    // Runs Forward FIRST, Backward SECOND to eliminate flowBwdL2 & costBwdL2!
    // ------------------------------------------------------------------------
    uint32_t RunCpmBackbone(bool withLkRefine,
                            uint32_t curCen, uint32_t prevCen,
                            ID3D11ShaderResourceView*& outFinestFlowSrv,
                            ID3D11ShaderResourceView*& outFinestAuxSrv,
                            uint32_t& outFinestLevel) {
        const uint32_t topL     = numLevels - 1u;
        const bool     refineL1 = (cfg.preset == Preset::Quality);
        const float    zeroBias = 0.0007f;

        auto runCpmDirection = [&](bool backward, Tex2D*& outL2Flow, Tex2D*& outL2Cost) {
            const uint32_t tmplCen = backward ? curCen  : prevCen;
            const uint32_t targCen = backward ? prevCen : curCen;

            const uint32_t topTmplC = backward ? CurColorSlot(topL)  : PrevColorSlot(topL);
            const uint32_t topTargC = backward ? PrevColorSlot(topL) : CurColorSlot(topL);

            // 1. Coarsest level seed (pass exact fullToCoarseScale in parentScale) + JFA polish + 1D-stripe prop.
            {
                CBCpm cb{};
                cb.dims[0]        = levelW[topL];
                cb.dims[1]        = levelH[topL];
                cb.invDims[0]     = 1.0f / float(levelW[topL]);
                cb.invDims[1]     = 1.0f / float(levelH[topL]);
                cb.parentDims[0]  = levelW[0];
                cb.parentDims[1]  = levelH[0];
                float dirSign = backward ? 1.0f : -1.0f;
                cb.parentScale[0] = dirSign * float(levelW[topL]) / float(levelW[0]);
                cb.parentScale[1] = dirSign * float(levelH[topL]) / float(levelH[0]);
                cb.passFlags      = (backward && hasTemporalFlow) ? 2u : 0u;
                cb.zeroBias       = zeroBias;
                UpdateCB(cb);

                DispatchCS(shaders.cpmCoarseSeed.Get(), DivUp(levelW[topL], 8u), DivUp(levelH[topL], 8u),
                           {featColor[topTmplC][topL].srv.Get(), featCensus[tmplCen][topL].srv.Get(),
                            featColor[topTargC][topL].srv.Get(), featCensus[targCen][topL].srv.Get(),
                            nullptr, temporalFlow[topL].srv.Get(), frameMetaSrv.Get(), nullptr},
                           {flowPing[topL].uav.Get(), costPing[topL].uav.Get()},
                           backward ? "CPM_CoarseSeed_Bwd" : "CPM_CoarseSeed_Fwd");
            }

            {
                CBCpm cb{};
                cb.dims[0]    = levelW[topL];
                cb.dims[1]    = levelH[topL];
                cb.invDims[0] = 1.0f / float(levelW[topL]);
                cb.invDims[1] = 1.0f / float(levelH[topL]);
                cb.jfaStep    = 1u;
                // bit5 (32u): re-eval split-window cost once after CoarseSeed's symmetric 3x3
                cb.passFlags  = (backward ? 16u : 0u) | 32u;
                cb.zeroBias   = zeroBias;
                UpdateCB(cb);

                DispatchCS(shaders.cpmJfaPropagate.Get(), DivUp(levelW[topL], 8u), DivUp(levelH[topL], 8u),
                           {featColor[topTmplC][topL].srv.Get(), featCensus[tmplCen][topL].srv.Get(),
                            featColor[topTargC][topL].srv.Get(), featCensus[targCen][topL].srv.Get(),
                            flowPing[topL].srv.Get(), temporalFlow[topL].srv.Get(),
                            frameMetaSrv.Get(), costPing[topL].srv.Get()},
                           {flowPong[topL].uav.Get(), costPong[topL].uav.Get()},
                           backward ? "CPM_JFA_Top_Bwd" : "CPM_JFA_Top_Fwd");
                RunFlatPropagationCoarse(topL, backward, flowPong[topL], flowPing[topL], backward ? 4u : 2u);
                if (backward) {
                    ctx->CopyResource(temporalFlow[topL].tex.Get(), flowPong[topL].tex.Get());
                }
            }

            Tex2D* parentOutFlow = &flowPong[topL];

            // 2. Intermediate coarse levels topL-1 -> L3.
            for (int L = static_cast<int>(topL) - 1; L >= 3; --L) {
                const uint32_t uL    = static_cast<uint32_t>(L);
                const uint32_t pL    = uL + 1u;
                const uint32_t tmplC = backward ? CurColorSlot(uL)  : PrevColorSlot(uL);
                const uint32_t targC = backward ? PrevColorSlot(uL) : CurColorSlot(uL);

                {
                    CBCpm cb{};
                    cb.dims[0]        = levelW[uL];
                    cb.dims[1]        = levelH[uL];
                    cb.invDims[0]     = 1.0f / float(levelW[uL]);
                    cb.invDims[1]     = 1.0f / float(levelH[uL]);
                    cb.parentDims[0]  = levelW[pL];
                    cb.parentDims[1]  = levelH[pL];
                    cb.parentScale[0] = float(levelW[uL]) / float(levelW[pL]);
                    cb.parentScale[1] = float(levelH[uL]) / float(levelH[pL]);
                    cb.jfaStep        = 0u;
                    // Run thinSeed at L2 (where +/-6 = +/-24px matches thin occluders), not L3 (+/-48px cel aliases!).
                    cb.passFlags      = 1u | ((backward && hasTemporalFlow) ? 2u : 0u);
                    cb.zeroBias       = zeroBias;
                    UpdateCB(cb);

                    DispatchCS(shaders.cpmJfaPropagate.Get(), DivUp(levelW[uL], 8u), DivUp(levelH[uL], 8u),
                               {featColor[tmplC][uL].srv.Get(), featCensus[tmplCen][uL].srv.Get(),
                                featColor[targC][uL].srv.Get(), featCensus[targCen][uL].srv.Get(),
                                parentOutFlow->srv.Get(), temporalFlow[uL].srv.Get(),
                                frameMetaSrv.Get(), nullptr},
                               {flowPing[uL].uav.Get(), costPing[uL].uav.Get()},
                               backward ? "CPM_Init_Coarse_Bwd" : "CPM_Init_Coarse_Fwd");
                }

                const std::array<uint32_t, 3> steps = backward
                    ? std::array<uint32_t, 3>{4u, 2u, 1u}
                    : std::array<uint32_t, 3>{2u, 1u, 0u};

                Tex2D* curF  = &flowPing[uL];
                Tex2D* curC2 = &costPing[uL];
                Tex2D* nxtF  = &flowPong[uL];
                Tex2D* nxtC2 = &costPong[uL];

                for (size_t sIdx = 0; sIdx < steps.size(); ++sIdx) {
                    if (steps[sIdx] == 0u) break;
                    bool isLast = (sIdx + 1 == steps.size()) || (steps[sIdx + 1] == 0u);
                    CBCpm cb{};
                    cb.dims[0]    = levelW[uL];
                    cb.dims[1]    = levelH[uL];
                    cb.invDims[0] = 1.0f / float(levelW[uL]);
                    cb.invDims[1] = 1.0f / float(levelH[uL]);
                    cb.jfaStep    = steps[sIdx];
                    cb.passFlags  = ((sIdx & 1u) ? 8u : 0u) | ((backward && isLast) ? 16u : 0u);
                    cb.zeroBias   = zeroBias;
                    UpdateCB(cb);

                    DispatchCS(shaders.cpmJfaPropagate.Get(), DivUp(levelW[uL], 8u), DivUp(levelH[uL], 8u),
                               {featColor[tmplC][uL].srv.Get(), featCensus[tmplCen][uL].srv.Get(),
                                featColor[targC][uL].srv.Get(), featCensus[targCen][uL].srv.Get(),
                                curF->srv.Get(), temporalFlow[uL].srv.Get(),
                                frameMetaSrv.Get(), curC2->srv.Get()},
                               {nxtF->uav.Get(), nxtC2->uav.Get()},
                               backward ? "CPM_JFA_Coarse_Bwd" : "CPM_JFA_Coarse_Fwd");
                    std::swap(curF, nxtF);
                    std::swap(curC2, nxtC2);
                }

                if (uL == 3u) {
                    RunFlatPropagationCoarse(3u, backward, *curF, *nxtF, backward ? 4u : 2u);
                }

                parentOutFlow = curF;
                if (backward) {
                    ctx->CopyResource(temporalFlow[uL].tex.Get(), parentOutFlow->tex.Get());
                }
            }

            // 3. L2 (1/4x): Primary Split-Window PatchMatch / Jump-Flood stage.
            const uint32_t tmplC2 = backward ? CurColorSlot(2u)  : PrevColorSlot(2u);
            const uint32_t targC2 = backward ? PrevColorSlot(2u) : CurColorSlot(2u);
            {
                CBCpm cb{};
                cb.dims[0]        = levelW[2];
                cb.dims[1]        = levelH[2];
                cb.invDims[0]     = 1.0f / float(levelW[2]);
                cb.invDims[1]     = 1.0f / float(levelH[2]);
                cb.parentDims[0]  = levelW[3];
                cb.parentDims[1]  = levelH[3];
                cb.parentScale[0] = float(levelW[2]) / float(levelW[3]);
                cb.parentScale[1] = float(levelH[2]) / float(levelH[3]);
                cb.jfaStep        = 0u;
                // Keep thinSeed on both Bwd & Fwd L2 (gated by mismatch/cost pruning inside shader)
                // so thin fast-moving occluders stay FB-consistent!
                cb.passFlags      = 1u | ((backward && hasTemporalFlow) ? 2u : 0u) | 4u;
                cb.zeroBias       = zeroBias;
                UpdateCB(cb);

                DispatchCS(shaders.cpmJfaPropagate.Get(), DivUp(levelW[2], 8u), DivUp(levelH[2], 8u),
                           {featColor[tmplC2][2].srv.Get(), featCensus[tmplCen][2].srv.Get(),
                            featColor[targC2][2].srv.Get(), featCensus[targCen][2].srv.Get(),
                            parentOutFlow->srv.Get(), temporalFlow[2].srv.Get(),
                            frameMetaSrv.Get(), nullptr},
                           {flowPing[2].uav.Get(), costPing[2].uav.Get()},
                           backward ? "CPM_Init_L2_Bwd" : "CPM_Init_L2_Fwd");
            }

            std::vector<uint32_t> l2Steps;
            if (backward) {
                if (cfg.preset == Preset::Fast) {
                    l2Steps = {4u, 2u, 1u};
                } else {
                    l2Steps = {8u, 4u, 2u, 1u};
                }
            } else {
                if (cfg.preset == Preset::Fast) {
                    l2Steps = {2u, 1u};
                } else {
                    l2Steps = {4u, 1u};
                }
            }

            Tex2D* curF  = &flowPing[2];
            Tex2D* curC2 = &costPing[2];
            Tex2D* nxtF  = &flowPong[2];
            Tex2D* nxtC2 = &costPong[2];

            for (size_t sIdx = 0; sIdx < l2Steps.size(); ++sIdx) {
                const bool isLast = (sIdx + 1 == l2Steps.size());
                CBCpm cb{};
                cb.dims[0]    = levelW[2];
                cb.dims[1]    = levelH[2];
                cb.invDims[0] = 1.0f / float(levelW[2]);
                cb.invDims[1] = 1.0f / float(levelH[2]);
                cb.jfaStep    = l2Steps[sIdx];
                // Forward L2 feeds FB consistency & runs MedianParabolic right after, so skip 12-tap localRefine!
                cb.passFlags  = ((sIdx & 1u) ? 8u : 0u) | ((backward && isLast) ? 16u : 0u);
                cb.zeroBias   = zeroBias;
                UpdateCB(cb);

                DispatchCS(shaders.cpmJfaPropagate.Get(), DivUp(levelW[2], 8u), DivUp(levelH[2], 8u),
                           {featColor[tmplC2][2].srv.Get(), featCensus[tmplCen][2].srv.Get(),
                            featColor[targC2][2].srv.Get(), featCensus[targCen][2].srv.Get(),
                            curF->srv.Get(), temporalFlow[2].srv.Get(),
                            frameMetaSrv.Get(), curC2->srv.Get()},
                           {nxtF->uav.Get(), nxtC2->uav.Get()},
                           backward ? "CPM_JFA_L2_Bwd" : "CPM_JFA_L2_Fwd");
                std::swap(curF, nxtF);
                std::swap(curC2, nxtC2);
            }

            outL2Flow = curF;
            outL2Cost = curC2;
        };

        const uint32_t curC2   = CurColorSlot(2u);
        const uint32_t prevC2  = PrevColorSlot(2u);
        const uint32_t prev2C2 = Prev2ColorSlot(2u);

        // 1. Forward FIRST -> median parabolic directly into flowFwdL2!
        Tex2D* fwdFlowOut = nullptr;
        Tex2D* fwdCostOut = nullptr;
        runCpmDirection(false, fwdFlowOut, fwdCostOut);
        {
            CBCpm cb{};
            cb.dims[0]    = levelW[2];
            cb.dims[1]    = levelH[2];
            cb.invDims[0] = 1.0f / float(levelW[2]);
            cb.invDims[1] = 1.0f / float(levelH[2]);
            cb.zeroBias   = zeroBias;
            UpdateCB(cb);

            DispatchCS(shaders.cpmMedianParabolic.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                       {featColor[prevC2][2].srv.Get(), nullptr, featColor[curC2][2].srv.Get(), nullptr,
                        fwdFlowOut->srv.Get(), nullptr, frameMetaSrv.Get()},
                       {flowFwdL2.uav.Get()},
                       "CPM_MedianFwd_L2");
        }

        // 2. Backward SECOND -> stays directly in bwdF & bwdC (zero copies, zero flowBwdL2/costBwdL2!).
        Tex2D* bwdF = nullptr;
        Tex2D* bwdC = nullptr;
        runCpmDirection(true, bwdF, bwdC);
        Tex2D* nxtF = (bwdF == &flowPing[2]) ? &flowPong[2] : &flowPing[2];

        // 3. Stage 4A: L2 Forward-Backward consistency + 4-factor Confidence + background-biased hole fill.
        {
            CBCpm cb{};
            cb.dims[0]    = levelW[2];
            cb.dims[1]    = levelH[2];
            cb.invDims[0] = 1.0f / float(levelW[2]);
            cb.invDims[1] = 1.0f / float(levelH[2]);
            cb.hasForward = 1u;
            cb.zeroBias   = zeroBias;
            UpdateCB(cb);

            DispatchCS(shaders.cpmConsistencyFill.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                       {bwdF->srv.Get(), flowFwdL2.srv.Get(),
                        featColor[curC2][2].srv.Get(), featCensus[curCen][2].srv.Get(),
                        featColor[prevC2][2].srv.Get(), featCensus[prevCen][2].srv.Get(),
                        frameMetaSrv.Get(), bwdC->srv.Get()},
                       {nxtF->uav.Get(), nullptr, auxL2.uav.Get()},
                       "CPM_ConsistencyFill_L2");
        }

        // 4. Stage 4B: v0.2 Edge-Stopping Flat Interior Propagation at L2 (*nxtF <-> *bwdF -> *nxtF).
        RunFlatPropagation(2u, *nxtF, *bwdF, auxL2);

        if (!withLkRefine) {
            // Pure CPM (Variant B): Edge-aware weighted median + 2D parabolic sub-pixel fit (NO LK!).
            if (refineL1) {
                const uint32_t curC1  = CurColorSlot(1u);
                const uint32_t prevC1 = PrevColorSlot(1u);

                {
                    CBCpm cb{};
                    cb.dims[0]        = levelW[1];
                    cb.dims[1]        = levelH[1];
                    cb.invDims[0]     = 1.0f / float(levelW[1]);
                    cb.invDims[1]     = 1.0f / float(levelH[1]);
                    cb.parentDims[0]  = levelW[2];
                    cb.parentDims[1]  = levelH[2];
                    cb.parentScale[0] = float(levelW[1]) / float(levelW[2]);
                    cb.parentScale[1] = float(levelH[1]) / float(levelH[2]);
                    cb.jfaStep        = 0u;
                    cb.passFlags      = 1u | (hasTemporalFlow ? 2u : 0u);
                    cb.zeroBias       = zeroBias;
                    UpdateCB(cb);

                    DispatchCS(shaders.cpmJfaPropagate.Get(), DivUp(levelW[1], 8u), DivUp(levelH[1], 8u),
                               {featColor[curC1][1].srv.Get(), featCensus[curCen][1].srv.Get(),
                                featColor[prevC1][1].srv.Get(), featCensus[prevCen][1].srv.Get(),
                                nxtF->srv.Get(), temporalFlow[1].srv.Get(),
                                frameMetaSrv.Get(), nullptr},
                               {flowPing[1].uav.Get(), costPing[1].uav.Get()},
                               "CPM_Init_L1");
                }
                {
                    CBCpm cb{};
                    cb.dims[0]    = levelW[1];
                    cb.dims[1]    = levelH[1];
                    cb.invDims[0] = 1.0f / float(levelW[1]);
                    cb.invDims[1] = 1.0f / float(levelH[1]);
                    cb.jfaStep    = 1u;
                    cb.passFlags  = 16u;
                    cb.zeroBias   = zeroBias;
                    UpdateCB(cb);

                    DispatchCS(shaders.cpmJfaPropagate.Get(), DivUp(levelW[1], 8u), DivUp(levelH[1], 8u),
                               {featColor[curC1][1].srv.Get(), featCensus[curCen][1].srv.Get(),
                                featColor[prevC1][1].srv.Get(), featCensus[prevCen][1].srv.Get(),
                                flowPing[1].srv.Get(), temporalFlow[1].srv.Get(),
                                frameMetaSrv.Get(), costPing[1].srv.Get()},
                               {flowPong[1].uav.Get(), costPong[1].uav.Get()},
                               "CPM_JFA_L1");
                }
                {
                    CBCpm cb{};
                    cb.dims[0]    = levelW[1];
                    cb.dims[1]    = levelH[1];
                    cb.invDims[0] = 1.0f / float(levelW[1]);
                    cb.invDims[1] = 1.0f / float(levelH[1]);
                    cb.zeroBias   = zeroBias;
                    UpdateCB(cb);

                    DispatchCS(shaders.cpmMedianParabolic.Get(), DivUp(levelW[1], 16u), DivUp(levelH[1], 16u),
                               {featColor[curC1][1].srv.Get(), nullptr, featColor[prevC1][1].srv.Get(), nullptr,
                                flowPong[1].srv.Get(), nullptr, frameMetaSrv.Get()},
                               {flowPing[1].uav.Get()},
                               "CPM_MedianParabolic_L1");
                }

                // v0.2 Quality L1 Aux Synchronization + L1 Flat Propagation!
                RunRefineAuxL1(flowPing[1], true);
                RunFlatPropagation(1u, flowPing[1], flowPong[1], auxL1);

                ctx->CopyResource(temporalFlow[2].tex.Get(), nxtF->tex.Get());
                ctx->CopyResource(temporalFlow[1].tex.Get(), flowPing[1].tex.Get());
                outFinestFlowSrv = flowPing[1].srv.Get();
                outFinestAuxSrv  = auxL1.srv.Get();
                outFinestLevel   = 1u;
            } else {
                CBCpm cb{};
                cb.dims[0]    = levelW[2];
                cb.dims[1]    = levelH[2];
                cb.invDims[0] = 1.0f / float(levelW[2]);
                cb.invDims[1] = 1.0f / float(levelH[2]);
                cb.zeroBias   = zeroBias;
                UpdateCB(cb);

                DispatchCS(shaders.cpmMedianParabolic.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                           {featColor[curC2][2].srv.Get(), nullptr, featColor[prevC2][2].srv.Get(), nullptr,
                            nxtF->srv.Get(), nullptr, frameMetaSrv.Get()},
                           {bwdF->uav.Get()},
                           "CPM_MedianParabolic_L2");
                ctx->CopyResource(temporalFlow[2].tex.Get(), bwdF->tex.Get());
                outFinestFlowSrv = bwdF->srv.Get();
                outFinestAuxSrv  = auxL2.srv.Get();
                outFinestLevel   = 2u;
            }
            return outFinestLevel;
        }

        // Variant A+B Fusion (CPM-LK): Edge-aware median (+ parabolic pre-align for L1 Quality)
        // -> Stage 5 Inverse-Compositional LK + Post-LK Edge-Aware Median!
        {
            CBCpm cb{};
            cb.dims[0]    = levelW[2];
            cb.dims[1]    = levelH[2];
            cb.invDims[0] = 1.0f / float(levelW[2]);
            cb.invDims[1] = 1.0f / float(levelH[2]);
            cb.zeroBias   = zeroBias;
            UpdateCB(cb);

            if (refineL1) {
                DispatchCS(shaders.cpmMedianParabolic.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                           {featColor[curC2][2].srv.Get(), nullptr, featColor[prevC2][2].srv.Get(), nullptr,
                            nxtF->srv.Get(), nullptr, frameMetaSrv.Get()},
                           {bwdF->uav.Get()},
                           "CPM_PreAlign_L2");
            } else {
                DispatchCS(shaders.cpmMedianOnly.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                           {featColor[curC2][2].srv.Get(), nullptr, nullptr, nullptr,
                            nxtF->srv.Get(), nullptr, frameMetaSrv.Get()},
                           {bwdF->uav.Get()},
                           "CPM_MedianOnly_L2");
            }
        }

        const uint32_t lkIters = (cfg.preset == Preset::Fast) ? 2u : 3u;
        if (refineL1) {
            const uint32_t curC1   = CurColorSlot(1u);
            const uint32_t prevC1  = PrevColorSlot(1u);
            const uint32_t prev2C1 = Prev2ColorSlot(1u);

            CBLk cb{};
            cb.dims[0]          = levelW[1];
            cb.dims[1]          = levelH[1];
            cb.invDims[0]       = 1.0f / float(levelW[1]);
            cb.invDims[1]       = 1.0f / float(levelH[1]);
            cb.srcFlowDims[0]   = levelW[2];
            cb.srcFlowDims[1]   = levelH[2];
            cb.srcToDstScale[0] = float(levelW[1]) / float(levelW[2]);
            cb.srcToDstScale[1] = float(levelH[1]) / float(levelH[2]);
            cb.numIters         = lkIters;
            cb.upsampleInput    = 1u;
            cb.hasPrev2         = hasPrev2 ? 1u : 0u;
            cb.zeroBias         = zeroBias;
            UpdateCB(cb);

            DispatchCS(shaders.refineInverseLk.Get(), DivUp(levelW[1], 8u), DivUp(levelH[1], 8u),
                       {featColor[curC1][1].srv.Get(), featColor[prevC1][1].srv.Get(),
                        featColor[prev2C1][1].srv.Get(), bwdF->srv.Get(), frameMetaSrv.Get()},
                       {flowPing[1].uav.Get()},
                       "CPMLK_RefineInverseLK_L1");

            {
                CBCpm mcb{};
                mcb.dims[0]    = levelW[1];
                mcb.dims[1]    = levelH[1];
                mcb.invDims[0] = 1.0f / float(levelW[1]);
                mcb.invDims[1] = 1.0f / float(levelH[1]);
                UpdateCB(mcb);

                DispatchCS(shaders.cpmMedianOnly.Get(), DivUp(levelW[1], 16u), DivUp(levelH[1], 16u),
                           {featColor[curC1][1].srv.Get(), nullptr, nullptr, nullptr,
                            flowPing[1].srv.Get(), nullptr, frameMetaSrv.Get()},
                           {flowPong[1].uav.Get()},
                           "CPMLK_PostMedian_L1");
            }

            // v0.2 Quality L1 Aux Synchronization + L1 Flat Propagation!
            RunRefineAuxL1(flowPong[1], true);
            RunFlatPropagation(1u, flowPong[1], flowPing[1], auxL1);

            ctx->CopyResource(temporalFlow[2].tex.Get(), bwdF->tex.Get());
            ctx->CopyResource(temporalFlow[1].tex.Get(), flowPong[1].tex.Get());

            outFinestFlowSrv = flowPong[1].srv.Get();
            outFinestAuxSrv  = auxL1.srv.Get();
            outFinestLevel   = 1u;
        } else {
            CBLk cb{};
            cb.dims[0]          = levelW[2];
            cb.dims[1]          = levelH[2];
            cb.invDims[0]       = 1.0f / float(levelW[2]);
            cb.invDims[1]       = 1.0f / float(levelH[2]);
            cb.srcFlowDims[0]   = levelW[2];
            cb.srcFlowDims[1]   = levelH[2];
            cb.srcToDstScale[0] = 1.0f;
            cb.srcToDstScale[1] = 1.0f;
            cb.numIters         = lkIters;
            cb.upsampleInput    = 0u;
            cb.hasPrev2         = hasPrev2 ? 1u : 0u;
            cb.zeroBias         = zeroBias;
            UpdateCB(cb);

            DispatchCS(shaders.refineInverseLk.Get(), DivUp(levelW[2], 8u), DivUp(levelH[2], 8u),
                       {featColor[curC2][2].srv.Get(), featColor[prevC2][2].srv.Get(),
                        featColor[prev2C2][2].srv.Get(), bwdF->srv.Get(), frameMetaSrv.Get()},
                       {nxtF->uav.Get()},
                       "CPMLK_RefineInverseLK_L2");

            {
                CBCpm mcb{};
                mcb.dims[0]    = levelW[2];
                mcb.dims[1]    = levelH[2];
                mcb.invDims[0] = 1.0f / float(levelW[2]);
                mcb.invDims[1] = 1.0f / float(levelH[2]);
                UpdateCB(mcb);

                DispatchCS(shaders.cpmMedianOnly.Get(), DivUp(levelW[2], 16u), DivUp(levelH[2], 16u),
                           {featColor[curC2][2].srv.Get(), nullptr, nullptr, nullptr,
                            nxtF->srv.Get(), nullptr, frameMetaSrv.Get()},
                           {bwdF->uav.Get()},
                           "CPMLK_PostMedian_L2");
            }
            ctx->CopyResource(temporalFlow[2].tex.Get(), bwdF->tex.Get());

            outFinestFlowSrv = bwdF->srv.Get();
            outFinestAuxSrv  = auxL2.srv.Get();
            outFinestLevel   = 2u;
        }
        return outFinestLevel;
    }

    // ------------------------------------------------------------------------
    // Variant C: GPU-Optimized Kalman-DIS++ + Winner-Takes-All
    // ------------------------------------------------------------------------
    CBKalmanDis MakeKalmanBaseCB(const FrameInput& input) const {
        CBKalmanDis cb{};
        cb.fullSize[0]   = cfg.width;
        cb.fullSize[1]   = cfg.height;
        cb.patchSize     = kdisPatchSize;
        cb.patchStride   = kdisPatchStride;
        cb.firstFrame    = hasTemporalFlow ? 0u : 1u;
        cb.wtaRadius     = 6;
        cb.obsR          = 0.0025f; // Upper clamp for adaptive noise variance
        cb.qProcess      = 0.25f;
        cb.qPriorMin     = 0.02f;
        cb.qPriorMax     = 12.0f;
        cb.maxStep       = 3.0f;
        cb.globalHuber   = 1.5f;
        cb.globalRObs    = 0.05f;
        cb.globalQLin    = 1e-4f;
        cb.globalQTrans  = 1e-2f;
        cb.transfer      = static_cast<uint32_t>(input.transfer);
        cb.sdrWhiteNits  = input.sdrWhiteNits;
        cb.flags         = 1u;
        return cb;
    }

    void RunKalmanDisOptPyramid(const FrameInput& input, uint32_t curSlot) {
        // Level 0: 18x18 LDS PrepLumaGrad directly from input RGB -> FP16 Rec.601 Luma + Grad
        {
            CBKalmanDis cb = MakeKalmanBaseCB(input);
            cb.levelSize[0] = kdisLevelW[0];
            cb.levelSize[1] = kdisLevelH[0];
            cb.level        = 0u;
            UpdateCB(cb);

            DispatchCS(shaders.koptPrepLumaGrad.Get(),
                       DivUp(kdisLevelW[0], 16u), DivUp(kdisLevelH[0], 16u),
                       {input.colorSrv},
                       {koptLumaGrad[curSlot][0].uav.Get()},
                       "KOpt_PrepLumaGrad_L0");
        }

        // Levels 1 .. kdisNumLevels-1: Packed 2x2 Box Downsample
        for (uint32_t L = 1u; L < kdisNumLevels; ++L) {
            CBKalmanDis cb = MakeKalmanBaseCB(input);
            cb.levelSize[0]     = kdisLevelW[L];
            cb.levelSize[1]     = kdisLevelH[L];
            cb.prevLevelSize[0] = kdisLevelW[L - 1u];
            cb.prevLevelSize[1] = kdisLevelH[L - 1u];
            cb.level            = L;
            UpdateCB(cb);

            const char* label = (L == 1u) ? "KOpt_Downsample_L1"
                              : (L == 2u) ? "KOpt_Downsample_L2"
                              : "KOpt_Downsample_Coarse";
            DispatchCS(shaders.koptDownsample2x.Get(),
                       DivUp(kdisLevelW[L], 16u), DivUp(kdisLevelH[L], 16u),
                       {nullptr, nullptr, koptLumaGrad[curSlot][L - 1u].srv.Get()},
                       {koptLumaGrad[curSlot][L].uav.Get()},
                       label);
        }
    }

    void RunKalmanDisOptSolver(const FrameInput& input, uint32_t curSlot, uint32_t prevSlot,
                               uint32_t curC0, uint32_t prevC0) {
        const uint32_t topL      = kdisNumLevels - 1u;
        const uint32_t minSolveL = (cfg.preset == Preset::Fast) ? 1u : 0u;

        for (int L = static_cast<int>(topL); L >= static_cast<int>(minSolveL); --L) {
            const uint32_t uL = static_cast<uint32_t>(L);
            const uint32_t gw = kdisGridW[uL];
            const uint32_t gh = kdisGridH[uL];
            const uint32_t lw = kdisLevelW[uL];
            const uint32_t lh = kdisLevelH[uL];

            CBKalmanDis cb = MakeKalmanBaseCB(input);
            cb.levelSize[0]  = lw;
            cb.levelSize[1]  = lh;
            cb.gridSize[0]   = gw;
            cb.gridSize[1]   = gh;
            cb.level         = uL;
            cb.invLevelScale = 1.0f / float(1u << uL);
            cb.flags         = 1u; // WTA enabled on all KalmanDis presets
            if (uL < topL) {
                cb.prevLevelSize[0] = kdisLevelW[uL + 1u];
                cb.prevLevelSize[1] = kdisLevelH[uL + 1u];
                cb.flags |= 2u;
            } else {
                cb.prevLevelSize[0] = 0u;
                cb.prevLevelSize[1] = 0u;
            }

            // Pass 3: Cooperative 4-Threads-Per-Patch 15x15 LDS Seed (4x4 patches per 8x8 TG!)
            // Reuses kdisDenseFlow0 (RG16F) + kdisDenseInfo0 (R16F) directly!
            UpdateCB(cb);
            const char* seedLabel = (uL == 0u) ? "KOpt_Seed_L0" : ((uL == 1u) ? "KOpt_Seed_L1" : "KOpt_Seed_Coarse");
            DispatchCS(shaders.koptPatchSeed.Get(),
                       DivUp(gw, 4u), DivUp(gh, 4u),
                       {nullptr, nullptr,
                        koptLumaGrad[curSlot][uL].srv.Get(), koptLumaGrad[prevSlot][uL].srv.Get(),
                        (uL < topL) ? kdisDenseFlow[uL + 1u].srv.Get() : nullptr,
                        kdisDenseFlow0.srv.Get(),
                        nullptr, nullptr,
                        kdisAffineSrv.Get(), frameMetaSrv.Get(),
                        kdisDenseInfo0.srv.Get()},
                       {nullptr, koptPatchUav[uL].Get()},
                       seedLabel);

            // Pass 4: Compressed Half-Width In-Place Red-Black Propagation (100% active lanes!)
            const uint32_t rbRounds = (cfg.preset == Preset::Quality) ? 2u
                                    : ((uL == minSolveL) ? 1u : 2u);
            const uint32_t halfGw = DivUp(gw, 2u);
            const char* rbLabel = (uL == 0u) ? "KOpt_RedBlack_L0" : ((uL == 1u) ? "KOpt_RedBlack_L1" : "KOpt_RedBlack_Coarse");
            for (uint32_t r = 0u; r < rbRounds; ++r) {
                for (uint32_t parity = 0u; parity < 2u; ++parity) {
                    cb.parity = parity;
                    UpdateCB(cb);
                    DispatchCS(shaders.koptPatchRedBlackProp.Get(),
                               DivUp(halfGw, 8u), DivUp(gh, 8u),
                               {nullptr, nullptr,
                                koptLumaGrad[curSlot][uL].srv.Get(), koptLumaGrad[prevSlot][uL].srv.Get(),
                                nullptr, nullptr, nullptr, nullptr,
                                kdisAffineSrv.Get(), frameMetaSrv.Get()},
                               {nullptr, koptPatchUav[uL].Get()},
                               rbLabel);
                }
            }

            // Pass 5: Cooperative 4-Threads-Per-Patch LDS Kalman Update (4x4 patches per 8x8 TG!)
            UpdateCB(cb);
            const char* kfLabel = (uL == 0u) ? "KOpt_Kalman_L0" : ((uL == 1u) ? "KOpt_Kalman_L1" : "KOpt_Kalman_Coarse");
            DispatchCS(shaders.koptPatchKalmanUpdate12.Get(),
                       DivUp(gw, 4u), DivUp(gh, 4u),
                       {nullptr, nullptr,
                        koptLumaGrad[curSlot][uL].srv.Get(), koptLumaGrad[prevSlot][uL].srv.Get(),
                        nullptr, nullptr, nullptr, nullptr,
                        kdisAffineSrv.Get(), frameMetaSrv.Get()},
                       {nullptr, koptPatchUav[uL].Get()},
                       kfLabel);

            // Pass 6: Self-Guided Convex Gather Densification (L0) / Cubic Gather (L1..L5)
            if (cfg.preset == Preset::Fast && uL == 1u) {
                // Fast preset: L1 patches -> L0 split (RG16F + R16F) direct convex densify!
                cb.levelSize[0] = kdisLevelW[0];
                cb.levelSize[1] = kdisLevelH[0];
                cb.flags |= (4u | 8u); // fastL1ToL0Densify | splitL0
                UpdateCB(cb);
                DispatchCS(shaders.koptDensifyFlow.Get(),
                           DivUp(kdisLevelW[0], 16u), DivUp(kdisLevelH[0], 16u),
                           {featColor[curC0][0].srv.Get(), featColor[prevC0][0].srv.Get(),
                            koptLumaGrad[curSlot][1].srv.Get(), koptLumaGrad[prevSlot][1].srv.Get(),
                            nullptr, nullptr,
                            koptPatchSrv[1].Get(), nullptr,
                            kdisAffineSrv.Get(), frameMetaSrv.Get()},
                           {nullptr, nullptr, nullptr,
                            kdisDenseFlow0.uav.Get(), nullptr, nullptr, kdisDenseInfo0.uav.Get()},
                           "KOpt_Densify_L1toL0");
            } else if (uL == 0u) {
                cb.flags |= 8u; // splitL0
                UpdateCB(cb);
                DispatchCS(shaders.koptDensifyFlow.Get(),
                           DivUp(lw, 16u), DivUp(lh, 16u),
                           {featColor[curC0][0].srv.Get(), featColor[prevC0][0].srv.Get(),
                            koptLumaGrad[curSlot][1].srv.Get(), koptLumaGrad[prevSlot][1].srv.Get(),
                            nullptr, nullptr,
                            koptPatchSrv[0].Get(), nullptr,
                            kdisAffineSrv.Get(), frameMetaSrv.Get()},
                           {nullptr, nullptr, nullptr,
                            kdisDenseFlow0.uav.Get(), nullptr, nullptr, kdisDenseInfo0.uav.Get()},
                           "KOpt_Densify_L0");
            } else {
                const char* densLabel = (uL == 1u) ? "KOpt_Densify_L1" : "KOpt_Densify_Coarse";
                DispatchCS(shaders.koptDensifyFlow.Get(),
                           DivUp(lw, 16u), DivUp(lh, 16u),
                           {nullptr, nullptr,
                            koptLumaGrad[curSlot][uL].srv.Get(), koptLumaGrad[prevSlot][uL].srv.Get(),
                            nullptr, nullptr,
                            koptPatchSrv[uL].Get(), nullptr, nullptr,
                            frameMetaSrv.Get()},
                           {nullptr, nullptr, kdisDenseFlow[uL].uav.Get()},
                           densLabel);
            }
        }

        // Pass 7: GPU 6-DoF Global Affine Huber-IRLS Update (~0.02 ms!)
        {
            CBKalmanDis cb = MakeKalmanBaseCB(input);
            cb.levelSize[0] = kdisLevelW[0];
            cb.levelSize[1] = kdisLevelH[0];
            cb.level        = 0u;
            UpdateCB(cb);

            DispatchCS(shaders.koptGlobalAffineIRLS.Get(),
                       1u, 1u,
                       {nullptr, nullptr,
                        koptLumaGrad[curSlot][0].srv.Get(), koptLumaGrad[prevSlot][0].srv.Get(),
                        nullptr, nullptr, nullptr,
                        kdisDenseFlow0.srv.Get(), nullptr, nullptr,
                        kdisDenseInfo0.srv.Get(),
                        koptUiPersist[prevSlot].srv.Get()},
                       {nullptr, nullptr, nullptr, nullptr,
                        kdisAffineUav.Get(), frameMetaUav.Get()},
                       "KOpt_GlobalAffineIRLS");
        }

        // Pass 8: Pure Dynamic WTA Boundary Resolution + Decoupled Static HUD / epsLock Post-Stage
        {
            CBKalmanDis cb = MakeKalmanBaseCB(input);
            cb.levelSize[0] = kdisLevelW[0];
            cb.levelSize[1] = kdisLevelH[0];
            cb.level        = 0u;
            cb.flags        = 1u;
            UpdateCB(cb);

            DispatchCS(shaders.koptWinnerTakesAll.Get(),
                       DivUp(kdisLevelW[0], 16u), DivUp(kdisLevelH[0], 16u),
                       {featColor[curC0][0].srv.Get(), featColor[prevC0][0].srv.Get(),
                        koptLumaGrad[curSlot][1].srv.Get(), koptLumaGrad[prevSlot][1].srv.Get(),
                        nullptr, nullptr, nullptr,
                        kdisDenseFlow0.srv.Get(),
                        kdisAffineSrv.Get(), frameMetaSrv.Get(),
                        nullptr,
                        koptUiPersist[prevSlot].srv.Get()},
                       {nullptr, nullptr, nullptr,
                        outFlowBackward.uav.Get(),
                        nullptr, nullptr, nullptr,
                        koptUiPersist[curSlot].uav.Get()},
                       "KOpt_WTA_Boundary_L0");
        }
    }
};

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() { Shutdown(); }
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

bool Engine::Initialize(ID3D11Device* device, ID3D11DeviceContext* context, const Config& config) {
    Shutdown();

    if (!device || !context) {
        impl_->lastError = "Null D3D11 device or context";
        return false;
    }
    if (config.width < 32 || config.height < 32) {
        impl_->lastError = "Resolution must be at least 32x32";
        return false;
    }

    impl_->device    = device;
    impl_->ctx       = context;
    impl_->cfg       = config;
    impl_->vramBytes = 0;

    if (!impl_->shaders.Create(device, impl_->lastError)) {
        return false;
    }

    // Compute pyramid dimensions: L0..L4 (and L5 when width >= 2560).
    const uint32_t maxDesired = (config.width >= 2560u) ? 6u : 5u;
    uint32_t w = config.width;
    uint32_t h = config.height;
    impl_->numLevels = 0;
    for (uint32_t L = 0; L < maxDesired; ++L) {
        impl_->levelW[L] = w;
        impl_->levelH[L] = h;
        impl_->numLevels++;
        uint32_t nw = std::max(1u, (w + 1u) / 2u);
        uint32_t nh = std::max(1u, (h + 1u) / 2u);
        if (L >= 2u && (nw < 8u || nh < 8u)) {
            break;
        }
        w = nw;
        h = nh;
    }
    impl_->scdLevel = std::min(impl_->numLevels - 1u, (config.width >= 2560u) ? 4u : 3u);

    const bool isQuality = (config.preset == Preset::Quality);
    const bool isKalman  = (config.backend == Backend::KalmanDis);

    // Determine exact minimal color ring depth per level:
    // - L0: always 2 slots (curr, prev); prev2 luma archived in ping-pong R8G8 histL0[2]!
    // - L1: 1 dedicated scratch slot on Fast/Balanced (cleanly replacing v0.3.0 outAuxPacket alias); 3 slots on Quality.
    // - L2..L_top: 3 slots only where prev2 is actually read (DisPP L2..L_top, CpmLk L2 when !Quality); 2 otherwise.
    impl_->colorSlotCount.fill(0u);
    impl_->colorSlotCount[0] = 2u;
    impl_->colorSlotCount[1] = (!isKalman && isQuality) ? 3u : 1u;
    for (uint32_t L = 2; L < impl_->numLevels; ++L) {
        if (isKalman) {
            impl_->colorSlotCount[L] = (L == impl_->scdLevel) ? 2u : 1u;
        } else {
            bool needsPrev2 = (config.backend == Backend::DisPP)
                           || (config.backend == Backend::CpmLk && L == 2u && !isQuality);
            impl_->colorSlotCount[L] = needsPrev2 ? 3u : 2u;
        }
    }

    // Allocate feature color pyramid ring textures (only up to scdLevel for Kalman backends).
    const uint32_t featMaxL = isKalman ? (impl_->scdLevel + 1u) : impl_->numLevels;
    for (uint32_t L = 0; L < featMaxL; ++L) {
        for (uint32_t s = 0; s < impl_->colorSlotCount[L]; ++s) {
            if (!impl_->featColor[s][L].Create(device, impl_->levelW[L], impl_->levelH[L],
                                               DXGI_FORMAT_R8G8B8A8_UNORM, 0, impl_->vramBytes, impl_->lastError)) {
                return false;
            }
        }
    }

    // Allocate feature census pyramid: skip unused L1 census in Fast/Balanced, CpmLk Quality, and DisPP Quality!
    impl_->hasCensusL1 = (!isKalman) && isQuality && (config.backend == Backend::Cpm);
    if (isKalman) {
        for (uint32_t s = 0; s < kCensusRingSize; ++s) {
            if (!impl_->featCensus[s][impl_->scdLevel].Create(device, impl_->levelW[impl_->scdLevel], impl_->levelH[impl_->scdLevel],
                                                              DXGI_FORMAT_R32_UINT, 0, impl_->vramBytes, impl_->lastError)) {
                return false;
            }
        }
    } else {
        const uint32_t minCensusLevel = impl_->hasCensusL1 ? 1u : 2u;
        for (uint32_t s = 0; s < kCensusRingSize; ++s) {
            for (uint32_t L = minCensusLevel; L < impl_->numLevels; ++L) {
                if (!impl_->featCensus[s][L].Create(device, impl_->levelW[L], impl_->levelH[L],
                                                    DXGI_FORMAT_R32_UINT, 0, impl_->vramBytes, impl_->lastError)) {
                    return false;
                }
            }
        }
    }

    // Ping-pong compact R8G8_UNORM L0 history (.r = uiPersist, .g = prev2Y) — skip for KalmanDis (-8.3 MB)!
    if (!isKalman) {
        for (uint32_t i = 0; i < 2u; ++i) {
            if (!impl_->histL0[i].Create(device, impl_->levelW[0], impl_->levelH[0],
                                         DXGI_FORMAT_R8G8_UNORM, 0, impl_->vramBytes, impl_->lastError)) {
                return false;
            }
        }
    }

    if (isKalman) {
        // GPU-Optimized Kalman-DIS++ + WTA pyramid & patch resources (up to 6 levels for 1080p+: 1920 -> 60).
        // Compact R10G10B10A2_UNORM LumaGrad (4 B/px, -22.2 MB) + Split L0 DenseFlow (RG16F + R16F, -4.1 MB).
        impl_->kdisPatchSize   = 12u;
        impl_->kdisPatchStride = 6u;

        uint32_t kw = config.width;
        uint32_t kh = config.height;
        impl_->kdisNumLevels = 0u;
        for (uint32_t L = 0u; L < kMaxLevels; ++L) {
            impl_->kdisLevelW[L] = kw;
            impl_->kdisLevelH[L] = kh;
            impl_->kdisGridW[L]  = DivUp(kw, impl_->kdisPatchStride);
            impl_->kdisGridH[L]  = DivUp(kh, impl_->kdisPatchStride);
            impl_->kdisNumLevels++;
            uint32_t nkw = std::max(1u, (kw + 1u) / 2u);
            uint32_t nkh = std::max(1u, (kh + 1u) / 2u);
            if (L >= 2u && (nkw < 16u || nkh < 16u)) {
                break;
            }
            kw = nkw;
            kh = nkh;
        }

        for (uint32_t s = 0u; s < 2u; ++s) {
            for (uint32_t L = 0u; L < impl_->kdisNumLevels; ++L) {
                if (!impl_->koptLumaGrad[s][L].Create(device, impl_->kdisLevelW[L], impl_->kdisLevelH[L],
                                                      DXGI_FORMAT_R10G10B10A2_UNORM, 0, impl_->vramBytes, impl_->lastError)) return false;
            }
        }
        const uint32_t minBufL = (config.preset == Preset::Fast) ? 1u : 0u;
        for (uint32_t L = minBufL; L < impl_->kdisNumLevels; ++L) {
            const uint32_t count = impl_->kdisGridW[L] * impl_->kdisGridH[L];
            D3D11_BUFFER_DESC pbd{};
            pbd.ByteWidth           = count * sizeof(float) * 4u;
            pbd.Usage               = D3D11_USAGE_DEFAULT;
            pbd.BindFlags           = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            pbd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            pbd.StructureByteStride = sizeof(float) * 4u;
            if (FAILED(device->CreateBuffer(&pbd, nullptr, impl_->koptPatchBuf[L].ReleaseAndGetAddressOf())) ||
                FAILED(device->CreateShaderResourceView(impl_->koptPatchBuf[L].Get(), nullptr, impl_->koptPatchSrv[L].ReleaseAndGetAddressOf())) ||
                FAILED(device->CreateUnorderedAccessView(impl_->koptPatchBuf[L].Get(), nullptr, impl_->koptPatchUav[L].ReleaseAndGetAddressOf()))) {
                impl_->lastError = "CreateBuffer/Views koptPatchBuf failed";
                return false;
            }
            impl_->vramBytes += pbd.ByteWidth;
        }
        if (!impl_->kdisDenseFlow0.Create(device, impl_->kdisLevelW[0], impl_->kdisLevelH[0],
                                          DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
        if (!impl_->kdisDenseInfo0.Create(device, impl_->kdisLevelW[0], impl_->kdisLevelH[0],
                                          DXGI_FORMAT_R16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
        for (uint32_t s = 0u; s < 2u; ++s) {
            if (!impl_->koptUiPersist[s].Create(device, impl_->kdisLevelW[0], impl_->kdisLevelH[0],
                                                DXGI_FORMAT_R8_UNORM, 0, impl_->vramBytes, impl_->lastError)) return false;
        }
        for (uint32_t L = 1u; L < impl_->kdisNumLevels; ++L) {
            if (config.preset == Preset::Fast && L == 1u) continue;
            if (!impl_->kdisDenseFlow[L].Create(device, impl_->kdisLevelW[L], impl_->kdisLevelH[L],
                                                DXGI_FORMAT_R16G16B16A16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
        }

        // Keep minimal L2 flowFwdL2 for GetOutputView() contract compatibility
        if (!impl_->flowFwdL2.Create(device, impl_->levelW[2], impl_->levelH[2], DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;

        // GPU 6-DoF Affine state structured buffer (1 element = 64 bytes)
        D3D11_BUFFER_DESC abd{};
        abd.ByteWidth           = sizeof(KalmanAffineStateCpu);
        abd.Usage               = D3D11_USAGE_DEFAULT;
        abd.BindFlags           = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        abd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        abd.StructureByteStride = sizeof(KalmanAffineStateCpu);
        if (FAILED(device->CreateBuffer(&abd, nullptr, impl_->kdisAffineBuf.ReleaseAndGetAddressOf())) ||
            FAILED(device->CreateShaderResourceView(impl_->kdisAffineBuf.Get(), nullptr, impl_->kdisAffineSrv.ReleaseAndGetAddressOf())) ||
            FAILED(device->CreateUnorderedAccessView(impl_->kdisAffineBuf.Get(), nullptr, impl_->kdisAffineUav.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "CreateBuffer/Views kdisAffineBuf failed";
            return false;
        }
    } else {
        // Allocate solver buffers on L2..L_top (and L1 only for Quality preset).
        // Cost buffers allocated ONLY for CPM levels (never DisPP, and never CpmLk L1!).
        const uint32_t minSolverLevel = isQuality ? 1u : 2u;
        for (uint32_t L = minSolverLevel; L < impl_->numLevels; ++L) {
            if (!impl_->flowPing[L].Create(device, impl_->levelW[L], impl_->levelH[L], DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
            if (!impl_->flowPong[L].Create(device, impl_->levelW[L], impl_->levelH[L], DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;

            const bool needsCostAtL = (config.backend == Backend::Cpm)
                                   || (config.backend == Backend::CpmLk && L >= 2u);
            if (needsCostAtL) {
                if (!impl_->costPing[L].Create(device, impl_->levelW[L], impl_->levelH[L], DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
                if (!impl_->costPong[L].Create(device, impl_->levelW[L], impl_->levelH[L], DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
            }
            if (!impl_->temporalFlow[L].Create(device, impl_->levelW[L], impl_->levelH[L], DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
        }

        // L2 forward flow, aux, and compact R8_UNORM flat propagation weights (flowBwdL2 & costBwdL2 eliminated!).
        if (!impl_->flowFwdL2.Create(device, impl_->levelW[2], impl_->levelH[2], DXGI_FORMAT_R16G16_FLOAT, 0, impl_->vramBytes, impl_->lastError)) return false;
        if (!impl_->auxL2.Create(device, impl_->levelW[2], impl_->levelH[2], DXGI_FORMAT_R8G8B8A8_UNORM, 0, impl_->vramBytes, impl_->lastError)) return false;
        for (uint32_t i = 0; i < 2; ++i) {
            if (!impl_->propWeightL2[i].Create(device, impl_->levelW[2], impl_->levelH[2], DXGI_FORMAT_R8_UNORM, 0, impl_->vramBytes, impl_->lastError)) return false;
        }

        if (isQuality) {
            if (!impl_->auxL1.Create(device, impl_->levelW[1], impl_->levelH[1], DXGI_FORMAT_R8G8B8A8_UNORM, 0, impl_->vramBytes, impl_->lastError)) return false;
            for (uint32_t i = 0; i < 2; ++i) {
                if (!impl_->propWeightL1[i].Create(device, impl_->levelW[1], impl_->levelH[1], DXGI_FORMAT_R8_UNORM, 0, impl_->vramBytes, impl_->lastError)) return false;
            }
        }
    }

    // Final public output packet (FlowBackward + optional full-res FlowForward).
    const uint32_t outMisc = config.sharedOutputTextures
        ? (D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE)
        : 0u;
    if (!impl_->outFlowBackward.Create(device, impl_->levelW[0], impl_->levelH[0], DXGI_FORMAT_R16G16_FLOAT, outMisc, impl_->vramBytes, impl_->lastError)) {
        return false;
    }
    if (config.outputFullResForward) {
        if (!impl_->outFlowForwardFull.Create(device, impl_->levelW[0], impl_->levelH[0], DXGI_FORMAT_R16G16_FLOAT, outMisc, impl_->vramBytes, impl_->lastError)) {
            return false;
        }
    }

    // SCD accumulator structured buffer (1024 uints).
    {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth           = kScdAccumElements * sizeof(uint32_t);
        bd.Usage               = D3D11_USAGE_DEFAULT;
        bd.BindFlags           = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = sizeof(uint32_t);
        if (FAILED(device->CreateBuffer(&bd, nullptr, impl_->scdAccumBuf.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "CreateBuffer scdAccum failed";
            return false;
        }
        if (FAILED(device->CreateShaderResourceView(impl_->scdAccumBuf.Get(), nullptr, impl_->scdAccumSrv.ReleaseAndGetAddressOf())) ||
            FAILED(device->CreateUnorderedAccessView(impl_->scdAccumBuf.Get(), nullptr, impl_->scdAccumUav.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "Create views for scdAccum failed";
            return false;
        }
    }

    // FrameMetaBuffer (3 FrameMeta elements: [0]=curr, [1]=prev, [2]=internal dupInfo).
    {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth           = 3u * sizeof(FrameMeta);
        bd.Usage               = D3D11_USAGE_DEFAULT;
        bd.BindFlags           = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = sizeof(FrameMeta);
        if (FAILED(device->CreateBuffer(&bd, nullptr, impl_->frameMetaBuf.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "CreateBuffer frameMeta failed";
            return false;
        }
        if (FAILED(device->CreateShaderResourceView(impl_->frameMetaBuf.Get(), nullptr, impl_->frameMetaSrv.ReleaseAndGetAddressOf())) ||
            FAILED(device->CreateUnorderedAccessView(impl_->frameMetaBuf.Get(), nullptr, impl_->frameMetaUav.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "Create views for frameMeta failed";
            return false;
        }

        D3D11_BUFFER_DESC sd{};
        sd.ByteWidth      = sizeof(FrameMeta);
        sd.Usage          = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(device->CreateBuffer(&sd, nullptr, impl_->frameMetaStaging.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "CreateBuffer frameMetaStaging failed";
            return false;
        }
    }

    // Dynamic constant buffer (256 bytes).
    {
        D3D11_BUFFER_DESC cbd{};
        cbd.ByteWidth      = 256;
        cbd.Usage          = D3D11_USAGE_DYNAMIC;
        cbd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
        cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(device->CreateBuffer(&cbd, nullptr, impl_->cbuffer.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "CreateBuffer cbuffer failed";
            return false;
        }
    }

    // Linear clamp sampler.
    {
        D3D11_SAMPLER_DESC sd{};
        sd.Filter         = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU       = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.AddressV       = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.AddressW       = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD         = D3D11_FLOAT32_MAX;
        if (FAILED(device->CreateSamplerState(&sd, impl_->linearClamp.ReleaseAndGetAddressOf()))) {
            impl_->lastError = "CreateSamplerState failed";
            return false;
        }
    }

    // Optional GPU timestamp query ring.
    if (config.enableProfiling) {
        D3D11_QUERY_DESC disjDesc{};
        disjDesc.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
        D3D11_QUERY_DESC tsDesc{};
        tsDesc.Query = D3D11_QUERY_TIMESTAMP;
        for (auto& slot : impl_->queryRing) {
            if (FAILED(device->CreateQuery(&disjDesc, slot.disjoint.ReleaseAndGetAddressOf()))) {
                impl_->lastError = "CreateQuery timestamp disjoint failed";
                return false;
            }
            for (auto& q : slot.stamps) {
                if (FAILED(device->CreateQuery(&tsDesc, q.ReleaseAndGetAddressOf()))) {
                    impl_->lastError = "CreateQuery timestamp failed";
                    return false;
                }
            }
            slot.inFlight = false;
            slot.passNames.clear();
        }
    }

    impl_->initialized = true;
    ResetHistory();
    return true;
}

void Engine::Shutdown() {
    if (!impl_) return;
    for (auto& ring : impl_->featColor) {
        for (auto& t : ring) t.Reset();
    }
    for (auto& ring : impl_->featCensus) {
        for (auto& t : ring) t.Reset();
    }
    impl_->histL0[0].Reset();
    impl_->histL0[1].Reset();
    for (uint32_t L = 0; L < kMaxLevels; ++L) {
        impl_->flowPing[L].Reset();
        impl_->flowPong[L].Reset();
        impl_->costPing[L].Reset();
        impl_->costPong[L].Reset();
        impl_->temporalFlow[L].Reset();
    }
    impl_->flowFwdL2.Reset();
    impl_->auxL2.Reset();
    impl_->auxL1.Reset();
    impl_->propWeightL2[0].Reset();
    impl_->propWeightL2[1].Reset();
    impl_->propWeightL1[0].Reset();
    impl_->propWeightL1[1].Reset();
    impl_->outFlowBackward.Reset();
    impl_->outFlowForwardFull.Reset();

    for (uint32_t L = 0u; L < kMaxLevels; ++L) {
        impl_->kdisDenseFlow[L].Reset();
        impl_->koptLumaGrad[0][L].Reset();
        impl_->koptLumaGrad[1][L].Reset();
        impl_->koptPatchUav[L].Reset();
        impl_->koptPatchSrv[L].Reset();
        impl_->koptPatchBuf[L].Reset();
    }
    impl_->kdisDenseFlow0.Reset();
    impl_->kdisDenseInfo0.Reset();
    impl_->koptUiPersist[0].Reset();
    impl_->koptUiPersist[1].Reset();
    impl_->kdisAffineUav.Reset();
    impl_->kdisAffineSrv.Reset();
    impl_->kdisAffineBuf.Reset();

    impl_->scdAccumUav.Reset();
    impl_->scdAccumSrv.Reset();
    impl_->scdAccumBuf.Reset();
    impl_->frameMetaUav.Reset();
    impl_->frameMetaSrv.Reset();
    impl_->frameMetaBuf.Reset();
    impl_->frameMetaStaging.Reset();
    impl_->cbuffer.Reset();
    impl_->linearClamp.Reset();

    for (auto& slot : impl_->queryRing) {
        slot.disjoint.Reset();
        for (auto& q : slot.stamps) q.Reset();
        slot.passNames.clear();
        slot.inFlight = false;
    }
    impl_->completedTimings.clear();
    impl_->queryWriteIdx = 0;
    impl_->queryReadIdx  = 0;
    impl_->queryActive   = 0;
    impl_->curQuerySlot  = nullptr;

    impl_->shaders = ShaderSet{};
    impl_->ctx.Reset();
    impl_->device.Reset();
    impl_->initialized = false;
}

void Engine::ResetHistory() {
    impl_->frameIndex      = 0;
    impl_->hasPrev         = false;
    impl_->hasPrev2        = false;
    impl_->hasTemporalFlow = false;

    if (impl_->initialized && impl_->ctx) {
        const float zeroF[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (impl_->histL0[0].uav) impl_->ctx->ClearUnorderedAccessViewFloat(impl_->histL0[0].uav.Get(), zeroF);
        if (impl_->histL0[1].uav) impl_->ctx->ClearUnorderedAccessViewFloat(impl_->histL0[1].uav.Get(), zeroF);
        if (impl_->flowFwdL2.uav) impl_->ctx->ClearUnorderedAccessViewFloat(impl_->flowFwdL2.uav.Get(), zeroF);
        if (impl_->flowPong[2].uav) impl_->ctx->ClearUnorderedAccessViewFloat(impl_->flowPong[2].uav.Get(), zeroF);
        if (impl_->auxL2.uav) impl_->ctx->ClearUnorderedAccessViewFloat(impl_->auxL2.uav.Get(), zeroF);
        if (impl_->auxL1.uav) {
            impl_->ctx->ClearUnorderedAccessViewFloat(impl_->auxL1.uav.Get(), zeroF);
        }
        for (uint32_t L = 1; L < impl_->numLevels; ++L) {
            if (impl_->temporalFlow[L].uav) {
                impl_->ctx->ClearUnorderedAccessViewFloat(impl_->temporalFlow[L].uav.Get(), zeroF);
            }
        }
        if (impl_->kdisDenseFlow0.uav) {
            impl_->ctx->ClearUnorderedAccessViewFloat(impl_->kdisDenseFlow0.uav.Get(), zeroF);
        }
        if (impl_->kdisDenseInfo0.uav) {
            impl_->ctx->ClearUnorderedAccessViewFloat(impl_->kdisDenseInfo0.uav.Get(), zeroF);
        }
        if (impl_->koptUiPersist[0].uav) {
            impl_->ctx->ClearUnorderedAccessViewFloat(impl_->koptUiPersist[0].uav.Get(), zeroF);
        }
        if (impl_->koptUiPersist[1].uav) {
            impl_->ctx->ClearUnorderedAccessViewFloat(impl_->koptUiPersist[1].uav.Get(), zeroF);
        }
        if (impl_->kdisAffineBuf) {
            KalmanAffineStateCpu initAff{};
            initAff.cov0[0] = 100.0f;
            initAff.cov0[3] = 100.0f;
            initAff.cov1[1] = 1000.0f;
            initAff.cov1[2] = 0.0f;
            impl_->ctx->UpdateSubresource(impl_->kdisAffineBuf.Get(), 0, nullptr, &initAff, 0, 0);
        }
        // Initialize [0] and [1] with sceneCutFlag=1 and [2] (dupInfo) with 0.
        FrameMeta initMeta[3]{};
        initMeta[0].sceneCutFlag = 1u;
        initMeta[0].scdScore     = 1.0f;
        initMeta[0].flickerFloor = 0.0015f;
        initMeta[1]              = initMeta[0];
        initMeta[2].sceneCutFlag = 0u;
        impl_->ctx->UpdateSubresource(impl_->frameMetaBuf.Get(), 0, nullptr, initMeta, 0, 0);
    }
}

bool Engine::Execute(const FrameInput& input) {
    if (!impl_->initialized) {
        impl_->lastError = "Engine not initialized";
        return false;
    }
    if (!input.colorSrv) {
        impl_->lastError = "Null input colorSrv";
        return false;
    }

    if (input.forceReset) {
        ResetHistory();
    }

    impl_->BeginFrameTiming();

    const uint32_t curC0  = impl_->CurColorSlot(0u);
    const uint32_t prevC0 = impl_->PrevColorSlot(0u);

    const uint32_t curHist  = static_cast<uint32_t>(impl_->frameIndex % 2u);
    const uint32_t prevHist = static_cast<uint32_t>((impl_->frameIndex + 1u) % 2u);

    const uint32_t curCen  = static_cast<uint32_t>(impl_->frameIndex % kCensusRingSize);
    const uint32_t prevCen = static_cast<uint32_t>((impl_->frameIndex + 1u) % kCensusRingSize);

    // ------------------------------------------------------------------------
    // Stage 1: Shared Feature Pyramid (L0 + anti-aliased L1..L_top) & SCD
    // ------------------------------------------------------------------------
    {
        CBPrep cb{};
        cb.dstDims[0]       = impl_->levelW[0];
        cb.dstDims[1]       = impl_->levelH[0];
        cb.srcDims[0]       = impl_->levelW[0];
        cb.srcDims[1]       = impl_->levelH[0];
        cb.invSrcTexDims[0] = 1.0f / float(impl_->levelW[0]);
        cb.invSrcTexDims[1] = 1.0f / float(impl_->levelH[0]);
        cb.transfer         = static_cast<uint32_t>(input.transfer);
        cb.sdrWhiteNits     = input.sdrWhiteNits;
        cb.frameIndex       = static_cast<uint32_t>(impl_->frameIndex);
        cb.forceReset       = input.forceReset ? 1u : 0u;
        cb.hasPrev2         = impl_->hasPrev2 ? 1u : 0u;
        impl_->UpdateCB(cb);

        impl_->DispatchCS(impl_->shaders.prepL0.Get(),
                          DivUp(impl_->levelW[0], 16u), DivUp(impl_->levelH[0], 16u),
                          {input.colorSrv},
                          {impl_->featColor[curC0][0].uav.Get()},
                          "Stage1_PrepL0");
    }

    const bool isKalman = (impl_->cfg.backend == Backend::KalmanDis);
    const uint32_t featMaxL = isKalman ? (impl_->scdLevel + 1u) : impl_->numLevels;
    for (uint32_t L = 1; L < featMaxL; ++L) {
        const bool     writeCen = isKalman ? (L == impl_->scdLevel) : ((L >= 2u) || impl_->hasCensusL1);
        const uint32_t srcSlot  = impl_->CurColorSlot(L - 1u);
        const uint32_t dstSlot  = impl_->CurColorSlot(L);

        ID3D11ShaderResourceView*  srcSrv    = impl_->featColor[srcSlot][L - 1u].srv.Get();
        ID3D11UnorderedAccessView* dstColUav = impl_->featColor[dstSlot][L].uav.Get();
        ID3D11UnorderedAccessView* dstCenUav = writeCen ? impl_->featCensus[curCen][L].uav.Get() : nullptr;

        CBPrep cb{};
        cb.dstDims[0]       = impl_->levelW[L];
        cb.dstDims[1]       = impl_->levelH[L];
        cb.srcDims[0]       = impl_->levelW[L - 1u];
        cb.srcDims[1]       = impl_->levelH[L - 1u];
        cb.invSrcTexDims[0] = 1.0f / float(impl_->levelW[L - 1u]);
        cb.invSrcTexDims[1] = 1.0f / float(impl_->levelH[L - 1u]);
        cb.writeCensus      = writeCen ? 1u : 0u;
        cb.aaOffset         = (L >= 3u) ? 0.75f : 0.50f;
        impl_->UpdateCB(cb);

        const char* label = (L == 1u) ? "Stage1_Downsample_L1"
                          : (L == 2u) ? "Stage1_Downsample_L2"
                          : "Stage1_Downsample_Coarse";
        impl_->DispatchCS(impl_->shaders.downsampleAA.Get(),
                          DivUp(impl_->levelW[L], 16u), DivUp(impl_->levelH[L], 16u),
                          {srcSrv},
                          {dstColUav, dstCenUav},
                          label);
    }

    // 1-Frame Instantaneous Dual-Factor SCD + Full-Res L0 Flicker & Duplicate Probe.
    {
        const uint32_t zeros[4] = {0u, 0u, 0u, 0u};
        impl_->ctx->ClearUnorderedAccessViewUint(impl_->scdAccumUav.Get(), zeros);

        const uint32_t sl     = impl_->scdLevel;
        const uint32_t curCS  = impl_->CurColorSlot(sl);
        const uint32_t prevCS = impl_->PrevColorSlot(sl);

        CBPrep cb{};
        cb.dstDims[0] = impl_->levelW[sl];
        cb.dstDims[1] = impl_->levelH[sl];
        cb.srcDims[0] = impl_->levelW[0];
        cb.srcDims[1] = impl_->levelH[0];
        cb.frameIndex = static_cast<uint32_t>(impl_->frameIndex);
        cb.forceReset = (input.forceReset || !impl_->hasPrev) ? 1u : 0u;
        cb.hasPrev2   = (!isKalman && impl_->hasPrev2) ? 1u : 0u;
        impl_->UpdateCB(cb);

        if (impl_->hasPrev) {
            impl_->DispatchCS(impl_->shaders.scdAccumulate.Get(),
                              DivUp(impl_->levelW[sl], 16u), DivUp(impl_->levelH[sl], 16u),
                              {impl_->featColor[curCS][sl].srv.Get(), impl_->featCensus[curCen][sl].srv.Get(),
                               impl_->featColor[prevCS][sl].srv.Get(), impl_->featCensus[prevCen][sl].srv.Get(),
                               impl_->featColor[curC0][0].srv.Get(), impl_->featColor[prevC0][0].srv.Get(),
                               isKalman ? nullptr : impl_->histL0[prevHist].srv.Get(), impl_->frameMetaSrv.Get()},
                              {impl_->scdAccumUav.Get()},
                              "Stage1_ScdAccum");
        }

        impl_->DispatchCS(impl_->shaders.scdResolve.Get(),
                          1u, 1u,
                          {impl_->scdAccumSrv.Get()},
                          {impl_->frameMetaUav.Get()},
                          "Stage1_ScdResolve");
    }

    // ------------------------------------------------------------------------
    // Stages 2-5: Active Pluggable Solver (skip on frame 0 reset)
    // ------------------------------------------------------------------------
    if (isKalman) {
        const uint32_t curKSlot  = static_cast<uint32_t>(impl_->frameIndex % 2u);
        const uint32_t prevKSlot = static_cast<uint32_t>((impl_->frameIndex + 1u) % 2u);

        impl_->RunKalmanDisOptPyramid(input, curKSlot);

        if (impl_->hasPrev) {
            impl_->RunKalmanDisOptSolver(input, curKSlot, prevKSlot, curC0, prevC0);

            if (impl_->cfg.outputFullResForward) {
                CBUpsample fcb{};
                fcb.fullDims[0]          = impl_->levelW[0];
                fcb.fullDims[1]          = impl_->levelH[0];
                fcb.invFullDims[0]       = 1.0f / float(impl_->levelW[0]);
                fcb.invFullDims[1]       = 1.0f / float(impl_->levelH[0]);
                fcb.coarseDims[0]        = impl_->levelW[0];
                fcb.coarseDims[1]        = impl_->levelH[0];
                fcb.coarseToFullScale[0] = 1.0f;
                fcb.coarseToFullScale[1] = 1.0f;
                fcb.synthFwdFromBwd      = 1u;
                impl_->UpdateCB(fcb);

                impl_->DispatchCS(impl_->shaders.upsampleForward.Get(),
                                  DivUp(impl_->levelW[0], 16u), DivUp(impl_->levelH[0], 16u),
                                  {impl_->featColor[prevC0][0].srv.Get(),
                                   impl_->featColor[curC0][0].srv.Get(),
                                   impl_->outFlowBackward.srv.Get(),
                                   impl_->frameMetaSrv.Get()},
                                  {impl_->outFlowForwardFull.uav.Get()},
                                  "Stage6_UpsampleForward_L0");
            }
        } else {
            const float zeroF[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            impl_->ctx->ClearUnorderedAccessViewFloat(impl_->outFlowBackward.uav.Get(), zeroF);
            if (impl_->cfg.outputFullResForward && impl_->outFlowForwardFull.uav) {
                impl_->ctx->ClearUnorderedAccessViewFloat(impl_->outFlowForwardFull.uav.Get(), zeroF);
            }
        }
    } else {
        ID3D11ShaderResourceView* finestFlowSrv = impl_->flowPong[2].srv.Get();
        ID3D11ShaderResourceView* finestAuxSrv  = impl_->auxL2.srv.Get();
        uint32_t finestLevel = 2u;

        if (impl_->hasPrev) {
            switch (impl_->cfg.backend) {
                case Backend::DisPP:
                    impl_->RunDisSolver(curCen, prevCen, finestFlowSrv, finestAuxSrv, finestLevel);
                    break;
                case Backend::Cpm:
                    impl_->RunCpmBackbone(false, curCen, prevCen, finestFlowSrv, finestAuxSrv, finestLevel);
                    break;
                case Backend::CpmLk:
                    impl_->RunCpmBackbone(true, curCen, prevCen, finestFlowSrv, finestAuxSrv, finestLevel);
                    break;
                default:
                    break;
            }
        }

        // ------------------------------------------------------------------------
        // Stage 6: Global Meta Reduce + Full-Res Self-Guided Convex Upsample & Pack
        // ------------------------------------------------------------------------
        {
            const uint32_t coarseColSlot = impl_->CurColorSlot(finestLevel);
            CBUpsample cb{};
            cb.fullDims[0]          = impl_->levelW[0];
            cb.fullDims[1]          = impl_->levelH[0];
            cb.invFullDims[0]       = 1.0f / float(impl_->levelW[0]);
            cb.invFullDims[1]       = 1.0f / float(impl_->levelH[0]);
            cb.coarseDims[0]        = impl_->levelW[finestLevel];
            cb.coarseDims[1]        = impl_->levelH[finestLevel];
            cb.coarseToFullScale[0] = float(impl_->levelW[0]) / float(impl_->levelW[finestLevel]);
            cb.coarseToFullScale[1] = float(impl_->levelH[0]) / float(impl_->levelH[finestLevel]);
            cb.auxDims[0]           = impl_->levelW[finestLevel];
            cb.auxDims[1]           = impl_->levelH[finestLevel];
            cb.invAuxDims[0]        = 1.0f / float(impl_->levelW[finestLevel]);
            cb.invAuxDims[1]        = 1.0f / float(impl_->levelH[finestLevel]);
            cb.hasPrev2             = impl_->hasPrev2 ? 1u : 0u;
            cb.hasUiHistory         = impl_->hasPrev ? 1u : 0u;
            cb.zeroBias             = 0.0007f;
            impl_->UpdateCB(cb);

            if (impl_->hasPrev) {
                impl_->DispatchCS(impl_->shaders.globalMetaReduce.Get(),
                                  1u, 1u,
                                  {finestFlowSrv, finestAuxSrv},
                                  {impl_->frameMetaUav.Get()},
                                  "Stage6_GlobalMeta");
            }

            impl_->DispatchCS(impl_->shaders.upsamplePack.Get(),
                              DivUp(impl_->levelW[0], 8u), DivUp(impl_->levelH[0], 8u),
                              {impl_->featColor[curC0][0].srv.Get(),
                               impl_->featColor[prevC0][0].srv.Get(),
                               impl_->histL0[prevHist].srv.Get(),
                               finestFlowSrv,
                               finestAuxSrv,
                               impl_->featColor[coarseColSlot][finestLevel].srv.Get(),
                               impl_->frameMetaSrv.Get()},
                              {impl_->outFlowBackward.uav.Get(),
                               impl_->histL0[curHist].uav.Get()},
                              "Stage6_UpsamplePack_L0");

            if (impl_->cfg.outputFullResForward) {
                const bool synthFromBwd = (impl_->cfg.backend == Backend::DisPP && impl_->cfg.preset == Preset::Fast);
                const uint32_t fwdSrcLevel = synthFromBwd ? finestLevel : 2u;
                ID3D11ShaderResourceView* fwdSrcSrv = synthFromBwd ? finestFlowSrv : impl_->flowFwdL2.srv.Get();

                CBUpsample fcb = cb;
                fcb.coarseDims[0]        = impl_->levelW[fwdSrcLevel];
                fcb.coarseDims[1]        = impl_->levelH[fwdSrcLevel];
                fcb.coarseToFullScale[0] = float(impl_->levelW[0]) / float(impl_->levelW[fwdSrcLevel]);
                fcb.coarseToFullScale[1] = float(impl_->levelH[0]) / float(impl_->levelH[fwdSrcLevel]);
                fcb.synthFwdFromBwd      = synthFromBwd ? 1u : 0u;
                impl_->UpdateCB(fcb);

                impl_->DispatchCS(impl_->shaders.upsampleForward.Get(),
                                  DivUp(impl_->levelW[0], 16u), DivUp(impl_->levelH[0], 16u),
                                  {impl_->featColor[prevC0][0].srv.Get(),
                                   impl_->featColor[curC0][0].srv.Get(),
                                   fwdSrcSrv,
                                   impl_->frameMetaSrv.Get()},
                                  {impl_->outFlowForwardFull.uav.Get()},
                                  "Stage6_UpsampleForward_L0");
            }
        }
    }

    impl_->EndFrameTiming();

    // Advance temporal state.
    if (impl_->hasPrev) {
        impl_->hasPrev2        = true;
        impl_->hasTemporalFlow = true;
    }
    impl_->hasPrev = true;
    impl_->frameIndex++;

    return true;
}

MotionPacketView Engine::GetOutputView() const {
    MotionPacketView view{};
    if (!impl_->initialized) {
        return view;
    }
    view.flowBackwardTexture = impl_->outFlowBackward.tex.Get();
    view.flowBackwardSrv     = impl_->outFlowBackward.srv.Get();
    if (impl_->cfg.outputFullResForward) {
        view.flowForwardTexture = impl_->outFlowForwardFull.tex.Get();
        view.flowForwardSrv     = impl_->outFlowForwardFull.srv.Get();
        view.flowForwardWidth   = impl_->outFlowForwardFull.width;
        view.flowForwardHeight  = impl_->outFlowForwardFull.height;
    } else {
        view.flowForwardTexture = impl_->flowFwdL2.tex.Get();
        view.flowForwardSrv     = impl_->flowFwdL2.srv.Get();
        view.flowForwardWidth   = impl_->flowFwdL2.width;
        view.flowForwardHeight  = impl_->flowFwdL2.height;
    }
    view.frameMetaBuffer   = impl_->frameMetaBuf.Get();
    view.frameMetaSrv      = impl_->frameMetaSrv.Get();
    view.vramTexturesBytes = impl_->vramBytes;
    return view;
}

bool Engine::ReadBackFrameMeta(FrameMeta& outMeta) const {
    if (!impl_->initialized) {
        return false;
    }
    D3D11_BOX box{};
    box.left   = 0;
    box.right  = sizeof(FrameMeta);
    box.top    = 0;
    box.bottom = 1;
    box.front  = 0;
    box.back   = 1;
    impl_->ctx->CopySubresourceRegion(impl_->frameMetaStaging.Get(), 0, 0, 0, 0,
                                      impl_->frameMetaBuf.Get(), 0, &box);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->ctx->Map(impl_->frameMetaStaging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        return false;
    }
    std::memcpy(&outMeta, mapped.pData, sizeof(FrameMeta));
    impl_->ctx->Unmap(impl_->frameMetaStaging.Get(), 0);
    return true;
}

bool Engine::PopGpuTiming(FrameTiming& outTiming, bool waitForCompletion) {
    if (!impl_->initialized || !impl_->cfg.enableProfiling) {
        return false;
    }
    if (impl_->completedTimings.empty()) {
        impl_->TryResolveOldestQuery(waitForCompletion);
    }
    if (impl_->completedTimings.empty()) {
        return false;
    }
    outTiming = std::move(impl_->completedTimings.front());
    impl_->completedTimings.pop_front();
    return true;
}

std::vector<FrameTiming> Engine::FlushGpuTimings() {
    std::vector<FrameTiming> results;
    if (!impl_->initialized || !impl_->cfg.enableProfiling) {
        return results;
    }
    while (impl_->queryActive > 0) {
        impl_->TryResolveOldestQuery(true);
    }
    while (!impl_->completedTimings.empty()) {
        results.push_back(std::move(impl_->completedTimings.front()));
        impl_->completedTimings.pop_front();
    }
    return results;
}

const Config& Engine::GetConfig() const {
    return impl_->cfg;
}

const std::string& Engine::GetLastError() const {
    return impl_->lastError;
}

bool Engine::IsInitialized() const {
    return impl_->initialized;
}

} // namespace laminar
