// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <d3d11.h>
#include <string>
#include <wrl/client.h>

namespace laminar {

struct ShaderSet {
    // Stage 1: Feature Pyramid & 1-Frame SCD
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> prepL0;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> downsampleAA;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> scdAccumulate;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> scdResolve;

    // Shared v0.2 Stage 4B/5B: Edge-Stopping Flat Propagation & Quality L1 Aux Sync
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> flatPropTile;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> refineAuxL1;

    // Variant A: Laminar-DIS++
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> disCoarseSeed;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> disRefine;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> disConsistencyFill;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> disEdgeMedian;

    // Variant B: Laminar-CPM
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cpmCoarseSeed;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cpmJfaPropagate;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cpmConsistencyFill;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cpmMedianParabolic;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cpmMedianOnly;

    // Variant A+B Fusion: Laminar-CPM-LK
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> refineInverseLk;

    // Variant C: GPU-Optimized Kalman-DIS++ + Winner-Takes-All
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptPrepLumaGrad;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptDownsample2x;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptPatchSeed;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptPatchRedBlackProp;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptPatchKalmanUpdate12;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptDensifyFlow;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptGlobalAffineIRLS;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> koptWinnerTakesAll;

    // Stage 6: Full-Res Self-Guided Convex Upsample, UI Persistence & Global Meta
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> upsamplePack;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> globalMetaReduce;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> upsampleForward;

    bool Create(ID3D11Device* device, std::string& outError);
};

} // namespace laminar
