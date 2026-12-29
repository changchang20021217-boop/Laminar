// SPDX-License-Identifier: MPL-2.0
#include "laminar_shaders.h"

#include "cs_prep_l0.h"
#include "cs_downsample_aa.h"
#include "cs_scd_accumulate.h"
#include "cs_scd_resolve.h"

#include "cs_flat_prop_tile.h"
#include "cs_refine_aux_l1.h"

#include "cs_dis_coarse_seed.h"
#include "cs_dis_refine.h"
#include "cs_dis_consistency_fill.h"
#include "cs_dis_edge_median.h"

#include "cs_cpm_coarse_seed.h"
#include "cs_cpm_jfa_propagate.h"
#include "cs_cpm_consistency_fill.h"
#include "cs_cpm_median_parabolic.h"
#include "cs_cpm_median_only.h"

#include "cs_refine_inverse_lk.h"

#include "cs_kopt_prep_luma_grad.h"
#include "cs_kopt_downsample2x.h"
#include "cs_kopt_patch_seed.h"
#include "cs_kopt_patch_rb_prop.h"
#include "cs_kopt_patch_kalman12.h"
#include "cs_kopt_densify_flow.h"
#include "cs_kopt_global_affine.h"
#include "cs_kopt_wta.h"

#include "cs_upsample_pack.h"
#include "cs_global_meta_reduce.h"
#include "cs_upsample_forward.h"

namespace laminar {

namespace {

template <size_t N>
bool CreateCS(ID3D11Device* device, const unsigned char (&bytecode)[N],
              Microsoft::WRL::ComPtr<ID3D11ComputeShader>& outShader,
              const char* name, std::string& outError) {
    HRESULT hr = device->CreateComputeShader(bytecode, N, nullptr, outShader.ReleaseAndGetAddressOf());
    if (FAILED(hr)) {
        outError = std::string("CreateComputeShader failed for ") + name;
        return false;
    }
    return true;
}

} // namespace

bool ShaderSet::Create(ID3D11Device* device, std::string& outError) {
    if (!device) {
        outError = "Null ID3D11Device";
        return false;
    }

    if (!CreateCS(device, g_cs_prep_l0, prepL0, "CS_PrepL0", outError)) return false;
    if (!CreateCS(device, g_cs_downsample_aa, downsampleAA, "CS_DownsampleAntialiased", outError)) return false;
    if (!CreateCS(device, g_cs_scd_accumulate, scdAccumulate, "CS_ScdAccumulate", outError)) return false;
    if (!CreateCS(device, g_cs_scd_resolve, scdResolve, "CS_ScdResolve", outError)) return false;

    if (!CreateCS(device, g_cs_flat_prop_tile, flatPropTile, "CS_FlatPropTile", outError)) return false;
    if (!CreateCS(device, g_cs_refine_aux_l1, refineAuxL1, "CS_RefineAuxL1", outError)) return false;

    if (!CreateCS(device, g_cs_dis_coarse_seed, disCoarseSeed, "CS_DisCoarseSeed", outError)) return false;
    if (!CreateCS(device, g_cs_dis_refine, disRefine, "CS_DisRefine", outError)) return false;
    if (!CreateCS(device, g_cs_dis_consistency_fill, disConsistencyFill, "CS_DisConsistencyFill", outError)) return false;
    if (!CreateCS(device, g_cs_dis_edge_median, disEdgeMedian, "CS_DisEdgeMedian", outError)) return false;

    if (!CreateCS(device, g_cs_cpm_coarse_seed, cpmCoarseSeed, "CS_CpmCoarseSeed", outError)) return false;
    if (!CreateCS(device, g_cs_cpm_jfa_propagate, cpmJfaPropagate, "CS_CpmJfaPropagate", outError)) return false;
    if (!CreateCS(device, g_cs_cpm_consistency_fill, cpmConsistencyFill, "CS_CpmConsistencyFill", outError)) return false;
    if (!CreateCS(device, g_cs_cpm_median_parabolic, cpmMedianParabolic, "CS_CpmMedianParabolic", outError)) return false;
    if (!CreateCS(device, g_cs_cpm_median_only, cpmMedianOnly, "CS_CpmMedianOnly", outError)) return false;

    if (!CreateCS(device, g_cs_refine_inverse_lk, refineInverseLk, "CS_RefineInverseLK", outError)) return false;

    if (!CreateCS(device, g_cs_kopt_prep_luma_grad, koptPrepLumaGrad, "CS_KOpt_PrepLumaGrad", outError)) return false;
    if (!CreateCS(device, g_cs_kopt_downsample2x, koptDownsample2x, "CS_KOpt_Downsample2x", outError)) return false;
    if (!CreateCS(device, g_cs_kopt_patch_seed, koptPatchSeed, "CS_KOpt_PatchSeed", outError)) return false;
    if (!CreateCS(device, g_cs_kopt_patch_rb_prop, koptPatchRedBlackProp, "CS_KOpt_PatchRedBlackProp", outError)) return false;
    if (!CreateCS(device, g_cs_kopt_patch_kalman12, koptPatchKalmanUpdate12, "CS_KOpt_PatchKalmanUpdate12", outError)) return false;
    if (!CreateCS(device, g_cs_kopt_densify_flow, koptDensifyFlow, "CS_KOpt_DensifyFlow", outError)) return false;
    if (!CreateCS(device, g_cs_kopt_global_affine, koptGlobalAffineIRLS, "CS_KOpt_GlobalAffineIRLS", outError)) return false;
    if (!CreateCS(device, g_cs_kopt_wta, koptWinnerTakesAll, "CS_KOpt_WinnerTakesAll", outError)) return false;

    if (!CreateCS(device, g_cs_upsample_pack, upsamplePack, "CS_UpsamplePack", outError)) return false;
    if (!CreateCS(device, g_cs_global_meta_reduce, globalMetaReduce, "CS_GlobalMetaReduce", outError)) return false;
    if (!CreateCS(device, g_cs_upsample_forward, upsampleForward, "CS_UpsampleForward", outError)) return false;

    return true;
}

} // namespace laminar
