// SPDX-License-Identifier: MPL-2.0
#include "laminar/laminar_c.h"
#include "laminar/laminar_engine.h"

#include <cstddef>
#include <cstring>
#include <new>
#include <string>

static_assert(LAMINAR_VERSION_MAJOR == laminar::kVersionMajor);
static_assert(LAMINAR_VERSION_MINOR == laminar::kVersionMinor);
static_assert(LAMINAR_VERSION_PATCH == laminar::kVersionPatch);

static_assert(static_cast<uint32_t>(LAMINAR_BACKEND_DIS_PP) == static_cast<uint32_t>(laminar::Backend::DisPP));
static_assert(static_cast<uint32_t>(LAMINAR_BACKEND_CPM) == static_cast<uint32_t>(laminar::Backend::Cpm));
static_assert(static_cast<uint32_t>(LAMINAR_BACKEND_CPM_LK) == static_cast<uint32_t>(laminar::Backend::CpmLk));
static_assert(static_cast<uint32_t>(LAMINAR_BACKEND_KALMAN_DIS) == static_cast<uint32_t>(laminar::Backend::KalmanDis));

static_assert(static_cast<uint32_t>(LAMINAR_PRESET_FAST) == static_cast<uint32_t>(laminar::Preset::Fast));
static_assert(static_cast<uint32_t>(LAMINAR_PRESET_BALANCED) == static_cast<uint32_t>(laminar::Preset::Balanced));
static_assert(static_cast<uint32_t>(LAMINAR_PRESET_QUALITY) == static_cast<uint32_t>(laminar::Preset::Quality));

static_assert(static_cast<uint32_t>(LAMINAR_TRANSFER_SDR_GAMMA) == static_cast<uint32_t>(laminar::ColorTransfer::SdrGamma));
static_assert(static_cast<uint32_t>(LAMINAR_TRANSFER_LINEAR_HDR) == static_cast<uint32_t>(laminar::ColorTransfer::LinearHdr));
static_assert(static_cast<uint32_t>(LAMINAR_TRANSFER_PQ_HDR10) == static_cast<uint32_t>(laminar::ColorTransfer::PqHdr10));

static_assert(sizeof(laminar_frame_meta) == sizeof(laminar::FrameMeta));
static_assert(offsetof(laminar_frame_meta, scene_cut_flag) == offsetof(laminar::FrameMeta, sceneCutFlag));
static_assert(offsetof(laminar_frame_meta, scd_score) == offsetof(laminar::FrameMeta, scdScore));
static_assert(offsetof(laminar_frame_meta, global_mv_x) == offsetof(laminar::FrameMeta, globalMvX));
static_assert(offsetof(laminar_frame_meta, global_mv_y) == offsetof(laminar::FrameMeta, globalMvY));
static_assert(offsetof(laminar_frame_meta, flicker_floor) == offsetof(laminar::FrameMeta, flickerFloor));

struct laminar_engine {
    laminar::Engine      engine;
    std::string          lastError;
    laminar::FrameTiming lastTiming;
    bool                 hasLastTiming = false;
};

namespace {

bool IsValidBackend(uint32_t v) {
    return v <= static_cast<uint32_t>(LAMINAR_BACKEND_KALMAN_DIS);
}

bool IsValidPreset(uint32_t v) {
    return v <= static_cast<uint32_t>(LAMINAR_PRESET_QUALITY);
}

bool IsValidTransfer(uint32_t v) {
    return v <= static_cast<uint32_t>(LAMINAR_TRANSFER_PQ_HDR10);
}

laminar_result Fail(laminar_engine* handle, laminar_result code, const char* msg) {
    if (handle) {
        handle->lastError = msg ? msg : "";
    }
    return code;
}

} // namespace

extern "C" {

LAMINAR_API uint32_t LAMINAR_CALL laminar_get_abi_version(void) {
    return LAMINAR_ABI_VERSION;
}

LAMINAR_API void LAMINAR_CALL laminar_get_version(uint32_t* out_major, uint32_t* out_minor, uint32_t* out_patch) {
    if (out_major) *out_major = laminar::kVersionMajor;
    if (out_minor) *out_minor = laminar::kVersionMinor;
    if (out_patch) *out_patch = laminar::kVersionPatch;
}

LAMINAR_API const char* LAMINAR_CALL laminar_get_version_string(void) {
    return laminar::kVersionString;
}

LAMINAR_API const char* LAMINAR_CALL laminar_result_to_string(laminar_result result) {
    switch (result) {
        case LAMINAR_OK:                  return "ok";
        case LAMINAR_ERROR_INVALID_ARG:   return "invalid_arg";
        case LAMINAR_ERROR_NOT_READY:     return "not_ready";
        case LAMINAR_ERROR_GPU_FAILURE:   return "gpu_failure";
        case LAMINAR_ERROR_OUT_OF_MEMORY: return "out_of_memory";
        case LAMINAR_ERROR_ABI_MISMATCH:  return "abi_mismatch";
    }
    return "unknown";
}

LAMINAR_API const char* LAMINAR_CALL laminar_backend_to_string(laminar_backend backend) {
    return laminar::BackendToString(static_cast<laminar::Backend>(backend));
}

LAMINAR_API const char* LAMINAR_CALL laminar_preset_to_string(laminar_preset preset) {
    return laminar::PresetToString(static_cast<laminar::Preset>(preset));
}

LAMINAR_API void LAMINAR_CALL laminar_default_config(laminar_config* out_config) {
    if (!out_config) {
        return;
    }
    out_config->struct_size             = sizeof(laminar_config);
    out_config->width                   = 0u;
    out_config->height                  = 0u;
    out_config->backend                 = static_cast<uint32_t>(LAMINAR_BACKEND_CPM_LK);
    out_config->preset                  = static_cast<uint32_t>(LAMINAR_PRESET_BALANCED);
    out_config->shared_output_textures  = 0u;
    out_config->output_full_res_forward = 0u;
    out_config->enable_profiling        = 0u;
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_create(laminar_engine** out_engine) {
    if (!out_engine) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    *out_engine = nullptr;
    try {
        *out_engine = new laminar_engine();
        return LAMINAR_OK;
    } catch (const std::bad_alloc&) {
        return LAMINAR_ERROR_OUT_OF_MEMORY;
    } catch (...) {
        return LAMINAR_ERROR_GPU_FAILURE;
    }
}

LAMINAR_API void LAMINAR_CALL laminar_destroy(laminar_engine* engine) {
    delete engine;
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_initialize(
    laminar_engine*       engine,
    ID3D11Device*         device,
    ID3D11DeviceContext*  context,
    const laminar_config* config) {
    if (!engine) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    engine->lastError.clear();
    engine->lastTiming = laminar::FrameTiming{};
    engine->hasLastTiming = false;

    if (!config) {
        return Fail(engine, LAMINAR_ERROR_INVALID_ARG, "Null laminar_config");
    }
    if (config->struct_size != sizeof(laminar_config)) {
        return Fail(engine, LAMINAR_ERROR_ABI_MISMATCH, "laminar_config.struct_size mismatch");
    }
    if (!device || !context) {
        return Fail(engine, LAMINAR_ERROR_INVALID_ARG, "Null D3D11 device or context");
    }
    if (!IsValidBackend(config->backend)) {
        return Fail(engine, LAMINAR_ERROR_INVALID_ARG, "Invalid laminar_backend value");
    }
    if (!IsValidPreset(config->preset)) {
        return Fail(engine, LAMINAR_ERROR_INVALID_ARG, "Invalid laminar_preset value");
    }

    try {
        laminar::Config cppCfg{};
        cppCfg.width                = config->width;
        cppCfg.height               = config->height;
        cppCfg.backend              = static_cast<laminar::Backend>(config->backend);
        cppCfg.preset               = static_cast<laminar::Preset>(config->preset);
        cppCfg.sharedOutputTextures = (config->shared_output_textures != 0u);
        cppCfg.outputFullResForward = (config->output_full_res_forward != 0u);
        cppCfg.enableProfiling      = (config->enable_profiling != 0u);

        if (!engine->engine.Initialize(device, context, cppCfg)) {
            engine->lastError = engine->engine.GetLastError();
            return LAMINAR_ERROR_GPU_FAILURE;
        }
        return LAMINAR_OK;
    } catch (const std::bad_alloc&) {
        return Fail(engine, LAMINAR_ERROR_OUT_OF_MEMORY, "Out of memory during initialize");
    } catch (const std::exception& e) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, e.what());
    } catch (...) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, "Unexpected error during initialize");
    }
}

LAMINAR_API void LAMINAR_CALL laminar_shutdown(laminar_engine* engine) {
    if (!engine) {
        return;
    }
    engine->engine.Shutdown();
    engine->lastTiming = laminar::FrameTiming{};
    engine->hasLastTiming = false;
    engine->lastError.clear();
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_reset_history(laminar_engine* engine) {
    if (!engine) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    try {
        engine->engine.ResetHistory();
        engine->lastError.clear();
        return LAMINAR_OK;
    } catch (const std::exception& e) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, e.what());
    } catch (...) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, "Unexpected error during reset_history");
    }
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_execute(
    laminar_engine*            engine,
    const laminar_frame_input* input) {
    if (!engine) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    engine->lastError.clear();
    if (!engine->engine.IsInitialized()) {
        return Fail(engine, LAMINAR_ERROR_NOT_READY, "Engine not initialized");
    }
    if (!input) {
        return Fail(engine, LAMINAR_ERROR_INVALID_ARG, "Null laminar_frame_input");
    }
    if (input->struct_size != sizeof(laminar_frame_input)) {
        return Fail(engine, LAMINAR_ERROR_ABI_MISMATCH, "laminar_frame_input.struct_size mismatch");
    }
    if (!IsValidTransfer(input->transfer)) {
        return Fail(engine, LAMINAR_ERROR_INVALID_ARG, "Invalid laminar_color_transfer value");
    }
    if (!input->color_srv) {
        return Fail(engine, LAMINAR_ERROR_INVALID_ARG, "Null input color_srv");
    }

    try {
        laminar::FrameInput cppIn{};
        cppIn.colorSrv     = input->color_srv;
        cppIn.transfer     = static_cast<laminar::ColorTransfer>(input->transfer);
        cppIn.sdrWhiteNits = input->sdr_white_nits;
        cppIn.forceReset   = (input->force_reset != 0u);

        if (!engine->engine.Execute(cppIn)) {
            engine->lastError = engine->engine.GetLastError();
            return LAMINAR_ERROR_GPU_FAILURE;
        }
        return LAMINAR_OK;
    } catch (const std::bad_alloc&) {
        return Fail(engine, LAMINAR_ERROR_OUT_OF_MEMORY, "Out of memory during execute");
    } catch (const std::exception& e) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, e.what());
    } catch (...) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, "Unexpected error during execute");
    }
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_get_output_view(
    const laminar_engine*  engine,
    laminar_motion_packet* out_packet) {
    if (!engine || !out_packet) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    std::memset(out_packet, 0, sizeof(*out_packet));
    if (!engine->engine.IsInitialized()) {
        return LAMINAR_ERROR_NOT_READY;
    }

    const laminar::MotionPacketView view = engine->engine.GetOutputView();
    out_packet->struct_size           = sizeof(laminar_motion_packet);
    out_packet->flow_forward_width    = view.flowForwardWidth;
    out_packet->flow_forward_height   = view.flowForwardHeight;
    out_packet->reserved              = 0u;
    out_packet->vram_textures_bytes   = view.vramTexturesBytes;
    out_packet->flow_backward_texture = view.flowBackwardTexture;
    out_packet->flow_backward_srv     = view.flowBackwardSrv;
    out_packet->flow_forward_texture  = view.flowForwardTexture;
    out_packet->flow_forward_srv      = view.flowForwardSrv;
    out_packet->frame_meta_buffer     = view.frameMetaBuffer;
    out_packet->frame_meta_srv        = view.frameMetaSrv;
    return LAMINAR_OK;
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_readback_frame_meta(
    const laminar_engine* engine,
    laminar_frame_meta*   out_meta) {
    if (!engine || !out_meta) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    std::memset(out_meta, 0, sizeof(*out_meta));
    if (!engine->engine.IsInitialized()) {
        return LAMINAR_ERROR_NOT_READY;
    }

    laminar::FrameMeta meta{};
    if (!engine->engine.ReadBackFrameMeta(meta)) {
        return LAMINAR_ERROR_GPU_FAILURE;
    }
    out_meta->scene_cut_flag = meta.sceneCutFlag;
    out_meta->scd_score      = meta.scdScore;
    out_meta->global_mv_x    = meta.globalMvX;
    out_meta->global_mv_y    = meta.globalMvY;
    out_meta->flicker_floor  = meta.flickerFloor;
    return LAMINAR_OK;
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_pop_gpu_timing(
    laminar_engine* engine,
    uint32_t        wait_for_completion,
    double*         out_total_ms,
    uint32_t*       out_pass_count,
    uint32_t*       out_available) {
    if (out_total_ms) *out_total_ms = 0.0;
    if (out_pass_count) *out_pass_count = 0u;
    if (out_available) *out_available = 0u;
    if (!engine) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    engine->lastError.clear();
    if (!engine->engine.IsInitialized()) {
        return Fail(engine, LAMINAR_ERROR_NOT_READY, "Engine not initialized");
    }

    try {
        laminar::FrameTiming ft{};
        if (!engine->engine.PopGpuTiming(ft, wait_for_completion != 0u)) {
            return LAMINAR_OK;
        }
        engine->lastTiming    = std::move(ft);
        engine->hasLastTiming = true;
        if (out_total_ms) *out_total_ms = engine->lastTiming.totalMs;
        if (out_pass_count) *out_pass_count = static_cast<uint32_t>(engine->lastTiming.passes.size());
        if (out_available) *out_available = 1u;
        return LAMINAR_OK;
    } catch (const std::bad_alloc&) {
        return Fail(engine, LAMINAR_ERROR_OUT_OF_MEMORY, "Out of memory while resolving GPU timing");
    } catch (const std::exception& e) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, e.what());
    } catch (...) {
        return Fail(engine, LAMINAR_ERROR_GPU_FAILURE, "Unexpected error while resolving GPU timing");
    }
}

LAMINAR_API laminar_result LAMINAR_CALL laminar_get_gpu_timing_pass(
    const laminar_engine* engine,
    uint32_t              index,
    const char**          out_name,
    double*               out_ms) {
    if (out_name) *out_name = "";
    if (out_ms) *out_ms = 0.0;
    if (!engine || !engine->hasLastTiming || index >= engine->lastTiming.passes.size()) {
        return LAMINAR_ERROR_INVALID_ARG;
    }
    const laminar::PassTiming& pass = engine->lastTiming.passes[index];
    if (out_name) *out_name = pass.name.c_str();
    if (out_ms) *out_ms = pass.ms;
    return LAMINAR_OK;
}

LAMINAR_API const char* LAMINAR_CALL laminar_get_last_error(const laminar_engine* engine) {
    if (!engine) {
        return "";
    }
    return engine->lastError.c_str();
}

LAMINAR_API uint32_t LAMINAR_CALL laminar_is_initialized(const laminar_engine* engine) {
    return (engine && engine->engine.IsInitialized()) ? 1u : 0u;
}

} // extern "C"
