/* SPDX-License-Identifier: MPL-2.0 */
/*
 * Project Laminar - Stable C ABI (Windows x64 / Pure D3D11 SM 5.0)
 *
 * Prebuilt laminar.dll embeds all 19 compiled SM 5.0 (cs_5_0) compute shaders
 * and links the MSVC runtime statically (/MT), so callers require no FXC, no
 * external .cso files, and no matching MSVC CRT/STL ABI.
 *
 * Authoritative Coordinate & Sign Contract:
 *   - flow_backward_texture (DXGI_FORMAT_R16G16_FLOAT, full resolution):
 *     CurrentToPrevious in SourcePixels (+X right, +Y down), MVScale = (1, 1).
 *     Curr(x, y) ~= Prev(x + mv.x, y + mv.y).
 *     Example: an object shifting RIGHT by +5 px from Prev to Curr yields mv.x = -5.0.
 *   - flow_forward_texture (DXGI_FORMAT_R16G16_FLOAT, L2 or full res if requested):
 *     PreviousToCurrent in SourcePixels: Prev(x, y) ~= Curr(x + fwd.x, y + fwd.y).
 *   - frame_meta_buffer (StructuredBuffer<laminar_frame_meta>):
 *     Element [0] holds scene_cut_flag, scd_score, global_mv_x/y, flicker_floor.
 *
 * Confidence Contract:
 *   Laminar emits no external per-pixel AuxMask/Confidence texture. Downstream
 *   consumers requiring one (e.g. R8_UNORM for DLSS NR) clear a caller-owned
 *   RTV to 1.0 on valid frames and 0.0 on first/reset frames.
 *
 * Threading & Lifetime:
 *   - Engine handles are not internally synchronized; serialize calls per handle
 *     on the owning D3D11 immediate context.
 *   - Interface pointers returned in laminar_motion_packet are borrowed from the
 *     engine handle (do NOT call Release()). They stay valid until the next
 *     laminar_initialize, laminar_shutdown, or laminar_destroy call.
 */
#ifndef LAMINAR_C_H
#define LAMINAR_C_H

#include <stdint.h>
#include <d3d11.h>

#ifndef LAMINAR_VERSION_MAJOR
#define LAMINAR_VERSION_MAJOR 0
#define LAMINAR_VERSION_MINOR 5
#define LAMINAR_VERSION_PATCH 0
#define LAMINAR_VERSION_STRING "0.5.0"
#endif

#define LAMINAR_ABI_VERSION 1u

#if defined(_WIN32)
    #if defined(LAMINAR_BUILD_SHARED)
        #define LAMINAR_API __declspec(dllexport)
    #elif defined(LAMINAR_STATIC)
        #define LAMINAR_API
    #else
        #define LAMINAR_API __declspec(dllimport)
    #endif
    #define LAMINAR_CALL __cdecl
#else
    #define LAMINAR_API __attribute__((visibility("default")))
    #define LAMINAR_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct laminar_engine laminar_engine;

/* All error codes are negative; LAMINAR_OK is always 0. */
typedef enum laminar_result {
    LAMINAR_OK                  = 0,
    LAMINAR_ERROR_INVALID_ARG   = -1,
    LAMINAR_ERROR_NOT_READY     = -2,
    LAMINAR_ERROR_GPU_FAILURE   = -3,
    LAMINAR_ERROR_OUT_OF_MEMORY = -4,
    LAMINAR_ERROR_ABI_MISMATCH  = -5
} laminar_result;

/* Solver backend variant. */
typedef enum laminar_backend {
    LAMINAR_BACKEND_DIS_PP     = 0, /* Coarse Census + Hierarchical Inverse-Compositional Gauss-Newton (DIS++) */
    LAMINAR_BACKEND_CPM        = 1, /* Split-Window Ternary Census PatchMatch/JFA + 2D Parabolic Sub-pixel */
    LAMINAR_BACKEND_CPM_LK     = 2, /* CPM backbone + Inverse-Compositional LK + Noise-Floor Lock */
    LAMINAR_BACKEND_KALMAN_DIS = 3  /* GPU-Optimized Fused Kalman-DIS++ + Winner-Takes-All */
} laminar_backend;

/* Quality / latency preset. */
typedef enum laminar_preset {
    LAMINAR_PRESET_FAST     = 0,
    LAMINAR_PRESET_BALANCED = 1,
    LAMINAR_PRESET_QUALITY  = 2
} laminar_preset;

/* Input color transfer function for perceptual compression in Feature Prep. */
typedef enum laminar_color_transfer {
    LAMINAR_TRANSFER_SDR_GAMMA  = 0, /* Standard SDR sRGB / Rec.709 gamma-encoded input */
    LAMINAR_TRANSFER_LINEAR_HDR = 1, /* Linear scRGB FP16 HDR (1.0 == 80 nits) */
    LAMINAR_TRANSFER_PQ_HDR10   = 2  /* ST.2084 PQ HDR10 input */
} laminar_color_transfer;

/* Engine initialization configuration (32 bytes, natural alignment).
 * Always initialize via laminar_default_config() or set struct_size = sizeof(laminar_config). */
typedef struct laminar_config {
    uint32_t struct_size;
    uint32_t width;                   /* Input frame width in pixels (>= 32) */
    uint32_t height;                  /* Input frame height in pixels (>= 32) */
    uint32_t backend;                 /* laminar_backend */
    uint32_t preset;                  /* laminar_preset */
    uint32_t shared_output_textures;  /* 0/1: enable D3D11_RESOURCE_MISC_SHARED_NTHANDLE */
    uint32_t output_full_res_forward; /* 0/1: compute full-resolution FlowForward */
    uint32_t enable_profiling;        /* 0/1: enable per-pass D3D11 timestamp queries */
} laminar_config;

/* Per-frame input descriptor (24 bytes, natural alignment).
 * Set struct_size = sizeof(laminar_frame_input). */
typedef struct laminar_frame_input {
    uint32_t                  struct_size;
    uint32_t                  transfer;       /* laminar_color_transfer */
    float                     sdr_white_nits; /* Reference SDR white in nits (default 203.0f for HDR) */
    uint32_t                  force_reset;    /* 0/1: reset temporal history before executing */
    ID3D11ShaderResourceView* color_srv;      /* Required non-null input color SRV */
} laminar_frame_input;

/* GPU FrameMetaBuffer element layout (20 bytes, matches HLSL FrameMeta). */
typedef struct laminar_frame_meta {
    uint32_t scene_cut_flag;
    float    scd_score;
    float    global_mv_x;
    float    global_mv_y;
    float    flicker_floor;
} laminar_frame_meta;

/* Read-only view of engine GPU outputs for the most recently executed frame (72 bytes).
 * Output pointers are borrowed from the engine handle; do NOT call Release(). */
typedef struct laminar_motion_packet {
    uint32_t                  struct_size;
    uint32_t                  flow_forward_width;
    uint32_t                  flow_forward_height;
    uint32_t                  reserved;
    uint64_t                  vram_textures_bytes;
    ID3D11Texture2D*          flow_backward_texture;
    ID3D11ShaderResourceView* flow_backward_srv;
    ID3D11Texture2D*          flow_forward_texture;
    ID3D11ShaderResourceView* flow_forward_srv;
    ID3D11Buffer*             frame_meta_buffer;
    ID3D11ShaderResourceView* frame_meta_srv;
} laminar_motion_packet;

/* Version & helper queries. */
LAMINAR_API uint32_t    LAMINAR_CALL laminar_get_abi_version(void);
LAMINAR_API void        LAMINAR_CALL laminar_get_version(uint32_t* out_major, uint32_t* out_minor, uint32_t* out_patch);
LAMINAR_API const char* LAMINAR_CALL laminar_get_version_string(void);
LAMINAR_API const char* LAMINAR_CALL laminar_result_to_string(laminar_result result);
LAMINAR_API const char* LAMINAR_CALL laminar_backend_to_string(laminar_backend backend);
LAMINAR_API const char* LAMINAR_CALL laminar_preset_to_string(laminar_preset preset);

/* Populates out_config with struct_size and default settings (CPM-LK / Balanced). */
LAMINAR_API void LAMINAR_CALL laminar_default_config(laminar_config* out_config);

/* Engine lifecycle. laminar_destroy(NULL) and laminar_shutdown(NULL) are safe no-ops. */
LAMINAR_API laminar_result LAMINAR_CALL laminar_create(laminar_engine** out_engine);
LAMINAR_API void           LAMINAR_CALL laminar_destroy(laminar_engine* engine);

LAMINAR_API laminar_result LAMINAR_CALL laminar_initialize(
    laminar_engine*       engine,
    ID3D11Device*         device,
    ID3D11DeviceContext*  context,
    const laminar_config* config);

LAMINAR_API void           LAMINAR_CALL laminar_shutdown(laminar_engine* engine);
LAMINAR_API laminar_result LAMINAR_CALL laminar_reset_history(laminar_engine* engine);

/* Executes one optical flow frame on the configured D3D11 immediate context.
 * Frame 0 (or after reset / force_reset) initializes history and emits zero flow with scene_cut_flag=1. */
LAMINAR_API laminar_result LAMINAR_CALL laminar_execute(
    laminar_engine*            engine,
    const laminar_frame_input* input);

/* Retrieves borrowed GPU output views for the most recently executed frame. */
LAMINAR_API laminar_result LAMINAR_CALL laminar_get_output_view(
    const laminar_engine*  engine,
    laminar_motion_packet* out_packet);

/* Reads back FrameMetaBuffer[0] to CPU (causes GPU sync; intended for diagnostics/tools). */
LAMINAR_API laminar_result LAMINAR_CALL laminar_readback_frame_meta(
    const laminar_engine* engine,
    laminar_frame_meta*   out_meta);

/* Pops the oldest completed GPU timing frame (requires enable_profiling=1).
 * Sets *out_available to 1 if a frame timing was popped, or 0 if none is ready yet.
 * Pass-level breakdown of the popped frame is accessible via laminar_get_gpu_timing_pass()
 * until the next laminar_pop_gpu_timing(), laminar_shutdown(), or laminar_destroy() call. */
LAMINAR_API laminar_result LAMINAR_CALL laminar_pop_gpu_timing(
    laminar_engine* engine,
    uint32_t        wait_for_completion,
    double*         out_total_ms,
    uint32_t*       out_pass_count,
    uint32_t*       out_available);

LAMINAR_API laminar_result LAMINAR_CALL laminar_get_gpu_timing_pass(
    const laminar_engine* engine,
    uint32_t              index,
    const char**          out_name,
    double*               out_ms);

/* Returns last UTF-8 error string owned by engine (never NULL; returns "" if engine is NULL). */
LAMINAR_API const char* LAMINAR_CALL laminar_get_last_error(const laminar_engine* engine);

/* Returns 1 if engine is initialized, 0 otherwise. */
LAMINAR_API uint32_t LAMINAR_CALL laminar_is_initialized(const laminar_engine* engine);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LAMINAR_C_H */
