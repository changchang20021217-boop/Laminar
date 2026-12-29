cmake_minimum_required(VERSION 3.20)
project(Laminar VERSION 0.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Deterministic output directory across Ninja (single-config) and MSBuild (multi-config)
set(LAMINAR_BIN_DIR "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${LAMINAR_BIN_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${cfg} "${LAMINAR_BIN_DIR}")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/lib")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/lib")
endforeach()

# Locate fxc.exe from Windows Kits
find_program(FXC_EXECUTABLE
    NAMES fxc.exe fxc
    PATHS
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.22621.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.22000.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.19041.0/x64"
)
if(NOT FXC_EXECUTABLE)
    message(FATAL_ERROR "fxc.exe not found! Install Windows 10/11 SDK.")
endif()
message(STATUS "Using FXC: ${FXC_EXECUTABLE}")

set(GENERATED_SHADER_DIR "${CMAKE_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${GENERATED_SHADER_DIR}")

set(LAMINAR_SHADER_COMMON "${CMAKE_SOURCE_DIR}/shaders/lam_common.hlsli")
set(LAMINAR_GENERATED_HEADERS "")

function(laminar_compile_cs SHADER_FILE ENTRY_POINT HEADER_NAME VAR_NAME)
    set(SRC_PATH "${CMAKE_SOURCE_DIR}/shaders/${SHADER_FILE}")
    set(OUT_HDR "${GENERATED_SHADER_DIR}/${HEADER_NAME}")
    add_custom_command(
        OUTPUT "${OUT_HDR}"
        COMMAND "${FXC_EXECUTABLE}"
            /nologo
            /T cs_5_0
            /E "${ENTRY_POINT}"
            /O3
            /WX
            /I "${CMAKE_SOURCE_DIR}/shaders"
            /Vn "${VAR_NAME}"
            /Fh "${OUT_HDR}"
            "${SRC_PATH}"
        DEPENDS "${SRC_PATH}" "${LAMINAR_SHADER_COMMON}"
        COMMENT "Compiling HLSL cs_5_0: ${SHADER_FILE} [${ENTRY_POINT}]"
        VERBATIM
    )
    list(APPEND LAMINAR_GENERATED_HEADERS "${OUT_HDR}")
    set(LAMINAR_GENERATED_HEADERS "${LAMINAR_GENERATED_HEADERS}" PARENT_SCOPE)
endfunction()

# Shared Stage 1: Feature Pyramid & 1-Frame SCD
laminar_compile_cs("lam_feature_prep.hlsl"  "CS_PrepL0"                  "cs_prep_l0.h"                 "g_cs_prep_l0")
laminar_compile_cs("lam_feature_prep.hlsl"  "CS_DownsampleAntialiased"   "cs_downsample_aa.h"           "g_cs_downsample_aa")
laminar_compile_cs("lam_feature_prep.hlsl"  "CS_ScdAccumulate"           "cs_scd_accumulate.h"          "g_cs_scd_accumulate")
laminar_compile_cs("lam_feature_prep.hlsl"  "CS_ScdResolve"              "cs_scd_resolve.h"             "g_cs_scd_resolve")

# Shared v0.2 Stage 4B/5B: Edge-Stopping Flat Propagation & Quality L1 Aux Sync
laminar_compile_cs("lam_flat_prop.hlsl"     "CS_FlatPropTile"            "cs_flat_prop_tile.h"          "g_cs_flat_prop_tile")
laminar_compile_cs("lam_flat_prop.hlsl"     "CS_RefineAuxL1"             "cs_refine_aux_l1.h"           "g_cs_refine_aux_l1")

# Variant A: Laminar-DIS++
laminar_compile_cs("lam_solver_dis.hlsl"    "CS_DisCoarseSeed"           "cs_dis_coarse_seed.h"         "g_cs_dis_coarse_seed")
laminar_compile_cs("lam_solver_dis.hlsl"    "CS_DisRefine"               "cs_dis_refine.h"              "g_cs_dis_refine")
laminar_compile_cs("lam_solver_dis.hlsl"    "CS_DisConsistencyFill"      "cs_dis_consistency_fill.h"    "g_cs_dis_consistency_fill")
laminar_compile_cs("lam_solver_dis.hlsl"    "CS_DisEdgeMedian"           "cs_dis_edge_median.h"         "g_cs_dis_edge_median")

# Variant B: Laminar-CPM
laminar_compile_cs("lam_solver_cpm.hlsl"    "CS_CpmCoarseSeed"           "cs_cpm_coarse_seed.h"         "g_cs_cpm_coarse_seed")
laminar_compile_cs("lam_solver_cpm.hlsl"    "CS_CpmJfaPropagate"         "cs_cpm_jfa_propagate.h"       "g_cs_cpm_jfa_propagate")
laminar_compile_cs("lam_solver_cpm.hlsl"    "CS_CpmConsistencyFill"      "cs_cpm_consistency_fill.h"    "g_cs_cpm_consistency_fill")
laminar_compile_cs("lam_solver_cpm.hlsl"    "CS_CpmMedianParabolic"      "cs_cpm_median_parabolic.h"    "g_cs_cpm_median_parabolic")
laminar_compile_cs("lam_solver_cpm.hlsl"    "CS_CpmMedianOnly"           "cs_cpm_median_only.h"         "g_cs_cpm_median_only")

# Variant A+B Fusion: Laminar-CPM-LK
laminar_compile_cs("lam_refine_lk.hlsl"     "CS_RefineInverseLK"         "cs_refine_inverse_lk.h"       "g_cs_refine_inverse_lk")

# Variant C: GPU-Optimized Kalman-DIS++ + Winner-Takes-All
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_PrepLumaGrad"        "cs_kopt_prep_luma_grad.h"  "g_cs_kopt_prep_luma_grad")
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_Downsample2x"        "cs_kopt_downsample2x.h"    "g_cs_kopt_downsample2x")
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_PatchSeed"           "cs_kopt_patch_seed.h"      "g_cs_kopt_patch_seed")
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_PatchRedBlackProp"   "cs_kopt_patch_rb_prop.h"   "g_cs_kopt_patch_rb_prop")
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_PatchKalmanUpdate12" "cs_kopt_patch_kalman12.h"  "g_cs_kopt_patch_kalman12")
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_DensifyFlow"         "cs_kopt_densify_flow.h"    "g_cs_kopt_densify_flow")
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_GlobalAffineIRLS"    "cs_kopt_global_affine.h"   "g_cs_kopt_global_affine")
laminar_compile_cs("lam_solver_kalman_opt.hlsl" "CS_KOpt_WinnerTakesAll"      "cs_kopt_wta.h"             "g_cs_kopt_wta")

# Shared Stage 6: Full-Res Self-Guided Convex Upsample, Static UI Persistence & Meta
laminar_compile_cs("lam_upsample_pack.hlsl" "CS_UpsamplePack"            "cs_upsample_pack.h"           "g_cs_upsample_pack")
laminar_compile_cs("lam_upsample_pack.hlsl" "CS_GlobalMetaReduce"        "cs_global_meta_reduce.h"      "g_cs_global_meta_reduce")
laminar_compile_cs("lam_upsample_pack.hlsl" "CS_UpsampleForward"         "cs_upsample_forward.h"        "g_cs_upsample_forward")

# Procedural GPU Benchmark Frame Generator
laminar_compile_cs("lam_bench_gen.hlsl"     "CS_BenchGenerateFrame"      "cs_bench_gen.h"               "g_cs_bench_gen")

add_custom_target(laminar_shaders DEPENDS ${LAMINAR_GENERATED_HEADERS})
set_source_files_properties(src/laminar_shaders.cpp PROPERTIES OBJECT_DEPENDS "${LAMINAR_GENERATED_HEADERS}")
set_source_files_properties(src/cli/main.cpp PROPERTIES OBJECT_DEPENDS "${GENERATED_SHADER_DIR}/cs_bench_gen.h")

# Core library
add_library(laminar STATIC
    src/laminar_engine.cpp
    src/laminar_shaders.cpp
    src/laminar_shaders.h
)
add_dependencies(laminar laminar_shaders)
target_include_directories(laminar
    PUBLIC
        "${CMAKE_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_SOURCE_DIR}/src"
        "${GENERATED_SHADER_DIR}"
)
target_link_libraries(laminar PUBLIC d3d11 dxgi)
target_compile_definitions(laminar PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(laminar PRIVATE /W4 /permissive- /Zc:__cplusplus)
endif()

# Headless CLI runner & GPU profiler
add_executable(laminar_cli
    src/cli/main.cpp
    src/cli/io_utils.h
    src/cli/io_utils.cpp
)
add_dependencies(laminar_cli laminar_shaders)
target_include_directories(laminar_cli PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
    "${GENERATED_SHADER_DIR}"
)
target_link_libraries(laminar_cli PRIVATE laminar d3d11 dxgi windowscodecs ole32)
target_compile_definitions(laminar_cli PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(laminar_cli PRIVATE /W4 /permissive- /Zc:__cplusplus)
endif()

# Real GPU self-verification unit tests
add_executable(laminar_tests
    tests/test_laminar_gpu.cpp
    src/cli/io_utils.h
    src/cli/io_utils.cpp
)
target_include_directories(laminar_tests PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
)
target_link_libraries(laminar_tests PRIVATE laminar d3d11 dxgi windowscodecs ole32)
target_compile_definitions(laminar_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(laminar_tests PRIVATE /W4 /permissive- /Zc:__cplusplus)
endif()

# Synthetic & Real-Video Accuracy + Performance Evaluation Harness
add_executable(laminar_eval
    src/eval/eval_main.cpp
    src/cli/io_utils.h
    src/cli/io_utils.cpp
)
target_include_directories(laminar_eval PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
)
target_link_libraries(laminar_eval PRIVATE laminar d3d11 dxgi windowscodecs ole32 mfplat mfreadwrite mfuuid)
target_compile_definitions(laminar_eval PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(laminar_eval PRIVATE /W4 /permissive- /Zc:__cplusplus)
endif()

# Shared C-ABI SDK library (laminar.dll + import lib laminar.lib, static /MT CRT, 19 embedded cs_5_0 shaders)
# Outputs to sdk_bin/ and sdk_lib/ to avoid colliding with the static archive lib/laminar.lib.
add_library(laminar_shared SHARED
    src/laminar_c.cpp
    src/laminar_engine.cpp
    src/laminar_shaders.cpp
    src/laminar_shaders.h
)
add_dependencies(laminar_shared laminar_shaders)
set_source_files_properties(src/laminar_c.cpp PROPERTIES OBJECT_DEPENDS "${LAMINAR_GENERATED_HEADERS}")
target_include_directories(laminar_shared
    PUBLIC
        "${CMAKE_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_SOURCE_DIR}/src"
        "${GENERATED_SHADER_DIR}"
)
target_link_libraries(laminar_shared PRIVATE d3d11 dxgi)
target_compile_definitions(laminar_shared PRIVATE LAMINAR_BUILD_SHARED NOMINMAX WIN32_LEAN_AND_MEAN)
set_target_properties(laminar_shared PROPERTIES
    OUTPUT_NAME "laminar"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk_bin"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk_lib"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk_lib"
)
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(laminar_shared PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/sdk_bin"
        ARCHIVE_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/sdk_lib"
        LIBRARY_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/sdk_lib"
    )
endforeach()
if(MSVC)
    set_target_properties(laminar_shared PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
    target_compile_options(laminar_shared PRIVATE /W4 /permissive- /Zc:__cplusplus)
endif()

# CMake package config & SDK install rules (component: sdk)
include(CMakePackageConfigHelpers)

configure_package_config_file(
    "${CMAKE_SOURCE_DIR}/cmake/LaminarConfig.cmake.in"
    "${CMAKE_BINARY_DIR}/cmake/LaminarConfig.cmake"
    INSTALL_DESTINATION "lib/cmake/Laminar"
)
write_basic_package_version_file(
    "${CMAKE_BINARY_DIR}/cmake/LaminarConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
)

install(TARGETS laminar_shared
    RUNTIME DESTINATION "bin" COMPONENT sdk
    ARCHIVE DESTINATION "lib" COMPONENT sdk
    LIBRARY DESTINATION "lib" COMPONENT sdk
)
install(FILES
    "${CMAKE_SOURCE_DIR}/include/laminar/laminar_c.h"
    DESTINATION "include/laminar"
    COMPONENT sdk
)
install(FILES
    "${CMAKE_BINARY_DIR}/cmake/LaminarConfig.cmake"
    "${CMAKE_BINARY_DIR}/cmake/LaminarConfigVersion.cmake"
    DESTINATION "lib/cmake/Laminar"
    COMPONENT sdk
)
install(DIRECTORY
    "${CMAKE_SOURCE_DIR}/examples/minimal_d3d11"
    DESTINATION "examples"
    COMPONENT sdk
)
install(FILES
    "${CMAKE_SOURCE_DIR}/LICENSE"
    DESTINATION "."
    COMPONENT sdk
)
install(FILES
    "${CMAKE_SOURCE_DIR}/docs/SDK_README.md"
    DESTINATION "."
    RENAME "README.md"
    COMPONENT sdk
)
