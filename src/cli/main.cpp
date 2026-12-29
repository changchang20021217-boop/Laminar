// SPDX-License-Identifier: MPL-2.0
#include "laminar/laminar_engine.h"
#include "io_utils.h"
#include "cs_bench_gen.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include <wrl/client.h>

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

namespace {

struct CliOptions {
    bool              benchMode   = false;
    bool              showVersion = false;
    laminar::Backend  backend     = laminar::Backend::CpmLk;
    laminar::Preset   preset      = laminar::Preset::Balanced;
    std::string       inputDir;
    std::string       outputPath;
    bool              dumpForward = false;
    uint32_t          width       = 1920;
    uint32_t          height      = 1080;
    uint32_t          warmup      = 20;
    uint32_t          iters       = 100;
};

void PrintUsage() {
    std::cout
        << "Project Laminar v" << laminar::kVersionString
        << " CLI (Pure D3D11 Compute Shader Optical Flow)\n\n"
        << "Mode 1 - Sequence Evaluation:\n"
        << "  laminar_cli.exe --backend <dis_pp|cpm|cpm_lk|kalman_dis> --preset <fast|balanced|quality>\n"
        << "                  --input <dir_of_pngs> --output <out_dir> [--dump-forward]\n\n"
        << "Mode 2 - Pure GPU Perf Benchmark:\n"
        << "  laminar_cli.exe --bench --backend <dis_pp|cpm|cpm_lk|kalman_dis> --preset <fast|balanced|quality>\n"
        << "                  --width <W> --height <H> --warmup <N> --iters <M> --output <timing.json>\n\n"
        << "Misc:\n"
        << "  laminar_cli.exe --version\n";
}

bool ParseBackend(const std::string& s, laminar::Backend& out) {
    if (s == "dis_pp")     { out = laminar::Backend::DisPP;     return true; }
    if (s == "cpm")        { out = laminar::Backend::Cpm;       return true; }
    if (s == "cpm_lk")     { out = laminar::Backend::CpmLk;     return true; }
    if (s == "kalman_dis") { out = laminar::Backend::KalmanDis; return true; }
    return false;
}

bool ParsePreset(const std::string& s, laminar::Preset& out) {
    if (s == "fast")     { out = laminar::Preset::Fast;     return true; }
    if (s == "balanced") { out = laminar::Preset::Balanced; return true; }
    if (s == "quality")  { out = laminar::Preset::Quality;  return true; }
    return false;
}

bool ParseUint(const char* s, uint32_t& out) {
    if (!s || *s == '\0' || *s == '-') {
        return false;
    }
    try {
        size_t pos = 0;
        unsigned long val = std::stoul(s, &pos, 10);
        if (pos != std::strlen(s) || val > 0xFFFFFFFFul) {
            return false;
        }
        out = static_cast<uint32_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseArgs(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "--help" || a == "-h") {
            PrintUsage();
            return false;
        } else if (a == "--version" || a == "-v") {
            opt.showVersion = true;
            return true;
        } else if (a == "--bench") {
            opt.benchMode = true;
        } else if (a == "--dump-forward") {
            opt.dumpForward = true;
        } else if (a == "--backend") {
            const char* v = needVal("--backend");
            if (!v || !ParseBackend(v, opt.backend)) {
                std::cerr << "Invalid --backend (expected dis_pp|cpm|cpm_lk|kalman_dis)\n";
                return false;
            }
        } else if (a == "--preset") {
            const char* v = needVal("--preset");
            if (!v || !ParsePreset(v, opt.preset)) {
                std::cerr << "Invalid --preset (expected fast|balanced|quality)\n";
                return false;
            }
        } else if (a == "--input") {
            const char* v = needVal("--input");
            if (!v) return false;
            opt.inputDir = v;
        } else if (a == "--output") {
            const char* v = needVal("--output");
            if (!v) return false;
            opt.outputPath = v;
        } else if (a == "--width") {
            const char* v = needVal("--width");
            if (!v || !ParseUint(v, opt.width)) {
                std::cerr << "Invalid --width value\n";
                return false;
            }
        } else if (a == "--height") {
            const char* v = needVal("--height");
            if (!v || !ParseUint(v, opt.height)) {
                std::cerr << "Invalid --height value\n";
                return false;
            }
        } else if (a == "--warmup") {
            const char* v = needVal("--warmup");
            if (!v || !ParseUint(v, opt.warmup)) {
                std::cerr << "Invalid --warmup value\n";
                return false;
            }
        } else if (a == "--iters") {
            const char* v = needVal("--iters");
            if (!v || !ParseUint(v, opt.iters)) {
                std::cerr << "Invalid --iters value\n";
                return false;
            }
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return false;
        }
    }

    if (opt.outputPath.empty()) {
        std::cerr << "Error: --output is required.\n";
        return false;
    }
    if (!opt.benchMode && opt.inputDir.empty()) {
        std::cerr << "Error: --input is required in sequence mode.\n";
        return false;
    }
    return true;
}

double MeanOf(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double PercentileOf(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1);
    const size_t lo  = static_cast<size_t>(idx);
    const size_t hi  = std::min(v.size() - 1, lo + 1);
    const double t   = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - t) + v[hi] * t;
}

bool WriteTimingJson(const fs::path& jsonPath,
                     laminar::Backend backend,
                     laminar::Preset preset,
                     const std::string& gpuName,
                     uint32_t width,
                     uint32_t height,
                     uint64_t vramBytes,
                     const std::vector<laminar::FrameTiming>& timings,
                     std::string& outError) {
    std::error_code ec;
    if (jsonPath.has_parent_path()) {
        fs::create_directories(jsonPath.parent_path(), ec);
    }

    std::vector<double> totals;
    totals.reserve(timings.size());

    // Aggregate per-pass timings preserving pass encounter order.
    std::vector<std::string> passOrder;
    std::map<std::string, std::vector<double>> passSamples;

    for (const auto& ft : timings) {
        if (ft.totalMs <= 0.0 && ft.passes.empty()) continue;
        totals.push_back(ft.totalMs);
        // Aggregate duplicate pass names within a single frame (e.g. multiple JFA dispatches)
        // so per-frame pass mean reflects total frame time spent in that stage name.
        std::map<std::string, double> frameStageSum;
        for (const auto& pt : ft.passes) {
            if (passSamples.find(pt.name) == passSamples.end()) {
                passOrder.push_back(pt.name);
                passSamples[pt.name] = {};
            }
            frameStageSum[pt.name] += pt.ms;
        }
        for (const auto& kv : frameStageSum) {
            passSamples[kv.first].push_back(kv.second);
        }
    }

    const double vramMb = static_cast<double>(vramBytes) / (1024.0 * 1024.0);

    std::ofstream ofs(jsonPath);
    if (!ofs) {
        outError = "Failed to write timing json: " + jsonPath.string();
        return false;
    }

    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n"
        << "  \"version\": \"" << laminar::kVersionString << "\",\n"
        << "  \"backend\": \"" << laminar::BackendToString(backend) << "\",\n"
        << "  \"preset\": \"" << laminar::PresetToString(preset) << "\",\n"
        << "  \"gpu_name\": \"" << laminar::io::JsonEscape(gpuName) << "\",\n"
        << "  \"width\": " << width << ",\n"
        << "  \"height\": " << height << ",\n"
        << "  \"frames_processed\": " << totals.size() << ",\n"
        << "  \"vram_textures_mb\": " << vramMb << ",\n"
        << "  \"total_ms_mean\": " << MeanOf(totals) << ",\n"
        << "  \"total_ms_p50\": " << PercentileOf(totals, 0.50) << ",\n"
        << "  \"total_ms_p95\": " << PercentileOf(totals, 0.95) << ",\n"
        << "  \"passes\": [\n";

    for (size_t i = 0; i < passOrder.size(); ++i) {
        const auto& name = passOrder[i];
        const auto& vec  = passSamples[name];
        ofs << "    {\"name\": \"" << laminar::io::JsonEscape(name)
            << "\", \"ms_mean\": " << MeanOf(vec)
            << ", \"ms_p50\": " << PercentileOf(vec, 0.50) << "}";
        if (i + 1 < passOrder.size()) ofs << ",";
        ofs << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

std::string Format4(size_t idx) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04zu", idx);
    return std::string(buf);
}

int RunSequenceMode(const CliOptions& opt) {
    fs::path inDir(opt.inputDir);
    if (!fs::exists(inDir) || !fs::is_directory(inDir)) {
        std::cerr << "Input directory does not exist: " << opt.inputDir << "\n";
        return 1;
    }

    std::vector<fs::path> pngFiles;
    for (const auto& entry : fs::directory_iterator(inDir)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".png") {
            pngFiles.push_back(entry.path());
        }
    }
    std::sort(pngFiles.begin(), pngFiles.end());

    if (pngFiles.size() < 2) {
        std::cerr << "Need at least 2 PNG frames in " << opt.inputDir << " (found " << pngFiles.size() << ")\n";
        return 1;
    }

    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    std::string gpuName, err;
    if (!laminar::io::CreateD3D11Device(dev.GetAddressOf(), ctx.GetAddressOf(), gpuName, err)) {
        std::cerr << "D3D11 init failed: " << err << "\n";
        return 1;
    }

    laminar::io::ImageRgba8 img0;
    if (!laminar::io::LoadPngRgba8(pngFiles[0], img0, err)) {
        std::cerr << "Failed to load frame 0: " << err << "\n";
        return 1;
    }

    laminar::Config cfg{};
    cfg.width                = img0.width;
    cfg.height               = img0.height;
    cfg.backend              = opt.backend;
    cfg.preset               = opt.preset;
    cfg.outputFullResForward = opt.dumpForward;
    cfg.enableProfiling      = true;

    laminar::Engine engine;
    if (!engine.Initialize(dev.Get(), ctx.Get(), cfg)) {
        std::cerr << "Laminar Engine::Initialize failed: " << engine.GetLastError() << "\n";
        return 1;
    }

    fs::path outDir(opt.outputPath);
    std::error_code ec;
    fs::create_directories(outDir, ec);

    std::vector<laminar::FrameTiming> allTimings;
    struct MetaRecord {
        size_t             frame;
        laminar::FrameMeta meta;
    };
    std::vector<MetaRecord> metaRecords;

    for (size_t i = 0; i < pngFiles.size(); ++i) {
        laminar::io::ImageRgba8 img;
        if (i == 0) {
            img = std::move(img0);
        } else {
            if (!laminar::io::LoadPngRgba8(pngFiles[i], img, err)) {
                std::cerr << "Failed loading " << pngFiles[i] << ": " << err << "\n";
                return 1;
            }
            if (img.width != cfg.width || img.height != cfg.height) {
                std::cerr << "Frame dimension mismatch at " << pngFiles[i] << "\n";
                return 1;
            }
        }

        ComPtr<ID3D11Texture2D> frameTex;
        ComPtr<ID3D11ShaderResourceView> frameSrv;
        if (!laminar::io::CreateTextureFromRgba8(dev.Get(), img.width, img.height, img.pixels.data(),
                                                 frameTex.GetAddressOf(), frameSrv.GetAddressOf(), err)) {
            std::cerr << "Upload failed: " << err << "\n";
            return 1;
        }

        laminar::FrameInput input{};
        input.colorSrv = frameSrv.Get();
        input.transfer = laminar::ColorTransfer::SdrGamma;
        if (!engine.Execute(input)) {
            std::cerr << "Engine::Execute failed at frame " << i << ": " << engine.GetLastError() << "\n";
            return 1;
        }

        // Frame 0 initializes temporal history; frames 1..N-1 emit flow + meta outputs.
        if (i >= 1) {
            auto view = engine.GetOutputView();

            laminar::io::FlowImage flowBwd;
            if (!laminar::io::ReadbackFlowR16G16F(dev.Get(), ctx.Get(), view.flowBackwardTexture, flowBwd, err)) {
                std::cerr << "ReadbackFlow failed: " << err << "\n";
                return 1;
            }
            fs::path bwdPath = outDir / ("flow_bwd_" + Format4(i) + ".flo");
            if (!laminar::io::WriteFlo(bwdPath, flowBwd.width, flowBwd.height, flowBwd.data.data(), err)) {
                std::cerr << err << "\n";
                return 1;
            }

            if (opt.dumpForward) {
                laminar::io::FlowImage flowFwd;
                if (!laminar::io::ReadbackFlowR16G16F(dev.Get(), ctx.Get(), view.flowForwardTexture, flowFwd, err)) {
                    std::cerr << "ReadbackFlowForward failed: " << err << "\n";
                    return 1;
                }
                fs::path fwdPath = outDir / ("flow_fwd_" + Format4(i) + ".flo");
                if (!laminar::io::WriteFlo(fwdPath, flowFwd.width, flowFwd.height, flowFwd.data.data(), err)) {
                    std::cerr << err << "\n";
                    return 1;
                }
            }

            laminar::FrameMeta meta{};
            engine.ReadBackFrameMeta(meta);
            metaRecords.push_back({i, meta});
        }
    }

    auto flushed = engine.FlushGpuTimings();
    // Skip frame 0 timing (init pass) so reported timing matches steady-state flow frames 1..N-1.
    for (size_t i = 1; i < flushed.size(); ++i) {
        allTimings.push_back(std::move(flushed[i]));
    }

    {
        std::ofstream mfs(outDir / "meta.json");
        mfs << std::fixed << std::setprecision(5);
        mfs << "[\n";
        for (size_t i = 0; i < metaRecords.size(); ++i) {
            const auto& r = metaRecords[i];
            mfs << "  {\"frame\": " << r.frame
                << ", \"scene_cut\": " << r.meta.sceneCutFlag
                << ", \"scd_score\": " << r.meta.scdScore
                << ", \"global_mv_x\": " << r.meta.globalMvX
                << ", \"global_mv_y\": " << r.meta.globalMvY
                << ", \"flicker_floor\": " << r.meta.flickerFloor << "}";
            if (i + 1 < metaRecords.size()) mfs << ",";
            mfs << "\n";
        }
        mfs << "]\n";
    }

    auto view = engine.GetOutputView();
    if (!WriteTimingJson(outDir / "timing.json", cfg.backend, cfg.preset, gpuName,
                         cfg.width, cfg.height, view.vramTexturesBytes, allTimings, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    std::cout << "[Laminar] Sequence complete: " << (pngFiles.size() - 1)
              << " flow frames (" << cfg.width << "x" << cfg.height
              << ", " << laminar::BackendToString(cfg.backend)
              << "/" << laminar::PresetToString(cfg.preset) << ") -> " << outDir.string() << "\n";
    return 0;
}

struct alignas(16) CBBenchGen {
    uint32_t dims[2];
    uint32_t frameIndex;
    uint32_t pad0;
};

int RunBenchMode(const CliOptions& opt) {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    std::string gpuName, err;
    if (!laminar::io::CreateD3D11Device(dev.GetAddressOf(), ctx.GetAddressOf(), gpuName, err)) {
        std::cerr << "D3D11 init failed: " << err << "\n";
        return 1;
    }

    ComPtr<ID3D11ComputeShader> genCs;
    if (FAILED(dev->CreateComputeShader(g_cs_bench_gen, sizeof(g_cs_bench_gen), nullptr, genCs.GetAddressOf()))) {
        std::cerr << "CreateComputeShader(CS_BenchGenerateFrame) failed\n";
        return 1;
    }

    D3D11_TEXTURE2D_DESC td{};
    td.Width            = opt.width;
    td.Height           = opt.height;
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_DEFAULT;
    td.BindFlags        = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

    ComPtr<ID3D11Texture2D> synthTex;
    ComPtr<ID3D11ShaderResourceView> synthSrv;
    ComPtr<ID3D11UnorderedAccessView> synthUav;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, synthTex.GetAddressOf())) ||
        FAILED(dev->CreateShaderResourceView(synthTex.Get(), nullptr, synthSrv.GetAddressOf())) ||
        FAILED(dev->CreateUnorderedAccessView(synthTex.Get(), nullptr, synthUav.GetAddressOf()))) {
        std::cerr << "Failed creating synthetic GPU benchmark frame texture\n";
        return 1;
    }

    D3D11_BUFFER_DESC cbd{};
    cbd.ByteWidth      = sizeof(CBBenchGen);
    cbd.Usage          = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
    cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ComPtr<ID3D11Buffer> genCb;
    if (FAILED(dev->CreateBuffer(&cbd, nullptr, genCb.GetAddressOf()))) {
        std::cerr << "Failed creating bench CB\n";
        return 1;
    }

    laminar::Config cfg{};
    cfg.width                = opt.width;
    cfg.height               = opt.height;
    cfg.backend              = opt.backend;
    cfg.preset               = opt.preset;
    cfg.outputFullResForward = opt.dumpForward;
    cfg.enableProfiling      = true;

    laminar::Engine engine;
    if (!engine.Initialize(dev.Get(), ctx.Get(), cfg)) {
        std::cerr << "Laminar Engine::Initialize failed: " << engine.GetLastError() << "\n";
        return 1;
    }

    auto generateFrame = [&](uint32_t frameIdx) {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(ctx->Map(genCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            CBBenchGen cb{};
            cb.dims[0]    = opt.width;
            cb.dims[1]    = opt.height;
            cb.frameIndex = frameIdx;
            std::memcpy(mapped.pData, &cb, sizeof(cb));
            ctx->Unmap(genCb.Get(), 0);
        }
        ID3D11ShaderResourceView*  nullSrvs[1] = {};
        ID3D11UnorderedAccessView* nullUavs[1] = {};
        ID3D11UnorderedAccessView* uav = synthUav.Get();
        ID3D11Buffer* cbPtr = genCb.Get();

        ctx->CSSetShaderResources(0, 1, nullSrvs);
        ctx->CSSetShader(genCs.Get(), nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, &cbPtr);
        ctx->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
        ctx->Dispatch((opt.width + 15u) / 16u, (opt.height + 15u) / 16u, 1u);
        ctx->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);
    };

    laminar::FrameInput input{};
    input.colorSrv = synthSrv.Get();
    input.transfer = laminar::ColorTransfer::SdrGamma;

    const uint32_t totalWarmup = std::max(opt.warmup, 2u);
    for (uint32_t i = 0; i < totalWarmup; ++i) {
        generateFrame(i);
        if (!engine.Execute(input)) {
            std::cerr << "Warmup Execute failed: " << engine.GetLastError() << "\n";
            return 1;
        }
    }
    // Discard warmup timings cleanly.
    (void)engine.FlushGpuTimings();

    std::vector<laminar::FrameTiming> timed;
    timed.reserve(opt.iters);

    for (uint32_t i = 0; i < opt.iters; ++i) {
        generateFrame(totalWarmup + i);
        if (!engine.Execute(input)) {
            std::cerr << "Bench Execute failed: " << engine.GetLastError() << "\n";
            return 1;
        }
        // Submit each frame cleanly so WDDM command-buffer splits never straddle a single frame's timestamps.
        ctx->Flush();
        laminar::FrameTiming ft;
        while (engine.PopGpuTiming(ft, false)) {
            timed.push_back(std::move(ft));
        }
    }

    auto tail = engine.FlushGpuTimings();
    for (auto& ft : tail) {
        timed.push_back(std::move(ft));
    }

    auto view = engine.GetOutputView();
    if (!WriteTimingJson(fs::path(opt.outputPath), cfg.backend, cfg.preset, gpuName,
                         cfg.width, cfg.height, view.vramTexturesBytes, timed, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    std::vector<double> totals;
    for (const auto& t : timed) totals.push_back(t.totalMs);
    std::cout << std::fixed << std::setprecision(3)
              << "[Laminar Bench] " << gpuName
              << " | " << laminar::BackendToString(cfg.backend)
              << "/" << laminar::PresetToString(cfg.preset)
              << " | " << cfg.width << "x" << cfg.height
              << " | mean=" << MeanOf(totals) << " ms"
              << " p50=" << PercentileOf(totals, 0.50) << " ms"
              << " p95=" << PercentileOf(totals, 0.95) << " ms"
              << " | VRAM=" << (double(view.vramTexturesBytes) / (1024.0 * 1024.0)) << " MB\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opt{};
    if (!ParseArgs(argc, argv, opt)) {
        return 1;
    }
    if (opt.showVersion) {
        std::cout << "Laminar " << laminar::kVersionString << "\n";
        return 0;
    }
    return opt.benchMode ? RunBenchMode(opt) : RunSequenceMode(opt);
}
