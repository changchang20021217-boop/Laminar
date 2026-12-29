// SPDX-License-Identifier: MPL-2.0
// Comprehensive Accuracy, GPU Latency & Real-Video Benchmark Harness for Project Laminar
// Compares DIS++, CPM-LK, Kalman-DIS++ (Ref / No-WTA / +WTA), and Kalman-DIS++ (Optimized v2)

#include "laminar/laminar_engine.h"
#include "cli/io_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <wrl/client.h>

#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

namespace {

inline uint8_t ClampU8(float v) {
    return static_cast<uint8_t>(std::clamp(v * 255.0f, 0.0f, 255.0f));
}

inline float Hash2D(int ix, int iy, uint32_t salt) {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iy) * 668265263u + salt * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return float(h & 0x00FFFFFFu) / float(0x01000000u);
}

inline float ValueNoise2D(float x, float y, uint32_t salt) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    float fx = x - float(ix);
    float fy = y - float(iy);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float a = Hash2D(ix,     iy,     salt);
    float b = Hash2D(ix + 1, iy,     salt);
    float c = Hash2D(ix,     iy + 1, salt);
    float d = Hash2D(ix + 1, iy + 1, salt);
    return (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + d * fx) * fy;
}

inline float Fbm2D(float x, float y, uint32_t salt) {
    float v = 0.0f;
    v += 0.45f * ValueNoise2D(x * 0.018f, y * 0.018f, salt + 1u);
    v += 0.30f * ValueNoise2D(x * 0.055f, y * 0.055f, salt + 17u);
    v += 0.16f * ValueNoise2D(x * 0.140f, y * 0.140f, salt + 43u);
    v += 0.09f * ValueNoise2D(x * 0.310f, y * 0.310f, salt + 89u);
    return v;
}

inline void EvalBackgroundRGB(float x, float y, float brightScale, float& r, float& g, float& b) {
    float n1 = Fbm2D(x, y, 11u);
    float n2 = Fbm2D(x + 317.3f, y - 193.7f, 67u);
    float n3 = Fbm2D(x * 1.3f - 83.1f, y * 1.3f + 41.9f, 131u);

    // Rich non-periodic architectural + natural multi-frequency color texture
    float gridX = std::sin(x * 0.031f + n1 * 4.5f);
    float gridY = std::cos(y * 0.027f + n2 * 4.2f);
    float detail = 0.5f + 0.5f * gridX * gridY;

    r = (0.14f + 0.52f * n1 + 0.20f * detail + 0.12f * n3) * brightScale;
    g = (0.16f + 0.48f * n2 + 0.22f * (1.0f - detail) + 0.12f * n1) * brightScale;
    b = (0.18f + 0.50f * n3 + 0.18f * detail + 0.12f * n2) * brightScale;
}

inline void EvalObjectRGB(float lx, float ly, uint32_t objSalt, float brightScale, float& r, float& g, float& b) {
    float n1 = Fbm2D(lx * 1.4f, ly * 1.4f, objSalt);
    float n2 = Fbm2D(lx * 2.1f + 50.0f, ly * 2.1f - 30.0f, objSalt + 59u);
    float stripe = 0.5f + 0.5f * std::sin(lx * 0.18f + ly * 0.12f + n1 * 3.0f);
    if (objSalt == 300u) {
        // Warm orange/gold textured object
        r = (0.45f + 0.40f * n1 + 0.12f * stripe) * brightScale;
        g = (0.22f + 0.38f * n2 + 0.12f * stripe) * brightScale;
        b = (0.10f + 0.24f * (1.0f - n1)) * brightScale;
    } else if (objSalt == 500u) {
        // Cool cyan/blue textured object
        r = (0.12f + 0.26f * n2) * brightScale;
        g = (0.35f + 0.42f * n1 + 0.12f * stripe) * brightScale;
        b = (0.48f + 0.38f * (1.0f - n2) + 0.10f * stripe) * brightScale;
    } else {
        // High-contrast crimson/white striped thin bar
        r = (0.50f + 0.38f * n1 + 0.10f * stripe) * brightScale;
        g = (0.15f + 0.35f * stripe + 0.20f * n2) * brightScale;
        b = (0.20f + 0.30f * n2 + 0.20f * stripe) * brightScale;
    }
}

// Fast Box-Muller Gaussian noise
inline float GaussianNoise(uint32_t idx, uint32_t frameSeed) {
    uint32_t s1 = idx * 747796405u + frameSeed * 2891336453u + 1u;
    uint32_t s2 = idx * 1597334677u + frameSeed * 3812015801u + 17u;
    auto h = [](uint32_t x) -> float {
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        return std::max(1e-6f, float(x & 0x00FFFFFFu) / float(0x01000000u));
    };
    float u1 = h(s1);
    float u2 = h(s2);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

struct SynthFrame {
    std::vector<uint8_t> rgba;
    std::vector<float>   gtFlowBwd; // CurrentToPrevious (vx, vy)
};

enum class SceneId {
    S1_PanFastBlock = 1,
    S2_ZoomRotDualCross = 2,
    S3_ThinBar48px = 3,
    S4_LowLightNoise = 4,
    S5_StaticHudPan = 5
};

const char* SceneName(SceneId id) {
    switch (id) {
        case SceneId::S1_PanFastBlock:     return "S1_Pan_FastBlock";
        case SceneId::S2_ZoomRotDualCross: return "S2_ZoomRot_DualCross";
        case SceneId::S3_ThinBar48px:      return "S3_ThinBar_48px";
        case SceneId::S4_LowLightNoise:    return "S4_LowLight_Noise045";
        case SceneId::S5_StaticHudPan:     return "S5_StaticHUD_Pan";
    }
    return "Unknown";
}

// Analytical CurrentToPrevious mapping:
// World point W_t(x,y) is rendered at pixel (x,y) in frame t.
// In frame t-1, that same world point appeared at pixel (px, py), so GT FlowBackward = (px - x, py - y).
void GenerateSyntheticSequence(SceneId scene, uint32_t W, uint32_t H, uint32_t numFrames,
                               std::vector<SynthFrame>& outFrames) {
    outFrames.resize(numFrames);
    const float cx = 0.5f * float(W);
    const float cy = 0.5f * float(H);

    const float brightScale = (scene == SceneId::S4_LowLightNoise) ? 0.52f : 1.0f;
    const float noiseSigma  = (scene == SceneId::S4_LowLightNoise) ? 0.045f : 0.0f;

    // Background inverse transform: given pixel (x,y) at frame t -> world coords (wx, wy),
    // and forward transform: given world coords (wx, wy) at frame t-1 -> pixel (px, py).
    auto bgPixelToWorld = [&](float x, float y, int t, float& wx, float& wy) {
        if (scene == SceneId::S1_PanFastBlock) {
            // Camera pans right (+6.5, -2.5) -> image content shifts (-6.5, +2.5) per frame
            wx = x + 6.5f * float(t);
            wy = y - 2.5f * float(t);
        } else if (scene == SceneId::S2_ZoomRotDualCross) {
            // Zoom 1.008^t + rotation 0.55 deg/frame + slight pan
            float scale = std::pow(1.008f, float(t));
            float ang   = 0.0096f * float(t); // ~0.55 deg/frame
            float ca = std::cos(-ang), sa = std::sin(-ang);
            float dx = (x - cx) / scale;
            float dy = (y - cy) / scale;
            wx = cx + ca * dx - sa * dy + 2.5f * float(t);
            wy = cy + sa * dx + ca * dy - 1.2f * float(t);
        } else if (scene == SceneId::S3_ThinBar48px) {
            wx = x + 4.0f * float(t);
            wy = y - 1.5f * float(t);
        } else if (scene == SceneId::S4_LowLightNoise) {
            wx = x + 5.0f * float(t);
            wy = y - 2.0f * float(t);
        } else { // S5_StaticHudPan
            wx = x + 10.0f * float(t);
            wy = y - 3.0f * float(t);
        }
    };

    auto bgWorldToPixel = [&](float wx, float wy, int t, float& px, float& py) {
        if (scene == SceneId::S1_PanFastBlock) {
            px = wx - 6.5f * float(t);
            py = wy + 2.5f * float(t);
        } else if (scene == SceneId::S2_ZoomRotDualCross) {
            float scale = std::pow(1.008f, float(t));
            float ang   = 0.0096f * float(t);
            float ca = std::cos(ang), sa = std::sin(ang);
            float dx = wx - 2.5f * float(t) - cx;
            float dy = wy + 1.2f * float(t) - cy;
            px = cx + scale * (ca * dx - sa * dy);
            py = cy + scale * (sa * dx + ca * dy);
        } else if (scene == SceneId::S3_ThinBar48px) {
            px = wx - 4.0f * float(t);
            py = wy + 1.5f * float(t);
        } else if (scene == SceneId::S4_LowLightNoise) {
            px = wx - 5.0f * float(t);
            py = wy + 2.0f * float(t);
        } else {
            px = wx - 10.0f * float(t);
            py = wy + 3.0f * float(t);
        }
    };

    for (uint32_t t = 0; t < numFrames; ++t) {
        auto& fr = outFrames[t];
        fr.rgba.resize(size_t(W) * size_t(H) * 4u);
        fr.gtFlowBwd.resize(size_t(W) * size_t(H) * 2u, 0.0f);

        // Foreground object positions at frame t
        const float ft = float(t);
        // S1 / S4 block
        float b1x = 520.0f + 14.0f * ft, b1y = 480.0f - 7.0f * ft;
        float b1w = 260.0f, b1h = 180.0f;
        float b1vx = 14.0f, b1vy = -7.0f;
        if (scene == SceneId::S4_LowLightNoise) {
            b1x = 560.0f + 11.0f * ft; b1y = 460.0f - 5.0f * ft;
            b1vx = 11.0f; b1vy = -5.0f;
        }

        // S2 dual crossing blocks
        float d1x = 680.0f + 12.0f * ft, d1y = 420.0f + 4.0f * ft;
        float d2x = 1040.0f - 11.0f * ft, d2y = 480.0f - 3.0f * ft;
        float dw = 220.0f, dh = 150.0f;

        // S3 48px thin bar sweeping horizontally
        float barX = 620.0f + 15.0f * ft;
        float barY = 180.0f;
        float barW = 48.0f, barH = 720.0f;

        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                float fx = float(x), fy = float(y);
                float r = 0.0f, g = 0.0f, b = 0.0f;
                float uBwd = 0.0f, vBwd = 0.0f;

                // 1. Background
                float wx, wy, px, py;
                bgPixelToWorld(fx, fy, int(t), wx, wy);
                EvalBackgroundRGB(wx, wy, brightScale, r, g, b);
                if (t > 0) {
                    bgWorldToPixel(wx, wy, int(t) - 1, px, py);
                    uBwd = px - fx;
                    vBwd = py - fy;
                }

                // 2. Foreground rigid objects (painter's order)
                if (scene == SceneId::S1_PanFastBlock || scene == SceneId::S4_LowLightNoise) {
                    if (fx >= b1x && fx < b1x + b1w && fy >= b1y && fy < b1y + b1h) {
                        EvalObjectRGB(fx - b1x, fy - b1y, 300u, brightScale, r, g, b);
                        uBwd = -b1vx;
                        vBwd = -b1vy;
                    }
                } else if (scene == SceneId::S2_ZoomRotDualCross) {
                    if (fx >= d2x && fx < d2x + dw && fy >= d2y && fy < d2y + dh) {
                        EvalObjectRGB(fx - d2x, fy - d2y, 500u, brightScale, r, g, b);
                        uBwd = 11.0f;
                        vBwd = 3.0f;
                    }
                    if (fx >= d1x && fx < d1x + dw && fy >= d1y && fy < d1y + dh) {
                        EvalObjectRGB(fx - d1x, fy - d1y, 300u, brightScale, r, g, b);
                        uBwd = -12.0f;
                        vBwd = -4.0f;
                    }
                } else if (scene == SceneId::S3_ThinBar48px) {
                    if (fx >= barX && fx < barX + barW && fy >= barY && fy < barY + barH) {
                        EvalObjectRGB(fx - barX, fy - barY, 700u, brightScale, r, g, b);
                        uBwd = -15.0f;
                        vBwd = 0.0f;
                    }
                } else if (scene == SceneId::S5_StaticHudPan) {
                    // Static minimap top-right + bottom HUD bar + center crosshair
                    bool inMinimap = (x >= W - 300u && x < W - 40u && y >= 40u && y < 240u);
                    bool inBar     = (x >= 640u && x < 1280u && y >= H - 100u && y < H - 30u);
                    bool inCross   = ((std::abs(int(x) - int(W / 2)) <= 18 && std::abs(int(y) - int(H / 2)) <= 2) ||
                                      (std::abs(int(y) - int(H / 2)) <= 18 && std::abs(int(x) - int(W / 2)) <= 2));
                    if (inMinimap) {
                        bool border = (x < W - 294u || x >= W - 46u || y < 46u || y >= 234u);
                        r = border ? 0.90f : 0.12f;
                        g = border ? 0.85f : 0.18f + 0.20f * float((x + y) % 32u) / 32.0f;
                        b = border ? 0.30f : 0.26f;
                        uBwd = 0.0f; vBwd = 0.0f;
                    } else if (inBar) {
                        bool fill = (x < 1050u && y >= H - 82u && y < H - 48u);
                        r = fill ? 0.85f : 0.15f;
                        g = fill ? 0.22f : 0.16f;
                        b = fill ? 0.20f : 0.20f;
                        uBwd = 0.0f; vBwd = 0.0f;
                    } else if (inCross) {
                        r = 0.95f; g = 0.98f; b = 0.25f;
                        uBwd = 0.0f; vBwd = 0.0f;
                    }
                }

                // 3. Sensor noise (S4)
                if (noiseSigma > 0.0f) {
                    uint32_t pidx = y * W + x;
                    r += GaussianNoise(pidx * 3u + 0u, t + 11u) * noiseSigma;
                    g += GaussianNoise(pidx * 3u + 1u, t + 23u) * noiseSigma;
                    b += GaussianNoise(pidx * 3u + 2u, t + 37u) * noiseSigma;
                }

                size_t o = (size_t(y) * W + x) * 4u;
                fr.rgba[o + 0] = ClampU8(r);
                fr.rgba[o + 1] = ClampU8(g);
                fr.rgba[o + 2] = ClampU8(b);
                fr.rgba[o + 3] = 255u;

                size_t fo = (size_t(y) * W + x) * 2u;
                fr.gtFlowBwd[fo + 0] = uBwd;
                fr.gtFlowBwd[fo + 1] = vBwd;
            }
        }
    }
}

struct EvalStats {
    double epeMean     = 0.0;
    double outlier2px  = 0.0; // %
    double bndP50      = 0.0;
    double bndP95      = 0.0;
    double warpPsnrDb  = 0.0;
    double warpL1      = 0.0;
    double gpuMsP50    = 0.0;
    double gpuMsMean   = 0.0;
    double vramMb      = 0.0;
    double meanSpeed   = 0.0;
};

double PercentileOf(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * double(v.size() - 1);
    size_t lo = size_t(idx);
    size_t hi = std::min(v.size() - 1, lo + 1);
    double t = idx - double(lo);
    return v[lo] * (1.0 - t) + v[hi] * t;
}

void SampleRgbaBilinear(const std::vector<uint8_t>& img, uint32_t W, uint32_t H, float x, float y,
                        float& r, float& g, float& b) {
    float cx = std::clamp(x, 0.0f, float(W - 1));
    float cy = std::clamp(y, 0.0f, float(H - 1));
    int x0 = int(std::floor(cx));
    int y0 = int(std::floor(cy));
    int x1 = std::min(int(W - 1), x0 + 1);
    int y1 = std::min(int(H - 1), y0 + 1);
    float fx = cx - float(x0);
    float fy = cy - float(y0);

    auto get = [&](int px, int py, int c) -> float {
        return float(img[(size_t(py) * W + size_t(px)) * 4u + size_t(c)]) * (1.0f / 255.0f);
    };
    auto interp = [&](int c) -> float {
        float a = get(x0, y0, c) * (1.0f - fx) + get(x1, y0, c) * fx;
        float b2 = get(x0, y1, c) * (1.0f - fx) + get(x1, y1, c) * fx;
        return a * (1.0f - fy) + b2 * fy;
    };
    r = interp(0);
    g = interp(1);
    b = interp(2);
}

void ComputeWarpMetrics(const std::vector<uint8_t>& prevRgba, const std::vector<uint8_t>& currRgba,
                        const std::vector<float>& flowBwd, uint32_t W, uint32_t H,
                        double& outPsnrDb, double& outL1, double& outMeanSpeed) {
    const uint32_t margin = 16u;
    double mseSum = 0.0;
    double l1Sum  = 0.0;
    double spdSum = 0.0;
    size_t cnt = 0;

    for (uint32_t y = margin; y < H - margin; ++y) {
        for (uint32_t x = margin; x < W - margin; ++x) {
            size_t fi = (size_t(y) * W + x) * 2u;
            float u = flowBwd[fi + 0];
            float v = flowBwd[fi + 1];
            float wx = float(x) + u;
            float wy = float(y) + v;
            if (wx < 0.0f || wy < 0.0f || wx > float(W - 1) || wy > float(H - 1)) continue;

            float pr, pg, pb;
            SampleRgbaBilinear(prevRgba, W, H, wx, wy, pr, pg, pb);
            size_t ci = (size_t(y) * W + x) * 4u;
            float cr = float(currRgba[ci + 0]) * (1.0f / 255.0f);
            float cg = float(currRgba[ci + 1]) * (1.0f / 255.0f);
            float cb = float(currRgba[ci + 2]) * (1.0f / 255.0f);

            float dr = cr - pr, dg = cg - pg, db = cb - pb;
            mseSum += (dr * dr + dg * dg + db * db) / 3.0;
            l1Sum  += (std::abs(dr) + std::abs(dg) + std::abs(db)) / 3.0;
            spdSum += std::sqrt(u * u + v * v);
            cnt++;
        }
    }
    if (cnt == 0) { outPsnrDb = 0.0; outL1 = 1.0; outMeanSpeed = 0.0; return; }
    double mse = mseSum / double(cnt);
    outPsnrDb    = (mse > 1e-12) ? (10.0 * std::log10(1.0 / mse)) : 99.0;
    outL1        = l1Sum / double(cnt);
    outMeanSpeed = spdSum / double(cnt);
}

void ComputeGtMetrics(const std::vector<float>& pred, const std::vector<float>& gt,
                      uint32_t W, uint32_t H,
                      double& epeSum, size_t& epeCnt, size_t& out2Cnt,
                      std::vector<double>& bndErrors) {
    const uint32_t margin = 16u;
    // Detect GT motion discontinuity mask (||grad F_gt|| > 1.5 px), dilated by +/-5 px
    std::vector<uint8_t> edge(size_t(W) * size_t(H), 0u);
    for (uint32_t y = margin; y < H - margin; ++y) {
        for (uint32_t x = margin; x < W - margin; ++x) {
            size_t i  = (size_t(y) * W + x) * 2u;
            size_t ix = (size_t(y) * W + (x + 1u)) * 2u;
            size_t iy = (size_t(y + 1u) * W + x) * 2u;
            float dx = std::abs(gt[ix] - gt[i]) + std::abs(gt[ix + 1] - gt[i + 1]);
            float dy = std::abs(gt[iy] - gt[i]) + std::abs(gt[iy + 1] - gt[i + 1]);
            if (dx > 1.5f || dy > 1.5f) {
                edge[size_t(y) * W + x] = 1u;
            }
        }
    }
    // Box dilate +/-5 px (separable)
    std::vector<uint8_t> dilX(size_t(W) * size_t(H), 0u);
    std::vector<uint8_t> dilY(size_t(W) * size_t(H), 0u);
    const int rad = 5;
    for (uint32_t y = margin; y < H - margin; ++y) {
        int run = 0;
        for (uint32_t x = margin; x < W - margin; ++x) {
            if (edge[size_t(y) * W + x]) run = rad + 1;
            if (run > 0) { dilX[size_t(y) * W + x] = 1u; run--; }
        }
        run = 0;
        for (int x = int(W - margin) - 1; x >= int(margin); --x) {
            if (edge[size_t(y) * W + size_t(x)]) run = rad + 1;
            if (run > 0) { dilX[size_t(y) * W + size_t(x)] = 1u; run--; }
        }
    }
    for (uint32_t x = margin; x < W - margin; ++x) {
        int run = 0;
        for (uint32_t y = margin; y < H - margin; ++y) {
            if (dilX[size_t(y) * W + x]) run = rad + 1;
            if (run > 0) { dilY[size_t(y) * W + x] = 1u; run--; }
        }
        run = 0;
        for (int y = int(H - margin) - 1; y >= int(margin); --y) {
            if (dilX[size_t(y) * W + x]) run = rad + 1;
            if (run > 0) { dilY[size_t(y) * W + x] = 1u; run--; }
        }
    }

    for (uint32_t y = margin; y < H - margin; ++y) {
        for (uint32_t x = margin; x < W - margin; ++x) {
            size_t fi = (size_t(y) * W + x) * 2u;
            float du = pred[fi + 0] - gt[fi + 0];
            float dv = pred[fi + 1] - gt[fi + 1];
            double err = std::sqrt(double(du) * du + double(dv) * dv);
            epeSum += err;
            epeCnt++;
            if (err > 2.0) out2Cnt++;
            if (dilY[size_t(y) * W + x]) {
                bndErrors.push_back(err);
            }
        }
    }
}

// Save EPE error heatmap PNG (0 px = dark navy, 2 px = cyan/green, 6 px = yellow, 12+ px = bright red/white)
void SaveEpeHeatmapPng(const fs::path& path, const std::vector<float>& pred, const std::vector<float>& gt,
                       uint32_t W, uint32_t H, uint32_t roiX, uint32_t roiY, uint32_t roiW, uint32_t roiH) {
    std::vector<uint8_t> rgba(size_t(roiW) * size_t(roiH) * 4u);
    for (uint32_t y = 0; y < roiH; ++y) {
        for (uint32_t x = 0; x < roiW; ++x) {
            uint32_t sx = std::min(W - 1u, roiX + x);
            uint32_t sy = std::min(H - 1u, roiY + y);
            size_t fi = (size_t(sy) * W + sx) * 2u;
            float du = pred[fi + 0] - gt[fi + 0];
            float dv = pred[fi + 1] - gt[fi + 1];
            float e = std::sqrt(du * du + dv * dv);
            float t = std::clamp(e / 10.0f, 0.0f, 1.0f);
            // Inferno-like palette
            float r = std::clamp(t * 2.2f, 0.0f, 1.0f);
            float g = std::clamp((t - 0.35f) * 1.8f, 0.0f, 1.0f);
            float b = std::clamp(0.25f + 0.6f * std::sin(t * 3.14159f) - 0.3f * t, 0.0f, 1.0f);
            if (e < 0.5f) { r *= 0.4f; g *= 0.4f; b = 0.15f + 0.2f * (e / 0.5f); }
            size_t o = (size_t(y) * roiW + x) * 4u;
            rgba[o + 0] = ClampU8(r);
            rgba[o + 1] = ClampU8(g);
            rgba[o + 2] = ClampU8(b);
            rgba[o + 3] = 255u;
        }
    }
    std::string err;
    laminar::io::SavePngRgba8(path, roiW, roiH, rgba.data(), err);
}

// Decode up to maxFrames RGBA8 frames from a real video via Windows Media Foundation
bool DecodeVideoFramesMF(const std::wstring& videoPath, uint32_t skipFrames, uint32_t maxFrames,
                         uint32_t& outW, uint32_t& outH, std::vector<std::vector<uint8_t>>& outFrames,
                         std::string& outErr) {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    HRESULT hr = MFStartup(MF_VERSION);
    if (FAILED(hr)) { outErr = "MFStartup failed"; return false; }

    ComPtr<IMFAttributes> attrs;
    MFCreateAttributes(attrs.GetAddressOf(), 1);
    attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);

    ComPtr<IMFSourceReader> reader;
    hr = MFCreateSourceReaderFromURL(videoPath.c_str(), attrs.Get(), reader.GetAddressOf());
    if (FAILED(hr)) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "MFCreateSourceReaderFromURL failed (hr=0x%08X)", unsigned(hr));
        MFShutdown();
        outErr = buf;
        return false;
    }

    ComPtr<IMFMediaType> outType;
    MFCreateMediaType(outType.GetAddressOf());
    outType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    outType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    hr = reader->SetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), nullptr, outType.Get());
    if (FAILED(hr)) {
        MFShutdown();
        outErr = "SetCurrentMediaType(RGB32) failed";
        return false;
    }

    ComPtr<IMFMediaType> curType;
    reader->GetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), curType.GetAddressOf());
    UINT32 w = 0, h = 0;
    MFGetAttributeSize(curType.Get(), MF_MT_FRAME_SIZE, &w, &h);
    LONG stride = 0;
    if (FAILED(curType->GetUINT32(MF_MT_DEFAULT_STRIDE, reinterpret_cast<UINT32*>(&stride)))) {
        stride = LONG(w * 4);
    }
    outW = w;
    outH = h;
    outFrames.clear();

    uint32_t decoded = 0;
    while (outFrames.size() < maxFrames) {
        DWORD streamIdx = 0, flags = 0;
        LONGLONG ts = 0;
        ComPtr<IMFSample> sample;
        hr = reader->ReadSample(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), 0, &streamIdx, &flags, &ts, sample.GetAddressOf());
        if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) break;
        if (!sample) continue;

        if (decoded < skipFrames) {
            decoded++;
            continue;
        }
        decoded++;

        ComPtr<IMFMediaBuffer> buf;
        hr = sample->ConvertToContiguousBuffer(buf.GetAddressOf());
        if (FAILED(hr)) continue;

        BYTE* data = nullptr;
        DWORD maxLen = 0, curLen = 0;
        hr = buf->Lock(&data, &maxLen, &curLen);
        if (FAILED(hr)) continue;

        std::vector<uint8_t> rgba(size_t(w) * size_t(h) * 4u);
        int absStride = std::abs(int(stride));
        bool bottomUp = (stride < 0);
        for (uint32_t y = 0; y < h; ++y) {
            const BYTE* srcRow = bottomUp ? (data + size_t(h - 1u - y) * size_t(absStride))
                                          : (data + size_t(y) * size_t(absStride));
            uint8_t* dstRow = rgba.data() + size_t(y) * size_t(w) * 4u;
            for (uint32_t x = 0; x < w; ++x) {
                dstRow[x * 4u + 0u] = srcRow[x * 4u + 2u]; // R
                dstRow[x * 4u + 1u] = srcRow[x * 4u + 1u]; // G
                dstRow[x * 4u + 2u] = srcRow[x * 4u + 0u]; // B
                dstRow[x * 4u + 3u] = 255u;
            }
        }
        buf->Unlock();
        outFrames.push_back(std::move(rgba));
    }

    MFShutdown();
    return outFrames.size() >= 2;
}

struct MethodSpec {
    std::string      label;
    laminar::Backend backend;
    laminar::Preset  preset;
};

EvalStats EvaluateSynthetic(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                            const MethodSpec& m, uint32_t W, uint32_t H,
                            const std::vector<SynthFrame>& seq,
                            const fs::path& saveHeatmapPath = {}) {
    laminar::Config cfg{};
    cfg.width           = W;
    cfg.height          = H;
    cfg.backend         = m.backend;
    cfg.preset          = m.preset;
    cfg.enableProfiling = true;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) {
        std::cerr << "Init failed for " << m.label << ": " << engine.GetLastError() << "\n";
        return {};
    }

    double epeSum = 0.0;
    size_t epeCnt = 0, out2Cnt = 0;
    std::vector<double> bndErrors;
    double psnrSum = 0.0, l1Sum = 0.0, spdSum = 0.0;
    size_t evalFrames = 0;
    std::string err;

    // Pre-upload textures so upload time doesn't pollute GPU pipeline
    std::vector<ComPtr<ID3D11Texture2D>> texs(seq.size());
    std::vector<ComPtr<ID3D11ShaderResourceView>> srvs(seq.size());
    for (size_t i = 0; i < seq.size(); ++i) {
        laminar::io::CreateTextureFromRgba8(dev, W, H, seq[i].rgba.data(),
                                            texs[i].GetAddressOf(), srvs[i].GetAddressOf(), err);
    }

    const size_t startEval = (seq.size() > 4) ? (seq.size() - 3) : 1;
    for (size_t i = 0; i < seq.size(); ++i) {
        laminar::FrameInput inp{};
        inp.colorSrv = srvs[i].Get();
        inp.transfer = laminar::ColorTransfer::SdrGamma;
        engine.Execute(inp);

        if (i >= startEval) {
            auto view = engine.GetOutputView();
            laminar::io::FlowImage flow;
            laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, flow, err);

            ComputeGtMetrics(flow.data, seq[i].gtFlowBwd, W, H, epeSum, epeCnt, out2Cnt, bndErrors);
            double psnr = 0.0, l1 = 0.0, spd = 0.0;
            ComputeWarpMetrics(seq[i - 1].rgba, seq[i].rgba, flow.data, W, H, psnr, l1, spd);
            psnrSum += psnr; l1Sum += l1; spdSum += spd;
            evalFrames++;

            if (!saveHeatmapPath.empty() && i == seq.size() - 1) {
                SaveEpeHeatmapPng(saveHeatmapPath, flow.data, seq[i].gtFlowBwd, W, H, 450, 180, 560, 560);
            }
        }
    }

    auto timings = engine.FlushGpuTimings();
    std::vector<double> gpuMs;
    for (size_t i = 1; i < timings.size(); ++i) {
        if (timings[i].totalMs > 0.0) gpuMs.push_back(timings[i].totalMs);
    }

    EvalStats st{};
    st.epeMean    = (epeCnt > 0) ? (epeSum / double(epeCnt)) : 0.0;
    st.outlier2px = (epeCnt > 0) ? (100.0 * double(out2Cnt) / double(epeCnt)) : 0.0;
    st.bndP50     = PercentileOf(bndErrors, 0.50);
    st.bndP95     = PercentileOf(bndErrors, 0.95);
    st.warpPsnrDb = (evalFrames > 0) ? (psnrSum / double(evalFrames)) : 0.0;
    st.warpL1     = (evalFrames > 0) ? (l1Sum / double(evalFrames)) : 0.0;
    st.meanSpeed  = (evalFrames > 0) ? (spdSum / double(evalFrames)) : 0.0;
    st.gpuMsP50   = PercentileOf(gpuMs, 0.50);
    st.gpuMsMean  = gpuMs.empty() ? 0.0 : (std::accumulate(gpuMs.begin(), gpuMs.end(), 0.0) / double(gpuMs.size()));
    st.vramMb     = double(engine.GetOutputView().vramTexturesBytes) / (1024.0 * 1024.0);
    return st;
}

EvalStats EvaluateRealVideo(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                            const MethodSpec& m, uint32_t W, uint32_t H,
                            const std::vector<std::vector<uint8_t>>& frames) {
    laminar::Config cfg{};
    cfg.width           = W;
    cfg.height          = H;
    cfg.backend         = m.backend;
    cfg.preset          = m.preset;
    cfg.enableProfiling = true;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) {
        std::cerr << "Init failed for " << m.label << ": " << engine.GetLastError() << "\n";
        return {};
    }

    std::string err;
    std::vector<ComPtr<ID3D11Texture2D>> texs(frames.size());
    std::vector<ComPtr<ID3D11ShaderResourceView>> srvs(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        laminar::io::CreateTextureFromRgba8(dev, W, H, frames[i].data(),
                                            texs[i].GetAddressOf(), srvs[i].GetAddressOf(), err);
    }

    double psnrSum = 0.0, l1Sum = 0.0, spdSum = 0.0;
    size_t evalCnt = 0;

    for (size_t i = 0; i < frames.size(); ++i) {
        laminar::FrameInput inp{};
        inp.colorSrv = srvs[i].Get();
        inp.transfer = laminar::ColorTransfer::SdrGamma;
        engine.Execute(inp);

        if (i >= 2) {
            auto view = engine.GetOutputView();
            laminar::io::FlowImage flow;
            laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, flow, err);
            double psnr = 0.0, l1 = 0.0, spd = 0.0;
            ComputeWarpMetrics(frames[i - 1], frames[i], flow.data, W, H, psnr, l1, spd);
            psnrSum += psnr; l1Sum += l1; spdSum += spd;
            evalCnt++;
        }
    }

    auto timings = engine.FlushGpuTimings();
    std::vector<double> gpuMs;
    for (size_t i = 2; i < timings.size(); ++i) {
        if (timings[i].totalMs > 0.0) gpuMs.push_back(timings[i].totalMs);
    }

    EvalStats st{};
    st.warpPsnrDb = (evalCnt > 0) ? (psnrSum / double(evalCnt)) : 0.0;
    st.warpL1     = (evalCnt > 0) ? (l1Sum / double(evalCnt)) : 0.0;
    st.meanSpeed  = (evalCnt > 0) ? (spdSum / double(evalCnt)) : 0.0;
    st.gpuMsP50   = PercentileOf(gpuMs, 0.50);
    st.gpuMsMean  = gpuMs.empty() ? 0.0 : (std::accumulate(gpuMs.begin(), gpuMs.end(), 0.0) / double(gpuMs.size()));
    st.vramMb     = double(engine.GetOutputView().vramTexturesBytes) / (1024.0 * 1024.0);
    return st;
}

} // namespace

int main(int argc, char** argv) {
    bool runSynth = true;
    bool runOptOnly = false;
    std::wstring videoPath;
    uint32_t videoSkip = 60;
    uint32_t videoFrames = 30;
    fs::path visDir;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--no-synth") {
            runSynth = false;
        } else if (a == "--fast-methods") {
            runOptOnly = true;
        } else if (a == "--video" && i + 1 < argc) {
            std::string vp = argv[++i];
            int len = MultiByteToWideChar(CP_ACP, 0, vp.c_str(), -1, nullptr, 0);
            videoPath.resize(size_t(len - 1));
            MultiByteToWideChar(CP_ACP, 0, vp.c_str(), -1, videoPath.data(), len);
        } else if (a == "--skip" && i + 1 < argc) {
            videoSkip = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--frames" && i + 1 < argc) {
            videoFrames = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--vis-dir" && i + 1 < argc) {
            visDir = argv[++i];
        }
    }

    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    std::string gpuName, err;
    if (!laminar::io::CreateD3D11Device(dev.GetAddressOf(), ctx.GetAddressOf(), gpuName, err)) {
        std::cerr << "D3D11 init failed: " << err << "\n";
        return 1;
    }
    std::cout << "=== Project Laminar Optical Flow Benchmark | GPU: " << gpuName << " ===\n\n";

    std::vector<MethodSpec> methods = {
        {"DIS++ (Laminar Bal)",  laminar::Backend::DisPP,     laminar::Preset::Balanced},
        {"DIS++ (Laminar Qual)", laminar::Backend::DisPP,     laminar::Preset::Quality},
        {"CPM-LK (Laminar Qual)",laminar::Backend::CpmLk,     laminar::Preset::Quality},
        {"Kalman-DIS++ Fast",    laminar::Backend::KalmanDis, laminar::Preset::Fast},
        {"Kalman-DIS++ Bal",     laminar::Backend::KalmanDis, laminar::Preset::Balanced},
        {"Kalman-DIS++ Qual",    laminar::Backend::KalmanDis, laminar::Preset::Quality},
    };
    if (runOptOnly) {
        methods = {
            {"DIS++ (Laminar Bal)",  laminar::Backend::DisPP,     laminar::Preset::Balanced},
            {"DIS++ (Laminar Qual)", laminar::Backend::DisPP,     laminar::Preset::Quality},
            {"Kalman-DIS++ Fast",    laminar::Backend::KalmanDis, laminar::Preset::Fast},
            {"Kalman-DIS++ Bal",     laminar::Backend::KalmanDis, laminar::Preset::Balanced},
        };
    }

    if (runSynth) {
        const uint32_t W = 1920, H = 1080, N = 8;
        const std::vector<SceneId> scenes = {
            SceneId::S1_PanFastBlock,
            SceneId::S2_ZoomRotDualCross,
            SceneId::S3_ThinBar48px,
            SceneId::S4_LowLightNoise,
            SceneId::S5_StaticHudPan,
        };

        std::cout << std::left
                  << std::setw(22) << "Scene"
                  << std::setw(23) << "Method"
                  << std::right
                  << std::setw(9)  << "GPU p50"
                  << std::setw(9)  << "VRAM MB"
                  << std::setw(9)  << "EPE(px)"
                  << std::setw(9)  << ">2px(%)"
                  << std::setw(10) << "Bnd p50"
                  << std::setw(10) << "Bnd p95"
                  << std::setw(10) << "PSNR(dB)" << "\n";
        std::cout << std::string(111, '-') << "\n";

        for (SceneId sid : scenes) {
            std::vector<SynthFrame> seq;
            GenerateSyntheticSequence(sid, W, H, N, seq);

            for (const auto& m : methods) {
                fs::path hmPath;
                if (!visDir.empty() && (sid == SceneId::S1_PanFastBlock || sid == SceneId::S3_ThinBar48px)) {
                    std::string tag = m.label;
                    for (char& c : tag) if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
                    hmPath = visDir / (std::string(SceneName(sid)) + "_" + tag + ".png");
                }
                EvalStats st = EvaluateSynthetic(dev.Get(), ctx.Get(), m, W, H, seq, hmPath);
                std::cout << std::left
                          << std::setw(22) << SceneName(sid)
                          << std::setw(23) << m.label
                          << std::right << std::fixed
                          << std::setw(8)  << std::setprecision(2) << st.gpuMsP50 << " "
                          << std::setw(8)  << std::setprecision(1) << st.vramMb << " "
                          << std::setw(8)  << std::setprecision(4) << st.epeMean << " "
                          << std::setw(8)  << std::setprecision(2) << st.outlier2px << " "
                          << std::setw(9)  << std::setprecision(2) << st.bndP50 << " "
                          << std::setw(9)  << std::setprecision(2) << st.bndP95 << " "
                          << std::setw(9)  << std::setprecision(2) << st.warpPsnrDb << "\n";
            }
            std::cout << std::string(111, '-') << "\n";
        }
    }

    if (!videoPath.empty()) {
        uint32_t vw = 0, vh = 0;
        std::vector<std::vector<uint8_t>> vframes;
        if (!DecodeVideoFramesMF(videoPath, videoSkip, videoFrames, vw, vh, vframes, err)) {
            std::cerr << "Video decode failed: " << err << "\n";
            return 1;
        }
        std::cout << "\n=== Real Video Benchmark (" << vw << "x" << vh << ", " << vframes.size() << " frames) ===\n";
        std::cout << std::left
                  << std::setw(24) << "Method"
                  << std::right
                  << std::setw(10) << "GPU p50"
                  << std::setw(9)  << "FPS"
                  << std::setw(9)  << "VRAM MB"
                  << std::setw(11) << "Warp PSNR"
                  << std::setw(10) << "Warp L1"
                  << std::setw(10) << "Avg Spd" << "\n";
        std::cout << std::string(83, '-') << "\n";
        for (const auto& m : methods) {
            EvalStats st = EvaluateRealVideo(dev.Get(), ctx.Get(), m, vw, vh, vframes);
            double fps = (st.gpuMsP50 > 1e-3) ? (1000.0 / st.gpuMsP50) : 0.0;
            std::cout << std::left << std::setw(24) << m.label
                      << std::right << std::fixed
                      << std::setw(9)  << std::setprecision(2) << st.gpuMsP50 << " "
                      << std::setw(8)  << std::setprecision(1) << fps << " "
                      << std::setw(8)  << std::setprecision(1) << st.vramMb << " "
                      << std::setw(10) << std::setprecision(2) << st.warpPsnrDb << " "
                      << std::setw(9)  << std::setprecision(4) << st.warpL1 << " "
                      << std::setw(9)  << std::setprecision(2) << st.meanSpeed << "\n";
        }
    }

    return 0;
}
