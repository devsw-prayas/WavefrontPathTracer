#include "EnvMap.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

namespace BsSLT::FlashPath::Core {

// Load a Radiance HDR (.hdr) file in the new RLE-RGBE format.
// Returns true and fills `out` (W*H*3 floats, row-major, linear) on success.
static bool loadRGBE(const char* path, std::vector<float>& out, int& W, int& H) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;

    // Skip header lines until blank line
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        int len = (int)strlen(line);
        if (len == 0) break;
        if (line[0] == '\n') break;
        if (line[0] == '\r' && (len < 2 || line[1] == '\n')) break;
    }

    // Resolution line — standard orientation: -Y H +X W
    if (fscanf(f, "-Y %d +X %d\n", &H, &W) != 2) {
        fclose(f);
        return false;
    }

    out.resize((size_t)W * H * 3, 0.f);
    std::vector<uint8_t> scanline((size_t)4 * W);

    for (int y = 0; y < H; y++) {
        uint8_t hdr[4];
        if (fread(hdr, 1, 4, f) != 4) { fclose(f); return false; }

        if (hdr[0] == 2 && hdr[1] == 2 && (hdr[2] & 0x80) == 0) {
            // New adaptive RLE — 4 channels encoded separately
            int scanW = ((int)hdr[2] << 8) | (int)hdr[3];
            if (scanW != W) { fclose(f); return false; }

            for (int ch = 0; ch < 4; ch++) {
                int x = 0;
                while (x < W) {
                    uint8_t code;
                    if (fread(&code, 1, 1, f) != 1) { fclose(f); return false; }
                    if (code > 128) {
                        // Run of (code-128) identical values
                        int     count = code - 128;
                        uint8_t val;
                        if (fread(&val, 1, 1, f) != 1) { fclose(f); return false; }
                        for (int i = 0; i < count && x < W; i++, x++)
                            scanline[ch * W + x] = val;
                    } else {
                        // (code) literal values
                        int count = code;
                        for (int i = 0; i < count && x < W; i++, x++) {
                            uint8_t val;
                            if (fread(&val, 1, 1, f) != 1) { fclose(f); return false; }
                            scanline[ch * W + x] = val;
                        }
                    }
                }
            }
        } else {
            // Old uncompressed format — first pixel is hdr[0..3], rest interleaved
            scanline[0*W + 0] = hdr[0];
            scanline[1*W + 0] = hdr[1];
            scanline[2*W + 0] = hdr[2];
            scanline[3*W + 0] = hdr[3];
            for (int x = 1; x < W; x++) {
                uint8_t p[4];
                if (fread(p, 1, 4, f) != 4) { fclose(f); return false; }
                scanline[0*W + x] = p[0];
                scanline[1*W + x] = p[1];
                scanline[2*W + x] = p[2];
                scanline[3*W + x] = p[3];
            }
        }

        // RGBE → linear float3
        for (int x = 0; x < W; x++) {
            uint8_t r = scanline[0*W + x];
            uint8_t g = scanline[1*W + x];
            uint8_t b = scanline[2*W + x];
            uint8_t e = scanline[3*W + x];
            float scale = (e != 0) ? ldexpf(1.f, (int)e - 128 - 8) : 0.f;
            size_t base = ((size_t)y * W + x) * 3;
            out[base + 0] = r * scale;
            out[base + 1] = g * scale;
            out[base + 2] = b * scale;
        }
    }

    fclose(f);
    return true;
}

EnvMap LoadEnvMap(const char* path) {
    EnvMap env{};
    env.valid      = false;
    env.constColor = make_float3(0.f, 0.f, 0.f);

    int W, H;
    std::vector<float> pixels;
    if (!loadRGBE(path, pixels, W, H)) {
        printf("[EnvMap] Failed to load '%s'\n", path);
        return env;
    }

    env.width     = (uint32_t)W;
    env.height    = (uint32_t)H;
    env.invWidth  = 1.f / (float)W;
    env.invHeight = 1.f / (float)H;

    constexpr float PI = 3.14159265358979323846f;

    // ---- Build 2D importance-sampling CDFs ----
    // Row luminance: Σ_u lum(u,v) × sin(θ_v) — bakes solid-angle weighting into marginal.
    // Conditional CDF condCDF[v*W + u] = P(col ≤ u | row = v), normalized to [0,1].
    // Marginal CDF   margCDF[v]         = P(row ≤ v),             normalized to [0,1].

    std::vector<float> condCDF((size_t)H * W, 0.f);
    std::vector<float> margCDF(H, 0.f);
    float totalLumSin = 0.f;

    for (int v = 0; v < H; v++) {
        float theta  = (v + 0.5f) * PI * env.invHeight;
        float sinT   = sinf(theta);
        float rowSum = 0.f;

        for (int u = 0; u < W; u++) {
            size_t base = ((size_t)v * W + u) * 3;
            float  lum  = 0.2126f * pixels[base] + 0.7152f * pixels[base+1] + 0.0722f * pixels[base+2];
            rowSum += lum;
            condCDF[(size_t)v * W + u] = rowSum;
        }

        // Normalize conditional CDF to [0,1]
        if (rowSum > 0.f) {
            float inv = 1.f / rowSum;
            for (int u = 0; u < W; u++) condCDF[(size_t)v * W + u] *= inv;
        } else {
            for (int u = 0; u < W; u++) condCDF[(size_t)v * W + u] = (float)(u + 1) / (float)W;
        }

        totalLumSin += rowSum * sinT;
        margCDF[v]   = totalLumSin;  // will normalize below
    }

    // Normalize marginal CDF
    if (totalLumSin > 0.f) {
        float inv = 1.f / totalLumSin;
        for (int v = 0; v < H; v++) margCDF[v] *= inv;
    } else {
        for (int v = 0; v < H; v++) margCDF[v] = (float)(v + 1) / (float)H;
    }

    // Solid-angle PDF: p(ω) = lum(dir) × normFactor
    // Derivation: p_discrete(u,v) = lum × sinT / totalLumSin;
    //             p_image(u,v)    = p_discrete × W × H;
    //             p_solid(ω)      = p_image / (2π² × sinT) = lum × W × H / (totalLumSin × 2π²)
    env.normFactor = (totalLumSin > 0.f)
        ? (float)W * (float)H / (totalLumSin * 2.f * PI * PI)
        : 0.f;

    // ---- Upload to GPU ----
    std::vector<float4> h_pixels((size_t)W * H);
    for (size_t i = 0; i < (size_t)W * H; i++)
        h_pixels[i] = make_float4(pixels[i*3], pixels[i*3+1], pixels[i*3+2], 0.f);

    cudaMalloc(&env.pixels,         (size_t)W * H * sizeof(float4));
    cudaMalloc(&env.marginalCDF,    (size_t)H * sizeof(float));
    cudaMalloc(&env.conditionalCDF, (size_t)H * W * sizeof(float));

    cudaMemcpy(env.pixels,         h_pixels.data(), (size_t)W * H * sizeof(float4),  cudaMemcpyHostToDevice);
    cudaMemcpy(env.marginalCDF,    margCDF.data(),  (size_t)H * sizeof(float),        cudaMemcpyHostToDevice);
    cudaMemcpy(env.conditionalCDF, condCDF.data(),  (size_t)H * W * sizeof(float),    cudaMemcpyHostToDevice);

    env.valid = true;
    printf("[EnvMap] Loaded '%s' (%dx%d, normFactor=%.4e)\n", path, W, H, env.normFactor);
    return env;
}

EnvMap ConstEnvMap(float3 color) {
    EnvMap env{};
    env.valid      = false;
    env.constColor = color;
    return env;
}

void FreeEnvMap(EnvMap& env) {
    if (env.pixels)         cudaFree(env.pixels);
    if (env.marginalCDF)    cudaFree(env.marginalCDF);
    if (env.conditionalCDF) cudaFree(env.conditionalCDF);
    env = EnvMap{};
}

} // namespace BsSLT::FlashPath::Core
