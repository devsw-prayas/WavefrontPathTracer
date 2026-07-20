#pragma once
#include "EnvMap.h"
#include <cuda_runtime.h>

namespace BsSLT::FlashPath::Core {

// Binary search: first index i in [0, n-1] where cdf[i] >= u.
__device__ inline int envCdfSearch(const float* __restrict__ cdf, int n, float u) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cdf[mid] < u) lo = mid + 1;
        else              hi = mid;
    }
    return lo;
}

// Lat-long (u,v) ∈ [0,1]² → unit direction.
// v=0 = north pole (+Y), v=1 = south pole (-Y). u wraps azimuth.
__device__ inline float3 uvToDir(float u, float v) {
    constexpr float PI     = 3.14159265358979323846f;
    constexpr float TWO_PI = 6.28318530717958647692f;
    float phi  = (u - 0.5f) * TWO_PI;
    float theta = v * PI;
    float sinT  = sinf(theta);
    return make_float3(sinT * cosf(phi), cosf(theta), sinT * sinf(phi));
}

// Unit direction → lat-long (u,v) ∈ [0,1]².
__device__ inline float2 dirToUV(float3 d) {
    constexpr float INV_PI     = 0.31830988618379067f;
    constexpr float INV_TWO_PI = 0.15915494309189535f;
    float u = atan2f(d.z, d.x) * INV_TWO_PI + 0.5f;
    float v = acosf(fmaxf(fminf(d.y, 1.f), -1.f)) * INV_PI;
    return make_float2(u, v);
}

// Bilinear sample of env pixel array at (u,v) ∈ [0,1]², wraps horizontally, clamps vertically.
__device__ inline float3 evalEnvMapUV(const EnvMap& env, float u, float v) {
    float fx = u * (float)env.width  - 0.5f;
    float fy = v * (float)env.height - 0.5f;
    int   x0 = (int)floorf(fx);
    int   y0 = (int)floorf(fy);
    float tx = fx - (float)x0, ty = fy - (float)y0;

    // Horizontal wrap, vertical clamp
    int W = (int)env.width, H = (int)env.height;
    int x0w = ((x0 % W) + W) % W;
    int x1w = (x0w + 1) % W;
    int y0c = max(0, min(H - 1, y0));
    int y1c = min(H - 1, y0c + 1);

    float4 s00 = env.pixels[(size_t)y0c * W + x0w];
    float4 s10 = env.pixels[(size_t)y0c * W + x1w];
    float4 s01 = env.pixels[(size_t)y1c * W + x0w];
    float4 s11 = env.pixels[(size_t)y1c * W + x1w];

    float a = (1.f - tx) * (1.f - ty), b = tx * (1.f - ty);
    float c = (1.f - tx) * ty,         d = tx * ty;
    return make_float3(
        a*s00.x + b*s10.x + c*s01.x + d*s11.x,
        a*s00.y + b*s10.y + c*s01.y + d*s11.y,
        a*s00.z + b*s10.z + c*s01.z + d*s11.z);
}

// Evaluate env map (or constant colour) at a world-space direction.
__device__ inline float3 evalEnvMap(const EnvMap& env, float3 dir) {
    if (!env.valid) return env.constColor;
    float2 uv = dirToUV(dir);
    return evalEnvMapUV(env, uv.x, uv.y);
}

// Solid-angle PDF of sampling direction dir from this env map.
// For constant env: returns 1/(2π) (uniform hemisphere, matching ConstEnvMap NEE sampling).
__device__ inline float envMapPdf(const EnvMap& env, float3 dir) {
    if (!env.valid) return 0.15915494309f; // 1/(2π)
    float2 uv  = dirToUV(dir);
    float3 col = evalEnvMapUV(env, uv.x, uv.y);
    float  lum = 0.2126f * col.x + 0.7152f * col.y + 0.0722f * col.z;
    return fmaxf(lum * env.normFactor, 0.f);
}

// Importance-sample a direction from the env map.
// u1, u2 ∈ [0,1). Returns emitted radiance, sets wi and pdf (solid-angle).
// When env.valid=false, returns {0,0,0} with pdf=0 — caller handles constant env fallback.
__device__ inline float3 sampleEnvMap(
    const EnvMap& env, float u1, float u2, float3& wi, float& pdf)
{
    if (!env.valid) { wi = make_float3(0.f, 1.f, 0.f); pdf = 0.f; return make_float3(0.f); }

    int W = (int)env.width, H = (int)env.height;

    // Select row from marginal CDF
    int row = envCdfSearch(env.marginalCDF, H, u1);
    row = min(row, H - 1);

    // Select column from conditional CDF for this row
    const float* condRow = env.conditionalCDF + (size_t)row * W;
    int col = envCdfSearch(condRow, W, u2);
    col = min(col, W - 1);

    float u = (col + 0.5f) * env.invWidth;
    float v = (row + 0.5f) * env.invHeight;

    wi = uvToDir(u, v);

    float3 emission = evalEnvMapUV(env, u, v);
    float  lum      = 0.2126f * emission.x + 0.7152f * emission.y + 0.0722f * emission.z;
    pdf             = fmaxf(lum * env.normFactor, 1e-10f);

    return emission;
}

} // namespace BsSLT::FlashPath::Core
