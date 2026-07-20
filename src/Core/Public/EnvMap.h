#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace BsSLT::FlashPath::Core {

struct EnvMap {
    float4*  pixels;          // W×H row-major, linear float RGBA
    float*   marginalCDF;     // H floats — cumulative row probability (sin-weighted luminance)
    float*   conditionalCDF;  // H×W floats — cumulative column probability per row
    uint32_t width;
    uint32_t height;
    float    invWidth;
    float    invHeight;
    float    normFactor;      // W*H / (totalLumSinWeighted * 2π²) — converts luminance to solid-angle PDF
    float3   constColor;      // fallback when valid=false (constant env)
    bool     valid;           // true = HDR texture loaded, false = use constColor
};

// CPU: load a Radiance HDR (.hdr / RGBE) file, build importance-sampling CDFs, upload to GPU.
EnvMap LoadEnvMap(const char* path);

// Return a trivial constant-colour env map (no allocation).
EnvMap ConstEnvMap(float3 color);

void   FreeEnvMap(EnvMap& env);

} // namespace BsSLT::FlashPath::Core
