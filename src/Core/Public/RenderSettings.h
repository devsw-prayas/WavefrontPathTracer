#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "Tonemap.h"

namespace BsSLT::FlashPath::Core {

struct RenderSettings {
    uint32_t   width      = 1280;
    uint32_t   height     = 720;
    float3     camOrigin  = { 0.f, 0.f, 3.f };
    float3     camLookAt  = { 0.f, 0.f, 0.f };
    float      camFovY    = 45.f;
    float      lensRadius = 0.f;   // 0 = pinhole
    float      focusDist  = 1.f;
    uint32_t   spp        = 64;
    uint32_t   maxBounce  = 8;
    uint32_t   rrMinBounce = 4;  // RR starts when bounceCount > rrMinBounce; set > maxBounce to disable
    float      exposureEV  = 0.f; // display exposure in EV stops; applied as ×2^EV before output
};

} // namespace BsSLT::FlashPath::Core
