#pragma once
#include "CornellGeometry.h"
#include "Illuminants.h"
#include "JohnsonChristy.h"
#include "MaterialDesc.h"
#include "Medium.h"
#include <vector>
#include <cmath>

namespace BsSLT::FlashPath {

enum class CornellVariant : uint8_t {
    Base, GlassSphere, ConductorSphere, Dispersion, RoughnessRamp, TwoLights
};

struct SceneDesc {
    const char*              name;
    const char*              rgbPath;
    CornellVariant           variant;
    std::vector<MaterialDesc> mats;
    float3                   envColor = {0.f, 0.f, 0.f};

    // Participating media: media[i] is 1-indexed as medium (i+1); index 0 = vacuum.
    // defaultMediumIdx seeds every primary ray (e.g. 1 = camera starts inside media[0]'s fog).
    std::vector<Core::Medium> media;
    uint8_t                   defaultMediumIdx = 0;

    // Custom geometry escape hatch: when customTris is non-empty, rgbRender uses these
    // vectors directly instead of regenerating geometry from `variant` via buildCornellGeometry.
    // Fill via the low-level cornellAppendTri/cornellAppendQuad/appendCornellSphere helpers.
    std::vector<float3>        customPos;
    std::vector<float3>        customNorms;
    std::vector<NXB::Triangle> customTris;
    std::vector<uint16_t>      customMatIds;
};

// Shared geometry builder — fills CPU vectors from a CornellVariant.
// Mat IDs: 0=white, 1=red, 2=green, 3=light1; sphere(s) start at 4; TwoLights light2=4.
inline void buildCornellGeometry(
    CornellVariant               variant,
    std::vector<float3>&         pos,
    std::vector<float3>&         norms,
    std::vector<NXB::Triangle>&  tris,
    std::vector<uint16_t>&       matIds)
{
    Core::appendCornellWalls(pos, norms, tris, matIds, 0, 0, 0, 1, 2);

    if (variant == CornellVariant::TwoLights) {
        Core::appendCornellLight(pos, norms, tris, matIds, 3, -0.38f, -0.22f, 0.20f, 0.20f, Core::CORNELL_LIGHT_Y);
        Core::appendCornellLight(pos, norms, tris, matIds, 4,  0.38f,  0.22f, 0.20f, 0.20f, Core::CORNELL_LIGHT_Y);
    } else {
        Core::appendCornellLight(pos, norms, tris, matIds, 3);
    }

    constexpr float SY = -0.55f, SZ = -0.12f, SR = 0.45f;
    switch (variant) {
        case CornellVariant::GlassSphere:
        case CornellVariant::ConductorSphere:
        case CornellVariant::Dispersion:
            Core::appendCornellSphere(pos, norms, tris, matIds, {0.f, SY, SZ}, SR, 4);
            break;
        case CornellVariant::RoughnessRamp: {
            constexpr float xs[5] = {-0.72f, -0.36f, 0.f, 0.36f, 0.72f};
            for (int i = 0; i < 5; ++i)
                Core::appendCornellSphere(pos, norms, tris, matIds, {xs[i], -0.84f, -0.12f}, 0.16f, uint16_t(4 + i));
            break;
        }
        default: break;
    }
}

// ── Spectrum functors ─────────────────────────────────────────────────────────

inline float gaussSpectrum(float lam, float peak, float sigma, float base, float amp) {
    float x = (lam - peak) / sigma;
    return base + amp * expf(-0.5f * x * x);
}

// ── Scene table ───────────────────────────────────────────────────────────────

inline std::vector<SceneDesc> allCornellScenes() {
    using namespace Core;
    using MD = MaterialDesc;
    using MT = MaterialDesc::Type;

    // ── Common material factories ─────────────────────────────────────────────
    auto mWhite = []() -> MD {
        return { MT::Lambertian,
            [](float) { return CORNELL_ALBEDO_WHITE; },
            1.f, 0.f,
            { {CORNELL_ALBEDO_WHITE, CORNELL_ALBEDO_WHITE, CORNELL_ALBEDO_WHITE}, 0.f, 1.f, RGB::MaterialType::Lambertian }};
    };
    auto mRed = []() -> MD {
        return { MT::Lambertian,
            [](float lam) { return gaussSpectrum(lam, CORNELL_RED_PEAK, CORNELL_RED_SIGMA, CORNELL_RED_BASE, CORNELL_RED_AMP); },
            1.f, 0.f,
            { {CORNELL_RED_R, CORNELL_RED_G, CORNELL_RED_B}, 0.f, 1.f, RGB::MaterialType::Lambertian }};
    };
    auto mGreen = []() -> MD {
        return { MT::Lambertian,
            [](float lam) { return gaussSpectrum(lam, CORNELL_GREEN_PEAK, CORNELL_GREEN_SIGMA, CORNELL_GREEN_BASE, CORNELL_GREEN_AMP); },
            1.f, 0.f,
            { {CORNELL_GREEN_R, CORNELL_GREEN_G, CORNELL_GREEN_B}, 0.f, 1.f, RGB::MaterialType::Lambertian }};
    };
    auto mLight = []() -> MD {
        return { MT::Emissive,
            [](float lam) { return Core::planckian(lam, 6500.f); },
            1.f, 0.f,
            { {CORNELL_EMIT_R, CORNELL_EMIT_G, CORNELL_EMIT_B}, 0.f, 1.f, RGB::MaterialType::Emissive }};
    };
    auto mGold = [](float rough) -> MD {
        float nR, nG, nB, kR, kG, kB;
        Core::JohnsonChristy::goldJCRGB(nR, nG, nB, kR, kG, kB);
        return { MT::GGX,
            [](float lam) { return Core::JohnsonChristy::goldJCF0(lam); },
            1.f, rough,
            { {nR, nG, nB}, rough, 1.f, RGB::MaterialType::GGX, 0u, {}, {kR, kG, kB} }};
    };
    auto walls = [&]() { return std::vector<MD>{ mWhite(), mRed(), mGreen(), mLight() }; };

    std::vector<SceneDesc> scenes;

    // 1 — Cornell Base: Lambertian indirect, color bleed, NEE baseline
    scenes.push_back({ "cornell_base",
        "tests/rgb_cornell_base.ppm",
        CornellVariant::Base, walls() });

    // 2 — Cornell Glass: refraction, TIR, caustics (BK7 crown glass, n≈1.517)
    {
        auto mats = walls();
        mats.push_back({ MT::Dielectric,
            [](float) { return 1.f; },
            1.f, 0.f,
            { {1.f, 1.f, 1.f}, 0.f, 1.517f, RGB::MaterialType::Dielectric }});
        scenes.push_back({ "cornell_glass",
            "tests/rgb_cornell_glass.ppm",
            CornellVariant::GlassSphere, std::move(mats) });
    }

    // 3 — Cornell Conductor: GGX gold sphere, roughness 0.05
    {
        auto mats = walls();
        mats.push_back(mGold(0.05f));
        scenes.push_back({ "cornell_conductor",
            "tests/rgb_cornell_conductor.ppm",
            CornellVariant::ConductorSphere, std::move(mats) });
    }

    // 4 — Cornell Dispersion: F2 flint glass, flat IOR 1.62 (mean of F2 Sellmeier across visible)
    {
        auto mats = walls();
        mats.push_back({ MT::Dielectric,
            [](float) { return 1.f; },
            1.f, 0.f,
            { {1.f, 1.f, 1.f}, 0.f, 1.62f, RGB::MaterialType::Dielectric }});
        scenes.push_back({ "cornell_dispersion",
            "tests/rgb_cornell_dispersion.ppm",
            CornellVariant::Dispersion, std::move(mats) });
    }

    // 5 — Cornell Roughness: 5 gold GGX spheres, roughness ramp 0.02 → 0.90
    {
        auto mats = walls();
        for (float r : {0.02f, 0.15f, 0.35f, 0.60f, 0.90f})
            mats.push_back(mGold(r));
        scenes.push_back({ "cornell_roughness",
            "tests/rgb_cornell_roughness.ppm",
            CornellVariant::RoughnessRamp, std::move(mats) });
    }

    // 6 — Cornell Two Lights: multi-emitter NEE, warm + cool mixing
    //     mat3 = cool/neutral light, mat4 = warm-tilted second light
    {
        auto mats = walls();
        mats.push_back({ MT::Emissive,
            [](float lam) { return Core::planckian(lam, 3000.f); },
            1.f, 0.f,
            { {CORNELL_EMIT_R * 0.6f, CORNELL_EMIT_G * 0.5f, CORNELL_EMIT_B * 0.35f}, 0.f, 1.f, RGB::MaterialType::Emissive }});
        scenes.push_back({ "cornell_two_lights",
            "tests/rgb_cornell_two_lights.ppm",
            CornellVariant::TwoLights, std::move(mats) });
    }

    return scenes;
}

} // namespace BsSLT::FlashPath
