#pragma once
// Four atmospheric demo scenes, each a complex multi-object composition soaked in
// volumetric fog rather than a single-concept feature demo: a nested-glass crystal
// cluster, a Menger-sponge monolith lit through its own holes, a cluster of varied
// metals, and a multi-slit god-ray sanctuary with a glass object bending one beam.
// Each scene builds its own geometry directly (via SceneDesc::customPos/customNorms/
// customTris/customMatIds) instead of going through the CornellVariant enum, and
// returns its own tailored RenderSettings.
#include "CornellScenes.h"
#include "RenderSettings.h"
#include <vector>

namespace BsSLT::FlashPath {

struct DemoScene {
    SceneDesc            scene;
    Core::RenderSettings settings;
};

// Shared dark, near-neutral wall/floor material used by all four scenes so the
// geometry, light shafts, and fog carry the composition instead of Cornell-box color.
inline MaterialDesc darkWallMat() {
    using MD = MaterialDesc;
    using MT = MaterialDesc::Type;
    return MD{ MT::Lambertian, [](float) { return 0.07f; }, 1.f, 0.f,
        { {0.06f, 0.065f, 0.08f}, 0.f, 1.f, RGB::MaterialType::Lambertian } };
}

// 1 — Crystal cluster: six glass/gem shapes of varying IOR and roughness clustered
// asymmetrically, two of them true nested pairs (small gem fully enclosed in a larger
// shell — exercises the depth-2 nested-dielectric fix). A single warm key light through
// cool-tinted fog casts overlapping caustics and refracted shafts across the group.
inline DemoScene crystalClusterScene() {
    using namespace Core;
    using MD = MaterialDesc;
    using MT = MaterialDesc::Type;

    std::vector<float3>        pos, norms;
    std::vector<NXB::Triangle> tris;
    std::vector<uint16_t>      matIds;

    appendOpenFloor(pos, norms, tris, matIds, 0, 0, 2.5f, -1.f, 2.5f, true);

    cornellAppendQuad(pos, norms, tris, matIds,
        {-0.05f, 1.3f, -1.4f}, {0.35f, 1.3f, -1.4f},
        {0.35f, 1.3f, -1.05f}, {-0.05f, 1.3f, -1.05f},
        {0.f, -1.f, 0.f}, 1); // key light

    appendCornellSphere(pos, norms, tris, matIds, {0.f, -0.3f, -0.6f}, 0.5f, 2);       // A host
    appendCornellSphere(pos, norms, tris, matIds, {0.05f, -0.25f, -0.65f}, 0.16f, 3);  // A inner gem
    appendCornellSphere(pos, norms, tris, matIds, {1.1f, -0.5f, -0.3f}, 0.3f, 4);      // B standalone
    appendCornellSphere(pos, norms, tris, matIds, {-1.0f, -0.55f, -0.25f}, 0.25f, 5);  // C standalone
    appendCornellSphere(pos, norms, tris, matIds, {-0.4f, -0.6f, 0.3f}, 0.32f, 6);     // D host
    appendCornellSphere(pos, norms, tris, matIds, {-0.35f, -0.55f, 0.32f}, 0.11f, 7);  // D inner gem
    appendCornellSphere(pos, norms, tris, matIds, {0.6f, -0.8f, 0.35f}, 0.16f, 8);     // E frosted

    std::vector<MD> mats = {
        darkWallMat(),
        MD{ MT::Emissive, [](float lam) { return planckian(lam, 3200.f); }, 1.f, 0.f,
            { {26.f, 18.f, 9.f}, 0.f, 1.f, RGB::MaterialType::Emissive } },
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.f, { {1.f,1.f,1.f}, 0.f, 1.50f, RGB::MaterialType::Dielectric } }, // A host
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.f, { {1.f,1.f,1.f}, 0.f, 1.70f, RGB::MaterialType::Dielectric } }, // A inner
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.f, { {1.f,1.f,1.f}, 0.f, 1.33f, RGB::MaterialType::Dielectric } }, // B
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.f, { {1.f,1.f,1.f}, 0.f, 1.60f, RGB::MaterialType::Dielectric } }, // C
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.f, { {1.f,1.f,1.f}, 0.f, 1.45f, RGB::MaterialType::Dielectric } }, // D host
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.f, { {1.f,1.f,1.f}, 0.f, 1.75f, RGB::MaterialType::Dielectric } }, // D inner
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.05f, { {1.f,1.f,1.f}, 0.05f, 1.50f, RGB::MaterialType::Dielectric } }, // E frosted
    };

    SceneDesc sd{};
    sd.name    = "crystal_cluster";
    sd.rgbPath = "tests/rgb_crystal_cluster.ppm";
    sd.mats    = std::move(mats);
    sd.customPos = std::move(pos); sd.customNorms = std::move(norms);
    sd.customTris = std::move(tris); sd.customMatIds = std::move(matIds);

    Medium fog{};
    fog.sigma_s = make_float3(0.07f, 0.09f, 0.14f); // cool-tinted, contrasts the warm key light
    fog.sigma_a = make_float3(0.01f, 0.01f, 0.01f);
    fog.sigma_t = make_float3(fog.sigma_a.x + fog.sigma_s.x, fog.sigma_a.y + fog.sigma_s.y, fog.sigma_a.z + fog.sigma_s.z);
    fog.g = 0.7f;
    sd.media = { fog };
    sd.defaultMediumIdx = 1;

    RenderSettings s{};
    s.camOrigin = {2.2f, 0.6f, 2.6f};
    s.camLookAt = {0.f, -0.5f, -0.2f};
    s.camFovY   = 45.f;
    s.spp = 4096; s.maxBounce = 12; s.rrMinBounce = 6;
    s.exposureEV = 1.5f;

    return { std::move(sd), s };
}

// 2 — Fractal monolith: a Menger sponge lit from directly behind, so god-ray shafts pour
// through its own holes instead of a separate slit wall. Dark weathered-metal material
// contrasts against the bright shafts; dense cool fog makes the beams visible.
inline DemoScene fractalMonolithScene() {
    using namespace Core;
    using MD = MaterialDesc;
    using MT = MaterialDesc::Type;

    std::vector<float3>        pos, norms;
    std::vector<NXB::Triangle> tris;
    std::vector<uint16_t>      matIds;

    appendOpenFloor(pos, norms, tris, matIds, 0, 0, 2.5f, -1.f, 2.5f, true);

    cornellAppendQuad(pos, norms, tris, matIds,
        {-0.5f, -0.3f, -2.6f}, {0.5f, -0.3f, -2.6f},
        {0.5f, 0.7f, -2.6f}, {-0.5f, 0.7f, -2.6f},
        {0.f, 0.f, 1.f}, 1); // backlight, shines through the sponge's holes

    appendMengerSponge(pos, norms, tris, matIds, {0.f, 0.f, -1.f}, 2.0f, 2, 2);

    std::vector<MD> mats = {
        darkWallMat(),
        MD{ MT::Emissive, [](float lam) { return planckian(lam, 5800.f); }, 1.f, 0.f,
            { {30.f, 30.f, 34.f}, 0.f, 1.f, RGB::MaterialType::Emissive } },
        MD{ MT::GGX, [](float) { return 0.25f; }, 1.f, 0.45f,
            { {0.25f, 0.22f, 0.20f}, 0.45f, 1.f, RGB::MaterialType::GGX } }, // dark weathered metal, Schlick (kappa=0)
    };

    SceneDesc sd{};
    sd.name     = "fractal_monolith";
    sd.rgbPath  = "tests/rgb_fractal_monolith.ppm";
    sd.mats     = std::move(mats);
    sd.customPos = std::move(pos); sd.customNorms = std::move(norms);
    sd.customTris = std::move(tris); sd.customMatIds = std::move(matIds);

    Medium fog{};
    fog.sigma_s = make_float3(0.18f, 0.22f, 0.30f);
    fog.sigma_a = make_float3(0.015f, 0.015f, 0.015f);
    fog.sigma_t = make_float3(fog.sigma_a.x + fog.sigma_s.x, fog.sigma_a.y + fog.sigma_s.y, fog.sigma_a.z + fog.sigma_s.z);
    fog.g = 0.8f;
    sd.media = { fog };
    sd.defaultMediumIdx = 1;

    RenderSettings s{};
    s.camOrigin = {1.8f, -0.1f, 2.4f};
    s.camLookAt = {0.f, -0.1f, -1.f};
    s.camFovY   = 42.f;
    s.spp = 4096; s.maxBounce = 8; s.rrMinBounce = 4;
    s.exposureEV = 1.8f;

    return { std::move(sd), s };
}

// 3 — Metal garden: an irregular cluster of GGX conductor spheres — exact-Fresnel gold
// (Johnson-Christy) plus Schlick-approximated silver/copper/bronze at varying roughness —
// rim-lit through light haze from a low, slightly-upward camera angle.
inline DemoScene metalGardenScene() {
    using namespace Core;
    using MD = MaterialDesc;
    using MT = MaterialDesc::Type;

    std::vector<float3>        pos, norms;
    std::vector<NXB::Triangle> tris;
    std::vector<uint16_t>      matIds;

    appendOpenFloor(pos, norms, tris, matIds, 0, 0, 2.5f, -1.f, 2.5f, true);

    cornellAppendQuad(pos, norms, tris, matIds,
        {0.1f, 1.2f, -1.5f}, {0.5f, 1.2f, -1.5f},
        {0.5f, 1.2f, -1.1f}, {0.1f, 1.2f, -1.1f},
        {0.f, -1.f, 0.f}, 1); // rim light

    appendCornellSphere(pos, norms, tris, matIds, {0.3f, -0.55f, -0.3f}, 0.3f, 2);   // gold, smooth
    appendCornellSphere(pos, norms, tris, matIds, {-0.5f, -0.7f, -0.1f}, 0.2f, 3);   // gold, rough
    appendCornellSphere(pos, norms, tris, matIds, {0.75f, -0.8f, 0.15f}, 0.16f, 4);  // silver
    appendCornellSphere(pos, norms, tris, matIds, {-0.15f, -0.8f, 0.35f}, 0.14f, 5); // copper
    appendCornellSphere(pos, norms, tris, matIds, {1.1f, -0.6f, -0.5f}, 0.22f, 6);   // bronze

    float nR, nG, nB, kR, kG, kB;
    JohnsonChristy::goldJCRGB(nR, nG, nB, kR, kG, kB);

    std::vector<MD> mats = {
        darkWallMat(),
        MD{ MT::Emissive, [](float lam) { return planckian(lam, 6500.f); }, 1.f, 0.f,
            { {22.f, 22.f, 24.f}, 0.f, 1.f, RGB::MaterialType::Emissive } },
        MD{ MT::GGX, [](float lam) { return JohnsonChristy::goldJCF0(lam); }, 1.f, 0.05f,
            { {nR, nG, nB}, 0.05f, 1.f, RGB::MaterialType::GGX, 0u, {}, {kR, kG, kB} } }, // gold smooth
        MD{ MT::GGX, [](float lam) { return JohnsonChristy::goldJCF0(lam); }, 1.f, 0.35f,
            { {nR, nG, nB}, 0.35f, 1.f, RGB::MaterialType::GGX, 0u, {}, {kR, kG, kB} } }, // gold rough
        MD{ MT::GGX, [](float) { return 0.95f; }, 1.f, 0.02f,
            { {0.95f, 0.95f, 0.96f}, 0.02f, 1.f, RGB::MaterialType::GGX } }, // silver (Schlick)
        MD{ MT::GGX, [](float) { return 0.7f; }, 1.f, 0.5f,
            { {0.95f, 0.64f, 0.54f}, 0.5f, 1.f, RGB::MaterialType::GGX } },  // copper (Schlick)
        MD{ MT::GGX, [](float) { return 0.3f; }, 1.f, 0.6f,
            { {0.4f, 0.28f, 0.15f}, 0.6f, 1.f, RGB::MaterialType::GGX } },   // bronze (Schlick)
    };

    SceneDesc sd{};
    sd.name    = "metal_garden";
    sd.rgbPath = "tests/rgb_metal_garden.ppm";
    sd.mats    = std::move(mats);
    sd.customPos = std::move(pos); sd.customNorms = std::move(norms);
    sd.customTris = std::move(tris); sd.customMatIds = std::move(matIds);

    Medium fog{};
    fog.sigma_s = make_float3(0.07f, 0.08f, 0.10f);
    fog.sigma_a = make_float3(0.01f, 0.01f, 0.01f);
    fog.sigma_t = make_float3(fog.sigma_a.x + fog.sigma_s.x, fog.sigma_a.y + fog.sigma_s.y, fog.sigma_a.z + fog.sigma_s.z);
    fog.g = 0.65f;
    sd.media = { fog };
    sd.defaultMediumIdx = 1;

    RenderSettings s{};
    s.camOrigin = {1.6f, -0.3f, 2.0f};
    s.camLookAt = {0.1f, -0.6f, -0.1f};
    s.camFovY   = 42.f;
    s.spp = 4096; s.maxBounce = 8; s.rrMinBounce = 4;
    s.exposureEV = 1.2f;

    return { std::move(sd), s };
}

// 4 — God-ray sanctuary: a room with two slit cutouts at different heights/colors, plus
// a glass sphere positioned in one beam's path to bend it into a visible in-fog caustic
// bloom instead of just a wall hotspot.
inline DemoScene godRaySanctuaryScene() {
    using namespace Core;
    using MD = MaterialDesc;
    using MT = MaterialDesc::Type;

    std::vector<float3>        pos, norms;
    std::vector<NXB::Triangle> tris;
    std::vector<uint16_t>      matIds;

    cornellAppendQuad(pos, norms, tris, matIds, {-1,-1,-1}, {1,-1,-1}, {1,-1,1}, {-1,-1,1}, {0,1,0},  0);
    cornellAppendQuad(pos, norms, tris, matIds, {-1,1,-1},  {-1,1,1}, {1,1,1},   {1,1,-1},  {0,-1,0}, 0);
    cornellAppendQuad(pos, norms, tris, matIds, {-1,-1,-1}, {-1,-1,1}, {-1,1,1}, {-1,1,-1}, {1,0,0},  0);
    cornellAppendQuad(pos, norms, tris, matIds, {1,-1,-1},  {1,1,-1}, {1,1,1},   {1,-1,1},  {-1,0,0}, 0);

    // Back wall tiled around two slits: hole1 x[0.0,0.22] y[-0.4,0.5], hole2 x[-0.55,-0.4] y[0.1,0.55]
    constexpr float h1xMin=0.00f, h1xMax=0.22f, h1yMin=-0.40f, h1yMax=0.50f;
    constexpr float h2xMin=-0.55f, h2xMax=-0.40f, h2yMin=0.10f, h2yMax=0.55f;
    cornellAppendQuad(pos, norms, tris, matIds, {-1,-1,-1}, {h2xMin,-1,-1}, {h2xMin,1,-1}, {-1,1,-1}, {0,0,1}, 0); // far left
    cornellAppendQuad(pos, norms, tris, matIds, {h2xMin,-1,-1}, {h2xMin,h2yMin,-1}, {h2xMax,h2yMin,-1}, {h2xMax,-1,-1}, {0,0,1}, 0); // hole2 bottom
    cornellAppendQuad(pos, norms, tris, matIds, {h2xMin,h2yMax,-1}, {h2xMin,1,-1}, {h2xMax,1,-1}, {h2xMax,h2yMax,-1}, {0,0,1}, 0); // hole2 top
    cornellAppendQuad(pos, norms, tris, matIds, {h2xMax,-1,-1}, {h1xMin,-1,-1}, {h1xMin,1,-1}, {h2xMax,1,-1}, {0,0,1}, 0); // mid
    cornellAppendQuad(pos, norms, tris, matIds, {h1xMin,-1,-1}, {h1xMin,h1yMin,-1}, {h1xMax,h1yMin,-1}, {h1xMax,-1,-1}, {0,0,1}, 0); // hole1 bottom
    cornellAppendQuad(pos, norms, tris, matIds, {h1xMin,h1yMax,-1}, {h1xMin,1,-1}, {h1xMax,1,-1}, {h1xMax,h1yMax,-1}, {0,0,1}, 0); // hole1 top
    cornellAppendQuad(pos, norms, tris, matIds, {h1xMax,-1,-1}, {1,-1,-1}, {1,1,-1}, {h1xMax,1,-1}, {0,0,1}, 0); // far right

    cornellAppendQuad(pos, norms, tris, matIds,
        {h1xMin-0.02f,h1yMin-0.02f,-1.3f}, {h1xMax+0.02f,h1yMin-0.02f,-1.3f},
        {h1xMax+0.02f,h1yMax+0.02f,-1.3f}, {h1xMin-0.02f,h1yMax+0.02f,-1.3f},
        {0.f,0.f,1.f}, 1); // warm slit light
    cornellAppendQuad(pos, norms, tris, matIds,
        {h2xMin-0.02f,h2yMin-0.02f,-1.3f}, {h2xMax+0.02f,h2yMin-0.02f,-1.3f},
        {h2xMax+0.02f,h2yMax+0.02f,-1.3f}, {h2xMin-0.02f,h2yMax+0.02f,-1.3f},
        {0.f,0.f,1.f}, 2); // cool slit light

    appendCornellSphere(pos, norms, tris, matIds, {0.1f, -0.3f, -0.3f}, 0.35f, 3); // glass, catches hole1's beam

    std::vector<MD> mats = {
        MD{ MT::Lambertian, [](float) { return 0.55f; }, 1.f, 0.f,
            { {0.55f, 0.55f, 0.58f}, 0.f, 1.f, RGB::MaterialType::Lambertian } },
        MD{ MT::Emissive, [](float lam) { return planckian(lam, 3200.f); }, 1.f, 0.f,
            { {42.f, 34.f, 20.f}, 0.f, 1.f, RGB::MaterialType::Emissive } }, // warm
        MD{ MT::Emissive, [](float lam) { return planckian(lam, 8500.f); }, 1.f, 0.f,
            { {24.f, 28.f, 42.f}, 0.f, 1.f, RGB::MaterialType::Emissive } }, // cool
        MD{ MT::Dielectric, [](float) { return 1.f; }, 1.f, 0.f,
            { {1.f, 1.f, 1.f}, 0.f, 1.5f, RGB::MaterialType::Dielectric } },
    };

    SceneDesc sd{};
    sd.name    = "godray_sanctuary";
    sd.rgbPath = "tests/rgb_godray_sanctuary.ppm";
    sd.mats    = std::move(mats);
    sd.customPos = std::move(pos); sd.customNorms = std::move(norms);
    sd.customTris = std::move(tris); sd.customMatIds = std::move(matIds);

    Medium fog{};
    fog.sigma_s = make_float3(0.22f, 0.27f, 0.38f);
    fog.sigma_a = make_float3(0.015f, 0.015f, 0.015f);
    fog.sigma_t = make_float3(fog.sigma_a.x + fog.sigma_s.x, fog.sigma_a.y + fog.sigma_s.y, fog.sigma_a.z + fog.sigma_s.z);
    fog.g = 0.8f;
    sd.media = { fog };
    sd.defaultMediumIdx = 1;

    RenderSettings s{};
    s.camOrigin = {0.9f, 0.05f, 1.8f};
    s.camLookAt = {-0.1f, -0.15f, -0.4f};
    s.camFovY   = 52.f;
    s.spp = 4096; s.maxBounce = 10; s.rrMinBounce = 5;
    s.exposureEV = 1.5f;

    return { std::move(sd), s };
}

} // namespace BsSLT::FlashPath
