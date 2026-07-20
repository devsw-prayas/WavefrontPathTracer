#include <cstdio>
#include "Renderer.cuh"
#include "RenderSettings.h"
#include "CornellScenes.h"

using namespace BsSLT::FlashPath;
using namespace BsSLT::FlashPath::Core;

// All-white albedo=1 box + constant env Le=1, no emissive triangles.
// Used to isolate structural Lambertian energy loss independent of NEE/emissive paths.
static SceneDesc makeFurnaceScene() {
    using MD = MaterialDesc;
    using MT = MaterialDesc::Type;
    auto mFurnace = []() -> MD {
        return { MT::Lambertian,
            [](float) { return 1.f; },
            1.f, 0.f,
            { {1.f, 1.f, 1.f}, 0.f, 1.f, RGB::MaterialType::Lambertian }};
    };
    // 4 slots: white wall, red wall, green wall, light quad — all Lambertian albedo=1 for furnace
    return { "furnace", nullptr, CornellVariant::Base,
        { mFurnace(), mFurnace(), mFurnace(), mFurnace() },
        {1.f, 1.f, 1.f} };
}

int main() {
    auto scenes = allCornellScenes();
    RenderSettings s{ 1280, 720, {0.f,0.f,2.85f}, {0.f,-0.10f,0.f}, 40.f, 0.f, 1.f, 64, 8, 4, -2.f };

    for (auto& scene : scenes) {
        if (scene.rgbPath)
            Renderer::rgbRender(scene, s, scene.rgbPath);
    }

    printf("Done.\n");
    return 0;
}
