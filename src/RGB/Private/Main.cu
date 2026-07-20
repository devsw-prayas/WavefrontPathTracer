#include <cstdio>
#include "Renderer.cuh"
#include "DemoScenes.h"

using namespace BsSLT::FlashPath;
using namespace BsSLT::FlashPath::Core;

int main() {
    DemoScene scenes[] = {
        crystalClusterScene(),
        fractalMonolithScene(),
        metalGardenScene(),
        godRaySanctuaryScene(),
    };

    for (auto& ds : scenes)
        Renderer::rgbRender(ds.scene, ds.settings, ds.scene.rgbPath);

    printf("Done.\n");
    return 0;
}
