#pragma once
#include "LightBVH.h"
#include "Material.h"

namespace BsSLT::FlashPath::Core {

LightBVH BuildLightBVH(
    const float3*        hostVertices,
    const uint32_t*      hostIndices,
    const uint16_t*      hostTriMatIDs,
    uint32_t             totalTriCount,
    const RGB::Material* hostMaterials
);

void FreeLightBVH(LightBVH& bvh);

}
