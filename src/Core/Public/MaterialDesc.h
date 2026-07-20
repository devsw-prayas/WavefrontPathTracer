#pragma once
#include <functional>
#include "Material.h"

namespace BsSLT::FlashPath {

// Non-templated material descriptor.
// spectrum: functor float(float lambda_nm) — reflectance ρ(λ) for Lambertian/GGX,
//           emission radiance L_e(λ) for Emissive. Ignored for Dielectric.
// rgb:      pre-computed RGB equivalent (used by the wavefront RGB renderer directly).
struct MaterialDesc {
    enum class Type : uint8_t { Lambertian, Emissive, Dielectric, GGX } type = Type::Lambertian;

    std::function<float(float)>   spectrum;
    float                         emissionScale = 1.f;
    float                         roughness = 0.f;
    RGB::Material                 rgb{};
};

} // namespace BsSLT::FlashPath
