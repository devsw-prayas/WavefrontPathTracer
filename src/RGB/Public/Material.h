#pragma once
#include <vector_types.h>

namespace BsSLT::FlashPath::RGB {
	enum class MaterialType : uint8_t {
		Lambertian,
		GGX,
		Emissive,
		Dielectric,
	};

	struct Material final {
		float3       albedo;        // Lambertian: reflectance; GGX: F0 or real IOR n (conductor); Emissive: radiance
		float        roughness;
		float        ior;           // index of refraction (Dielectric)
		MaterialType type;
		uint8_t      m_MediumIdx;   // Dielectric interior medium (1-indexed, 0 = vacuum)
		uint8_t      pad[2];
		float3       kappa;         // GGX conductor: extinction coeff k; {0,0,0} = Schlick Fresnel
	};
}
