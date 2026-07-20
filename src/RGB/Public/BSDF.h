#pragma once
#include <cstdint>
#include <vector_types.h>

namespace BsSLT::FlashPath::RGB {
	static constexpr uint8_t BSDF_REFLECT  = 0x01;
	static constexpr uint8_t BSDF_TRANSMIT = 0x02;
	static constexpr uint8_t BSDF_DELTA    = 0x04;

	struct BSDFSample final {
		float3  wi     = {};
		float3  weight = {};
		float   pdf    = 0.f;
		uint8_t flags  = 0;
	};

	struct BSDFEval final {
		float3 f   = {};
		float  pdf = 0.f;
	};
}
