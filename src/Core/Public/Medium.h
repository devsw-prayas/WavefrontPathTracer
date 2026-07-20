#pragma once
#include <vector_types.h>

namespace BsSLT::FlashPath::Core {
	// Homogeneous participating medium.
	// All coefficients are per unit length (world space), per RGB channel.
	struct Medium final {
		float3 sigma_a;   // absorption coefficient
		float3 sigma_s;   // scattering coefficient
		float3 sigma_t;   // extinction = sigma_a + sigma_s (precomputed)
		float  g;         // Henyey-Greenstein anisotropy [-1,1]; 0 = isotropic fog
	};
}
