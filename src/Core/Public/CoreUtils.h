#pragma once
#include <cstdint>
#include <vector_types.h>
#include <cuda_runtime.h>

#include "BVH.h"
#include "Triangle.h"

namespace BsSLT::FlashPath::Core {

// Wächter & Binder 2019 — robust ray origin offset avoiding self-intersection.
// Use instead of hitPoint ± normal*epsilon everywhere a new ray is spawned.
// n must be the geometric normal (same side as the desired offset direction).
__device__ __forceinline__ float3 offsetRay(float3 p, float3 n) {
    constexpr float origin      = 1.f / 32.f;
    constexpr float float_scale = 1.f / 65536.f;
    constexpr float int_scale   = 256.f;
    int3 of_i = make_int3(int_scale * n.x, int_scale * n.y, int_scale * n.z);
    float3 p_i = make_float3(
        __int_as_float(__float_as_int(p.x) + (p.x < 0.f ? -of_i.x : of_i.x)),
        __int_as_float(__float_as_int(p.y) + (p.y < 0.f ? -of_i.y : of_i.y)),
        __int_as_float(__float_as_int(p.z) + (p.z < 0.f ? -of_i.z : of_i.z)));
    return make_float3(
        fabsf(p.x) < origin ? p.x + float_scale * n.x : p_i.x,
        fabsf(p.y) < origin ? p.y + float_scale * n.y : p_i.y,
        fabsf(p.z) < origin ? p.z + float_scale * n.z : p_i.z);
}
	struct MeshDesc final {
		uint32_t m_FirstTri = 0;
		uint32_t m_TrisCount = 0;
		uint16_t m_MatId = 0;
	};

	struct Instance final {
		float4 m_Transform[3];
		float4 m_InvTransform[3];
		NXB::BVH2 m_Blas;
		uint32_t m_FirstTri = 0;
	};

	struct GeometryBuffers final {
		float3* m_DevVertexPos = nullptr;
		float3* m_DevVertexNorms = nullptr;
		uint32_t* m_DevIndexBuffer = nullptr;
		NXB::Triangle* m_BvhTris = nullptr;
		Instance* m_DevInstances = nullptr;
		uint16_t* m_TriMatID = nullptr;
		uint32_t m_InstCount = 0;
		NXB::BVH2 m_Tlas;
		uint32_t m_VertCount = 0;
		uint32_t m_TrisCount = 0;
	};

	struct WavefrontHitRecord final {
		float t = 0.f;
		uint32_t m_PrimIdx = 0;
		bool m_Hit = false;
		float m_U = 0.f;
		float m_V = 0.f;
		uint32_t m_InstIdx = 0;
	};
}
