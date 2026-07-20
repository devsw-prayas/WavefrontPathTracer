#pragma once
#include <vector_types.h>

namespace BsSLT::FlashPath::RGB {
	static constexpr unsigned char RAY_FLAG_DEAD  = 0x01;
	static constexpr unsigned char RAY_FLAG_DELTA = 0x02;

	// 64-byte wavefront ray. Layout (bytes): Origin(12) Dir(12) Throughput(12)
	// BsdfPdf(4) RngState(8) pixelId(4) MaterialId(2) BounceCount(1) flags(1)
	// IorCurr(4) MediumIdx(1) OuterMediumIdx(1) OuterIorQ(1) Pad(1) = 64 bytes total.
	struct alignas(64) RayRGB final {
		float3             m_Origin;
		float3             m_Direction;
		float3             m_Throughput;
		float              m_BsdfPdf;
		unsigned long long m_RngState;
		unsigned int       pixelId;
		unsigned short     m_MaterialId;
		unsigned char      m_BounceCount;
		unsigned char      flags;
		float              m_IorCurr;
		unsigned char      m_MediumIdx;       // 1-indexed (0 = vacuum); max 255 distinct media
		// Depth-2 nested-dielectric support (e.g. glass sphere inside glass sphere): saved on
		// entering a dielectric, restored on exit instead of assuming vacuum. Only tracks one
		// level of enclosing medium/IOR, not an arbitrary-depth stack — deliberate, to avoid
		// growing this struct past 64 bytes (see RGBMatHelpers::quantizeIor/dequantizeIor).
		unsigned char      m_OuterMediumIdx;
		unsigned char      m_OuterIorQ;
		unsigned char      m_Pad;
	};
	static_assert(sizeof(RayRGB) == 64, "RayRGB must stay 64 bytes for wavefront memory bandwidth");
}
