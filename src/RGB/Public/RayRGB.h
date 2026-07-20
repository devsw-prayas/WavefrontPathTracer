#pragma once
#include <vector_types.h>

namespace BsSLT::FlashPath::RGB {
	static constexpr unsigned char RAY_FLAG_DEAD  = 0x01;
	static constexpr unsigned char RAY_FLAG_DELTA = 0x02;

	// 64-byte wavefront ray. Layout (bytes): Origin(12) Dir(12) Throughput(12)
	// BsdfPdf(4) RngState(8) pixelId(4) MaterialId(2) BounceCount(1) flags(1)
	// IorCurr(4) MediumIdx(1) Pad(3) = 64 bytes total.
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
		unsigned char      m_MediumIdx;  // 1-indexed (0 = vacuum); max 255 distinct media
		unsigned char      m_Pad[3];
	};
}
