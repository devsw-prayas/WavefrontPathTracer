#include "FrameBuffer.cuh"
#include <CudaMath.h>

namespace BsSLT::FlashPath::RGB {
	__global__ void NormalVisKernel(Core::HitRecord* hits, float4* framebuffer, uint32_t rayCount) {
		unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= rayCount) return;

		Core::HitRecord h = hits[idx];
		float3 color = h.m_Hit ? h.m_Normal * 0.5f + 0.5f : make_float3(0.f, 0.f, 0.f);
		framebuffer[idx] = make_float4(color.x, color.y, color.z, 1.f);
	}
}
