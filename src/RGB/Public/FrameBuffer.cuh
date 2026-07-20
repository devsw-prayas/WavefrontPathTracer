#pragma once
#include "HitRecord.h"

namespace BsSLT::FlashPath::RGB {
	__global__ void NormalVisKernel(Core::HitRecord* hits, float4* framebuffer, uint32_t rayCount);
}
