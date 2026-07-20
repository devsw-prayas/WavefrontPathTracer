#pragma once
#include <cuda_runtime.h>
#include <BVH.h>
#include <Triangle.h>

#include "CoreUtils.h"
#include "Ray.h"
#include "HitRecord.h"
#include "RayRGB.h"

namespace BsSLT::FlashPath::Core {
	__global__ void TraversalKernel(NXB::BVH2 bvh, NXB::Triangle* triangles, Ray* rays, HitRecord* hits, uint32_t rayCount);
	__global__ void TraversalKernel(NXB::BVH2 bvh, NXB::Triangle* triangles, RGB::RayRGB* rays, HitRecord* hits, uint32_t rayCount);
	__global__ void TraversalKernelWavefront(GeometryBuffers geom, RGB::RayRGB* rays, WavefrontHitRecord* hits, uint32_t rayCount);
}
