#pragma once
#include <cuda_runtime.h>
#include "Ray.h"
#include "RayRGB.h"
#include "HitRecord.h"
#include "Material.h"
#include "CoreUtils.h"
#include "LightBVH.h"
#include "EnvMap.h"
#include "Medium.h"
#include <BVH.h>
#include <Triangle.h>

namespace BsSLT::FlashPath::RGB {
	__global__ void ShadeKernelRGB(
		NXB::BVH2 bvh, NXB::Triangle* triangles,
		RayRGB* raysIn, Core::HitRecord* records,
		Material* materials, unsigned short* trisMatIds,
		RayRGB* raysOut, unsigned int rayCount, float4* accuBuffer,
		unsigned long long* d_aliveCount);

	__global__ void ShadeKernelRGBWavefront(
		Core::GeometryBuffers geom,
		RayRGB* raysIn, Core::WavefrontHitRecord* records,
		Material* materials,
		RayRGB* raysOut, uint32_t rayCount,
		float4* accBuffer, Core::LightBVH lightBvh, Core::EnvMap envMap,
		Core::Medium* d_media, uint32_t mediaCount,
		unsigned long long* d_aliveCount,
		uint32_t rrMinBounce = 4);

	// Emissive-only pass: accumulates BSDF-sampled emitter hits with MIS weight.
	// Run once after the main bounce loop to recover the missing last-bounce emissive contribution.
	__global__ void ShadeKernelRGBEmissiveOnly(
		Core::GeometryBuffers geom,
		RayRGB* raysIn, Core::WavefrontHitRecord* records,
		Material* materials,
		uint32_t rayCount,
		float4* accBuffer, Core::LightBVH lightBvh);
}
