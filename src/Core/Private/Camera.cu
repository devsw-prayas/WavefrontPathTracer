#include "Camera.cuh"
#include "PCG32.cuh"
#include <cfloat>
#include <CudaMath.h>

namespace BsSLT::FlashPath::Core {
	static constexpr float CAM_PI = 3.14159265358979323846f;

	__global__ void GeneratePrimaryRaysKernel(Camera camera, Ray* rays) {
		unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
		unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
		if (x >= camera.m_Width || y >= camera.m_Height) return;

		float ndcX = (x + 0.5f) / camera.m_Width * 2.f - 1.f;
		float ndcY = -((y + 0.5f) / camera.m_Height * 2.f - 1.f);

		float3 d = normalize(camera.m_Forward
			+ ndcX * camera.m_AspectRatio * camera.m_HalfTanFovY * camera.m_Right
			+ ndcY * camera.m_HalfTanFovY * camera.m_Up);

		unsigned int idx = y * camera.m_Width + x;
		rays[idx].m_Origin    = camera.m_Origin;
		rays[idx].m_Direction = d;
		rays[idx].m_Tmin      = 1e-4f;
		rays[idx].m_Tmax      = FLT_MAX;
	}

	__global__ void GeneratePrimaryRaysRGBKernel(Camera camera, RGB::RayRGB* rays, unsigned int sampleIdx, unsigned char defaultMediumIdx) {
		unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
		unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
		if (x >= camera.m_Width || y >= camera.m_Height) return;

		unsigned int pixelId = y * camera.m_Width + x;
		unsigned long long seedValue = static_cast<unsigned long long>(pixelId) * 1973ULL
			+ static_cast<unsigned long long>(sampleIdx) * 9277ULL + 1ULL;

		PCG32 rng;
		rng.seed(seedValue);

		// Sub-pixel jitter
		float2 uv  = rng.nextFloat2();
		float ndcX = (x + uv.x) / camera.m_Width  * 2.f - 1.f;
		float ndcY = -((y + uv.y) / camera.m_Height * 2.f - 1.f);

		float3 d = normalize(camera.m_Forward
			+ ndcX * camera.m_AspectRatio * camera.m_HalfTanFovY * camera.m_Right
			+ ndcY * camera.m_HalfTanFovY * camera.m_Up);

		float3 origin = camera.m_Origin;
		float3 dir    = d;

		if (camera.m_LensRadius > 0.f) {
			// Uniform disk sample via concentric mapping
			float2 u  = rng.nextFloat2();
			float  r  = sqrtf(u.x) * camera.m_LensRadius;
			float  phi = 2.f * CAM_PI * u.y;
			float3 lensOff = r * cosf(phi) * camera.m_Right + r * sinf(phi) * camera.m_Up;

			float  tFocus  = camera.m_FocusDist / dot(d, camera.m_Forward);
			float3 focusPt = camera.m_Origin + d * tFocus;

			origin = camera.m_Origin + lensOff;
			dir    = normalize(focusPt - origin);
		}

		RGB::RayRGB ray{};
		ray.m_Origin      = origin;
		ray.m_Direction   = dir;
		ray.m_Throughput  = make_float3(1.f, 1.f, 1.f);
		ray.m_BsdfPdf     = 1.f;
		ray.m_RngState    = rng.m_State;
		ray.pixelId       = pixelId;
		ray.m_MaterialId  = 0;
		ray.m_BounceCount = 0;
		// Mark as delta so first emissive hit uses w=1 (camera has no competing NEE strategy)
		ray.flags         = RGB::RAY_FLAG_DELTA;
		ray.m_IorCurr    = 1.f;
		ray.m_MediumIdx  = defaultMediumIdx;

		rays[pixelId] = ray;
	}
}
