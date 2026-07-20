#include "Shade.cuh"
#include "LightBVHSampler.cuh"
#include "EnvMapSampler.cuh"
#include "PCG32.cuh"
#include "RGBMatHelpers.cuh"
#include "PhaseFunction.cuh"
#include <CudaMath.h>
#include <cfloat>

namespace BsSLT::FlashPath::RGB {
	// Element-wise exp for float3
	__device__ __forceinline__ float3 exp3f(float3 v) {
		return make_float3(expf(v.x), expf(v.y), expf(v.z));
	}

	__device__ inline bool RayAABB(const Core::Ray& ray, const NXB::AABB& aabb, float tMax) {
		float tmin = ray.m_Tmin;
		float tmax = tMax;
		float3 invD = make_float3(
			1.0f / ray.m_Direction.x,
			1.0f / ray.m_Direction.y,
			1.0f / ray.m_Direction.z
		);
		invD.x = fabsf(invD.x) > 1e8f ? copysignf(1e8f, invD.x) : invD.x;
		invD.y = fabsf(invD.y) > 1e8f ? copysignf(1e8f, invD.y) : invD.y;
		invD.z = fabsf(invD.z) > 1e8f ? copysignf(1e8f, invD.z) : invD.z;

		float tminx = fminf((aabb.bMin.x - ray.m_Origin.x) * invD.x, (aabb.bMax.x - ray.m_Origin.x) * invD.x);
		float tmaxx = fmaxf((aabb.bMin.x - ray.m_Origin.x) * invD.x, (aabb.bMax.x - ray.m_Origin.x) * invD.x);
		float tminy = fminf((aabb.bMin.y - ray.m_Origin.y) * invD.y, (aabb.bMax.y - ray.m_Origin.y) * invD.y);
		float tmaxy = fmaxf((aabb.bMin.y - ray.m_Origin.y) * invD.y, (aabb.bMax.y - ray.m_Origin.y) * invD.y);
		float tminz = fminf((aabb.bMin.z - ray.m_Origin.z) * invD.z, (aabb.bMax.z - ray.m_Origin.z) * invD.z);
		float tmaxz = fmaxf((aabb.bMin.z - ray.m_Origin.z) * invD.z, (aabb.bMax.z - ray.m_Origin.z) * invD.z);

		tmin = fmaxf(tmin, fmaxf(tminx, fmaxf(tminy, tminz)));
		tmax = fminf(tmax, fminf(tmaxx, fminf(tmaxy, tmaxz)));
		return tmax >= tmin;
	}

	__device__ inline bool RayTriangle(const Core::Ray& ray, const NXB::Triangle& tri, float tMax, float& t, float3& normal) {
		float3 edge1 = tri.v1 - tri.v0;
		float3 edge2 = tri.v2 - tri.v0;
		float3 h = cross(ray.m_Direction, edge2);
		float a = dot(edge1, h);
		if (a > -FLT_EPSILON && a < FLT_EPSILON) return false;
		float f = 1.f / a;
		float3 s = ray.m_Origin - tri.v0;
		float u = f * dot(s, h);
		if (u < 0.f || u > 1.f) return false;
		float3 q = cross(s, edge1);
		float v = f * dot(ray.m_Direction, q);
		if (v < 0.f || u + v > 1.f) return false;
		t = f * dot(edge2, q);
		if (t < ray.m_Tmin || t > tMax) return false;
		normal = tri.Normal();
		return true;
	}

	__device__ inline bool ShadowOccluded(NXB::BVH2 bvh, NXB::Triangle* triangles, const float3& origin, const float3& direction, float tMax) {
		Core::Ray ray{};
		ray.m_Origin    = origin;
		ray.m_Direction = direction;
		ray.m_Tmin      = 1e-4f;
		ray.m_Tmax      = tMax;

		unsigned int stk[32];
		stk[0] = bvh.nodeCount - 1;
		int stkPtr = 0;
		while (stkPtr >= 0) {
			NXB::BVH2::Node node = bvh.nodes[stk[stkPtr--]];
			if (!RayAABB(ray, node.bounds, tMax)) continue;
			if (node.leftChild == INVALID_IDX) {
				float t; float3 normal;
				if (RayTriangle(ray, triangles[node.rightChild], tMax, t, normal)) return true;
			} else {
				stk[++stkPtr] = node.rightChild;
				stk[++stkPtr] = node.leftChild;
			}
		}
		return false;
	}

	__global__ void ShadeKernelRGB(
		NXB::BVH2 bvh, NXB::Triangle* triangles,
		RayRGB* raysIn, Core::HitRecord* records,
		Material* materials, unsigned short* trisMatIds,
		RayRGB* raysOut, unsigned int rayCount, float4* accBuffer,
		unsigned long long* d_aliveCount)
	{
		unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= rayCount) return;

		RayRGB ray = raysIn[idx];
		Core::HitRecord h = records[idx];

		if (ray.flags & 1u) { raysOut[idx] = ray; return; }
		atomicAdd(d_aliveCount, 1ULL);
		if (!h.m_Hit)       { ray.flags |= 1u; raysOut[idx] = ray; return; }

		uint16_t materialId = trisMatIds[h.m_PrimIdx];
		Material mat = materials[materialId];
		ray.m_MaterialId = materialId;

		float3 normal = normalize(h.m_Normal);
		if (dot(normal, ray.m_Direction) > 0.f) normal = -normal;

		float3 hitPoint = ray.m_Origin + ray.m_Direction * h.m_T;

		if (mat.type == MaterialType::Emissive) {
			float3 L = ray.m_Throughput * mat.albedo;
			atomicAdd(&accBuffer[ray.pixelId].x, L.x);
			atomicAdd(&accBuffer[ray.pixelId].y, L.y);
			atomicAdd(&accBuffer[ray.pixelId].z, L.z);
			ray.flags |= 1u;
			raysOut[idx] = ray;
			return;
		}

		if (mat.type == MaterialType::Lambertian) {
			Core::PCG32 rng;
			rng.m_State = ray.m_RngState;

			float3 wi; float pdf;
			RGBMatHelpers::sampleLambertian(normal, rng.nextFloat2(), wi, pdf);

			ray.m_Origin      = Core::offsetRay(hitPoint, normal);
			ray.m_Direction   = wi;
			ray.m_Throughput *= mat.albedo;
			ray.m_BsdfPdf     = pdf;
			ray.m_RngState    = rng.m_State;
			ray.m_BounceCount += 1u;

			if (ray.m_BounceCount > 4) {
				float p = fminf(fmaxf(ray.m_Throughput), 0.95f);
				if (rng.nextFloat() > p) { ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return; }
				ray.m_Throughput /= p;
				ray.m_RngState    = rng.m_State;
			}

			raysOut[idx] = ray;
			return;
		}

		ray.flags |= 1u;
		raysOut[idx] = ray;
	}

	__device__ inline bool RayTriangleOcclusion(const Core::Ray& ray, const NXB::Triangle& tri, float tMax) {
		float3 edge1 = tri.v1 - tri.v0;
		float3 edge2 = tri.v2 - tri.v0;
		float3 h = cross(ray.m_Direction, edge2);
		float a = dot(edge1, h);
		if (a > -FLT_EPSILON && a < FLT_EPSILON) return false;
		float f = 1.f / a;
		float3 s = ray.m_Origin - tri.v0;
		float u = f * dot(s, h);
		if (u < 0.f || u > 1.f) return false;
		float3 q = cross(s, edge1);
		float v = f * dot(ray.m_Direction, q);
		if (v < 0.f || u + v > 1.f) return false;
		float t = f * dot(edge2, q);
		return (t >= ray.m_Tmin && t <= tMax);
	}

	__device__ inline bool ShadowOccludedWavefront(Core::GeometryBuffers geom, const float3& origin, const float3& direction, float tMax) {
		Core::Ray ray{};
		ray.m_Origin    = origin;
		ray.m_Direction = direction;
		ray.m_Tmin      = 1e-4f;
		ray.m_Tmax      = tMax;

		uint32_t tlasStk[32];
		tlasStk[0] = geom.m_Tlas.nodeCount - 1;
		int tlasStkPtr = 0;

		while (tlasStkPtr >= 0) {
			NXB::BVH2::Node tlasNode = geom.m_Tlas.nodes[tlasStk[tlasStkPtr--]];
			if (!RayAABB(ray, tlasNode.bounds, tMax)) continue;

			if (tlasNode.leftChild == INVALID_IDX) {
				Core::Instance inst = geom.m_DevInstances[tlasNode.rightChild];

				float3 wo = ray.m_Origin;
				float3 wd = ray.m_Direction;
				Core::Ray lr{};
				lr.m_Origin = make_float3(
					dot(make_float3(inst.m_InvTransform[0].x, inst.m_InvTransform[0].y, inst.m_InvTransform[0].z), wo) + inst.m_InvTransform[0].w,
					dot(make_float3(inst.m_InvTransform[1].x, inst.m_InvTransform[1].y, inst.m_InvTransform[1].z), wo) + inst.m_InvTransform[1].w,
					dot(make_float3(inst.m_InvTransform[2].x, inst.m_InvTransform[2].y, inst.m_InvTransform[2].z), wo) + inst.m_InvTransform[2].w
				);
				lr.m_Direction = make_float3(
					dot(make_float3(inst.m_InvTransform[0].x, inst.m_InvTransform[0].y, inst.m_InvTransform[0].z), wd),
					dot(make_float3(inst.m_InvTransform[1].x, inst.m_InvTransform[1].y, inst.m_InvTransform[1].z), wd),
					dot(make_float3(inst.m_InvTransform[2].x, inst.m_InvTransform[2].y, inst.m_InvTransform[2].z), wd)
				);
				lr.m_Tmin = 1e-4f;
				lr.m_Tmax = tMax;

				uint32_t blasStk[32];
				blasStk[0] = inst.m_Blas.nodeCount - 1;
				int blasStkPtr = 0;

				while (blasStkPtr >= 0) {
					NXB::BVH2::Node blasNode = inst.m_Blas.nodes[blasStk[blasStkPtr--]];
					if (!RayAABB(lr, blasNode.bounds, tMax)) continue;
					if (blasNode.leftChild == INVALID_IDX) {
						if (RayTriangleOcclusion(lr, geom.m_BvhTris[inst.m_FirstTri + blasNode.rightChild], tMax))
							return true;
					} else {
						blasStk[++blasStkPtr] = blasNode.rightChild;
						blasStk[++blasStkPtr] = blasNode.leftChild;
					}
				}
			} else {
				tlasStk[++tlasStkPtr] = tlasNode.rightChild;
				tlasStk[++tlasStkPtr] = tlasNode.leftChild;
			}
		}
		return false;
	}

	__global__ void ShadeKernelRGBWavefront(
		Core::GeometryBuffers geom,
		RayRGB* raysIn, Core::WavefrontHitRecord* records,
		Material* materials,
		RayRGB* raysOut, uint32_t rayCount,
		float4* accBuffer, Core::LightBVH lightBvh, Core::EnvMap envMap,
		Core::Medium* d_media, uint32_t mediaCount,
		unsigned long long* d_aliveCount,
		uint32_t rrMinBounce)
	{
		uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= rayCount) return;

		RayRGB ray = raysIn[idx];
		Core::WavefrontHitRecord h = records[idx];

		bool prevDelta = (ray.flags & RAY_FLAG_DELTA) != 0;
		ray.flags &= ~RAY_FLAG_DELTA;


		if (ray.flags & RAY_FLAG_DEAD) { raysOut[idx] = ray; return; }
		atomicAdd(d_aliveCount, 1ULL);
		if (!h.m_Hit) {
			float3 envColor = Core::evalEnvMap(envMap, ray.m_Direction);
			float3 L        = ray.m_Throughput * envColor;
			if (!prevDelta && (envColor.x + envColor.y + envColor.z > 0.f)) {
				// MIS weight: BSDF strategy vs env NEE strategy.
				// envMapPdf returns 1/(2π) for constant env (matches uniform hemisphere NEE).
				float envPdf = Core::envMapPdf(envMap, ray.m_Direction);
				float denom  = ray.m_BsdfPdf * ray.m_BsdfPdf + envPdf * envPdf;
				float w      = (denom > 0.f) ? ray.m_BsdfPdf * ray.m_BsdfPdf / denom : 1.f;
				L = ray.m_Throughput * envColor * w;
			}
			atomicAdd(&accBuffer[ray.pixelId].x, L.x);
			atomicAdd(&accBuffer[ray.pixelId].y, L.y);
			atomicAdd(&accBuffer[ray.pixelId].z, L.z);
			ray.flags |= RAY_FLAG_DEAD;
			raysOut[idx] = ray;
			return;
		}

		// RNG must be live before the media block (scatter event needs it)
		Core::PCG32 rng;
		rng.m_State = ray.m_RngState;

		// ── PARTICIPATING MEDIA ─────────────────────────────────────────────────
		// Unbiased RGB free-path sampling (max-component σ_t as majorant).
		// Surface events: throughput *= exp(-(σ_t - σ_t_maj)·t_hit)  [channel correction]
		// Scatter events: throughput *= σ_s · exp(-(σ_t - σ_t_maj)·t_free) / σ_t_maj
		//   then sample HG phase → write new ray, skip surface shading.
		// Invariant: rays in vacuum always have m_MediumIdx == 0.
		if (ray.m_MediumIdx > 0u && mediaCount > 0u && d_media != nullptr) {
			Core::Medium med = d_media[ray.m_MediumIdx - 1u];
			float sigma_t_maj = fmaxf(med.sigma_t.x, fmaxf(med.sigma_t.y, med.sigma_t.z));
			if (sigma_t_maj > 1e-7f) {
				float xi     = fminf(rng.nextFloat(), 0.9999999f);
				float t_free = -logf(1.f - xi) / sigma_t_maj;

				if (t_free < h.t) {
					// ── MEDIUM SCATTER ───────────────────────────────────────────
					float3 scatterPos  = ray.m_Origin + t_free * ray.m_Direction;
					float3 corrFactor  = exp3f(-(med.sigma_t - make_float3(sigma_t_maj, sigma_t_maj, sigma_t_maj)) * t_free);
					ray.m_Throughput  *= med.sigma_s * corrFactor / sigma_t_maj;

					// NEE at scatter point — area lights only (env NEE needs finite exit dist)
					if (lightBvh.lightCount > 0) {
						Core::LightSample ls = Core::SampleLightBVH(
							lightBvh, geom, scatterPos,
							rng.nextFloat(), rng.nextFloat(), rng.nextFloat2());
						if (ls.pdf > 0.f) {
							float3 toLight   = ls.position - scatterPos;
							float  dist2     = dot(toLight, toLight);
							float  dist      = sqrtf(dist2);
							float3 lightDir  = toLight / dist;
							float  cosLight  = fmaxf(dot(ls.normal, -lightDir), 0.f);
							if (cosLight > 0.f) {
								bool occ = ShadowOccludedWavefront(geom, scatterPos, lightDir, dist - 1e-4f);
								if (!occ) {
									float  phaseVal   = Core::HGPhaseEval(med.g, dot(-ray.m_Direction, lightDir));
									float  p_nee_sa   = ls.pdf * dist2 / cosLight;
									float  w          = p_nee_sa * p_nee_sa / fmaxf(p_nee_sa * p_nee_sa + phaseVal * phaseVal, 1e-10f);
									float3 shadowTrans = exp3f(-med.sigma_t * dist);
									float3 direct     = ray.m_Throughput * med.sigma_s * phaseVal * ls.emission
									                  * shadowTrans * cosLight / (dist2 * ls.pdf) * w;
									atomicAdd(&accBuffer[ray.pixelId].x, direct.x);
									atomicAdd(&accBuffer[ray.pixelId].y, direct.y);
									atomicAdd(&accBuffer[ray.pixelId].z, direct.z);
								}
							}
						}
					}

					// HG phase sample — exact sampling → pdf cancels, throughput unchanged
					float  phasePdf;
					float3 wi = Core::HGPhaseSample(med.g, -ray.m_Direction, rng.nextFloat2(), phasePdf);

					ray.m_Origin      = scatterPos;
					ray.m_Direction   = wi;
					ray.m_BsdfPdf     = phasePdf;
					ray.m_RngState    = rng.m_State;
					ray.m_BounceCount += 1u;
					ray.flags        &= ~RAY_FLAG_DELTA;

					if (ray.m_BounceCount > rrMinBounce) {
						float p = fminf(fmaxf(fmaxf(ray.m_Throughput.x, fmaxf(ray.m_Throughput.y, ray.m_Throughput.z)), 0.01f), 0.95f);
						if (rng.nextFloat() > p) { ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return; }
						ray.m_Throughput /= p;
						ray.m_RngState    = rng.m_State;
					}

					raysOut[idx] = ray;
					return;  // skip surface shading
				} else {
					// ── SURFACE EVENT: apply transmittance channel correction ────
					float3 corrFactor  = exp3f(-(med.sigma_t - make_float3(sigma_t_maj, sigma_t_maj, sigma_t_maj)) * h.t);
					ray.m_Throughput  *= corrFactor;
				}
			}
		}
		// ── END MEDIA ────────────────────────────────────────────────────────────

		// Smooth normal interpolation
		uint32_t i0 = geom.m_DevIndexBuffer[h.m_PrimIdx * 3 + 0];
		uint32_t i1 = geom.m_DevIndexBuffer[h.m_PrimIdx * 3 + 1];
		uint32_t i2 = geom.m_DevIndexBuffer[h.m_PrimIdx * 3 + 2];
		float3 localNorm = normalize(
			(1.f - h.m_U - h.m_V) * geom.m_DevVertexNorms[i0] +
			h.m_U                 * geom.m_DevVertexNorms[i1] +
			h.m_V                 * geom.m_DevVertexNorms[i2]
		);

		// Transform normal to world space via transpose of inverse transform (correct for non-uniform scale)
		Core::Instance inst = geom.m_DevInstances[h.m_InstIdx];
		float3 normal = normalize(make_float3(
			inst.m_InvTransform[0].x * localNorm.x + inst.m_InvTransform[1].x * localNorm.y + inst.m_InvTransform[2].x * localNorm.z,
			inst.m_InvTransform[0].y * localNorm.x + inst.m_InvTransform[1].y * localNorm.y + inst.m_InvTransform[2].y * localNorm.z,
			inst.m_InvTransform[0].z * localNorm.x + inst.m_InvTransform[1].z * localNorm.y + inst.m_InvTransform[2].z * localNorm.z
		));
		uint16_t matId  = geom.m_TriMatID[h.m_PrimIdx];
		Material mat    = materials[matId];
		ray.m_MaterialId = matId;

		float3 hitPoint = ray.m_Origin + ray.m_Direction * h.t;

		// Cull back-face emitter hits before face-forward flip to avoid halo artifact
		if (mat.type == MaterialType::Emissive && dot(normal, ray.m_Direction) > 0.f) {
			ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return;
		}

		// Track whether we're inside the medium before flipping normal
		bool entering = dot(normal, ray.m_Direction) < 0.f;
		if (!entering) normal = -normal;

		// Emissive — MIS weight against NEE strategy
		if (mat.type == MaterialType::Emissive) {
			float w = 1.f;
			if (!prevDelta) {
				float p_light_area = Core::EmissiveHitPdf(lightBvh, h.m_PrimIdx, ray.m_Origin);
				if (p_light_area > 0.f) {
					float cosLight = fmaxf(dot(normal, -ray.m_Direction), 0.f);
					if (cosLight > 0.f) {
						float p_light_sa = p_light_area * h.t * h.t / cosLight;
						float denom = ray.m_BsdfPdf * ray.m_BsdfPdf + p_light_sa * p_light_sa;
						w = (denom > 0.f) ? ray.m_BsdfPdf * ray.m_BsdfPdf / denom : 1.f;
					}
				}
			}
			float3 L = ray.m_Throughput * mat.albedo * w;
			atomicAdd(&accBuffer[ray.pixelId].x, L.x);
			atomicAdd(&accBuffer[ray.pixelId].y, L.y);
			atomicAdd(&accBuffer[ray.pixelId].z, L.z);
			ray.flags |= RAY_FLAG_DEAD;
			raysOut[idx] = ray;
			return;
		}

		// NEE — skip for delta surfaces
		if (!(ray.flags & RAY_FLAG_DELTA) && lightBvh.lightCount > 0) {
			Core::LightSample ls = Core::SampleLightBVH(
				lightBvh, geom, hitPoint,
				rng.nextFloat(), rng.nextFloat(), rng.nextFloat2());

			if (ls.pdf > 0.f) {
				float3 toLight  = make_float3(ls.position.x - hitPoint.x, ls.position.y - hitPoint.y, ls.position.z - hitPoint.z);
				float  dist2    = dot(toLight, toLight);
				float  dist     = sqrtf(dist2);
				float3 lightDir = make_float3(toLight.x/dist, toLight.y/dist, toLight.z/dist);
				float  cosSurf  = fmaxf(dot(normal, lightDir), 0.f);
				float  cosLight = fmaxf(dot(ls.normal, make_float3(-lightDir.x, -lightDir.y, -lightDir.z)), 0.f);

				if (cosSurf > 0.f && cosLight > 0.f) {
					bool occluded = ShadowOccludedWavefront(geom, Core::offsetRay(hitPoint, normal), lightDir, dist - 1e-4f);
					if (!occluded) {
						float  p_nee_sa = ls.pdf * dist2 / cosLight;
						// Transmittance along shadow ray if in participating medium
						float3 shadowTrans = make_float3(1.f, 1.f, 1.f);
						if (ray.m_MediumIdx > 0u && mediaCount > 0u && d_media != nullptr)
							shadowTrans = exp3f(-d_media[ray.m_MediumIdx - 1u].sigma_t * dist);
						float3 direct   = make_float3(0.f, 0.f, 0.f);

						if (mat.type == MaterialType::Lambertian) {
							float3 bsdf    = RGBMatHelpers::evalLambertian(mat.albedo);
							float  bsdfPdf = RGBMatHelpers::lambertianPdf(lightDir, normal);
							float  w       = p_nee_sa*p_nee_sa / (p_nee_sa*p_nee_sa + bsdfPdf*bsdfPdf);
							direct = ray.m_Throughput * bsdf * ls.emission * shadowTrans * (cosSurf * cosLight / dist2) / ls.pdf * w;
						} else if (mat.type == MaterialType::GGX) {
							float3 T, B;
							float3 wo = -ray.m_Direction;
							RGBMatHelpers::buildONB(normal, T, B);
							float3 wo_l = make_float3(dot(wo, T), dot(wo, B), dot(wo, normal));
							float3 wi_l = make_float3(dot(lightDir, T), dot(lightDir, B), dot(lightDir, normal));
							float3 h_l  = normalize(wo_l + wi_l);
							if (h_l.z > 0.f && wi_l.z > 0.f && wo_l.z > 0.f) {
								float  alpha  = mat.roughness * mat.roughness;
								float  a2     = alpha * alpha;
								float  cosDot = fmaxf(dot(wo_l, h_l), 0.f);
								bool   isCond = mat.kappa.x > 0.f || mat.kappa.y > 0.f || mat.kappa.z > 0.f;
								float3 F      = isCond
									? RGBMatHelpers::conductorFresnel(mat.albedo, mat.kappa, cosDot)
									: RGBMatHelpers::schlickFresnel(mat.albedo, cosDot);
								float  D      = RGBMatHelpers::evalGGX(h_l, alpha);
								float  G2     = RGBMatHelpers::ggxG2(wi_l, wo_l, alpha);
								float  G1wo   = 2.f * wo_l.z / (wo_l.z + sqrtf(a2 + (1.f - a2) * wo_l.z * wo_l.z));
								float  bsdfPdf = D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f);
								float  w       = p_nee_sa*p_nee_sa / (p_nee_sa*p_nee_sa + bsdfPdf*bsdfPdf);
								direct = ray.m_Throughput * F * D * G2 * ls.emission * shadowTrans * (cosSurf * cosLight / dist2) / ls.pdf * w;
							}
						} else if (mat.type == MaterialType::Dielectric && mat.roughness >= 1e-3f) {
							float  etaI  = ray.m_IorCurr;
							float  etaT  = entering ? mat.ior : RGBMatHelpers::dequantizeIor(ray.m_OuterIorQ);
							float  alpha = mat.roughness * mat.roughness;
							float  a2    = alpha * alpha;
							float3 T, B;
							float3 wo = -ray.m_Direction;
							RGBMatHelpers::buildONB(normal, T, B);
							float3 wo_l = make_float3(dot(wo, T), dot(wo, B), dot(wo, normal));
							float3 wi_l = make_float3(dot(lightDir, T), dot(lightDir, B), dot(lightDir, normal));
							float3 h_l  = normalize(wo_l + wi_l);
							if (h_l.z > 0.f && wi_l.z > 0.f && wo_l.z > 0.f) {
								float  F       = RGBMatHelpers::fresnelDielectric(fmaxf(dot(wo_l, h_l), 0.f), etaI, etaT);
								float  D       = RGBMatHelpers::evalGGX(h_l, alpha);
								float  G2      = RGBMatHelpers::ggxG2(wi_l, wo_l, alpha);
								float  G1wo    = 2.f * wo_l.z / (wo_l.z + sqrtf(a2 + (1.f - a2) * wo_l.z * wo_l.z));
								float  bsdfPdf = F * D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f);
								float  w       = p_nee_sa * p_nee_sa / fmaxf(p_nee_sa * p_nee_sa + bsdfPdf * bsdfPdf, 1e-10f);
								direct = ray.m_Throughput * F * D * G2 * ls.emission * shadowTrans * (cosSurf * cosLight / dist2) / ls.pdf * w;
							}
						}

						atomicAdd(&accBuffer[ray.pixelId].x, direct.x);
						atomicAdd(&accBuffer[ray.pixelId].y, direct.y);
						atomicAdd(&accBuffer[ray.pixelId].z, direct.z);
					}
				}
			}
		}

		// Env NEE — importance-sampled for HDR env maps, uniform hemisphere for constant env.
		// envMapPdf / sampleEnvMap return 1/(2π) / uniform-hemisphere direction for constant env,
		// so the MIS formulas are identical regardless of which path is taken.
		{
			bool envActive = envMap.valid
				? true
				: (envMap.constColor.x + envMap.constColor.y + envMap.constColor.z > 0.f);

			if (!prevDelta && envActive) {
				float2 uEnv = rng.nextFloat2();
				float3 wi_e, envEmission;
				float  envPdf;

				if (envMap.valid) {
					envEmission = Core::sampleEnvMap(envMap, uEnv.x, uEnv.y, wi_e, envPdf);
				} else {
					// Uniform hemisphere for constant env, pdf = 1/(2π)
					constexpr float INV_TWO_PI = 0.15915494309f;
					constexpr float PI         = 3.14159265358979323846f;
					float  cosT = uEnv.x;
					float  sinT = sqrtf(1.f - cosT * cosT);
					float  phi  = 2.f * PI * uEnv.y;
					float3 T_e, B_e;
					RGBMatHelpers::buildONB(normal, T_e, B_e);
					wi_e        = sinT * cosf(phi) * T_e + sinT * sinf(phi) * B_e + cosT * normal;
					envPdf      = INV_TWO_PI;
					envEmission = envMap.constColor;
				}

				float cosT = dot(wi_e, normal);
				if (envPdf > 0.f && cosT > 0.f) {
					bool occ = ShadowOccludedWavefront(geom, Core::offsetRay(hitPoint, normal), wi_e, 1e30f);
					if (!occ) {
						float3 ec = make_float3(0.f, 0.f, 0.f);

						if (mat.type == MaterialType::Lambertian) {
							float3 bsdf = RGBMatHelpers::evalLambertian(mat.albedo);
							float  bp   = RGBMatHelpers::lambertianPdf(wi_e, normal);
							float  w    = envPdf * envPdf / fmaxf(envPdf * envPdf + bp * bp, 1e-10f);
							ec = ray.m_Throughput * bsdf * envEmission * cosT / envPdf * w;
						} else if (mat.type == MaterialType::GGX) {
							float3 wo_e = -ray.m_Direction;
							float3 T_g, B_g;
							RGBMatHelpers::buildONB(normal, T_g, B_g);
							float3 wo_l = make_float3(dot(wo_e, T_g), dot(wo_e, B_g), dot(wo_e, normal));
							float3 wi_l = make_float3(dot(wi_e, T_g), dot(wi_e, B_g), dot(wi_e, normal));
							float3 h_l  = normalize(wo_l + wi_l);
							if (h_l.z > 0.f && wi_l.z > 0.f && wo_l.z > 0.f) {
								float  alpha  = mat.roughness * mat.roughness;
								float  a2     = alpha * alpha;
								float  cosDot = fmaxf(dot(wo_l, h_l), 0.f);
								bool   isCond = mat.kappa.x > 0.f || mat.kappa.y > 0.f || mat.kappa.z > 0.f;
								float3 F      = isCond
									? RGBMatHelpers::conductorFresnel(mat.albedo, mat.kappa, cosDot)
									: RGBMatHelpers::schlickFresnel(mat.albedo, cosDot);
								float  D     = RGBMatHelpers::evalGGX(h_l, alpha);
								float  G2    = RGBMatHelpers::ggxG2(wi_l, wo_l, alpha);
								float  G1wo  = 2.f * wo_l.z / (wo_l.z + sqrtf(a2 + (1.f - a2) * wo_l.z * wo_l.z));
								float  bp    = D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f);
								float  w     = envPdf * envPdf / fmaxf(envPdf * envPdf + bp * bp, 1e-10f);
								// f = F·D·G2_code (G2_code absorbs 4·wo·wi); f·cosT/envPdf = F·D·G2·wi_l.z/envPdf
								ec = ray.m_Throughput * F * D * G2 * wi_l.z * envEmission / envPdf * w;
							}
						} else if (mat.type == MaterialType::Dielectric && mat.roughness >= 1e-3f) {
							float  etaI  = ray.m_IorCurr;
							float  etaT  = entering ? mat.ior : RGBMatHelpers::dequantizeIor(ray.m_OuterIorQ);
							float3 wo_d  = -ray.m_Direction;
							float3 T_d, B_d;
							RGBMatHelpers::buildONB(normal, T_d, B_d);
							float3 wo_l = make_float3(dot(wo_d, T_d), dot(wo_d, B_d), dot(wo_d, normal));
							float3 wi_l = make_float3(dot(wi_e, T_d), dot(wi_e, B_d), dot(wi_e, normal));
							float3 h_l  = normalize(wo_l + wi_l);
							if (h_l.z > 0.f && wi_l.z > 0.f && wo_l.z > 0.f) {
								float  alpha = mat.roughness * mat.roughness;
								float  a2    = alpha * alpha;
								float  F     = RGBMatHelpers::fresnelDielectric(fmaxf(dot(wo_l, h_l), 0.f), etaI, etaT);
								float  D     = RGBMatHelpers::evalGGX(h_l, alpha);
								float  G2    = RGBMatHelpers::ggxG2(wi_l, wo_l, alpha);
								float  G1wo  = 2.f * wo_l.z / (wo_l.z + sqrtf(a2 + (1.f - a2) * wo_l.z * wo_l.z));
								float  bp    = F * D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f);
								float  w     = envPdf * envPdf / fmaxf(envPdf * envPdf + bp * bp, 1e-10f);
								ec = ray.m_Throughput * F * D * G2 * wi_l.z * envEmission / envPdf * w;
							}
						}

						atomicAdd(&accBuffer[ray.pixelId].x, ec.x);
						atomicAdd(&accBuffer[ray.pixelId].y, ec.y);
						atomicAdd(&accBuffer[ray.pixelId].z, ec.z);
					}
				}
			}
		}

		// BSDF sample
		float3 wi      = make_float3(0.f);
		float  bsdfPdf = 0.f;

		if (mat.type == MaterialType::Lambertian) {
			RGBMatHelpers::sampleLambertian(normal, rng.nextFloat2(), wi, bsdfPdf);
			ray.m_Throughput *= mat.albedo;
		} else if (mat.type == MaterialType::GGX) {
			float3 T, B;
			float3 wo = -ray.m_Direction;
			RGBMatHelpers::buildONB(normal, T, B);
			float3 wo_l  = make_float3(dot(wo, T), dot(wo, B), dot(wo, normal));
			float  alpha = mat.roughness * mat.roughness;
			float  a2    = alpha * alpha;

			float3 h_l  = RGBMatHelpers::sampleGGXVNDF(wo_l, alpha, rng.nextFloat2());
			float3 wi_l = 2.f * dot(wo_l, h_l) * h_l - wo_l;

			if (wi_l.z <= 0.f) { ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return; }

			wi = normalize(wi_l.x * T + wi_l.y * B + wi_l.z * normal);

			float  cosDotSamp = fmaxf(dot(wo_l, h_l), 0.f);
			bool   isCondSamp = mat.kappa.x > 0.f || mat.kappa.y > 0.f || mat.kappa.z > 0.f;
			float3 F = isCondSamp
				? RGBMatHelpers::conductorFresnel(mat.albedo, mat.kappa, cosDotSamp)
				: RGBMatHelpers::schlickFresnel(mat.albedo, cosDotSamp);
			float  D   = RGBMatHelpers::evalGGX(h_l, alpha);
			float  G2  = RGBMatHelpers::ggxG2(wi_l, wo_l, alpha);
			float  G1wo = 2.f * wo_l.z / (wo_l.z + sqrtf(a2 + (1.f - a2) * wo_l.z * wo_l.z));
			bsdfPdf     = D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f);

			ray.m_Throughput *= F * D * G2 * wi_l.z / fmaxf(bsdfPdf, 1e-7f);
		} else if (mat.type == MaterialType::Dielectric) {
			float  etaI = ray.m_IorCurr;
			float  etaT = entering ? mat.ior : RGBMatHelpers::dequantizeIor(ray.m_OuterIorQ);
			float  eta  = etaI / etaT;

			float3 T, B;
			float3 wo = -ray.m_Direction;
			RGBMatHelpers::buildONB(normal, T, B);
			float3 wo_l = make_float3(dot(wo, T), dot(wo, B), dot(wo, normal));

			float3 outOrigin;
			bool   smooth = (mat.roughness < 1e-3f);

			if (smooth) {
				float F        = RGBMatHelpers::fresnelDielectric(wo_l.z, etaI, etaT);
				bool doReflect = (F >= 1.f) || (rng.nextFloat() < F);

				if (doReflect) {
					float3 wi_l = make_float3(-wo_l.x, -wo_l.y, wo_l.z);
					wi        = normalize(wi_l.x * T + wi_l.y * B + wi_l.z * normal);
					bsdfPdf   = F;
					outOrigin = Core::offsetRay(hitPoint, normal);
				} else {
					float3 wt;
					if (!RGBMatHelpers::refract(-wo, normal, eta, wt)) {
						// TIR fallback — should not happen since F<1 implies no TIR, but guard anyway
						float3 wi_l = make_float3(-wo_l.x, -wo_l.y, wo_l.z);
						wi        = normalize(wi_l.x * T + wi_l.y * B + wi_l.z * normal);
						bsdfPdf   = 1.f;
						outOrigin = Core::offsetRay(hitPoint, normal);
					} else {
						wi = wt;
						float etaRatio = etaT / etaI;
						ray.m_Throughput *= etaRatio * etaRatio;
						bsdfPdf          = 1.f - F;
						outOrigin        = Core::offsetRay(hitPoint, -normal);
						if (entering) {
							ray.m_OuterIorQ      = RGBMatHelpers::quantizeIor(ray.m_IorCurr);
							ray.m_OuterMediumIdx = ray.m_MediumIdx;
							ray.m_MediumIdx      = mat.m_MediumIdx;
						} else {
							ray.m_MediumIdx      = ray.m_OuterMediumIdx;
							ray.m_OuterIorQ       = RGBMatHelpers::quantizeIor(1.f);
							ray.m_OuterMediumIdx  = 0u;
						}
						ray.m_IorCurr = etaT;
					}
				}
				ray.flags |= RAY_FLAG_DELTA;
			} else {
				// Rough dielectric — one sample, stochastic Fresnel per microfacet
				float  alpha = mat.roughness * mat.roughness;
				float  a2    = alpha * alpha;
				float3 h_l   = RGBMatHelpers::sampleGGXVNDF(wo_l, alpha, rng.nextFloat2());
				float  F_mf  = RGBMatHelpers::fresnelDielectric(fmaxf(dot(wo_l, h_l), 0.f), etaI, etaT);
				bool doReflect = (F_mf >= 1.f) || (rng.nextFloat() < F_mf);

				float D    = RGBMatHelpers::evalGGX(h_l, alpha);
				float G1wo = 2.f * wo_l.z / (wo_l.z + sqrtf(a2 + (1.f - a2) * wo_l.z * wo_l.z));

				if (doReflect) {
					float3 wi_l = 2.f * dot(wo_l, h_l) * h_l - wo_l;
					if (wi_l.z <= 0.f) { ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return; }
					wi = normalize(wi_l.x * T + wi_l.y * B + wi_l.z * normal);
					float G2 = RGBMatHelpers::ggxG2(wi_l, wo_l, alpha);
					bsdfPdf  = F_mf * D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f);
					// F_mf cancels with stochastic selection probability
					ray.m_Throughput *= D * G2 * wi_l.z / fmaxf(D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f), 1e-7f);
					outOrigin = Core::offsetRay(hitPoint, normal);
				} else {
					float3 h_w = normalize(h_l.x * T + h_l.y * B + h_l.z * normal);
					float3 wt;
					if (!RGBMatHelpers::refract(-wo, h_w, eta, wt) || dot(wt, normal) >= 0.f) {
						ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return;
					}
					wi = wt;
					float3 wt_l   = make_float3(dot(wt, T), dot(wt, B), dot(wt, normal));
					// G2 needs positive z components — flip wt.z since it's on the transmission side
					float3 wt_l_g = make_float3(wt_l.x, wt_l.y, -wt_l.z);
					float  G2     = RGBMatHelpers::ggxG2(wt_l_g, wo_l, alpha);
					float  woDotH = fmaxf(dot(wo_l, h_l), 1e-7f);
					float  wtDotH = fabsf(dot(wt_l, h_l));
					float  dw     = etaI * woDotH + etaT * wtDotH;
					// weight = 4 * G2 * woDotH / G1wo  (F and eta² cancel in f/pdf)
					ray.m_Throughput *= 4.f * G2 * woDotH / fmaxf(G1wo, 1e-7f);
					bsdfPdf = (1.f - F_mf) * D * G1wo * (etaT * etaT) * wtDotH
					          / fmaxf(4.f * wo_l.z * dw * dw, 1e-7f);
					outOrigin       = hitPoint - normal * 1e-4f;
					if (entering) {
						ray.m_OuterIorQ      = RGBMatHelpers::quantizeIor(ray.m_IorCurr);
						ray.m_OuterMediumIdx = ray.m_MediumIdx;
						ray.m_MediumIdx      = mat.m_MediumIdx;
					} else {
						ray.m_MediumIdx      = ray.m_OuterMediumIdx;
						ray.m_OuterIorQ       = RGBMatHelpers::quantizeIor(1.f);
						ray.m_OuterMediumIdx  = 0u;
					}
					ray.m_IorCurr = etaT;
				}
			}

			ray.m_Origin      = outOrigin;
			ray.m_Direction   = wi;
			ray.m_BsdfPdf     = bsdfPdf;
			ray.m_RngState    = rng.m_State;
			ray.m_BounceCount += 1u;

			if (ray.m_BounceCount > rrMinBounce) {
				float p = fminf(fmaxf(fmaxf(ray.m_Throughput.x, fmaxf(ray.m_Throughput.y, ray.m_Throughput.z)), 0.01f), 0.95f);
				if (rng.nextFloat() > p) { ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return; }
				ray.m_Throughput /= p;
				ray.m_RngState    = rng.m_State;
			}

			raysOut[idx] = ray;
			return;
		}

		ray.m_Origin      = Core::offsetRay(hitPoint, normal);
		ray.m_Direction   = wi;
		ray.m_BsdfPdf     = bsdfPdf;
		ray.m_RngState    = rng.m_State;
		ray.m_BounceCount += 1u;

		// Russian roulette after rrMinBounce bounces
		if (ray.m_BounceCount > rrMinBounce) {
			float p = fminf(fmaxf(fmaxf(ray.m_Throughput.x, fmaxf(ray.m_Throughput.y, ray.m_Throughput.z)), 0.01f), 0.95f);
			if (rng.nextFloat() > p) { ray.flags |= RAY_FLAG_DEAD; raysOut[idx] = ray; return; }
			ray.m_Throughput /= p;
			ray.m_RngState    = rng.m_State;
		}

		raysOut[idx] = ray;
	}

	__global__ void ShadeKernelRGBEmissiveOnly(
		Core::GeometryBuffers geom,
		RayRGB* raysIn, Core::WavefrontHitRecord* records,
		Material* materials,
		uint32_t rayCount,
		float4* accBuffer, Core::LightBVH lightBvh)
	{
		uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
		if (idx >= rayCount) return;

		RayRGB ray = raysIn[idx];
		if (ray.flags & RAY_FLAG_DEAD) return;

		Core::WavefrontHitRecord h = records[idx];
		if (!h.m_Hit) return;

		uint16_t matId = geom.m_TriMatID[h.m_PrimIdx];
		Material mat   = materials[matId];
		if (mat.type != MaterialType::Emissive) return;

		// Back-face cull
		uint32_t i0 = geom.m_DevIndexBuffer[h.m_PrimIdx * 3 + 0];
		uint32_t i1 = geom.m_DevIndexBuffer[h.m_PrimIdx * 3 + 1];
		uint32_t i2 = geom.m_DevIndexBuffer[h.m_PrimIdx * 3 + 2];
		float3 normal = normalize(
			(1.f - h.m_U - h.m_V) * geom.m_DevVertexNorms[i0] +
			h.m_U                 * geom.m_DevVertexNorms[i1] +
			h.m_V                 * geom.m_DevVertexNorms[i2]);
		if (dot(normal, ray.m_Direction) > 0.f) return;

		bool prevDelta = (ray.flags & RAY_FLAG_DELTA) != 0;
		float w = 1.f;
		if (!prevDelta) {
			float p_light_area = Core::EmissiveHitPdf(lightBvh, h.m_PrimIdx, ray.m_Origin);
			if (p_light_area > 0.f) {
				float cosLight = fmaxf(dot(normal, -ray.m_Direction), 0.f);
				if (cosLight > 0.f) {
					float p_light_sa = p_light_area * h.t * h.t / cosLight;
					float denom = ray.m_BsdfPdf * ray.m_BsdfPdf + p_light_sa * p_light_sa;
					w = (denom > 0.f) ? ray.m_BsdfPdf * ray.m_BsdfPdf / denom : 1.f;
				}
			}
		}

		float3 L = ray.m_Throughput * mat.albedo * w;
		atomicAdd(&accBuffer[ray.pixelId].x, L.x);
		atomicAdd(&accBuffer[ray.pixelId].y, L.y);
		atomicAdd(&accBuffer[ray.pixelId].z, L.z);
	}
}
