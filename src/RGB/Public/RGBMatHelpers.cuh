#pragma once
#include <cuda_runtime.h>
#include <CudaMath.h>

namespace BsSLT::FlashPath::RGB {
	struct RGBMatHelpers final {
		static constexpr float PI = 3.14159265358979323846f;

		__device__ __forceinline__ static void buildONB(const float3& normal, float3& tangent, float3& bitangent) {
			float3 a = (fabsf(normal.z) < 0.999f) ? make_float3(0, 0, 1) : make_float3(1, 0, 0);
			tangent = normalize(cross(a, normal));
			bitangent = cross(normal, tangent);
		}

		__device__ __forceinline__ static float3 sampleCosineHemisphere(float2 u) {
			float phi = 2 * PI * u.x;
			float r = sqrt(u.y);
			float x = r * cos(phi);
			float y = r * sin(phi);
			float z = sqrt(1 - u.y);
			return make_float3(x, y, z);
		}

		__device__ __forceinline__ static float3 toWorld(const float3& localDir, const float3& normal, const float3& tangent, const float3& bitangent) {
			return normalize(localDir.x * tangent + localDir.y * bitangent + localDir.z * normal);
		}

		__device__ __forceinline__ static float lambertianPdf(const float3& wi, const float3& normal) {
			return max(dot(wi, normal), 0.f) / PI;
		}

		__device__ __forceinline__ static float3 evalLambertian(const float3& albedo) {
			return albedo / PI;
		}

		__device__ __forceinline__ static void sampleLambertian(const float3& normal, float2 u, float3& wi, float& pdf) {
			float3 tangent, bitangent;
			buildONB(normal, tangent, bitangent);
			float3 localDir = sampleCosineHemisphere(u);
			wi = toWorld(localDir, normal, tangent, bitangent);
			pdf = lambertianPdf(wi, normal);
		}

		// Exact Fresnel for absorbing conductors (complex IOR = eta + i·kappa).
		// Per-channel: eta and kappa are real-valued RGB representations of n and k.
		__device__ __forceinline__ static float conductorFresnelChan(float n, float k, float cosI) {
			float sin2i = fmaxf(0.f, 1.f - cosI * cosI);
			// η² = (n+ik)²
			float etaSq_re = n*n - k*k, etaSq_im = 2.f*n*k;
			float etaSqAbs2 = etaSq_re*etaSq_re + etaSq_im*etaSq_im;
			// sin²θt = sin²θi / η²  (complex division)
			float sin2t_re =  sin2i * etaSq_re / etaSqAbs2;
			float sin2t_im = -sin2i * etaSq_im / etaSqAbs2;
			// cosθt = sqrt(1 - sin²θt)  (principal square root)
			float c2t_re = 1.f - sin2t_re, c2t_im = -sin2t_im;
			float mag = sqrtf(c2t_re*c2t_re + c2t_im*c2t_im);
			float ct_re = sqrtf(fmaxf(0.f, 0.5f*(mag + c2t_re)));
			float ct_im = copysignf(sqrtf(fmaxf(0.f, 0.5f*(mag - c2t_re))), c2t_im);
			// r_parl = (η·cosθi - cosθt) / (η·cosθi + cosθt)
			float ec_re = n*cosI, ec_im = k*cosI;
			float rp_n2 = (ec_re-ct_re)*(ec_re-ct_re) + (ec_im-ct_im)*(ec_im-ct_im);
			float rp_d2 = (ec_re+ct_re)*(ec_re+ct_re) + (ec_im+ct_im)*(ec_im+ct_im);
			// r_perp = (cosθi - η·cosθt) / (cosθi + η·cosθt),  η·cosθt = (n+ik)·(ct_re+i·ct_im)
			float ect_re = n*ct_re - k*ct_im, ect_im = k*ct_re + n*ct_im;
			float rs_n2 = (cosI-ect_re)*(cosI-ect_re) + ect_im*ect_im;
			float rs_d2 = (cosI+ect_re)*(cosI+ect_re) + ect_im*ect_im;
			return 0.5f * (rp_n2 / fmaxf(rp_d2, 1e-10f) + rs_n2 / fmaxf(rs_d2, 1e-10f));
		}

		__device__ __forceinline__ static float3 conductorFresnel(float3 eta, float3 kappa, float cosTheta) {
			cosTheta = fmaxf(0.f, fminf(1.f, cosTheta));
			return make_float3(
				conductorFresnelChan(eta.x, kappa.x, cosTheta),
				conductorFresnelChan(eta.y, kappa.y, cosTheta),
				conductorFresnelChan(eta.z, kappa.z, cosTheta));
		}

		__device__ __forceinline__ static float3 schlickFresnel(float3 f0, float cosTheta) {
			float t = powf(1.f - cosTheta, 5.f);
			return f0 + (make_float3(1.f, 1.f, 1.f) - f0) * t;
		}

		__device__ __forceinline__ static float evalGGX(float3 h, float alpha) {
			float a2 = alpha * alpha;
			float d = h.z * h.z * (a2 - 1.f) + 1.f;
			return a2 / (PI * d * d);
		}

		__device__ __forceinline__ static float ggxG2(float3 wi, float3 wo, float alpha) {
			float a2 = alpha * alpha;
			float denom = wo.z * sqrtf(a2 + (1.f - a2) * wi.z * wi.z)
				+ wi.z * sqrtf(a2 + (1.f - a2) * wo.z * wo.z);
			return 0.5f / fmaxf(denom, 1e-7f);
		}

		__device__ __forceinline__ static float3 sampleGGXVNDF(float3 ve, float alpha, float2 u) {
			// Heitz 2018 — "Sampling the GGX Distribution of Visible Normals"
			float3 Vh = normalize(make_float3(alpha * ve.x, alpha * ve.y, ve.z));

			float3 T1 = (Vh.z < 0.9999f) ? normalize(cross(make_float3(0.f, 0.f, 1.f), Vh))
				: make_float3(1.f, 0.f, 0.f);
			float3 T2 = cross(Vh, T1);

			float r = sqrtf(u.x);
			float phi = 2.f * PI * u.y;
			float t1 = r * cosf(phi);
			float t2 = r * sinf(phi);

			float s = 0.5f * (1.f + Vh.z);
			t2 = (1.f - s) * sqrtf(fmaxf(0.f, 1.f - t1 * t1)) + s * t2;

			float3 Nh = t1 * T1 + t2 * T2 + sqrtf(fmaxf(0.f, 1.f - t1 * t1 - t2 * t2)) * Vh;

			return normalize(make_float3(alpha * Nh.x, alpha * Nh.y, fmaxf(0.f, Nh.z)));
		}

		__device__ __forceinline__ static float fresnelDielectric(float cosThetaI, float etaI, float etaT) {
			if (cosThetaI < 0) {
				etaI = etaI + etaT;
				etaT = etaI - etaT;
				etaI = etaI - etaT;
				cosThetaI = fabsf(cosThetaI);
			}

			float sinTheta2 = 1 - cosThetaI * cosThetaI;
			float d = etaI / etaT;
			sinTheta2 = d * d * sinTheta2;
			if (sinTheta2 >= 1.f) return 1.f; // TIR Occurred
			float cosThetaT = sqrt(1 - sinTheta2);

			float Rs = (etaI * cosThetaI - etaT * cosThetaT) / (etaI * cosThetaI + etaT * cosThetaT);
			float Rp = (etaT * cosThetaI - etaI * cosThetaT) / (etaT * cosThetaI + etaI * cosThetaT);
			return 0.5f * (Rs * Rs + Rp * Rp);
		}

		__device__ __forceinline__ static bool refract(float3 wi, float3 n, float eta, float3& wt) {
			float cosThetaI  = dot(-wi, n);
			float sin2ThetaT = eta * eta * fmaxf(0.f, 1.f - cosThetaI * cosThetaI);
			if (sin2ThetaT >= 1.f) return false;
			float cosThetaT = sqrtf(1.f - sin2ThetaT);
			wt = normalize(eta * wi + (eta * cosThetaI - cosThetaT) * n);
			return true;
		}

		// Quantized IOR for the "outer" medium a dielectric ray must restore on exit.
		// Range [1.00, 3.55], 0.01 precision — plenty for glass/water/gems, fits in 1 byte
		// so nested-dielectric tracking costs zero RayRGB struct growth.
		__device__ __forceinline__ static unsigned char quantizeIor(float ior) {
			return (unsigned char)fminf(fmaxf((ior - 1.f) * 100.f, 0.f), 255.f);
		}

		__device__ __forceinline__ static float dequantizeIor(unsigned char q) {
			return 1.f + (float)q / 100.f;
		}

		__device__ __forceinline__ static bool sampleGGXVNDFTransmission(
			float3 wo_l, float alpha, float eta, float2 u, float3& wt_l, float& pdf)
		{
			float3 h_l = sampleGGXVNDF(wo_l, alpha, u);

			// h_l points to same side as wo_l; for refract convention wi points toward surface
			float3 wi_l = -wo_l;
			float3 n_l  = h_l;
			if (!refract(wi_l, n_l, eta, wt_l)) return false;

			// wt_l must go through the surface (opposite hemisphere from wo_l)
			if (wt_l.z >= 0.f) return false;

			float  a2      = alpha * alpha;
			float  D       = evalGGX(h_l, alpha);
			float  G1wo    = 2.f * wo_l.z / (wo_l.z + sqrtf(a2 + (1.f - a2) * wo_l.z * wo_l.z));
			float  vndfPdf = D * G1wo / fmaxf(4.f * wo_l.z, 1e-7f);

			float  woDotH  = fmaxf(dot(wo_l, h_l), 1e-7f);
			float  wtDotH  = fabsf(dot(wt_l, h_l));
			float  denom   = eta * woDotH + wtDotH;
			float  jacobian = wtDotH / fmaxf(denom * denom, 1e-7f);

			pdf = vndfPdf * jacobian;
			return true;
		}
	};
}