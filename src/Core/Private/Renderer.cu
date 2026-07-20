#include "Renderer.cuh"
#include <chrono>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <BVH.h>
#include <BVHBuilder.h>
#include <Triangle.h>
#include <AABB.h>
#include <CudaMath.h>
#include "HitRecord.h"
#include "Traversal.cuh"
#include "Shade.cuh"
#include "FrameBuffer.cuh"
#include "LightBVHBuilder.h"
#include "LightBVH.h"
#include "CoreUtils.h"
#include "CornellGeometry.h"
#include "CornellScenes.h"
#include "MaterialDesc.h"

namespace BsSLT::FlashPath::Core {
	void Renderer::rgbRendererWavefront(
		unsigned int v_Width, unsigned int v_Height,
		GeometryBuffers geom, Camera camera,
		LightBVH lightBvh, RGB::Material* d_materials, EnvMap envMap,
		Medium* d_media, uint32_t mediaCount,
		float4* outFramebuffer, unsigned char defaultMediumIdx,
		uint32_t spp, uint32_t maxBounce, uint32_t rrMinBounce)
	{
		const uint32_t rayCount = v_Width * v_Height;
		const dim3 block2D(16, 16);
		const dim3 grid2D((v_Width + 15) / 16, (v_Height + 15) / 16);
		const dim3 block1D(128);
		const dim3 grid1D((rayCount + 127) / 128);

		RGB::RayRGB*        raysA;
		RGB::RayRGB*        raysB;
		WavefrontHitRecord* hits;
		float4*             accumBuffer;

		cudaMalloc(&raysA,       rayCount * sizeof(RGB::RayRGB));
		cudaMalloc(&raysB,       rayCount * sizeof(RGB::RayRGB));
		cudaMalloc(&hits,        rayCount * sizeof(WavefrontHitRecord));
		cudaMalloc(&accumBuffer, rayCount * sizeof(float4));
		cudaMemset(accumBuffer, 0, rayCount * sizeof(float4));

		const uint32_t samplesPerPixel = spp;
		const uint32_t maxBounces      = maxBounce;

		unsigned long long* d_bounceCounts;
		cudaMalloc(&d_bounceCounts, maxBounces * sizeof(unsigned long long));
		cudaMemset(d_bounceCounts, 0, maxBounces * sizeof(unsigned long long));

		auto t0 = std::chrono::steady_clock::now();

		for (uint32_t sampleIdx = 0; sampleIdx < samplesPerPixel; ++sampleIdx) {
			GeneratePrimaryRaysRGBKernel<<<grid2D, block2D>>>(camera, raysA, sampleIdx, defaultMediumIdx);
			for (uint32_t bounce = 0; bounce < maxBounces; ++bounce) {
				TraversalKernelWavefront<<<grid1D, block1D>>>(geom, raysA, hits, rayCount);
				RGB::ShadeKernelRGBWavefront<<<grid1D, block1D>>>(
					geom, raysA, hits, d_materials, raysB, rayCount, accumBuffer, lightBvh, envMap,
					d_media, mediaCount, &d_bounceCounts[bounce], rrMinBounce);
				RGB::RayRGB* tmp = raysA; raysA = raysB; raysB = tmp;
			}
			// Recover missing BSDF-strategy emitter contribution at max depth:
			// traverse the last BSDF-sampled rays and accumulate emissive hits only.
			TraversalKernelWavefront<<<grid1D, block1D>>>(geom, raysA, hits, rayCount);
			RGB::ShadeKernelRGBEmissiveOnly<<<grid1D, block1D>>>(
				geom, raysA, hits, d_materials, rayCount, accumBuffer, lightBvh);
		}

		cudaDeviceSynchronize();
		auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
		printf("Wavefront: %lld ms\n", dt_ms);

		{
			unsigned long long hBounceCounts[32];
			cudaMemcpy(hBounceCounts, d_bounceCounts, maxBounces * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
			const unsigned long long maxPossible = (unsigned long long)rayCount * samplesPerPixel;
			unsigned long long totalAlive = 0;
			for (uint32_t b = 0; b < maxBounces; ++b) totalAlive += hBounceCounts[b];
			double mraysPerSec = (totalAlive / 1e6) / (dt_ms / 1e3);
			printf("Alive rays entering shade (sum over %u SPP, max/bounce = %llu):\n", samplesPerPixel, maxPossible);
			for (uint32_t b = 0; b < maxBounces; ++b)
				printf("  bounce %u: %10llu  (%5.1f%%)\n", b, hBounceCounts[b], 100.0 * hBounceCounts[b] / maxPossible);
			printf("Total alive shade rays: %llu  =>  %.1f Mrays/s\n", totalAlive, mraysPerSec);
		}
		cudaFree(d_bounceCounts);

		std::vector<float4> hostFb(rayCount);
		cudaMemcpy(hostFb.data(), accumBuffer, rayCount * sizeof(float4), cudaMemcpyDeviceToHost);
		for (uint32_t i = 0; i < rayCount; ++i) {
			outFramebuffer[i] = {
				hostFb[i].x / samplesPerPixel,
				hostFb[i].y / samplesPerPixel,
				hostFb[i].z / samplesPerPixel,
				1.f
			};
		}

		cudaFree(raysA);
		cudaFree(raysB);
		cudaFree(hits);
		cudaFree(accumBuffer);
	}

	void Renderer::rgbRender(const SceneDesc& sd, const RenderSettings& s, const char* outputPath) {
		const uint32_t W = s.width, H = s.height, NPIX = W * H;

		// Build CPU geometry — custom geometry (if provided) takes precedence over the
		// CornellVariant-driven builder, so non-Cornell scenes can supply arbitrary geometry.
		std::vector<float3>        hPos, hNorms;
		std::vector<NXB::Triangle> hTris;
		std::vector<uint16_t>      hMatIds;
		if (!sd.customTris.empty()) {
			hPos = sd.customPos; hNorms = sd.customNorms;
			hTris = sd.customTris; hMatIds = sd.customMatIds;
		} else {
			buildCornellGeometry(sd.variant, hPos, hNorms, hTris, hMatIds);
		}
		const uint32_t nV = (uint32_t)hPos.size(), nT = (uint32_t)hTris.size();
		std::vector<uint32_t> hIdx(nV); for (uint32_t i = 0; i < nV; ++i) hIdx[i] = i;

		// RGB materials
		std::vector<RGB::Material> hMats;
		hMats.reserve(sd.mats.size());
		for (const auto& d : sd.mats) hMats.push_back(d.rgb);

		// Upload geometry + materials
		float3*        d_pos;    float3*        d_norms;   uint32_t*      d_idx;
		NXB::Triangle* d_tris;   uint16_t*      d_matIds;  Instance*      d_inst;
		RGB::Material* d_mats;
		cudaMalloc(&d_pos,    nV * sizeof(float3));
		cudaMalloc(&d_norms,  nV * sizeof(float3));
		cudaMalloc(&d_idx,    nV * sizeof(uint32_t));
		cudaMalloc(&d_tris,   nT * sizeof(NXB::Triangle));
		cudaMalloc(&d_matIds, nT * sizeof(uint16_t));
		cudaMalloc(&d_mats,   hMats.size() * sizeof(RGB::Material));
		cudaMemcpy(d_pos,    hPos.data(),    nV * sizeof(float3),        cudaMemcpyHostToDevice);
		cudaMemcpy(d_norms,  hNorms.data(),  nV * sizeof(float3),        cudaMemcpyHostToDevice);
		cudaMemcpy(d_idx,    hIdx.data(),    nV * sizeof(uint32_t),      cudaMemcpyHostToDevice);
		cudaMemcpy(d_tris,   hTris.data(),   nT * sizeof(NXB::Triangle), cudaMemcpyHostToDevice);
		cudaMemcpy(d_matIds, hMatIds.data(), nT * sizeof(uint16_t),      cudaMemcpyHostToDevice);
		cudaMemcpy(d_mats,   hMats.data(),   hMats.size() * sizeof(RGB::Material), cudaMemcpyHostToDevice);

		// Participating media (optional — empty for scenes with no fog)
		Medium* d_media = nullptr;
		if (!sd.media.empty()) {
			cudaMalloc(&d_media, sd.media.size() * sizeof(Medium));
			cudaMemcpy(d_media, sd.media.data(), sd.media.size() * sizeof(Medium), cudaMemcpyHostToDevice);
		}

		NXB::BVH2 blas = NXB::BuildBVH2(d_tris, nT);
		Instance hInst{};
		hInst.m_Transform[0]=make_float4(1,0,0,0); hInst.m_Transform[1]=make_float4(0,1,0,0);
		hInst.m_Transform[2]=make_float4(0,0,1,0);
		hInst.m_InvTransform[0]=make_float4(1,0,0,0); hInst.m_InvTransform[1]=make_float4(0,1,0,0);
		hInst.m_InvTransform[2]=make_float4(0,0,1,0);
		hInst.m_Blas=blas; hInst.m_FirstTri=0;
		cudaMalloc(&d_inst, sizeof(Instance)); cudaMemcpy(d_inst, &hInst, sizeof(Instance), cudaMemcpyHostToDevice);

		NXB::AABB hAabb{{-1.1f,-1.1f,-1.1f},{1.1f,1.1f,1.1f}};
		NXB::AABB* d_aabb; cudaMalloc(&d_aabb, sizeof(NXB::AABB));
		cudaMemcpy(d_aabb, &hAabb, sizeof(NXB::AABB), cudaMemcpyHostToDevice);
		NXB::BVH2 tlas = NXB::BuildBVH2(d_aabb, 1); cudaFree(d_aabb);

		GeometryBuffers geom{};
		geom.m_DevVertexPos=d_pos; geom.m_DevVertexNorms=d_norms; geom.m_DevIndexBuffer=d_idx;
		geom.m_BvhTris=d_tris; geom.m_DevInstances=d_inst; geom.m_TriMatID=d_matIds;
		geom.m_VertCount=nV; geom.m_TrisCount=nT; geom.m_InstCount=1; geom.m_Tlas=tlas;

		LightBVH lightBvh = BuildLightBVH(hPos.data(), hIdx.data(), hMatIds.data(), nT, hMats.data());
		EnvMap   envMap   = ConstEnvMap(sd.envColor);

		// Camera
		float3 worldUp = make_float3(0,1,0);
		Camera cam{};
		cam.m_Origin      = s.camOrigin;
		cam.m_Forward     = normalize(s.camLookAt - s.camOrigin);
		cam.m_Right       = normalize(cross(cam.m_Forward, worldUp));
		cam.m_Up          = cross(cam.m_Right, cam.m_Forward);
		cam.m_HalfTanFovY = tanf(s.camFovY * 0.5f * 3.14159265358979f / 180.f);
		cam.m_AspectRatio = (float)W / (float)H;
		cam.m_LensRadius  = s.lensRadius; cam.m_FocusDist = s.focusDist;
		cam.m_Width=W; cam.m_Height=H;

		// Render
		float4* fb = new float4[NPIX];
		rgbRendererWavefront(W, H, geom, cam, lightBvh, d_mats, envMap,
		                     d_media, (uint32_t)sd.media.size(), fb, sd.defaultMediumIdx,
		                     s.spp, s.maxBounce, s.rrMinBounce);

		// Write PPM: exposureEV + gamma 2.2
		if (FILE* f = fopen(outputPath, "w")) {
			fprintf(f, "P3\n%u %u\n255\n", W, H);
			float ev = powf(2.f, s.exposureEV);
			for (uint32_t i = 0; i < NPIX; ++i) {
				float r = powf(fmaxf(fb[i].x * ev, 0.f), 1.f/2.2f);
				float g = powf(fmaxf(fb[i].y * ev, 0.f), 1.f/2.2f);
				float b = powf(fmaxf(fb[i].z * ev, 0.f), 1.f/2.2f);
				fprintf(f, "%d %d %d\n",
				    (int)(fminf(r,1.f)*255.f+0.5f),
				    (int)(fminf(g,1.f)*255.f+0.5f),
				    (int)(fminf(b,1.f)*255.f+0.5f));
			}
			fclose(f);
			fprintf(stdout, "[RGB] Written: %s\n", outputPath);
		}
		delete[] fb;

		cudaFree(d_pos); cudaFree(d_norms); cudaFree(d_idx);
		cudaFree(d_tris); cudaFree(d_matIds); cudaFree(d_inst); cudaFree(d_mats);
		if (d_media) cudaFree(d_media);
		NXB::FreeDeviceBVH(blas); NXB::FreeDeviceBVH(tlas);
		FreeLightBVH(lightBvh); FreeEnvMap(envMap);
	}
}
