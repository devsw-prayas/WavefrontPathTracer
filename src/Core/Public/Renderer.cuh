#pragma once
#include "RenderSettings.h"
#include "Camera.cuh"
#include "CoreUtils.h"
#include "LightBVH.h"
#include "EnvMap.h"
#include "Medium.h"
#include "Material.h"
#include "CornellScenes.h"
#include <Triangle.h>

namespace BsSLT::FlashPath::Core {
	struct Renderer final {
		// Render one scene with the RGB wavefront path tracer.
		// Handles geometry upload, BVH build, camera setup, and PPM write internally.
		static void rgbRender(const SceneDesc& scene, const RenderSettings& s, const char* outputPath);

		// Low-level RGB wavefront kernel launcher — takes already-uploaded GPU data.
		static void rgbRendererWavefront(
			unsigned int v_Width, unsigned int v_Height,
			GeometryBuffers geom,
			Camera camera,
			LightBVH lightBvh,
			RGB::Material* d_materials,
			EnvMap envMap,
			Medium* d_media,
			uint32_t mediaCount,
			float4* outFramebuffer,
			unsigned char defaultMediumIdx = 0,
			uint32_t spp = 64,
			uint32_t maxBounce = 8,
			uint32_t rrMinBounce = 4
		);
	};
}
