# WavefrontPathTracer

GPU-accelerated wavefront path tracer written in C++20 + CUDA, targeting NVIDIA RTX 30-series (SM_86).

---

## Build & Run

```powershell
cmake -B build
cmake --build build --config Release
.\build\Release\WavefrontPathTracer.exe
```

Output PPMs are written to `tests/`. All images below are **raw linear output** (gamma 2.2 only, no tone mapping).

---

## Render Gallery

### Material Lineup
Five spheres across a lit floor: red Lambertian · smooth gold GGX · rough copper GGX · smooth glass · rough glass.  
Exercises NEE + MIS across all BSDF types simultaneously.

![Sphere Lineup](assets/sphere_lineup.png)

---

### Mirror Room
Near-perfect silver GGX walls (roughness 0.02), soft emissive ceiling, three colored Lambertian props.  
Demonstrates multi-bounce specular chains and MIS with a large area emitter.

![Mirror Room](assets/mirror_room.png)

---

### Roughness Ramp
Gold conductor (exact Fresnel) from roughness 0.02 → 0.90 across seven spheres.  
Dark floor amplifies the transition from sharp mirror reflection to fully diffuse-like scattering.

![Roughness Ramp](assets/roughness_ramp.png)

---

### Volumetric Glow
Warm emissive sphere inside a room filled with blue-tinted forward-scattering fog (g = 0.75).  
Unbiased RGB free-path sampling with per-channel σ_t correction; shadow rays attenuated by the medium.

![Volumetric Glow](assets/volumetric_glow.png)

---

### Glass Sphere Gallery
Five dielectric spheres: IOR 1.2 / 1.5 / 1.8 (smooth), then IOR 1.5 frosted / rough.  
Shows how index of refraction and surface roughness reshape the transmitted and reflected light distributions.

![Glass Spheres](assets/glass_spheres.png)

---

## Architecture

The renderer uses a **ping-pong ray buffer** pattern. Each bounce iteration:

| Stage | Kernel | Description |
|---|---|---|
| Primary rays | `GeneratePrimaryRaysRGBKernel` | One thread per pixel, PCG32-seeded, sub-pixel jitter |
| Traversal | `TraversalKernelWavefront` | Stack-based BVH2 (H-PLOC), Möller–Trumbore, TLAS + BLAS |
| Shading | `ShadeKernelRGBWavefront` | NEE + BSDF sampling, MIS power heuristic (β=2), Russian roulette after bounce 4 |
| Accumulation | atomic add | Per-bounce radiance → `float4` accumulation buffer |

Rays are swapped (`raysA ↔ raysB`) after each bounce, up to a configurable max bounce depth.

**Default render parameters:** 1280 × 720 · 64 SPP · 8 max bounces

## Materials

| Type | Model |
|---|---|
| Lambertian | Cosine-weighted hemisphere sampling |
| GGX | VNDF sampling, Smith G2, exact conductor Fresnel or Schlick |
| Dielectric | Fresnel-weighted reflection/refraction, rough via GGX microfacets |
| Participating media | Unbiased RGB free-path, Henyey–Greenstein phase, NEE at scatter points |

## Dependencies

- [NexusBVH](external/NexusBVH) (MIT) — GPU BVH2 builder (H-PLOC), bundled under `external/`
- CUDA Toolkit (SM_86 target)

## License

MIT — see [LICENSE](LICENSE).
