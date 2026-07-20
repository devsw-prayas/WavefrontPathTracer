# WavefrontPathTracer

GPU-accelerated wavefront path tracer written in C++20 + CUDA, targeting NVIDIA RTX 30-series (SM_86).

---

## Build & Run

```powershell
git clone --recurse-submodules https://github.com/devsw-prayas/WavefrontPathTracer.git
cmake -B build
cmake --build build --config Release
.\build\Release\WavefrontPathTracer.exe
```

If you already cloned without `--recurse-submodules`, run `git submodule update --init` first.

Running the executable renders all four demo scenes below in sequence and writes each as a PPM to `tests/`. All images are **raw linear output** (gamma 2.2 only, no tone mapping).

---

## How to Use

### Rendering the existing scenes

Just build and run — `src/RGB/Private/Main.cu` calls each scene builder in `src/Core/Public/DemoScenes.h` and renders it with `Renderer::rgbRender`. No arguments or scene selection; it always renders the full set.

### Adding a new scene

A scene is a function in `DemoScenes.h` returning a `DemoScene { SceneDesc scene; RenderSettings settings; }`. The pattern every existing scene follows:

1. **Build geometry** into local `std::vector<float3> pos, norms`, `std::vector<NXB::Triangle> tris`, `std::vector<uint16_t> matIds`, using the helpers in `src/Core/Public/CornellGeometry.h`:
   - `cornellAppendQuad` / `cornellAppendTri` — raw geometry, any position/normal/material
   - `appendCornellSphere` — UV sphere at any center/radius
   - `appendCornellWalls` / `appendOpenFloor` — a closed box or an open floor + backdrop
   - `appendBox` / `appendCube` — axis-aligned boxes (independent or uniform half-extents)
   - `appendMengerSponge` — procedural fractal geometry
   - `appendCornellLight` — a rectangular area light quad
2. **Build a material list** (`std::vector<MaterialDesc>`) — index into it via the `matId` passed to each geometry call above. `MaterialDesc::Type` is `Lambertian`, `GGX`, `Dielectric`, or `Emissive`; see `src/Core/Public/Material.h` for the underlying `RGB::Material` fields (albedo/F0, roughness, IOR, conductor kappa).
3. **Assign to a `SceneDesc`**: set `name`, `rgbPath` (output file), `mats`, and `customPos`/`customNorms`/`customTris`/`customMatIds` (these take priority over the legacy `CornellVariant` enum path in `CornellScenes.h`). Optionally set `envColor` for ambient fill, or `media` + `defaultMediumIdx` for participating-media fog (see below).
4. **Set a `RenderSettings`**: camera (`camOrigin`/`camLookAt`/`camFovY`), `spp`, `maxBounce`, `rrMinBounce`, `exposureEV`. Each scene owns its own settings — there's no shared global config.
5. Add a call to your new function in the `scenes[]` array in `Main.cu`.

### Adding fog to a scene

```cpp
Medium fog{};
fog.sigma_s = make_float3(0.08f, 0.09f, 0.12f); // scattering coefficient per channel
fog.sigma_a = make_float3(0.01f, 0.01f, 0.01f); // absorption coefficient per channel
fog.sigma_t = make_float3(fog.sigma_a.x + fog.sigma_s.x, fog.sigma_a.y + fog.sigma_s.y, fog.sigma_a.z + fog.sigma_s.z);
fog.g = 0.6f; // Henyey-Greenstein anisotropy, -1..1 (0 = isotropic, >0 = forward scattering)
sd.media = { fog };
sd.defaultMediumIdx = 1; // every primary ray starts inside media[0]
```

A dense room-scale fog needs a short mean free path (`1/sigma_t`) relative to the scene's world-unit scale — for a ~2 unit room, `sigma_t` around 0.1–0.3 reads as a light haze, and much above ~1 starts to look like opaque smoke and will eat most of your light budget. Tune `sigma_s`/`sigma_a` relative to how big the room actually is, not in isolation.

### Nested dielectrics

Materials with `Type::Dielectric` correctly restore the enclosing medium's IOR when a ray exits — so a smaller glass shape fully enclosed inside a larger one (e.g. `crystalClusterScene`'s gem-in-shell pairs) refracts correctly through both boundaries. This only tracks one level of nesting (see the comment on `RayRGB::m_OuterMediumIdx` in `src/RGB/Public/RayRGB.h`) — three or more nested boundaries won't restore correctly past the second exit.

---

## Render Gallery

### Crystal Cluster
Six glass/gem shapes of varying IOR and roughness clustered asymmetrically — two are true nested pairs (a smaller gem fully enclosed in a larger shell). A single warm key light through cool-tinted fog casts overlapping caustics and refracted shafts across the group.

![Crystal Cluster](assets/crystal_cluster.png)

---

### Fractal Monolith
A Menger sponge lit from directly behind, so god-ray shafts pour through its own holes instead of a separate slit wall. Dark weathered-metal material contrasts against the bright shafts, with dense cool fog making the beams visible.

![Fractal Monolith](assets/fractal_monolith.png)

---

### Metal Garden
An irregular cluster of GGX conductor spheres — exact-Fresnel gold (Johnson-Christy) plus Schlick-approximated silver, copper, and bronze at varying roughness — rim-lit through light haze from a low, upward-angled camera.

![Metal Garden](assets/metal_garden.png)

---

### God-Ray Sanctuary
A room with two slit cutouts at different heights and color temperatures, plus a glass sphere positioned in one beam's path to bend it into a visible in-fog caustic bloom rather than just a wall hotspot.

![God-Ray Sanctuary](assets/godray_sanctuary.png)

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

## Materials

| Type | Model |
|---|---|
| Lambertian | Cosine-weighted hemisphere sampling |
| GGX | VNDF sampling, Smith G2, exact conductor Fresnel or Schlick |
| Dielectric | Fresnel-weighted reflection/refraction, rough via GGX microfacets, depth-2 nested-IOR restore on exit |
| Participating media | Unbiased RGB free-path (null-scattering), Henyey–Greenstein phase, NEE at scatter points |

## Dependencies

- [NexusBVH](https://github.com/devsw-prayas/NexusBVH-FlashPath) (MIT) — GPU BVH2 builder (H-PLOC) by [StokastX](https://github.com/StokastX/NexusBVH), pulled in as a git submodule under `external/`
- CUDA Toolkit (SM_86 target)

## License

MIT — see [LICENSE](LICENSE).
