#pragma once
// Shared Cornell box geometry.
// Include in any TU that needs to construct the Cornell box scene geometry.
#include <Triangle.h>
#include <CudaMath.h>
#include <vector>
#include <cstdint>

namespace BsSLT::FlashPath::Core {

// ── Material parameters ───────────────────────────────────────────────────────
// RGB linear-sRGB reference values.

static constexpr float  CORNELL_ALBEDO_WHITE = 0.73f;

// Red wall target: sRGB (0.63, 0.06, 0.04)
// base=0.04 sets B floor; amp=0.59 → peak ρ=0.63; σ=25nm → G≈0.06 at Δλ=65nm from peak
static constexpr float  CORNELL_RED_R        = 0.63f;
static constexpr float  CORNELL_RED_G        = 0.06f;
static constexpr float  CORNELL_RED_B        = 0.04f;
static constexpr float  CORNELL_RED_PEAK     = 620.f;
static constexpr float  CORNELL_RED_SIGMA    =  25.f;
static constexpr float  CORNELL_RED_BASE     = 0.04f;
static constexpr float  CORNELL_RED_AMP      = 0.59f;

// Green wall target: sRGB (0.06, 0.50, 0.08)
// base=0.06 sets R floor; amp=0.44 → peak ρ=0.50
static constexpr float  CORNELL_GREEN_R      = 0.06f;
static constexpr float  CORNELL_GREEN_G      = 0.50f;
static constexpr float  CORNELL_GREEN_B      = 0.08f;
static constexpr float  CORNELL_GREEN_PEAK   = 530.f;
static constexpr float  CORNELL_GREEN_SIGMA  =  25.f;
static constexpr float  CORNELL_GREEN_BASE   = 0.06f;
static constexpr float  CORNELL_GREEN_AMP    = 0.44f;

// Emissive light: sRGB (7.0, 6.6, 5.8).
static constexpr float  CORNELL_EMIT_R       = 7.0f;
static constexpr float  CORNELL_EMIT_G       = 6.6f;
static constexpr float  CORNELL_EMIT_B       = 5.8f;

// ── Light parameters ─────────────────────────────────────────────────────────
// Horizontal quad at CORNELL_LIGHT_Y, centered at (CORNELL_LIGHT_CX, _, CORNELL_LIGHT_CZ),
// half-extents (CORNELL_LIGHT_SX, CORNELL_LIGHT_SZ). Normal = {0,-1,0} (faces into room).
static constexpr float CORNELL_LIGHT_Y  = 0.72f;
static constexpr float CORNELL_LIGHT_CX = 0.f;
static constexpr float CORNELL_LIGHT_CZ = 0.f;
static constexpr float CORNELL_LIGHT_SX = 0.24f;
static constexpr float CORNELL_LIGHT_SZ = 0.24f;

// ── Geometry helpers ──────────────────────────────────────────────────────────

inline void cornellAppendTri(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    float3 a, float3 b, float3 c, float3 n, uint16_t matId)
{
    pos.push_back(a); norms.push_back(n);
    pos.push_back(b); norms.push_back(n);
    pos.push_back(c); norms.push_back(n);
    tris.push_back({ a, b, c });
    matIds.push_back(matId);
}

inline void cornellAppendQuad(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    float3 v0, float3 v1, float3 v2, float3 v3, float3 n, uint16_t matId)
{
    cornellAppendTri(pos, norms, tris, matIds, v0, v1, v2, n, matId);
    cornellAppendTri(pos, norms, tris, matIds, v0, v2, v3, n, matId);
}

// Five-wall box [-1,1]³ (no front face). Assigns material IDs per face.
// matLeft  = x=-1 wall, matRight = x=+1 wall.
inline void appendCornellWalls(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    uint16_t matFloor, uint16_t matCeil, uint16_t matBack,
    uint16_t matLeft,  uint16_t matRight)
{
    cornellAppendQuad(pos,norms,tris,matIds, {-1,-1,-1},{1,-1,-1},{1,-1,1},{-1,-1,1}, {0,1,0},  matFloor);
    cornellAppendQuad(pos,norms,tris,matIds, {-1,1,-1},{-1,1,1},{1,1,1},{1,1,-1},    {0,-1,0}, matCeil);
    cornellAppendQuad(pos,norms,tris,matIds, {-1,-1,-1},{-1,1,-1},{1,1,-1},{1,-1,-1}, {0,0,1},  matBack);
    cornellAppendQuad(pos,norms,tris,matIds, {-1,-1,-1},{-1,-1,1},{-1,1,1},{-1,1,-1}, {1,0,0},  matLeft);
    cornellAppendQuad(pos,norms,tris,matIds, {1,-1,-1},{1,1,-1},{1,1,1},{1,-1,1},    {-1,0,0}, matRight);
}

// Sphere tessellation (32 stacks × 64 slices).
inline void appendCornellSphere(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    float3 center, float radius, uint16_t matId,
    int stacks = 32, int slices = 64)
{
    constexpr float PI = 3.14159265358979f;
    auto pt = [&](int s, int j) {
        float theta = PI * s / stacks;
        float phi   = 2.f * PI * j / slices;
        return make_float3(center.x + radius * sinf(theta) * cosf(phi),
                           center.y + radius * cosf(theta),
                           center.z + radius * sinf(theta) * sinf(phi));
    };
    auto nm = [&](float3 p) {
        return normalize(make_float3(p.x - center.x, p.y - center.y, p.z - center.z));
    };
    auto push = [&](float3 a, float3 b, float3 c) {
        pos.push_back(a); norms.push_back(nm(a));
        pos.push_back(b); norms.push_back(nm(b));
        pos.push_back(c); norms.push_back(nm(c));
        tris.push_back({a, b, c}); matIds.push_back(matId);
    };
    for (int j = 0; j < slices; ++j)
        push(pt(0,0), pt(1,j), pt(1,(j+1)%slices));
    for (int s = 1; s < stacks-1; ++s)
        for (int j = 0; j < slices; ++j) {
            int jn = (j+1)%slices;
            push(pt(s,j), pt(s+1,j), pt(s+1,jn));
            push(pt(s,j), pt(s+1,jn), pt(s,jn));
        }
    for (int j = 0; j < slices; ++j)
        push(pt(stacks-1,j), pt(stacks,0), pt(stacks-1,(j+1)%slices));
}

// Open floor + optional backdrop wall (no ceiling/side walls) — for scenes that shouldn't
// read as a boxed-in Cornell room. Floor spans [-halfExtent,halfExtent] in XZ at y=floorY;
// the backdrop wall (if included) sits at z=-halfExtent, spanning y=[floorY, floorY+wallHeight].
inline void appendOpenFloor(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    uint16_t matFloor, uint16_t matBack,
    float halfExtent = 2.f, float floorY = -1.f, float wallHeight = 2.f,
    bool includeBackWall = true)
{
    cornellAppendQuad(pos, norms, tris, matIds,
        {-halfExtent, floorY, -halfExtent}, {halfExtent, floorY, -halfExtent},
        {halfExtent, floorY, halfExtent}, {-halfExtent, floorY, halfExtent},
        {0.f, 1.f, 0.f}, matFloor);

    if (includeBackWall) {
        cornellAppendQuad(pos, norms, tris, matIds,
            {-halfExtent, floorY, -halfExtent}, {-halfExtent, floorY + wallHeight, -halfExtent},
            {halfExtent, floorY + wallHeight, -halfExtent}, {halfExtent, floorY, -halfExtent},
            {0.f, 0.f, 1.f}, matBack);
    }
}

// Axis-aligned box with independent per-axis half-extents (unlike appendCube's uniform
// size) — for book-spine / shelf-plank shapes that aren't cubic. All 6 faces outward-facing.
inline void appendBox(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    float3 center, float3 halfExtents, uint16_t matId)
{
    float3 h = halfExtents;
    float3 c[8] = {
        {center.x-h.x, center.y-h.y, center.z-h.z}, {center.x+h.x, center.y-h.y, center.z-h.z},
        {center.x+h.x, center.y-h.y, center.z+h.z}, {center.x-h.x, center.y-h.y, center.z+h.z},
        {center.x-h.x, center.y+h.y, center.z-h.z}, {center.x+h.x, center.y+h.y, center.z-h.z},
        {center.x+h.x, center.y+h.y, center.z+h.z}, {center.x-h.x, center.y+h.y, center.z+h.z},
    };
    cornellAppendQuad(pos, norms, tris, matIds, c[0], c[3], c[2], c[1], {0.f,-1.f, 0.f}, matId); // bottom
    cornellAppendQuad(pos, norms, tris, matIds, c[4], c[5], c[6], c[7], {0.f, 1.f, 0.f}, matId); // top
    cornellAppendQuad(pos, norms, tris, matIds, c[3], c[2], c[6], c[7], {0.f, 0.f, 1.f}, matId); // front (+z)
    cornellAppendQuad(pos, norms, tris, matIds, c[1], c[0], c[4], c[5], {0.f, 0.f,-1.f}, matId); // back (-z)
    cornellAppendQuad(pos, norms, tris, matIds, c[2], c[1], c[5], c[6], {1.f, 0.f, 0.f}, matId); // right (+x)
    cornellAppendQuad(pos, norms, tris, matIds, c[0], c[4], c[7], c[3], {-1.f,0.f, 0.f}, matId); // left (-x)
}

// Axis-aligned solid cube, all 6 faces outward-facing. Building block for appendMengerSponge.
inline void appendCube(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    float3 center, float size, uint16_t matId)
{
    float h = size * 0.5f;
    float3 c[8] = {
        {center.x-h, center.y-h, center.z-h}, {center.x+h, center.y-h, center.z-h},
        {center.x+h, center.y-h, center.z+h}, {center.x-h, center.y-h, center.z+h},
        {center.x-h, center.y+h, center.z-h}, {center.x+h, center.y+h, center.z-h},
        {center.x+h, center.y+h, center.z+h}, {center.x-h, center.y+h, center.z+h},
    };
    cornellAppendQuad(pos, norms, tris, matIds, c[0], c[3], c[2], c[1], {0.f,-1.f, 0.f}, matId); // bottom
    cornellAppendQuad(pos, norms, tris, matIds, c[4], c[5], c[6], c[7], {0.f, 1.f, 0.f}, matId); // top
    cornellAppendQuad(pos, norms, tris, matIds, c[3], c[2], c[6], c[7], {0.f, 0.f, 1.f}, matId); // front (+z)
    cornellAppendQuad(pos, norms, tris, matIds, c[1], c[0], c[4], c[5], {0.f, 0.f,-1.f}, matId); // back (-z)
    cornellAppendQuad(pos, norms, tris, matIds, c[2], c[1], c[5], c[6], {1.f, 0.f, 0.f}, matId); // right (+x)
    cornellAppendQuad(pos, norms, tris, matIds, c[0], c[4], c[7], c[3], {-1.f,0.f, 0.f}, matId); // left (-x)
}

// Procedural Menger sponge, built by recursive subdivision instead of the sphere/quad helpers —
// stresses the BVH with genuine geometric complexity. Each level splits a cube into a 3x3x3 grid
// of sub-cubes and keeps 20 of 27 (drops the center + the 6 face-center cubes). depth=0 emits a
// single solid cube (the recursion base case); depth=2 (~400 cubes, ~4800 tris) is a good default.
inline void appendMengerSponge(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    float3 center, float size, int depth, uint16_t matId)
{
    if (depth <= 0) {
        appendCube(pos, norms, tris, matIds, center, size, matId);
        return;
    }
    float sub = size / 3.f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) {
                int midCount = (i == 1) + (j == 1) + (k == 1);
                if (midCount >= 2) continue; // drop center cube + 6 face-center cubes
                float3 subCenter = {
                    center.x + (i - 1) * sub,
                    center.y + (j - 1) * sub,
                    center.z + (k - 1) * sub
                };
                appendMengerSponge(pos, norms, tris, matIds, subCenter, sub, depth - 1, matId);
            }
}

// Standard Cornell light quad: uses the shared constants above.
inline void appendCornellLight(
    std::vector<float3>&        pos,
    std::vector<float3>&        norms,
    std::vector<NXB::Triangle>& tris,
    std::vector<uint16_t>&      matIds,
    uint16_t matId,
    float cx = CORNELL_LIGHT_CX, float cz = CORNELL_LIGHT_CZ,
    float sx = CORNELL_LIGHT_SX, float sz = CORNELL_LIGHT_SZ,
    float y  = CORNELL_LIGHT_Y)
{
    cornellAppendQuad(pos, norms, tris, matIds,
        {cx-sx, y, cz-sz}, {cx+sx, y, cz-sz},
        {cx+sx, y, cz+sz}, {cx-sx, y, cz+sz},
        {0.f, -1.f, 0.f}, matId);
}

} // namespace BsSLT::FlashPath::Core
