#pragma once
// Johnson & Christy (1972) measured optical constants for gold (Au).
// Source: P.B. Johnson and R.W. Christy, Phys. Rev. B 6, 4370 (1972).
// Dataset as tabulated in refractiveindex.info (Johnson 1972, Au visible range).
// goldJCnk  — linear interpolation of n,k at any wavelength in [380, 830] nm.
// goldJCF0  — normal-incidence Fresnel reflectance from interpolated n,k.
// goldJCRGB — n,k triplets at canonical RGB wavelengths for the RGB conductor material.
#include <cmath>

namespace BsSLT { namespace FlashPath { namespace Core {

namespace JohnsonChristy {

struct JCEntry { float lam; float n; float k; };

// Gold (Au) n,k covering 380–830 nm.
// Interband transition edge ~470–530 nm causes F0 to jump from ~0.47 to ~0.78.
static constexpr JCEntry kGoldAu[] = {
    { 380.f, 1.658f, 1.956f },
    { 400.f, 1.490f, 1.880f },
    { 425.f, 1.430f, 2.020f },
    { 450.f, 1.280f, 2.100f },
    { 475.f, 0.997f, 2.182f },
    { 500.f, 0.624f, 2.206f },
    { 525.f, 0.485f, 2.107f },
    { 550.f, 0.388f, 2.266f },
    { 575.f, 0.273f, 2.534f },
    { 600.f, 0.199f, 2.875f },
    { 625.f, 0.177f, 3.009f },
    { 650.f, 0.164f, 3.148f },
    { 675.f, 0.157f, 3.276f },
    { 700.f, 0.152f, 3.399f },
    { 725.f, 0.164f, 3.548f },
    { 750.f, 0.178f, 3.706f },
    { 775.f, 0.199f, 3.883f },
    { 800.f, 0.226f, 4.088f },
    { 830.f, 0.265f, 4.371f },
};
static constexpr int kGoldAuCount = (int)(sizeof(kGoldAu) / sizeof(kGoldAu[0]));

inline void goldJCnk(float lam_nm, float& n, float& k) {
    // Clamp to table bounds
    if (lam_nm <= kGoldAu[0].lam) {
        n = kGoldAu[0].n; k = kGoldAu[0].k; return;
    }
    if (lam_nm >= kGoldAu[kGoldAuCount - 1].lam) {
        n = kGoldAu[kGoldAuCount - 1].n; k = kGoldAu[kGoldAuCount - 1].k; return;
    }
    // Binary search for bracketing interval
    int lo = 0, hi = kGoldAuCount - 2;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (kGoldAu[mid + 1].lam <= lam_nm) lo = mid + 1;
        else hi = mid;
    }
    float t = (lam_nm - kGoldAu[lo].lam) / (kGoldAu[lo + 1].lam - kGoldAu[lo].lam);
    n = kGoldAu[lo].n + t * (kGoldAu[lo + 1].n - kGoldAu[lo].n);
    k = kGoldAu[lo].k + t * (kGoldAu[lo + 1].k - kGoldAu[lo].k);
}

// Normal-incidence Fresnel reflectance F0(λ) = ((n-1)²+k²) / ((n+1)²+k²).
inline float goldJCF0(float lam_nm) {
    float n, k;
    goldJCnk(lam_nm, n, k);
    float nm1 = n - 1.f, np1 = n + 1.f;
    return (nm1 * nm1 + k * k) / (np1 * np1 + k * k);
}

// n,k for the RGB conductor material evaluated at canonical sRGB wavelengths.
// R=630 nm, G=550 nm, B=460 nm.
// Pass these directly into RGB::Material { {n_R,n_G,n_B}, rough, 1.f, GGX, 0,{},{k_R,k_G,k_B} }.
inline void goldJCRGB(float& n_R, float& n_G, float& n_B,
                      float& k_R, float& k_G, float& k_B) {
    goldJCnk(630.f, n_R, k_R);
    goldJCnk(550.f, n_G, k_G);
    goldJCnk(460.f, n_B, k_B);
}

} // namespace JohnsonChristy
} } } // namespace BsSLT::FlashPath::Core
