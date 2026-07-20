#pragma once
#include <cmath>

namespace BsSLT::FlashPath::Core {

// Planck blackbody radiator, peak-normalized so the value at the Wien peak wavelength (b/T) = 1.
// lam_nm: wavelength in nanometres; T: color temperature in Kelvin.
// All visible-range values lie in (0, 1] for T in [2000, 20000] K.
inline float planckian(float lam_nm, float T) {
    constexpr float C2     = 1.4387769e7f;   // hc/k  (nm·K)
    constexpr float b      = 2.897771955e6f; // Wien displacement constant (nm·K)
    constexpr float x_peak = C2 / b;         // ≈ 4.9651 — exponent at the Wien peak
    float r = (b / T) / lam_nm;             // lam_peak / lam_nm
    float x = C2 / (lam_nm * T);
    return (r*r*r*r*r) * (expf(x_peak) - 1.f) / (expf(x) - 1.f);
}

} // namespace BsSLT::FlashPath::Core
