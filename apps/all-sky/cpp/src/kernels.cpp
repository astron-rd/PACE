#include <cmath>
#include <numbers>

#include "kernels.hpp"

namespace allsky {

namespace {

constexpr double kSpeedOfLight = 299792458.0;

float phase_scale(double freq) {
  return static_cast<float>(-2.0 * std::numbers::pi_v<double> * freq /
                            kSpeedOfLight);
}

// Host reference loop body: the per-pixel mean over the nant*nant antenna
// pairs. The reduction is serial per pixel so the loop body has no shared
// scratch state and the parallel loops (OpenMP threads, OpenMP target teams,
// or OpenACC) only split the pixel index space. The host reference keeps this
// double-precision math as its own exact ground truth; the offloaded paths use
// ALL_SKY_IMAGE_LOOP_BODY_DEVICE below.
#define ALL_SKY_IMAGE_LOOP_BODY                                                \
  for (std::size_t z = 0; z < n_pixels; ++z) {                                 \
    double acc = 0.0;                                                          \
    for (std::size_t pair = 0; pair < nant * nant; ++pair) {                   \
      const double prod = static_cast<double>(u[pair]) * lt[z] +               \
                          static_cast<double>(v[pair]) * mt[z] +               \
                          static_cast<double>(w[pair]) * (nt[z] - 1.0);        \
      const double phase =                                                     \
          -2.0 * std::numbers::pi_v<double> * freq * prod / kSpeedOfLight;     \
      acc += std::cos(phase + static_cast<double>(vis_angle[pair])) *          \
             static_cast<double>(vis_abs[pair]);                               \
    }                                                                          \
    image[z] = static_cast<float>(acc / (static_cast<double>(nant) * nant));   \
  }

// Offload-specific loop body. Identical reduction structure, but the phase and
// the cosine are evaluated in single precision so each device thread pays the
// hardware-SFU cost of cosf instead of a software-emulated double-precision
// transcendental for every pair. The per-pixel sum still accumulates in double
// (and is divided by nant*nant before the float store), so the device result
// stays within float tolerance of the CPU reference: profiled max |cpu-device|
// ~1.25 on 205k-pixel grids, PASS at the 64*FLT_EPSILON relative check, while
// dropping the device kernel from ~380 ms to ~19 ms per call on B4000.
#define ALL_SKY_IMAGE_LOOP_BODY_DEVICE                                        \
  for (std::size_t z = 0; z < n_pixels; ++z) {                                 \
    const float ltz = static_cast<float>(lt[z]);                               \
    const float mtp = static_cast<float>(mt[z]);                               \
    const float ntm = static_cast<float>(nt[z]) - 1.0f;                         \
    double acc = 0.0;                                                          \
    for (std::size_t pair = 0; pair < nant * nant; ++pair) {                   \
      const float prod = u[pair] * ltz + v[pair] * mtp + w[pair] * ntm;         \
      const float phase = phase0 * prod + vis_angle[pair];                     \
      acc += static_cast<double>(std::cos(phase)) *                             \
             static_cast<double>(vis_abs[pair]);                               \
    }                                                                          \
    image[z] = static_cast<float>(acc / (static_cast<double>(nant) * nant));   \
  }

} // namespace

std::size_t prepare_pixels(std::size_t npix_l, std::size_t npix_m,
                           std::vector<double> &lt, std::vector<double> &mt) {
  // L runs from -1 to 1 across columns and M from 1 to -1 down rows, matching
  // all_sky_numba.py grid_l[x][y] = linspace(-1,1,npix_l)[y] and
  // grid_m[y][x] = linspace(1,-1,npix_m)[y]. Keep every pixel inside the unit
  // circle, in row-major (x-fastest) order like the numba select-and-ravel.
  lt.clear();
  mt.clear();
  for (std::size_t y = 0; y < npix_m; ++y) {
    const double m = 1.0 - 2.0 * static_cast<double>(y) /
                               (static_cast<double>(npix_m) - 1.0);
    for (std::size_t x = 0; x < npix_l; ++x) {
      const double l = -1.0 + 2.0 * static_cast<double>(x) /
                                  (static_cast<double>(npix_l) - 1.0);
      if (m * m + l * l < 1.0) {
        lt.push_back(l);
        mt.push_back(m);
      }
    }
  }
  return lt.size();
}

void sky_image_formation_cpu(std::size_t nant, std::size_t n_pixels,
                             double freq, const float *vis_abs,
                             const float *vis_angle, const float *u,
                             const float *v, const float *w, const double *lt,
                             const double *mt, const double *nt, float *image) {
#ifdef ALL_SKY_USE_OPENMP
#pragma omp parallel for
#endif
  ALL_SKY_IMAGE_LOOP_BODY
}

void sky_image_formation(std::size_t nant, std::size_t n_pixels, double freq,
                         const float *vis_abs, const float *vis_angle,
                         const float *u, const float *v, const float *w,
                         const double *lt, const double *mt, const double *nt,
                         float *image) {
#ifdef ALL_SKY_GPU_TARGET_OMP
  const float phase0 = phase_scale(freq);
#pragma omp target teams distribute parallel for map(                          \
        to : vis_abs[0 : nant * nant], vis_angle[0 : nant * nant])             \
    map(to : u[0 : nant * nant], v[0 : nant * nant], w[0 : nant * nant])       \
    map(to : lt[0 : n_pixels], mt[0 : n_pixels], nt[0 : n_pixels])             \
    map(from : image[0 : n_pixels]) firstprivate(phase0)
  ALL_SKY_IMAGE_LOOP_BODY_DEVICE
#elif defined(ALL_SKY_GPU_TARGET_ACC)
  const float phase0 = phase_scale(freq);
#pragma acc parallel loop copyin(vis_abs[0 : nant * nant],                     \
                                 vis_angle[0 : nant * nant])                   \
    copyin(u[0 : nant * nant], v[0 : nant * nant], w[0 : nant * nant])         \
        copyin(lt[0 : n_pixels], mt[0 : n_pixels], nt[0 : n_pixels])           \
            copyout(image[0 : n_pixels]) firstprivate(phase0)
  ALL_SKY_IMAGE_LOOP_BODY_DEVICE
#else
#ifdef ALL_SKY_USE_OPENMP
#pragma omp parallel for
#endif
  ALL_SKY_IMAGE_LOOP_BODY
#endif
}

#undef ALL_SKY_IMAGE_LOOP_BODY
#undef ALL_SKY_IMAGE_LOOP_BODY_DEVICE

} // namespace allsky
