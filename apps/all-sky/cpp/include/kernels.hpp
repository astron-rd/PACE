#ifndef ALL_SKY_KERNELS_HPP
#define ALL_SKY_KERNELS_HPP

#include <cstddef>
#include <vector>

namespace allsky {

// Number of pixels holding points strictly inside the unit circle on an
// npix_l x npix_m grid. Fills lt (l coordinate) and mt (m coordinate) for
// those pixels and returns the count.
std::size_t prepare_pixels(std::size_t npix_l, std::size_t npix_m,
                           std::vector<double> &lt, std::vector<double> &mt);

// Host-only image-formation kernel: the reference implementation. Parallelised
// with OpenMP threads over pixels when ALL_SKY_USE_OPENMP is set.
void sky_image_formation_cpu(std::size_t nant, std::size_t n_pixels,
                             double freq, const float *vis_abs,
                             const float *vis_angle, const float *u,
                             const float *v, const float *w, const double *lt,
                             const double *mt, const double *nt, float *image);

// Image-formation kernel sent to the device under the selected GPU backend
// (OpenMP target teams or OpenACC) and running on the host otherwise. The
// device path evaluates the phase and cosine in single precision while still
// accumulating each pixel in double precision; the host fallback uses the same
// double-precision math as sky_image_formation_cpu.
void sky_image_formation(std::size_t nant, std::size_t n_pixels, double freq,
                         const float *vis_abs, const float *vis_angle,
                         const float *u, const float *v, const float *w,
                         const double *lt, const double *mt, const double *nt,
                         float *image);

} // namespace allsky

#endif // ALL_SKY_KERNELS_HPP
