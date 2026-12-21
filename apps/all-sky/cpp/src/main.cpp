#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "kernels.hpp"

using allsky::sky_image_formation;
using allsky::sky_image_formation_cpu;

namespace {

std::vector<char> read_binary(const std::string &path) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    std::cerr << "cannot open " << path << "\n";
    std::exit(1);
  }
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::rewind(f);
  std::vector<char> buf(static_cast<std::size_t>(n));
  if (n > 0 && std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
    std::cerr << "short read from " << path << "\n";
    std::exit(1);
  }
  std::fclose(f);
  return buf;
}

} // namespace

int main(int argc, char **argv) {
  std::string input_path = "allsky_input.bin";
  std::string ref_path;
  std::size_t npix_l = 256;
  std::size_t npix_m = 256;
  double freq = 58593750.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) {
      input_path = argv[++i];
    } else if (arg == "--ref" && i + 1 < argc) {
      ref_path = argv[++i];
    } else if (arg == "--npix-l" && i + 1 < argc) {
      npix_l = std::stoul(argv[++i]);
    } else if (arg == "--npix-m" && i + 1 < argc) {
      npix_m = std::stoul(argv[++i]);
    } else if (arg == "--freq" && i + 1 < argc) {
      freq = std::stod(argv[++i]);
    } else if (arg == "--help") {
      std::cout
          << "Usage: allsky [--input allsky_input.bin] [--ref image.bin]\n"
             "       [--npix-l N] [--npix-m N] [--freq F]\n"
          << "Runs the image-formation kernel on the CPU (reference) and "
             "on the device (under a GPU backend build) and reports the "
             "maximum absolute difference.\n";
      return 0;
    }
  }

  // Input layout: two u64 counts (n_vis as interleaved float32 re/im, n_base
  // as float64 triples), then the visibilities, then the baselines.
  const std::vector<char> raw = read_binary(input_path);
  if (raw.size() < 2 * sizeof(std::uint64_t)) {
    std::cerr << "input file too small\n";
    return 1;
  }
  const std::uint64_t *counts =
      reinterpret_cast<const std::uint64_t *>(raw.data());
  const std::uint64_t n_vis = counts[0];
  const std::uint64_t n_base = counts[1];
  const std::size_t nant = static_cast<std::size_t>(
      std::lround(std::sqrt(static_cast<double>(n_base / 3))));
  std::size_t offset = 2 * sizeof(std::uint64_t);
  const float *vis_ptr = reinterpret_cast<const float *>(raw.data() + offset);
  offset += static_cast<std::size_t>(n_vis) * 2 * sizeof(float);
  const double *base_ptr =
      reinterpret_cast<const double *>(raw.data() + offset);
  std::vector<float> vis_abs(nant * nant), vis_angle(nant * nant);
  std::vector<float> u(nant * nant), v(nant * nant), w(nant * nant);
  for (std::size_t pair = 0; pair < nant * nant; ++pair) {
    const std::size_t i = pair / nant;
    const std::size_t j = pair % nant;
    // baselines.astype("float32").T in numba transposes the per-antenna axes,
    // so the u/v/w of pair (i, j) is baselines[j][i][...].
    const std::size_t src = j * nant + i;
    const std::complex<float> sample(vis_ptr[2 * pair], vis_ptr[2 * pair + 1]);
    vis_abs[pair] = std::abs(sample);
    vis_angle[pair] = std::arg(sample);
    u[pair] = static_cast<float>(base_ptr[src * 3 + 0]);
    v[pair] = static_cast<float>(base_ptr[src * 3 + 1]);
    w[pair] = static_cast<float>(base_ptr[src * 3 + 2]);
  }

  std::vector<double> lt, mt;
  const std::size_t n_pixels = allsky::prepare_pixels(npix_l, npix_m, lt, mt);
  std::vector<double> nt(n_pixels);
  for (std::size_t i = 0; i < n_pixels; ++i) {
    nt[i] = std::sqrt(1.0 - lt[i] * lt[i] - mt[i] * mt[i]);
  }

  std::vector<float> cpu(n_pixels), device(n_pixels);
  sky_image_formation_cpu(nant, n_pixels, freq, vis_abs.data(),
                          vis_angle.data(), u.data(), v.data(), w.data(),
                          lt.data(), mt.data(), nt.data(), cpu.data());
  sky_image_formation(nant, n_pixels, freq, vis_abs.data(), vis_angle.data(),
                      u.data(), v.data(), w.data(), lt.data(), mt.data(),
                      nt.data(), device.data());

  if (std::find(argv, argv + argc, std::string("--dump-cpu")) != argv + argc) {
    FILE *out = std::fopen("allsky_cpu.bin", "wb");
    std::fwrite(cpu.data(), sizeof(float), cpu.size(), out);
    std::fclose(out);
    std::cout << "wrote allsky_cpu.bin\n";
  }

  float max_diff = 0.0f;
  std::size_t fails = 0;
  const float tol = 64.0f * std::numeric_limits<float>::epsilon();
  for (std::size_t i = 0; i < n_pixels; ++i) {
    const float diff = std::abs(cpu[i] - device[i]);
    max_diff = std::max(max_diff, diff);
    if (diff > tol * std::max(std::abs(cpu[i]), std::abs(device[i]))) {
      ++fails;
    }
  }

  std::cout.precision(8);
  std::cout << "nant=" << nant << " n_pixels=" << n_pixels << " freq=" << freq
            << "\n";
#ifdef ALL_SKY_GPU_TARGET_OMP
  std::cout << "GPU backend: OpenMP target\n";
#elif defined(ALL_SKY_GPU_TARGET_ACC)
  std::cout << "GPU backend: OpenACC\n";
#else
  std::cout << "GPU backend: off\n";
#endif
  std::cout << "max |cpu - device| = " << max_diff << " over " << n_pixels
            << " pixels\n";
#if defined(ALL_SKY_GPU_TARGET_OMP) || defined(ALL_SKY_GPU_TARGET_ACC)
  if (fails == 0) {
    std::cout << "PASS: offloaded output matches the CPU reference to float "
                 "precision\n";
  } else {
    std::cout << "FAIL: " << fails << "/" << n_pixels
              << " pixels exceed float-precision tolerance\n";
    return 1;
  }
#else
  std::cout << "CPU-only build; device run is the host loop (" << fails
            << " pixels differ)\n";
#endif

  // Optional cross-check of the CPU image against a stored reference image.
  // Place each CPU raveled value at its (row, col) on the <1.0 unit-circle
  // mask, then compare only pixels on the inside (<0.99) subset, as verify.py
  // does, so both sides use positions that the reference holds.
  if (!ref_path.empty()) {
    const std::vector<char> ref_raw = read_binary(ref_path);
    const float *ref_img = reinterpret_cast<const float *>(ref_raw.data());
    const std::size_t ref_count = ref_raw.size() / sizeof(float);
    float ref_max = 0.0f;
    std::size_t k = 0;
    for (std::size_t i = 0; i < npix_m; ++i) {
      const double m = 1.0 - 2.0 * static_cast<double>(i) /
                                 (static_cast<double>(npix_m) - 1.0);
      for (std::size_t j = 0; j < npix_l; ++j) {
        const double l = -1.0 + 2.0 * static_cast<double>(j) /
                                    (static_cast<double>(npix_l) - 1.0);
        if (l * l + m * m < 0.99 && k < n_pixels &&
            i * npix_l + j < ref_count) {
          ref_max =
              std::max(ref_max, std::abs(cpu[k] - ref_img[i * npix_l + j]));
        }
        if (l * l + m * m < 1.0) {
          ++k;
        }
      }
    }
    std::cout << "max |cpu - stored reference| (masked) = " << ref_max << "\n";
  }
  return 0;
}
