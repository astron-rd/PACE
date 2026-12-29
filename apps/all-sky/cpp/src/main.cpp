#include <algorithm>
#include <chrono>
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

using Clock = std::chrono::steady_clock;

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

// Write the benchmark measurements for the run: one JSON object with a
// parameters object and a timings object (seconds per phase). Wrapping with
// version, timestamp, application, language, framework, commit and hardware and
// validating the shape happens in `bench record`, so this only emits the two
// fields the record tool expects.
void write_measurements(const std::string &path, const std::size_t nant,
                        const std::size_t npix_l, const std::size_t npix_m,
                        const std::size_t n_pixels, const double freq,
                        const double input_s, const double setup_s,
                        const double execution_s) {
  FILE *out = std::fopen(path.c_str(), "w");
  if (out == nullptr) {
    std::cerr << "cannot open " << path << "\n";
    std::exit(1);
  }
  std::fprintf(out,
               "{\n"
               "  \"parameters\": {\n"
               "    \"nant\": %zu,\n"
               "    \"npix_l\": %zu,\n"
               "    \"npix_m\": %zu,\n"
               "    \"n_pixels\": %zu,\n"
               "    \"freq\": %.6g\n"
               "  },\n"
               "  \"timings\": {\n"
               "    \"input\": %.6f,\n"
               "    \"preprocessing\": %.6f,\n"
               "    \"execution\": %.6f\n"
               "  }\n"
               "}\n",
               nant, npix_l, npix_m, n_pixels, freq, input_s, setup_s,
               execution_s);
  std::fclose(out);
}

} // namespace

int main(int argc, char **argv) {
  std::string input_path = "allsky_input.bin";
  std::string ref_path;
  std::string json_path;
  std::size_t npix_l = 256;
  std::size_t npix_m = 256;
  double freq = 58593750.0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) {
      input_path = argv[++i];
    } else if (arg == "--ref" && i + 1 < argc) {
      ref_path = argv[++i];
    } else if (arg == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    } else if (arg == "--npix-l" && i + 1 < argc) {
      npix_l = std::stoul(argv[++i]);
    } else if (arg == "--npix-m" && i + 1 < argc) {
      npix_m = std::stoul(argv[++i]);
    } else if (arg == "--freq" && i + 1 < argc) {
      freq = std::stod(argv[++i]);
    } else if (arg == "--help") {
      std::cout
          << "Usage: allsky [--input allsky_input.bin] [--ref image.bin]\n"
             "       [--npix-l N] [--npix-m N] [--freq F] [--json file.json]\n"
          << "Runs the image-formation kernel on the CPU (reference) and on "
             "the device (under a GPU backend build) and reports the maximum "
             "absolute difference. When a stored reference is given, also "
             "reports the relative masked difference. If --dump-cpu is "
             "passed, writes the image grid to allsky_cpu.bin. --json writes a "
             "measurements.json (parameters and timings) for the benchmark "
             "record tool.\n";
      return 0;
    }
  }

  // Input layout: two u64 counts (n_vis as interleaved float32 re/im, n_base
  // as float64 triples), then the visibilities, then the baselines.
  const auto t_input_start = Clock::now();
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
  const double input_s =
      std::chrono::duration<double>(Clock::now() - t_input_start).count();

  std::vector<double> lt, mt;
  const auto t_setup_start = Clock::now();
  const std::size_t n_pixels = allsky::prepare_pixels(npix_l, npix_m, lt, mt);
  std::vector<double> nt(n_pixels);
  for (std::size_t i = 0; i < n_pixels; ++i) {
    nt[i] = std::sqrt(1.0 - lt[i] * lt[i] - mt[i] * mt[i]);
  }
  const double setup_s =
      std::chrono::duration<double>(Clock::now() - t_setup_start).count();

  std::vector<float> cpu(n_pixels), device(n_pixels);
  sky_image_formation_cpu(nant, n_pixels, freq, vis_abs.data(),
                          vis_angle.data(), u.data(), v.data(), w.data(),
                          lt.data(), mt.data(), nt.data(), cpu.data());
#if defined(ALL_SKY_GPU_TARGET_OMP) || defined(ALL_SKY_GPU_TARGET_ACC)
  // Warm up the offload runtime before timing so first-launch/JIT setup is not
  // included in the reported execution time.
  sky_image_formation(nant, n_pixels, freq, vis_abs.data(), vis_angle.data(),
                      u.data(), v.data(), w.data(), lt.data(), mt.data(),
                      nt.data(), device.data());
#endif
  const auto t_exec_start = Clock::now();
  sky_image_formation(nant, n_pixels, freq, vis_abs.data(), vis_angle.data(),
                      u.data(), v.data(), w.data(), lt.data(), mt.data(),
                      nt.data(), device.data());
  const double execution_s =
      std::chrono::duration<double>(Clock::now() - t_exec_start).count();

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

  if (!json_path.empty()) {
    write_measurements(json_path, nant, npix_l, npix_m, n_pixels, freq, input_s,
                       setup_s, execution_s);
  }

  // Optional cross-check of the CPU image against a stored reference image.
  // Place each CPU raveled value at its (row, col) on the <1.0 unit-circle
  // mask, then compare only pixels on the inside (<0.99) subset, as verify.py
  // does, so both sides use positions that the reference holds.
  if (!ref_path.empty()) {
    const std::vector<char> ref_raw = read_binary(ref_path);
    const float *ref_img = reinterpret_cast<const float *>(ref_raw.data());
    const std::size_t ref_count = ref_raw.size() / sizeof(float);
    // The stored reference must be a full npix_l x npix_m float grid. A
    // mismatched size silently misalignes row-major indexing and yields a bogus
    // absolute diff (a 256x256 reference fed to a 512x512 run reports ~2e6),
    // so reject it loudly instead of printing a meaningless number.
    if (ref_count != npix_l * npix_m) {
      std::cerr << "reference grid has " << ref_count << " floats but the run "
                << "uses " << npix_l << " x " << npix_m << " = "
                << (npix_l * npix_m)
                << "; regenerate the reference at the same npix\n";
      std::exit(1);
    }
    float ref_max_abs = 0.0f;
    float ref_max_rel = 0.0f;
    std::size_t ref_fail = 0;
    std::size_t k = 0;
    for (std::size_t i = 0; i < npix_m; ++i) {
      const double m = 1.0 - 2.0 * static_cast<double>(i) /
                                 (static_cast<double>(npix_m) - 1.0);
      for (std::size_t j = 0; j < npix_l; ++j) {
        const double l = -1.0 + 2.0 * static_cast<double>(j) /
                                    (static_cast<double>(npix_l) - 1.0);
        if (l * l + m * m < 0.99 && k < n_pixels) {
          const std::size_t r = i * npix_l + j;
          const float diff = std::abs(cpu[k] - ref_img[r]);
          ref_max_abs = std::max(ref_max_abs, diff);
          const float denom = std::max(1e-30f, std::abs(ref_img[r]));
          ref_max_rel = std::max(ref_max_rel, diff / denom);
          if (diff / denom > 1e-4f) {
            ++ref_fail;
          }
        }
        if (l * l + m * m < 1.0) {
          ++k;
        }
      }
    }
    std::cout << "max |cpu - stored reference| (masked) = " << ref_max_abs
              << " (rel " << ref_max_rel << ", rtol 1e-4)\n";
    if (ref_fail == 0) {
      std::cout
          << "PASS: CPU image matches the stored reference to rtol 1e-4\n";
    } else {
      std::cout << "FAIL: " << ref_fail
                << " pixels exceed the stored reference rtol 1e-4\n";
    }
  }
  return 0;
}
