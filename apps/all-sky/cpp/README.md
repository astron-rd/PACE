# All-sky C++ reference app

C++ port of the all-sky image-formation app in the python package `all_sky_numba.py`
and `all_sky_jax.py`. The image-formation kernel in `src/kernels.cpp` sums each
sky pixel's visibility contribution over every antenna pair. The host reference
keeps double-precision phase and cosine math, while the GPU offload paths
evaluate those in single precision and still accumulate each pixel in double.
The offloaded kernel runs under either an OpenMP target or OpenACC backend,
selected at configure time the same way the dedisp app selects theirs. The host
loop is parallelised with OpenMP threads over pixels when `ALL_SKY_USE_OPENMP`
is enabled.

Build the host-only version:

```sh
cmake -S . -B build-off -DCMAKE_BUILD_TYPE=Release
cmake --build build-off
```

Build with NVHPC OpenMP target offloading (multi-arch fatbin for the NVIDIA RTX
4000 Ada Generation, `sm_89`, and RTX PRO 4000 Blackwell, `sm_120`, with host
buffers pinned via `-gpu=mem:separate:pinnedalloc`):

```sh
cmake -S . -B build-omp -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/path/to/nvc++ \
      -DALL_SKY_GPU_BACKEND=omp -DALL_SKY_GPU_ARCHITECTURES="89;120"
cmake --build build-omp
```

Use `-DALL_SKY_GPU_BACKEND=acc` for the OpenACC path (`-acc`). Run
`OMP_TARGET_OFFLOAD=mandatory ./build-omp/allsky ...` so the OpenMP build fails
loudly if no device is present. Select a GPU with `CUDA_VISIBLE_DEVICES` when
several cards are installed.

The same OpenMP target source also builds for AMD GPUs with the ROCm clang
compiler. For the Radeon AI PRO R9700 (ROCm 7.14, `gfx1201`):

```sh
ROCM_ROOT=/path/to/rocm-7.14.0
mkdir -p build-rocm
$ROCM_ROOT/bin/amdclang++ -O3 -std=c++20 -fopenmp \
    -fopenmp-targets=amdgcn-amd-amdhsa --offload-arch=gfx1201 \
    -DALL_SKY_USE_OPENMP -DALL_SKY_GPU_TARGET_OMP \
    -I include src/main.cpp src/kernels.cpp -o build-rocm/allsky
LD_LIBRARY_PATH=$ROCM_ROOT/core-7.14/lib/llvm/lib:$ROCM_ROOT/lib:$LD_LIBRARY_PATH \
    OMP_TARGET_OFFLOAD=mandatory ./build-rocm/allsky ...
```

OpenACC is supported through NVHPC on NVIDIA GPUs only; ROCm provides the
OpenMP target path on AMD.

## Prepare input

Generate the binary input from the Python app's HDF5 test data (data.h5, plus an
optional stored reference image) with the bundled tool:

```sh
uv run --with h5py python tools/dump_data.py \
    ../python/tests/data/data.h5 ../python/tests/references/image_256_256.h5
```

This writes `allsky_input.bin` and, when a reference is given,
`allsky_reference.bin`.

## Compare host vs offloaded output

The binary runs the kernel twice — once on the host with
`sky_image_formation_cpu` and once with the backend-selected
`sky_image_formation` — and reports the maximum absolute difference, which must
be within float precision. Pass `--ref` to also compare the host image against a
stored reference, masked to just inside the unit circle like `tests/verify.py`
uses; the stored reference grid must match the requested npix, otherwise the
binary rejects it:

```sh
./build-off/allsky --input allsky_input.bin --ref allsky_reference.bin
./build-omp/allsky --input allsky_input.bin --ref allsky_reference.bin
```

The reference check reports the relative masked difference (l2 + m2 < 0.99)
against rtol 1e-4, the same tolerance `tests/verify.py` applies.

## Measured offload results

At `NPIX=512`, `nant=96` (205,012 pixels), measured on a DAS-6 GPU node with
NVHPC 26.9 (NVIDIA) and ROCm 7.14 (AMD) using 50 steady-state iterations after
warm-up:

| Device                    | Backend         | max \|cpu - device\| | ms/call |
| ------------------------- | --------------- | -------------------- | ------- |
| RTX PRO 4000 Blackwell    | OpenMP target   | 1.25                 | 18.5    |
| RTX PRO 4000 Blackwell    | OpenACC         | 1.25                 | 21.1    |
| RTX 4000 Ada Generation   | OpenMP target   | 1.25                 | 28.9    |
| RTX 4000 Ada Generation   | OpenACC         | 1.25                 | 31.1    |
| Radeon AI PRO R9700       | OpenMP (ROCm)   | 1.25                 | 20.0    |

All offloaded runs pass the relative `64 * FLT_EPSILON` check against the CPU
reference. The 8-thread NVHPC host reference measured ~349 ms/call on the same
node in the same session. CPU and GPU clocks vary between runs, so compare
variants within one job rather than across runs.

## Emit benchmark measurements

Pass `--json <file>` to write the run's measurements as JSON. The file contains
only the run's `parameters` and `timings` (seconds per phase: `input`,
`preprocessing`, `execution`). The `execution` timing covers only the
backend-selected `sky_image_formation` call; the CPU reference call used for
validation is untimed. On GPU builds a warm-up offload is run before timing so
the first-launch/JIT setup is excluded. Wrap and validate the JSON with the
benchmark record tool, which adds the version, timestamp, application,
language, framework, commit and hardware metadata:

```sh
./build-off/allsky --input allsky_input.bin --npix-l 256 --npix-m 256 \
    --json measurements.json
uv run --project bench record measurements.json \
    --application all-sky --language cpp --framework openmp \
    --commit "$(git rev-parse --short=8 HEAD)"
```
