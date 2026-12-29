# All-sky C++ reference app

C++ port of the all-sky image-formation app in the python package `all_sky_numba.py` and `all_sky_jax.py`. The image-formation kernel in `src/kernels.cpp` sums each sky pixel's visibility contribution over every antenna pair. The host reference keeps double-precision phase and cosine math, while the GPU offload paths evaluate those in single precision and still accumulate each pixel in double. The host loop is parallelised with OpenMP threads over pixels when `ALL_SKY_USE_OPENMP` is enabled.

Build the host-only version:

```sh
cmake -S . -B build-ref -DCMAKE_BUILD_TYPE=Release
cmake --build build-ref
```

## GPU Offloading

The `sky_image_formation` kernel can be offloaded to a GPU with OpenMP target tasks (`-DALL_SKY_GPU_BACKEND=omp`) or OpenACC (`=acc`), selected at configure time. The pragma lives in `src/kernels.cpp`. The CPU path (`=off`, the default) is unchanged. The kernel host buffers are pinned with NVHPC's `-gpu=mem:separate:pinnedalloc`, which avoids the pageable-copy penalty. See the [GPU offloading documentation](../../docs/general/technologies/gpu-offloading.md) for the design decisions and findings behind these flags.

### NVIDIA (NVHPC)

Build with the NVHPC `nvc++` compiler and set the backend and GPU architectures.

For OpenMP target offloading:

```sh
cmake -S . -B build-omp -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/path/to/nvc++ \
      -DALL_SKY_GPU_BACKEND=omp -DALL_SKY_GPU_ARCHITECTURES="89;120"
cmake --build build-omp
```

For OpenACC:

```sh
cmake -S . -B build-acc -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/path/to/nvc++ \
      -DALL_SKY_GPU_BACKEND=acc -DALL_SKY_GPU_ARCHITECTURES="89;120"
cmake --build build-acc
```

- `-DALL_SKY_GPU_ARCHITECTURES` defaults to `89;120` in CMAKE_CUDA_ARCHITECTURES style, one multi-arch fatbin that runs natively on the NVIDIA RTX 4000 Ada Generation (`sm_89`) and RTX PRO 4000 Blackwell (`sm_120`). Narrow to fewer entries only when the target machine is known, because a single-arch binary crashes on the other card.
- `OMP_TARGET_OFFLOAD=mandatory ./build-omp/allsky ...` makes host fallback fail loudly, to confirm real offload. Select a GPU with `CUDA_VISIBLE_DEVICES` when several cards are installed.

### AMD (ROCm clang)

ROCm's bundled clang compiles OpenMP target offload for the AMD Radeon AI PRO R9700. CMake's NVHPC flags are not portable, so for AMD compile directly:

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

The same source offloads correctly on both vendors and passes the float-precision check (`64 * FLT_EPSILON` relative) against the CPU reference. `--offload-arch=gfx1201` is the runtime-visible architecture the R9700 reports. OpenACC is supported through NVHPC on NVIDIA GPUs only; ROCm provides the OpenMP target path on AMD.

## Prepare input

Generate the binary input from the Python app's HDF5 test data (data.h5, plus an optional stored reference image) with the bundled tool:

```sh
uv run --with h5py python tools/dump_data.py \
    ../python/tests/data/data.h5 ../python/tests/references/image_256_256.h5
```

This writes `allsky_input.bin` and, when a reference is given, `allsky_reference.bin`.

## Compare host vs offloaded output

The binary runs the kernel twice (once on the host with `sky_image_formation_cpu` and once with the backend-selected `sky_image_formation`) and reports the maximum absolute difference, which must be within float precision. Pass `--ref` to also compare the host image against a stored reference, masked to just inside the unit circle like `tests/verify.py` uses; the stored reference grid must match the requested npix, otherwise the binary rejects it:

```sh
./build-ref/allsky --input allsky_input.bin --ref allsky_reference.bin
./build-omp/allsky --input allsky_input.bin --ref allsky_reference.bin
./build-acc/allsky --input allsky_input.bin --ref allsky_reference.bin
```

The reference check reports the relative masked difference (l2 + m2 < 0.99) against rtol 1e-4, the same tolerance `tests/verify.py` applies. Offloaded runs on the Ada, Blackwell and R9700 GPUs were verified against the CPU reference within the float-precision check.

## Emit benchmark measurements

Pass `--json <file>` to write the run's measurements as JSON. The file contains only the run's `parameters` and `timings` (seconds per phase: `input`, `preprocessing`, `execution`). The `execution` timing covers only the backend-selected `sky_image_formation` call; the CPU reference call used for validation is untimed. On GPU builds a warm-up offload is run before timing so the first-launch/JIT setup is excluded. Wrap and validate the JSON with the benchmark record tool, which adds the version, timestamp, application, language, framework, commit and hardware metadata:

```sh
./build-ref/allsky --input allsky_input.bin --npix-l 256 --npix-m 256 \
    --json measurements.json
uv run --project bench record measurements.json \
    --application all-sky --language cpp --framework openmp \
    --commit "$(git rev-parse --short=8 HEAD)"
```
