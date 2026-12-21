# All-sky (lofty) C++ reference app

C++ port of the all-sky image-formation app under `../python`, ported from the
numba and jax kernels in `all_sky_numba.py` and `all_sky_jax.py`. The
image-formation kernel in `src/kernels.cpp` sums each sky pixel's visibility
contribution over every antenna pair; the default host loop is kept unchanged,
and the same loop body is sent to the GPU under either an OpenMP target or
OpenACC backend, selected at configure time the same way the dedisp app selects
theirs.

Build the host-only version with a regular compiler:

```sh
cmake -S . -B build-off
cmake --build build-off
```

Build with NVHPC OpenMP target offloading (multi-arch fatbin for AD4000 sm_89
and B4000 sm_120, host buffers pinned via `-gpu=mem:separate:pinnedalloc`):

```sh
cmake -S . -B build-omp -DCMAKE_CXX_COMPILER=/path/to/nvc++ \
      -DALL_SKY_GPU_BACKEND=omp -DALL_SKY_GPU_ARCHITECTURES="89;120"
cmake --build build-omp
```

Use `-DALL_SKY_GPU_BACKEND=acc` for the OpenACC path (`-acc`). Run
`OMP_TARGET_OFFLOAD=mandatory ./build-omp/allsky ...` so the OpenMP build fails
loudly if no device is present.

## Prepare input

Generate the binary input from the Python app's HDF5 test data
(data.h5, plus an optional stored reference image) with the bundled tool:

```sh
uv run --with h5py python tools/dump_data.py \
    ../python/tests/data/data.h5 ../python/tests/references/image_256_256.h5
```

This writes `allsky_input.bin` and, when a reference is given,
`allsky_reference.bin`.

## Compare host vs offloaded output

The binary runs the same kernel body twice — once on the host with
`sky_image_formation_cpu` and once with the backend-selected
`sky_image_formation` — and reports the maximum absolute difference, which must
be within float precision:

```sh
./build-off/allsky --input allsky_input.bin --ref allsky_reference.bin
./build-omp/allsky --input allsky_input.bin --ref allsky_reference.bin
```

Under a GPU backend build the offloaded output is compared against the CPU
reference; pass `--ref` to also compare the host image against a stored
reference, masked to just inside the unit circle like `tests/verify.py`.
