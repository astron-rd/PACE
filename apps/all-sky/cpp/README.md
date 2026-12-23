# All-sky C++ reference app

C++ port of the all-sky image-formation app in the python package `all_sky_numba.py`
and `all_sky_jax.py`. The kernel in `src/kernels.cpp` sums each sky pixel's
visibility contribution over every antenna pair. The host loop is parallelised
with OpenMP threads over pixels when `ALL_SKY_USE_OPENMP` is enabled.

Build:

```sh
cmake -S . -B build
cmake --build build
```

## Prepare input

Generate the binary input from the Python app's HDF5 test data (data.h5, plus an
optional stored reference image) with the bundled tool:

```sh
uv run --with h5py python tools/dump_data.py \
    ../python/tests/data/data.h5 ../python/tests/references/image_256_256.h5
```

This writes `allsky_input.bin` and, when a reference is given,
`allsky_reference.bin`.

## Compare against the python reference

The binary runs the kernel on the CPU. Pass `--ref` to compare the image against
a stored reference, masked to just inside the unit circle like `tests/verify.py`
uses. The stored reference grid must match the requested npix, otherwise the
binary rejects it:

```sh
./build/allsky --input allsky_input.bin --ref allsky_reference.bin
```

The check reports the relative masked difference (l2 + m2 < 0.99) against
rtol 1e-4, the same tolerance `tests/verify.py` applies.

## Emit benchmark measurements

Pass `--json <file>` to write the run's measurements as JSON instead of
comparing against a reference. The file contains only the run's `parameters`
and `timings` (seconds per phase: `input`, `preprocessing`, `execution`). Wrap
and validate it with the benchmark record tool, which adds the version,
timestamp, application, language, framework, commit and hardware metadata:

```sh
./build/allsky --input allsky_input.bin --npix-l 256 --npix-m 256 \
    --json measurements.json
uv run --project bench record measurements.json \
    --application all-sky --language cpp --framework openmp \
    --commit "$(git rev-parse --short=8 HEAD)"
```

