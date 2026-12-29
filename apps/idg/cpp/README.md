# C++ IDG implementation

This is a C++ implementation of IDG. It loads visibilities from an input file and uses Image Domain Gridding to create an image.

For more information on the input data format, see the [Data Format documentation](../../../docs/general/data-format.md).

## Building

To build this application you will need a recent C++ compiler and CMake.

1. Install the HDF5 and FFTW libraries on your system. You can use the system package manager or the module system if you're building on an HPC cluster. The libraries need to be exposed so `pkg-config` can find them.
1. Configure the application with `cmake -B build`. You can also customize the build interactively with `ccmake -B build`.
1. Build the application with `cmake --build build -j`. If the build fails or runs out of memory you can omit `-j` or specify a number of cores with `-j num-cores`.

Your executable will be `build/src/main[.exe]`.

## GPU Offloading

The gridding kernel can be offloaded to a GPU with OpenMP target offloading (`-DIDG_GPU_BACKEND=omp`) or OpenACC (`=acc`), selected at configure time. The batched offload kernel lives in `src/kernels.cpp` and the host-side dispatch in `src/IDG.cpp`. All subgrids are gridded in one target region with the input arrays mapped once for the whole pass, so there are no per-subgrid copies or launches. The CPU path (`=off`, the default) is unchanged. The CMake backend flags target NVHPC `nvc++`; see the [GPU offloading documentation](../../../docs/general/technologies/gpu-offloading.md) for the design decisions and findings behind these flags.

Build the host reference with plain `build`, then configure GPU builds in separate directories such as `build-omp` and `build-acc`.

### NVIDIA (NVHPC)

Build with the NVHPC `nvc++` compiler and set the backend and GPU architectures.

For OpenMP target offloading:

```sh
cmake -S . -B build-omp -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/path/to/nvc++ \
      -DIDG_GPU_BACKEND=omp -DIDG_GPU_ARCHITECTURES="89;120"
cmake --build build-omp
```

For OpenACC:

```sh
cmake -S . -B build-acc -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/path/to/nvc++ \
      -DIDG_GPU_BACKEND=acc -DIDG_GPU_ARCHITECTURES="89;120"
cmake --build build-acc
```

- `-DIDG_GPU_ARCHITECTURES` defaults to `70;80;86;89;120`, one multi-arch fatbin that runs natively on the NVIDIA RTX 4000 Ada Generation (`sm_89`) and RTX PRO 4000 Blackwell (`sm_120`) as well as the older capabilities in the list. Narrow to fewer entries only when the target machine is known, because a single-arch binary crashes on a different card.
- The build uses `-gpu=...,mem:separate:pinnedalloc` and adds `-Mnovect`; `-Mnovect` is required for correct results with NVHPC on this kernel, and `pinnedalloc` keeps the single batched host-to-device transfer off the pageable path.
- `OMP_TARGET_OFFLOAD=mandatory ./build-omp/src/main ...` makes host fallback fail loudly, to confirm real offload. Select a GPU with `CUDA_VISIBLE_DEVICES` when several cards are installed.

### AMD (ROCm clang)

ROCm's bundled clang compiles OpenMP target offload for the AMD Radeon AI PRO R9700. CMake's NVHPC flags are not portable, so for AMD configure a host build once to populate the fetched dependencies under `build/_deps`, then compile directly:

```sh
ROCM_ROOT=/path/to/rocm-7.14.0
DEPS=build/_deps
mkdir -p build-rocm
$ROCM_ROOT/bin/amdclang++ -O3 -std=c++20 -fopenmp \
    -fopenmp-targets=amdgcn-amd-amdhsa --offload-arch=gfx1201 \
    -DIDG_GPU_TARGET_OMP -DXTENSOR_WRAPPERS_USE_OPENMP=1 \
    -DH5CPP_BUILD_SHARED -DH5_BUILT_AS_DYNAMIC_LIB \
    -DXTENSOR_FORCE_TEMPORARY_MEMORY_IN_ASSIGNMENTS \
    -I include -I "$DEPS/cxxopts-src/include" \
    -I "$DEPS/xtensor-wrappers-src/include" -I "$DEPS/h5cpp-src/src" \
    -isystem "$DEPS/xtensor-src/include" -isystem "$DEPS/xtl-src/include" \
    -isystem "$DEPS/xtensor-fftw-src/include" \
    $(pkg-config --cflags hdf5 fftw3f fftw3) \
    src/main.cpp src/IDG.cpp src/init.cpp src/kernels.cpp src/util.cpp \
    "$DEPS/h5cpp-build/lib/libh5cpp.so" \
    $(pkg-config --libs hdf5 fftw3f fftw3) \
    -o build-rocm/main
LD_LIBRARY_PATH=$ROCM_ROOT/core-7.14/lib/llvm/lib:$ROCM_ROOT/lib:$DEPS/h5cpp-build/lib:${LD_LIBRARY_PATH:-} \
    OMP_TARGET_OFFLOAD=mandatory ./build-rocm/main ...
```

The same source offloads correctly on both vendors. `--offload-arch=gfx1201` is the runtime-visible architecture the R9700 reports. OpenACC is supported through NVHPC on NVIDIA GPUs only; ROCm provides the OpenMP target path on AMD. A host build still needs to be reachable through `pkg-config` for HDF5 and FFTW as described under Building.

### Verify host vs offloaded output

Run the host reference binary and the offloaded binary on the same `input.h5`, each in a separate working directory, and compare the `grid` dataset in the resulting `output.h5` files; the offloaded result must agree with the CPU reference to float precision. In an offload build, set `IDG_GPU_OFFLOAD=0` to force the in-binary CPU path when checking the offload dispatch and data residency in the same executable.

## Usage

To load an input file and grid an image, just run `main`. This will load input from `input.h5` in the current working directory. This path can be customized with the `--input_path` flag.

By default, IDG will only output the finished image. To also output the subgrids, pass the `--output_subgrids` option.

## Parallelization

This implementation uses OpenMP to parallelize the gridding kernels. The primary parallelization is achieved by distributing the processing of subgrids across multiple CPU cores.

Specifically, the `grid_onto_subgrids` function in `idg/cpp/src/IDG.cpp` uses the `#pragma omp parallel for` directive with a `dynamic` schedule:

```cpp
#pragma omp parallel for schedule(dynamic)
for (size_t s = 0; s < nr_subgrids; ++s) {
    // Process subgrids
}
```

- **`#pragma omp parallel for`**: This tells the compiler to parallelize the following `for` loop, splitting the iterations among the available threads in the OpenMP pool.
- **`schedule(dynamic)`**: Since the amount of work per subgrid can vary depending on the number of visibilities assigned to it, a dynamic schedule is used to balance the load. Threads are assigned iterations dynamically as they become available, preventing some cores from idling while others are still working on "heavy" subgrids.

Other components of the pipeline could potentially be parallelized, but were omitted for simplicity in this reference implementation:

- **`transform`**: Could be parallelized over the 4 polarizations, or more extensively by breaking down the FFT into rows and columns.
- **`add_subgrids_to_grid`**: Parallelization is more complex here because subgrids may partially overlap, requiring careful synchronization or atomic operations to avoid race conditions.

Since `grid_onto_subgrids` is the main computational bottleneck, it is the only part of this reference implementation that utilizes OpenMP.

You can control the number of threads used by setting the `OMP_NUM_THREADS` environment variable.
