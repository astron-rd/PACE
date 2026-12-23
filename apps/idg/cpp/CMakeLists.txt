cmake_minimum_required(VERSION 3.21)
project(RadioAstronomy CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

FetchContent_Declare(
  xtensor-wrappers
  GIT_REPOSITORY https://github.com/astron-rd/xtensor-wrappers
  GIT_TAG main
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(xtensor-wrappers)

include("${CMAKE_SOURCE_DIR}/cmake/FetchCxxopts.cmake")

include("${CMAKE_SOURCE_DIR}/cmake/FetchH5cpp.cmake")

find_package(OpenMP)

# GPU offloading backend for the image-formation kernel: off | omp | acc. omp:
# OpenMP target offloading (-mp=gpu); acc: OpenACC (-acc). Build with the
# matching backend compiler (e.g. NVHPC nvc++ -mp=gpu or -acc); the pragma is in
# src/kernels.cpp, the flags here only add the compile/link switches. Use
# -DIDG_GPU_BACKEND=omp|acc together with -DCMAKE_CXX_COMPILER=nvc++ on the
# command line. Device memory uses the separate model (mem:separate) so there is
# no unified/managed memory. The pinnedalloc sub-flag is deliberately omitted:
# with -gpu=...:mem:separate:pinnedalloc nvc++ pins every host allocation, which
# corrupts the FFTW stage of the CPU reference path (the output grid becomes
# NaN) and so the offload result could not be compared against it. pageable host
# copies via mem:separate yield a correct, finite grid.
set(IDG_GPU_BACKEND
    "off"
    CACHE STRING
          "GPU offload backend for the image-formation kernel: off, omp, acc")
set_property(CACHE IDG_GPU_BACKEND PROPERTY STRINGS off omp acc)
if(IDG_GPU_BACKEND STREQUAL "omp")
  add_definitions(-DIDG_GPU_TARGET_OMP)
elseif(IDG_GPU_BACKEND STREQUAL "acc")
  add_definitions(-DIDG_GPU_TARGET_ACC)
endif()

# GPU compute capabilities for the -gpu= flag, in the style of CMake's
# CMAKE_CUDA_ARCHITECTURES: bare numbers (70, 80, 86, ...) or the keywords
# native, all and all-major. The default covers the GPU models in use in a
# single multi-arch fatbin; the AD4000 (89) and B4000 (120) cards are the
# offload targets. A single-arch build crashes on the other cards, so narrow the
# list only when the target machine is known.
set(IDG_GPU_ARCHITECTURES
    "70;80;86;89;120"
    CACHE
      STRING
      "GPU compute capabilities in CMAKE_CUDA_ARCHITECTURES style, e.g. 70;80;86;89;120 or native"
)

set(IDG_GPU_TARGET "")
string(REPLACE " " ";" IDG_GPU_ARCH_LIST "${IDG_GPU_ARCHITECTURES}")
foreach(_arch IN LISTS IDG_GPU_ARCH_LIST)
  if(_arch MATCHES "^[0-9]+$" OR _arch MATCHES "^(native|all|all-major)$")
    string(APPEND IDG_GPU_TARGET "cc${_arch},")
  else()
    message(
      FATAL_ERROR
        "IDG_GPU_ARCHITECTURES entry '${_arch}' must be a numeric compute "
        "capability (e.g. 70) or one of native, all, all-major")
  endif()
endforeach()
if(IDG_GPU_TARGET STREQUAL "")
  message(FATAL_ERROR "IDG_GPU_ARCHITECTURES must contain at least one entry, "
                      "e.g. 70;80;86;89;120")
endif()
string(REGEX REPLACE ",$" "" IDG_GPU_TARGET "${IDG_GPU_TARGET}")
set(IDG_GPU_FLAGS "-gpu=${IDG_GPU_TARGET},mem:separate")
# -Mnovect: NVHPC nvc++ auto-vectorization at -O2/-O3 mis-compiles the float
# visibilities accumulation loop in kernels.cpp (the cosf/sinf phase + complex
# += reduction): the offload result then disagrees with the g++ CPU reference by
# ~40x (peak 3.5 vs 141.45) instead of matching to float precision. g++ -O3
# vectorizes the same loop correctly. Disabling nvc++ SIMD here restores exact
# agreement (corr 1.0, max|rel diff| ~4e-7). Applied to both backends since the
# loop is shared source.
set(IDG_NVC_NOVECT "-Mnovect")
if(IDG_GPU_BACKEND STREQUAL "acc")
  add_compile_options(-acc ${IDG_GPU_FLAGS} ${IDG_NVC_NOVECT})
  add_link_options(-acc ${IDG_GPU_FLAGS} ${IDG_NVC_NOVECT})
elseif(IDG_GPU_BACKEND STREQUAL "omp")
  add_compile_options(-mp=gpu ${IDG_GPU_FLAGS} ${IDG_NVC_NOVECT})
  add_link_options(-mp=gpu ${IDG_GPU_FLAGS} ${IDG_NVC_NOVECT})
endif()

add_subdirectory(src)
