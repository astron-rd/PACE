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

# GPU offloading backend for the gridding kernel: off | omp | acc. omp: OpenMP
# target offloading; acc: OpenACC. Use with NVHPC nvc++ and the matching backend
# flag; the offloaded kernel is in src/kernels.cpp. Device memory uses the
# separate model with pinned host allocations so the single batched transfer of
# the input arrays does not go through pageable memory.
set(IDG_GPU_BACKEND
    "off"
    CACHE STRING "GPU offload backend for the gridding kernel: off, omp, acc")
set_property(CACHE IDG_GPU_BACKEND PROPERTY STRINGS off omp acc)

set(IDG_GPU_OFFLOAD_FLAG "")
if(IDG_GPU_BACKEND STREQUAL "omp")
  add_definitions(-DIDG_GPU_TARGET_OMP)
  set(IDG_GPU_OFFLOAD_FLAG -mp=gpu)
elseif(IDG_GPU_BACKEND STREQUAL "acc")
  add_definitions(-DIDG_GPU_TARGET_ACC)
  set(IDG_GPU_OFFLOAD_FLAG -acc)
elseif(NOT IDG_GPU_BACKEND STREQUAL "off")
  message(FATAL_ERROR "IDG_GPU_BACKEND must be off, omp or acc")
endif()

# GPU compute capabilities for -gpu=: numeric capabilities (e.g. 70), or one of
# native, all, all-major. The default produces one fatbin for all configured
# architectures.
set(IDG_GPU_ARCHITECTURES
    "70;80;86;89;120"
    CACHE STRING "GPU compute capabilities, e.g. 70;80;86;89;120 or native")

if(IDG_GPU_OFFLOAD_FLAG)
  set(IDG_GPU_TARGETS "")
  foreach(arch IN LISTS IDG_GPU_ARCHITECTURES)
    if(NOT arch MATCHES "^([0-9]+|native|all|all-major)$")
      message(
        FATAL_ERROR
          "Invalid IDG_GPU_ARCHITECTURES entry '${arch}'; expected a numeric "
          "capability or one of native, all, all-major")
    endif()
    list(APPEND IDG_GPU_TARGETS "cc${arch}")
  endforeach()
  if(NOT IDG_GPU_TARGETS)
    message(FATAL_ERROR "IDG_GPU_ARCHITECTURES must not be empty")
  endif()
  list(JOIN IDG_GPU_TARGETS "," IDG_GPU_TARGETS)
  # -Mnovect: NVHPC auto-vectorization at -O2/-O3 mis-compiles the complex
  # accumulation loop in kernels.cpp; g++ vectorizes the same loop correctly.
  # Applied to both backends since the loop is shared source.
  set(IDG_GPU_FLAGS ${IDG_GPU_OFFLOAD_FLAG}
                    "-gpu=${IDG_GPU_TARGETS},mem:separate:pinnedalloc" -Mnovect)
  add_compile_options(${IDG_GPU_FLAGS})
  add_link_options(${IDG_GPU_FLAGS})
endif()

add_subdirectory(src)
