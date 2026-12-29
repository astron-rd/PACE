cmake_minimum_required(VERSION 3.21)
project(AllSky CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# To use clangd as LSP
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include_directories("${CMAKE_SOURCE_DIR}/include")

# Add various debugging options
option(ALL_SKY_DEBUG "Increase logging verbosity for debugging" OFF)
if(ALL_SKY_DEBUG)
  add_definitions(-DALL_SKY_DEBUG)
endif()

option(ALL_SKY_USE_OPENMP "Use OpenMP to parallelise the CPU loop" ON)
if(ALL_SKY_USE_OPENMP)
  add_definitions(-DALL_SKY_USE_OPENMP)
endif()

# GPU offloading backend for the image-formation kernel: off | omp | acc. omp:
# OpenMP target offloading; acc: OpenACC. Use with NVHPC nvc++ and the matching
# backend flag; the pragma is in src/kernels.cpp. Host buffers are pinned via
# -gpu=mem:separate:pinnedalloc to avoid pageable copies.
set(ALL_SKY_GPU_BACKEND
    "off"
    CACHE STRING
          "GPU offload backend for the image-formation kernel: off, omp, acc")
set_property(CACHE ALL_SKY_GPU_BACKEND PROPERTY STRINGS off omp acc)

set(ALL_SKY_GPU_OFFLOAD_FLAG "")
if(ALL_SKY_GPU_BACKEND STREQUAL "omp")
  add_definitions(-DALL_SKY_GPU_TARGET_OMP)
  set(ALL_SKY_GPU_OFFLOAD_FLAG -mp=gpu)
elseif(ALL_SKY_GPU_BACKEND STREQUAL "acc")
  add_definitions(-DALL_SKY_GPU_TARGET_ACC)
  set(ALL_SKY_GPU_OFFLOAD_FLAG -acc)
elseif(NOT ALL_SKY_GPU_BACKEND STREQUAL "off")
  message(FATAL_ERROR "ALL_SKY_GPU_BACKEND must be off, omp or acc")
endif()

# GPU compute capabilities for -gpu=: numeric capabilities (e.g. 89), or one of
# native, all, all-major. The default produces one fatbin for Ada (sm_89) and
# Blackwell (sm_120).
set(ALL_SKY_GPU_ARCHITECTURES
    "89;120"
    CACHE STRING "GPU compute capabilities, e.g. 89;120 or native")

if(ALL_SKY_GPU_OFFLOAD_FLAG)
  set(ALL_SKY_GPU_TARGETS "")
  foreach(arch IN LISTS ALL_SKY_GPU_ARCHITECTURES)
    if(NOT arch MATCHES "^([0-9]+|native|all|all-major)$")
      message(
        FATAL_ERROR
          "Invalid ALL_SKY_GPU_ARCHITECTURES entry '${arch}'; expected a "
          "numeric capability or one of native, all, all-major")
    endif()
    list(APPEND ALL_SKY_GPU_TARGETS "cc${arch}")
  endforeach()
  if(NOT ALL_SKY_GPU_TARGETS)
    message(FATAL_ERROR "ALL_SKY_GPU_ARCHITECTURES must not be empty")
  endif()
  list(JOIN ALL_SKY_GPU_TARGETS "," ALL_SKY_GPU_TARGETS)
  set(ALL_SKY_GPU_FLAGS ${ALL_SKY_GPU_OFFLOAD_FLAG}
                        "-gpu=${ALL_SKY_GPU_TARGETS},mem:separate:pinnedalloc")
  add_compile_options(${ALL_SKY_GPU_FLAGS})
  add_link_options(${ALL_SKY_GPU_FLAGS})
endif()

find_package(OpenMP)

add_executable(allsky src/main.cpp src/kernels.cpp)
target_link_libraries(allsky PRIVATE OpenMP::OpenMP_CXX)
target_include_directories(allsky PRIVATE ${PROJECT_SOURCE_DIR}/include)
