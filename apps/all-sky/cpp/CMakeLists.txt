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
# OpenMP target offloading; acc: OpenACC. Build with the matching backend
# compiler (e.g. NVHPC nvc++ -mp=gpu or -acc); the pragma is in src/kernels.cpp,
# the flags below only add the compile/link switches. Use
# -DALL_SKY_GPU_BACKEND=omp|acc together with -DCMAKE_CXX_COMPILER=nvc++ on the
# command line. The kernel host buffers are pinned via the
# -gpu=mem:separate:pinnedalloc route, which avoids pageable copies.
set(ALL_SKY_GPU_BACKEND
    "off"
    CACHE STRING
          "GPU offload backend for the image-formation kernel: off, omp, acc")
set_property(CACHE ALL_SKY_GPU_BACKEND PROPERTY STRINGS off omp acc)
if(ALL_SKY_GPU_BACKEND STREQUAL "omp")
  add_definitions(-DALL_SKY_GPU_TARGET_OMP)
elseif(ALL_SKY_GPU_BACKEND STREQUAL "acc")
  add_definitions(-DALL_SKY_GPU_TARGET_ACC)
endif()

# GPU compute capabilities for the -gpu= flag, in the style of CMake's
# CMAKE_CUDA_ARCHITECTURES: bare numbers (70, 80, 86, ...) or the keywords
# native, all and all-major. The default covers the GPU models used for the
# all-sky app in one multi-arch fatbin: AD4000 (89) and B4000 (120). A
# single-arch build crashes on the other card, so narrow the list only when the
# target machine is known.
set(ALL_SKY_GPU_ARCHITECTURES
    "89;120"
    CACHE STRING "GPU compute capabilities, e.g. 89;120 or native")

# Configure targets
set(ALL_SKY_GPU_TARGET "")
string(REPLACE " " ";" ALL_SKY_GPU_ARCH_LIST "${ALL_SKY_GPU_ARCHITECTURES}")
foreach(arch IN LISTS ALL_SKY_GPU_ARCH_LIST)
  if(arch MATCHES "^[0-9]+$" OR arch MATCHES "^(native|all|all-major)$")
    string(APPEND ALL_SKY_GPU_TARGET "cc${arch},")
  else()
    message(
      FATAL_ERROR
        "ALL_SKY_GPU_ARCHITECTURES entry '${arch}' must be a numeric "
        "compute capability (e.g. 89) or one of native, all, all-major")
  endif()
endforeach()
if(ALL_SKY_GPU_TARGET STREQUAL "")
  message(
    FATAL_ERROR "ALL_SKY_GPU_ARCHITECTURES must contain at least one entry, "
                "e.g. 89;120")
endif()
string(REGEX REPLACE ",$" "" ALL_SKY_GPU_TARGET "${ALL_SKY_GPU_TARGET}")
set(ALL_SKY_GPU_FLAGS "-gpu=${ALL_SKY_GPU_TARGET},mem:separate:pinnedalloc")
if(ALL_SKY_GPU_BACKEND STREQUAL "acc")
  add_compile_options(-acc ${ALL_SKY_GPU_FLAGS})
  add_link_options(-acc ${ALL_SKY_GPU_FLAGS})
elseif(ALL_SKY_GPU_BACKEND STREQUAL "omp")
  add_compile_options(-mp=gpu ${ALL_SKY_GPU_FLAGS})
  add_link_options(-mp=gpu ${ALL_SKY_GPU_FLAGS})
endif()

find_package(OpenMP)

add_executable(allsky src/main.cpp src/kernels.cpp)
target_link_libraries(allsky PRIVATE OpenMP::OpenMP_CXX)
target_include_directories(allsky PRIVATE ${PROJECT_SOURCE_DIR}/include)
