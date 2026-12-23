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

find_package(OpenMP)

add_executable(allsky src/main.cpp src/kernels.cpp)
target_link_libraries(allsky PRIVATE OpenMP::OpenMP_CXX)
target_include_directories(allsky PRIVATE ${PROJECT_SOURCE_DIR}/include)
