cmake_minimum_required(VERSION 3.21)
project(quest_runner C CXX)

# QuEST comparator for the cross-simulator comparison harness. Fetches QuEST at
# a pinned tag and builds it as a static library in double precision, with
# OpenMP multithreading on CPU or CUDA on GPU (`-DQUEST_RUNNER_CUDA=ON`).
# AVX2, FMA and BMI2 are enabled to match the instruction sets PRISM-Q
# dispatches to at run time; the build then needs a CPU that has them.
include(FetchContent)
option(QUEST_RUNNER_CUDA "Build quest_runner with CUDA GPU acceleration" OFF)
set(QUEST_TAG "v4.3.0" CACHE STRING "QuEST git tag to build against")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(QUEST_FLOAT_PRECISION 2 CACHE STRING "" FORCE)
set(QUEST_ENABLE_OMP ON CACHE BOOL "" FORCE)
set(QUEST_ENABLE_MPI OFF CACHE BOOL "" FORCE)
set(QUEST_ENABLE_NUMA OFF CACHE BOOL "" FORCE)
if(QUEST_RUNNER_CUDA)
  enable_language(CUDA)
  set(QUEST_ENABLE_CUDA ON CACHE BOOL "" FORCE)
else()
  set(QUEST_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
endif()
set(QUEST_ENABLE_BMI2 ON CACHE BOOL "" FORCE)
set(QUEST_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(QUEST_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  quest
  GIT_REPOSITORY https://github.com/QuEST-Kit/QuEST.git
  GIT_TAG ${QUEST_TAG}
  GIT_SHALLOW TRUE
)
if(MSVC)
  set(QUEST_RUNNER_FLAGS /arch:AVX2)
  if(NOT QUEST_RUNNER_CUDA)
    # Use MSVC's LLVM OpenMP runtime instead of legacy OpenMP 2.0 (vcomp140).
    set(OpenMP_C_FLAGS "/openmp:llvm" CACHE STRING "" FORCE)
    set(OpenMP_CXX_FLAGS "/openmp:llvm" CACHE STRING "" FORCE)
  endif()
else()
  set(QUEST_RUNNER_FLAGS -mavx2 -mfma -mbmi2)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${QUEST_RUNNER_FLAGS}>)
FetchContent_MakeAvailable(quest)

if(QUEST_RUNNER_CUDA)
  add_executable(quest_runner main.cpp gpu_probs.cu)
else()
  add_executable(quest_runner main.cpp)
endif()
target_compile_features(quest_runner PRIVATE cxx_std_17)
target_compile_definitions(quest_runner PRIVATE QUEST_RUNNER_TAG="${QUEST_TAG}")
if(QUEST_RUNNER_CUDA)
  target_compile_definitions(quest_runner PRIVATE QUEST_RUNNER_GPU=1)
endif()
find_package(OpenMP REQUIRED)
target_link_libraries(quest_runner PRIVATE QuEST::QuEST OpenMP::OpenMP_CXX)
string(JOIN " " QUEST_RUNNER_BUILD_FLAGS ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE} ${QUEST_RUNNER_FLAGS} ${OpenMP_CXX_FLAGS})
set(QUEST_RUNNER_BUILD_DESC "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}, ${QUEST_RUNNER_BUILD_FLAGS}")
if(QUEST_RUNNER_CUDA)
  string(APPEND QUEST_RUNNER_BUILD_DESC ", nvcc ${CMAKE_CUDA_COMPILER_VERSION}")
  if(CMAKE_CUDA_ARCHITECTURES)
    string(APPEND QUEST_RUNNER_BUILD_DESC " for ${CMAKE_CUDA_ARCHITECTURES}")
  endif()
endif()
string(REPLACE "\\" "/" QUEST_RUNNER_BUILD_DESC "${QUEST_RUNNER_BUILD_DESC}")
string(REPLACE "\"" "" QUEST_RUNNER_BUILD_DESC "${QUEST_RUNNER_BUILD_DESC}")
target_compile_definitions(
  quest_runner PRIVATE
  QUEST_RUNNER_BUILD="${QUEST_RUNNER_BUILD_DESC}"
)
