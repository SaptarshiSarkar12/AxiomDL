cmake_minimum_required(VERSION 4.4)
project(AxiomDL
        VERSION 1.0.0
        DESCRIPTION "A C++ deep learning framework"
        LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AXIOM_ENABLE_CUDA "Enable CUDA backend" OFF)
if(AXIOM_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDA REQUIRED)
endif()
option(AXIOM_BUILD_TESTS "Build unit tests" ON)

add_library(axiom_core
        src/core/storage.cpp
        src/core/tensor.cpp
        src/ops/arithmetic.cpp
        src/ops/creation.cpp
        src/ops/reductions.cpp
        src/ops/linalg.cpp
        src/autograd/value.cpp
        src/backends/cpu/allocator.cpp
        src/backends/cpu/arithmetic.cpp
        src/backends/cpu/creation.cpp
        src/backends/cpu/reductions.cpp
        src/backends/cpu/linalg.cpp
)
target_include_directories(axiom_core
        PUBLIC include
        PRIVATE src
)
target_compile_features(axiom_core PUBLIC cxx_std_23)

# Tests
if(AXIOM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()