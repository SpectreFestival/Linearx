cmake_minimum_required(VERSION 3.20)
project(Linearx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

option(LINEARX_BUILD_BENCHMARKS "Build internal Google Benchmark targets" ON)
option(LINEARX_BUILD_TESTS "Build GoogleTest targets" ON)
option(LINEARX_BUILD_PYTHON "Build the PyLinearx Python extension" ON)

# -----------------------------------------------------------------------------
# Common target
# -----------------------------------------------------------------------------
add_library(Linearx_Headers INTERFACE)
target_include_directories(Linearx_Headers INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_features(Linearx_Headers INTERFACE cxx_std_20)

function(linearx_apply_build_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    if(MSVC)
        target_compile_options(${target} PRIVATE /O2)
    else()
        target_compile_options(${target} PRIVATE -O3)
    endif()
endfunction()

# -----------------------------------------------------------------------------
# Google Benchmark
# -----------------------------------------------------------------------------
if(LINEARX_BUILD_BENCHMARKS)
    include(FetchContent)

    set(BENCHMARK_ENABLE_TESTING        OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS    OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL        OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_DOXYGEN        OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR         OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_DOWNLOAD_DEPENDENCIES OFF CACHE BOOL "" FORCE)

    set(LINEARX_BENCHMARK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ThirdPart/benchmark")
    if(EXISTS "${LINEARX_BENCHMARK_DIR}/CMakeLists.txt")
        add_subdirectory("${LINEARX_BENCHMARK_DIR}" EXCLUDE_FROM_ALL)
    else()
        message(STATUS "Linearx: ThirdPart/benchmark not found, fetching Google Benchmark")
        FetchContent_Declare(googlebenchmark
                GIT_REPOSITORY https://github.com/google/benchmark.git
                GIT_TAG v1.9.1
        )
        FetchContent_MakeAvailable(googlebenchmark)
    endif()

    file(GLOB LINEARX_BENCHMARK_SOURCES CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/Benchmark/Internal_Benchmark_*.cpp"
    )

    if(LINEARX_BENCHMARK_SOURCES)
        add_subdirectory(Benchmark)
    endif()
endif()

# -----------------------------------------------------------------------------
# GoogleTest
# -----------------------------------------------------------------------------
if(LINEARX_BUILD_TESTS)
    include(CTest)
    enable_testing()

    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        message(STATUS "Linearx: system GoogleTest not found, fetching googletest")
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(googletest
                GIT_REPOSITORY https://github.com/google/googletest.git
                GIT_TAG v1.14.0
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_subdirectory(GTest)
endif()

# -----------------------------------------------------------------------------
# Python extension
# -----------------------------------------------------------------------------
if(LINEARX_BUILD_PYTHON)
    add_subdirectory(Python)
endif()

# -----------------------------------------------------------------------------
# Demo executable
# -----------------------------------------------------------------------------
add_executable(Linearx main.cpp)
target_link_libraries(Linearx PRIVATE Linearx_Headers)
linearx_apply_build_flags(Linearx)

target_include_directories(Linearx PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/ThirdPart/pybind11
        ${CMAKE_CURRENT_SOURCE_DIR}/ThirdPart/benchmark/include
)