/***********************************************************************************
 * @file Macros.hpp
 * @brief Compiler feature and attribute macros used by Linearx.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#if defined(_MSC_VER)
    #define LINEARX_COMPILER_MSVC 1
#else
    #define LINEARX_COMPILER_MSVC 0
#endif

#if defined(__clang__)
    #define LINEARX_COMPILER_CLANG 1
#else
    #define LINEARX_COMPILER_CLANG 0
#endif

#if defined(__GNUC__) && !defined(__clang__)
    #define LINEARX_COMPILER_GCC 1
#else
    #define LINEARX_COMPILER_GCC 0
#endif

#if LINEARX_COMPILER_MSVC
    #define LINEARX_FORCEINLINE __forceinline
    #define LINEARX_NOINLINE    __declspec(noinline)
#elif LINEARX_COMPILER_CLANG || LINEARX_COMPILER_GCC
    #define LINEARX_FORCEINLINE inline __attribute__((always_inline))
    #define LINEARX_NOINLINE    __attribute__((noinline))
#else
    #define LINEARX_FORCEINLINE inline
    #define LINEARX_NOINLINE
#endif

#if LINEARX_COMPILER_MSVC
    #define LINEARX_RESTRICT __restrict
#elif LINEARX_COMPILER_CLANG || LINEARX_COMPILER_GCC
    #define LINEARX_RESTRICT __restrict__
#else
    #define LINEARX_RESTRICT
#endif

#if defined(__has_cpp_attribute)
    #if __has_cpp_attribute(nodiscard)
        #define LINEARX_NODISCARD [[nodiscard]]
    #else
        #define LINEARX_NODISCARD
    #endif

    #if __has_cpp_attribute(noreturn)
        #define LINEARX_NORETURN [[noreturn]]
    #else
        #define LINEARX_NORETURN
    #endif

    #if __has_cpp_attribute(maybe_unused)
        #define LINEARX_MAYBE_UNUSED [[maybe_unused]]
    #else
        #define LINEARX_MAYBE_UNUSED
    #endif

    #if __has_cpp_attribute(deprecated)
        #define LINEARX_DEPRECATED [[deprecated]]
    #else
        #define LINEARX_DEPRECATED
    #endif

    #if __has_cpp_attribute(likely) >= 201803L
        #define LINEARX_LIKELY [[likely]]
    #else
        #define LINEARX_LIKELY
    #endif

    #if __has_cpp_attribute(unlikely) >= 201803L
        #define LINEARX_UNLIKELY [[unlikely]]
    #else
        #define LINEARX_UNLIKELY
    #endif
#else
    #define LINEARX_NODISCARD
    #define LINEARX_NORETURN
    #define LINEARX_MAYBE_UNUSED
    #define LINEARX_DEPRECATED
    #define LINEARX_LIKELY
    #define LINEARX_UNLIKELY
#endif