/***********************************************************************************
 * @file Error.hpp
 * @brief Error reporting helper for Linearx.
 *
 * By default, `Error` terminates the process. Defining `LINEARX_ENABLE_EXCEPTION` switches
 * error reporting to throwing `std::runtime_error` instead.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>

namespace linearx {
    /**
     * @brief Reports a fatal Linearx error.
     *
     * @param message Human-readable error message.
     *
     * @note By default, this function calls `std::terminate( )` and the message is discarded.
     * @note If `LINEARX_ENABLE_EXCEPTION` is defined, this function throws
     *       `std::runtime_error(message)` instead.
     * @note This function never returns.
     */
    [[noreturn]] inline void Error(const std::string_view message) {
#if defined(LINEARX_ENABLE_EXCEPTION)
        throw std::runtime_error(std::string(message));
#else
        (void)message;
        std::terminate( );
#endif
    }
}