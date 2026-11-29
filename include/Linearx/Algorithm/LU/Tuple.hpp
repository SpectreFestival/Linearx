/***********************************************************************************
 * @file Tuple.hpp
 * @brief Tuple-like access for LUResult.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <tuple>
#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU/Result.hpp>

#include <tuple>

namespace linearx {
    template <std::size_t Index, typename Tuple>
    [[nodiscard]] constexpr decltype(auto) get(Tuple&& result) noexcept {
        if constexpr (Index == 0) {
            return std::forward<Tuple>(result).Mat( );
        } else {
            return std::forward<Tuple>(result).Ipiv( );
        }
    }
}

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
struct std::tuple_size<linearx::LUResult<T, R, C, L>>: std::integral_constant<std::size_t, 2> {};

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
struct std::tuple_element<0, linearx::LUResult<T, R, C, L>> {
    using type = linearx::Matrix<T, R, C, L>;
};

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
struct std::tuple_element<1, linearx::LUResult<T, R, C, L>> {
    using type = linearx::Vector<std::size_t, R>;
};