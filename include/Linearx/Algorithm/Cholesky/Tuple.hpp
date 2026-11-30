#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Cholesky/Result.hpp>

#include <cstddef>
#include <tuple>
#include <utility>

namespace linearx {
    /**
     * @brief Tuple access for `CholeskyResult`.
     *
     * @tparam Index Tuple element index.
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension.
     * @tparam L Storage layout.
     * @param result Cholesky result.
     * @return Packed factors for index 0, pivot vector for index 1.
     */
    template <std::size_t Index, typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr decltype(auto) get(CholeskyResult<T, N, L>& result) noexcept {
        if constexpr (Index == 0) {
            return result.Mat( );
        } else {
            return result.Ipiv( );
        }
    }

    template <std::size_t Index, typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr decltype(auto) get(const CholeskyResult<T, N, L>& result) noexcept {
        if constexpr (Index == 0) {
            return result.Mat( );
        } else {
            return result.Ipiv( );
        }
    }

    template <std::size_t Index, typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr decltype(auto) get(CholeskyResult<T, N, L>&& result) noexcept {
        if constexpr (Index == 0) {
            return std::move(result).Mat( );
        } else {
            return std::move(result).Ipiv( );
        }
    }
}

template <typename T, std::size_t N, linearx::Layout L>
struct std::tuple_size<linearx::CholeskyResult<T, N, L>>: std::integral_constant<std::size_t, 2> {};

template <typename T, std::size_t N, linearx::Layout L>
struct std::tuple_element<0, linearx::CholeskyResult<T, N, L>> {
    using type = linearx::Matrix<T, N, N, L>;
};

template <typename T, std::size_t N, linearx::Layout L>
struct std::tuple_element<1, linearx::CholeskyResult<T, N, L>> {
    using type = linearx::Vector<std::ptrdiff_t, N>;
};