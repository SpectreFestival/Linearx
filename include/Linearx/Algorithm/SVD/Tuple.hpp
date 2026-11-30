#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/SVD/Result.hpp>

#include <cstddef>
#include <tuple>

namespace linearx {
    /**
     * @brief Tuple access for `SVDResult`.
     *
     * Element order is `U`, singular values, `V`.
     *
     * @tparam Index Tuple element index.
     * @tparam T Scalar type.
     * @tparam R Row count.
     * @tparam C Column count.
     * @tparam L Storage layout.
     * @param result SVD result.
     * @return Requested tuple element.
     */
    template <std::size_t Index, typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto get(const SVDResult<T, R, C, L>& result) noexcept {
        if constexpr (Index == 0) {
            return result.U( );
        } else if constexpr (Index == 1) {
            return result.Singular( );
        } else {
            return result.V( );
        }
    }

    template <std::size_t Index, typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto get(SVDResult<T, R, C, L>&& result) noexcept {
        if constexpr (Index == 0) {
            return result.U( );
        } else if constexpr (Index == 1) {
            return result.Singular( );
        } else {
            return result.V( );
        }
    }
}

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
struct std::tuple_size<linearx::SVDResult<T, R, C, L>>: std::integral_constant<std::size_t, 3> {};

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
struct std::tuple_element<0, linearx::SVDResult<T, R, C, L>> {
    using type = linearx::SVDResult<T, R, C, L>::MatrixU;
};

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
struct std::tuple_element<1, linearx::SVDResult<T, R, C, L>> {
    using type = linearx::SVDResult<T, R, C, L>::SingularVector;
};

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
struct std::tuple_element<2, linearx::SVDResult<T, R, C, L>> {
    using type = linearx::SVDResult<T, R, C, L>::MatrixV;
};