#pragma once

#include <Linearx/Core.hpp>

namespace linearx {
    /**
     * @brief Sums all elements of a matrix view.
     *
     * The view is traversed in its storage order through `begin( )` and `end( )`.
     *
     * @tparam T Scalar type.
     * @tparam L View storage order.
     * @param matrix Matrix view to reduce.
     * @return Sum of all entries, initialized with `T{}`.
     *
     * @note The reduction performs no allocation.
     * @note The result is order-independent for ordinary arithmetic types.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] T Internal_Sum(const MatrixView<T, L> matrix) noexcept {
        return std::accumulate(matrix.begin( ), matrix.end( ), T{});
    }

    /**
     * @brief Sums all elements of a matrix.
     *
     * @tparam T Scalar type.
     * @tparam R Row count; `0` selects run-time rows.
     * @tparam C Column count; `0` selects run-time columns.
     * @tparam L Storage layout.
     * @param matrix Matrix to reduce.
     * @return Sum of all entries, initialized with `T{}`.
     *
     * @note The reduction performs no allocation.
     * @note Empty matrices return `T{}`.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] T Sum(const Matrix<T, R, C, L>& matrix) noexcept {
        return Internal_Sum(MatrixView{matrix});
    }
}