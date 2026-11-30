#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/SVD/Full.hpp>
#include <Linearx/Algorithm/SVD/Thin.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes an SVD into caller-provided views without using `SVDResult`.
     *
     * The output shapes select the representation:
     *
     * - full SVD when `U` provides at least `m x m` and `V` at least `n x n` storage;
     * - thin SVD when `U` provides at least `m x k` and `V` at least `n x k`, where
     *   `k = min(m, n)`.
     *
     * `SVDResult` is intentionally not used here; it is reserved for the higher-level
     * `SVD_Decomposition` and `SVD` APIs.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view.
     * @param U Output left singular vectors.
     * @param singularValues Output singular values.
     * @param V Output right singular vectors.
     * @return `true` on success; `false` for insufficient output dimensions.
     *
     * @pre The output views do not alias the input or each other.
     * @post The input view is unchanged.
     */
    template <typename T, ViewLayout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_SVD_Decomposition(const MatrixView<T, L> matrix, MatrixView<T, L> U, VectorView<T> singularValues,
                                                            MatrixView<T, L> V) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t count = rows < cols ? rows : cols;

        if (singularValues.Size( ) < count) {
            return false;
        }

        if (U.Cols( ) >= rows && V.Cols( ) >= cols) {
            return Internal_Full_SVD(matrix, U, singularValues, V);
        }
        if (U.Cols( ) >= count && V.Cols( ) >= count) {
            return Internal_Thin_SVD(matrix, U, singularValues, V);
        }
        return false;
    }
}