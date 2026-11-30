#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/SVD/Thin.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the Moore-Penrose pseudoinverse from a thin SVD.
     *
     * For `A = U diag(s) V^T`, the pseudoinverse is
     *
     * @f[
     *     A^+ = V \operatorname{diag}(s^+) U^T,
     * @f]
     *
     * where `s_i^+ = 1 / s_i` for singular values above the threshold and zero otherwise.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view of size `m x n`; not modified.
     * @param inverse Output pseudoinverse of size `n x m`.
     * @param tolerance Absolute singular-value threshold. A value of zero selects
     *        `epsilon * max(m, n) * s_max`.
     * @return `true` on success; `false` for insufficient output dimensions or invalid
     *         tolerance.
     *
     * @pre `inverse.Rows( ) >= matrix.Cols( )`.
     * @pre `inverse.Cols( ) >= matrix.Rows( )`.
     * @post The input view is unchanged.
     * @note The output view must not alias the input.
     * @note Complexity is dominated by the thin SVD.
     */
    template <typename T, ViewLayout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_PseudoInverse(const MatrixView<T, L> matrix, MatrixView<T, L> inverse, const T tolerance = T{}) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t count = rows < cols ? rows : cols;

        if (inverse.Rows( ) < cols ||
            inverse.Cols( ) < rows ||
            tolerance < T{}) {
            return false;
        }

        for (std::size_t row = 0; row < inverse.Rows( ); ++row) {
            for (std::size_t col = 0; col < inverse.Cols( ); ++col) {
                inverse(row, col) = T{};
            }
        }

        if (rows == 0 || cols == 0) {
            return true;
        }

        constexpr Layout MatrixLayout = (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        Matrix<T, 0, 0, MatrixLayout> left(rows, count);
        Matrix<T, 0, 0, MatrixLayout> right(cols, count);
        Vector<T, 0> values = Vector<T, 0>::Zeros(count);

        if (!Internal_Thin_SVD(matrix, MatrixView{left}, VectorView{values}, MatrixView{right})) {
            return false;
        }

        T threshold = tolerance;
        if (threshold == T{}) {
            threshold = std::numeric_limits<T>::epsilon( )
                      * static_cast<T>(rows > cols ? rows : cols)
                      * values[0];
        }

        for (std::size_t component = 0; component < count; ++component) {
            if (values[component] <= threshold) {
                continue;
            }
            const T reciprocal = T{1} / values[component];
            for (std::size_t row = 0; row < cols; ++row) {
                const T scaled = right(row, component) * reciprocal;
                for (std::size_t col = 0; col < rows; ++col) {
                    inverse(row, col) += scaled * left(col, component);
                }
            }
        }
        return true;
    }
}