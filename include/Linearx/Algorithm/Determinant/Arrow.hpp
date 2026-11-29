#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Determinant/Dense.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the determinant of an arrow-head matrix.
     *
     * Two standard arrow orientations are recognized:
     *
     * - first row and first column are dense, while the trailing block is diagonal;
     * - last row and last column are dense, while the leading block is diagonal.
     *
     * For the first orientation, with diagonal pivots `d_i = A(i, i)`, the Schur-complement
     * formula is
     *
     * @f[
     *     \det(A) = \left(\prod_{i=1}^{n-1} d_i\right)
     *               \left(A_{00} - \sum_{i=1}^{n-1} \frac{A_{0i} A_{i0}}{d_i}\right).
     * @f]
     *
     * The last-row orientation uses the analogous formula with the final diagonal entry. If the
     * matrix is not a recognized arrow structure or a required diagonal pivot is zero, the
     * function falls back to the dense LU determinant.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square arrow-head matrix view.
     * @return Determinant of `matrix`, or `T{}` when the view is not square.
     *
     * @post The input view and its element buffer are unchanged.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Arror_Matrix(MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;

        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        const std::size_t size = matrix.Rows( );
        if (size == 0) {
            return T{1};
        }
        if (size == 1) {
            return matrix(0, 0);
        }

        bool firstArrow = true;
        for (std::size_t row = 1; row < size && firstArrow; ++row) {
            for (std::size_t col = 1; col < size; ++col) {
                if (row != col && matrix(row, col) != Scalar{}) {
                    firstArrow = false;
                    break;
                }
            }
        }

        if (firstArrow) {
            Scalar product{1};
            for (std::size_t index = 1; index < size; ++index) {
                product *= matrix(index, index);
            }
            if (product != Scalar{}) {
                Scalar correction = matrix(0, 0);
                for (std::size_t index = 1; index < size; ++index) {
                    correction -= matrix(0, index) * matrix(index, 0) / matrix(index, index);
                }
                return static_cast<T>(product * correction);
            }
        }

        bool lastArrow = true;
        for (std::size_t row = 0; row + 1 < size && lastArrow; ++row) {
            for (std::size_t col = 0; col + 1 < size; ++col) {
                if (row != col && matrix(row, col) != Scalar{}) {
                    lastArrow = false;
                    break;
                }
            }
        }

        if (lastArrow) {
            Scalar product{1};
            for (std::size_t index = 0; index + 1 < size; ++index) {
                product *= matrix(index, index);
            }
            if (product != Scalar{}) {
                Scalar correction = matrix(size - 1, size - 1);
                for (std::size_t index = 0; index + 1 < size; ++index) {
                    correction -= matrix(size - 1, index) * matrix(index, size - 1) / matrix(index, index);
                }
                return static_cast<T>(product * correction);
            }
        }

        return Internal_Determinant_Dense_Matrix(matrix);
    }
}