#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Inverts an upper-triangular square matrix in place.
     *
     * The input is treated as an upper-triangular matrix; entries strictly below the diagonal are
     * ignored and overwritten with zero in the result. The diagonal must be non-zero.
     *
     * The implementation copies the input once so every original entry `U(i, k)` remains available
     * while the inverse row `W(i, j)` is being assembled. Rows are processed from bottom to top:
     *
     * @f[
     *     W_{ii} = \frac{1}{U_{ii}}, \qquad
     *     W_{ij} = -\frac{1}{U_{ii}} \sum_{k=i+1}^{j} U_{ik} W_{kj}.
     * @f]
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square upper-triangular matrix view; overwritten with its inverse on success.
     * @return `true` on success; `false` for a non-square matrix or a zero diagonal entry.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @pre Entries below the diagonal are unspecified and are not part of the input.
     * @post On success, entries below the diagonal are zero.
     * @post On failure, the view is unchanged.
     * @note Allocates one working matrix of the same shape and layout.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_Inverse_Upper_Matrix(MatrixView<T, L>& matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t size = matrix.Rows( );
        if (size != matrix.Cols( )) {
            return false;
        }
        if (size == 0) {
            return true;
        }

        for (std::size_t index = 0; index < size; ++index) {
            if (matrix(index, index) == Scalar{}) {
                return false;
            }
        }

        Matrix<Scalar, 0, 0, MatrixLayout> original(size, size);
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                original(row, col) = matrix(row, col);
                matrix(row, col) = Scalar{};
            }
        }

        for (std::size_t index = size; index-- > 0;) {
            const std::size_t row = index;
            const Scalar inverseDiagonal = Scalar{1} / original(row, row);
            matrix(row, row) = inverseDiagonal;

            for (std::size_t col = row + 1; col < size; ++col) {
                Scalar sum{};
                for (std::size_t k = row + 1; k <= col; ++k) {
                    sum += original(row, k) * matrix(k, col);
                }
                matrix(row, col) = -sum * inverseDiagonal;
            }
        }
        return true;
    }

    /**
     * @brief Inverts a lower-triangular square matrix in place.
     *
     * The input is treated as a lower-triangular matrix; entries strictly above the diagonal are
     * ignored and overwritten with zero in the result. The diagonal must be non-zero.
     *
     * Rows are processed from top to bottom. The original matrix is preserved in a working copy:
     *
     * @f[
     *     W_{ii} = \frac{1}{L_{ii}}, \qquad
     *     W_{ij} = -\frac{1}{L_{ii}} \sum_{k=j}^{i-1} L_{ik} W_{kj}.
     * @f]
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square lower-triangular matrix view; overwritten with its inverse on success.
     * @return `true` on success; `false` for a non-square matrix or a zero diagonal entry.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @pre Entries above the diagonal are unspecified and are not part of the input.
     * @post On success, entries above the diagonal are zero.
     * @post On failure, the view is unchanged.
     * @note Allocates one working matrix of the same shape and layout.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_Inverse_Lower_Matrix(MatrixView<T, L>& matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t size = matrix.Rows( );
        if (size != matrix.Cols( )) {
            return false;
        }
        if (size == 0) {
            return true;
        }

        for (std::size_t index = 0; index < size; ++index) {
            if (matrix(index, index) == Scalar{}) {
                return false;
            }
        }

        Matrix<Scalar, 0, 0, MatrixLayout> original(size, size);
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                original(row, col) = matrix(row, col);
                matrix(row, col) = Scalar{};
            }
        }

        for (std::size_t row = 0; row < size; ++row) {
            const Scalar inverseDiagonal = Scalar{1} / original(row, row);
            matrix(row, row) = inverseDiagonal;

            for (std::size_t col = 0; col < row; ++col) {
                Scalar sum{};
                for (std::size_t k = col; k < row; ++k) {
                    sum += original(row, k) * matrix(k, col);
                }
                matrix(row, col) = -sum * inverseDiagonal;
            }
        }
        return true;
    }
}