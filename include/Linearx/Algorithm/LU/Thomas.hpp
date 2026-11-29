#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Factors a tridiagonal matrix into packed unit-lower and upper bidiagonal factors.
     *
     * The Thomas recurrence is applied without pivoting:
     *
     * @f[
     *     l_i = \frac{a_{i,i-1}}{d_{i-1}}, \qquad
     *     d_i = a_{i,i} - l_i a_{i-1,i},
     * @f]
     *
     * where the resulting diagonal `d_i` is the diagonal of `U`, the multipliers `l_i` are stored
     * below the diagonal of `L`, and the original super-diagonal is retained as `U`'s
     * super-diagonal. The packed result uses the same convention as `LU_Decomposition`.
     *
     * The input is expected to be tridiagonal. Entries outside the three diagonals are ignored
     * and are set to zero in the packed result. The decomposition is performed in temporary
     * `O(n)` vectors, so a zero pivot leaves the input view unchanged.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square tridiagonal matrix view; overwritten with packed LU factors on success.
     * @return `true` on success; `false` for a non-square matrix or a zero diagonal pivot.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @post On success, the lower diagonal contains the multipliers, the diagonal contains `U`'s
     *       diagonal, and the upper diagonal contains `U`'s super-diagonal.
     * @post On failure, the input view is unchanged.
     * @note Complexity is `O(n)` time and `O(n)` additional storage.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_LU_Tridiagonal_Matrix(MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;

        if (matrix.Rows( ) != matrix.Cols( )) {
            return false;
        }

        const std::size_t size = matrix.Rows( );
        if (size == 0) {
            return true;
        }

        Vector<Scalar, 0> lower    = Vector<Scalar, 0>::Zeros(size);
        Vector<Scalar, 0> diagonal = Vector<Scalar, 0>::Zeros(size);
        Vector<Scalar, 0> upper    = Vector<Scalar, 0>::Zeros(size);

        for (std::size_t index = 0; index < size; ++index) {
            diagonal[index] = matrix(index, index);
            if (index > 0) {
                lower[index] = matrix(index, index - 1);
            }
            if (index + 1 < size) {
                upper[index] = matrix(index, index + 1);
            }
        }

        for (std::size_t index = 0; index + 1 < size; ++index) {
            if (diagonal[index] == Scalar{}) {
                return false;
            }
            lower[index + 1] /= diagonal[index];
            diagonal[index + 1] -= lower[index + 1] * upper[index];
        }

        if (diagonal[size - 1] == Scalar{}) {
            return false;
        }

        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                matrix(row, col) = Scalar{};
            }
            matrix(row, row) = diagonal[row];
            if (row > 0) {
                matrix(row, row - 1) = lower[row];
            }
            if (row + 1 < size) {
                matrix(row, row + 1) = upper[row];
            }
        }
        return true;
    }

    /**
     * @brief Factors a tridiagonal matrix and returns its packed factors.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param matrix Tridiagonal matrix; consumed by the factorization.
     * @return Pair of the packed factor matrix and a success flag.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note On failure the returned matrix is the original input and `success` is `false`.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto Internal_LU_Tridiagonal_Matrix(Matrix<T, N, N, L>&& matrix) noexcept {
        auto matrixView = MatrixView{matrix};
        const bool success = Internal_LU_Tridiagonal_Matrix(matrixView);
        return std::make_tuple(std::forward<Matrix<T, N, N, L>>(matrix), success);
    }

    /**
     * @brief Factors a tridiagonal matrix without modifying the source.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param matrix Tridiagonal matrix.
     * @return Pair of the packed factor matrix and a success flag.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The input is copied; the original matrix is not modified.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto Internal_LU_Tridiagonal_Matrix(const Matrix<T, N, N, L>& matrix) noexcept {
        auto copy = matrix.Clone( );
        return Internal_LU_Tridiagonal_Matrix(std::move(copy));
    }
}
