#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/QR/Forward.hpp>
#include <Linearx/Algorithm/QR/Householder.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Solves a full-column-rank least-squares problem with Householder QR.
     *
     * For an `m x n` matrix with `m >= n`, this function minimizes
     *
     * @f[
     *     \lVert A x - b \rVert_2
     * @f]
     *
     * by factoring `A = Q R`, applying `Q^T` to `b`, and solving the leading `n x n`
     * upper-triangular system. The result is the least-squares solution.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Coefficient matrix view with `Rows >= Cols`.
     * @param rhs Right-hand-side vector view with size `matrix.Rows( )`.
     * @param solution Output vector view with size `matrix.Cols( )`.
     * @return `true` on success; `false` for incompatible dimensions, an underdetermined system,
     *         or a zero diagonal entry of `R`.
     *
     * @pre `matrix.Rows( ) >= matrix.Cols( )`.
     * @pre `rhs.Size( ) == matrix.Rows( )`.
     * @pre `solution.Size( ) == matrix.Cols( )`.
     * @post On success, `solution` contains the least-squares solution.
     * @post On failure, `solution` is unchanged.
     * @note The input matrix and right-hand side are copied internally.
     * @note Complexity is `O(m * n^2)` time and `O(m * n)` storage.
     */
    template <typename T, ViewLayout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_LeastSquares_QR(const MatrixView<T, L> matrix, const VectorView<T> rhs, VectorView<T> solution) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );

        if (rows < cols || rhs.Size( ) != rows || solution.Size( ) != cols) {
            return false;
        }

        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        Matrix<T, 0, 0, MatrixLayout> factors(rows, cols);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                factors(row, col) = matrix(row, col);
            }
        }

        Vector<T, 0> tau = Vector<T, 0>::Zeros(cols);
        if (!Internal_Householder_QR_Decomposition(
                    MatrixView{factors}, VectorView{tau})) {
            return false;
        }

        Vector<T, 0> transformed = Vector<T, 0>::Zeros(rows);
        for (std::size_t row = 0; row < rows; ++row) {
            transformed[row] = rhs[row];
        }
        if (!Internal_Householder_Forward(
                    MatrixView{factors}, VectorView{tau}, VectorView{transformed})) {
            return false;
        }

        Vector<T, 0> result = Vector<T, 0>::Zeros(cols);
        for (std::size_t row = cols; row-- > 0;) {
            if (factors(row, row) == T{}) {
                return false;
            }
            T value = transformed[row];
            for (std::size_t col = row + 1; col < cols; ++col) {
                value -= factors(row, col) * result[col];
            }
            result[row] = value / factors(row, row);
        }

        for (std::size_t index = 0; index < cols; ++index) {
            solution[index] = result[index];
        }
        return true;
    }
}