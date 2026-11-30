#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/QR/Householder.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Solves `A x = b` with a Householder QR factorization.
     *
     * For a tall `m x n` matrix the result is the least-squares solution; for a square matrix it
     * is the ordinary solution. The algorithm applies `Q^T` to the right-hand side with the
     * compact reflectors and then solves the upper-triangular system `R x = (Q^T b)[0..n)`.
     *
     * @tparam T Floating-point scalar type.
     * @tparam R Compile-time row count; `0` selects run-time dimensions.
     * @tparam C Compile-time column count; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param A Coefficient matrix with `A.Rows( ) >= A.Cols( )`.
     * @param b Right-hand side.
     * @return Pair of the solution vector and a success flag.
     *
     * @pre `A.Rows( ) >= A.Cols( )`.
     * @pre `b.Size( ) == A.Rows( )`.
     * @pre `R` is full column rank.
     * @note Returns `false` for a dimension mismatch, an underdetermined system, or a zero
     *       diagonal entry of `R`.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L> requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr auto Internal_QR_Solve(const Matrix<T, R, C, L>& A, const Vector<T, R>& b) noexcept {
        using Scalar = T;
        using Solution = Vector<T, C>;
        constexpr Layout MatrixLayout =
                (L == Layout::RowMajor) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t rows = A.Rows( );
        const std::size_t cols = A.Cols( );
        Solution x;
        if constexpr (C == 0) {
            x = Solution(cols);
        }

        if (rows < cols || b.Size( ) != rows) {
            return std::make_tuple(std::move(x), false);
        }

        Matrix<Scalar, 0, 0, MatrixLayout> factors(rows, cols);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                factors(row, col) = A(row, col);
            }
        }

        Vector<Scalar, 0> tau = Vector<Scalar, 0>::Zeros(cols);
        if (!Internal_Householder_QR_Decomposition(MatrixView{factors}, VectorView{tau})) {
            return std::make_tuple(std::move(x), false);
        }

        Vector<Scalar, 0> transformed = Vector<Scalar, 0>::Zeros(rows);
        for (std::size_t row = 0; row < rows; ++row) {
            transformed[row] = b[row];
        }
        if (!Internal_Householder_Forward(MatrixView{factors}, VectorView{tau}, VectorView{transformed})) {
            return std::make_tuple(std::move(x), false);
        }

        for (std::size_t row = cols; row-- > 0;) {
            if (factors(row, row) == Scalar{}) {
                return std::make_tuple(std::move(x), false);
            }
            Scalar value = transformed[row];
            for (std::size_t col = row + 1; col < cols; ++col) {
                value -= factors(row, col) * x[col];
            }
            x[row] = value / factors(row, row);
        }
        return std::make_tuple(std::move(x), true);
    }

    /**
     * @brief Solves `A x = b` with Householder QR and moves the right-hand side.
     *
     * @tparam T Floating-point scalar type.
     * @tparam R Compile-time row count; `0` selects run-time dimensions.
     * @tparam C Compile-time column count; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param A Coefficient matrix.
     * @param b Right-hand side; consumed by the call.
     * @return Pair of the solution vector and a success flag.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L> requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr auto Internal_QR_Solve(const Matrix<T, R, C, L>& A, Vector<T, R>&& b) noexcept {
        return Internal_QR_Solve(A, static_cast<const Vector<T, R>&>(b));
    }
}