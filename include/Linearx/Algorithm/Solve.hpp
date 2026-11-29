#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Solves an upper-triangular system in place.
     *
     * @tparam T Scalar type.
     * @tparam L Storage layout of the factor.
     * @param U Upper-triangular matrix.
     * @param X Right-hand side on entry; solution on success.
     * @return `true` on success, `false` for a dimension mismatch or zero diagonal.
     */
    template <typename MatrixT, typename T, ViewLayout L>
    requires std::is_same_v<std::remove_const_t<MatrixT>, T>
    [[nodiscard]] bool Internal_Solve_From_Upper_Matrix(const MatrixView<MatrixT, L> U, VectorView<T> X) noexcept {
        const std::size_t size = U.Rows( );
        if (U.Rows( ) != U.Cols( ) || X.Size( ) != size) {
            return false;
        }

        for (std::size_t index = 0; index < size; ++index) {
            if (U(index, index) == T{}) {
                return false;
            }
        }

        for (std::size_t index = 0; index < size; ++index) {
            const std::size_t row = size - 1 - index;
            X[row] /= U(row, row);
            for (std::size_t subIndex = 0; subIndex < row; ++subIndex) {
                X[subIndex] -= U(subIndex, row) * X[row];
            }
        }
        return true;
    }

    /**
     * @brief Solves a system from packed LU factors and a LAPACK-style pivot sequence.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time dimensions.
     * @tparam C Compile-time column count; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param factors Packed LU factors from `LU_Decomposition`.
     * @param ipiv LAPACK-style pivot sequence; `ipiv[k]` is the row swapped with `k`.
     * @param b Right-hand-side vector; copied or moved into the working vector.
     * @return Pair of the solution vector and a success flag.
     *
     * @pre `factors.Rows( ) == factors.Cols( )`.
     * @pre `ipiv.Size( ) == b.Size( ) == factors.Rows( )`.
     * @note Returns `false` for invalid dimensions or a singular factor.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Internal_Solve_From_Factors(const Matrix<T, R, C, L>& factors, const Vector<std::size_t, R>& ipiv, Vector<T, R> b) {
        Vector<T, R> x = std::move(b);
        const std::size_t size = factors.Rows( );

        if (factors.Rows( ) != factors.Cols( ) ||
            ipiv.Size( ) != size ||
            x.Size( ) != size) {
            return std::make_tuple(std::move(x), false);
        }

        // Apply the LAPACK pivot sequence: P b.
        for (std::size_t step = 0; step < size; ++step) {
            const auto pivot = static_cast<std::size_t>(ipiv[step]);
            if (pivot >= size) {
                return std::make_tuple(std::move(x), false);
            }
            if (pivot != step) {
                std::swap(x[step], x[pivot]);
            }
        }

        // Forward substitution for the unit lower-triangular factor: L y = P b.
        for (std::size_t row = 1; row < size; ++row) {
            for (std::size_t col = 0; col < row; ++col) {
                x[row] -= factors(row, col) * x[col];
            }
        }

        // Back substitution for the upper-triangular factor: U x = y.
        const bool success = Internal_Solve_From_Upper_Matrix(MatrixView{factors}, VectorView{x});
        return std::make_tuple(std::move(x), success);
    }

    /**
     * @brief Solves `A x = b` using one LU decomposition.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time dimensions.
     * @tparam C Compile-time column count; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param A Square coefficient matrix.
     * @param b Right-hand-side vector.
     * @return Pair of the solution vector and a success flag.
     *
     * @pre `A.Rows( ) == A.Cols( )`.
     * @pre `b.Size( ) == A.Rows( )`.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Solve(const Matrix<T, R, C, L>& A, const Vector<T, R>& b) {
        auto [factors, ipiv] = LU_Decomposition(A);
        return Internal_Solve_From_Factors(factors, ipiv, b);
    }

    /**
     * @brief Solves `A x = b` using one LU decomposition and moves the right-hand side.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Solve(const Matrix<T, R, C, L>& A, Vector<T, R>&& b) {
        auto [factors, ipiv] = LU_Decomposition(A);
        return Internal_Solve_From_Factors(factors, ipiv, std::move(b));
    }

    /**
     * @brief Solves `A x = b` using one LU decomposition and moves the coefficient matrix.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Solve(Matrix<T, R, C, L>&& A, const Vector<T, R>& b) {
        auto [factors, ipiv] = LU_Decomposition(std::forward<Matrix<T, R, C, L>>(A));
        return Internal_Solve_From_Factors(factors, ipiv, b);
    }

    /**
     * @brief Solves `A x = b` using one LU decomposition and moves both operands.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Solve(Matrix<T, R, C, L>&& A, Vector<T, R>&& b) {
        auto [factors, ipiv] = LU_Decomposition(std::forward<Matrix<T, R, C, L>>(A));
        return Internal_Solve_From_Factors(factors, ipiv, std::move(b));
    }
}