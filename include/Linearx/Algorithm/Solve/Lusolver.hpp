#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU.hpp>

#include <cstddef>
#include <tuple>
#include <utility>

namespace linearx {
    /**
     * @brief Solves a square system from packed LU factors and pivot swaps.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time dimensions.
     * @tparam C Compile-time column count; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param factors Packed LU factors.
     * @param ipiv LAPACK-style pivot sequence.
     * @param b Right-hand side; consumed into the working vector.
     * @return Pair of the solution and a success flag.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Internal_LU_Solve_From_Factors(const Matrix<T, R, C, L>& factors, const Vector<std::size_t, R>& ipiv,
                                                                Vector<T, R> b) noexcept {
        Vector<T, R> x = std::move(b);
        const std::size_t size = factors.Rows( );

        if (factors.Rows( ) != factors.Cols( ) ||
            ipiv.Size( ) != size ||
            x.Size( ) != size) {
            return std::make_tuple(std::move(x), false);
        }

        // Apply P b.
        for (std::size_t step = 0; step < size; ++step) {
            const auto pivot = static_cast<std::size_t>(ipiv[step]);
            if (pivot >= size) {
                return std::make_tuple(std::move(x), false);
            }
            if (pivot != step) {
                std::swap(x[step], x[pivot]);
            }
        }

        // Forward substitution for the unit lower factor.
        for (std::size_t row = 1; row < size; ++row) {
            for (std::size_t col = 0; col < row; ++col) {
                x[row] -= factors(row, col) * x[col];
            }
        }

        // Back substitution for U.
        for (std::size_t row = size; row-- > 0;) {
            if (factors(row, row) == T{}) {
                return std::make_tuple(std::move(x), false);
            }
            for (std::size_t col = row + 1; col < size; ++col) {
                x[row] -= factors(row, col) * x[col];
            }
            x[row] /= factors(row, row);
        }
        return std::make_tuple(std::move(x), true);
    }

    /**
     * @brief Solves `A x = b` with LU partial pivoting.
     *
     * This is the default solver implementation used by the public `Solve` entry points.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time dimensions.
     * @tparam C Compile-time column count; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param A Square coefficient matrix.
     * @param b Right-hand side.
     * @return Pair of the solution vector and a success flag.
     *
     * @pre `A.Rows( ) == A.Cols( )`.
     * @pre `b.Size( ) == A.Rows( )`.
     * @note Returns `false` for incompatible dimensions or a zero pivot.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Internal_LU_Solve(const Matrix<T, R, C, L>& A, const Vector<T, R>& b) noexcept {
        if (A.Rows( ) != A.Cols( )) {
            return std::make_tuple(b, false);
        }
        auto [factors, ipiv] = LU_Decomposition(A);
        return Internal_LU_Solve_From_Factors(factors, ipiv, b);
    }

    /**
     * @brief Solves `A x = b` with LU partial pivoting and moves the right-hand side.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Internal_LU_Solve(const Matrix<T, R, C, L>& A, Vector<T, R>&& b) noexcept {
        if (A.Rows( ) != A.Cols( )) {
            return std::make_tuple(std::move(b), false);
        }
        auto [factors, ipiv] = LU_Decomposition(A);
        return Internal_LU_Solve_From_Factors(factors, ipiv, std::move(b));
    }

    /**
     * @brief Solves `A x = b` with LU partial pivoting and consumes the coefficient matrix.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Internal_LU_Solve(Matrix<T, R, C, L>&& A, const Vector<T, R>& b) noexcept {
        if (A.Rows( ) != A.Cols( )) {
            return std::make_tuple(b, false);
        }
        auto [factors, ipiv] = LU_Decomposition(std::move(A));
        return Internal_LU_Solve_From_Factors(factors, ipiv, b);
    }

    /**
     * @brief Solves `A x = b` with LU partial pivoting and consumes both operands.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Internal_LU_Solve(Matrix<T, R, C, L>&& A, Vector<T, R>&& b) noexcept {
        if (A.Rows( ) != A.Cols( )) {
            return std::make_tuple(std::move(b), false);
        }
        auto [factors, ipiv] = LU_Decomposition(std::move(A));
        return Internal_LU_Solve_From_Factors(factors, ipiv, std::move(b));
    }
}