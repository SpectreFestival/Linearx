#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU.hpp>
#include <Linearx/Algorithm/Solve/Lusolver.hpp>
#include <Linearx/Algorithm/Solve/Qrsolver.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Solves an upper-triangular system in place.
     *
     * @tparam MatrixT Scalar type of the upper-triangular matrix; `const` is allowed.
     * @tparam T Scalar type of the right-hand side.
     * @tparam L Storage layout of the factor.
     * @param U Upper-triangular matrix.
     * @param X Right-hand side on entry; solution on success.
     * @return `true` on success, `false` for a dimension mismatch or zero diagonal.
     *
     * @pre `U.Rows( ) == U.Cols( )`.
     * @pre `X.Size( ) == U.Rows( )`.
     * @post On success, `X` contains the solution.
     */
    template <typename MatrixT, typename T, ViewLayout L>
    requires std::is_same_v<std::remove_const_t<MatrixT>, T>
    [[nodiscard]] bool Internal_Solve_From_Upper_Matrix(
            const MatrixView<MatrixT, L> U,
            VectorView<T> X) noexcept {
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
     * @brief Solves `A x = b` using the default LU solver.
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
        return Internal_LU_Solve(A, b);
    }

    /**
     * @brief Solves `A x = b` using the default LU solver and moves the right-hand side.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Solve(const Matrix<T, R, C, L>& A, Vector<T, R>&& b) {
        return Internal_LU_Solve(A, std::move(b));
    }

    /**
     * @brief Solves `A x = b` using the default LU solver and moves the coefficient matrix.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Solve(Matrix<T, R, C, L>&& A, const Vector<T, R>& b) {
        return Internal_LU_Solve(std::move(A), b);
    }

    /**
     * @brief Solves `A x = b` using the default LU solver and moves both operands.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto Solve(Matrix<T, R, C, L>&& A, Vector<T, R>&& b) {
        return Internal_LU_Solve(std::move(A), std::move(b));
    }
}