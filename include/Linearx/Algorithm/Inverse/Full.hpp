#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU.hpp>
#include <Linearx/Algorithm/Solve.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes the inverse of a full square matrix in place.
     *
     * The input is factored once with partial-pivoting LU. Each column of the identity is then
     * solved against the same factors, and the solutions are assembled in a temporary matrix.
     * The input view is copied only if all solves succeed, so a singular or ill-formed matrix
     * leaves the caller's buffer unchanged.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view; overwritten with its inverse on success.
     * @return `true` on success; `false` for a non-square or singular matrix.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @pre `T` must support division and multiplication with the library's scalar operations.
     * @post On success, every element of `matrix` is replaced by the corresponding inverse entry.
     * @post On failure, the view is unchanged.
     * @note The LU factors and one result matrix are allocated; no separate augmented matrix is
     *       required.
     * @note Complexity is `O(n^3)` time and `O(n^2)` storage for an `n x n` matrix.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_Full_Inverse_Matrix(MatrixView<T, L> matrix) noexcept {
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

        Matrix<Scalar, 0, 0, MatrixLayout> factors(size, size);
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                factors(row, col) = matrix(row, col);
            }
        }

        auto [lu, ipiv] = LU_Decomposition(std::move(factors));

        Matrix<Scalar, 0, 0, MatrixLayout> result(size, size);
        for (std::size_t col = 0; col < size; ++col) {
            Vector<Scalar, 0> rhs = Vector<Scalar, 0>::Zeros(size);
            rhs[col] = Scalar{1};

            auto [solution, success] = Internal_LU_Solve_From_Factors(lu, ipiv, std::move(rhs));
            if (!success) {
                return false;
            }

            for (std::size_t row = 0; row < size; ++row) {
                result(row, col) = solution[row];
            }
        }

        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                matrix(row, col) = result(row, col);
            }
        }
        return true;
    }
}