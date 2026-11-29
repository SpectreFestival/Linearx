#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU.hpp>
#include <Linearx/Algorithm/Solve.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes the inverse of a square matrix view in place.
     *
     * The matrix is factored once with LU, then each column of the identity is solved against the
     * same factors. The result is assembled in a temporary matrix so a singular input leaves the
     * view unchanged.
     *
     * @tparam T Scalar type; must be non-const.
     * @tparam L View storage order.
     * @param matrix Square matrix view; overwritten with its inverse on success.
     * @return `true` on success, `false` for a non-square or singular matrix.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note Allocates the LU factor matrix and one result matrix.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_Inverse(MatrixView<T, L>& matrix) noexcept {
        if (matrix.Rows( ) != matrix.Cols( )) {
            return false;
        }

        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t size = matrix.Rows( );

        Matrix<Scalar, 0, 0, MatrixLayout> factors(size, size);
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                factors(row, col) = static_cast<Scalar>(matrix(row, col));
            }
        }

        auto [lu, ipiv] = LU_Decomposition(std::move(factors));

        Matrix<Scalar, 0, 0, MatrixLayout> result(size, size);
        for (std::size_t col = 0; col < size; ++col) {
            Vector<Scalar, 0> rhs = Vector<Scalar, 0>::Zeros(size);
            rhs[col] = Scalar{1};

            auto [solution, success] =
                    Internal_Solve_From_Factors(lu, ipiv, std::move(rhs));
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

    /**
     * @brief Computes the inverse of a square matrix.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param matrix Square matrix; overwritten with its inverse on success.
     * @return Pair of the matrix and a success flag.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The input matrix is modified because it is consumed by the rvalue overload.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto Inverse(Matrix<T, N, N, L>&& matrix) noexcept {
        if constexpr (N == 0) {
            if (matrix.Rows( ) != matrix.Cols( )) {
                Error("Inverse only supports square matrices");
            }
        }

        auto matrixView = MatrixView{matrix};
        const bool success = Internal_Inverse(matrixView);
        return std::make_tuple(std::forward<Matrix<T, N, N, L>>(matrix), success);
    }

    /**
     * @brief Computes the inverse of a square matrix.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param matrix Square matrix.
     * @return Pair of the inverse matrix and a success flag.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The input is copied; the original matrix is not modified.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto Inverse(const Matrix<T, N, N, L>& matrix) noexcept {
        auto copy = matrix.Clone( );
        return Inverse(std::move(copy));
    }
}