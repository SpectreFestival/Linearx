#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Cholesky/BunchKaufman.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes an unpivoted LDL^T factorization in place.
     *
     * The lower triangle of `matrix` is overwritten with the unit lower factor `L`; the diagonal
     * stores `D`. Entries above the diagonal are cleared. No row or column permutations are
     * performed.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square symmetric matrix view.
     * @return `true` on success; `false` for a non-square matrix or a zero diagonal pivot.
     *
     * @pre The lower triangle contains the symmetric matrix.
     * @pre Every leading diagonal pivot is non-zero.
     * @post On success, `A = L D L^T` with `L` unit lower.
     * @note On failure, the view may contain partial elimination results.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_LDL_Decomposition(MatrixView<T, L> matrix) noexcept {
        const std::size_t size = matrix.Rows( );
        if (size != matrix.Cols( )) {
            return false;
        }

        for (std::size_t index = 0; index < size; ++index) {
            const T pivot = matrix(index, index);
            if (pivot == T{}) {
                return false;
            }

            for (std::size_t row = index + 1; row < size; ++row) {
                matrix(row, index) /= pivot;
            }

            for (std::size_t col = index + 1; col < size; ++col) {
                const T left = matrix(col, index) * pivot;
                for (std::size_t row = col; row < size; ++row) {
                    matrix(row, col) -= matrix(row, index) * left;
                }
            }
        }

        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = row + 1; col < size; ++col) {
                matrix(row, col) = T{};
            }
        }
        return true;
    }

    /**
     * @brief Computes a pivoted LDL^T factorization and returns its signed pivot sequence.
     *
     * This overload delegates to `Internal_BunchKaufman`. The factors satisfy
     * `P A P^T = L D L^T`; they are in permuted ordering.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L View storage order.
     * @param matrix Square symmetric matrix view.
     * @param ipiv Output signed LAPACK-style pivot sequence.
     * @return `true` on success; otherwise `false`.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_LDL_Decomposition(
            MatrixView<T, L> matrix,
            VectorView<std::ptrdiff_t> ipiv) noexcept {
        return Internal_BunchKaufman(matrix, ipiv);
    }
}