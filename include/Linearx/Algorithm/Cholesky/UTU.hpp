#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Cholesky/BunchKaufman.hpp>
#include <Linearx/Algorithm/Cholesky/LDL.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes an unpivoted UTU^T factorization in place.
     *
     * This is the upper-triangular counterpart of LDL^T. The upper triangle is overwritten with
     * the unit upper factor `U`; the diagonal stores `T`. Entries below the diagonal are cleared.
     * No permutations are performed.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square symmetric matrix view.
     * @return `true` on success; `false` for a non-square matrix or a zero diagonal pivot.
     *
     * @pre The lower triangle contains the symmetric matrix.
     * @post On success, `A = U^T T U` with `U` unit upper.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_UTU_Decomposition(MatrixView<T, L> matrix) noexcept {
        if (!Internal_LDL_Decomposition(matrix)) {
            return false;
        }

        const std::size_t size = matrix.Rows( );
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = row + 1; col < size; ++col) {
                std::swap(matrix(row, col), matrix(col, row));
            }
        }
        return true;
    }

    /**
     * @brief Computes a pivoted UTU^T factorization and returns its signed pivot sequence.
     *
     * This overload delegates to `Internal_BunchKaufman` and transposes the packed lower factors
     * into upper form. The result satisfies `P A P^T = U^T T U` in permuted ordering.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L View storage order.
     * @param matrix Square symmetric matrix view.
     * @param ipiv Output signed LAPACK-style pivot sequence.
     * @return `true` on success; otherwise `false`.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_UTU_Decomposition(
            MatrixView<T, L> matrix,
            VectorView<std::ptrdiff_t> ipiv) noexcept {
        if (!Internal_BunchKaufman(matrix, ipiv)) {
            return false;
        }

        const std::size_t size = matrix.Rows( );
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = row + 1; col < size; ++col) {
                std::swap(matrix(row, col), matrix(col, row));
            }
        }
        return true;
    }
}