#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <cstdint>

namespace linearx {
    /**
     * @brief Applies the inverse of a LAPACK-style signed pivot sequence to a matrix view.
     *
     * Positive `ipiv[k]` encodes a 1x1 pivot: row/column `k` was interchanged with
     * `ipiv[k] - 1`. Negative `ipiv[k]` encodes a 2x2 pivot: rows/columns `k + 1` and
     * `-ipiv[k] - 1` were interchanged.
     *
     * The swaps are replayed in reverse order, so applying this function to a matrix
     * `P A P^T` recovers the original ordering.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Matrix view modified in place.
     * @param ipiv Signed LAPACK-style pivot sequence.
     *
     * @pre `ipiv.Size( ) <= matrix.Rows( )` and `matrix.Rows( ) == matrix.Cols( )`.
     * @post Selected rows and columns are symmetrically permuted.
     * @note This operates on a full matrix; it does not turn a permuted triangular factor into a
     *       triangular factor in the original ordering.
     */
    template <typename T, typename U, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_integral_v<std::remove_const_t<U>>
    constexpr void Internal_Restore_From_Ipiv(MatrixView<T, L> matrix, const VectorView<U> ipiv) noexcept {
        const std::size_t size = matrix.Rows( );
        if (matrix.Rows( ) != matrix.Cols( ) || ipiv.Size( ) > size) {
            return;
        }

        for (std::size_t index = ipiv.Size( ); index-- > 0;) {
            if (ipiv[index] < 0) {
                const std::size_t pivot = static_cast<std::size_t>(-ipiv[index] - 1);
                if (const std::size_t other = index; pivot < size && other < size && pivot != other) {
                    for (std::size_t k = 0; k < size; ++k) {
                        std::swap(matrix(other, k), matrix(pivot, k));
                    }
                    for (std::size_t k = 0; k < size; ++k) {
                        std::swap(matrix(k, other), matrix(k, pivot));
                    }
                }
                --index;
            } else {
                if (const std::size_t pivot = static_cast<std::size_t>(ipiv[index] - 1); pivot < size && pivot != index) {
                    for (std::size_t k = 0; k < size; ++k) {
                        std::swap(matrix(index, k), matrix(pivot, k));
                    }
                    for (std::size_t k = 0; k < size; ++k) {
                        std::swap(matrix(k, index), matrix(k, pivot));
                    }
                }
            }
        }
    }
}