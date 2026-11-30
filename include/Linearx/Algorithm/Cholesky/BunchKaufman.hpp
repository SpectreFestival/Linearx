#pragma once

#include <Linearx/Core.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes an unblocked Bunch-Kaufman factorization of a symmetric matrix.
     *
     * The result satisfies
     *
     * @f[
     *     P A P^T = L D L^T,
     * @f]
     *
     * where `P` is represented by the signed LAPACK-style `ipiv`, `L` is unit lower, and `D` is
     * block diagonal with 1x1 and 2x2 blocks. The lower triangle is overwritten with the packed
     * factors. Positive `ipiv[k]` denotes a 1x1 pivot; equal negative entries at `k` and `k+1`
     * denote a 2x2 block.
     *
     * @tparam T Floating-point scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square symmetric matrix view; lower triangle is used.
     * @param ipiv Output signed pivot sequence; must have at least `matrix.Rows( )` entries.
     * @return `true` on success; `false` for a non-square matrix, short pivot vector, or singular
     *         pivot block.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @pre `ipiv.Size( ) >= matrix.Rows( )`.
     * @post On success, the lower triangle contains packed `L` and the `D` blocks.
     * @note Full 1x1 and 2x2 Bunch-Kaufman pivoting is supported.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_BunchKaufman(MatrixView<T, L> matrix, VectorView<std::ptrdiff_t> ipiv) noexcept {
        const std::size_t size = matrix.Rows( );
        if (size != matrix.Cols( ) || ipiv.Size( ) < size) {
            return false;
        }

        constexpr T alpha = static_cast<T>(0.64038820320220756873L);
        std::size_t index = 0;

        while (index < size) {
            T lambda{};
            std::size_t pivotRow = index + 1;
            for (std::size_t row = index + 1; row < size; ++row) {
                const T magnitude = std::abs(matrix(row, index));
                if (magnitude > lambda) {
                    lambda = magnitude;
                    pivotRow = row;
                }
            }

            const T diagonal = std::abs(matrix(index, index));
            bool useTwoByTwo = false;

            if (lambda != T{} && diagonal < alpha * lambda) {
                const T candidate = diagonal * std::abs(matrix(pivotRow, pivotRow));
                if (candidate < alpha * lambda * lambda) {
                    useTwoByTwo = true;
                }
            }

            if (useTwoByTwo) {
                if (pivotRow != index + 1) {
                    for (std::size_t k = 0; k < size; ++k) {
                        std::swap(matrix(index + 1, k), matrix(pivotRow, k));
                    }
                    for (std::size_t k = 0; k < size; ++k) {
                        std::swap(matrix(k, index + 1), matrix(k, pivotRow));
                    }
                }

                const T a = matrix(index, index);
                const T b = matrix(index + 1, index);
                const T c = matrix(index + 1, index + 1);
                const T determinant = a * c - b * b;
                if (determinant == T{}) {
                    return false;
                }

                for (std::size_t row = index + 2; row < size; ++row) {
                    const T x = matrix(row, index);
                    const T y = matrix(row, index + 1);
                    matrix(row, index) = (x * c - y * b) / determinant;
                    matrix(row, index + 1) = (-x * b + y * a) / determinant;
                }

                for (std::size_t row = index + 2; row < size; ++row) {
                    const T l1 = matrix(row, index);
                    const T l2 = matrix(row, index + 1);
                    for (std::size_t col = index + 2; col <= row; ++col) {
                        const T m1 = matrix(col, index);
                        const T m2 = matrix(col, index + 1);
                        const T update = l1 * a * m1
                                       + l1 * b * m2
                                       + l2 * b * m1
                                       + l2 * c * m2;
                        matrix(row, col) -= update;
                    }
                }

                matrix(index, index) = a;
                matrix(index + 1, index) = b;
                matrix(index + 1, index + 1) = c;

                const std::size_t pivot = (pivotRow == index + 1) ? index + 2 : pivotRow + 1;
                ipiv[index] = -static_cast<std::ptrdiff_t>(pivot);
                ipiv[index + 1] = -static_cast<std::ptrdiff_t>(pivot);
                index += 2;
            } else {
                const T pivot = matrix(index, index);
                if (pivot == T{}) {
                    return false;
                }

                for (std::size_t row = index + 1; row < size; ++row) {
                    matrix(row, index) /= pivot;
                }
                for (std::size_t row = index + 1; row < size; ++row) {
                    const T left = matrix(row, index) * pivot;
                    for (std::size_t col = index + 1; col <= row; ++col) {
                        matrix(row, col) -= left * matrix(col, index);
                    }
                }

                ipiv[index] = static_cast<std::ptrdiff_t>(index + 1);
                ++index;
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
     * @brief Computes a Bunch-Kaufman factorization without returning the pivot sequence.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L View storage order.
     * @param matrix Square symmetric matrix view.
     * @return `true` on success; otherwise `false`.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_BunchKaufman(MatrixView<T, L> matrix) noexcept {
        Vector<std::ptrdiff_t, 0> pivots = Vector<std::ptrdiff_t, 0>::Zeros(matrix.Rows( ));
        return Internal_BunchKaufman(matrix, VectorView{pivots});
    }
}