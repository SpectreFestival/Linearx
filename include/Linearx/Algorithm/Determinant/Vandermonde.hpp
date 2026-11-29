#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Determinant/Dense.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the determinant of a Vandermonde matrix.
     *
     * The standard row-oriented form is
     *
     * @f[
     *     V_{ij} = x_i^j, \qquad 0 \le i,j < n,
     * @f]
     *
     * whose determinant is
     *
     * @f[
     *     \det(V) = \prod_{0 \le i < j < n} (x_j - x_i).
     * @f]
     *
     * The nodes are read from the second column when the first column is all ones. A transposed
     * Vandermonde matrix is also recognized from an all-ones first row, in which case the nodes
     * come from that row. Other layouts fall back to the dense determinant.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square Vandermonde matrix view.
     * @return The Vandermonde determinant, or `T{}` when the view is not square.
     *
     * @pre The first column (row-oriented) or first row (column-oriented) contains ones.
     * @note Complexity is `O(n^2)` time and `O(1)` additional storage for a recognized layout.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Vandermonde_Matrix(MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;

        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        const std::size_t size = matrix.Rows( );
        if (size == 0) {
            return T{1};
        }
        if (size == 1) {
            return T{1};
        }

        bool rowOriented = true;
        for (std::size_t row = 0; row < size; ++row) {
            if (matrix(row, 0) != Scalar{1}) {
                rowOriented = false;
                break;
            }
        }

        bool columnOriented = true;
        for (std::size_t col = 0; col < size; ++col) {
            if (matrix(0, col) != Scalar{1}) {
                columnOriented = false;
                break;
            }
        }

        Scalar result{1};
        if (rowOriented) {
            for (std::size_t i = 0; i < size; ++i) {
                for (std::size_t j = i + 1; j < size; ++j) {
                    result *= matrix(j, 1) - matrix(i, 1);
                }
            }
            return static_cast<T>(result);
        }

        if (columnOriented) {
            for (std::size_t i = 0; i < size; ++i) {
                for (std::size_t j = i + 1; j < size; ++j) {
                    result *= matrix(0, j) - matrix(0, i);
                }
            }
            return static_cast<T>(result);
        }
        return Internal_Determinant_Dense_Matrix(matrix);
    }
}