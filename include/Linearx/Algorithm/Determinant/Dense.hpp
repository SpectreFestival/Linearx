#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes a determinant with a partial-pivoting LU factorization.
     *
     * This is the general dense kernel. It copies the input into a working matrix, computes its
     * LU factors, multiplies the diagonal pivots, and corrects the sign for the number of row
     * swaps. The caller's view is not modified and may be a const view.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view.
     * @return Determinant of `matrix`, or `T{}` when the view is not square.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @post The input view and its element buffer are unchanged.
     * @note Complexity is `O(n^3)` time and `O(n^2)` storage.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Dense_Matrix(MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        const std::size_t size = matrix.Rows( );
        if (size == 0) {
            return T{1};
        }

        Matrix<Scalar, 0, 0, MatrixLayout> working(size, size);
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                working(row, col) = matrix(row, col);
            }
        }

        auto [factors, ipiv] = LU_Decomposition(std::move(working));
        Scalar result{1};
        for (std::size_t index = 0; index < size; ++index) {
            result *= factors(index, index);
        }

        std::size_t swaps = 0;
        for (std::size_t index = 0; index < size; ++index) {
            if (ipiv[index] != index) {
                ++swaps;
            }
        }
        if ((swaps % 2) != 0) {
            result = -result;
        }
        return static_cast<T>(result);
    }
}