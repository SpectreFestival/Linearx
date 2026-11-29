#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the determinant of a diagonal matrix.
     *
     * For a diagonal matrix the determinant is the product of its diagonal entries. The input is
     * not modified.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square diagonal matrix view.
     * @return Product of the diagonal entries, or `T{}` when the view is not square.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Diagnoal_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        using Scalar = std::remove_const_t<T>;
        Scalar result{1};
        for (std::size_t index = 0; index < matrix.Rows( ); ++index) {
            result *= matrix(index, index);
        }
        return static_cast<T>(result);
    }

    /**
     * @brief Computes the determinant of an anti-diagonal matrix.
     *
     * Only entries `matrix(i, n - 1 - i)` contribute. Reversing the rows contributes the sign
     * `(-1)^(n * (n - 1) / 2)`.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square anti-diagonal matrix view.
     * @return Signed product of the anti-diagonal entries, or `T{}` when the view is not square.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Antidiagnoal_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        const std::size_t size = matrix.Rows( );
        using Scalar = std::remove_const_t<T>;
        Scalar result{1};
        for (std::size_t index = 0; index < size; ++index) {
            result *= matrix(index, size - 1 - index);
        }

        if ((size * (size - 1) / 2) % 2 != 0) {
            result = -result;
        }
        return static_cast<T>(result);
    }
}