#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the determinant of an upper-triangular matrix.
     *
     * The determinant of a triangular matrix is the product of its diagonal entries. Entries
     * below the diagonal are ignored.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square upper-triangular matrix view.
     * @return Product of the diagonal entries, or `T{}` when the view is not square.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Upper_Matrix(MatrixView<T, L> matrix) noexcept {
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
     * @brief Computes the determinant of a lower-triangular matrix.
     *
     * The determinant of a triangular matrix is the product of its diagonal entries. Entries
     * above the diagonal are ignored.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square lower-triangular matrix view.
     * @return Product of the diagonal entries, or `T{}` when the view is not square.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Lower_Matrix(MatrixView<T, L> matrix) noexcept {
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
}