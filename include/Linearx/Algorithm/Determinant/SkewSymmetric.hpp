#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Determinant/Dense.hpp>

namespace linearx {
    /**
     * @brief Computes the determinant of a skew-symmetric matrix.
     *
     * A skew-symmetric matrix of odd order has determinant zero. For even order the determinant
     * equals the square of its Pfaffian; this implementation evaluates the even case with the
     * dense LU kernel so no separate Pfaffian buffer is required.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square skew-symmetric matrix view.
     * @return Determinant of `matrix`, or `T{}` for a non-square view.
     *
     * @pre `matrix.Transpose( ) == -matrix` and the diagonal is zero.
     * @post The input view and its element buffer are unchanged.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_SkewSystemmetric_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }
        if ((matrix.Rows( ) % 2) != 0) {
            return T{};
        }
        return Internal_Determinant_Dense_Matrix(matrix);
    }
}