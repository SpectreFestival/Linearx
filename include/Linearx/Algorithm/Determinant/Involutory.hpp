#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Determinant/Dense.hpp>

namespace linearx {
    /**
     * @brief Computes the determinant of an involutory matrix.
     *
     * An involutory matrix satisfies `A^2 = I`, so its determinant is `+1` or `-1`. The sign
     * depends on the eigenvalue multiplicities and cannot be derived from the trace alone; this
     * implementation therefore evaluates the determinant with the dense LU kernel.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square involutory matrix view.
     * @return Determinant of `matrix`, normally `+1` or `-1`, or `T{}` for a non-square view.
     *
     * @pre `matrix * matrix == identity`.
     * @post The input view and its element buffer are unchanged.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Involutory_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }
        return Internal_Determinant_Dense_Matrix(matrix);
    }
}