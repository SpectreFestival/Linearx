#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Determinant/Dense.hpp>
#include <Linearx/Algorithm/Determinant/Instance.hpp>

#include <cstddef>

namespace linearx {
    /**
     * @brief Computes the determinant of a square matrix view.
     *
     * Orders one through four use the direct `Instance` formulas; larger orders use the dense
     * partial-pivoting LU kernel. The input view is not modified, so both mutable and const views
     * are accepted.
     *
     * @tparam T        Scalar type; `const` is allowed.
     * @tparam L        View storage order.
     * @param matrix    Square matrix view.
     * @return Determinant of the input matrix, or `T{}` when the view is not square.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note No matrix copy is made at this entry point; the selected kernel owns any working
     *       storage it needs.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant(MatrixView<T, L> matrix) noexcept {
        return Internal_Determinant_Instance_Matrix(matrix);
    }

    /**
     * @brief Computes the determinant of a square matrix.
     *
     * @tparam T        Scalar type.
     * @tparam N        Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L        Storage layout.
     * @param matrix    Square matrix.
     * @return Determinant of `matrix`.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The input is not modified.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr T Determinate(const Matrix<T, N, N, L>& matrix) noexcept {
        return Internal_Determinant(MatrixView{matrix});
    }

    /**
     * @brief Computes the determinant of a square matrix.
     *
     * @tparam T        Scalar type.
     * @tparam N        Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L        Storage layout.
     * @param matrix    Square matrix; its buffer is not consumed by this implementation.
     * @return Determinant of `matrix`.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr T Determinate(Matrix<T, N, N, L>&& matrix) noexcept {
        return Internal_Determinant(MatrixView{matrix});
    }
}