#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Determinant/Dense.hpp>

#include <cstddef>

namespace linearx {
    /**
     * @brief Computes a 1x1 determinant directly.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix 1x1 matrix view.
     * @return The single entry, or `T{}` when the view is not exactly 1x1.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_1x1_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != 1 || matrix.Cols( ) != 1) {
            return T{};
        }
        return matrix(0, 0);
    }

    /**
     * @brief Computes a 2x2 determinant directly without LU.
     *
     * @f[
     *     \det \begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc.
     * @f]
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix 2x2 matrix view.
     * @return The determinant, or `T{}` when the view is not exactly 2x2.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_2x2_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != 2 || matrix.Cols( ) != 2) {
            return T{};
        }
        return matrix(0, 0) * matrix(1, 1) - matrix(0, 1) * matrix(1, 0);
    }

    /**
     * @brief Computes a 3x3 determinant directly by cofactor expansion.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix 3x3 matrix view.
     * @return The determinant, or `T{}` when the view is not exactly 3x3.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_3x3_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != 3 || matrix.Cols( ) != 3) {
            return T{};
        }
        return matrix(0, 0) * (matrix(1, 1) * matrix(2, 2) - matrix(1, 2) * matrix(2, 1))
             - matrix(0, 1) * (matrix(1, 0) * matrix(2, 2) - matrix(1, 2) * matrix(2, 0))
             + matrix(0, 2) * (matrix(1, 0) * matrix(2, 1) - matrix(1, 1) * matrix(2, 0));
    }

    /**
     * @brief Computes a 4x4 determinant directly by cofactor expansion.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix 4x4 matrix view.
     * @return The determinant, or `T{}` when the view is not exactly 4x4.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_4x4_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != 4 || matrix.Cols( ) != 4) {
            return T{};
        }

        const auto minor3 = [&matrix](const std::size_t r0, const std::size_t r1,
                                      const std::size_t r2, const std::size_t c0,
                                      const std::size_t c1, const std::size_t c2) {
            return matrix(r0, c0) * (matrix(r1, c1) * matrix(r2, c2) - matrix(r1, c2) * matrix(r2, c1))
                 - matrix(r0, c1) * (matrix(r1, c0) * matrix(r2, c2) - matrix(r1, c2) * matrix(r2, c0))
                 + matrix(r0, c2) * (matrix(r1, c0) * matrix(r2, c1) - matrix(r1, c1) * matrix(r2, c0));
        };

        return matrix(0, 0) * minor3(1, 2, 3, 1, 2, 3)
             - matrix(0, 1) * minor3(1, 2, 3, 0, 2, 3)
             + matrix(0, 2) * minor3(1, 2, 3, 0, 1, 3)
             - matrix(0, 3) * minor3(1, 2, 3, 0, 1, 2);
    }

    /**
     * @brief Dispatches direct determinant formulas for orders one through four.
     *
     * Orders larger than four fall back to the dense LU kernel so the function remains a complete
     * determinant entry point. Orders one through four never perform an LU decomposition.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view.
     * @return Determinant of `matrix`, or `T{}` for a non-square view.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Instance_Matrix(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        switch (matrix.Rows( )) {
            case 0: return T{1};
            case 1: return Internal_Determinant_1x1_Matrix(matrix);
            case 2: return Internal_Determinant_2x2_Matrix(matrix);
            case 3: return Internal_Determinant_3x3_Matrix(matrix);
            case 4: return Internal_Determinant_4x4_Matrix(matrix);
            default: return Internal_Determinant_Dense_Matrix(matrix);
        }
    }
}