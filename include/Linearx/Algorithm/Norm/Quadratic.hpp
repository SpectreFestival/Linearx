#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the quadratic norm induced by a symmetric positive-definite matrix view.
     *
     * For a vector view `x` and matrix view `A`, the elliptic norm is
     *
     * @f[
     *     \lVert x \rVert_A = \sqrt{x^T A x}.
     * @f]
     *
     * Both operands are non-owning views. The vector is scaled by its largest magnitude before
     * forming the quadratic form.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param vector Input vector view.
     * @param matrix Symmetric positive-definite matrix view.
     * @return Elliptic norm. Integral inputs return `long double`; floating-point inputs return
     *         their own scalar type.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( ) == vector.Size( )`.
     * @pre `x^T A x` must be non-negative.
     * @post Neither input view is modified.
     * @note Dimension mismatches or a negative quadratic form return a quiet NaN.
     */
    template <typename T, ViewLayout L>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Quadratic_Norm(const VectorView<T> vector, const MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const std::size_t size = vector.Size( );
        if (matrix.Rows( ) != matrix.Cols( ) || matrix.Rows( ) != size) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        Real maximum{};
        for (std::size_t index = 0; index < size; ++index) {
            maximum = std::max(maximum, std::abs(static_cast<Real>(vector[index])));
        }
        if (maximum == Real{}) {
            return Real{};
        }

        Real quadratic{};
        for (std::size_t row = 0; row < size; ++row) {
            const Real rowValue = static_cast<Real>(vector[row]) / maximum;
            Real rowSum{};
            for (std::size_t col = 0; col < size; ++col) {
                rowSum += static_cast<Real>(matrix(row, col)) *
                          (static_cast<Real>(vector[col]) / maximum);
            }
            quadratic += rowValue * rowSum;
        }

        if (quadratic < Real{}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }
        return maximum * std::sqrt(quadratic);
    }

    /**
     * @brief Alias for the quadratic/elliptic norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param vector Input vector view.
     * @param matrix Symmetric positive-definite matrix view.
     * @return Same result as `Internal_Quadratic_Norm`.
     */
    template <typename T, ViewLayout L>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Elliptic_Norm(const VectorView<T> vector, const MatrixView<T, L> matrix) noexcept {
        return Internal_Quadratic_Norm(vector, matrix);
    }
}