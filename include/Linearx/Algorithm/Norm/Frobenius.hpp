#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the Frobenius norm of a matrix view.
     *
     * @f[
     *     \lVert A \rVert_F = \sqrt{\sum_{i,j} \lvert A_{ij} \rvert^2}.
     * @f]
     *
     * The implementation scales by the largest absolute entry before squaring, avoiding
     * unnecessary overflow and underflow. The input is a non-owning matrix view.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view.
     * @return Frobenius norm. Integral inputs return `long double`; floating-point inputs return
     *         their own scalar type.
     *
     * @post The input view is not modified.
     * @note An empty matrix returns zero.
     * @note Complexity is `O(rows * cols)` time and `O(1)` additional storage.
     */
    template <typename T, ViewLayout L>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Frobenius_Norm(const MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        Real maximum{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                maximum = std::max(maximum, std::abs(static_cast<Real>(matrix(row, col))));
            }
        }

        if (maximum == Real{}) {
            return Real{};
        }

        Real scaledSum{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                const Real scaled = static_cast<Real>(matrix(row, col)) / maximum;
                scaledSum += scaled * scaled;
            }
        }
        return maximum * std::sqrt(scaledSum);
    }
}