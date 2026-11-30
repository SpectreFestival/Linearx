#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the maximum absolute column-sum norm of a matrix view.
     *
     * @f[
     *     \|A\|_{1} = \max_j \sum_i \lvert A_{ij} \rvert.
     * @f]
     *
     * This is the matrix norm induced by the vector L1 norm, not the entrywise L1 sum.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view.
     * @return Largest absolute column sum. Integral inputs return `long double`; floating-point
     *         inputs return their own scalar type.
     *
     * @post The input view is not modified.
     * @note An empty matrix returns zero.
     * @note Complexity is `O(rows * cols)` time and `O(1)` additional storage.
     */
    template <typename T, ViewLayout L>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Maximum_Col_Sum_Norm(const MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        Real result{};
        for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
            Real sum{};
            for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
                sum += std::abs(static_cast<Real>(matrix(row, col)));
            }
            result = std::max(result, sum);
        }
        return result;
    }

    /**
     * @brief Alias for the induced L1 matrix norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view.
     * @return Same result as `Internal_Maximum_Col_Sum_Norm`.
     */
    template <typename T, ViewLayout L>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Induced_L1_Norm(const MatrixView<T, L> matrix) noexcept {
        return Internal_Maximum_Col_Sum_Norm(matrix);
    }
}