#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the entrywise maximum norm of a matrix view.
     *
     * @f[
     *     \lVert A \rVert_{\max,\mathrm{entry}} =
     *     \max_{i,j} \lvert A_{ij} \rvert.
     * @f]
     *
     * This is the entrywise maximum, not the induced matrix infinity norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view.
     * @return Largest absolute entry. Integral inputs return `long double`; floating-point
     *         inputs return their own scalar type.
     *
     * @post The input view is not modified.
     * @note An empty matrix returns zero.
     * @note Complexity is `O(rows * cols)` time and `O(1)` additional storage.
     */
    template <typename T, ViewLayout L>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Entrywise_Maximum_Norm(const MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        Real result{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                result = std::max(result, std::abs(static_cast<Real>(matrix(row, col))));
            }
        }
        return result;
    }
}