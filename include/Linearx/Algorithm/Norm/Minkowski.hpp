#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the Minkowski `L^p` norm of a vector view.
     *
     * For a real vector `x` and `p >= 1`,
     *
     * @f[
     *     \lVert x \rVert_p = \left(\sum_i \lvert x_i \rvert^p\right)^{1/p}.
     * @f]
     *
     * The implementation scales by the largest magnitude before exponentiation and accepts
     * non-owning views, so it can operate on vectors or vector slices without copying.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam P Exponent type; must be arithmetic.
     * @param vector Input vector view.
     * @param p Minkowski exponent; must be at least one.
     * @return The `L^p` norm. Integral element types return `long double`; floating-point
     *         element types return their own scalar type.
     *
     * @pre `p >= 1`, or `p` is positive infinity.
     * @post The input view is not modified.
     * @note Invalid exponents return a quiet NaN.
     * @note Complexity is `O(n)` time and `O(1)` additional storage.
     */
    template <typename T, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Minkowski_Norm(const VectorView<T> vector, const P p) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const Real exponent = static_cast<Real>(p);
        if (std::isnan(exponent) || exponent < Real{1}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        Real maximum{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            maximum = std::max(maximum, std::abs(static_cast<Real>(vector[index])));
        }

        if (maximum == Real{}) {
            return Real{};
        }

        if (std::isinf(exponent)) {
            return maximum;
        }

        if (exponent == Real{1}) {
            Real sum{};
            for (std::size_t index = 0; index < vector.Size( ); ++index) {
                sum += std::abs(static_cast<Real>(vector[index]));
            }
            return sum;
        }

        Real scaledSum{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            const Real scaled = std::abs(static_cast<Real>(vector[index])) / maximum;
            scaledSum += std::pow(scaled, exponent);
        }
        return maximum * std::pow(scaledSum, Real{1} / exponent);
    }

    /**
     * @brief Alias for the Minkowski `L^p` norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam P Exponent type.
     * @param vector Input vector view.
     * @param p Minkowski exponent; must be at least one.
     * @return Same result as `Internal_Minkowski_Norm`.
     */
    template <typename T, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Lp_Norm(const VectorView<T> vector, const P p) noexcept {
        return Internal_Minkowski_Norm(vector, p);
    }

    /**
     * @brief Alias for the Minkowski `L^p` norm using the Hölder name.
     *
     * A vector Hölder norm is the same `L^p` norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam P Exponent type.
     * @param vector Input vector view.
     * @param p Hölder exponent; must be at least one.
     * @return Same result as `Internal_Minkowski_Norm`.
     */
    template <typename T, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Holder_Norm(
            const VectorView<T> vector,
            const P p) noexcept {
        return Internal_Minkowski_Norm(vector, p);
    }
}