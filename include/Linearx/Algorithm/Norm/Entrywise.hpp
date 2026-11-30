#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the entrywise `L^p` norm of a matrix view.
     *
     * @f[
     *     \lVert A \rVert_{p,\mathrm{entry}} =
     *     \left(\sum_{i,j} \lvert A_{ij} \rvert^p\right)^{1/p}.
     * @f]
     *
     * This is an entrywise norm, not a matrix operator norm. The input is a non-owning view and
     * is scaled by its largest absolute entry before exponentiation.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @tparam P Exponent type; must be arithmetic.
     * @param matrix Input matrix view.
     * @param p Entrywise norm exponent; must be at least one.
     * @return Entrywise norm. Integral inputs return `long double`; floating-point inputs return
     *         their own scalar type.
     *
     * @pre `p >= 1`, or `p` is positive infinity.
     * @post The input view is not modified.
     * @note Invalid exponents return a quiet NaN.
     */
    template <typename T, ViewLayout L, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Entrywise_Norm(const MatrixView<T, L> matrix, const P p) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const Real exponent = static_cast<Real>(p);
        if (std::isnan(exponent) || exponent < Real{1}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        Real maximum{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                maximum = std::max(maximum, std::abs(static_cast<Real>(matrix(row, col))));
            }
        }

        if (maximum == Real{}) {
            return Real{};
        }

        if (std::isinf(exponent)) {
            return maximum;
        }

        if (exponent == Real{1}) {
            Real sum{};
            for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
                for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                    sum += std::abs(static_cast<Real>(matrix(row, col)));
                }
            }
            return sum;
        }

        Real scaledSum{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                const Real scaled = std::abs(static_cast<Real>(matrix(row, col))) / maximum;
                scaledSum += std::pow(scaled, exponent);
            }
        }
        return maximum * std::pow(scaledSum, Real{1} / exponent);
    }

    /**
     * @brief Alias for the entrywise matrix norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @tparam P Exponent type.
     * @param matrix Input matrix view.
     * @param p Entrywise norm exponent; must be at least one.
     * @return Same result as `Internal_Entrywise_Norm`.
     */
    template <typename T, ViewLayout L, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Elementwise_Norm(const MatrixView<T, L> matrix, const P p) noexcept {
        return Internal_Entrywise_Norm(matrix, p);
    }
}