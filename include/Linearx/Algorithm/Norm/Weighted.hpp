#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the weighted `L^p` norm of vector views.
     *
     * @f[
     *     \lVert x \rVert_{p,w} =
     *     \left(\sum_i w_i \lvert x_i \rvert^p\right)^{1/p}.
     * @f]
     *
     * Both inputs are non-owning views. Weights must be non-negative and have the same length as
     * `vector`. The vector is scaled by its largest magnitude before exponentiation.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam P Exponent type; must be arithmetic.
     * @param vector Input vector view.
     * @param weights Non-negative weight view.
     * @param p Minkowski exponent; must be at least one.
     * @return Weighted norm. Integral inputs return `long double`; floating-point inputs return
     *         their own scalar type.
     *
     * @pre `vector.Size( ) == weights.Size( )`.
     * @pre Every weight is non-negative.
     * @pre `p >= 1`, or `p` is positive infinity.
     * @post Neither input view is modified.
     * @note Invalid sizes, negative weights, or invalid exponents return a quiet NaN.
     */
    template <typename T, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Weighted_Lp_Norm(const VectorView<T> vector, const VectorView<T> weights, const P p) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const Real exponent = static_cast<Real>(p);
        if (vector.Size( ) != weights.Size( ) ||
            std::isnan(exponent) ||
            exponent < Real{1}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        for (std::size_t index = 0; index < weights.Size( ); ++index) {
            if (weights[index] < Scalar{}) {
                return std::numeric_limits<Real>::quiet_NaN( );
            }
        }

        Real maximum{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            maximum = std::max(maximum, std::abs(static_cast<Real>(vector[index])));
        }

        if (maximum == Real{}) {
            return Real{};
        }

        if (std::isinf(exponent)) {
            Real result{};
            for (std::size_t index = 0; index < vector.Size( ); ++index) {
                if (weights[index] > Scalar{}) {
                    result = std::max(result, std::abs(static_cast<Real>(vector[index])));
                }
            }
            return result;
        }

        if (exponent == Real{1}) {
            Real result{};
            for (std::size_t index = 0; index < vector.Size( ); ++index) {
                result += static_cast<Real>(weights[index]) *
                          std::abs(static_cast<Real>(vector[index]));
            }
            return result;
        }

        Real scaledSum{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            const Real scaled = std::abs(static_cast<Real>(vector[index])) / maximum;
            scaledSum += static_cast<Real>(weights[index]) * std::pow(scaled, exponent);
        }
        return maximum * std::pow(scaledSum, Real{1} / exponent);
    }

    /**
     * @brief Computes the weighted entrywise `L^p` norm of matrix views.
     *
     * @f[
     *     \lVert A \rVert_{p,W} =
     *     \left(\sum_{i,j} W_{ij} \lvert A_{ij} \rvert^p\right)^{1/p}.
     * @f]
     *
     * Weights must be non-negative and have the same shape as `matrix`. The input matrix is
     * scaled by its largest magnitude before exponentiation. The cases `p == 1` and
     * `p == infinity` are handled directly.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @tparam P Exponent type; must be arithmetic.
     * @param matrix Input matrix view.
     * @param weights Non-negative weight matrix view.
     * @param p Entrywise exponent; must be at least one.
     * @return Weighted entrywise norm. Integral inputs return `long double`; floating-point
     *         inputs return their own scalar type.
     *
     * @pre `matrix.Rows( ) == weights.Rows( )` and `matrix.Cols( ) == weights.Cols( )`.
     * @pre Every weight is non-negative.
     * @pre `p >= 1`, or `p` is positive infinity.
     * @post Neither input view is modified.
     * @note Shape mismatches, negative weights, or invalid exponents return a quiet NaN.
     */
    template <typename T, ViewLayout L, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Weighted_Lp_Norm(const MatrixView<T, L> matrix, const MatrixView<T, L> weights, const P p) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const Real exponent = static_cast<Real>(p);
        if (matrix.Rows( ) != weights.Rows( ) ||
            matrix.Cols( ) != weights.Cols( ) ||
            std::isnan(exponent) ||
            exponent < Real{1}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        for (std::size_t row = 0; row < weights.Rows( ); ++row) {
            for (std::size_t col = 0; col < weights.Cols( ); ++col) {
                if (weights(row, col) < Scalar{}) {
                    return std::numeric_limits<Real>::quiet_NaN( );
                }
            }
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
            Real result{};
            for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
                for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                    if (weights(row, col) > Scalar{}) {
                        result = std::max(result, std::abs(static_cast<Real>(matrix(row, col))));
                    }
                }
            }
            return result;
        }

        if (exponent == Real{1}) {
            Real result{};
            for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
                for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                    result += static_cast<Real>(weights(row, col)) *
                              std::abs(static_cast<Real>(matrix(row, col)));
                }
            }
            return result;
        }

        Real scaledSum{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                const Real scaled = std::abs(static_cast<Real>(matrix(row, col))) / maximum;
                scaledSum += static_cast<Real>(weights(row, col)) * std::pow(scaled, exponent);
            }
        }
        return maximum * std::pow(scaledSum, Real{1} / exponent);
    }
}