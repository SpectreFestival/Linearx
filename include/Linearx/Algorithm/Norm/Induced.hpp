#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes an induced (operator) matrix norm.
     *
     * For the vector norm `||.||_p`, the induced norm is
     *
     * @f[
     *     \|A\|_p = \sup_{x \ne 0} \frac{\|A x\|_p}{\|x\|_p}.
     * @f]
     *
     * The following cases are available:
     *
     * - `p == 1`: maximum absolute column sum;
     * - `p == 2`: largest singular value, estimated with power iteration on `A^T A`;
     * - `p == infinity`: maximum absolute row sum.
     *
     * Other exponents are not implemented and return a quiet NaN. This function is not an alias
     * for the vector infinity norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @tparam P Exponent type; must be arithmetic.
     * @param matrix Input matrix view.
     * @param p Induced exponent.
     * @return Induced norm. Integral inputs return `long double`; floating-point inputs return
     *         their own scalar type.
     *
     * @pre `p` is `1`, `2`, or positive infinity.
     * @post The input view is not modified.
     * @note `p == 2` is iterative, with a tolerance of roughly 64 machine epsilons and up to 512
     *       iterations.
     * @note Complexity is `O(rows * cols)` for `p == 1` and `p == infinity`, and
     *       `O(iterations * rows * cols)` for `p == 2`.
     */
    template <typename T, ViewLayout L, typename P = double>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Induced_Norm(const MatrixView<T, L> matrix, const P p = P{2}) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const Real exponent = static_cast<Real>(p);
        if (std::isnan(exponent) || exponent < Real{1}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        if (rows == 0 || cols == 0) {
            return Real{};
        }

        if (exponent == Real{1}) {
            Real result{};
            for (std::size_t col = 0; col < cols; ++col) {
                Real sum{};
                for (std::size_t row = 0; row < rows; ++row) {
                    sum += std::abs(static_cast<Real>(matrix(row, col)));
                }
                result = std::max(result, sum);
            }
            return result;
        }

        if (std::isinf(exponent)) {
            Real result{};
            for (std::size_t row = 0; row < rows; ++row) {
                Real sum{};
                for (std::size_t col = 0; col < cols; ++col) {
                    sum += std::abs(static_cast<Real>(matrix(row, col)));
                }
                result = std::max(result, sum);
            }
            return result;
        }

        if (exponent != Real{2}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        constexpr std::size_t maxIterations = 512;
        const Real tolerance = std::numeric_limits<Real>::epsilon( ) * static_cast<Real>(64);

        Vector<Real, 0> vector = Vector<Real, 0>::Zeros(cols);
        Vector<Real, 0> product = Vector<Real, 0>::Zeros(rows);
        Vector<Real, 0> adjointProduct = Vector<Real, 0>::Zeros(cols);

        for (std::size_t index = 0; index < cols; ++index) {
            vector[index] = Real{1} + static_cast<Real>(index) / static_cast<Real>(cols + 1);
        }
        Real vectorNorm{};
        for (std::size_t index = 0; index < cols; ++index) {
            vectorNorm += vector[index] * vector[index];
        }
        vectorNorm = std::sqrt(vectorNorm);
        if (vectorNorm == Real{}) {
            return Real{};
        }
        for (std::size_t index = 0; index < cols; ++index) {
            vector[index] /= vectorNorm;
        }

        Real estimate{};
        for (std::size_t iteration = 0; iteration < maxIterations; ++iteration) {
            for (std::size_t row = 0; row < rows; ++row) {
                Real sum{};
                for (std::size_t col = 0; col < cols; ++col) {
                    sum += static_cast<Real>(matrix(row, col)) * vector[col];
                }
                product[row] = sum;
            }

            Real productNorm{};
            for (std::size_t row = 0; row < rows; ++row) {
                productNorm += product[row] * product[row];
            }
            productNorm = std::sqrt(productNorm);
            if (productNorm == Real{}) {
                return Real{};
            }

            for (std::size_t col = 0; col < cols; ++col) {
                Real sum{};
                for (std::size_t row = 0; row < rows; ++row) {
                    sum += static_cast<Real>(matrix(row, col)) * product[row];
                }
                adjointProduct[col] = sum;
            }

            Real adjointNorm{};
            for (std::size_t col = 0; col < cols; ++col) {
                adjointNorm += adjointProduct[col] * adjointProduct[col];
            }
            adjointNorm = std::sqrt(adjointNorm);
            if (adjointNorm == Real{}) {
                return Real{};
            }

            const Real nextEstimate = productNorm;
            if (std::abs(nextEstimate - estimate) <= tolerance * std::max(Real{1}, nextEstimate)) {
                return nextEstimate;
            }
            estimate = nextEstimate;

            for (std::size_t col = 0; col < cols; ++col) {
                vector[col] = adjointProduct[col] / adjointNorm;
            }
        }
        return estimate;
    }

    /**
     * @brief Alias for the induced/operator matrix norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @tparam P Exponent type.
     * @param matrix Input matrix view.
     * @param p Induced exponent.
     * @return Same result as `Internal_Induced_Norm`.
     */
    template <typename T, ViewLayout L, typename P = double>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Operator_Norm(const MatrixView<T, L> matrix, const P p = P{2}) noexcept {
        return Internal_Induced_Norm(matrix, p);
    }
}