#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Norm/Entrywise.hpp>
#include <Linearx/Algorithm/Norm/Minkowski.hpp>

#include <cmath>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the dual norm of a vector view.
     *
     * For a primal exponent `p` with conjugate exponent `q`,
     *
     * @f[
     *     \frac{1}{p} + \frac{1}{q} = 1,
     * @f]
     *
     * the dual norm is the `L^q` norm of the vector. Boundary cases are `p = 1 -> q = infinity`
     * and `p = infinity -> q = 1`.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam P Primal exponent type; must be arithmetic.
     * @param vector Input vector view.
     * @param p Primal norm exponent; must be at least one.
     * @return Dual norm. Integral inputs return `long double`; floating-point inputs return their
     *         own scalar type.
     *
     * @pre `p >= 1`, or `p` is positive infinity.
     * @post The input view is not modified.
     * @note Invalid exponents return a quiet NaN.
     */
    template <typename T, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Dual_Norm(const VectorView<T> vector, const P p) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const Real exponent = static_cast<Real>(p);
        if (std::isnan(exponent) || exponent < Real{1}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        if (std::isinf(exponent)) {
            return Internal_Minkowski_Norm(vector, Real{1});
        }
        if (exponent == Real{1}) {
            return Internal_Minkowski_Norm(vector, std::numeric_limits<Real>::infinity( ));
        }

        const Real conjugate = exponent / (exponent - Real{1});
        return Internal_Minkowski_Norm(vector, conjugate);
    }

    /**
     * @brief Computes the entrywise dual norm of a matrix view.
     *
     * For an entrywise primal exponent `p`, the conjugate exponent satisfies
     *
     * @f[
     *     \frac{1}{p} + \frac{1}{q} = 1,
     * @f]
     *
     * and the entrywise dual norm is the entrywise `L^q` norm:
     *
     * @f[
     *     \lVert A \rVert_{p,*} =
     *     \left(\sum_{i,j} \lvert A_{ij} \rvert^q\right)^{1/q}.
     * @f]
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @tparam P Primal exponent type; must be arithmetic.
     * @param matrix Input matrix view.
     * @param p Primal exponent; must be at least one.
     * @return Entrywise dual norm. Integral inputs return `long double`; floating-point inputs
     *         return their own scalar type.
     *
     * @pre `p >= 1`, or `p` is positive infinity.
     * @post The input view is not modified.
     * @note Invalid exponents return a quiet NaN.
     * @note This is the dual of the entrywise norm, not the dual of an induced operator norm.
     */
    template <typename T, ViewLayout L, typename P>
    requires std::is_arithmetic_v<std::remove_const_t<T>> &&
             std::is_arithmetic_v<std::remove_cvref_t<P>>
    [[nodiscard]] constexpr auto Internal_Dual_Norm(const MatrixView<T, L> matrix, const P p) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        const Real exponent = static_cast<Real>(p);
        if (std::isnan(exponent) || exponent < Real{1}) {
            return std::numeric_limits<Real>::quiet_NaN( );
        }

        if (std::isinf(exponent)) {
            return Internal_Entrywise_Norm(matrix, Real{1});
        }
        if (exponent == Real{1}) {
            return Internal_Entrywise_Norm(matrix, std::numeric_limits<Real>::infinity( ));
        }

        const Real conjugate = exponent / (exponent - Real{1});
        return Internal_Entrywise_Norm(matrix, conjugate);
    }
}