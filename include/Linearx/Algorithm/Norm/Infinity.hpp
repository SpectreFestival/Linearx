#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the infinity norm of a vector view.
     *
     * @f[
     *     \lVert x \rVert_\infty = \max_i \lvert x_i \rvert.
     * @f]
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Largest absolute entry. Integral inputs return `long double`; floating-point
     *         inputs return their own scalar type.
     *
     * @post The input view is not modified.
     * @note An empty view returns zero.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Infinity_Norm(const VectorView<T> vector) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        Real result{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            result = std::max(result, std::abs(static_cast<Real>(vector[index])));
        }
        return result;
    }

    /**
     * @brief Alias for the infinity norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Same result as `Internal_Infinity_Norm`.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Maximum_Norm(const VectorView<T> vector) noexcept {
        return Internal_Infinity_Norm(vector);
    }

    /**
     * @brief Alias for the infinity norm using the Chebyshev metric name.
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Same result as `Internal_Infinity_Norm`.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Chebyshev_Norm(const VectorView<T> vector) noexcept {
        return Internal_Infinity_Norm(vector);
    }

    /**
     * @brief Alias for the infinity norm using the `L∞` spelling.
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Same result as `Internal_Infinity_Norm`.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Loo_Norm(const VectorView<T> vector) noexcept {
        return Internal_Infinity_Norm(vector);
    }
}