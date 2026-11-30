#pragma once

#include <Linearx/Core.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the Manhattan (L1) norm of a vector view.
     *
     * @f[
     *     \lVert x \rVert_1 = \sum_i \lvert x_i \rvert.
     * @f]
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Sum of absolute entries. Integral inputs return `long double`; floating-point
     *         inputs return their own scalar type.
     *
     * @post The input view is not modified.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Manhattan_Norm(const VectorView<T> vector) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        Real result{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            result += std::abs(static_cast<Real>(vector[index]));
        }
        return result;
    }

    /**
     * @brief Alias for the Manhattan norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Same result as `Internal_Manhattan_Norm`.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_L1_Norm(const VectorView<T> vector) noexcept {
        return Internal_Manhattan_Norm(vector);
    }

    /**
     * @brief Alias for the Manhattan norm using the taxicab metric name.
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Same result as `Internal_Manhattan_Norm`.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Taxicab_Norm(const VectorView<T> vector) noexcept {
        return Internal_Manhattan_Norm(vector);
    }
}