#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the Euclidean (L2) norm of a vector view.
     *
     * @f[
     *     \lVert x \rVert_2 = \sqrt{\sum_i x_i^2}.
     * @f]
     *
     * The implementation scales by the largest magnitude before squaring and accepts non-owning
     * views, so it works on vectors and slices without copies.
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Euclidean norm. Integral inputs return `long double`; floating-point inputs return
     *         their own scalar type.
     *
     * @post The input view is not modified.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Euclidean_Norm(const VectorView<T> vector) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        Real maximum{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            maximum = std::max(maximum, std::abs(static_cast<Real>(vector[index])));
        }

        if (maximum == Real{}) {
            return Real{};
        }

        Real scaledSum{};
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            const Real scaled = static_cast<Real>(vector[index]) / maximum;
            scaledSum += scaled * scaled;
        }
        return maximum * std::sqrt(scaledSum);
    }

    /**
     * @brief Alias for the Euclidean norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @param vector Input vector view.
     * @return Same result as `Internal_Euclidean_Norm`.
     */
    template <typename T>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_L2_Norm(const VectorView<T> vector) noexcept {
        return Internal_Euclidean_Norm(vector);
    }
}