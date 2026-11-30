#pragma once

#include <Linearx/Core.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Constructs a Householder reflector from a vector.
     *
     * On entry `vector` contains the vector to eliminate. On return, it contains the reflector
     * direction with `vector[0] == 1`; the trailing entries are the normalized components used by
     * `H = I - tau v v^T`.
     *
     * The returned pair is `{beta, tau}`. The reflector satisfies
     *
     * @f[
     *     H x = \beta e_1,
     *     \qquad H = I - \tau v v^T.
     * @f]
     *
     * A scaled sum of squares is used for the tail norm so large and small entries do not
     * overflow or underflow prematurely.
     *
     * @tparam T Floating-point scalar type; `const` is not allowed.
     * @param vector Vector view of length `n`; overwritten with the reflector direction.
     * @return Pair `{beta, tau}`. For a zero vector, both values are zero and `vector[0]` is one.
     *
     * @pre `vector` is non-empty for a meaningful reflector.
     * @post `vector[0] == 1` and `tau == 0` for a zero vector.
     * @note Complexity is `O(n)` time and `O(1)` additional storage.
     */
    template <typename T>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr std::pair<T, T> Internal_Householder_Reflector(VectorView<T> vector) noexcept {
        const std::size_t size = vector.Size( );
        if (size == 0) {
            return {T{}, T{}};
        }

        const T alpha = vector[0];
        T scale{};
        T sumOfSquares{1};

        for (std::size_t index = 1; index < size; ++index) {
            const T magnitude = std::abs(vector[index]);
            if (magnitude == T{}) {
                continue;
            }
            if (scale < magnitude) {
                const T ratio = scale / magnitude;
                sumOfSquares = T{1} + sumOfSquares * ratio * ratio;
                scale = magnitude;
            } else {
                const T ratio = magnitude / scale;
                sumOfSquares += ratio * ratio;
            }
        }

        const T tailNorm = scale * std::sqrt(sumOfSquares);
        if (tailNorm == T{}) {
            vector[0] = T{1};
            return {alpha, T{}};
        }

        const T beta = -std::copysign(std::hypot(alpha, tailNorm), alpha);
        const T tau = (beta - alpha) / beta;
        const T denominator = alpha - beta;

        vector[0] = T{1};
        for (std::size_t index = 1; index < size; ++index) {
            vector[index] /= denominator;
        }
        return {beta, tau};
    }
}