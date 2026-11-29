#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Householder/Forward.hpp>
#include <Linearx/Algorithm/Householder/Reflector.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes a compact Householder QR factorization.
     *
     * For an `m x n` matrix the function performs `min(m, n)` Householder steps. On success the
     * input matrix is overwritten with a compact representation:
     *
     * - the upper triangle contains `R`;
     * - each diagonal entry stores the corresponding `beta`;
     * - the strict lower triangle stores the reflector tails with an implicit `v[0] = 1`.
     *
     * `tau` receives the reflector coefficients. The reflector at step `k` acts on rows
     * `k..m-1` and is applied to columns `k+1..n-1`.
     *
     * @tparam T Floating-point scalar type; `const` is not allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Matrix view; overwritten with compact QR factors.
     * @param tau Output vector receiving one reflector coefficient per computed step.
     * @return `true` on success; `false` when `tau` is too short.
     *
     * @pre `matrix.Rows( ) >= 0`, `matrix.Cols( ) >= 0`.
     * @pre `tau.Size( ) >= min(matrix.Rows( ), matrix.Cols( ))`.
     * @post On success the compact factors and coefficients describe `A = Q R`.
     * @post On failure the matrix and `tau` are unchanged.
     * @note Complexity is `O(m * n * min(m, n))` time and `O(min(m, n))` additional storage.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_Householder_QR_Decomposition(
            MatrixView<T, L> matrix,
            VectorView<T> tau) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t steps = std::min(rows, cols);

        if (tau.Size( ) < steps) {
            return false;
        }

        for (std::size_t step = 0; step < steps; ++step) {
            const std::size_t reflectorSize = rows - step;
            Vector<T, 0> reflector = Vector<T, 0>::Zeros(reflectorSize);
            for (std::size_t index = 0; index < reflectorSize; ++index) {
                reflector[index] = matrix(step + index, step);
            }

            auto [beta, coefficient] = Internal_Householder_Reflector(VectorView{reflector});
            matrix(step, step) = beta;
            for (std::size_t index = 1; index < reflectorSize; ++index) {
                matrix(step + index, step) = reflector[index];
            }
            tau[step] = coefficient;

            if (step + 1 < cols) {
                Internal_Householder_Apply_Left(
                        VectorView{reflector}, coefficient, matrix, step, step + 1);
            }
        }
        return true;
    }
}