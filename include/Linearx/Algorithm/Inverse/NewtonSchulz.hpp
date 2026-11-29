#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes a matrix inverse with the Newton-Schulz iteration.
     *
     * The iteration is
     *
     * @f[
     *     X_{k+1} = X_k \left(2I - A X_k\right),
     * @f]
     *
     * starting from the scaled transpose `X_0 = A^T / \lVert A \rVert_F^2`. The scale guarantees
     * that the initial spectral radius is below one for a nonsingular input. No LU factorization
     * or explicit inverse is used.
     *
     * Convergence is tested with the maximum absolute residual entry of `I - A X_k`. The input
     * view is copied and is never modified. The result is written only after convergence; on
     * failure the destination view is left unchanged.
     *
     * @tparam T Floating-point scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view to invert.
     * @param maxIterations Maximum number of Newton-Schulz steps; must be greater than zero.
     * @param tolerance Absolute residual threshold.
     * @return `true` when the residual reaches `tolerance`; otherwise `false`.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @pre `matrix` must be nonsingular and `tolerance` must be positive.
     * @post On success, `matrix` contains the computed inverse.
     * @post On failure, `matrix` is unchanged.
     * @note Complexity is `O(maxIterations * n^3)` time and `O(n^2)` storage.
     */
    template <typename T, ViewLayout L> requires (!std::is_const_v<T>) && std::is_floating_point_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr bool Internal_Newton_Schulz_Inverse(MatrixView<T, L> matrix, const std::size_t maxIterations = 32,
                                                                const std::remove_const_t<T> tolerance =
                                                                        std::numeric_limits<std::remove_const_t<T>>::epsilon( )
                                                                        * static_cast<std::remove_const_t<T>>(8)) noexcept {
        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t size = matrix.Rows( );
        if (size != matrix.Cols( ) || size == 0 || maxIterations == 0 || tolerance <= Scalar{}) {
            return false;
        }

        Matrix<Scalar, 0, 0, MatrixLayout> input(size, size);
        Scalar frobeniusSquared{};
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                input(row, col) = matrix(row, col);
                frobeniusSquared += matrix(row, col) * matrix(row, col);
            }
        }

        if (frobeniusSquared == Scalar{}) {
            return false;
        }

        Matrix<Scalar, 0, 0, MatrixLayout> iterate(size, size);
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                iterate(row, col) = input(col, row) / frobeniusSquared;
            }
        }

        for (std::size_t iteration = 0; iteration < maxIterations; ++iteration) {
            const auto residual = input * iterate;
            Scalar error{};
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t col = 0; col < size; ++col) {
                    const Scalar expected = (row == col) ? Scalar{1} : Scalar{};
                    error = std::max(error, std::abs(residual(row, col) - expected));
                }
            }

            if (error <= tolerance) {
                for (std::size_t row = 0; row < size; ++row) {
                    for (std::size_t col = 0; col < size; ++col) {
                        matrix(row, col) = iterate(row, col);
                    }
                }
                return true;
            }

            Matrix<Scalar, 0, 0, MatrixLayout> correction(size, size);
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t col = 0; col < size; ++col) {
                    correction(row, col) =
                            ((row == col) ? Scalar{2} : Scalar{}) - residual(row, col);
                }
            }
            iterate = iterate * correction;
        }
        return false;
    }
}