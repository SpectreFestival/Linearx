#pragma once

#include <Linearx/Core.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes a Lanczos bidiagonalization with explicit vector storage.
     *
     * For an `m x n` matrix and `k` steps, the routine computes
     *
     * @f[
     *     A Q_k = P_k B_k,
     * @f]
     *
     * where `B_k` is upper bidiagonal, `P_k` stores the left Lanczos vectors, and `Q_k` stores
     * the right Lanczos vectors. The diagonal of `B_k` is written to `diagonal`; the first
     * super-diagonal is written to `superDiagonal`.
     *
     * The starting right vector is a normalized all-ones vector. No reorthogonalization is
     * performed; this is a basic Golub-Kahan-Lanczos pass.
     *
     * @tparam T Floating-point scalar type; `const` is not allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view of size `m x n`.
     * @param diagonal Output diagonal of `B`; size at least `steps`.
     * @param superDiagonal Output super-diagonal of `B`; size at least `steps - 1`.
     * @param leftVectors Output left vectors; at least `m x steps`.
     * @param rightVectors Output right vectors; at least `n x steps`.
     * @param steps Number of Lanczos steps; `1 <= steps <= min(m, n)`.
     * @return `true` on success; `false` for invalid dimensions or a breakdown.
     *
     * @note This routine stores vectors explicitly and is intended for truncated SVD and
     *       iterative analysis, not as an in-place replacement for Householder
     *       bidiagonalization.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_Lanczos_Bidiagonal(const MatrixView<T, L> matrix, VectorView<T> diagonal, VectorView<T> superDiagonal,
                                                             MatrixView<T, L> leftVectors, MatrixView<T, L> rightVectors,
                                                             const std::size_t steps) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );

        if (const std::size_t maxSteps = rows < cols ? rows : cols; steps == 0 || steps > maxSteps ||
            diagonal.Size( ) < steps ||
            superDiagonal.Size( ) + 1 < steps ||
            leftVectors.Rows( ) < rows ||
            leftVectors.Cols( ) < steps ||
            rightVectors.Rows( ) < cols ||
            rightVectors.Cols( ) < steps) {
            return false;
        }

        Vector<T, 0> right = Vector<T, 0>::Zeros(cols);
        Vector<T, 0> left = Vector<T, 0>::Zeros(rows);
        Vector<T, 0> temporary = Vector<T, 0>::Zeros(rows);
        Vector<T, 0> adjointTemporary = Vector<T, 0>::Zeros(cols);
        Vector<T, 0> previousLeft = Vector<T, 0>::Zeros(rows);

        T rightNorm{};
        for (std::size_t col = 0; col < cols; ++col) {
            right[col] = T{1};
            rightNorm += T{1};
        }
        rightNorm = std::sqrt(rightNorm);
        if (rightNorm == T{}) {
            return false;
        }
        for (std::size_t col = 0; col < cols; ++col) {
            right[col] /= rightNorm;
            rightVectors(col, 0) = right[col];
        }

        T previousBeta{};
        for (std::size_t step = 0; step < steps; ++step) {
            for (std::size_t row = 0; row < rows; ++row) {
                T sum{};
                for (std::size_t col = 0; col < cols; ++col) {
                    sum += matrix(row, col) * right[col];
                }
                temporary[row] = sum - previousBeta * previousLeft[row];
            }

            T alpha{};
            for (std::size_t row = 0; row < rows; ++row) {
                alpha += temporary[row] * temporary[row];
            }
            alpha = std::sqrt(alpha);
            if (alpha == T{}) {
                return false;
            }

            for (std::size_t row = 0; row < rows; ++row) {
                left[row] = temporary[row] / alpha;
                leftVectors(row, step) = left[row];
            }
            diagonal[step] = alpha;

            for (std::size_t col = 0; col < cols; ++col) {
                T sum{};
                for (std::size_t row = 0; row < rows; ++row) {
                    sum += matrix(row, col) * left[row];
                }
                adjointTemporary[col] = sum - alpha * right[col];
            }

            T beta{};
            for (std::size_t col = 0; col < cols; ++col) {
                beta += adjointTemporary[col] * adjointTemporary[col];
            }
            beta = std::sqrt(beta);

            if (step + 1 < steps) {
                if (beta == T{}) {
                    return false;
                }
                superDiagonal[step] = beta;
                for (std::size_t col = 0; col < cols; ++col) {
                    right[col] = adjointTemporary[col] / beta;
                    rightVectors(col, step + 1) = right[col];
                }
            }

            previousLeft = left;
            previousBeta = beta;
        }
        return true;
    }
}