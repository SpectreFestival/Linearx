#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace linearx {
    /**
     * @brief Computes a thin SVD with one-sided Jacobi rotations.
     *
     * For an `m x n` matrix and `k = min(m, n)`, this routine computes
     *
     * @f[
     *     A = U \operatorname{diag}(s) V^T,
     * @f]
     *
     * with `U` of size `m x k`, `s` of length `k`, and `V` of size `n x k`. Singular values are
     * written in descending order.
     *
     * The right singular vectors are accumulated while the columns of a working copy are
     * orthogonalized. Each nonzero column is then normalized to form the corresponding left
     * singular vector.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view; it is not modified.
     * @param U Output left singular vectors, at least `m x k`.
     * @param singularValues Output singular values, at least `k`.
     * @param V Output right singular vectors, at least `n x k`.
     * @return `true` on success; `false` for insufficient output dimensions.
     *
     * @pre The output views do not alias the input or each other.
     * @post The input view is unchanged.
     * @note The algorithm is a one-sided Jacobi SVD, not an `A^T A` eigenvalue solve.
     * @note For rank-deficient matrices, zero singular values produce zero columns in `U`.
     * @note Complexity is `O(sweeps * m * n^2)` time and `O(m * n + n^2)` storage.
     */
    template <typename T, ViewLayout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_Thin_SVD(const MatrixView<T, L> matrix, MatrixView<T, L> U, VectorView<T> singularValues,
                                                   MatrixView<T, L> V) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t count = rows < cols ? rows : cols;

        if (U.Rows( ) < rows || U.Cols( ) < count ||
            V.Rows( ) < cols || V.Cols( ) < count ||
            singularValues.Size( ) < count) {
            return false;
        }
        if (rows == 0 || cols == 0) {
            return true;
        }

        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        Matrix<T, 0, 0, MatrixLayout> working(rows, cols);
        Matrix<T, 0, 0, MatrixLayout> right(cols, cols);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                working(row, col) = matrix(row, col);
            }
        }
        for (std::size_t row = 0; row < cols; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                right(row, col) = (row == col) ? T{1} : T{};
            }
        }

        const T tolerance =
                std::numeric_limits<T>::epsilon( ) * std::sqrt(static_cast<T>(rows));
        constexpr std::size_t maximumSweeps = 100;

        for (std::size_t sweep = 0; sweep < maximumSweeps; ++sweep) {
            bool rotated = false;

            for (std::size_t first = 0; first + 1 < cols; ++first) {
                for (std::size_t second = first + 1; second < cols; ++second) {
                    T firstNorm{};
                    T secondNorm{};
                    T innerProduct{};
                    for (std::size_t row = 0; row < rows; ++row) {
                        const T a = working(row, first);
                        const T b = working(row, second);
                        firstNorm += a * a;
                        secondNorm += b * b;
                        innerProduct += a * b;
                    }

                    if (firstNorm == T{} || secondNorm == T{}) {
                        continue;
                    }
                    if (std::abs(innerProduct) <=
                        tolerance * std::sqrt(firstNorm * secondNorm)) {
                        continue;
                    }

                    const T zeta = (secondNorm - firstNorm) / (T{2} * innerProduct);
                    const T t = std::copysign(T{1} / (std::abs(zeta) + std::sqrt(T{1} + zeta * zeta)), zeta);
                    const T cosv = T{1} / std::sqrt(T{1} + t * t);
                    const T sinv = cosv * t;

                    for (std::size_t row = 0; row < rows; ++row) {
                        const T a = working(row, first);
                        const T b = working(row, second);
                        working(row, first) = cosv * a - sinv * b;
                        working(row, second) = sinv * a + cosv * b;
                    }
                    for (std::size_t row = 0; row < cols; ++row) {
                        const T a = right(row, first);
                        const T b = right(row, second);
                        right(row, first) = cosv * a - sinv * b;
                        right(row, second) = sinv * a + cosv * b;
                    }
                    rotated = true;
                }
            }

            if (!rotated) {
                break;
            }
        }

        std::vector<T> values(cols, T{});
        for (std::size_t col = 0; col < cols; ++col) {
            T sum{};
            for (std::size_t row = 0; row < rows; ++row) {
                sum += working(row, col) * working(row, col);
            }
            values[col] = std::sqrt(sum);
        }

        std::vector<std::size_t> order(cols);
        for (std::size_t index = 0; index < cols; ++index) {
            order[index] = index;
        }
        std::sort(order.begin( ), order.end( ), [&values] (const std::size_t lv, const std::size_t rv) {
            return values[lv] > values[rv];
        });

        for (std::size_t index = 0; index < count; ++index) {
            const std::size_t source = order[index];
            const T sigma = values[source];
            singularValues[index] = sigma;

            for (std::size_t row = 0; row < rows; ++row) {
                U(row, index) = (sigma == T{}) ? T{} : working(row, source) / sigma;
            }
            for (std::size_t row = 0; row < cols; ++row) {
                V(row, index) = right(row, source);
            }
        }
        return true;
    }
}