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
     * @brief Computes the singular values of a matrix view.
     *
     * The implementation uses one-sided Jacobi rotations on the columns of a working copy. The
     * columns are orthogonalized until their mutual inner products fall below a tolerance; their
     * Euclidean norms are then the singular values. Values are written in descending order.
     *
     * For an `m x n` matrix only the first `min(m, n)` singular values are meaningful; the output
     * view must provide at least that many entries.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view; it is not modified.
     * @param singularValues Output singular values in descending order.
     * @return `true` on success; `false` when the output view is too short.
     *
     * @post The input view is unchanged.
     * @note The algorithm is a one-sided Jacobi SVD kernel, not an `A^T A` eigenvalue solve.
     * @note Complexity is `O(sweeps * m * n^2)` time and `O(m * n)` storage.
     */
    template <typename T, ViewLayout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_Singular_Value(const MatrixView<T, L> matrix, VectorView<T> singularValues) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t count = rows < cols ? rows : cols;

        if (singularValues.Size( ) < count) {
            return false;
        }
        if (rows == 0 || cols == 0) {
            return true;
        }

        constexpr Layout MatrixLayout = (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        Matrix<T, 0, 0, MatrixLayout> working(rows, cols);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                working(row, col) = matrix(row, col);
            }
        }

        const T tolerance = std::numeric_limits<T>::epsilon( ) * std::sqrt(static_cast<T>(rows));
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
                    const T cosine = T{1} / std::sqrt(T{1} + t * t);
                    const T sine = cosine * t;

                    for (std::size_t row = 0; row < rows; ++row) {
                        const T a = working(row, first);
                        const T b = working(row, second);
                        working(row, first) = cosine * a - sine * b;
                        working(row, second) = sine * a + cosine * b;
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
        std::sort(values.begin( ), values.end( ), std::greater<T>{});

        for (std::size_t index = 0; index < count; ++index) {
            singularValues[index] = values[index];
        }
        return true;
    }
}