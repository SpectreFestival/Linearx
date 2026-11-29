#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the numerical rank of a matrix view by Gaussian elimination.
     *
     * The view is copied into a working matrix and reduced to row-echelon form with partial
     * pivoting. Integral element types are promoted to `long double` internally so the
     * elimination divisions do not truncate.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Matrix view whose rank is computed.
     * @param tolerance Absolute pivot threshold; pivots with `abs(value) <= tolerance` are
     *        treated as zero.
     * @return Number of independent rows/columns.
     *
     * @note The input view is not modified.
     * @note A working matrix is allocated; its storage follows the view layout.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr std::size_t Internal_Rank(const MatrixView<T, L> matrix, const std::remove_const_t<T> tolerance) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Work = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;
        constexpr Layout MatrixLayout = (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        if (rows == 0 || cols == 0) {
            return 0;
        }

        Matrix<Work, 0, 0, MatrixLayout> working(rows, cols);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                working(row, col) = static_cast<Work>(matrix(row, col));
            }
        }

        const Work threshold = static_cast<Work>(tolerance);
        std::size_t rank = 0;

        for (std::size_t col = 0; col < cols && rank < rows; ++col) {
            std::size_t pivotRow = rank;
            Work pivotMagnitude = std::abs(working(rank, col));

            for (std::size_t row = rank + 1; row < rows; ++row) {
                const Work magnitude = std::abs(working(row, col));
                if (magnitude > pivotMagnitude) {
                    pivotMagnitude = magnitude;
                    pivotRow = row;
                }
            }

            if (pivotMagnitude <= threshold) {
                continue;
            }

            if (pivotRow != rank) {
                for (std::size_t swapCol = 0; swapCol < cols; ++swapCol) {
                    std::swap(working(rank, swapCol), working(pivotRow, swapCol));
                }
            }

            const Work pivot = working(rank, col);
            for (std::size_t row = rank + 1; row < rows; ++row) {
                const Work factor = working(row, col) / pivot;
                working(row, col) = Work{};
                for (std::size_t updateCol = col + 1; updateCol < cols; ++updateCol) {
                    working(row, updateCol) -= factor * working(rank, updateCol);
                }
            }
            ++rank;
        }

        return rank;
    }

    /**
     * @brief Computes the numerical rank of a matrix with an automatic tolerance.
     *
     * @tparam T Scalar type.
     * @tparam R Row count; `0` selects run-time rows.
     * @tparam C Column count; `0` selects run-time columns.
     * @tparam L Storage layout.
     * @param matrix Matrix whose rank is computed.
     * @return Number of independent rows/columns.
     *
     * @note For floating-point types the threshold is
     *       `epsilon * max(rows, cols) * maxAbs`, where `maxAbs` is the largest absolute input
     *       entry.
     * @note Integral matrices use an exact zero threshold.
     * @note The input is copied; the original matrix is not modified.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr std::size_t Rank(const Matrix<T, R, C, L>& matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        if constexpr (std::is_integral_v<Scalar>) {
            return Internal_Rank(MatrixView{matrix}, Scalar{0});
        } else {
            Scalar maxMagnitude{};
            for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
                for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                    maxMagnitude = std::max(maxMagnitude, static_cast<Scalar>(std::abs(matrix(row, col))));
                }
            }
            const auto scale = static_cast<Scalar>(std::max(matrix.Rows( ), matrix.Cols( )));
            const Scalar tolerance =
                    std::numeric_limits<Scalar>::epsilon( ) * scale * maxMagnitude;
            return Internal_Rank(MatrixView{matrix}, tolerance);
        }
    }

    /**
     * @brief Computes the numerical rank with an explicit absolute threshold.
     *
     * @tparam T Scalar type.
     * @tparam R Row count; `0` selects run-time rows.
     * @tparam C Column count; `0` selects run-time columns.
     * @tparam L Storage layout.
     * @param matrix Matrix whose rank is computed.
     * @param tolerance Absolute pivot threshold.
     * @return Number of independent rows/columns.
     *
     * @note Pivots with `abs(value) <= tolerance` are treated as zero.
     * @note The input is copied; the original matrix is not modified.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr std::size_t Rank(const Matrix<T, R, C, L>& matrix, const T tolerance) noexcept {
        return Internal_Rank(MatrixView{matrix}, tolerance);
    }
}