/***********************************************************************************
 * @file Backward.hpp
 * @brief Backward pivot permutation helpers for LU results.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>

namespace linearx {
    /**
     * @brief Applies the backward pivot displacement to a vector in place.
     *
     * For every `index`, the result is:
     * @code
     * target[displacement[index]] = original[index];
     * @endcode
     *
     * @tparam T Element type; it is also used as the displacement scalar type by this overload.
     * @param displacement Permutation vector.
     * @param target Vector to rearrange in place.
     *
     * @pre `displacement.Size( ) == target.Size( )`.
     * @pre Every displacement entry indexes a valid target position.
     * @note The original target values are preserved in a temporary buffer.
     */
    template <typename T>
    constexpr void Internal_Backward_Rearrange_From_Displacement(const VectorView<T> displacement, VectorView<T> target) {
        if (displacement.Size( ) != target.Size( )) {
            Error("Displacement and target sizes must match");
        }

        std::vector<T> source(target.begin( ), target.end( ));
        for (std::size_t index = 0; index < target.Size( ); ++index) {
            const auto targetIndex = static_cast<std::size_t>(displacement[index]);
            if (targetIndex >= source.size( )) {
                Error("Displacement index is out of range");
            }
            target[targetIndex] = source[index];
        }
    }

    /**
     * @brief Applies the backward LAPACK-style pivot permutation to matrix rows.
     *
     * The swaps are replayed in descending step order, producing `P^{-1} * matrix`.
     * This is the operation needed to recover the original rows from `P * A`.
     *
     * @tparam T Scalar type.
     * @tparam U Pivot index type.
     * @tparam L Storage order of the view.
     * @param matrix Matrix view whose rows are swapped.
     * @param ipiv LAPACK-style pivot sequence; `ipiv[k]` is the row swapped with `k`.
     *
     * @pre `ipiv.Size( ) <= matrix.Rows( )`.
     * @pre Every `ipiv` entry is a valid zero-based row index.
     * @note Only rows are permuted; no elimination is performed.
     */
    template <typename T, typename U, ViewLayout L>
    constexpr void Internal_Backward_Ipiv_To_Matrix(MatrixView<T, L> matrix, const VectorView<U> ipiv) noexcept {
        const std::size_t rows  = matrix.Rows( );
        const std::size_t cols  = matrix.Cols( );
        const std::size_t count = std::min(ipiv.Size( ), rows);

        for (std::size_t step = count; step-- > 0;) {
            const auto pivot = static_cast<std::size_t>(ipiv[step]);
            if (pivot >= rows) {
                return;
            }
            if (pivot != step) {
                for (std::size_t col = 0; col < cols; ++col) {
                    std::swap(matrix(step, col), matrix(pivot, col));
                }
            }
        }
    }
}