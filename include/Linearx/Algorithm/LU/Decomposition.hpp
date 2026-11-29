/***********************************************************************************
 * @file Decomposition.hpp
 * @brief Base-case panel factorization for packed LU decomposition.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>

namespace linearx {
    /**
     * @brief Factors one column panel of an in-place packed LU decomposition.
     *
     * This is the base case of the recursive factorization below: it performs partial pivoting
     * for the columns `[firstColumn, lastColumn)` and stores the multipliers below the diagonal.
     * Row swaps are applied from `firstColumn` onwards so that the trailing columns stay
     * consistent with the LAPACK-style pivot sequence recorded in `ipiv`.
     *
     * @tparam T    Scalar type of the matrix.
     * @tparam U    Integer type of the pivot index vector.
     * @tparam L    Storage order of the view.
     * @param mat   Matrix whose panel `[firstColumn, lastColumn)` is factorized in place.
     * @param ipiv  LAPACK-style pivot sequence; `ipiv[k]` is the row swapped with `k`.
     * @param first First column of the panel.
     * @param last  One past the last column of the panel.
     */
    template <typename T, typename U, ViewLayout L>
    constexpr void Internal_LU_Decomposition(MatrixView<T, L>& mat, VectorView<U>& ipiv, const std::size_t first, const std::size_t last) noexcept {
        const auto rows = mat.Rows( );
        const auto cols = mat.Cols( );

        for (std::size_t index = first; index < last && index < rows; ++index) {
            auto maxPivotValue = T{};
            auto maxPivotIndex = index;
            for (std::size_t subIndex = index; subIndex < rows; ++subIndex) {
                const auto candidate = mat(subIndex, index);
                const auto magnitude = std::abs(candidate);
                if (magnitude > maxPivotValue) {
                    maxPivotValue = magnitude;
                    maxPivotIndex = subIndex;
                }
            }

            if (maxPivotValue == T{}) {
                continue;
            }

            ipiv[index] = maxPivotIndex;

            if (maxPivotIndex != index) {
                for (std::size_t colIndex = 0; colIndex < cols; ++colIndex) {
                    std::swap(mat(index, colIndex), mat(maxPivotIndex, colIndex));
                }
            }

            const auto pivot = mat(index, index);
            const auto inversePivot = T{1} / pivot;
            if constexpr (L == ViewLayout::RowOrder) {
                for (std::size_t subIndex = index + 1; subIndex < rows; ++subIndex) {
                    const auto scale = mat(subIndex, index) * inversePivot;
                    mat(subIndex, index) = scale;

                    for (std::size_t colIndex = index + 1; colIndex < last; ++colIndex) {
                        mat(subIndex, colIndex) -= scale * mat(index, colIndex);
                    }
                }
            } else {
                for (std::size_t subIndex = index + 1; subIndex < rows; ++subIndex) {
                    mat(subIndex, index) *= inversePivot;
                }

                for (std::size_t colIndex = index + 1; colIndex < last; ++colIndex) {
                    const auto upper = mat(index, colIndex);
                    for (std::size_t subIndex = index + 1; subIndex < rows; ++subIndex) {
                        mat(subIndex, colIndex) -= mat(subIndex, index) * upper;
                    }
                }
            }
        }
    }
}