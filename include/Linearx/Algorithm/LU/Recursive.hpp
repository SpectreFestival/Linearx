/***********************************************************************************
 * @file Recursive.hpp
 * @brief Recursive blocked packed LU factorization.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU/Decomposition.hpp>

namespace linearx {
    /**
     * @brief Recursively factors the columns `[firstColumn, lastColumn)` of a packed LU.
     *
     * The column range is split in half: the leading panel is factorized recursively, the
     * trailing columns are updated through one triangular solve (`L11 U12 = A12`) and one
     * rank-one update (`A22 -= L21 U12`) per column, then the trailing panel is factorized
     * recursively. Ranges no wider than the base width are handed to
     * `Internal_LU_Decomposition`. Working column by column keeps the inner loops contiguous
     * in both row-major and column-major storage.
     *
     * @tparam T    Scalar type of the matrix.
     * @tparam U    Integer type of the pivot index vector.
     * @tparam L    Storage order of the view.
     * @param mat   Matrix that is factorized in place.
     * @param ipiv  LAPACK-style pivot sequence; `ipiv[k]` is the row swapped with `k`.
     * @param first First column handled by this call.
     * @param last  One past the last column handled by this call.
     */
    template <typename T, typename U, ViewLayout L>
    constexpr void Internal_LU_Recursive(MatrixView<T, L>& mat, VectorView<U>& ipiv, const std::size_t first, const std::size_t last) noexcept {
        //! Panels up to this width are factorized directly; the value keeps the base case
        //! inside one cache-friendly panel while leaving enough work for the blocked update.

        if (constexpr std::size_t BaseWidth = 32; last - first <= BaseWidth) {
            Internal_LU_Decomposition(mat, ipiv, first, last);
            return;
        }

        const auto rows = mat.Rows( );
        const std::size_t middle = first + (last - first) / 2;
        const std::size_t pivotLimit = std::min(middle, rows);

        Internal_LU_Recursive(mat, ipiv, first, middle);

        if constexpr (L == ViewLayout::RowOrder) {
            for (std::size_t colIndex = middle; colIndex < last; ++colIndex) {
                for (std::size_t rowIndex = first; rowIndex < pivotLimit; ++rowIndex) {
                    auto value = mat(rowIndex, colIndex);
                    for (std::size_t subIndex = first; subIndex < rowIndex; ++subIndex) {
                        value -= mat(rowIndex, subIndex) * mat(subIndex, colIndex);
                    }
                    mat(rowIndex, colIndex) = value;
                }
            }
        } else {
            for (std::size_t pivotIndex = first; pivotIndex < pivotLimit; ++pivotIndex) {
                for (std::size_t colIndex = middle; colIndex < last; ++colIndex) {
                    const auto upper = mat(pivotIndex, colIndex);
                    for (std::size_t rowIndex = pivotIndex + 1; rowIndex < pivotLimit; ++rowIndex) {
                        mat(rowIndex, colIndex) -= mat(rowIndex, pivotIndex) * upper;
                    }
                }
            }
        }

        if constexpr (L == ViewLayout::RowOrder) {
            for (std::size_t rowIndex = middle; rowIndex < rows; ++rowIndex) {
                for (std::size_t subIndex = first; subIndex < pivotLimit; ++subIndex) {
                    const auto lower = mat(rowIndex, subIndex);
                    for (std::size_t colIndex = middle; colIndex < last; ++colIndex) {
                        mat(rowIndex, colIndex) -= lower * mat(subIndex, colIndex);
                    }
                }
            }
        } else {
            for (std::size_t colIndex = middle; colIndex < last; ++colIndex) {
                for (std::size_t subIndex = first; subIndex < pivotLimit; ++subIndex) {
                    const auto upper = mat(subIndex, colIndex);
                    for (std::size_t rowIndex = middle; rowIndex < rows; ++rowIndex) {
                        mat(rowIndex, colIndex) -= mat(rowIndex, subIndex) * upper;
                    }
                }
            }
        }
        Internal_LU_Recursive(mat, ipiv, middle, last);
    }
}