/***********************************************************************************
 * @file Lower.hpp
 * @brief Lower-triangular factor extraction from packed LU storage.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <type_traits>

namespace linearx {
    /**
     * @brief Reconstructs the unit lower-triangular factor from packed LU storage.
     *
     * The strict lower triangle is preserved, the diagonal is set to one, and the strictly upper
     * triangle is cleared.
     *
     * @tparam T     Scalar type.
     * @tparam L     Storage order of the view.
     * @param matrix Packed LU matrix; overwritten with `L` in place.
     *
     * @pre `matrix` stores a packed LU decomposition.
     * @note The operation is performed in place.
     */
    template <typename T, ViewLayout L>
    constexpr void Internal_Lower_Matrix_From_LU(MatrixView<T, L>& matrix) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );

        if constexpr (L == ViewLayout::RowOrder) {
            for (std::size_t rowIndex = 0; rowIndex < rows; ++rowIndex) {
                const std::size_t upperBegin = std::min(rowIndex, cols);
                for (std::size_t colIndex = upperBegin; colIndex < cols; ++colIndex) {
                    matrix(rowIndex, colIndex) = T{0};
                }
                if (rowIndex < cols) {
                    matrix(rowIndex, rowIndex) = T{1};
                }
            }
        } else {
            for (std::size_t colIndex = 0; colIndex < cols; ++colIndex) {
                const std::size_t upperEnd = std::min(colIndex, rows);
                for (std::size_t rowIndex = 0; rowIndex < upperEnd; ++rowIndex) {
                    matrix(rowIndex, colIndex) = T{0};
                }
                if (colIndex < rows) {
                    matrix(colIndex, colIndex) = T{1};
                }
            }
        }
    }

    /**
     * @brief Copies the unit lower-triangular factor from packed LU storage into another view.
     *
     * The strict lower triangle is copied from `input`; the diagonal of `output` is set to one;
     * the strictly upper triangle of `output` is set to zero. The input is never modified.
     *
     * @tparam T     Input scalar type; `const` is allowed.
     * @tparam U     Output scalar type; must match the unqualified input type.
     * @tparam L     Storage order shared by both views.
     * @param input  Packed LU matrix; read only.
     * @param output Destination for `L`.
     *
     * @pre `input` stores a packed LU decomposition.
     * @pre `input` and `output` have the same logical shape.
     * @note The operation performs no allocation.
     * @note Only the common `min(input.Rows( ), output.Rows( ))` by
     *       `min(input.Cols( ), output.Cols( ))` region is written.
     * @note `input` and `output` may refer to the same view.
     */
    template <typename T, typename U, ViewLayout L>
    requires (std::is_same_v<std::remove_const_t<T>, std::remove_const_t<U>>)
    constexpr void Internal_Copy_Lower_Matrix_From_LU(const MatrixView<T, L>& input, MatrixView<U, L>& output) noexcept {
        const std::size_t rows = std::min(input.Rows( ), output.Rows( ));
        const std::size_t cols = std::min(input.Cols( ), output.Cols( ));

        if constexpr (L == ViewLayout::RowOrder) {
            for (std::size_t rowIndex = 0; rowIndex < rows; ++rowIndex) {
                const std::size_t lowerEnd = std::min(rowIndex, cols);
                for (std::size_t colIndex = 0; colIndex < lowerEnd; ++colIndex) {
                    output(rowIndex, colIndex) = input(rowIndex, colIndex);
                }
                if (rowIndex < cols) {
                    output(rowIndex, rowIndex) = U{1};
                    for (std::size_t colIndex = rowIndex + 1; colIndex < cols; ++colIndex) {
                        output(rowIndex, colIndex) = U{};
                    }
                }
            }
        } else {
            for (std::size_t colIndex = 0; colIndex < cols; ++colIndex) {
                const std::size_t upperEnd = std::min(colIndex, rows);
                for (std::size_t rowIndex = 0; rowIndex < upperEnd; ++rowIndex) {
                    output(rowIndex, colIndex) = U{};
                }
                if (colIndex < rows) {
                    output(colIndex, colIndex) = U{1};
                    for (std::size_t rowIndex = colIndex + 1; rowIndex < rows; ++rowIndex) {
                        output(rowIndex, colIndex) = input(rowIndex, colIndex);
                    }
                }
            }
        }
    }
}