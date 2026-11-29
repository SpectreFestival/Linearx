/***********************************************************************************
 * @file Upper.hpp
 * @brief Upper-triangular factor extraction from packed LU storage.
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
     * @brief Reconstructs the upper-triangular factor from packed LU storage.
     *
     * The diagonal and strictly upper triangle are preserved; the strictly lower triangle is
     * cleared.
     *
     * @tparam T     Scalar type.
     * @tparam L     Storage order of the view.
     * @param matrix Packed LU matrix; overwritten with `U` in place.
     *
     * @pre `matrix` stores a packed LU decomposition.
     * @note The operation is performed in place.
     */
    template <typename T, ViewLayout L>
    constexpr void Internal_Upper_Matrix_From_LU(MatrixView<T, L>& matrix) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );

        if constexpr (L == ViewLayout::RowOrder) {
            for (std::size_t rowIndex = 0; rowIndex < rows; ++rowIndex) {
                const std::size_t lowerEnd = std::min(rowIndex, cols);
                for (std::size_t colIndex = 0; colIndex < lowerEnd; ++colIndex) {
                    matrix(rowIndex, colIndex) = T{};
                }
            }
        } else {
            for (std::size_t colIndex = 0; colIndex < cols; ++colIndex) {
                for (std::size_t rowIndex = colIndex + 1; rowIndex < rows; ++rowIndex) {
                    matrix(rowIndex, colIndex) = T{};
                }
            }
        }
    }

    /**
     * @brief Copies the upper-triangular factor from packed LU storage into another view.
     *
     * The diagonal and strictly upper triangle are copied from `input`; the strictly lower
     * triangle of `output` is set to zero. The input is never modified.
     *
     * @tparam T     Input scalar type; `const` is allowed.
     * @tparam U     Output scalar type; must match the unqualified input type.
     * @tparam L     Storage order shared by both views.
     * @param input  Packed LU matrix; read only.
     * @param output Destination for `U`.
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
    constexpr void Internal_Copy_Upper_Matrix_From_LU(const MatrixView<T, L>& input, MatrixView<U, L>& output) noexcept {
        const std::size_t rows = std::min(input.Rows( ), output.Rows( ));
        const std::size_t cols = std::min(input.Cols( ), output.Cols( ));

        if constexpr (L == ViewLayout::RowOrder) {
            for (std::size_t rowIndex = 0; rowIndex < rows; ++rowIndex) {
                const std::size_t upperBegin = std::min(rowIndex, cols);
                for (std::size_t colIndex = 0; colIndex < upperBegin; ++colIndex) {
                    output(rowIndex, colIndex) = U{};
                }
                for (std::size_t colIndex = upperBegin; colIndex < cols; ++colIndex) {
                    output(rowIndex, colIndex) = input(rowIndex, colIndex);
                }
            }
        } else {
            for (std::size_t colIndex = 0; colIndex < cols; ++colIndex) {
                const std::size_t upperEnd = std::min(colIndex + 1, rows);
                for (std::size_t rowIndex = 0; rowIndex < upperEnd; ++rowIndex) {
                    output(rowIndex, colIndex) = input(rowIndex, colIndex);
                }
                for (std::size_t rowIndex = upperEnd; rowIndex < rows; ++rowIndex) {
                    output(rowIndex, colIndex) = U{};
                }
            }
        }
    }
}