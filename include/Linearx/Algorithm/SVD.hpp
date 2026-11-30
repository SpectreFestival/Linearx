#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/SVD/Decomposition.hpp>
#include <Linearx/Algorithm/SVD/Full.hpp>
#include <Linearx/Algorithm/SVD/Pseudo.hpp>
#include <Linearx/Algorithm/SVD/Rank.hpp>
#include <Linearx/Algorithm/SVD/Singular.hpp>
#include <Linearx/Algorithm/SVD/Thin.hpp>
#include <Linearx/Algorithm/SVD/Result.hpp>
#include <Linearx/Algorithm/SVD/Tuple.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes a full SVD and returns it in an `SVDResult`.
     *
     * @tparam T Floating-point scalar type.
     * @tparam R Compile-time row count; `0` selects run-time rows.
     * @tparam C Compile-time column count; `0` selects run-time columns.
     * @tparam L Storage layout.
     * @param matrix Input matrix.
     * @return Result containing `U`, `V`, singular values, and a success flag.
     *
     * @note The input matrix is copied; the original is not modified.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr SVDResult<T, R, C, L> SVD_Decomposition(const Matrix<T, R, C, L>& matrix) noexcept {
        using Result = SVDResult<T, R, C, L>;
        using MatrixU = Result::MatrixU;
        using MatrixV = Result::MatrixV;
        using SingularVector = Result::SingularVector;
        constexpr Layout MatrixLayout = L;

        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t count = rows < cols ? rows : cols;

        Matrix<T, 0, 0, MatrixLayout> working(rows, cols);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                working(row, col) = matrix(row, col);
            }
        }

        Matrix<T, 0, 0, MatrixLayout> fullU(rows, rows);
        Matrix<T, 0, 0, MatrixLayout> fullV(cols, cols);
        Vector<T, 0> values = Vector<T, 0>::Zeros(count);

        const bool success = Internal_Full_SVD(MatrixView{working}, MatrixView{fullU}, VectorView{values}, MatrixView{fullV});

        MatrixU resultU;
        if constexpr (R == 0) {
            resultU = MatrixU(rows, rows);
        }
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < rows; ++col) {
                resultU(row, col) = fullU(row, col);
            }
        }

        MatrixV resultV;
        if constexpr (C == 0) {
            resultV = MatrixV(cols, cols);
        }
        for (std::size_t row = 0; row < cols; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                resultV(row, col) = fullV(row, col);
            }
        }

        SingularVector singular;
        if constexpr (R == 0 || C == 0) {
            singular = SingularVector(count);
        }
        for (std::size_t index = 0; index < count; ++index) {
            singular[index] = values[index];
        }

        return Result(std::move(resultU), std::move(resultV), std::move(singular), success);
    }

    /**
     * @brief Computes a full SVD and returns it directly.
     *
     * This is a convenience alias for `SVD_Decomposition`.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr SVDResult<T, R, C, L> SVD(const Matrix<T, R, C, L>& matrix) noexcept {
        return SVD_Decomposition(matrix);
    }
}