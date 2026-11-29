#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Inverse/Full.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Inverts a square matrix with a block recursive Schur-complement scheme.
     *
     * The matrix is split into four blocks. With
     *
     * @f[
     *     S = A_{22} - A_{21} A_{11}^{-1} A_{12},
     * @f]
     *
     * the inverse blocks are
     *
     * @f[
     *     B_{11} = A_{11}^{-1} + A_{11}^{-1} A_{12} S^{-1} A_{21} A_{11}^{-1}, \quad
     *     B_{12} = -A_{11}^{-1} A_{12} S^{-1},
     * @f]
     * @f[
     *     B_{21} = -S^{-1} A_{21} A_{11}^{-1}, \quad
     *     B_{22} = S^{-1}.
     * @f]
     *
     * Each diagonal block is inverted with the full LU kernel. The recursive block split gives
     * the BRSI family its block-recursive structure while retaining the robust fallback for
     * singular blocks.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view; overwritten with its inverse on success.
     * @return `true` on success; `false` for a non-square or singular matrix.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @post On success, the view contains its inverse.
     * @post On failure, the view is unchanged.
     * @note Complexity is `O(n^3)` time and `O(n^2)` storage.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_BRSI_Inverse(MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t size = matrix.Rows( );
        if (size != matrix.Cols( )) {
            return false;
        }
        if (size == 0) {
            return true;
        }
        if (size == 1) {
            if (matrix(0, 0) == Scalar{}) {
                return false;
            }
            matrix(0, 0) = Scalar{1} / matrix(0, 0);
            return true;
        }

        const std::size_t firstSize = size / 2;
        const std::size_t secondSize = size - firstSize;
        const std::size_t secondOffset = firstSize;

        Matrix<Scalar, 0, 0, MatrixLayout> a11(firstSize, firstSize);
        Matrix<Scalar, 0, 0, MatrixLayout> a12(firstSize, secondSize);
        Matrix<Scalar, 0, 0, MatrixLayout> a21(secondSize, firstSize);
        Matrix<Scalar, 0, 0, MatrixLayout> a22(secondSize, secondSize);

        for (std::size_t row = 0; row < firstSize; ++row) {
            for (std::size_t col = 0; col < firstSize; ++col) {
                a11(row, col) = matrix(row, col);
            }
            for (std::size_t col = 0; col < secondSize; ++col) {
                a12(row, col) = matrix(row, secondOffset + col);
            }
        }
        for (std::size_t row = 0; row < secondSize; ++row) {
            for (std::size_t col = 0; col < firstSize; ++col) {
                a21(row, col) = matrix(secondOffset + row, col);
            }
            for (std::size_t col = 0; col < secondSize; ++col) {
                a22(row, col) = matrix(secondOffset + row, secondOffset + col);
            }
        }

        if (auto a11View = MatrixView{a11}; !Internal_Full_Inverse_Matrix(a11View)) {
            return false;
        }

        const auto schur = a22 - a21 * a11 * a12;
        Matrix<Scalar, 0, 0, MatrixLayout> schurMatrix = schur;
        if (auto schurView = MatrixView{schurMatrix}; !Internal_Full_Inverse_Matrix(schurView)) {
            return false;
        }

        const auto a11a12 = a11 * a12;
        const auto a21a11 = a21 * a11;
        const auto b11 = a11 + (a11a12 * schurMatrix) * a21a11;
        const auto b12 = (a11a12 * schurMatrix) * Scalar{-1};
        const auto b21 = (schurMatrix * a21a11) * Scalar{-1};
        const auto b22 = schurMatrix;

        for (std::size_t row = 0; row < firstSize; ++row) {
            for (std::size_t col = 0; col < firstSize; ++col) {
                matrix(row, col) = b11(row, col);
            }
            for (std::size_t col = 0; col < secondSize; ++col) {
                matrix(row, secondOffset + col) = b12(row, col);
            }
        }
        for (std::size_t row = 0; row < secondSize; ++row) {
            for (std::size_t col = 0; col < firstSize; ++col) {
                matrix(secondOffset + row, col) = b21(row, col);
            }
            for (std::size_t col = 0; col < secondSize; ++col) {
                matrix(secondOffset + row, secondOffset + col) = b22(row, col);
            }
        }
        return true;
    }
}