#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Computes a matrix inverse by a diagonal-splitting Neumann series.
     *
     * Split `A = D + R`, where `D` is the diagonal of `A` and `R` contains the off-diagonal
     * entries. Then
     *
     * @f[
     *     A^{-1} = \left(I + D^{-1}R\right)^{-1} D^{-1}.
     * @f]
     *
     * The implementation accumulates the Neumann expansion
     *
     * @f[
     *     A^{-1} = \sum_{k=0}^{\infty} \left(-D^{-1}R\right)^k D^{-1}
     * @f]
     *
     * and stops when the maximum absolute residual entry of `A X - I` reaches `tolerance`. The
     * iteration converges when the spectral radius of `D^{-1}R` is smaller than one, which is
     * guaranteed for strictly diagonally dominant matrices.
     *
     * @tparam T Floating-point scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view; overwritten with its inverse on success.
     * @param maxIterations Maximum number of series terms.
     * @param tolerance Absolute residual threshold.
     * @return `true` on convergence; `false` for a non-square matrix, a zero diagonal entry,
     *         invalid arguments, or exhausted iterations.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @pre Every diagonal entry must be non-zero.
     * @post On success, `matrix` contains the computed inverse.
     * @post On failure, `matrix` is unchanged.
     * @note Complexity is `O(maxIterations * n^3)` time and `O(n^2)` storage.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr bool Internal_Neumann_Inverse(
            MatrixView<T, L> matrix,
            const std::size_t maxIterations = 64,
            const std::remove_const_t<T> tolerance =
                    std::numeric_limits<std::remove_const_t<T>>::epsilon( )
                    * static_cast<std::remove_const_t<T>>(8)) noexcept {
        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t size = matrix.Rows( );
        if (size != matrix.Cols( ) || size == 0 || tolerance <= Scalar{}) {
            return false;
        }

        Matrix<Scalar, 0, 0, MatrixLayout> input(size, size);
        Matrix<Scalar, 0, 0, MatrixLayout> diagonalInverse(size, size);
        Matrix<Scalar, 0, 0, MatrixLayout> offDiagonal(size, size);

        for (std::size_t row = 0; row < size; ++row) {
            const Scalar diagonal = matrix(row, row);
            if (diagonal == Scalar{}) {
                return false;
            }
            for (std::size_t col = 0; col < size; ++col) {
                input(row, col) = matrix(row, col);
                offDiagonal(row, col) = (row == col) ? Scalar{} : matrix(row, col);
            }
            diagonalInverse(row, row) = Scalar{1} / diagonal;
        }

        const auto splitting = (diagonalInverse * offDiagonal) * Scalar{-1};
        Matrix<Scalar, 0, 0, MatrixLayout> iterate = diagonalInverse;
        Matrix<Scalar, 0, 0, MatrixLayout> term = diagonalInverse;

        for (std::size_t iteration = 0; iteration < maxIterations; ++iteration) {
            const auto residual = input * iterate;
            Scalar error{};
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t col = 0; col < size; ++col) {
                    const Scalar expected = (row == col) ? Scalar{1} : Scalar{};
                    error = std::max(error, std::abs(residual(row, col) - expected));
                }
            }

            if (error <= tolerance) {
                for (std::size_t row = 0; row < size; ++row) {
                    for (std::size_t col = 0; col < size; ++col) {
                        matrix(row, col) = iterate(row, col);
                    }
                }
                return true;
            }

            term = splitting * term;
            iterate = iterate + term;
        }
        return false;
    }
}