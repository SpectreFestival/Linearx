#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Applies one Householder reflector to the trailing columns of a matrix.
     *
     * The reflector is represented by `v` with `v[0] == 1` and the coefficient `tau`; the
     * transformation is `H = I - tau v v^T`. Rows starting at `rowOffset` and columns starting at
     * `firstColumn` are updated in place.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param reflector Reflector direction; `reflector[0]` must be one.
     * @param tau Reflector coefficient.
     * @param matrix Matrix view to update.
     * @param rowOffset First row affected by the reflector.
     * @param firstColumn First column updated; earlier columns are untouched.
     *
     * @pre `reflector.Size( ) <= matrix.Rows( ) - rowOffset`.
     * @pre `firstColumn <= matrix.Cols( )`.
     * @post The selected trailing submatrix is left-multiplied by `H`.
     * @note Complexity is `O(reflector.Size( ) * trailingColumns)`.
     */
    template <typename T, ViewLayout L> requires std::is_floating_point_v<T>
    constexpr void Internal_Householder_Apply_Left(const VectorView<T> reflector, const T tau, MatrixView<T, L> matrix, const std::size_t rowOffset,
                                                   const std::size_t firstColumn) noexcept {
        if (reflector.Size( ) == 0 || firstColumn >= matrix.Cols( ) || rowOffset >= matrix.Rows( )) {
            return;
        }
        if (reflector.Size( ) > matrix.Rows( ) - rowOffset) {
            return;
        }

        for (std::size_t col = firstColumn; col < matrix.Cols( ); ++col) {
            T dot = reflector[0] * matrix(rowOffset, col);
            for (std::size_t index = 1; index < reflector.Size( ); ++index) {
                dot += reflector[index] * matrix(rowOffset + index, col);
            }

            matrix(rowOffset, col) -= tau * reflector[0] * dot;
            for (std::size_t index = 1; index < reflector.Size( ); ++index) {
                matrix(rowOffset + index, col) -= tau * reflector[index] * dot;
            }
        }
    }

    /**
     * @brief Applies a sequence of Householder reflectors to a right-hand-side vector.
     *
     * The compact factor storage must contain each reflector direction below its diagonal, with
     * the diagonal containing `beta`; `tau` contains the reflector coefficients. Reflectors are
     * applied in ascending order, producing `Q^T b` for a QR factorization of a matrix with the
     * same row count.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Factor matrix storage order.
     * @param factors Compact Householder QR factors.
     * @param tau Reflector coefficients.
     * @param rhs Right-hand side; overwritten with the transformed vector.
     * @return `true` on success; `false` when the factor and vector dimensions are incompatible.
     *
     * @pre `factors.Rows( ) >= factors.Cols( )` for a tall QR factorization.
     * @pre `rhs.Size( ) >= factors.Rows( )`.
     * @post `rhs` is left-multiplied by `Q^T`.
     * @note Complexity is `O(k * m * n)` for a compact `m x n` factor with `k` reflectors.
     */
    template <typename T, ViewLayout L> requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_Householder_Forward(const MatrixView<T, L> factors, const VectorView<T> tau, VectorView<T> rhs) noexcept {
        const std::size_t rows = factors.Rows( );
        if (rhs.Size( ) < rows) {
            return false;
        }

        const std::size_t reflectorCount =
                std::min(tau.Size( ), std::min(factors.Rows( ), factors.Cols( )));
        for (std::size_t index = 0; index < reflectorCount; ++index) {
            const std::size_t reflectorSize = rows - index;
            T dot = rhs[index];
            for (std::size_t tail = 1; tail < reflectorSize; ++tail) {
                dot += factors(index + tail, index) * rhs[index + tail];
            }

            rhs[index] -= tau[index] * dot;
            for (std::size_t tail = 1; tail < reflectorSize; ++tail) {
                rhs[index + tail] -= tau[index] * factors(index + tail, index) * dot;
            }
        }
        return true;
    }
}