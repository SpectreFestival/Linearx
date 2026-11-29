/***********************************************************************************
 * @file Ipiv.hpp
 * @brief LAPACK-style pivot sequence to displacement conversion.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>

namespace linearx {
    /**
     * @brief Converts a LAPACK-style pivot sequence into a displacement in place.
     *
     * @tparam U Index type.
     * @param ipiv In-place pivot sequence; overwritten with the final displacement.
     */
    template <typename U>
    constexpr void Internal_Displacement_From_Ipiv(VectorView<U> ipiv);

    /**
     * @brief Converts a LAPACK-style pivot sequence into a final displacement.
     *
     * The conversion replays the pivot swaps on an identity permutation:
     *
     * @code
     * displacement = identity
     * for k: swap(displacement[k], displacement[ipiv[k]])
     * @endcode
     *
     * @tparam U Index type.
     * @param ipiv LAPACK-style pivot sequence; `ipiv[k]` is the row swapped with `k`.
     * @param displacement Output displacement vector.
     *
     * @pre `ipiv.Size( ) == displacement.Size( )`.
     * @pre Every `ipiv` entry is a valid zero-based index.
     * @note The operation does not allocate.
     */
    template <typename U>
    constexpr void Internal_Displacement_From_Ipiv(const VectorView<U> ipiv, VectorView<std::remove_const_t<U>> displacement) {
        if (ipiv.Size( ) != displacement.Size( )) {
            Error("Ipiv and displacement sizes must match");
        }

        if (ipiv.Size( ) == displacement.Size( ) &&
            ipiv.Data( ) == displacement.Data( )) {
            Internal_Displacement_From_Ipiv(displacement);
            return;
        }

        const std::size_t size = ipiv.Size( );
        for (std::size_t index = 0; index < size; ++index) {
            displacement[index] = static_cast<std::remove_const_t<U>>(index);
        }

        for (std::size_t index = 0; index < size; ++index) {
            const auto pivot = static_cast<std::size_t>(ipiv[index]);
            if (pivot >= size) {
                Error("Ipiv index is out of range");
            }
            std::swap(displacement[index], displacement[pivot]);
        }
    }

    /**
     * @brief Converts a LAPACK-style pivot sequence into a displacement in place.
     *
     * @tparam U Index type.
     * @param ipiv In-place pivot sequence; overwritten with the final displacement.
     *
     * @pre Every `ipiv` entry is a valid zero-based index.
     * @note This overload is allowed to allocate a temporary permutation buffer.
     */
    template <typename U>
    constexpr void Internal_Displacement_From_Ipiv(VectorView<U> ipiv) {
        const std::size_t size = ipiv.Size( );
        std::vector<U> displacement(size);

        for (std::size_t index = 0; index < size; ++index) {
            displacement[index] = static_cast<U>(index);
        }

        for (std::size_t index = 0; index < size; ++index) {
            const auto pivot = static_cast<std::size_t>(ipiv[index]);
            if (pivot >= size) {
                Error("Ipiv index is out of range");
            }
            std::swap(displacement[index], displacement[pivot]);
        }

        for (std::size_t index = 0; index < size; ++index) {
            ipiv[index] = displacement[index];
        }
    }

    /**
     * @brief Builds the forward permutation matrix from a LAPACK-style ipiv sequence.
     *
     * The destination is cleared, then the identity is written and the row interchanges are
     * replayed in ascending order. For a square `n x n` destination this produces the matrix
     * `P` such that `P * A` applies the same row permutation as `ipiv`.
     *
     * @tparam U     Pivot index type.
     * @tparam T     Matrix scalar type.
     * @tparam L     Matrix view storage order.
     * @param ipiv   LAPACK-style pivot sequence; `ipiv[k]` is the row swapped with `k`.
     * @param matrix Destination matrix; typically square with `n == ipiv.Size( )`.
     *
     * @pre Every `ipiv` entry is a valid zero-based row index.
     * @note The matrix is zeroed before the identity and swaps are written.
     * @note If the matrix is larger than `ipiv`, only its leading `ipiv.Size( )` block is
     *       populated; the rest remains zero.
     */
    template <typename U, typename T, ViewLayout L>
    constexpr void Internal_Make_Matrix_From_Ipiv(const VectorView<U> ipiv, MatrixView<T, L> matrix) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t size = std::min(ipiv.Size( ), std::min(rows, cols));

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                matrix(row, col) = T{};
            }
        }

        for (std::size_t index = 0; index < size; ++index) {
            matrix(index, index) = T{1};
        }

        for (std::size_t step = 0; step < size; ++step) {
            const auto pivot = static_cast<std::size_t>(ipiv[step]);
            if (pivot >= size) {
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