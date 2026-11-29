#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Inverse/Full.hpp>
#include <Linearx/Algorithm/Inverse/Triangular.hpp>
#include <Linearx/Algorithm/Inverse/Estimate.hpp>

// Condition-number estimation is intentionally kept as an independent Internal API in
// Inverse/Estimate.hpp. Inversion must not call it implicitly.
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Inverts a square matrix view in place.
     *
     * This is the public view-level entry point for full inversion. It delegates to the
     * LU-based `Internal_Full_Inverse_Matrix` kernel and therefore shares its pivoting,
     * singularity handling, and failure guarantees.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view; overwritten with its inverse on success.
     * @return `true` on success; `false` for a non-square or singular matrix.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @post On success, the view contains its inverse.
     * @post On failure, the view is unchanged.
     * @note The view is passed by value because it is a lightweight pointer-and-shape handle; its
     *       referenced element buffer is still modified in place.
     * @note Complexity is `O(n^3)` time and `O(n^2)` storage.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool InplaceInverse(MatrixView<T, L> matrix) noexcept {
        return Internal_Full_Inverse_Matrix(matrix);
    }

    /**
     * @brief Computes the inverse of a square matrix.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param matrix Square matrix; overwritten with its inverse on success.
     * @return Pair of the matrix and a success flag.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The input matrix is modified because it is consumed by the rvalue overload.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto Inverse(Matrix<T, N, N, L>&& matrix) noexcept {
        if constexpr (N == 0) {
            if (matrix.Rows( ) != matrix.Cols( )) {
                Error("Inverse only supports square matrices");
            }
        }

        auto matrixView = MatrixView{matrix};
        const bool success = InplaceInverse(matrixView);
        return std::make_tuple(std::forward<Matrix<T, N, N, L>>(matrix), success);
    }

    /**
     * @brief Computes the inverse of a square matrix.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L Storage layout.
     * @param matrix Square matrix.
     * @return Pair of the inverse matrix and a success flag.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The input is copied; the original matrix is not modified.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto Inverse(const Matrix<T, N, N, L>& matrix) noexcept {
        auto copy = matrix.Clone( );
        return Inverse(std::move(copy));
    }
}