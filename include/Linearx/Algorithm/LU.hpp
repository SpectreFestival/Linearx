/***********************************************************************************
 * @file LU.hpp
 * @brief Core LU decomposition entry points.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU/Decomposition.hpp>
#include <Linearx/Algorithm/LU/Recursive.hpp>
#include <Linearx/Algorithm/LU/Forward.hpp>
#include <Linearx/Algorithm/LU/Backward.hpp>
#include <Linearx/Algorithm/LU/Upper.hpp>
#include <Linearx/Algorithm/LU/Lower.hpp>
#include <Linearx/Algorithm/LU/Ipiv.hpp>
#include <Linearx/Algorithm/LU/Result.hpp>
#include <Linearx/Algorithm/LU/Tuple.hpp>

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <utility>

namespace linearx {
    /**
     * @brief Computes the packed LU decomposition and returns an LUResult.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time rows.
     * @tparam C Compile-time col count; `0` selects run-time cols.
     * @tparam L Storage layout.
     * @param matrix Matrix that is factored in place.
     * @return LUResult containing the packed factors and the pivot sequence.
     *
     * @note The input matrix is consumed.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr LUResult<T, R, C, L> LU_Decomposition(Matrix<T, R, C, L>&& matrix) noexcept {
        auto ipiv = Vector<std::size_t, R>{};
        if constexpr (R == 0) {
            ipiv = Vector<std::size_t, 0>::Zeros(matrix.Rows( ));
        }
        auto matrixView = MatrixView{matrix};
        auto ipivView   = VectorView{ipiv  };

        const std::size_t iterations = std::min(matrix.Rows( ), matrix.Cols( ));
        for (std::size_t index = 0; index < matrix.Rows( ); ++index) {
            ipiv[index] = index;
        }

        Internal_LU_Recursive(matrixView, ipivView, std::size_t{0}, iterations);
        for (std::size_t colIndex = iterations; colIndex < matrix.Cols( ); ++colIndex) {
            for (std::size_t rowIndex = 0; rowIndex < iterations; ++rowIndex) {
                auto value = matrix(rowIndex, colIndex);
                for (std::size_t subIndex = 0; subIndex < rowIndex; ++subIndex) {
                    value -= matrix(rowIndex, subIndex) * matrix(subIndex, colIndex);
                }
                matrix(rowIndex, colIndex) = value;
            }
        }

        LUResult<T, R, C, L> result;
        result.Mat( )  = std::forward<Matrix<T, R, C, L>>(matrix);
        result.Ipiv( ) = std::move(ipiv);
        return result;
    }

    /**
     * @brief Computes the packed LU decomposition of a const matrix.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time rows.
     * @tparam C Compile-time col count; `0` selects run-time cols.
     * @tparam L Storage layout.
     * @param matrix Input matrix; it is not modified.
     * @return LUResult containing the packed factors and the pivot sequence.
     *
     * @note The input is cloned before factorization.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr LUResult<T, R, C, L> LU_Decomposition(const Matrix<T, R, C, L>& matrix) noexcept {
        auto copy = matrix.Clone( );
        return LU_Decomposition(std::move(copy));
    }

    /**
     * @brief Computes `P`, `L`, and `U` for a matrix.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time rows.
     * @tparam C Compile-time col count; `0` selects run-time cols.
     * @tparam L Storage layout.
     * @param matrix Matrix that is factored in place.
     * @return Tuple `(P, L, U)` such that `P * L * U == A`.
     *
     * @note The input matrix is consumed.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto LU(Matrix<T, R, C, L>&& matrix) noexcept {
        auto result = LU_Decomposition(std::move(matrix));
        auto permutation = result.InversePermutation( );
        auto [lower, upper] = result.Split( );
        return std::make_tuple(std::move(permutation), std::move(lower), std::move(upper));
    }

    /**
     * @brief Computes `P`, `L`, and `U` for a const matrix.
     *
     * @tparam T Scalar type.
     * @tparam R Compile-time row count; `0` selects run-time rows.
     * @tparam C Compile-time col count; `0` selects run-time cols.
     * @tparam L Storage layout.
     * @param matrix Input matrix; it is not modified.
     * @return Tuple `(P, L, U)` such that `P * L * U == A`.
     *
     * @note The input is cloned before factorization.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] constexpr auto LU(const Matrix<T, R, C, L>& matrix) noexcept {
        auto copy = matrix.Clone( );
        return LU(std::move(copy));
    }
}