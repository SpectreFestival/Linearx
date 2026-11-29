#pragma once

#include <Linearx/Core.hpp>

#include <cmath>
#include <complex>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the Frobenius norm of a complex matrix view.
     *
     * @f[
     *     \lVert A \rVert_F = \sqrt{\sum_{i,j} \lvert A_{ij} \rvert^2}.
     * @f]
     *
     * The result is a real scalar. This helper is used by iterative inverse and residual
     * calculations that operate on `std::complex` data.
     *
     * @tparam T Real scalar type of the complex entries.
     * @tparam L View storage order.
     * @param matrix Complex matrix view; it may be const.
     * @return Frobenius norm as a real value.
     *
     * @post The input view is not modified.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Frobenius_STD_Complex_Matrix(MatrixView<std::complex<T>, L> matrix) noexcept {
        T result{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                result += std::norm(matrix(row, col));
            }
        }
        return std::sqrt(result);
    }

    /**
     * @brief Computes the Frobenius norm of a const complex matrix view.
     *
     * @tparam T Real scalar type of the complex entries.
     * @tparam L View storage order.
     * @param matrix Const complex matrix view.
     * @return Frobenius norm as a real value.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Frobenius_STD_Complex_Matrix(MatrixView<const std::complex<T>, L> matrix) noexcept {
        T result{};
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                result += std::norm(matrix(row, col));
            }
        }
        return std::sqrt(result);
    }
}