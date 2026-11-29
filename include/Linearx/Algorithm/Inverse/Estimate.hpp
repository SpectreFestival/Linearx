#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Inverse/Full.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Estimates the 1-norm condition number of a square matrix for inversion.
     *
     * The input is copied into a working matrix, inverted with the library's LU-based
     * `Internal_Full_Inverse_Matrix`, and both 1-norms are evaluated on the copy. The input view
     * is never modified.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix whose inverse condition number is estimated.
     * @return A non-negative condition estimate, or infinity when the input is non-square,
     *         empty, or numerically singular.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @pre The input must not contain values that make the norm undefined (`NaN` or infinity).
     * @note The input is copied; the original view and its element buffer are unchanged.
     * @note A working matrix is allocated and the inverse is computed explicitly, so the cost is
     *       `O(n^3)` time and `O(n^2)` storage.
     * @note Integral matrices are promoted to `long double` for the inverse and norm calculation;
     *       floating-point matrices use their own scalar type.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr auto Internal_Estimate_Condition(const MatrixView<T, L>& matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;
        constexpr Layout MatrixLayout = (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        const std::size_t size = matrix.Rows( );
        if (size == 0 || size != matrix.Cols( )) {
            return std::numeric_limits<Real>::infinity( );
        }

        const auto oneNorm = []<typename MatrixType>(const MatrixType& value) noexcept {
            Real result{};
            for (std::size_t col = 0; col < value.Cols( ); ++col) {
                Real sum{};
                for (std::size_t row = 0; row < value.Rows( ); ++row) {
                    sum += std::abs(static_cast<Real>(value(row, col)));
                }
                result = std::max(result, sum);
            }
            return result;
        };

        const Real inputNorm = oneNorm(matrix);

        Matrix<Real, 0, 0, MatrixLayout> working(size, size);
        for (std::size_t row = 0; row < size; ++row) {
            for (std::size_t col = 0; col < size; ++col) {
                working(row, col) = static_cast<Real>(matrix(row, col));
            }
        }

        auto workingView = MatrixView{working};
        if (!Internal_Full_Inverse_Matrix(workingView)) {
            return std::numeric_limits<Real>::infinity( );
        }

        const Real inverseNorm = oneNorm(workingView);
        return inputNorm * inverseNorm;
    }
}