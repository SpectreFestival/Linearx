#pragma once

#include <Linearx/Core.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the determinant of a circulant matrix from its first row.
     *
     * For a circulant matrix with first row `c_0, ..., c_{n-1}`, the eigenvalues are
     *
     * @f[
     *     \lambda_k = \sum_{j=0}^{n-1} c_j \omega^{jk},
     *     \qquad \omega = e^{2\pi i/n},
     * @f]
     *
     * and the determinant is their product. The product is real for real input; its real part is
     * returned.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square circulant matrix view.
     * @return Determinant of `matrix`, or `T{}` when the view is not square.
     *
     * @pre `matrix` is circulant and `matrix(0, j)` is its generating first row.
     * @note Uses complex product accumulation internally and is `O(n^2)`.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Circular_Matrix(MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;
        using Real = std::conditional_t<std::is_integral_v<Scalar>, long double, Scalar>;

        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        const std::size_t size = matrix.Rows( );
        if (size == 0) {
            return T{1};
        }

        constexpr Real pi = std::numbers::pi_v<Real>;
        Real determinantReal{1};
        Real determinantImaginary{};

        for (std::size_t k = 0; k < size; ++k) {
            Real eigenvalueReal{};
            Real eigenvalueImaginary{};
            for (std::size_t j = 0; j < size; ++j) {
                const Real angle = 2 * pi * static_cast<Real>(j * k) / static_cast<Real>(size);
                const Real coefficient = static_cast<Real>(matrix(0, j));
                eigenvalueReal += coefficient * std::cos(angle);
                eigenvalueImaginary += coefficient * std::sin(angle);
            }

            const Real nextReal =
                    determinantReal * eigenvalueReal - determinantImaginary * eigenvalueImaginary;
            const Real nextImaginary =
                    determinantReal * eigenvalueImaginary + determinantImaginary * eigenvalueReal;
            determinantReal = nextReal;
            determinantImaginary = nextImaginary;
        }

        return static_cast<T>(determinantReal);
    }
}