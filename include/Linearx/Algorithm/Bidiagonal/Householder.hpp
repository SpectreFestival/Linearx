#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/QR/Reflector.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Reduces a matrix to upper-bidiagonal form with Householder reflectors.
     *
     * At each step a left reflector eliminates entries below the active diagonal and a right
     * reflector eliminates entries beyond the active super-diagonal. The input matrix is
     * overwritten with the resulting upper-bidiagonal matrix; reflector coefficients are not
     * retained.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Matrix view; overwritten with an upper-bidiagonal matrix.
     * @return `true` on success.
     *
     * @post Entries outside the diagonal and first super-diagonal are zero.
     * @note Complexity is `O(rows * cols * min(rows, cols))` time and
     *       `O(max(rows, cols))` additional storage.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>) && std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_Householder_Bidiagonal(MatrixView<T, L> matrix) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t steps = std::min(rows, cols);

        for (std::size_t step = 0; step < steps; ++step) {
            if (const std::size_t lSize = rows - step; lSize > 0) {
                Vector<T, 0> reflector = Vector<T, 0>::Zeros(lSize);
                for (std::size_t index = 0; index < lSize; ++index) {
                    reflector[index] = matrix(step + index, step);
                }

                const auto [beta, tau] = Internal_Householder_Reflector(VectorView{reflector});
                matrix(step, step) = beta;
                for (std::size_t index = 1; index < lSize; ++index) {
                    matrix(step + index, step) = T{};
                }

                if (tau != T{}) {
                    for (std::size_t col = step + 1; col < cols; ++col) {
                        T dot = reflector[0] * matrix(step, col);
                        for (std::size_t index = 1; index < lSize; ++index) {
                            dot += reflector[index] * matrix(step + index, col);
                        }
                        matrix(step, col) -= tau * reflector[0] * dot;
                        for (std::size_t index = 1; index < lSize; ++index) {
                            matrix(step + index, col) -= tau * reflector[index] * dot;
                        }
                    }
                }
            }

            if (const std::size_t rSize = cols - step - 1; rSize > 0) {
                Vector<T, 0> reflector = Vector<T, 0>::Zeros(rSize);
                for (std::size_t index = 0; index < rSize; ++index) {
                    reflector[index] = matrix(step, step + 1 + index);
                }

                const auto [beta, tau] =
                        Internal_Householder_Reflector(VectorView{reflector});
                matrix(step, step + 1) = beta;
                for (std::size_t index = 1; index < rSize; ++index) {
                    matrix(step, step + 1 + index) = T{};
                }

                if (tau != T{}) {
                    for (std::size_t row = step + 1; row < rows; ++row) {
                        T dot = reflector[0] * matrix(row, step + 1);
                        for (std::size_t index = 1; index < rSize; ++index) {
                            dot += reflector[index] * matrix(row, step + 1 + index);
                        }
                        matrix(row, step + 1) -= tau * reflector[0] * dot;
                        for (std::size_t index = 1; index < rSize; ++index) {
                            matrix(row, step + 1 + index) -=
                                    tau * reflector[index] * dot;
                        }
                    }
                }
            }
        }

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                if (col + 1 < row || col > row + 1) {
                    matrix(row, col) = T{};
                }
            }
        }
        return true;
    }
}