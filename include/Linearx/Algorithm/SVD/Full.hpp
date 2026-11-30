#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/SVD/Thin.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace linearx {
    /**
     * @brief Computes a full SVD from the thin Jacobi SVD.
     *
     * For an `m x n` matrix and `k = min(m, n)`, the function computes
     * `A = U diag(s) V^T` with `U` of size `m x m`, `s` of length `k`, and `V` of size
     * `n x n`. Extra columns of `U` and `V` are completed to orthonormal bases.
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view; it is not modified.
     * @param U Output full left singular vectors, at least `m x m`.
     * @param singularValues Output singular values, at least `k`.
     * @param V Output full right singular vectors, at least `n x n`.
     * @return `true` on success; `false` for insufficient output dimensions.
     *
     * @pre The output views do not alias the input or each other.
     * @post The input view is unchanged.
     * @note Rank-deficient thin singular vectors are completed with standard-basis directions.
     * @note Complexity is dominated by the thin Jacobi SVD, `O(sweeps * m * n^2)`.
     */
    template <typename T, ViewLayout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr bool Internal_Full_SVD(const MatrixView<T, L> matrix, MatrixView<T, L> U, VectorView<T> singularValues,
                                                   MatrixView<T, L> V) noexcept {
        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t count = rows < cols ? rows : cols;

        if (U.Rows( ) < rows || U.Cols( ) < rows ||
            V.Rows( ) < cols || V.Cols( ) < cols ||
            singularValues.Size( ) < count) {
            return false;
        }
        if (rows == 0 || cols == 0) {
            return true;
        }

        constexpr Layout MatrixLayout = (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        Matrix<T, 0, 0, MatrixLayout> thinU(rows, count);
        Matrix<T, 0, 0, MatrixLayout> thinV(cols, count);
        Vector<T, 0> values = Vector<T, 0>::Zeros(count);

        if (!Internal_Thin_SVD(matrix, MatrixView{thinU}, VectorView{values}, MatrixView{thinV})) {
            return false;
        }

        Matrix<T, 0, 0, MatrixLayout> fullU(rows, rows);
        Matrix<T, 0, 0, MatrixLayout> fullV(cols, cols);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < rows; ++col) {
                fullU(row, col) = T{};
            }
        }
        for (std::size_t row = 0; row < cols; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                fullV(row, col) = T{};
            }
        }

        const T tolerance = std::numeric_limits<T>::epsilon( ) * static_cast<T>(64);

        const auto completeBasis = [&] (auto& full, const auto& thin, const std::size_t dimension) noexcept {
            std::vector<T> column(dimension);
            for (std::size_t output = 0; output < dimension; ++output) {
                bool accepted = false;

                if (output < count) {
                    T norm{};
                    for (std::size_t row = 0; row < dimension; ++row) {
                        column[row] = thin(row, output);
                        norm += column[row] * column[row];
                    }
                    if (std::sqrt(norm) > tolerance) {
                        const T reciprocal = T{1} / std::sqrt(norm);
                        for (std::size_t row = 0; row < dimension; ++row) {
                            full(row, output) = column[row] * reciprocal;
                        }
                        accepted = true;
                    }
                }

                for (std::size_t candidate = 0;
                     !accepted && candidate < dimension; ++candidate) {
                    for (std::size_t row = 0; row < dimension; ++row) {
                        column[row] = (row == candidate) ? T{1} : T{};
                    }

                    for (std::size_t previous = 0; previous < output; ++previous) {
                        T dot{};
                        for (std::size_t row = 0; row < dimension; ++row) {
                            dot += column[row] * full(row, previous);
                        }
                        for (std::size_t row = 0; row < dimension; ++row) {
                            column[row] -= dot * full(row, previous);
                        }
                    }

                    T norm{};
                    for (std::size_t row = 0; row < dimension; ++row) {
                        norm += column[row] * column[row];
                    }
                    if (std::sqrt(norm) > tolerance) {
                        const T reciprocal = T{1} / std::sqrt(norm);
                        for (std::size_t row = 0; row < dimension; ++row) {
                            full(row, output) = column[row] * reciprocal;
                        }
                        accepted = true;
                    }
                }

                if (!accepted) {
                    return false;
                }
            }
            return true;
        };

        if (!completeBasis(fullU, thinU, rows) ||
            !completeBasis(fullV, thinV, cols)) {
            return false;
        }

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < rows; ++col) {
                U(row, col) = fullU(row, col);
            }
        }
        for (std::size_t row = 0; row < cols; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                V(row, col) = fullV(row, col);
            }
        }
        for (std::size_t index = 0; index < count; ++index) {
            singularValues[index] = values[index];
        }
        return true;
    }
}