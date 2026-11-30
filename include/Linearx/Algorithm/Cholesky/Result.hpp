#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace linearx {
    /**
     * @brief Result of a symmetric LDL/UTU or Bunch-Kaufman factorization.
     *
     * The packed matrix stores either:
     * - lower LDL factors (`L` below the diagonal, `D` on the diagonal); or
     * - upper UTU factors (`U` above the diagonal, `T` on the diagonal).
     *
     * When `IsPivoted()` is true, the factors belong to `P A P^T`; `L()` and `U()` are therefore
     * factors of the permuted matrix, not factors in the original row ordering.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects a run-time square matrix.
     * @tparam LayoutValue Matrix storage layout.
     */
    template <typename T, std::size_t N, Layout LayoutValue>
    class CholeskyResult {
    public:
        using Scalar        = T;
        using MatrixType    = Matrix<T, N, N, LayoutValue>;
        using IpivType      = Vector<std::ptrdiff_t, N>;

        /** @brief Constructs an empty result. */
        CholeskyResult( ) = default;

        /**
         * @brief Constructs a result from packed factors and pivot information.
         *
         * @param factors Packed LDL or UTU factors.
         * @param ipiv LAPACK-style signed pivot sequence; identity for unpivoted results.
         * @param pivoted Whether `factors` belong to `P A P^T`.
         * @param upper Whether the packed factor is UTU rather than LDL.
         * @param success Whether the factorization succeeded.
         */
        CholeskyResult(MatrixType factors, IpivType ipiv, const bool pivoted, const bool upper, const bool success = true)
            : m_Factors {std::move(factors) }
            , m_Ipiv    {std::move(ipiv)    }
            , m_Pivoted {pivoted            }
            , m_Upper   {upper              }
            , m_Success {success            } {}

        /** @brief Returns the packed factor matrix. */
        [[nodiscard]] MatrixType& Mat( ) noexcept {
            return m_Factors;
        }

        /** @brief Returns the packed factor matrix. */
        [[nodiscard]] const MatrixType& Mat( ) const noexcept {
            return m_Factors;
        }

        /** @brief Returns the signed LAPACK-style pivot sequence. */
        [[nodiscard]] IpivType& Ipiv( ) noexcept {
            return m_Ipiv;
        }

        /** @brief Returns the signed LAPACK-style pivot sequence. */
        [[nodiscard]] const IpivType& Ipiv( ) const noexcept {
            return m_Ipiv;
        }

        /** @brief Returns whether the factors are for `P A P^T`. */
        [[nodiscard]] bool IsPivoted( ) const noexcept {
            return m_Pivoted;
        }

        /** @brief Returns whether the packed factor is UTU rather than LDL. */
        [[nodiscard]] bool IsUpper( ) const noexcept {
            return m_Upper;
        }

        /** @brief Returns whether factorization succeeded. */
        [[nodiscard]] bool Success( ) const noexcept {
            return m_Success;
        }

        /**
         * @brief Builds the lower factor.
         *
         * For an unpivoted LDL result this is the unit lower factor of `A`.
         * For a pivoted result this is the unit lower factor of `P A P^T`.
         * For a UTU result this is the lower factor `L = U^T T` satisfying `A = L U`.
         */
        [[nodiscard]] MatrixType L( ) const noexcept {
            const std::size_t size = m_Factors.Rows( );
            MatrixType lower(size, size);
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t col = 0; col < size; ++col) {
                    lower(row, col) = T{};
                }
            }

            if (m_Upper) {
                for (std::size_t row = 0; row < size; ++row) {
                    for (std::size_t col = 0; col <= row; ++col) {
                        const T unit = (row == col) ? T{1} : m_Factors(col, row);
                        lower(row, col) = unit * m_Factors(col, col);
                    }
                }
                return lower;
            }

            for (std::size_t index = 0; index < size; ++index) {
                lower(index, index) = T{1};
            }

            std::size_t index = 0;
            while (index < size) {
                if (m_Pivoted && m_Ipiv[index] < 0) {
                    for (std::size_t row = index + 2; row < size; ++row) {
                        lower(row, index) = m_Factors(row, index);
                        lower(row, index + 1) = m_Factors(row, index + 1);
                    }
                    index += 2;
                } else {
                    for (std::size_t row = index + 1; row < size; ++row) {
                        lower(row, index) = m_Factors(row, index);
                    }
                    ++index;
                }
            }
            return lower;
        }

        /**
         * @brief Builds the upper factor.
         *
         * For an unlocked LDL result this is `U = D L^T`.
         * For a UTU result this is the unit upper factor `U` of `A = U^T T U`.
         * With 2x2 Bunch-Kaufman pivots, `U` has the corresponding 2x2 diagonal block.
         */
        [[nodiscard]] MatrixType U( ) const noexcept {
            const std::size_t size = m_Factors.Rows( );
            MatrixType upper(size, size);
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t col = 0; col < size; ++col) {
                    upper(row, col) = T{};
                }
            }

            if (m_Upper) {
                for (std::size_t row = 0; row < size; ++row) {
                    upper(row, row) = T{1};
                    for (std::size_t col = row + 1; col < size; ++col) {
                        upper(row, col) = m_Factors(row, col);
                    }
                }
                return upper;
            }

            MatrixType diagonal(size, size);
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t col = 0; col < size; ++col) {
                    diagonal(row, col) = T{};
                }
            }
            std::size_t index = 0;
            while (index < size) {
                if (m_Pivoted && m_Ipiv[index] < 0) {
                    diagonal(index, index) = m_Factors(index, index);
                    diagonal(index + 1, index + 1) = m_Factors(index + 1, index + 1);
                    diagonal(index + 1, index) = m_Factors(index + 1, index);
                    diagonal(index, index + 1) = m_Factors(index + 1, index);
                    index += 2;
                } else {
                    diagonal(index, index) = m_Factors(index, index);
                    ++index;
                }
            }

            const MatrixType lower = L( );
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t col = 0; col < size; ++col) {
                    T sum{};
                    for (std::size_t k = 0; k < size; ++k) {
                        sum += diagonal(row, k) * lower(col, k);
                    }
                    upper(row, col) = sum;
                }
            }
            return upper;
        }

    private:
        MatrixType  m_Factors   {};
        IpivType    m_Ipiv      {};
        bool        m_Pivoted   {};
        bool        m_Upper     {};
        bool        m_Success   {};
    };
}