/***********************************************************************************
 * @file Result.hpp
 * @brief LU result object exposing packed factors, pivots and split helpers.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU/Forward.hpp>
#include <Linearx/Algorithm/LU/Backward.hpp>
#include <Linearx/Algorithm/LU/Ipiv.hpp>
#include <Linearx/Algorithm/LU/Lower.hpp>
#include <Linearx/Algorithm/LU/Upper.hpp>

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <utility>

namespace linearx {
    /**
     * @brief Owns packed LU factors and their LAPACK-style pivot sequence.
     *
     * For a matrix with `R` rows and `C` columns, let `K = min(R, C)`. The packed matrix stores
     * `L` below the diagonal and `U` on and above the diagonal; `ipiv[k]` is the row swapped
     * with row `k` during elimination.
     *
     * @tparam T Scalar type.
     * @tparam R Row count; `0` selects run-time rows.
     * @tparam C Column count; `0` selects run-time columns.
     * @tparam L Storage layout.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    class LUResult {
    public:
        static constexpr std::size_t K = (R == 0 || C == 0) ? 0 : (R < C ? R : C);

        using Scalar      = T;
        using Index       = std::size_t;
        using MatrixType  = Matrix<T, R, C, L>;
        using LowerMatrix = Matrix<T, R, K, L>;
        using UpperMatrix = Matrix<T, K, C, L>;
        using IpivVector  = Vector<Index, R>;

        /** @brief Constructs an empty packed result with zero-initialized storage. */
        LUResult( ) = default;

        /**
         * @brief Returns the upper-triangular factor without modifying the packed matrix.
         *
         * @return `K × C` upper-triangular matrix.
         */
        [[nodiscard]] UpperMatrix Upper( ) const & noexcept {
            UpperMatrix upperMatrix = MakeUpperStorage( );
            auto input  = MatrixView{m_Result   };
            auto output = MatrixView{upperMatrix};
            Internal_Copy_Upper_Matrix_From_LU(input, output);
            return upperMatrix;
        }

        /**
         * @brief Extracts the upper-triangular factor in place when the result is square.
         *
         * Rectangular results return a copied upper factor because their `R × C` storage does
         * not match the `K × C` upper-factor shape.
         *
         * @return `K × C` upper-triangular matrix.
         */
        [[nodiscard]] UpperMatrix Upper( ) && noexcept {
            if constexpr (R != 0 && C != 0 && R == C) {
                auto view = MatrixView{m_Result};
                Internal_Upper_Matrix_From_LU(view);
                return std::move(m_Result);
            } else if constexpr (R == 0 && C == 0) {
                if (m_Result.Rows( ) == m_Result.Cols( )) {
                    auto view = MatrixView{m_Result};
                    Internal_Upper_Matrix_From_LU(view);
                    return std::move(m_Result);
                }
                return Upper( );
            } else {
                return Upper( );
            }
        }

        /**
         * @brief Returns the unit lower-triangular factor.
         *
         * @return `R × K` unit lower-triangular matrix.
         */
        [[nodiscard]] LowerMatrix Lower( ) const noexcept {
            LowerMatrix lowerMatrix = MakeLowerStorage( );
            auto input  = MatrixView{m_Result   };
            auto output = MatrixView{lowerMatrix};
            Internal_Copy_Lower_Matrix_From_LU(input, output);
            return lowerMatrix;
        }

        /**
         * @brief Builds the forward permutation matrix represented by `ipiv`.
         *
         * @return `R × R` permutation matrix `P` such that `P * A` applies the same row
         *         permutation as the factorization.
         */
        [[nodiscard]] Matrix<T, R, R, L> Permutation( ) const noexcept {
            Matrix<T, R, R, L> permutation{};
            if constexpr (R == 0) {
                permutation.Resize(m_Ipiv.Size( ), m_Ipiv.Size( ));
            }
            auto output   = MatrixView{permutation};
            auto ipivView = VectorView{m_Ipiv     };
            Internal_Make_Matrix_From_Ipiv(ipivView, output);
            return permutation;
        }

        /**
         * @brief Builds the inverse permutation matrix represented by `ipiv`.
         *
         * This is the matrix `P^{-1}` such that `P^{-1} * L * U == A` for the packed factors
         * produced by LU decomposition.
         *
         * @return `R × R` inverse permutation matrix.
         */
        [[nodiscard]] Matrix<T, R, R, L> InversePermutation( ) const noexcept {
            auto permutation = Permutation( );
            Matrix<T, R, R, L> inverse{};
            if constexpr (R == 0) {
                inverse.Resize(permutation.Rows( ), permutation.Cols( ));
            }
            for (std::size_t row = 0; row < permutation.Rows( ); ++row) {
                for (std::size_t col = 0; col < permutation.Cols( ); ++col) {
                    inverse(row, col) = permutation(col, row);
                }
            }
            return inverse;
        }

        /**
         * @brief Applies the forward pivot permutation to a matrix.
         *
         * @tparam VL Matrix view storage order.
         * @param matrix Matrix whose rows are permuted in place.
         */
        template <ViewLayout VL>
        void Permutate(MatrixView<T, VL>& matrix) const noexcept {
            Forward(matrix);
        }

        /**
         * @brief Applies the forward pivot permutation to a matrix.
         *
         * @tparam VL View storage order.
         * @param matrix Matrix whose rows are swapped in place.
         */
        template <ViewLayout VL>
        void Forward(MatrixView<T, VL>& matrix) const noexcept {
            Internal_Forward_Ipiv_To_Matrix(matrix, VectorView{m_Ipiv});
        }

        /**
         * @brief Applies the backward pivot permutation to a matrix.
         *
         * @tparam VL View storage order.
         * @param matrix Matrix whose rows are swapped in place.
         */
        template <ViewLayout VL>
        void Backward(MatrixView<T, VL>& matrix) const noexcept {
            Internal_Backward_Ipiv_To_Matrix(matrix, VectorView{m_Ipiv});
        }

        /**
         * @brief Applies the forward pivot swaps to a vector.
         *
         * @param vector Vector whose elements are permuted in place.
         */
        void Forward(VectorView<T>& vector) const noexcept {
            const std::size_t count = std::min(m_Ipiv.Size( ), vector.Size( ));
            for (std::size_t step = 0; step < count; ++step) {
                const auto pivot = static_cast<std::size_t>(m_Ipiv[step]);
                if (pivot >= vector.Size( )) {
                    return;
                }
                if (pivot != step) {
                    std::swap(vector[step], vector[pivot]);
                }
            }
        }

        /**
         * @brief Applies the backward pivot swaps to a vector.
         *
         * @param vector Vector whose elements are permuted in place.
         */
        void Backward(VectorView<T>& vector) const noexcept {
            const std::size_t count = std::min(m_Ipiv.Size( ), vector.Size( ));
            for (std::size_t step = count; step-- > 0;) {
                const auto pivot = static_cast<std::size_t>(m_Ipiv[step]);
                if (pivot >= vector.Size( )) {
                    return;
                }
                if (pivot != step) {
                    std::swap(vector[step], vector[pivot]);
                }
            }
        }

        /** @brief Returns the mutable LAPACK-style pivot sequence. */
        [[nodiscard]] IpivVector& Ipiv( ) noexcept {
            return m_Ipiv;
        }

        /** @brief Returns the read-only LAPACK-style pivot sequence. */
        [[nodiscard]] const IpivVector& Ipiv( ) const noexcept {
            return m_Ipiv;
        }

        /** @brief Returns the mutable packed LU matrix. */
        [[nodiscard]] MatrixType& Mat( ) noexcept {
            return m_Result;
        }

        /** @brief Returns the read-only packed LU matrix. */
        [[nodiscard]] const MatrixType& Mat( ) const noexcept {
            return m_Result;
        }

        /**
         * @brief Splits the packed factors into `(L, U)`.
         *
         * @return Pair of `R × K` lower and `K × C` upper factors.
         */
        [[nodiscard]] auto Split( ) const & noexcept {
            return std::make_tuple(Lower( ), Upper( ));
        }

        /**
         * @brief Splits the packed factors into `(L, U)` and consumes the result.
         *
         * @return Pair of `R × K` lower and `K × C` upper factors.
         */
        [[nodiscard]] auto Split( ) && noexcept {
            auto lower = Lower( );
            auto upper = Upper( );
            return std::make_tuple(std::move(lower), std::move(upper));
        }

    private:
        [[nodiscard]] UpperMatrix MakeUpperStorage( ) const noexcept {
            const std::size_t rows = std::min(m_Result.Rows( ), m_Result.Cols( ));
            if constexpr (K == 0 || C == 0) {
                return UpperMatrix(rows, m_Result.Cols( ));
            } else {
                return UpperMatrix{};
            }
        }

        [[nodiscard]] LowerMatrix MakeLowerStorage( ) const noexcept {
            const std::size_t k = std::min(m_Result.Rows( ), m_Result.Cols( ));
            if constexpr (R == 0 || K == 0) {
                return LowerMatrix(m_Result.Rows( ), k);
            } else {
                return LowerMatrix{};
            }
        }

        MatrixType m_Result{};
        IpivVector m_Ipiv  {};
    };
}