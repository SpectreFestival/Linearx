/***********************************************************************************
 * @file Production.hpp
 * @brief Matrix multiplication operators for Linearx matrices.
 *
 * Provides `operator*` for the general product `M x K` times `K x N`, and `operator*=` for
 * in-place multiplication by a square matrix.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <Linearx/Core/Error.hpp>
#include <Linearx/Core/Matrix.hpp>
#include <Linearx/Core/Traits.hpp>
#include <Linearx/Core/Vector.hpp>

#include <cstddef>
#include <exception>
#include <type_traits>
#include <utility>

#if defined(__clang__)
#define LINEARX_PRODUCT_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define LINEARX_PRODUCT_UNROLL _Pragma("GCC unroll 8")
#else
#define LINEARX_PRODUCT_UNROLL
#endif

namespace linearx {
    /**
     * @brief Largest matrix dimension that uses the direct unrolled multiplication path.
     */
    inline constexpr std::size_t Internal_Product_Unroll_Threshold = 8;

    /**
     * @brief Multiplies a statically sized matrix by a statically sized matrix.
     *
     * @tparam T Element type.
     * @tparam M Row count of `A` and the result.
     * @tparam K Column count of `A`; also the row count of `B`.
     * @tparam N Column count of `B` and the result.
     * @tparam L Storage layout.
     * @param[in] A Left matrix of shape `M x K`.
     * @param[in] B Right matrix of shape `K x N`.
     * @return Result matrix of shape `M x N`.
     *
     * @pre Both operands have the same element type and storage layout.
     * @note Small matrices (`M, K, N <= Internal_Product_Unroll_Threshold`) use a directly
     *       unrolled loop. Larger matrices transpose `B` and use a layout-specific contiguous
     *       traversal.
     * @note The loop uses `std::size_t` induction variables.
     */
    template <typename T, std::size_t M, std::size_t K, std::size_t N, Layout L>
    [[nodiscard]] constexpr Matrix<T, M, N, L> Internal_Trivally_Multiply(const Matrix<T, M, K, L>& A, const Matrix<T, K, N, L>& B) {
        Matrix<T, M, N, L> C{};
        const std::size_t Rows  = M;
        const std::size_t Inner = K;
        const std::size_t Cols  = N;

        if constexpr (M <= Internal_Product_Unroll_Threshold &&
                      K <= Internal_Product_Unroll_Threshold &&
                      N <= Internal_Product_Unroll_Threshold) {
            for (std::size_t Row = 0; Row < Rows; ++Row) {
                for (std::size_t Col = 0; Col < Cols; ++Col) {
                    T Sum{};
                    LINEARX_PRODUCT_UNROLL
                    for (std::size_t Index = 0; Index < Inner; ++Index) {
                        Sum += A(Row, Index) * B(Index, Col);
                    }
                    C(Row, Col) = Sum;
                }
            }
        } else {
            Matrix<T, N, K, Layout::RowMajor> TransposedB{};
            for (std::size_t Col = 0; Col < Cols; ++Col) {
                for (std::size_t Row = 0; Row < Inner; ++Row) {
                    TransposedB(Col, Row) = B(Row, Col);
                }
            }

            if constexpr (L == Layout::RowMajor) {
                for (std::size_t Row = 0; Row < Rows; ++Row) {
                    for (std::size_t Col = 0; Col < Cols; ++Col) {
                        T Sum{};
                        for (std::size_t Index = 0; Index < Inner; ++Index) {
                            Sum += A(Row, Index) * TransposedB(Col, Index);
                        }
                        C(Row, Col) = Sum;
                    }
                }
            } else {
                for (std::size_t Col = 0; Col < Cols; ++Col) {
                    for (std::size_t Index = 0; Index < Inner; ++Index) {
                        const T Scalar = TransposedB(Col, Index);
                        for (std::size_t Row = 0; Row < Rows; ++Row) {
                            C(Row, Col) += A(Row, Index) * Scalar;
                        }
                    }
                }
            }
        }
        return C;
    }

    /**
     * @brief Multiplies a statically sized matrix by a statically sized vector.
     *
     * @tparam T Element type.
     * @tparam M Row count of `A` and the result.
     * @tparam K Column count of `A`; also the size of `B`.
     * @tparam L Storage layout of `A`.
     * @param[in] A Left matrix of shape `M x K`.
     * @param[in] B Right vector of size `K`.
     * @return Result vector of size `M`.
     *
     * @pre Both operands have the same element type.
     * @note RowMajor traverses each matrix row; ColMajor accumulates each matrix column.
     * @note The loop uses `std::size_t` induction variables.
     */
    template <typename T, std::size_t M, std::size_t K, Layout L>
    [[nodiscard]] constexpr Vector<T, M> Internal_Trivally_Multiply(
            const Matrix<T, M, K, L>& A, const Vector<T, K>& B) {
        Vector<T, M> C{};
        const std::size_t Rows = M;
        const std::size_t Cols = K;

        if constexpr (L == Layout::RowMajor) {
            for (std::size_t Row = 0; Row < Rows; ++Row) {
                T Sum{};
                for (std::size_t Col = 0; Col < Cols; ++Col) {
                    Sum += A(Row, Col) * B[Col];
                }
                C[Row] = Sum;
            }
        } else {
            for (std::size_t Col = 0; Col < Cols; ++Col) {
                const T Scalar = B[Col];
                for (std::size_t Row = 0; Row < Rows; ++Row) {
                    C[Row] += A(Row, Col) * Scalar;
                }
            }
        }
        return C;
    }

    /**
     * @brief Multiplies a dynamically sized matrix by a dynamically sized vector.
     *
     * @tparam T Element type.
     * @tparam L Storage layout of `A`.
     * @param[in] A Left matrix of shape `rows x cols`.
     * @param[in] B Right vector of size `cols`.
     * @return Result vector of size `rows`.
     *
     * @pre `A.Cols( ) == B.Size( )`.
     * @note Calls `Error` when the dimensions do not match.
     * @note RowMajor traverses each matrix row; ColMajor accumulates each matrix column.
     * @note The loop uses `std::size_t` induction variables.
     */
    template <typename T, Layout L>
    [[nodiscard]] constexpr Vector<T, 0> Internal_Specific_Multiply(
            const Matrix<T, 0, 0, L>& A, const Vector<T, 0>& B) {
        if (A.Cols( ) != B.Size( )) {
            Error("Matrix and vector dimensions must match");
        }

        Vector<T, 0> C(A.Rows( ));
        const std::size_t Rows = A.Rows( );
        const std::size_t Cols = A.Cols( );

        if constexpr (L == Layout::RowMajor) {
            for (std::size_t Row = 0; Row < Rows; ++Row) {
                T Sum{};
                for (std::size_t Col = 0; Col < Cols; ++Col) {
                    Sum += A(Row, Col) * B[Col];
                }
                C[Row] = Sum;
            }
        } else {
            for (std::size_t Col = 0; Col < Cols; ++Col) {
                const T Scalar = B[Col];
                for (std::size_t Row = 0; Row < Rows; ++Row) {
                    C[Row] += A(Row, Col) * Scalar;
                }
            }
        }
        return C;
    }

    /**
     * @brief Multiplies a dynamically sized matrix by a dynamically sized matrix.
     *
     * @tparam T Element type.
     * @tparam L Storage layout.
     * @param[in] A Left matrix of shape `rows x inner`.
     * @param[in] B Right matrix of shape `inner x cols`.
     * @return Result matrix of shape `rows x cols`.
     *
     * @pre `A.Cols( ) == B.Rows( )`.
     * @note Calls `Error` when the inner dimensions do not match.
     * @note Small matrices (`rows, inner, cols <= Internal_Product_Unroll_Threshold`) use a
     *       directly unrolled loop. Larger matrices transpose `B` and use a layout-specific
     *       contiguous traversal.
     * @note The loop uses `std::size_t` induction variables.
     */
    template <typename T, Layout L>
    [[nodiscard]] constexpr Matrix<T, 0, 0, L> Internal_Specific_Multiply(
        const Matrix<T, 0, 0, L>& A, const Matrix<T, 0, 0, L>& B) {
        if (A.Cols( ) != B.Rows( )) {
            Error("Matrix inner dimensions must match");
        }

        Matrix<T, 0, 0, L> C(A.Rows( ), B.Cols( ));
        const std::size_t Rows  = A.Rows( );
        const std::size_t Inner = A.Cols( );

        if (const std::size_t Cols = B.Cols( );
            Rows  <= Internal_Product_Unroll_Threshold &&
            Inner <= Internal_Product_Unroll_Threshold &&
            Cols  <= Internal_Product_Unroll_Threshold) {
            for (std::size_t Row = 0; Row < Rows; ++Row) {
                for (std::size_t Col = 0; Col < Cols; ++Col) {
                    T Sum{};
                    LINEARX_PRODUCT_UNROLL
                    for (std::size_t Index = 0; Index < Inner; ++Index) {
                        Sum += A(Row, Index) * B(Index, Col);
                    }
                    C(Row, Col) = Sum;
                }
            }
        } else {
            Matrix<T, 0, 0, Layout::RowMajor> TransposedB(B.Cols( ), B.Rows( ));
            for (std::size_t Col = 0; Col < Cols; ++Col) {
                for (std::size_t Row = 0; Row < Inner; ++Row) {
                    TransposedB(Col, Row) = B(Row, Col);
                }
            }

            if constexpr (L == Layout::RowMajor) {
                for (std::size_t Row = 0; Row < Rows; ++Row) {
                    for (std::size_t Col = 0; Col < Cols; ++Col) {
                        T Sum{};
                        for (std::size_t Index = 0; Index < Inner; ++Index) {
                            Sum += A(Row, Index) * TransposedB(Col, Index);
                        }
                        C(Row, Col) = Sum;
                    }
                }
            } else {
                for (std::size_t Col = 0; Col < Cols; ++Col) {
                    for (std::size_t Index = 0; Index < Inner; ++Index) {
                        const T Scalar = TransposedB(Col, Index);
                        for (std::size_t Row = 0; Row < Rows; ++Row) {
                            C(Row, Col) += A(Row, Index) * Scalar;
                        }
                    }
                }
            }
        }
        return C;
    }

    /**
     * @brief Multiplies a matrix by a vector.
     *
     * @tparam L Matrix operand type.
     * @tparam R Vector operand type.
     * @param[in] A Left matrix of shape `M x K`.
     * @param[in] B Right vector of size `K`.
     * @return Result vector of size `M`.
     *
     * @pre `A.Cols( ) == B.Size( )`.
     * @note Static dimension errors are diagnosed with `static_assert`.
     * @note Dynamic dimension errors call `Error`.
     */
    template <typename L, typename R>
    requires Internal_Matrix_Vector_Pair<L, R>
    [[nodiscard]] constexpr auto operator*(L&& A, R&& B) {
        using AType = std::remove_cvref_t<L>;
        using BType = std::remove_cvref_t<R>;
        using ATraits = Internal_Matrix_Traits<AType>;
        using BTraits = Internal_Vector_Traits<BType>;

        if constexpr (ATraits::IsStatic && BTraits::IsStatic) {
            constexpr bool ValidStatic =
                    std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar> &&
                    (ATraits::Cols == BTraits::Size);
            static_assert(std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar>,
                          "Matrix and vector element types must match");
            static_assert(ATraits::Cols == BTraits::Size,
                          "Matrix column count must match vector size");
            if constexpr (ValidStatic) {
                return Internal_Trivally_Multiply(A, B);
            } else {
                return Vector<typename ATraits::Scalar, 0>{};
            }
        } else if constexpr (!ATraits::IsStatic && !BTraits::IsStatic) {
            static_assert(std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar>,
                          "Matrix and vector element types must match");
            return Internal_Specific_Multiply(A, B);
        } else {
            static_assert(ATraits::IsStatic == BTraits::IsStatic,
                          "Cannot multiply a static matrix by a dynamic vector");
            return Vector<typename ATraits::Scalar, 0>{};
        }
    }

    /**
     * @brief Multiplies two matrices with matching inner dimensions.
     *
     * @tparam L Left operand type.
     * @tparam R Right operand type.
     * @param[in] A Left matrix of shape `M x K`.
     * @param[in] B Right matrix of shape `K x N`.
     * @return Result matrix of shape `M x N`.
     *
     * @pre `A.Cols( ) == B.Rows( )`.
     * @note Static dimension errors are diagnosed with `static_assert`.
     * @note Dynamic dimension errors call `Error`.
     */
    template <typename L, typename R> requires Internal_Matrix_Pair<L, R>
    [[nodiscard]] constexpr auto operator*(L&& A, R&& B) {
        using AType = std::remove_cvref_t<L>;
        using BType = std::remove_cvref_t<R>;
        using ATraits = Internal_Matrix_Traits<AType>;
        using BTraits = Internal_Matrix_Traits<BType>;

        if constexpr (ATraits::IsStatic && BTraits::IsStatic) {
            constexpr bool ValidStatic =
                    std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar> &&
                    (ATraits::LayoutValue == BTraits::LayoutValue) &&
                    (ATraits::Cols == BTraits::Rows);
            static_assert(std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar>,
                          "Matrix element types must match");
            static_assert(ATraits::LayoutValue == BTraits::LayoutValue,
                          "Matrix storage layouts must match");
            static_assert(ATraits::Cols == BTraits::Rows,
                          "Matrix inner dimensions must match");
            if constexpr (ValidStatic) {
                return Internal_Trivally_Multiply(A, B);
            } else {
                return AType{};
            }
        } else if constexpr (!ATraits::IsStatic && !BTraits::IsStatic) {
            static_assert(std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar>,
                          "Matrix element types must match");
            static_assert(ATraits::LayoutValue == BTraits::LayoutValue,
                          "Matrix storage layouts must match");
            return Internal_Specific_Multiply(A, B);
        } else {
            static_assert(ATraits::IsStatic == BTraits::IsStatic,
                          "Cannot multiply a static matrix by a dynamic matrix");
            return AType{};
        }
    }

    /**
     * @brief Multiplies a matrix in place by a square matrix.
     *
     * @tparam L Left operand type.
     * @tparam R Right operand type.
     * @param[in,out] A Left matrix of shape `M x K`; overwritten with `A * B`.
     * @param[in] B Right square matrix of shape `K x K`.
     * @return Reference to `A`.
     *
     * @pre `B.Rows( ) == B.Cols( )`.
     * @pre `A.Cols( ) == B.Rows( )`.
     * @note Static dimension errors are diagnosed with `static_assert`.
     * @note Dynamic dimension errors call `Error`.
     */
    template <typename L, typename R> requires Internal_Matrix_Pair<L, R> && (!std::is_const_v<L>)
    constexpr auto& operator*=(L& A, R&& B) {
        using AType = std::remove_cvref_t<L>;
        using BType = std::remove_cvref_t<R>;
        using ATraits = Internal_Matrix_Traits<AType>;
        using BTraits = Internal_Matrix_Traits<BType>;

        if constexpr (ATraits::IsStatic && BTraits::IsStatic) {
            constexpr bool ValidStatic =
                    std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar> &&
                    (ATraits::LayoutValue == BTraits::LayoutValue) &&
                    (BTraits::Rows == BTraits::Cols) &&
                    (ATraits::Cols == BTraits::Rows);
            static_assert(std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar>,
                          "Matrix element types must match");
            static_assert(ATraits::LayoutValue == BTraits::LayoutValue,
                          "Matrix storage layouts must match");
            static_assert(BTraits::Rows == BTraits::Cols,
                          "Second matrix must be square");
            static_assert(ATraits::Cols == BTraits::Rows,
                          "Matrix inner dimensions must match");
            if constexpr (ValidStatic) {
                A = Internal_Trivally_Multiply(A, B);
            }
        } else if constexpr (!ATraits::IsStatic && !BTraits::IsStatic) {
            static_assert(std::is_same_v<typename ATraits::Scalar, typename BTraits::Scalar>,
                          "Matrix element types must match");
            static_assert(ATraits::LayoutValue == BTraits::LayoutValue,
                          "Matrix storage layouts must match");
            if (B.Rows( ) != B.Cols( )) {
                Error("Second matrix must be square");
            }
            if (A.Cols( ) != B.Rows( )) {
                Error("Matrix inner dimensions must match");
            }
            A = Internal_Specific_Multiply(A, B);
        } else {
            static_assert(ATraits::IsStatic == BTraits::IsStatic,
                          "Cannot multiply a static matrix by a dynamic matrix");
        }
        return A;
    }
}

#undef LINEARX_PRODUCT_UNROLL