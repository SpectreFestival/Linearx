#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Cholesky/BunchKaufman.hpp>
#include <Linearx/Algorithm/Cholesky/Ipiv.hpp>
#include <Linearx/Algorithm/Cholesky/LDL.hpp>
#include <Linearx/Algorithm/Cholesky/Result.hpp>
#include <Linearx/Algorithm/Cholesky/Tuple.hpp>
#include <Linearx/Algorithm/Cholesky/UTU.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes an unpivoted LDL^T decomposition.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects a run-time square matrix.
     * @tparam L Storage layout.
     * @param matrix Square symmetric matrix.
     * @return Result containing packed factors and an identity pivot sequence.
     *
     * @pre The lower triangle contains the symmetric matrix.
     * @note The input is copied.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto LDL_Decomposition(const Matrix<T, N, N, L>& matrix) noexcept {
        using Result = CholeskyResult<T, N, L>;
        using MatrixType = Result::MatrixType;
        using IpivType   = Result::IpivType;

        MatrixType factors;
        if constexpr (N == 0) {
            factors = matrix.Clone( );
        } else {
            factors = matrix;
        }

        IpivType ipiv{};
        if constexpr (N == 0) {
            ipiv = IpivType::Zeros(matrix.Rows( ));
        }
        for (std::size_t index = 0; index < matrix.Rows( ); ++index) {
            ipiv[index] = static_cast<std::ptrdiff_t>(index + 1);
        }

        const bool success = Internal_LDL_Decomposition(MatrixView{factors});
        return Result(std::move(factors), std::move(ipiv), false, false, success);
    }

    /**
     * @brief Computes an unpivoted UTU^T decomposition.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects a run-time square matrix.
     * @tparam L Storage layout.
     * @param matrix Square symmetric matrix.
     * @return Result containing packed factors and an identity pivot sequence.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto UTU_Decomposition(const Matrix<T, N, N, L>& matrix) noexcept {
        using Result = CholeskyResult<T, N, L>;
        using MatrixType = Result::MatrixType;
        using IpivType   = Result::IpivType;

        MatrixType factors;
        if constexpr (N == 0) {
            factors = matrix.Clone( );
        } else {
            factors = matrix;
        }

        IpivType ipiv{};
        if constexpr (N == 0) {
            ipiv = IpivType::Zeros(matrix.Rows( ));
        }
        for (std::size_t index = 0; index < matrix.Rows( ); ++index) {
            ipiv[index] = static_cast<std::ptrdiff_t>(index + 1);
        }

        const bool success = Internal_UTU_Decomposition(MatrixView{factors});
        return Result(std::move(factors), std::move(ipiv), false, true, success);
    }

    /**
     * @brief Computes a Bunch-Kaufman decomposition with signed pivots.
     *
     * @tparam T Floating-point scalar type.
     * @tparam N Compile-time dimension; `0` selects a run-time square matrix.
     * @tparam L Storage layout.
     * @param matrix Square symmetric matrix.
     * @return Result containing packed factors and a signed LAPACK-style pivot sequence.
     *
     * @note A returned result with `Success() == false` must not be used for solving.
     */
    template <typename T, std::size_t N, Layout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr auto BunchKaufmanDecomposition(const Matrix<T, N, N, L>& matrix) noexcept {
        using Result = CholeskyResult<T, N, L>;
        using MatrixType = Result::MatrixType;
        using IpivType   = Result::IpivType;

        MatrixType factors;
        if constexpr (N == 0) {
            factors = matrix.Clone( );
        } else {
            factors = matrix;
        }

        IpivType ipiv{};
        if constexpr (N == 0) {
            ipiv = IpivType::Zeros(matrix.Rows( ));
        }

        const bool success = Internal_BunchKaufman(MatrixView{factors}, VectorView{ipiv});
        return Result(std::move(factors), std::move(ipiv), true, false, success);
    }

    /**
     * @brief Returns the unpivoted LDL decomposition result.
     *
     * This is a convenience alias for `LDL_Decomposition`.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto LDL(const Matrix<T, N, N, L>& matrix) noexcept {
        return LDL_Decomposition(matrix);
    }

    /**
     * @brief Returns the unpivoted UTU decomposition result.
     *
     * This is a convenience alias for `UTU_Decomposition`.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto UTU(const Matrix<T, N, N, L>& matrix) noexcept {
        return UTU_Decomposition(matrix);
    }

    /**
     * @brief Alias with the underscored Bunch-Kaufman name.
     */
    template <typename T, std::size_t N, Layout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr auto BunchKaufman_Decomposition(
            const Matrix<T, N, N, L>& matrix) noexcept {
        return BunchKaufmanDecomposition(matrix);
    }

    /**
     * @brief Returns the Bunch-Kaufman decomposition result.
     *
     * This is a convenience alias for `BunchKaufman_Decomposition`.
     */
    template <typename T, std::size_t N, Layout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr auto BunchKaufman(const Matrix<T, N, N, L>& matrix) noexcept {
        return BunchKaufman_Decomposition(matrix);
    }
}