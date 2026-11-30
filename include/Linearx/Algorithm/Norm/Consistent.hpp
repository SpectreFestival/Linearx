#pragma once

#include <Linearx/Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Checks whether a matrix norm satisfies submultiplicativity for two sample matrices.
     *
     * The consistency (submultiplicativity) condition is
     *
     * @f[
     *     \|A B\| \le \|A\| \, \|B\|.
     * @f]
     *
     * This function evaluates the condition for one supplied pair. It is a numerical check, not
     * a proof that the norm is submultiplicative for every matrix.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @tparam Norm Callable accepting a `MatrixView<T, L>` and returning a scalar.
     * @param A Left matrix view.
     * @param B Right matrix view.
     * @param norm Matrix norm callable.
     * @param tolerance Relative tolerance used for floating-point comparisons.
     * @return `true` when the sample satisfies the consistency inequality.
     *
     * @pre `A.Cols( ) == B.Rows( )`.
     * @post Neither input view is modified.
     * @note Dimension mismatches return `false`.
     * @note The product is formed in a temporary matrix.
     */
    template <typename T, ViewLayout L, typename Norm> requires std::is_arithmetic_v<std::remove_const_t<T>> &&
        std::invocable<Norm&, MatrixView<T, L>>
    [[nodiscard]] constexpr bool Is_Internal_Consistent(
        const MatrixView<T, L> A,
        const MatrixView<T, L> B,
        Norm&& norm,
        const std::remove_const_t<T> tolerance =
                std::numeric_limits<std::remove_const_t<T>>::epsilon( )
                * static_cast<std::remove_const_t<T>>(64)) noexcept {
        using Scalar = std::remove_const_t<T>;
        constexpr Layout MatrixLayout =
                (L == ViewLayout::RowOrder) ? Layout::RowMajor : Layout::ColMajor;

        if (A.Cols( ) != B.Rows( ) || tolerance < Scalar{}) {
            return false;
        }

        Matrix<Scalar, 0, 0, MatrixLayout> product(A.Rows( ), B.Cols( ));
        for (std::size_t row = 0; row < A.Rows( ); ++row) {
            for (std::size_t col = 0; col < B.Cols( ); ++col) {
                Scalar sum{};
                for (std::size_t index = 0; index < A.Cols( ); ++index) {
                    sum += static_cast<Scalar>(A(row, index)) *
                            static_cast<Scalar>(B(index, col));
                }
                product(row, col) = sum;
            }
        }

        const auto normA = std::invoke(norm, A);
        const auto normB = std::invoke(norm, B);
        const auto normAB = std::invoke(norm, MatrixView{product});

        const auto bound = normA * normB;
        if (normAB <= bound) {
            return true;
        }

        if constexpr (std::is_floating_point_v<Scalar>) {
            using Result = std::decay_t<decltype(normAB)>;
            const Result scale = std::max(
                                          {
                                              Result{1}, std::abs(static_cast<Result>(normAB)),
                                              std::abs(static_cast<Result>(bound))
                                          });
            return normAB <= bound + static_cast<Result>(tolerance) * scale;
        }
        return false;
    }

    /**
     * @brief Checks submultiplicativity with the norm callable first.
     *
     * @tparam Norm Callable accepting a `MatrixView<T, L>`.
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param norm Matrix norm callable.
     * @param A Left matrix view.
     * @param B Right matrix view.
     * @param tolerance Relative tolerance used for floating-point comparisons.
     * @return `true` when the sample satisfies `||A B|| <= ||A|| ||B||`.
     */
    template <typename Norm, typename T, ViewLayout L> requires std::is_arithmetic_v<std::remove_const_t<T>> &&
        std::invocable<Norm&, MatrixView<T, L>>
    [[nodiscard]] constexpr bool Is_Internal_Consistent(
        Norm&& norm,
        const MatrixView<T, L> A,
        const MatrixView<T, L> B,
        const std::remove_const_t<T> tolerance =
                std::numeric_limits<std::remove_const_t<T>>::epsilon( )
                * static_cast<std::remove_const_t<T>>(64)) noexcept {
        return Is_Internal_Consistent(A, B, std::forward<Norm>(norm), tolerance);
    }
}