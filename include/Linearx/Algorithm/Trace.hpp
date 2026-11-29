#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Accumulates the diagonal of a square matrix view.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square matrix view.
     * @return Sum of the diagonal entries.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note No allocation is performed.
     * @note A non-square view calls `Error`.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr auto Internal_Trace(const MatrixView<T, L> matrix) {
        if (matrix.Rows( ) != matrix.Cols( )) {
            Error("Trace requires a square matrix");
        }

        using Scalar = std::remove_const_t<T>;
        Scalar result{};
        for (std::size_t index = 0; index < matrix.Rows( ); ++index) {
            result += matrix(index, index);
        }
        return result;
    }

    /**
     * @brief Computes the trace of a square matrix.
     *
     * @tparam T Scalar type.
     * @tparam N Compile-time dimension; `0` selects run-time rows and columns.
     * @tparam L Storage layout.
     * @param matrix Square matrix.
     * @return Sum of the diagonal entries.
     *
     * @pre For `N == 0`, `matrix.Rows( ) == matrix.Cols( )`.
     * @note Static specializations are square by construction.
     * @note A dynamic non-square matrix calls `Error`.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr auto Trace(const Matrix<T, N, N, L>& matrix) {
        return Internal_Trace(MatrixView{matrix});
    }
}