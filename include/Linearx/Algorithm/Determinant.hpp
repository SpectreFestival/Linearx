#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/LU.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the determinant of a square matrix view in place.
     *
     * The view must expose writable storage. The underlying data is overwritten by the LU
     * factorization; no second matrix is allocated.
     *
     * @tparam T        Scalar type; must be non-const.
     * @tparam L        View storage order.
     * @param matrix    Square matrix view; overwritten with packed LU factors.
     * @return Determinant of the input matrix, or `T{}` when the view is not square.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The view's element buffer is modified.
     * @note A pivot buffer is allocated, but no matrix copy is made.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant(MatrixView<T, L> matrix) noexcept {
        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        const std::size_t size = matrix.Rows( );
        auto ipiv = Vector<std::size_t, 0>::Zeros(size);
        auto ipivView = VectorView{ipiv};
        for (std::size_t index = 0; index < size; ++index) {
            ipiv[index] = index;
        }

        Internal_LU_Recursive(matrix, ipivView, std::size_t{0}, size);

        T result = T{1};
        for (std::size_t index = 0; index < size; ++index) {
            result *= matrix(index, index);
        }

        std::size_t swaps = 0;
        for (std::size_t index = 0; index < size; ++index) {
            if (ipiv[index] != index) {
                ++swaps;
            }
        }

        if ((swaps % 2) != 0) {
            result = -result;
        }
        return result;
    }

    /**
     * @brief Computes the determinant of a square matrix.
     *
     * @tparam T        Scalar type.
     * @tparam N        Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L        Storage layout.
     * @param matrix    Square matrix.
     * @return Determinant of `matrix`.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note The input is copied because `Internal_Determinant` overwrites its view.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr T Determinate(const Matrix<T, N, N, L>& matrix) noexcept {
        auto copy = matrix.Clone( );
        return Internal_Determinant(MatrixView{copy});
    }

    /**
     * @brief Computes the determinant of a square matrix.
     *
     * @tparam T        Scalar type.
     * @tparam N        Compile-time dimension; `0` selects run-time dimensions.
     * @tparam L        Storage layout.
     * @param matrix    Square matrix; consumed by the factorization.
     * @return Determinant of `matrix`.
     *
     * @pre `matrix.Rows( ) == matrix.Cols( )`.
     * @note Delegates to `Internal_Determinant`; the input matrix is overwritten.
     */
    template <typename T, std::size_t N, Layout L>
    [[nodiscard]] constexpr T Determinate(Matrix<T, N, N, L>&& matrix) noexcept {
        return Internal_Determinant(MatrixView{matrix});
    }
}