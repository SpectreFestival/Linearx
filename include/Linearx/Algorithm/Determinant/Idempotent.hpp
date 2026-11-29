#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the determinant of an idempotent matrix.
     *
     * An idempotent matrix satisfies `A^2 = A`; its eigenvalues are therefore `0` or `1`, and its
     * determinant is either `0` or `1`. For an idempotent matrix the trace equals its rank, so
     * `rank == n` is equivalent to determinant `1`.
     *
     * @tparam T Scalar type; `const` is allowed.
     * @tparam L View storage order.
     * @param matrix Square idempotent matrix view.
     * @return `T{1}` when the trace equals the order, otherwise `T{}`; `T{}` for a non-square view.
     *
     * @pre `matrix * matrix == matrix`.
     * @note No LU decomposition or inverse is required.
     */
    template <typename T, ViewLayout L>
    [[nodiscard]] constexpr T Internal_Determinant_Idempotent_Matrix(MatrixView<T, L> matrix) noexcept {
        using Scalar = std::remove_const_t<T>;

        if (matrix.Rows( ) != matrix.Cols( )) {
            return T{};
        }

        Scalar trace{};
        for (std::size_t index = 0; index < matrix.Rows( ); ++index) {
            trace += matrix(index, index);
        }

        return trace == static_cast<Scalar>(matrix.Rows( )) ? T{1} : T{};
    }
}