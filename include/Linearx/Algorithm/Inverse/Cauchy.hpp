#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Inverse/Full.hpp>

#include <type_traits>

namespace linearx {
    /**
     * @brief Inverts a Cauchy matrix in place.
     *
     * A Cauchy matrix has entries of the form `C(i, j) = 1 / (x_i - y_j)`. This entry point
     * currently performs the inversion through the full LU-based kernel; the explicit Cauchy
     * inverse formula can be added later without changing this API.
     *
     * @tparam T Scalar type; `const` is not allowed.
     * @tparam L View storage order.
     * @param matrix Square Cauchy matrix view; overwritten with its inverse on success.
     * @return `true` on success; `false` for a non-square or singular matrix.
     *
     * @pre The nodes must be pairwise distinct so the Cauchy matrix is nonsingular.
     * @post On failure the input view is unchanged.
     * @note Complexity is `O(n^3)` time and `O(n^2)` storage.
     */
    template <typename T, ViewLayout L>
    requires (!std::is_const_v<T>)
    [[nodiscard]] constexpr bool Internal_Inverse_Cauchy_Matrix(MatrixView<T, L> matrix) noexcept {
        return Internal_Full_Inverse_Matrix(matrix);
    }
}