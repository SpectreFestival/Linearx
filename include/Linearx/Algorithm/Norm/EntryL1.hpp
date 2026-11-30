#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/Norm/Entrywise.hpp>

#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the entrywise L1 norm of a matrix view.
     *
     * @f[
     *     \lVert A \rVert_{1,\mathrm{entry}} = \sum_{i,j} \lvert A_{ij} \rvert.
     * @f]
     *
     * This is the entrywise absolute sum, not the induced matrix 1-norm.
     *
     * @tparam T Element type; `const` is allowed.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view.
     * @return Sum of absolute entries. Integral inputs return `long double`; floating-point
     *         inputs return their own scalar type.
     *
     * @post The input view is not modified.
     * @note Complexity is `O(rows * cols)` time and `O(1)` additional storage.
     */
    template <typename T, ViewLayout L>
    requires std::is_arithmetic_v<std::remove_const_t<T>>
    [[nodiscard]] constexpr auto Internal_Entrywise_L1_Norm(const MatrixView<T, L> matrix) noexcept {
        return Internal_Entrywise_Norm(matrix, 1);
    }
}