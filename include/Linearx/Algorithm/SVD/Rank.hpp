#pragma once

#include <Linearx/Core.hpp>
#include <Linearx/Algorithm/SVD/Singular.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace linearx {
    /**
     * @brief Computes the numerical rank of a matrix from its singular values.
     *
     * The rank is the number of singular values strictly greater than the threshold. When
     * `tolerance` is zero, the automatic threshold is
     *
     * @f[
     *     \epsilon \max(m, n) \sigma_{\max}.
     * @f]
     *
     * @tparam T Floating-point scalar type.
     * @tparam L Matrix view storage order.
     * @param matrix Input matrix view.
     * @param tolerance Absolute singular-value threshold; zero selects the automatic threshold.
     * @return Number of singular values above the threshold.
     *
     * @post The input view is unchanged.
     * @note A negative tolerance returns zero.
     */
    template <typename T, ViewLayout L>
    requires std::is_floating_point_v<T>
    [[nodiscard]] constexpr std::size_t Internal_Singular_Rank(const MatrixView<T, L> matrix, const T tolerance = T{}) noexcept {
        if (tolerance < T{}) {
            return 0;
        }

        const std::size_t rows = matrix.Rows( );
        const std::size_t cols = matrix.Cols( );
        const std::size_t count = rows < cols ? rows : cols;
        if (count == 0) {
            return 0;
        }

        Vector<T, 0> values = Vector<T, 0>::Zeros(count);
        if (!Internal_Singular_Value(matrix, VectorView{values})) {
            return 0;
        }

        T threshold = tolerance;
        if (threshold == T{}) {
            threshold = std::numeric_limits<T>::epsilon( )
                      * static_cast<T>(rows > cols ? rows : cols)
                      * values[0];
        }

        std::size_t rank{};
        for (std::size_t index = 0; index < count; ++index) {
            if (values[index] > threshold) {
                ++rank;
            }
        }
        return rank;
    }
}