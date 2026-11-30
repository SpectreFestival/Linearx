#pragma once

#include <Linearx/Core.hpp>

#include <cstddef>
#include <utility>

namespace linearx {
    /**
     * @brief Result of a full SVD.
     *
     * Stores the full left singular vectors, the full right singular vectors, the singular values,
     * and a success flag. `U` is `R x R`, `V` is `C x C`, and `S` is `R x C` with the singular
     * values on its leading diagonal.
     *
     * @tparam T Scalar type.
     * @tparam R Row count; `0` selects run-time rows.
     * @tparam C Column count; `0` selects run-time columns.
     * @tparam L Storage layout.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    class SVDResult {
    public:
        using MatrixU = Matrix<T, R, R, L>;
        using MatrixV = Matrix<T, C, C, L>;
        using MatrixS = Matrix<T, R, C, L>;
        using SingularVector = Vector<T, (R == 0 || C == 0) ? 0 : (R < C ? R : C)>;

        /** @brief Constructs an empty, unsuccessful result. */
        constexpr SVDResult( ) = default;

        /**
         * @brief Constructs a result from stored factors.
         *
         * @param U Full left singular vectors.
         * @param V Full right singular vectors.
         * @param singular Singular values in descending order.
         * @param success Success flag.
         */
        SVDResult(MatrixU U, MatrixV V, SingularVector singular, const bool success = true)
            : m_U(std::move(U))
            , m_V(std::move(V))
            , m_Singular(std::move(singular))
            , m_Success(success) {}

        /** @brief Returns the full left singular vectors. */
        [[nodiscard]] MatrixU U( ) const noexcept {
            return m_U;
        }

        /** @brief Returns the full right singular vectors. */
        [[nodiscard]] MatrixV V( ) const noexcept {
            return m_V;
        }

        /** @brief Returns the singular values in descending order. */
        [[nodiscard]] SingularVector Singular( ) const noexcept {
            return m_Singular;
        }

        /** @brief Returns the diagonal singular-value matrix. */
        [[nodiscard]] MatrixS S( ) const noexcept {
            MatrixS result;
            if constexpr (R == 0 || C == 0) {
                result = MatrixS(m_U.Rows( ), m_V.Rows( ));
            }

            for (std::size_t row = 0; row < result.Rows( ); ++row) {
                for (std::size_t col = 0; col < result.Cols( ); ++col) {
                    result(row, col) = T{};
                }
            }
            const std::size_t count = m_Singular.Size( );
            for (std::size_t index = 0; index < count; ++index) {
                result(index, index) = m_Singular[index];
            }
            return result;
        }

        /** @brief Returns whether the SVD succeeded. */
        [[nodiscard]] bool Success( ) const noexcept {
            return m_Success;
        }

    private:
        MatrixU         m_U         {};
        MatrixV         m_V         {};
        SingularVector  m_Singular  {};
        bool            m_Success   {};
    };
}