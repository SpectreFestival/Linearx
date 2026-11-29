#pragma once

#include <Linearx/Core/Error.hpp>
#include <Linearx/Core/Macros.hpp>
#include <Linearx/Core/Traits.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <execution>

namespace linearx {
    struct Expression {
        /**
         * @brief Creates a comparison-mask container shaped like a source container.
         *
         * @tparam Template Source container type; must satisfy `Is_Internal_Template`.
         * @param[in] A Source container that defines the mask shape.
         * @return Zero-initialized mask container with the same shape as `A`. Dynamic masks use
         *         `std::uint8_t` storage, never `std::vector<bool>`.
         */
        template <typename Template> requires Is_Internal_Template<Template>
        [[nodiscard]] static constexpr Comparsion_Template<Template> ComparsionMask(const Template& A) {
            Comparsion_Template<Template> C{};
            if constexpr (Is_Internal_Specific_Allocated<Template>) {
                if constexpr (requires { A.Rows( ); A.Cols( ); }) {
                    C = Comparsion_Template<Template>(A.Rows( ), A.Cols( ));
                } else if constexpr (requires { A.Shape( ); }) {
                    const auto shape = A.Shape( );
                    C = Comparsion_Template<Template>(std::span<const std::size_t>{shape.data( ), shape.size( )});
                } else {
                    C = Comparsion_Template<Template>(A.Size( ));
                }
            }
            return C;
        }

        /**
         * @brief Applies an element-wise boolean comparison to two containers.
         *
         * @tparam Template Source container type; must satisfy `Is_Internal_Template`.
         * @tparam Operation Binary predicate type; must return `bool`.
         * @param[in] A Left read-only operand.
         * @param[in] B Right read-only operand; same size and shape as `A`.
         * @param Op Element-wise comparison predicate.
         * @return Mask container with the same shape as the operands, storing `std::uint8_t`:
         *         `0` for false and `1` for true.
         */
        template <typename Template, typename Operation> requires Is_Internal_Template<Template>
        [[nodiscard]] static constexpr Comparsion_Template<Template> Comparsion(const Template& A, const Template& B, Operation&& Op) {
            static_assert(std::is_same_v<decltype(Op(*A.cbegin( ), *B.cbegin( ))), bool>,
                          "Comparsion operation must return bool");
            Verify(A, B);
            auto C = ComparsionMask(A);
            const auto* a = A.Data( );
            const auto* b = B.Data( );
            auto* c = C.Data( );
            const std::size_t Iterations = C.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                c[Index] = Op(a[Index], b[Index]);
            }
            return C;
        }

        /**
         * @brief Applies an element-wise scalar-left boolean comparison to a container.
         *
         * @tparam Template Container type; must satisfy `Is_Internal_Template`.
         * @tparam Scalar Scalar type convertible to `Template::Scalar`.
         * @tparam Operation Binary predicate type; must return `bool`.
         * @param[in] A Left scalar operand; converted once to `Template::Scalar`.
         * @param[in] B Right read-only container.
         * @param Op Element-wise comparison predicate.
         * @return Mask container shaped like `B`, storing `std::uint8_t`: `0` for false and `1`
         *         for true.
         */
        template <typename Template, typename Scalar, typename Operation>
        requires Is_Internal_Template<Template> && std::is_convertible_v<Scalar, typename Template::Scalar>
        [[nodiscard]] static constexpr Comparsion_Template<Template> Comparsion(Scalar&& A, const Template& B, Operation&& Op) {
            using ScalarType = Template::Scalar;
            static_assert(std::is_same_v<decltype(Op(static_cast<ScalarType>(A), *B.cbegin( ))), bool>,
                          "Comparsion operation must return bool");
            const auto scalar = static_cast<ScalarType>(A);
            auto C = ComparsionMask(B);
            const auto* b = B.Data( );
                  auto* c = C.Data( );
            const std::size_t Iterations = C.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                c[Index] = Op(scalar, b[Index]);
            }
            return C;
        }

        /**
         * @brief Applies an element-wise scalar-right boolean comparison to a container.
         *
         * @tparam Template Container type; must satisfy `Is_Internal_Template`.
         * @tparam Scalar Scalar type convertible to `Template::Scalar`.
         * @tparam Operation Binary predicate type; must return `bool`.
         * @param[in] A Left read-only container.
         * @param[in] B Right scalar operand; converted once to `Template::Scalar`.
         * @param Op Element-wise comparison predicate.
         * @return Mask container shaped like `A`, storing `std::uint8_t`: `0` for false and `1`
         *         for true.
         *
         * @pre `Scalar` is convertible to `Template::Scalar`.
         * @pre `Op` returns `bool`.
         * @note Dynamic masks allocate storage; `std::bad_alloc` may propagate. Scalar conversion
         *       and `Op` exceptions also propagate.
         * @note The loop uses a `std::size_t` induction variable.
         */
        template <typename Template, typename Scalar, typename Operation>
        requires Is_Internal_Template<Template> && std::is_convertible_v<Scalar, typename Template::Scalar>
        [[nodiscard]] static constexpr Comparsion_Template<Template> Comparsion(const Template& A, Scalar&& B, Operation&& Op) {
            using ScalarType = Template::Scalar;
            static_assert(std::is_same_v<decltype(Op(*A.cbegin( ), static_cast<ScalarType>(B))), bool>,
                          "Comparsion operation must return bool");
            const auto scalar = static_cast<ScalarType>(B);
            auto C = ComparsionMask(A);
            const auto* a = A.Data( );
                  auto* c = C.Data( );
            const std::size_t Iterations = C.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                c[Index] = Op(a[Index], scalar);
            }
            return C;
        }

        /**
         * @brief Applies an element-wise binary operation in place to `A` using `B`.
         *
         * @tparam Template     Container type; must satisfy `Is_Internal_Template`.
         * @tparam Operation    Binary operation type.
         * @param[in,out] A     Destination container; overwritten with the result.
         * @param[in] B         Read-only source container.
         * @param Op            Element-wise operation.
         * @return              Reference to `A`.
         */
        template <typename Template, typename Operation>
        [[nodiscard]] static constexpr Template& Assignment(Template& A, const Template& B, Operation&& Op)
            requires Is_Internal_Template<Template> {
            Verify(A, B);
                  auto* a = A.Data( );
            const auto* b = B.Data( );
            const std::size_t Iterations = A.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                a[Index] = Op(a[Index], b[Index]);
            }
            return A;
        }

        /**
         * @brief Applies an element-wise scalar operation in place to `A`.
         *
         * @tparam Template     Container type; must satisfy `Is_Internal_Template`.
         * @tparam Scalar       Scalar type convertible to `Template::Scalar`.
         * @tparam Operation    Binary operation type.
         * @param[in,out] A     Destination container; overwritten with the result.
         * @param[in] B         Right scalar operand.
         * @param Op            Element-wise operation.
         * @return              Reference to `A`.
         */
        template <typename Template, typename Scalar, typename Operation>
        [[nodiscard]] static constexpr Template& Assignment(Template& A, Scalar&& B, Operation&& Op)
            requires Is_Internal_Template<Template> && std::is_convertible_v<Scalar, typename Template::Scalar> {
            auto* a = A.Data( );
            const std::size_t Iterations = A.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                a[Index] = Op(a[Index], static_cast<Template::Scalar>(B));
            }
            return A;
        }

        /**
         * @brief Applies a scalar-left operation to a read-only container into a new result.
         *
         * @tparam Template     Container type; must satisfy `Is_Internal_Template`.
         * @tparam Scalar       Scalar type convertible to `Template::Scalar`.
         * @tparam Operation    Binary operation type.
         * @param[in] A         Left scalar operand.
         * @param[in] B         Right read-only container.
         * @param Op            Element-wise operation.
         * @return Newly allocated container shaped like `B` holding `Op(A, B[i])`.
         */
        template <typename Template, typename Scalar, typename Operation>
        [[nodiscard]] static constexpr Template Arithmetic(Scalar&& A, const Template& B, Operation&& Op)
            requires Is_Internal_Template<Template> && std::is_convertible_v<Scalar, typename Template::Scalar> {
            auto C = B.Like( );
            const auto* LINEARX_RESTRICT b = B.Data( );
                  auto* LINEARX_RESTRICT c = C.Data( );
            const std::size_t Iterations = C.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                c[Index] = Op(static_cast<Template::Scalar>(A), b[Index]);
            }
            return C;
        }

        /**
         * @brief Applies a scalar-left operation by reusing a right rvalue container.
         *
         * @tparam Template     Container type; must satisfy `Is_Internal_Template`.
         * @tparam Scalar       Scalar type convertible to `Template::Scalar`.
         * @tparam Operation    Binary operation type.
         * @param[in] A         Left scalar operand.
         * @param[in,out] B     Right operand; overwritten with `Op(A, B[i])` and moved out.
         * @param Op            Element-wise operation.
         * @return              `B` after the in-place update.
         */
        template <typename Template, typename Scalar, typename Operation>
        [[nodiscard]] static constexpr Template Arithmetic(Scalar&& A, Template&& B, Operation&& Op)
            requires Is_Internal_Template<Template> && std::is_convertible_v<Scalar, typename Template::Scalar> {
            auto* LINEARX_RESTRICT b = B.Data( );
            const std::size_t Iterations = B.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                b[Index] = Op(static_cast<Template::Scalar>(A), b[Index]);
            }
            return std::forward<Template>(B);
        }

        /**
         * @brief Applies a scalar-right operation to a read-only container into a new result.
         *
         * @tparam Template     Container type; must satisfy `Is_Internal_Template`.
         * @tparam Scalar       Scalar type convertible to `Template::Scalar`.
         * @tparam Operation    Binary operation type.
         * @param[in] A         Left read-only container.
         * @param[in] B         Right scalar operand.
         * @param Op            Element-wise operation.
         * @return              Newly allocated container shaped like `A` holding `Op(A[i], B)`.
         */
        template <typename Template, typename Scalar, typename Operation>
        [[nodiscard]] static constexpr Template Arithmetic(const Template& A, Scalar&& B, Operation&& Op)
            requires Is_Internal_Template<Template> && std::is_convertible_v<Scalar, typename Template::Scalar> {
            auto C = A.Like( );
            const auto* LINEARX_RESTRICT a = A.Data( );
                  auto* LINEARX_RESTRICT c = C.Data( );
            const std::size_t Iterations = C.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                c[Index] = Op(a[Index], static_cast<Template::Scalar>(B));
            }
            return C;
        }

        /**
         * @brief Applies a scalar-right operation by reusing a left rvalue container.
         *
         * @tparam Template     Container type; must satisfy `Is_Internal_Template`.
         * @tparam Scalar       Scalar type convertible to `Template::Scalar`.
         * @tparam Operation    Binary operation type.
         * @param[in,out] A     Left operand; overwritten with `Op(A[i], B)` and moved out.
         * @param[in] B         Right scalar operand.
         * @param Op            Element-wise operation.
         * @return              `A` after the in-place update.
         */
        template <typename Template, typename Scalar, typename Operation>
        [[nodiscard]] static constexpr Template Arithmetic(Template&& A, Scalar&& B, Operation&& Op)
            requires Is_Internal_Template<Template> && std::is_convertible_v<Scalar, typename Template::Scalar> {
            auto* LINEARX_RESTRICT a = A.Data( );
            const std::size_t Iterations = A.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                a[Index] = Op(a[Index], static_cast<Template::Scalar>(B));
            }
            return std::forward<Template>(A);
        }

        /**
         * @brief Applies an element-wise binary operation and returns a newly allocated result.
         *
         * @tparam Template     Container type; must provide `Like`, `cbegin`, `cend` and `begin`.
         * @tparam Operation    Binary operation type.
         * @param A             First read-only operand.
         * @param B             Second read-only operand.
         * @param Op            Element-wise operation.
         * @return              Newly allocated container holding `Op(A[i], B[i])`.
         */
        template <typename Template, typename Operation> requires Is_Internal_Template<Template>
        [[nodiscard]] static constexpr Template Arithmetic(const Template& A, const Template& B, Operation&& Op) {
            auto C = Like(A, B);
            const auto* LINEARX_RESTRICT a = A.Data( );
            const auto* LINEARX_RESTRICT b = B.Data( );
                  auto* LINEARX_RESTRICT c = C.Data( );
            const std::size_t Iterations = C.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                c[Index] = Op(a[Index], b[Index]);
            }
            return C;
        }

        /**
         * @brief Applies an element-wise binary operation by reusing the right operand.
         *
         * @tparam Template     Container type; must provide `Data` and `Size`.
         * @tparam Operation    Binary operation type.
         * @param[in] A         First read-only operand.
         * @param[in,out] B     Second operand; overwritten with the result and moved out.
         * @param Op            Element-wise operation.
         * @return              `B` after the in-place update.
         */
        template <typename Template, typename Operation> requires Is_Internal_Template<Template>
        [[nodiscard]] static constexpr Template Arithmetic(const Template& A, Template&& B, Operation&& Op) {
            Verify(A, B);
            const auto* LINEARX_RESTRICT a = A.Data( );
                  auto* LINEARX_RESTRICT b = B.Data( );
            const std::size_t Iterations = B.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                b[Index] = Op(a[Index], b[Index]);
            }
            return std::forward<Template>(B);
        }

        /**
         * @brief Applies an element-wise binary operation by reusing the left operand.
         *
         * @tparam Template     Container type; must provide `Data` and `Size`.
         * @tparam Operation    Binary operation type.
         * @param[in,out] A     First operand; overwritten with the result and moved out.
         * @param[in] B         Second read-only operand.
         * @param Op            Element-wise operation.
         * @return              `A` after the in-place update.
         */
        template <typename Template, typename Operation> requires Is_Internal_Template<Template>
        [[nodiscard]] static constexpr Template Arithmetic(Template&& A, const Template& B, Operation&& Op) {
            Verify(A, B);
                  auto* LINEARX_RESTRICT a = A.Data( );
            const auto* LINEARX_RESTRICT b = B.Data( );
            const std::size_t Iterations = A.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                a[Index] = Op(a[Index], b[Index]);
            }
            return std::forward<Template>(A);
        }

        /**
         * @brief Applies an element-wise binary operation by reusing the left operand.
         *
         * @tparam Template     Container type; must provide `Data` and `Size`.
         * @tparam Operation    Binary operation type.
         * @param[in,out] A     First rvalue operand; overwritten with the result and moved out.
         * @param[in] B         Second rvalue operand; read only.
         * @param Op            Element-wise operation.
         * @return              `A` after the in-place update.
         */
        template <typename Template, typename Operation> requires Is_Internal_Template<Template>
        [[nodiscard]] static constexpr Template Arithmetic(Template&& A, Template&& B, Operation&& Op) {
            Verify(A, B);
            auto* LINEARX_RESTRICT a = A.Data( );
            auto* LINEARX_RESTRICT b = B.Data( );
            const std::size_t Iterations = A.Size( );
            for (std::size_t Index = 0; Index < Iterations; ++Index) {
                a[Index] = Op(a[Index], b[Index]);
            }
            return std::forward<Template>(A);
        }

        /**
         * @brief Verifies that two operands have the same element count and shape.
         *
         * @param A First operand.
         * @param B Second operand.
         *
         * @pre Statically allocated containers always pass because their shape is encoded in the
         *      type; dynamically allocated containers are checked at run time.
         * @note Calls `Error` when the sizes or shapes differ; by default `Error` terminates, and
         *       with `LINEARX_ENABLE_EXCEPTION` it throws `std::runtime_error`.
         * @note Statically allocated containers perform no runtime comparison.
         */
        template <typename Template> requires Is_Internal_Template<Template>
        static void Verify(const Template& A, const Template& B) {
            if constexpr (!Is_Internal_Trivally_Allocated<std::remove_cvref_t<Template>>) {
                if (A.Size( ) != B.Size( )) {
                    Error("Operand sizes must match");
                }

                if constexpr (requires { A.Rows( ); A.Cols( ); }) {
                    if (A.Rows( ) != B.Rows( ) || A.Cols( ) != B.Cols( )) {
                        Error("Matrix shapes must match");
                    }
                } else if constexpr (requires { A.Rank( ); }) {
                    if (A.Rank( ) != B.Rank( )) {
                        Error("Tensor ranks must match");
                    }

                    bool sameShape = true;
                    std::ranges::for_each(std::views::iota(std::size_t{0}, A.Rank( )), [&] (const std::size_t axis) {
                        sameShape = sameShape && (A.Extent(axis) == B.Extent(axis));
                    });
                    if (!sameShape) {
                        Error("Tensor shapes must match");
                    }
                }
            }
        }

        /**
         * @brief Creates an empty result shaped like two matching operands.
         *
         * @param A First operand.
         * @param B Second operand.
         * @return A value-initialized object with the same shape as `A` and `B`.
         *
         * @pre `A` and `B` have the same element count and shape.
         * @note Calls `Verify(A, B)` before allocating the result.
         */
        template <typename Template> requires Is_Internal_Template<Template>
        static Template Like(const Template& A, const Template& B) {
            Verify(A, B);
            return A.Like( );
        }
    };
}