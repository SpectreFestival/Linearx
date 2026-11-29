/***********************************************************************************
 * @file Traits.hpp
 * @brief Type traits that classify Linearx containers and operation operands.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <Linearx/Core/Vector.hpp>
#include <Linearx/Core/Matrix.hpp>
#include <Linearx/Core/Tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace linearx {
    /**
     * @brief Detects containers whose storage is embedded in the object.
     *
     * A true result means the type is a `Vector`, `Matrix` or `Tensor` whose extents are all
     * compile-time constants; such a container performs no dynamic allocation for its elements.
     *
     * @tparam T Type to inspect; references and cv-qualifiers are not stripped.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Trivally_Allocated = false;

    /**
     * @brief Marks a statically sized vector.
     *
     * @tparam T Element type.
     * @tparam N Extent; `0` denotes the dynamically allocated specialization.
     */
    template <typename T, std::size_t N>
    inline constexpr bool Is_Internal_Trivally_Allocated<Vector<T, N>> = (N != 0);

    /**
     * @brief Marks a statically sized matrix.
     *
     * @tparam T Element type.
     * @tparam R Row count.
     * @tparam C Column count.
     * @tparam L Storage layout.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    inline constexpr bool Is_Internal_Trivally_Allocated<Matrix<T, R, C, L>> = (R != 0) && (C != 0);

    /**
     * @brief Marks a statically sized tensor.
     *
     * @tparam T Element type.
     * @tparam D Extents, outermost axis first.
     */
    template <typename T, std::size_t... D>
    inline constexpr bool Is_Internal_Trivally_Allocated<Tensor<T, D...>> = (sizeof...(D) > 0) && ((D > 0) && ...);

    /**
     * @brief Detects containers whose storage is dynamically allocated.
     *
     * A true result means the type is one of the specializations with a run-time extent:
     * `Vector<T, 0>`, `Matrix<T, 0, 0, L>` or `Tensor<T, 0>`.
     *
     * @tparam T Type to inspect; references and cv-qualifiers are not stripped.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Specific_Allocated = false;

    /**
     * @brief Marks a dynamically allocated vector.
     *
     * @tparam T Element type.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Specific_Allocated<Vector<T, 0>> = true;

    /**
     * @brief Marks a dynamically allocated matrix.
     *
     * @tparam T Element type.
     * @tparam L Storage layout.
     */
    template <typename T, Layout L>
    inline constexpr bool Is_Internal_Specific_Allocated<Matrix<T, 0, 0, L>> = true;

    /**
     * @brief Marks a dynamically allocated tensor.
     *
     * @tparam T Element type.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Specific_Allocated<Tensor<T, 0>> = true;

    /**
     * @brief Detects whether a type is a Linearx container.
     *
     * Equivalent to being either statically or dynamically allocated; invalid partial forms such
     * as `Tensor<T>` or `Tensor<T, 0, 0>` are rejected.
     *
     * @tparam T Type to inspect; references and cv-qualifiers are not stripped.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Template =
            Is_Internal_Trivally_Allocated<T> || Is_Internal_Specific_Allocated<T>;

    /**
     * @brief Concept satisfied by Linearx container types.
     *
     * @tparam T Type to check; references and cv-qualifiers are not stripped.
     */
    template <typename T>
    concept Internal_Template = Is_Internal_Template<T>;

    /**
     * @brief Detects `Matrix` specializations.
     *
     * @tparam T Type to inspect; references and cv-qualifiers are not stripped.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Matrix = false;

    /**
     * @brief Marks `Matrix<T, R, C, L>` as a matrix type.
     *
     * @tparam T Element type.
     * @tparam R Row count.
     * @tparam C Column count.
     * @tparam L Storage layout.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    inline constexpr bool Is_Internal_Matrix<Matrix<T, R, C, L>> = true;

    /**
     * @brief Traits of a Matrix specialization.
     *
     * @tparam T Matrix type.
     */
    template <typename T>
    struct Internal_Matrix_Traits;

    /**
     * @brief Traits specialization for a Matrix.
     *
     * @tparam T Element type.
     * @tparam R Row count.
     * @tparam C Column count.
     * @tparam L Storage layout.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    struct Internal_Matrix_Traits<Matrix<T, R, C, L>> {
        using Scalar = T;

        static constexpr std::size_t Rows       = R;
        static constexpr std::size_t Cols       = C;
        static constexpr Layout     LayoutValue = L;
        static constexpr bool       IsStatic    = (R != 0) && (C != 0);
    };

    /**
     * @brief Detects a pair of Matrix operands.
     *
     * @tparam L Left operand type.
     * @tparam R Right operand type.
     */
    template <typename L, typename R>
    concept Internal_Matrix_Pair =
            Is_Internal_Matrix<std::remove_cvref_t<L>> &&
            Is_Internal_Matrix<std::remove_cvref_t<R>>;

    /**
     * @brief Detects `Vector` specializations.
     *
     * @tparam T Type to inspect; references and cv-qualifiers are not stripped.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Vector = false;

    /**
     * @brief Marks `Vector<T, N>` as a vector type.
     *
     * @tparam T Element type.
     * @tparam N Extent; `0` denotes the dynamically allocated specialization.
     */
    template <typename T, std::size_t N>
    inline constexpr bool Is_Internal_Vector<Vector<T, N>> = true;

    /**
     * @brief Traits of a Vector specialization.
     *
     * @tparam T Vector type.
     */
    template <typename T>
    struct Internal_Vector_Traits;

    /**
     * @brief Traits specialization for a Vector.
     *
     * @tparam T Element type.
     * @tparam N Extent; `0` denotes the dynamically allocated specialization.
     */
    template <typename T, std::size_t N>
    struct Internal_Vector_Traits<Vector<T, N>> {
        using Scalar = T;

        static constexpr std::size_t Size = N;
        static constexpr bool IsStatic = N != 0;
    };

    /**
     * @brief Detects a Matrix/Vector operand pair.
     *
     * @tparam M Matrix operand type.
     * @tparam V Vector operand type.
     */
    template <typename M, typename V>
    concept Internal_Matrix_Vector_Pair =
            Is_Internal_Matrix<std::remove_cvref_t<M>> &&
            Is_Internal_Vector<std::remove_cvref_t<V>>;

    /**
     * @brief Detects whether one operand is a Linearx container.
     *
     * @tparam T Operand type; top-level cv-qualifiers and references are ignored.
     */
    template <typename T>
    inline constexpr bool Is_Internal_Enable_Single_Operation =
            Is_Internal_Template<std::remove_cvref_t<T>>;

    /**
     * @brief Detects whether the left operand of a binary operation is a Linearx container.
     *
     * @tparam T Left operand type; top-level cv-qualifiers and references are ignored.
     * @tparam U Right operand type; defaults to `T` so the trait is usable as a unary check.
     */
    template <typename T, typename U = T>
    inline constexpr bool Is_Internal_Lvalue_Template = Is_Internal_Enable_Single_Operation<T>;

    /**
     * @brief Detects whether the right operand of a binary operation is a Linearx container.
     *
     * @tparam T Left operand type; defaults to `U` so the trait is usable as a unary check.
     * @tparam U Right operand type; top-level cv-qualifiers and references are ignored.
     */
    template <typename T, typename U = T>
    inline constexpr bool Is_Internal_Rvalue_Template = Is_Internal_Enable_Single_Operation<U>;

    /**
     * @brief Detects whether a binary operation may be applied to two operands.
     *
     * Both operands must be Linearx containers after stripping cv-qualifiers and references, and
     * both must denote the same underlying container type.
     *
     * @tparam T Left operand type.
     * @tparam U Right operand type.
     */
    template <typename T, typename U>
    inline constexpr bool Is_Internal_Enable_Binary_Operation =
            Is_Internal_Enable_Single_Operation<T> &&
            Is_Internal_Enable_Single_Operation<U> &&
            std::is_same_v<std::remove_cvref_t<T>, std::remove_cvref_t<U>>;

    /**
     * @brief Maps a Linearx container to a boolean-mask container.
     *
     * The mask uses `std::uint8_t` per element instead of `bool`, avoiding the
     * `std::vector<bool>` proxy storage of the dynamic bool specializations. A stored value of
     * `0` means false; any nonzero value means true.
     *
     */
    template <typename>
    struct Internal_Comparsion_Template {
        using Type = void;
    };

    /**
     * @brief Maps `Vector<T, N>` to `Vector<std::uint8_t, N>`.
     *
     * @tparam T Source element type.
     * @tparam N Extent; `0` keeps the dynamically allocated specialization.
     */
    template <typename T, std::size_t N>
    struct Internal_Comparsion_Template<Vector<T, N>> {
        using Type = Vector<std::uint8_t, N>;
    };

    /**
     * @brief Maps `Matrix<T, R, C, L>` to `Matrix<std::uint8_t, R, C, L>`.
     *
     * @tparam T Source element type.
     * @tparam R Row count.
     * @tparam C Column count.
     * @tparam L Storage layout; it is preserved.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    struct Internal_Comparsion_Template<Matrix<T, R, C, L>> {
        using Type = Matrix<std::uint8_t, R, C, L>;
    };

    /**
     * @brief Maps `Tensor<T, D...>` to `Tensor<std::uint8_t, D...>`.
     *
     * @tparam T Source element type.
     * @tparam D Extents, outermost axis first; the rank and extents are preserved.
     */
    template <typename T, std::size_t... D>
    struct Internal_Comparsion_Template<Tensor<T, D...>> {
        using Type = Tensor<std::uint8_t, D...>;
    };

    /**
     * @brief Boolean-mask container type associated with a Linearx container.
     *
     * The mapped container keeps the shape and layout of `T` and stores `std::uint8_t` values:
     * `0` is false and any nonzero value is true. cv-qualifiers and references are stripped.
     *
     * @tparam T Source container type.
     */
    template <typename T>
    using Comparsion_Template = Internal_Comparsion_Template<std::remove_cvref_t<T>>::Type;
}