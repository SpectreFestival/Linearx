/***********************************************************************************
 * @file Arithmetic.hpp
 * @brief Arithmetic operators for Linearx containers and scalars.
 *
 * Provides the implementations of the `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core/Traits.hpp>
#include <Linearx/Core/Expression.hpp>

namespace linearx {
    /**
     * @brief Element-wise addition of two operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator+(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a + b;
        });
    }

    /**
     * @brief Element-wise subtraction of two operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator-(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a - b;
        });
    }

    /**
     * @brief Element-wise multiplication of two operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)     &&
             (!Internal_Matrix_Pair       <LTemplate, RTemplate>) &&
             (!Internal_Matrix_Vector_Pair<LTemplate, RTemplate>)
    [[nodiscard]] constexpr auto operator*(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a * b;
        });
    }

    /**
     * @brief Element-wise division of two operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre Every divisor element is non-zero; a scalar divisor must be
     *       non-zero.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator/(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a / b;
        });
    }

    /**
     * @brief Element-wise remainder of two integral operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container with an integral element type, or
     *         an integral scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre The element type supports `%`; every divisor element is non-zero, and a scalar divisor must be non-zero.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator%(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a % b;
        });
    }

    /**
     * @brief Element-wise bitwise AND of two integral operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container with an integral element type, or
     *         an integral scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre The container element type and any scalar operand are integral or enum and support `&`.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator&(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a & b;
        });
    }

    /**
     * @brief Element-wise bitwise OR of two integral operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container with an integral element type, or
     *         an integral scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre The container element type and any scalar operand are integral or enum and support `|`.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator|(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a | b;
        });
    }

    /**
     * @brief Element-wise bitwise XOR of two integral operands.
     *
     * @tparam LTemplate Left operand type; a Linearx container with an integral element type, or
     *         an integral scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to the
     *         container element type.
     * @param A Left operand; a container or scalar.
     * @param B Right operand; a container or scalar.
     * @return Container result shaped like the container operand.
     *
     * @pre At least one operand is a Linearx container.
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre The container element type and any scalar operand are integral or enum and support `^`.
     * @note If the container operand is a rvalue, its storage may be reused in place.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator^(LTemplate&& A, RTemplate&& B) {
        return Expression::Arithmetic(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a ^ b;
        });
    }
}