/***********************************************************************************
 * @file Comparsion.hpp
 * @brief Element-wise comparison operators for Linearx containers.
 *
 * Provides `==`, `!=`, `&&`, `||`, `>=`, `<=`, `>` and `<` for containers, scalar/container
 * combinations, and container/scalar combinations.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <Linearx/Core/Traits.hpp>
#include <Linearx/Core/Expression.hpp>

namespace linearx {
    /**
     * @brief Element-wise equality comparison.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator==(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a == b;
        });
    }

    /**
     * @brief Element-wise inequality comparison.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator!=(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a != b;
        });
    }

    /**
     * @brief Element-wise logical AND.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @warning This is an element-wise overload. Both operands are evaluated; the built-in
     *          short-circuit behavior of `&&` is not preserved.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator&&(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a && b;
        });
    }

    /**
     * @brief Element-wise logical OR.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @warning This is an element-wise overload. Both operands are evaluated; the built-in
     *          short-circuit behavior of `||` is not preserved.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator||(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a || b;
        });
    }

    /**
     * @brief Element-wise greater-than-or-equal comparison.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator>=(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a >= b;
        });
    }

    /**
     * @brief Element-wise less-than-or-equal comparison.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator<=(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a <= b;
        });
    }

    /**
     * @brief Element-wise greater-than comparison.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator>(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a > b;
        });
    }

    /**
     * @brief Element-wise less-than comparison.
     *
     * @tparam LTemplate Left operand type; a Linearx container or a scalar.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar.
     * @param[in] A Left operand.
     * @param[in] B Right operand.
     * @return `std::uint8_t` mask shaped like the container operand: `0` for false, `1` for true.
     *
     * @pre If both operands are containers, they have the same underlying type, size and shape.
     * @pre If one operand is a scalar, it is convertible to the container element type.
     * @note The result is a mask, not `bool`; do not use it directly as an `if` condition.
     * @note Dynamic masks allocate storage; allocation and comparison exceptions may propagate.
     */
    template <typename LTemplate, typename RTemplate>
    requires (Is_Internal_Enable_Single_Operation<LTemplate> ||
              Is_Internal_Enable_Single_Operation<RTemplate>)
    [[nodiscard]] constexpr auto operator<(LTemplate&& A, RTemplate&& B) {
        return Expression::Comparsion(std::forward<LTemplate>(A), std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a < b;
        });
    }
}