/***********************************************************************************
 * @file Assignment.hpp
 * @brief Compound assignment operators for Linearx containers.
 *
 * Provides implementations of `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=` and `^=`.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <Linearx/Core/Traits.hpp>
#include <Linearx/Core/Expression.hpp>

namespace linearx {
    /**
     * @brief Element-wise compound addition: `A += B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to
     *         `LTemplate::Scalar`.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator+=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a + b;
        });
    }

    /**
     * @brief Element-wise compound subtraction: `A -= B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to
     *         `LTemplate::Scalar`.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator-=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a - b;
        });
    }

    /**
     * @brief Element-wise compound multiplication: `A *= B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to
     *         `LTemplate::Scalar`.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator*=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a * b;
        });
    }

    /**
     * @brief Element-wise compound division: `A /= B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container.
     * @tparam RTemplate Right operand type; a Linearx container or a scalar convertible to
     *         `LTemplate::Scalar`.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @pre Every divisor element is non-zero; a scalar divisor must be non-zero.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator/=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a / b;
        });
    }

    /**
     * @brief Element-wise compound remainder: `A %= B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container with an integral
     *         element type.
     * @tparam RTemplate Right operand type; a Linearx container or an integral scalar.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @pre The element type supports `%`; every divisor element is non-zero.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator%=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a % b;
        });
    }

    /**
     * @brief Element-wise compound bitwise AND: `A &= B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container with an integral
     *         element type.
     * @tparam RTemplate Right operand type; a Linearx container or an integral scalar.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @pre The element type and any scalar operand are integral or enum and support `&`.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator&=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a & b;
        });
    }

    /**
     * @brief Element-wise compound bitwise OR: `A |= B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container with an integral
     *         element type.
     * @tparam RTemplate Right operand type; a Linearx container or an integral scalar.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @pre The element type and any scalar operand are integral or enum and support `|`.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator|=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a | b;
        });
    }

    /**
     * @brief Element-wise compound bitwise XOR: `A ^= B`.
     *
     * @tparam LTemplate Destination container type; must be a Linearx container with an integral
     *         element type.
     * @tparam RTemplate Right operand type; a Linearx container or an integral scalar.
     * @param[in,out] A Destination container.
     * @param[in] B Right operand; container or scalar.
     * @return Reference to `A`.
     *
     * @pre If `B` is a container, it has the same underlying type, size and shape as `A`.
     * @pre `A` is a non-const lvalue.
     * @pre The element type and any scalar operand are integral or enum and support `^`.
     * @note `A` and `B` may alias; self-assignment is supported.
     * @note Performs no allocation.
     * @note Shape errors from `Verify` and element operations propagate.
     * @note The loop uses an `int` induction variable; `A.Size( )` must fit in `int`.
     */
    template <typename LTemplate, typename RTemplate>
    constexpr auto& operator^=(LTemplate& A, RTemplate&& B) {
        return Expression::Assignment(A, std::forward<RTemplate>(B), [] (const auto a, const auto b) {
            return a ^ b;
        });
    }
}