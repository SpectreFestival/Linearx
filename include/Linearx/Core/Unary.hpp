#pragma once

#include <Linearx/Core/Traits.hpp>

#include <type_traits>
#include <utility>

namespace linearx {
    /**
     * @brief Applies unary plus to a Linearx container.
     *
     * Unary plus is the identity operation. A const lvalue is copied; a rvalue is moved into the
     * result, avoiding an unnecessary element-wise pass.
     *
     * @tparam Container Vector, Matrix, or Tensor type.
     * @param value Container to copy or move.
     * @return A container with the same shape, dtype, and values.
     *
     * @pre `Container` is one of the supported Linearx container types.
     * @post The result owns independent storage for a const lvalue input.
     * @note This operator does not build an expression tree.
     */
    template <typename Container>
    requires (Is_Internal_Enable_Single_Operation<Container>)
    [[nodiscard]] constexpr auto operator+(Container&& value) {
        using Result = std::remove_cvref_t<Container>;
        return Result(std::forward<Container>(value));
    }

    /**
     * @brief Negates every element of a Linearx container.
     *
     * The result has the same shape and dtype as the input. A const lvalue is copied before the
     * element-wise negation; a rvalue is moved and negated in place.
     *
     * @tparam Container Vector, Matrix, or Tensor type.
     * @param value Container to negate.
     * @return A new container containing `-element` for every element.
     *
     * @pre The element type supports unary `-`.
     * @post The input is unchanged when passed as a const lvalue.
     * @note This operator does not build an expression tree.
     */
    template <typename Container>
    requires (Is_Internal_Enable_Single_Operation<Container>)
    [[nodiscard]] constexpr auto operator-(Container&& value) {
        using Result = std::remove_cvref_t<Container>;
        Result result(std::forward<Container>(value));
        for (auto& element: result) {
            element = -element;
        }
        return result;
    }

    /**
     * @brief Applies bitwise NOT to every element of an integral container.
     *
     * @tparam Container Vector, Matrix, or Tensor with an integral element type.
     * @param value Container to complement.
     * @return A new container containing the bitwise complement of every element.
     *
     * @pre `Container::Scalar` is an integral type.
     * @post The input is unchanged when passed as a const lvalue.
     * @note This operator does not build an expression tree.
     */
    template <typename Container>
    requires (Is_Internal_Enable_Single_Operation<Container>) &&
             (std::is_integral_v<typename std::remove_cvref_t<Container>::Scalar>)
    [[nodiscard]] constexpr auto operator~(Container&& value) {
        using Result = std::remove_cvref_t<Container>;
        Result result(std::forward<Container>(value));
        for (auto& element: result) {
            element = ~element;
        }
        return result;
    }
}