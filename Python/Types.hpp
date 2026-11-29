/***********************************************************************************
 * @file Types.hpp
 * @brief Runtime scalar tags shared by the PyLinearx binding layer.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <cstdint>
#include <string_view>
#include <type_traits>
#include <variant>

namespace linearx::python {
    /**
     * @brief Runtime scalar tag used by the Python binding layer.
     *
     * `SS` means signed scalar, `SU` unsigned scalar, `SSFloat` single-precision float and
     * `SDFloat` double-precision float. The digits are the bit width.
     */
    enum class DType : std::uint8_t {
        SSInt08 = 0,
        SSInt16 = 1,
        SSInt32 = 2,
        SSInt64 = 3,
        SUInt08 = 4,
        SUInt16 = 5,
        SUInt32 = 6,
        SUInt64 = 7,
        SSFloat = 8,
        SDFloat = 9
    };

    using SSInt08 = std::int8_t;
    using SSInt16 = std::int16_t;
    using SSInt32 = std::int32_t;
    using SSInt64 = std::int64_t;
    using SUInt08 = std::uint8_t;
    using SUInt16 = std::uint16_t;
    using SUInt32 = std::uint32_t;
    using SUInt64 = std::uint64_t;
    using SSFloat = float;
    using SDFloat = double;

    /**
     * @brief Owning runtime scalar value used between the Python and typed layers.
     */
    using Scalar = std::variant<SSInt08,
                                SSInt16,
                                SSInt32,
                                SSInt64,
                                SUInt08,
                                SUInt16,
                                SUInt32,
                                SUInt64,
                                SSFloat,
                                SDFloat>;

    /**
     * @brief Returns the canonical Python-visible name of a runtime dtype.
     *
     * @param dtype Runtime dtype tag.
     * @return Stable string name such as `"SSInt08"` or `"SDFloat"`.
     *
     * @pre `dtype` contains one of the supported enumerators.
     * @post The input value is not modified.
     */
    [[nodiscard]] constexpr std::string_view DTypeName(const DType dtype) noexcept {
        switch (dtype) {
            case DType::SSInt08: return "SSInt08";
            case DType::SSInt16: return "SSInt16";
            case DType::SSInt32: return "SSInt32";
            case DType::SSInt64: return "SSInt64";
            case DType::SUInt08: return "SUInt08";
            case DType::SUInt16: return "SUInt16";
            case DType::SUInt32: return "SUInt32";
            case DType::SUInt64: return "SUInt64";
            case DType::SSFloat: return "SSFloat";
            case DType::SDFloat: return "SDFloat";
        }
        return "SDFloat";
    }

    /**
     * @brief Maps a concrete C++ scalar type to its runtime DType tag.
     *
     * @tparam T Supported scalar type.
     * @return Matching runtime dtype tag.
     *
     * @pre `T` must be one of the SS/SU/SSFloat/SDFloat scalar aliases.
     * @post No state is modified.
     */
    template <typename T>
    [[nodiscard]] constexpr DType DTypeOf( ) noexcept {
        if constexpr (std::is_same_v<T, SSInt08>) {
            return DType::SSInt08;
        } else if constexpr (std::is_same_v<T, SSInt16>) {
            return DType::SSInt16;
        } else if constexpr (std::is_same_v<T, SSInt32>) {
            return DType::SSInt32;
        } else if constexpr (std::is_same_v<T, SSInt64>) {
            return DType::SSInt64;
        } else if constexpr (std::is_same_v<T, SUInt08>) {
            return DType::SUInt08;
        } else if constexpr (std::is_same_v<T, SUInt16>) {
            return DType::SUInt16;
        } else if constexpr (std::is_same_v<T, SUInt32>) {
            return DType::SUInt32;
        } else if constexpr (std::is_same_v<T, SUInt64>) {
            return DType::SUInt64;
        } else if constexpr (std::is_same_v<T, SSFloat>) {
            return DType::SSFloat;
        } else {
            static_assert(std::is_same_v<T, SDFloat>, "Unsupported Linearx Python scalar type");
            return DType::SDFloat;
        }
    }

    /**
     * @brief Converts an internal scalar variant to a concrete scalar type.
     *
     * @tparam T Destination scalar type.
     * @param value Source runtime scalar.
     * @return Value converted with `static_cast<T>`.
     *
     * @pre The variant currently holds one of the supported scalar alternatives.
     * @post The source variant is not modified.
     */
    template <typename T>
    [[nodiscard]] T ScalarCast(const Scalar& value) noexcept {
        return std::visit([](const auto item) {
            return static_cast<T>(item);
        }, value);
    }
}