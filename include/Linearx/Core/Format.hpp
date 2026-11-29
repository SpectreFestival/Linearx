/***********************************************************************************
 * @file Format.hpp
 * @brief Text formatting for vectors, matrices and tensors.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <Linearx/Core/Vector.hpp>
#include <Linearx/Core/Matrix.hpp>
#include <Linearx/Core/Tensor.hpp>

#include <cstddef>

#include <algorithm>
#include <format>
#include <iostream>
#include <iterator>
#include <ostream>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace linearx {
    /**
     * @brief Parsed textual parts of one formatted element.
     *
     * The sign is stored separately so every column reserves a dedicated sign position. The
     * integer and fractional parts are used to align decimal points.
     */
    struct Internal_FormatCell {
        std::string Sign{};
        std::string Integer{};
        std::string Fraction{};
        bool HasDecimal{};
        bool HasExponent{};
    };

    /**
     * @brief Field widths used to render a group of formatted elements.
     */
    struct Internal_FormatWidths {
        std::size_t Integer{};
        std::size_t Fraction{};
        bool Decimal{};
    };

    /**
     * @brief Expands a scientific-notation magnitude into fixed-point integer/fraction parts.
     *
     * @param text Magnitude such as `1.1920929e-07`; the sign must already be removed.
     * @param integer Output integer digits.
     * @param fraction Output fractional digits.
     *
     * @note The output preserves all digits from the shortest source representation; no
     *       additional rounding is introduced.
     */
    inline void Internal_ExpandScientific(
            const std::string& text, std::string& integer, std::string& fraction) {
        const auto exponentPosition = text.find_first_of("eE");
        if (exponentPosition == std::string::npos) {
            integer = text;
            fraction.clear( );
            return;
        }

        std::string mantissa = text.substr(0, exponentPosition);
        const int exponent = std::stoi(text.substr(exponentPosition + 1));
        const auto dot = mantissa.find('.');

        int fractionalDigits = 0;
        if (dot != std::string::npos) {
            fractionalDigits = static_cast<int>(mantissa.size( ) - dot - 1);
            mantissa.erase(dot, 1);
        }

        if (mantissa.empty( )) {
            integer = "0";
            fraction.clear( );
            return;
        }

        const long long power = static_cast<long long>(exponent) - fractionalDigits;

        if (const long long point = static_cast<long long>(mantissa.size( )) + power; point <= 0) {
            integer = "0";
            fraction.assign(static_cast<std::size_t>(-point), '0');
            fraction += mantissa;
        } else if (point >= static_cast<long long>(mantissa.size( ))) {
            integer = mantissa;
            integer.append(static_cast<std::size_t>(
                                   point - static_cast<long long>(mantissa.size( ))),
                           '0');
            fraction.clear( );
        } else {
            integer = mantissa.substr(0, static_cast<std::size_t>(point));
            fraction = mantissa.substr(static_cast<std::size_t>(point));
        }
    }

    /**
     * @brief Splits the default textual representation of a value into sign/integer/fraction.
     *
     * @tparam T    Element type.
     * @param value Value to inspect.
     * @param spec  Element format specifier without surrounding braces.
     * @return Parsed cell. Nonnegative values use a leading space in the sign column.
     */
    template <typename T>
    [[nodiscard]] Internal_FormatCell Internal_MakeFormatCell(const T& value, const std::string_view spec = {}) {
        Internal_FormatCell cell;
        std::string formatString;
        if (spec.empty( )) {
            formatString = "{}";
        } else {
            formatString = "{:";
            formatString += spec;
            formatString += '}';
        }
        std::string text = std::vformat(formatString, std::make_format_args(value));

        if (!text.empty( ) && (text.front( ) == '-' || text.front( ) == '+')) {
            cell.Sign = std::string(1, text.front( ));
            text.erase(text.begin( ));
        } else {
            cell.Sign = " ";
        }

        if (text == "inf" || text == "nan") {
            cell.Integer = text;
            cell.HasExponent = true;
            return cell;
        }

        if (text.find_first_of("eE") != std::string::npos) {
            Internal_ExpandScientific(text, cell.Integer, cell.Fraction);
            cell.HasDecimal = !cell.Fraction.empty( );
            if (cell.Integer.empty( )) {
                cell.Integer = "0";
            }
            return cell;
        }

        if (const auto dot = text.find('.'); dot != std::string::npos) {
            cell.Integer = text.substr(0, dot);
            cell.Fraction = text.substr(dot + 1);
            cell.HasDecimal = true;
        } else {
            cell.Integer = text;
        }

        if (cell.Integer.empty( )) {
            cell.Integer = "0";
        }
        return cell;
    }

    /**
     * @brief Expands width information with one cell.
     *
     * @param widths Width accumulator.
     * @param cell   Cell to include.
     */
    template <typename>
    void Internal_UpdateFormatWidths(Internal_FormatWidths& widths, const Internal_FormatCell& cell) {
        widths.Integer = std::max(widths.Integer, cell.Integer.size( ));
        widths.Fraction = std::max(widths.Fraction, cell.Fraction.size( ));
        widths.Decimal = widths.Decimal || cell.HasDecimal;
    }

    /**
     * @brief Finalizes widths for a scalar type.
     *
     * Floating-point groups always reserve one fractional digit so values such as `1` and `3.5`
     * still align on a decimal point.
     *
     * @tparam T     Element type.
     * @param widths Width accumulator.
     */
    template <typename T>
    void Internal_FinalizeFormatWidths(Internal_FormatWidths& widths) {
        if constexpr (std::is_floating_point_v<T>) {
            widths.Fraction = std::max(widths.Fraction, std::size_t{1});
            widths.Decimal = true;
        }
    }

    /**
     * @brief Left-pads a string to a field width.
     */
    [[nodiscard]] inline std::string Internal_PadLeft(const std::string& text, const std::size_t width) {
        if (text.size( ) >= width) {
            return text;
        }
        return std::string(width - text.size( ), ' ') + text;
    }

    /**
     * @brief Renders one cell using common field widths.
     *
     * @param cell   Parsed cell.
     * @param widths Integer/fraction widths for the containing group.
     * @return Sign column plus a decimal-aligned numeric field.
     */
    [[nodiscard]] inline std::string Internal_RenderFormatCell(const Internal_FormatCell& cell, const Internal_FormatWidths& widths) {
        std::string result;
        result += cell.Sign;

        if (widths.Decimal && !cell.HasExponent) {
            result += Internal_PadLeft(cell.Integer, widths.Integer);
            result += '.';
            result += cell.Fraction;
            if (cell.Fraction.size( ) < widths.Fraction) {
                result.append(widths.Fraction - cell.Fraction.size( ), '0');
            }
        } else {
            std::string magnitude = cell.Integer;
            if (!cell.Fraction.empty( )) {
                magnitude += '.';
                magnitude += cell.Fraction;
            }
            const std::size_t numericWidth =
                    widths.Integer + (widths.Decimal ? widths.Fraction + 1 : 0);
            result += Internal_PadLeft(magnitude, numericWidth);
        }
        return result;
    }

    /**
     * @brief Formats a vector as `[e, e, ...]`.
     *
     * Elements reserve one sign column and are padded so their decimal points align.
     *
     * @tparam T     Element type.
     * @tparam N     Extent; `0` selects the run-time extent specialization.
     * @param vector Vector to format.
     * @param spec   Element format specifier without surrounding braces.
     * @return Bracketed elements separated by `", "`; `"[]"` when empty.
     *
     * @note Nonnegative values use a space in the sign column; negative values use `'-'`.
     * @note The result carries no trailing newline.
     */
    template <typename T, std::size_t N>
    [[nodiscard]] std::string Format(const Vector<T, N>& vector, const std::string_view spec = {}) {
        std::vector<Internal_FormatCell> cells;
        cells.reserve(vector.Size( ));
        for (std::size_t index = 0; index < vector.Size( ); ++index) {
            cells.push_back(Internal_MakeFormatCell(vector[index], spec));
        }

        Internal_FormatWidths widths;
        for (const auto& cell: cells) {
            Internal_UpdateFormatWidths<T>(widths, cell);
        }
        Internal_FinalizeFormatWidths<T>(widths);

        std::string result = "[";
        for (std::size_t index = 0; index < cells.size( ); ++index) {
            if (index != 0) {
                result += ", ";
            }
            result += Internal_RenderFormatCell(cells[index], widths);
        }
        result += ']';
        return result;
    }

    /**
     * @brief Formats a matrix as one bracketed logical row per line.
     *
     * Each logical column has its own sign column and decimal-aligned numeric width.
     *
     * @tparam T     Element type.
     * @tparam R     Row count; `0` selects the run-time extent specialization.
     * @tparam C     Column count; `0` selects the run-time extent specialization.
     * @tparam L     Storage layout; it never changes the displayed order.
     * @param matrix Matrix to format.
     * @param spec   Element format specifier without surrounding braces.
     * @return Rows separated by `"\n"`, each holding comma-separated elements; `"[]"` when empty.
     *
     * @note Elements are read through `operator()(row, col)`, so a column-major matrix is still
     *       displayed by logical row.
     * @note The result carries no trailing newline.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    [[nodiscard]] std::string Format(const Matrix<T, R, C, L>& matrix, const std::string_view spec = {}) {
        if (matrix.Rows( ) == 0 || matrix.Cols( ) == 0) {
            return "[]";
        }

        std::vector<std::vector<Internal_FormatCell>> cells(matrix.Rows( ));
        std::vector<Internal_FormatWidths> widths(matrix.Cols( ));

        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            cells[row].reserve(matrix.Cols( ));
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                cells[row].push_back(Internal_MakeFormatCell(matrix(row, col), spec));
                Internal_UpdateFormatWidths<T>(widths[col], cells[row].back( ));
            }
        }
        for (auto& width: widths) {
            Internal_FinalizeFormatWidths<T>(width);
        }

        std::string result;
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            if (row != 0) {
                result += '\n';
            }
            result += '[';
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                if (col != 0) {
                    result += ", ";
                }
                result += Internal_RenderFormatCell(cells[row][col], widths[col]);
            }
            result += ']';
        }
        return result;
    }

    /**
     * @brief Appends one nested slice of a tensor.
     *
     * @tparam T     Element type.
     * @tparam D     Extents, outermost axis first.
     * @param tensor Tensor holding the slice.
     * @param axis   Axis that the slice iterates; it is also the nesting depth.
     * @param offset Flat row-major offset of the slice start.
     * @param stride Distance between two consecutive sub-blocks along `axis`.
     * @param widths Common element field widths.
     * @param spec   Element format specifier without surrounding braces.
     * @param result Output string to append to.
     *
     * @pre `axis < tensor.Rank( )`
     * @pre `tensor.Extent(axis) > 0`
     * @note Recursion stops at the innermost axis.
     */
    template <typename T, std::size_t... D>
    void AppendTensorSlice(const Tensor<T, D...>& tensor,
                           const std::size_t axis,
                           const std::size_t offset,
                           const std::size_t stride,
                           const Internal_FormatWidths& widths,
                           const std::string_view spec,
                           std::string& result) {
        result += '[';
        std::ranges::for_each(std::views::iota(std::size_t{0}, tensor.Extent(axis)), [&] (const std::size_t index) {
            const std::size_t sliceRank = tensor.Rank( ) - axis;
            if (index != 0) {
                if (sliceRank == 1) {
                    result += ", ";
                } else {
                    result += ",\n";
                    if (sliceRank >= 3) {
                        result += '\n';
                    }
                    result.append(axis + 1, ' ');
                }
            }
            if (axis + 1 == tensor.Rank( )) {
                result += Internal_RenderFormatCell(
                                                    Internal_MakeFormatCell(tensor.Data( )[offset + index], spec), widths);
            } else {
                AppendTensorSlice(tensor, axis + 1, offset + index * stride,
                                  stride / tensor.Extent(axis + 1), widths, spec, result);
            }
        });
        result += ']';
    }

    /**
     * @brief Formats a tensor in nested-bracket style.
     *
     * All elements share one sign column layout and decimal-aligned numeric widths.
     *
     * @tparam T     Element type.
     * @tparam D     Extents, outermost axis first; a single `0` selects the run-time specialization.
     * @param tensor Tensor to format.
     * @param spec   Element format specifier without surrounding braces.
     * @return Nested brackets whose indentation equals the nesting depth; `"[]"` when any extent
     *         is zero or the rank is zero.
     *
     * @note The result carries no trailing newline.
     */
    template <typename T, std::size_t... D>
    [[nodiscard]] std::string Format(const Tensor<T, D...>& tensor,
                                     const std::string_view spec = {}) {
        if (tensor.Size( ) == 0) {
            return "[]";
        }

        Internal_FormatWidths widths;
        for (std::size_t index = 0; index < tensor.Size( ); ++index) {
            Internal_UpdateFormatWidths<T>(
                                           widths, Internal_MakeFormatCell(tensor.Data( )[index], spec));
        }
        Internal_FinalizeFormatWidths<T>(widths);

        std::string result;
        AppendTensorSlice(tensor, 0, 0, tensor.Size( ) / tensor.Extent(0), widths, spec, result);
        return result;
    }

    /**
     * @brief Writes a vector to a stream through `Format(Vector)`.
     *
     * @tparam T     Element type.
     * @tparam N     Extent; `0` selects the run-time extent specialization.
     * @param stream Destination stream.
     * @param vector Vector to write.
     * @return The destination stream.
     *
     * @note No newline is inserted and no stream state is changed.
     */
    template <typename T, std::size_t N>
    std::ostream& operator<<(std::ostream& stream, const Vector<T, N>& vector) {
        return stream << Format(vector);
    }

    /**
     * @brief Writes a matrix to a stream through `Format(Matrix)`.
     *
     * @tparam T     Element type.
     * @tparam R     Row count; `0` selects the run-time extent specialization.
     * @tparam C     Col count; `0` selects the run-time extent specialization.
     * @tparam L     Storage layout.
     * @param stream Destination stream.
     * @param matrix Matrix to write.
     * @return The destination stream.
     *
     * @note No newline is inserted and no stream state is changed.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    std::ostream& operator<<(std::ostream& stream, const Matrix<T, R, C, L>& matrix) {
        return stream << Format(matrix);
    }

    /**
     * @brief Writes a tensor to a stream through `Format(Tensor)`.
     *
     * @tparam T     Element type.
     * @tparam D     Extents, outermost axis first.
     * @param stream Destination stream.
     * @param tensor Tensor to write.
     * @return The destination stream.
     *
     * @note No newline is inserted and no stream state is changed.
     */
    template <typename T, std::size_t... D>
    std::ostream& operator<<(std::ostream& stream, const Tensor<T, D...>& tensor) {
        return stream << Format(tensor);
    }
}

namespace std {
    /**
     * @brief Formats a `linearx::Vector` through `linearx::Format`.
     *
     * @tparam T     Element type.
     * @tparam N     Extent; `0` selects the run-time extent specialization.
     * @tparam CharT Format character type; only `char` is supported.
     */
    template <typename T, std::size_t N, typename CharT>
    struct formatter<linearx::Vector<T, N>, CharT>: formatter<std::string, CharT> {
        static_assert(std::is_same_v<CharT, char>, "linearx::Vector formatting supports char only");

        /**
         * @brief Parses the element format specifier inside the outer braces.
         *
         * @tparam ParseContext Format parse context type.
         * @param context Parse context.
         * @return Iterator at the closing brace.
         */
        template <typename ParseContext>
        constexpr auto parse(ParseContext& context) {
            auto iterator = context.begin( );
            const auto end = context.end( );
            while (iterator != end && *iterator != '}') {
                Spec_.push_back(static_cast<char>(*iterator));
                ++iterator;
            }
            return iterator;
        }

        /**
         * @brief Writes the formatted vector into a format context.
         *
         * @tparam FormatContext Format context type.
         * @param vector         Vector to format.
         * @param context        Destination context.
         * @return Iterator past the last written character.
         */
        template <typename FormatContext>
        auto format(const linearx::Vector<T, N>& vector, FormatContext& context) const {
            return formatter<std::string, CharT>::format(linearx::Format(vector, Spec_), context);
        }

    private:
        std::string Spec_{};
    };

    /**
     * @brief Formats a `linearx::Matrix` through `linearx::Format`.
     *
     * @tparam T     Element type.
     * @tparam R     Row count; `0` selects the run-time extent specialization.
     * @tparam C     Column count; `0` selects the run-time extent specialization.
     * @tparam L     Storage layout.
     * @tparam CharT Format character type; only `char` is supported.
     */
    template <typename T, std::size_t R, std::size_t C, linearx::Layout L, typename CharT>
    struct formatter<linearx::Matrix<T, R, C, L>, CharT>: formatter<std::string, CharT> {
        static_assert(std::is_same_v<CharT, char>, "linearx::Matrix formatting supports char only");

        /**
         * @brief Parses the element format specifier inside the outer braces.
         *
         * @tparam ParseContext Format parse context type.
         * @param context       Parse context.
         * @return Iterator at the closing brace.
         */
        template <typename ParseContext>
        constexpr auto parse(ParseContext& context) {
            auto iterator = context.begin( );
            const auto end = context.end( );
            while (iterator != end && *iterator != '}') {
                Spec_.push_back(static_cast<char>(*iterator));
                ++iterator;
            }
            return iterator;
        }

        /**
         * @brief Writes the formatted matrix into a format context.
         *
         * @tparam FormatContext Format context type.
         * @param matrix         Matrix to format.
         * @param context        Destination context.
         * @return Iterator past the last written character.
         */
        template <typename FormatContext>
        auto format(const linearx::Matrix<T, R, C, L>& matrix, FormatContext& context) const {
            return formatter<std::string, CharT>::format(linearx::Format(matrix, Spec_), context);
        }

    private:
        std::string Spec_{};
    };

    /**
     * @brief Formats a `linearx::Tensor` through `linearx::Format`.
     *
     * @tparam T     Element type.
     * @tparam D     Extents, outermost axis first.
     * @tparam CharT Format character type; only `char` is supported.
     */
    template <typename T, std::size_t... D, typename CharT>
    struct formatter<linearx::Tensor<T, D...>, CharT>: formatter<std::string, CharT> {
        static_assert(std::is_same_v<CharT, char>, "linearx::Tensor formatting supports char only");

        /**
         * @brief Parses the element format specifier inside the outer braces.
         *
         * @tparam ParseContext Format parse context type.
         * @param context       Parse context.
         * @return Iterator at the closing brace.
         */
        template <typename ParseContext>
        constexpr auto parse(ParseContext& context) {
            auto iterator = context.begin( );
            const auto end = context.end( );
            while (iterator != end && *iterator != '}') {
                Spec_.push_back(static_cast<char>(*iterator));
                ++iterator;
            }
            return iterator;
        }

        /**
         * @brief Writes the formatted tensor into a format context.
         *
         * @tparam FormatContext Format context type.
         * @param tensor         Tensor to format.
         * @param context        Destination context.
         * @return Iterator past the last written character.
         */
        template <typename FormatContext>
        auto format(const linearx::Tensor<T, D...>& tensor, FormatContext& context) const {
            return formatter<std::string, CharT>::format(linearx::Format(tensor, Spec_), context);
        }

    private:
        std::string Spec_{};
    };
}