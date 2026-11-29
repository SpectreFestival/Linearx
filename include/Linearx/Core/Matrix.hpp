/***********************************************************************************
 * @file Matrix.hpp
 * @brief Dense matrix with compile-time extents or run-time extents.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <random>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace linearx {
    /**
     * @enum Layout
     * @brief Storage order of a matrix.
     */
    enum class Layout : std::uint32_t {
        RowMajor = 0x0000FFFFU,
        ColMajor = 0xFFFF0000U,
    };

    /**
     * @brief Dense matrix of `R` rows and `C` columns.
     *
     * @tparam T Element type.
     * @tparam R Row count; `0` selects the run-time extents specialization.
     * @tparam C Col count; `0` selects the run-time extents specialization.
     * @tparam L Storage order; column major by default.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L = Layout::ColMajor>
    class Matrix;

    /**
     * @brief Tag that names the logical row order of constructor arguments.
     *
     * @note Untagged construction already assumes logical row order; the tag exists so a call site
     *       can state the order instead of relying on the default.
     */
    class RowInitializer{};

    /**
     * @brief Tag that names the logical column order of constructor arguments.
     */
    class ColInitializer{};

    /**
     * @brief Tag that names the storage order of constructor arguments.
     *
     * @note Values tagged this way are copied without reordering, so the caller must already provide
     *       them in the order implied by `L`.
     */
    class NativeInitializer{};
}

template <typename T, std::size_t R, std::size_t C, linearx::Layout L>
class linearx::Matrix {
public:
    static_assert(R != 0, "Row of linearx::Matrix<T, R, C, L> must be greater than zero");
    static_assert(C != 0, "Col of linearx::Matrix<T, R, C, L> must be greater than zero");

    using Scalar                    = T;
    using value_type                = T;
    using pointer                   = T*;
    using const_pointer             = const T*;
    using reference                 = T&;
    using const_reference           = const T&;
    using iterator                  = T*;
    using const_iterator            = const T*;
    using reverse_iterator          = std::reverse_iterator<iterator>;
    using const_reverse_iterator    = std::reverse_iterator<const_iterator>;

    /**
     * @brief Builds a matrix from values given in logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static constexpr Matrix From(Args&&... arguments) noexcept {
        return Matrix(std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix from an initializer list given in logical row order.
     *
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static constexpr Matrix From(const std::initializer_list<T> arguments) noexcept {
        return Matrix(arguments);
    }

    /**
     * @brief Builds a matrix from a span given in logical row order.
     *
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static constexpr Matrix From(const std::span<T, R * C> arguments) noexcept {
        return Matrix(arguments);
    }

    /**
     * @brief Builds a matrix from values given in logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static constexpr Matrix FromRows(Args&&... arguments) noexcept {
        return Matrix(RowInitializer{}, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix from an initializer list given in logical row order.
     *
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static constexpr Matrix FromRows(const std::initializer_list<T> arguments) noexcept {
        return Matrix(RowInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix from a span given in logical row order.
     *
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static constexpr Matrix FromRows(const std::span<T, R * C> arguments) noexcept {
        return Matrix(RowInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix from values given in logical column order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static constexpr Matrix FromCols(Args&&... arguments) noexcept {
        return Matrix(ColInitializer{}, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix from an initializer list given in logical column order.
     *
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static constexpr Matrix FromCols(const std::initializer_list<T> arguments) noexcept {
        return Matrix(ColInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix from a span given in logical column order.
     *
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static constexpr Matrix FromCols(const std::span<T, R * C> arguments) noexcept {
        return Matrix(ColInitializer{}, arguments);
    }

    /**
     * @brief Default constructor.
     *
     * @post Every element is value-initialized.
     */
    constexpr Matrix( ) noexcept = default;

    /**
     * @brief Constructs a matrix from values given in logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Matrix(Args&&... arguments) noexcept
        : Matrix(std::bool_constant<false>{}, std::forward_as_tuple(arguments...), std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from an initializer list in logical row order.
     *
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::initializer_list<T> arguments) noexcept
        : Matrix(arguments.begin( ), arguments.size( ), std::bool_constant<false>{}, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from a span in logical row order.
     *
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr explicit Matrix(const std::span<T, R * C> arguments) noexcept
        : Matrix(arguments.data( ), arguments.size( ), std::bool_constant<false>{}, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from values tagged as logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Matrix(const RowInitializer&, Args&&... arguments) noexcept
        : Matrix(std::bool_constant<false>{}, std::forward_as_tuple(arguments...), std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from an initializer list tagged as logical row order.
     *
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const RowInitializer&, const std::initializer_list<T> arguments) noexcept
        : Matrix(arguments.begin( ), arguments.size( ), std::bool_constant<false>{}, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from a span tagged as logical row order.
     *
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const RowInitializer&, const std::span<T, R * C> arguments) noexcept
        : Matrix(arguments.data( ), arguments.size( ), std::bool_constant<false>{}, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from values tagged as logical column order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical column order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Matrix(const ColInitializer&, Args&&... arguments) noexcept
        : Matrix(std::bool_constant<true>{}, std::forward_as_tuple(arguments...), std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from an initializer list tagged as logical column order.
     *
     * @param arguments Values in logical column order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const ColInitializer&, const std::initializer_list<T> arguments) noexcept
        : Matrix(arguments.begin( ), arguments.size( ), std::bool_constant<true>{}, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from a span tagged as logical column order.
     *
     * @param arguments Values in logical column order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const ColInitializer&, const std::span<T, R * C> arguments) noexcept
        : Matrix(arguments.data( ), arguments.size( ), std::bool_constant<true>{}, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from values already in storage order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in storage order.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Matrix(const NativeInitializer&, Args&&... arguments) noexcept
        : m_Data{static_cast<T>(std::forward<Args>(arguments))...} {}

    /**
     * @brief Constructs a matrix from an initializer list already in storage order.
     *
     * @param arguments Values in storage order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const NativeInitializer&, const std::initializer_list<T> arguments) noexcept {
        std::ranges::copy_n(arguments.begin( ), std::min(R * C, arguments.size( )), m_Data);
    }

    /**
     * @brief Constructs a matrix from a span already in storage order.
     *
     * @param arguments Values in storage order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const NativeInitializer&, const std::span<T, R * C> arguments) noexcept {
        std::ranges::copy_n(arguments.begin( ), std::min(R * C, arguments.size( )), m_Data);
    }

    /**
     * @brief Constructs a matrix from values whose order is chosen at run time.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param layout Order of `arguments`; `ColMajor` means logical column order.
     * @param arguments Values in the order named by `layout`.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Matrix(const Layout& layout, Args&&... arguments) noexcept
        : Matrix(layout, std::array<T, sizeof...(Args)>{static_cast<T>(std::forward<Args>(arguments))...}, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from an initializer list whose order is chosen at run time.
     *
     * @param layout Order of `arguments`; `ColMajor` means logical column order.
     * @param arguments Values in the order named by `layout`.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const Layout& layout, const std::initializer_list<T> arguments) noexcept
        : Matrix(arguments.begin( ), arguments.size( ), layout, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Constructs a matrix from a span whose order is chosen at run time.
     *
     * @param layout Order of `arguments`; `ColMajor` means logical column order.
     * @param arguments Values in the order named by `layout`.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const Layout& layout, const std::span<T, R * C> arguments) noexcept
        : Matrix(arguments.data( ), arguments.size( ), layout, std::make_index_sequence<R * C>{}) {}

    /**
     * @brief Returns the element count.
     *
     * @return `R * C`.
     */
    [[nodiscard]] static consteval std::size_t Size( ) noexcept {
        return R * C;
    }

    /**
     * @brief Returns the element count the matrix can hold.
     *
     * @return `R * C`, identical to `Size( )`.
     */
    [[nodiscard]] static consteval std::size_t Capacity( ) noexcept {
        return R * C;
    }

    /**
     * @brief Reports whether the matrix holds no elements.
     *
     * @return Always `false`, because both extents are greater than zero.
     */
    [[nodiscard]] static consteval bool Empty( ) noexcept {
        return false;
    }

    /**
     * @brief Returns the number of rows.
     *
     * @return `R`.
     */
    [[nodiscard]] static consteval std::size_t Rows( ) noexcept {
        return R;
    }

    /**
     * @brief Returns the number of columns.
     *
     * @return `C`.
     */
    [[nodiscard]] static consteval std::size_t Cols( ) noexcept {
        return C;
    }

    /**
     * @brief Returns the extents as a `(rows, cols)` pair.
     *
     * @return Tuple holding `R` followed by `C`.
     */
    [[nodiscard]] static consteval std::tuple<std::size_t, std::size_t> Shape( ) noexcept {
        return std::tuple{R, C};
    }

    /**
     * @brief Returns a reference to an element in logical addressing.
     *
     * @param rowIndex Row of the element.
     * @param colIndex Col of the element.
     * @return Reference to the element.
     *
     * @pre `rowIndex < R`
     * @pre `colIndex < C`
     */
    [[nodiscard]] constexpr T& operator()(const std::size_t rowIndex, const std::size_t colIndex) noexcept {
        return m_Data[StorageIndex(rowIndex, colIndex)];
    }

    /**
     * @brief Returns a const reference to an element in logical addressing.
     *
     * @param rowIndex Row of the element.
     * @param colIndex Col of the element.
     * @return Const reference to the element.
     *
     * @pre `rowIndex < R`
     * @pre `colIndex < C`
     */
    [[nodiscard]] constexpr const T& operator()(const std::size_t rowIndex, const std::size_t colIndex) const noexcept {
        return m_Data[StorageIndex(rowIndex, colIndex)];
    }

    /**
     * @brief Returns a pointer to the first element in storage order.
     *
     * @return Pointer to the storage; valid for `Size( )` consecutive elements.
     */
    [[nodiscard]] constexpr T* Data( ) noexcept {
        return std::addressof(m_Data[0]);
    }

    /**
     * @brief Returns a const pointer to the first element in storage order.
     *
     * @return Const pointer to the storage; valid for `Size( )` consecutive elements.
     */
    [[nodiscard]] constexpr const T* Data( ) const noexcept {
        return std::addressof(m_Data[0]);
    }

    /**
     * @brief Returns an iterator to the first stored element.
     *
     * @return Iterator to storage position 0.
     *
     * @note Traversal follows layout `L`, not logical row order: on a column-major matrix the
     *       range visits column 0 top to bottom, then column 1, and so on.
     */
    [[nodiscard]] constexpr iterator begin( ) noexcept {
        return m_Data;
    }

    /**
     * @brief Returns an iterator one past the last stored element.
     *
     * @return Iterator to storage position `Size( )`.
     */
    [[nodiscard]] constexpr iterator end( ) noexcept {
        return m_Data + (R * C);
    }

    /**
     * @brief Returns a const iterator to the first stored element.
     *
     * @return Const iterator to storage position 0.
     *
     * @note Traversal follows layout `L`, not logical row order.
     */
    [[nodiscard]] constexpr const_iterator begin( ) const noexcept {
        return m_Data;
    }

    /**
     * @brief Returns a const iterator one past the last stored element.
     *
     * @return Const iterator to storage position `Size( )`.
     */
    [[nodiscard]] constexpr const_iterator end( ) const noexcept {
        return m_Data + (R * C);
    }

    /**
     * @brief Returns a const iterator to the first stored element.
     *
     * @return Const iterator to storage position 0.
     */
    [[nodiscard]] constexpr const_iterator cbegin( ) const noexcept {
        return m_Data;
    }

    /**
     * @brief Returns a const iterator one past the last stored element.
     *
     * @return Const iterator to storage position `Size( )`.
     */
    [[nodiscard]] constexpr const_iterator cend( ) const noexcept {
        return m_Data + (R * C);
    }

    /**
     * @brief Returns a reverse iterator to the last stored element.
     *
     * @return Reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr reverse_iterator rbegin( ) noexcept {
        return m_Data + (R * C);
    }

    /**
     * @brief Returns a reverse iterator one before the first stored element.
     *
     * @return Reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr reverse_iterator rend( ) noexcept {
        return m_Data;
    }

    /**
     * @brief Returns a reverse iterator to the last stored element.
     *
     * @return Reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator rbegin( ) const noexcept {
        return m_Data + (R * C);
    }

    /**
     * @brief Returns a reverse iterator one before the first stored element.
     *
     * @return Reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator rend( ) const noexcept {
        return m_Data;
    }

    /**
     * @brief Returns a const reverse iterator to the last stored element.
     *
     * @return Const reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator crbegin( ) const noexcept {
        return m_Data + (R * C);
    }

    /**
     * @brief Returns a const reverse iterator one before the first stored element.
     *
     * @return Const reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator crend( ) const noexcept {
        return m_Data;
    }

    /**
     * @brief Creates a matrix whose elements are all one.
     *
     * @return Matrix with every element set to `T{1}`.
     */
    [[nodiscard]] static constexpr Matrix Ones( ) noexcept {
        Matrix result{};
        std::fill(result.begin( ), result.end( ), T{1});
        return result;
    }

    /**
     * @brief Creates a matrix whose elements are all zero.
     *
     * @return Value-initialized matrix.
     */
    [[nodiscard]] static constexpr Matrix Zeros( ) noexcept {
        return Matrix{};
    }

    /**
     * @brief Creates an identity matrix.
     *
     * @return Square matrix with ones on the main diagonal and zeros elsewhere.
     *
     * @note Available only when `R == C`.
     */
    [[nodiscard]] static constexpr Matrix Identity( ) noexcept requires (R == C) {
        Matrix result{};
        std::ranges::for_each(std::views::iota(std::size_t{0}, R), [&result](const std::size_t index) {
            result(index, index) = T{1};
        });
        return result;
    }

    /**
     * @brief Creates a matrix filled with random values.
     *
     * @return Matrix sampled from the default distribution with the default engine.
     *
     * @note `bool` uses a binomial distribution; integral types use `[0, 1]`; floating types
     *       use `[0, 1)`.
     */
    [[nodiscard]] static Matrix Randn( ) {
        Matrix result{};
        std::generate(result.begin( ), result.end( ), [ ] { return SampleDefault(DefaultEngine( )); });
        return result;
    }

    /**
     * @brief Creates a matrix filled with random values in a range.
     *
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Matrix sampled uniformly.
     *
     * @pre `minimum <= maximum`
     * @note Integral and `bool` elements use a closed interval; floating elements use
     *       `[minimum, maximum)`.
     * @note `bool` samples `binomial(maximum - minimum, 0.5)` and offsets it by `minimum`.
     */
    [[nodiscard]] static Matrix Randn(const T& minimum, const T& maximum) {
        Matrix result{};
        std::generate(result.begin( ), result.end( ), [&minimum, &maximum] { return SampleRange(DefaultEngine( ), minimum, maximum); });
        return result;
    }

    /**
     * @brief Creates a matrix filled with random values from a caller-supplied generator.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param generator Generator to draw from.
     * @return Matrix sampled from the default distribution.
     */
    template <typename Generator>
    requires std::uniform_random_bit_generator<std::remove_cvref_t<Generator>>
    [[nodiscard]] static Matrix Randn(Generator&& generator) {
        Matrix result{};
        std::generate(result.begin( ), result.end( ), [&generator] { return SampleDefault(generator); });
        return result;
    }

    /**
     * @brief Creates a value-initialized matrix with the same shape.
     *
     * @return Matrix of the same extents whose elements are `T{}`.
     */
    [[nodiscard]] constexpr Matrix Like( ) const noexcept {
        return Matrix{};
    }

    /**
     * @brief Creates an independent copy of this matrix.
     *
     * @return Deep copy of the matrix.
     */
    [[nodiscard]] constexpr Matrix Clone( ) const {
        return *this;
    }

    /**
     * @brief Returns a writable view over a contiguous range of stored elements.
     *
     * @param beginOffset First element of the view.
     * @param endOffset One past the last element; a negative value counts back from the end, and
     *                  `0` means the end.
     * @return View over `[beginOffset, endOffset)` in storage order; bounds are clamped and an
     *         empty view is returned when the range is empty.
     *
     * @note On a column-major matrix the storage order is not logical row order.
     * @note The view remains valid only while this matrix is alive and not resized.
     */
    [[nodiscard]] constexpr std::span<T> Span(const std::size_t beginOffset = 0, const std::ptrdiff_t endOffset = 0) noexcept {
        const std::size_t size = Size( );
        const std::size_t begin = std::min(beginOffset, size);
        const std::size_t end = SpanEnd(size, endOffset);
        if (begin >= end) {
            return std::span<T>{};
        }
        return std::span<T>{Data( ) + begin, end - begin};
    }

    /**
     * @brief Returns a read-only view over a contiguous range of stored elements.
     *
     * @param beginOffset First element of the view.
     * @param endOffset One past the last element; a negative value counts back from the end, and
     *                  `0` means the end.
     * @return View over `[beginOffset, endOffset)` in storage order; bounds are clamped.
     *
     * @note On a column-major matrix the storage order is not logical row order.
     * @note The view remains valid only while this matrix is alive and not resized.
     */
    [[nodiscard]] constexpr std::span<const T> Span(const std::size_t beginOffset = 0, const std::ptrdiff_t endOffset = 0) const noexcept {
        const std::size_t size = Size( );
        const std::size_t begin = std::min(beginOffset, size);
        const std::size_t end = SpanEnd(size, endOffset);
        if (begin >= end) {
            return std::span<const T>{};
        }
        return std::span<const T>{Data( ) + begin, end - begin};
    }

private:
    /**
     * @brief Maps an end offset to an absolute element offset.
     *
     * @param size Number of stored elements.
     * @param endOffset One past the last element; a negative value counts back from the end.
     * @return Clamped absolute end offset in `[0, size]`.
     */
    [[nodiscard]] static constexpr std::size_t SpanEnd(const std::size_t size, const std::ptrdiff_t endOffset) noexcept {
        if (endOffset < 0) {
            const std::size_t tail = static_cast<std::size_t>(-(endOffset + 1)) + 1;
            return size - std::min(tail, size);
        }
        if (endOffset == 0) {
            return size;
        }
        return std::min(static_cast<std::size_t>(endOffset), size);
    }

    /**
     * @brief Returns the thread-local default random engine.
     *
     * @return Mersenne Twister engine seeded once per thread.
     */
    [[nodiscard]] static std::mt19937& DefaultEngine( ) {
        thread_local std::mt19937 engine{std::random_device{}( )};
        return engine;
    }

    /**
     * @brief Samples one value from the default distribution.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param generator Generator to draw from.
     * @return Sampled value.
     */
    template <typename Generator>
    [[nodiscard]] static T SampleDefault(Generator& generator) {
        if constexpr (!std::is_arithmetic_v<T>) {
            static_assert(std::is_arithmetic_v<T>, "linearx::Matrix Randn requires an arithmetic element type");
            return T{};
        } else if constexpr (std::is_same_v<T, bool>) {
            std::binomial_distribution distribution{1, 0.5};
            return static_cast<T>(distribution(generator));
        } else if constexpr (std::is_integral_v<T>) {
            std::uniform_int_distribution<T> distribution{0, 1};
            return distribution(generator);
        } else {
            std::uniform_real_distribution<T> distribution{0, 1};
            return distribution(generator);
        }
    }

    /**
     * @brief Samples one value uniformly from a range.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param generator Generator to draw from.
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Sampled value.
     *
     * @pre `minimum <= maximum`
     */
    template <typename Generator>
    [[nodiscard]] static T SampleRange(Generator& generator, const T& minimum, const T& maximum) {
        if constexpr (!std::is_arithmetic_v<T>) {
            static_assert(std::is_arithmetic_v<T>, "linearx::Matrix Randn requires an arithmetic element type");
            return T{};
        } else if constexpr (std::is_same_v<T, bool>) {
            std::binomial_distribution distribution{static_cast<int>(maximum) - static_cast<int>(minimum), 0.5};
            return static_cast<T>(static_cast<int>(minimum) + distribution(generator));
        } else if constexpr (std::is_integral_v<T>) {
            std::uniform_int_distribution<T> distribution{minimum, maximum};
            return distribution(generator);
        } else {
            std::uniform_real_distribution<T> distribution{minimum, maximum};
            return distribution(generator);
        }
    }

    /**
     * @brief Maps logical coordinates to a storage offset.
     *
     * @param rowIndex Row of the element.
     * @param colIndex Col of the element.
     * @return Storage offset under layout `L`.
     */
    static constexpr std::size_t StorageIndex(const std::size_t rowIndex, const std::size_t colIndex) noexcept {
        if constexpr (L == Layout::RowMajor) {
            return rowIndex * C + colIndex;
        } else {
            return colIndex * R + rowIndex;
        }
    }

    /**
     * @brief Maps a storage offset to an input position.
     *
     * @tparam S Storage offset.
     * @tparam ColInput Whether the input is in logical column order.
     * @return Position of the value that belongs at offset `S`.
     */
    template <std::size_t S, bool ColInput>
    static constexpr std::size_t InputIndex( ) noexcept {
        if constexpr (L == Layout::RowMajor) {
            if constexpr (ColInput) {
                return (S % C) * R + (S / C);
            } else {
                return S;
            }
        } else {
            if constexpr (ColInput) {
                return S;
            } else {
                return (S % R) * C + (S / R);
            }
        }
    }

    /**
     * @brief Returns one value from a tuple, or `T{}` when the index is past the end.
     *
     * @tparam Index Position to read.
     * @tparam Tuple Tuple of forwarded values.
     * @param values Values to read from.
     * @return The value at `Index`, or `T{}` when absent.
     */
    template <std::size_t Index, typename Tuple>
    static constexpr T Pick(Tuple&& values) noexcept {
        if constexpr (Index < std::tuple_size_v<std::remove_reference_t<Tuple>>) {
            return static_cast<T>(std::get<Index>(std::forward<Tuple>(values)));
        } else {
            return T{};
        }
    }

    /**
     * @brief Returns one value from a buffer, or `T{}` when the index is out of range.
     *
     * @param values Source buffer.
     * @param count Number of readable elements.
     * @param index Position to read.
     * @return The value at `index`, or `T{}` when absent.
     */
    static constexpr T Element(const T* values, const std::size_t count, const std::size_t index) noexcept {
        return index < count ? values[index] : T{};
    }

    /**
     * @brief Constructs the storage from a tuple in the given order.
     *
     * @tparam ColInput Whether the tuple holds logical column order.
     * @tparam Tuple Tuple of forwarded values.
     * @tparam S Storage offsets.
     * @param values Values to read from.
     */
    template <bool ColInput, typename Tuple, std::size_t... S>
    constexpr Matrix(std::bool_constant<ColInput>, Tuple&& values, std::index_sequence<S...>) noexcept
        : m_Data{Pick<InputIndex<S, ColInput>( )>(std::forward<Tuple>(values))...} {}

    /**
     * @brief Constructs the storage from a buffer in the given order.
     *
     * @tparam ColInput Whether the buffer holds logical column order.
     * @tparam S Storage offsets.
     * @param values Source buffer.
     * @param count Number of readable elements.
     */
    template <bool ColInput, std::size_t... S>
    constexpr Matrix(const T* values, const std::size_t count, std::bool_constant<ColInput>, std::index_sequence<S...>) noexcept
        : m_Data{Element(values, count, InputIndex<S, ColInput>( ))...} {}

    /**
     * @brief Constructs the storage from an array in the run-time chosen order.
     *
     * @tparam Array Array-like value source.
     * @tparam S Storage offsets.
     * @param layout Order of `values`.
     * @param values Source values.
     */
    template <typename Array, std::size_t... S>
    constexpr Matrix(const Layout& layout, const Array& values, std::index_sequence<S...>) noexcept
        : m_Data{
            Element(values.data( ), values.size( ), layout == Layout::ColMajor
                                                    ? InputIndex<S, true>( )
                                                    : InputIndex<S, false>( ))...
        } {}

    /**
     * @brief Constructs the storage from a buffer in the run-time chosen order.
     *
     * @tparam S Storage offsets.
     * @param values Source buffer.
     * @param count Number of readable elements.
     * @param layout Order of `values`.
     */
    template <std::size_t... S>
    constexpr Matrix(const T* values, const std::size_t count, const Layout& layout, std::index_sequence<S...>) noexcept
        : m_Data{
            Element(values, count, layout == Layout::ColMajor
                                   ? InputIndex<S, true>( )
                                   : InputIndex<S, false>( ))...
        } {}

    T m_Data[R * C]{};
};

template <typename T, linearx::Layout L>
class linearx::Matrix<T, 0, 0, L> {
public:
    using Scalar                    = T;
    using value_type                = std::vector<T>::value_type;
    using pointer                   = std::vector<T>::pointer;
    using const_pointer             = std::vector<T>::const_pointer;
    using reference                 = std::vector<T>::reference;
    using const_reference           = std::vector<T>::const_reference;
    using iterator                  = std::vector<T>::iterator;
    using const_iterator            = std::vector<T>::const_iterator;
    using reverse_iterator          = std::vector<T>::reverse_iterator;
    using const_reverse_iterator    = std::vector<T>::const_reverse_iterator;

    /**
     * @brief Builds a matrix of compile-time extents from logical row order values.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C, typename... Args>
    [[nodiscard]] static Matrix From(Args&&... arguments) noexcept {
        return Matrix(R, C, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix of compile-time extents from an initializer list.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C>
    [[nodiscard]] static Matrix From(const std::initializer_list<T> arguments) noexcept {
        return Matrix(R, C, arguments);
    }

    /**
     * @brief Builds a matrix of compile-time extents from a span.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C>
    [[nodiscard]] static Matrix From(const std::span<T> arguments) noexcept {
        return Matrix(R, C, arguments);
    }

    /**
     * @brief Builds a matrix of compile-time extents from values in logical row order.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C, typename... Args>
    [[nodiscard]] static Matrix FromRows(Args&&... arguments) noexcept {
        return Matrix(R, C, RowInitializer{}, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix of compile-time extents from a list in logical row order.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C>
    [[nodiscard]] static Matrix FromRows(const std::initializer_list<T> arguments) noexcept {
        return Matrix(R, C, RowInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix of compile-time extents from a span in logical row order.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C>
    [[nodiscard]] static Matrix FromRows(const std::span<T> arguments) noexcept {
        return Matrix(R, C, RowInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix of compile-time extents from values in logical column order.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C, typename... Args>
    [[nodiscard]] static Matrix FromCols(Args&&... arguments) noexcept {
        return Matrix(R, C, ColInitializer{}, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix of compile-time extents from a list in logical column order.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C>
    [[nodiscard]] static Matrix FromCols(const std::initializer_list<T> arguments) noexcept {
        return Matrix(R, C, ColInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix of compile-time extents from a span in logical column order.
     *
     * @tparam R Row count.
     * @tparam C Col count.
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    template <std::size_t R, std::size_t C>
    [[nodiscard]] static Matrix FromCols(const std::span<T> arguments) noexcept {
        return Matrix(R, C, ColInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix of run-time extents from values in logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static Matrix From(const std::size_t r, const std::size_t c, Args&&... arguments) noexcept {
        return Matrix(r, c, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix of run-time extents from an initializer list.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static Matrix From(const std::size_t r, const std::size_t c, const std::initializer_list<T> arguments) noexcept {
        return Matrix(r, c, arguments);
    }

    /**
     * @brief Builds a matrix of run-time extents from a span.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static Matrix From(const std::size_t r, const std::size_t c, const std::span<T> arguments) noexcept {
        return Matrix(r, c, arguments);
    }

    /**
     * @brief Builds a matrix of run-time extents from values in logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static Matrix FromRows(const std::size_t r, const std::size_t c, Args&&... arguments) noexcept {
        return Matrix(r, c, RowInitializer{}, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix of run-time extents from a list in logical row order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static Matrix FromRows(const std::size_t r, const std::size_t c, const std::initializer_list<T> arguments) noexcept {
        return Matrix(r, c, RowInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix of run-time extents from a span in logical row order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static Matrix FromRows(const std::size_t r, const std::size_t c, const std::span<T> arguments) noexcept {
        return Matrix(r, c, RowInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix of run-time extents from values in logical column order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static Matrix FromCols(const std::size_t r, const std::size_t c, Args&&... arguments) noexcept {
        return Matrix(r, c, ColInitializer{}, std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a matrix of run-time extents from a list in logical column order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static Matrix FromCols(const std::size_t r, const std::size_t c, const std::initializer_list<T> arguments) noexcept {
        return Matrix(r, c, ColInitializer{}, arguments);
    }

    /**
     * @brief Builds a matrix of run-time extents from a span in logical column order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical column order.
     * @return Constructed matrix; missing values are zero.
     */
    [[nodiscard]] static Matrix FromCols(const std::size_t r, const std::size_t c, const std::span<T> arguments) noexcept {
        return Matrix(r, c, ColInitializer{}, arguments);
    }

    /**
     * @brief Default constructor.
     *
     * @post `Rows( ) == 0`, `Cols( ) == 0` and `Size( ) == 0`.
     */
    constexpr Matrix( ) noexcept = default;

    /**
     * @brief Constructs a matrix of run-time extents filled with one value.
     *
     * @param r Row count.
     * @param c Col count.
     * @param initializeState Value assigned to every element.
     *
     * @post `Rows( ) == r`, `Cols( ) == c` and `Size( ) == r * c`.
     */
    constexpr explicit Matrix(const std::size_t r, const std::size_t c, const T& initializeState = T{}) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c, initializeState) {}

    /**
     * @brief Constructs a matrix of run-time extents from values in logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires (sizeof...(Args) != 1 && ((std::is_convertible_v<Args, T>) && ...))
    constexpr explicit Matrix(const std::size_t r, const std::size_t c, Args&&... arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(false, std::forward_as_tuple(arguments...), std::make_index_sequence<sizeof...(Args)>{});
    }

    /**
     * @brief Constructs a matrix of run-time extents from an initializer list.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr explicit Matrix(const std::size_t r, const std::size_t c, const std::initializer_list<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.begin( ), arguments.size( ), false, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Constructs a matrix of run-time extents from a span.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr explicit Matrix(const std::size_t r, const std::size_t c, const std::span<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.data( ), arguments.size( ), false, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Constructs a matrix of run-time extents from values tagged as logical row order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr Matrix(const std::size_t r, const std::size_t c, const RowInitializer&, Args&&... arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(false, std::forward_as_tuple(arguments...), std::make_index_sequence<sizeof...(Args)>{});
    }

    /**
     * @brief Constructs a matrix from a list tagged as logical row order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const RowInitializer&, const std::initializer_list<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.begin( ), arguments.size( ), false, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Constructs a matrix from a span tagged as logical row order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical row order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const RowInitializer&, const std::span<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.data( ), arguments.size( ), false, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Constructs a matrix of run-time extents from values tagged as logical column order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical column order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr Matrix(const std::size_t r, const std::size_t c, const ColInitializer&, Args&&... arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(true, std::forward_as_tuple(arguments...), std::make_index_sequence<sizeof...(Args)>{});
    }

    /**
     * @brief Constructs a matrix from a list tagged as logical column order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical column order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const ColInitializer&, const std::initializer_list<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.begin( ), arguments.size( ), true, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Constructs a matrix from a span tagged as logical column order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in logical column order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const ColInitializer&, const std::span<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.data( ), arguments.size( ), true, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Constructs a matrix from values already in storage order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in storage order.
     *
     * @post The storage is resized to `r * c`; extra elements keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr Matrix(const std::size_t r, const std::size_t c, const NativeInitializer&, Args&&... arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data{static_cast<T>(std::forward<Args>(arguments))...} {
        m_Data.resize(r * c);
    }

    /**
     * @brief Constructs a matrix from an initializer list already in storage order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in storage order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const NativeInitializer&, const std::initializer_list<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        std::ranges::copy_n(arguments.begin( ), std::min(Size( ), arguments.size( )), m_Data.begin( ));
    }

    /**
     * @brief Constructs a matrix from a span already in storage order.
     *
     * @param r Row count.
     * @param c Col count.
     * @param arguments Values in storage order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const NativeInitializer&, const std::span<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        std::ranges::copy_n(arguments.begin( ), std::min(Size( ), arguments.size( )), m_Data.begin( ));
    }

    /**
     * @brief Constructs a matrix from values whose order is chosen at run time.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param r Row count.
     * @param c Col count.
     * @param layout Order of `arguments`; `ColMajor` means logical column order.
     * @param arguments Values in the order named by `layout`.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr Matrix(const std::size_t r, const std::size_t c, const Layout& layout, Args&&... arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(layout == Layout::ColMajor, std::forward_as_tuple(arguments...), std::make_index_sequence<sizeof...(Args)>{});
    }

    /**
     * @brief Constructs a matrix from a list whose order is chosen at run time.
     *
     * @param r Row count.
     * @param c Col count.
     * @param layout Order of `arguments`; `ColMajor` means logical column order.
     * @param arguments Values in the order named by `layout`.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const Layout& layout, const std::initializer_list<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.begin( ), arguments.size( ), layout == Layout::ColMajor, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Constructs a matrix from a span whose order is chosen at run time.
     *
     * @param r Row count.
     * @param c Col count.
     * @param layout Order of `arguments`; `ColMajor` means logical column order.
     * @param arguments Values in the order named by `layout`.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    constexpr Matrix(const std::size_t r, const std::size_t c, const Layout& layout, const std::span<T> arguments) noexcept
        : m_Rows{r}
        , m_Cols{c}
        , m_Data(r * c) {
        Assign(arguments.data( ), arguments.size( ), layout == Layout::ColMajor, MakeIndex(arguments.size( )));
    }

    /**
     * @brief Returns the element count.
     *
     * @return Current element count.
     */
    [[nodiscard]] constexpr std::size_t Size( ) const noexcept {
        return m_Data.size( );
    }

    /**
     * @brief Returns the element count the matrix can hold without reallocating.
     *
     * @return Current capacity; never less than `Size( )`.
     */
    [[nodiscard]] constexpr std::size_t Capacity( ) const noexcept {
        return m_Data.capacity( );
    }

    /**
     * @brief Reports whether the matrix holds no elements.
     *
     * @return `true` when `Size( ) == 0`.
     */
    [[nodiscard]] constexpr bool Empty( ) const noexcept {
        return m_Data.empty( );
    }

    /**
     * @brief Returns the number of rows.
     *
     * @return Current row count.
     */
    [[nodiscard]] constexpr std::size_t Rows( ) const noexcept {
        return m_Rows;
    }

    /**
     * @brief Returns the number of columns.
     *
     * @return Current column count.
     */
    [[nodiscard]] constexpr std::size_t Cols( ) const noexcept {
        return m_Cols;
    }

    /**
     * @brief Returns the extents as a `(rows, cols)` pair.
     *
     * @return Tuple holding the row count followed by the column count.
     */
    [[nodiscard]] constexpr std::tuple<std::size_t, std::size_t> Shape( ) const noexcept {
        return std::tuple{m_Rows, m_Cols};
    }

    /**
     * @brief Changes the extents without moving any element.
     *
     * @param newRows New row count.
     * @param newCols New column count; `0` means infer it from `Size( ) / newRows`.
     *
     * @post On success the extents are updated and the storage is unchanged; when the product does
     *       not match `Size( )` the call has no effect.
     */
    void Reshape(const std::size_t newRows, const std::size_t newCols = 0) noexcept {
        const std::size_t targetCols = newCols == 0 ? (newRows == 0 ? 0 : Size( ) / newRows) : newCols;
        if (newRows * targetCols != Size( )) {
            return;
        }
        m_Rows = newRows;
        m_Cols = targetCols;
    }

    /**
     * @brief Changes the extents, reallocating and zero-filling when the count grows.
     *
     * @param newRows New row count.
     * @param newCols New column count; `0` means infer it from `Size( ) / newRows`.
     *
     * @post `Rows( ) == newRows`, `Cols( ) == targetCols` and `Size( ) == newRows * targetCols`.
     */
    void Resize(const std::size_t newRows, const std::size_t newCols = 0) {
        const std::size_t targetCols = newCols == 0 ? (newRows == 0 ? 0 : Size( ) / newRows) : newCols;
        m_Data.resize(newRows * targetCols);
        m_Rows = newRows;
        m_Cols = targetCols;
    }

    /**
     * @brief Returns a reference to an element in logical addressing.
     *
     * @param rowIndex Row of the element.
     * @param colIndex Col of the element.
     * @return Reference to the element.
     *
     * @pre `rowIndex < Rows( )`
     * @pre `colIndex < Cols( )`
     */
    [[nodiscard]] constexpr T& operator()(const std::size_t rowIndex, const std::size_t colIndex) noexcept {
        return m_Data[StorageIndex(rowIndex, colIndex)];
    }

    /**
     * @brief Returns a const reference to an element in logical addressing.
     *
     * @param rowIndex Row of the element.
     * @param colIndex Col of the element.
     * @return Const reference to the element.
     *
     * @pre `rowIndex < Rows( )`
     * @pre `colIndex < Cols( )`
     */
    [[nodiscard]] constexpr const T& operator()(const std::size_t rowIndex, const std::size_t colIndex) const noexcept {
        return m_Data[StorageIndex(rowIndex, colIndex)];
    }

    /**
     * @brief Returns a pointer to the first element in storage order.
     *
     * @return Pointer to the storage; valid for `Size( )` consecutive elements.
     *
     * @note Returns `nullptr` when the matrix holds no elements.
     */
    [[nodiscard]] constexpr T* Data( ) noexcept {
        return m_Data.data( );
    }

    /**
     * @brief Returns a const pointer to the first element in storage order.
     *
     * @return Const pointer to the storage; valid for `Size( )` consecutive elements.
     *
     * @note Returns `nullptr` when the matrix holds no elements.
     */
    [[nodiscard]] constexpr const T* Data( ) const noexcept {
        return m_Data.data( );
    }

    /**
     * @brief Returns an iterator to the first stored element.
     *
     * @return Iterator to storage position 0.
     *
     * @note Traversal follows layout `L`, not logical row order: on a column-major matrix the
     *       range visits column 0 top to bottom, then column 1, and so on.
     */
    [[nodiscard]] constexpr iterator begin( ) noexcept {
        return m_Data.begin( );
    }

    /**
     * @brief Returns an iterator one past the last stored element.
     *
     * @return Iterator to storage position `Size( )`.
     */
    [[nodiscard]] constexpr iterator end( ) noexcept {
        return m_Data.end( );
    }

    /**
     * @brief Returns a const iterator to the first stored element.
     *
     * @return Const iterator to storage position 0.
     *
     * @note Traversal follows layout `L`, not logical row order.
     */
    [[nodiscard]] constexpr const_iterator begin( ) const noexcept {
        return m_Data.begin( );
    }

    /**
     * @brief Returns a const iterator one past the last stored element.
     *
     * @return Const iterator to storage position `Size( )`.
     */
    [[nodiscard]] constexpr const_iterator end( ) const noexcept {
        return m_Data.end( );
    }

    /**
     * @brief Returns a const iterator to the first stored element.
     *
     * @return Const iterator to storage position 0.
     */
    [[nodiscard]] constexpr const_iterator cbegin( ) const noexcept {
        return m_Data.cbegin( );
    }

    /**
     * @brief Returns a const iterator one past the last stored element.
     *
     * @return Const iterator to storage position `Size( )`.
     */
    [[nodiscard]] constexpr const_iterator cend( ) const noexcept {
        return m_Data.cend( );
    }

    /**
     * @brief Returns a reverse iterator to the last stored element.
     *
     * @return Reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr reverse_iterator rbegin( ) noexcept {
        return m_Data.rbegin( );
    }

    /**
     * @brief Returns a reverse iterator one before the first stored element.
     *
     * @return Reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr reverse_iterator rend( ) noexcept {
        return m_Data.rend( );
    }

    /**
     * @brief Returns a reverse iterator to the last stored element.
     *
     * @return Reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator rbegin( ) const noexcept {
        return m_Data.rbegin( );
    }

    /**
     * @brief Returns a reverse iterator one before the first stored element.
     *
     * @return Reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator rend( ) const noexcept {
        return m_Data.rend( );
    }

    /**
     * @brief Returns a const reverse iterator to the last stored element.
     *
     * @return Const reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator crbegin( ) const noexcept {
        return m_Data.crbegin( );
    }

    /**
     * @brief Returns a const reverse iterator one before the first stored element.
     *
     * @return Const reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator crend( ) const noexcept {
        return m_Data.crend( );
    }

    /**
     * @brief Creates a matrix of `rows` by `cols` elements whose values are all one.
     *
     * @param rows Row count.
     * @param cols Column count.
     * @return Matrix with every element set to `T{1}`.
     */
    [[nodiscard]] static constexpr Matrix Ones(const std::size_t rows, const std::size_t cols) {
        Matrix result(rows, cols);
        std::fill(result.begin( ), result.end( ), T{1});
        return result;
    }

    /**
     * @brief Creates a matrix of `rows` by `cols` elements whose values are all zero.
     *
     * @param rows Row count.
     * @param cols Column count.
     * @return Value-initialized matrix.
     */
    [[nodiscard]] static constexpr Matrix Zeros(const std::size_t rows, const std::size_t cols) {
        return Matrix(rows, cols);
    }

    /**
     * @brief Creates a square identity matrix of order `n`.
     *
     * @param n Row and column count.
     * @return Matrix with ones on the main diagonal and zeros elsewhere.
     */
    [[nodiscard]] static constexpr Matrix Identity(const std::size_t n) {
        Matrix result(n, n);
        std::ranges::for_each(std::views::iota(std::size_t{0}, n), [&result](const std::size_t index) {
            result(index, index) = T{1};
        });
        return result;
    }

    /**
     * @brief Creates a matrix of `rows` by `cols` random values.
     *
     * @param rows Row count.
     * @param cols Column count.
     * @return Matrix sampled from the default distribution with the default engine.
     *
     * @note `bool` uses a binomial distribution; integral types use `[0, 1]`; floating types
     *       use `[0, 1)`.
     */
    [[nodiscard]] static Matrix Randn(const std::size_t rows, const std::size_t cols) {
        Matrix result(rows, cols);
        std::generate(result.begin( ), result.end( ), [ ] { return SampleDefault(DefaultEngine( )); });
        return result;
    }

    /**
     * @brief Creates a matrix of `rows` by `cols` random values in a range.
     *
     * @param rows Row count.
     * @param cols Column count.
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Matrix sampled uniformly.
     *
     * @pre `minimum <= maximum`
     * @note Integral and `bool` elements use a closed interval; floating elements use
     *       `[minimum, maximum)`.
     * @note `bool` samples `binomial(maximum - minimum, 0.5)` and offsets it by `minimum`.
     */
    [[nodiscard]] static Matrix Randn(const std::size_t rows, const std::size_t cols, const T& minimum, const T& maximum) {
        Matrix result(rows, cols);
        std::generate(result.begin( ), result.end( ), [&minimum, &maximum] { return SampleRange(DefaultEngine( ), minimum, maximum); });
        return result;
    }

    /**
     * @brief Creates a matrix of `rows` by `cols` random values from a caller-supplied generator.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param rows Row count.
     * @param cols Column count.
     * @param generator Generator to draw from.
     * @return Matrix sampled from the default distribution.
     */
    template <typename Generator>
    requires std::uniform_random_bit_generator<std::remove_cvref_t<Generator>>
    [[nodiscard]] static Matrix Randn(const std::size_t rows, const std::size_t cols, Generator&& generator) {
        Matrix result(rows, cols);
        std::generate(result.begin( ), result.end( ), [&generator] { return SampleDefault(generator); });
        return result;
    }

    /**
     * @brief Creates a value-initialized matrix with the same shape.
     *
     * @return Matrix of the same extents whose elements are `T{}`.
     */
    [[nodiscard]] constexpr Matrix Like( ) const {
        return Matrix(Rows( ), Cols( ));
    }

    /**
     * @brief Creates an independent copy of this matrix.
     *
     * @return Deep copy of the matrix.
     */
    [[nodiscard]] constexpr Matrix Clone( ) const {
        return *this;
    }

    /**
     * @brief Returns a writable view over a contiguous range of stored elements.
     *
     * @param beginOffset First element of the view.
     * @param endOffset One past the last element; a negative value counts back from the end, and
     *                  `0` means the end.
     * @return View over `[beginOffset, endOffset)` in storage order; bounds are clamped and an
     *         empty view is returned when the range is empty.
     *
     * @note On a column-major matrix the storage order is not logical row order.
     * @note The view remains valid only while this matrix is alive and not resized.
     */
    [[nodiscard]] constexpr std::span<T> Span(const std::size_t beginOffset = 0, const std::ptrdiff_t endOffset = 0) noexcept {
        const std::size_t size = Size( );
        const std::size_t begin = std::min(beginOffset, size);
        const std::size_t end = SpanEnd(size, endOffset);
        if (begin >= end) {
            return std::span<T>{};
        }
        return std::span<T>{Data( ) + begin, end - begin};
    }

    /**
     * @brief Returns a read-only view over a contiguous range of stored elements.
     *
     * @param beginOffset First element of the view.
     * @param endOffset One past the last element; a negative value counts back from the end, and
     *                  `0` means the end.
     * @return View over `[beginOffset, endOffset)` in storage order; bounds are clamped.
     *
     * @note On a column-major matrix the storage order is not logical row order.
     * @note The view remains valid only while this matrix is alive and not resized.
     */
    [[nodiscard]] constexpr std::span<const T> Span(const std::size_t beginOffset = 0, const std::ptrdiff_t endOffset = 0) const noexcept {
        const std::size_t size = Size( );
        const std::size_t begin = std::min(beginOffset, size);
        const std::size_t end = SpanEnd(size, endOffset);
        if (begin >= end) {
            return std::span<const T>{};
        }
        return std::span<const T>{Data( ) + begin, end - begin};
    }

private:
    /**
     * @brief Maps an end offset to an absolute element offset.
     *
     * @param size Number of stored elements.
     * @param endOffset One past the last element; a negative value counts back from the end.
     * @return Clamped absolute end offset in `[0, size]`.
     */
    [[nodiscard]] static constexpr std::size_t SpanEnd(const std::size_t size, const std::ptrdiff_t endOffset) noexcept {
        if (endOffset < 0) {
            const std::size_t tail = static_cast<std::size_t>(-(endOffset + 1)) + 1;
            return size - std::min(tail, size);
        }
        if (endOffset == 0) {
            return size;
        }
        return std::min(static_cast<std::size_t>(endOffset), size);
    }

    /**
     * @brief Returns the thread-local default random engine.
     *
     * @return Mersenne Twister engine seeded once per thread.
     */
    [[nodiscard]] static std::mt19937& DefaultEngine( ) {
        thread_local std::mt19937 engine{std::random_device{}( )};
        return engine;
    }

    /**
     * @brief Samples one value from the default distribution.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param generator Generator to draw from.
     * @return Sampled value.
     */
    template <typename Generator>
    [[nodiscard]] static T SampleDefault(Generator& generator) {
        if constexpr (!std::is_arithmetic_v<T>) {
            static_assert(std::is_arithmetic_v<T>, "linearx::Matrix Randn requires an arithmetic element type");
            return T{};
        } else if constexpr (std::is_same_v<T, bool>) {
            std::binomial_distribution distribution{1, 0.5};
            return static_cast<T>(distribution(generator));
        } else if constexpr (std::is_integral_v<T>) {
            std::uniform_int_distribution<T> distribution{0, 1};
            return distribution(generator);
        } else {
            std::uniform_real_distribution<T> distribution{0, 1};
            return distribution(generator);
        }
    }

    /**
     * @brief Samples one value uniformly from a range.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param generator Generator to draw from.
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Sampled value.
     *
     * @pre `minimum <= maximum`
     */
    template <typename Generator>
    [[nodiscard]] static T SampleRange(Generator& generator, const T& minimum, const T& maximum) {
        if constexpr (!std::is_arithmetic_v<T>) {
            static_assert(std::is_arithmetic_v<T>, "linearx::Matrix Randn requires an arithmetic element type");
            return T{};
        } else if constexpr (std::is_same_v<T, bool>) {
            std::binomial_distribution distribution{static_cast<int>(maximum) - static_cast<int>(minimum), 0.5};
            return static_cast<T>(static_cast<int>(minimum) + distribution(generator));
        } else if constexpr (std::is_integral_v<T>) {
            std::uniform_int_distribution<T> distribution{minimum, maximum};
            return distribution(generator);
        } else {
            std::uniform_real_distribution<T> distribution{minimum, maximum};
            return distribution(generator);
        }
    }

    /**
     * @brief Maps logical coordinates to a storage offset.
     *
     * @param rowIndex Row of the element.
     * @param colIndex Col of the element.
     * @return Storage offset under layout `L`.
     */
    [[nodiscard]] constexpr std::size_t StorageIndex(const std::size_t rowIndex, const std::size_t colIndex) const noexcept {
        if constexpr (L == Layout::RowMajor) {
            return rowIndex * m_Cols + colIndex;
        } else {
            return colIndex * m_Rows + rowIndex;
        }
    }

    /**
     * @brief Maps a logical position to a storage offset.
     *
     * @param index Position in the input order.
     * @param columnOrder Whether the input is in logical column order.
     * @return Storage offset of that position.
     */
    [[nodiscard]] constexpr std::size_t StorageIndexOf(const std::size_t index, const bool columnOrder) const noexcept {
        const std::size_t rowIndex = columnOrder ? index % m_Rows : index / m_Cols;
        const std::size_t colIndex = columnOrder ? index / m_Rows : index % m_Cols;
        return StorageIndex(rowIndex, colIndex);
    }

    /**
     * @brief Returns an empty index sequence.
     *
     * @param length Ignored run-time length.
     * @return `std::index_sequence<>`.
     */
    static constexpr auto MakeIndex(const std::size_t length) noexcept {
        (void) length;
        return std::make_index_sequence<0>{};
    }

    /**
     * @brief Assigns tuple values to their storage offsets.
     *
     * @tparam Tuple Tuple of forwarded values.
     * @tparam I Positions in the input order.
     * @param columnOrder Whether the input is in logical column order.
     * @param values Values to place.
     */
    template <typename Tuple, std::size_t... I>
    constexpr void Assign(const bool columnOrder, Tuple&& values, std::index_sequence<I...>) noexcept {
        ((I < Size( ) ? m_Data[StorageIndexOf(I, columnOrder)] = static_cast<T>(std::get<I>(values)) : T{}), ...);
    }

    /**
     * @brief Assigns buffer values to their storage offsets.
     *
     * @param values Source buffer.
     * @param count Number of readable elements.
     * @param columnOrder Whether the input is in logical column order.
     */
    constexpr void Assign(const T* values, const std::size_t count, const bool columnOrder, std::index_sequence<>) noexcept {
        std::ranges::for_each(std::views::iota(std::size_t{0}, std::min(count, Size( ))), [&] (const std::size_t index) {
            m_Data[StorageIndexOf(index, columnOrder)] = values[index];
        });
    }

    std::size_t     m_Rows{};
    std::size_t     m_Cols{};
    std::vector<T>  m_Data{};
};