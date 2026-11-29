/***********************************************************************************
 * @file Tensor.hpp
 * @brief Dense tensor with compile-time extents or run-time extents.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <cstddef>

#include <Linearx/Core/Error.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace linearx {
    /**
     * @brief Dense tensor of `sizeof...(D)` axes.
     *
     * @tparam T Element type.
     * @tparam D Extents, outermost axis first; a single `0` selects the run-time extents specialization.
     *
     * @note Elements are stored in row-major order, so the last axis varies fastest.
     */
    template <typename T, std::size_t... D>
    class Tensor;
}

/**
 * @brief Tensor whose extents are template arguments.
 *
 * @tparam T Element type.
 * @tparam D Extents, outermost axis first; each must be greater than zero.
 */
template <typename T, std::size_t... D>
class linearx::Tensor {
public:
    static_assert(sizeof...(D) > 0, "Rank of linearx::Tensor<T, D...> must be greater than zero");
    static_assert(((D > 0) && ...), "Extent of linearx::Tensor<T, D...> must be greater than zero");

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
     * @brief Builds a tensor from values given in row-major order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in row-major order.
     * @return Constructed tensor; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static Tensor From(Args&&... arguments) noexcept {
        return Tensor(std::forward<Args>(arguments)...);
    }

    /**
     * @brief Builds a tensor from an initializer list given in row-major order.
     *
     * @param arguments Values in row-major order.
     * @return Constructed tensor; missing values are zero.
     */
    [[nodiscard]] static Tensor From(const std::initializer_list<T> arguments) noexcept {
        return Tensor(arguments);
    }

    /**
     * @brief Builds a tensor from a span given in row-major order.
     *
     * @param arguments Values in row-major order.
     * @return Constructed tensor; missing values are zero.
     */
    [[nodiscard]] static Tensor From(const std::span<T> arguments) noexcept {
        return Tensor(arguments);
    }

    /**
     * @brief Default constructor.
     *
     * @post Every element is value-initialized.
     */
    constexpr Tensor( ) noexcept = default;

    /**
     * @brief Constructs a tensor from values given in row-major order.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param arguments Values in row-major order.
     *
     * @post Elements not covered by `arguments` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Tensor(Args&&... arguments) noexcept
        : m_Data{static_cast<T>(std::forward<Args>(arguments))...} {}

    /**
     * @brief Constructs a tensor from an initializer list in row-major order.
     *
     * @param arguments Values in row-major order.
     *
     * @post At most `Size( )` elements are copied; the remainder keeps `T{}`.
     */
    constexpr Tensor(const std::initializer_list<T> arguments) noexcept {
        std::ranges::copy_n(arguments.begin( ), std::min(Size( ), arguments.size( )), m_Data);
    }

    /**
     * @brief Constructs a tensor from a span in row-major order.
     *
     * @param arguments Values in row-major order.
     *
     * @post At most `Size( )` elements are copied; the remainder keeps `T{}`.
     */
    constexpr explicit Tensor(const std::span<T> arguments) noexcept {
        std::ranges::copy_n(arguments.begin( ), std::min(Size( ), arguments.size( )), m_Data);
    }

    /**
     * @brief Returns the element count.
     *
     * @return `(D * ...)`.
     */
    [[nodiscard]] static consteval std::size_t Size( ) noexcept {
        return (D * ...);
    }

    /**
     * @brief Returns the number of axes.
     *
     * @return `sizeof...(D)`.
     */
    [[nodiscard]] static consteval std::size_t Rank( ) noexcept {
        return sizeof...(D);
    }

    /**
     * @brief Returns the extent of one axis.
     *
     * @param index Axis position, outermost axis first.
     * @return Extent `D` at `index`.
     *
     * @pre `index < Rank( )`
     */
    [[nodiscard]] static constexpr std::size_t Extent(const std::size_t index) noexcept {
        return Extents[index];
    }

    /**
     * @brief Reports whether the tensor holds no elements.
     *
     * @return Always `false`, because every extent is greater than zero.
     */
    [[nodiscard]] static consteval bool Empty( ) noexcept {
        return false;
    }

    /**
     * @brief Returns a reference to an element in row-major addressing.
     *
     * @tparam I Index types; each must be an integral type.
     * @param indices Position along every axis, outermost axis first.
     * @return Reference to the element.
     *
     * @pre `sizeof...(I) == Rank( )`
     * @note The offset is folded at compile time as the row-major sum `Σ index[k] * Π extent[j > k]`.
     */
    template <typename... I> requires (sizeof...(I) == sizeof...(D) && ((std::is_integral_v<I>) && ...))
    [[nodiscard]] constexpr T& operator()(const I... indices) noexcept {
        return m_Data[RowMajorOffset(std::array<std::size_t, sizeof...(D)>{static_cast<std::size_t>(indices)...},
                                     std::make_index_sequence<sizeof...(D)>{})];
    }

    /**
     * @brief Returns a const reference to an element in row-major addressing.
     *
     * @tparam I Index types; each must be an integral type.
     * @param indices Position along every axis, outermost axis first.
     * @return Const reference to the element.
     *
     * @pre `sizeof...(I) == Rank( )`
     * @note The offset is folded at compile time as the row-major sum `Σ index[k] * Π extent[j > k]`.
     */
    template <typename... I> requires (sizeof...(I) == sizeof...(D) && ((std::is_integral_v<I>) && ...))
    [[nodiscard]] constexpr const T& operator()(const I... indices) const noexcept {
        return m_Data[RowMajorOffset(std::array<std::size_t, sizeof...(D)>{static_cast<std::size_t>(indices)...},
                                     std::make_index_sequence<sizeof...(D)>{})];
    }

    /**
     * @brief Returns a pointer to the first element in row-major storage order.
     *
     * @return Pointer to the storage; valid for `Size( )` consecutive elements.
     */
    [[nodiscard]] constexpr T* Data( ) noexcept {
        return std::addressof(m_Data[0]);
    }

    /**
     * @brief Returns a const pointer to the first element in row-major storage order.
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
     * @note Traversal follows row-major order, so the last axis varies fastest.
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
        return m_Data + Size( );
    }

    /**
     * @brief Returns a const iterator to the first stored element.
     *
     * @return Const iterator to storage position 0.
     *
     * @note Traversal follows row-major order, so the last axis varies fastest.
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
        return m_Data + Size( );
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
        return m_Data + Size( );
    }

    /**
     * @brief Returns a reverse iterator to the last stored element.
     *
     * @return Reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr reverse_iterator rbegin( ) noexcept {
        return reverse_iterator{end( )};
    }

    /**
     * @brief Returns a reverse iterator one before the first stored element.
     *
     * @return Reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr reverse_iterator rend( ) noexcept {
        return reverse_iterator{begin( )};
    }

    /**
     * @brief Returns a reverse iterator to the last stored element.
     *
     * @return Reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator rbegin( ) const noexcept {
        return const_reverse_iterator{end( )};
    }

    /**
     * @brief Returns a reverse iterator one before the first stored element.
     *
     * @return Reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator rend( ) const noexcept {
        return const_reverse_iterator{begin( )};
    }

    /**
     * @brief Returns a const reverse iterator to the last stored element.
     *
     * @return Const reverse iterator pointing at storage position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator crbegin( ) const noexcept {
        return const_reverse_iterator{cend( )};
    }

    /**
     * @brief Returns a const reverse iterator one before the first stored element.
     *
     * @return Const reverse iterator pointing one before storage position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator crend( ) const noexcept {
        return const_reverse_iterator{cbegin( )};
    }

    /**
     * @brief Creates a tensor whose elements are all one.
     *
     * @return Tensor with every element set to `T{1}`.
     */
    [[nodiscard]] static constexpr Tensor Ones( ) noexcept {
        Tensor result{};
        std::fill(result.begin( ), result.end( ), T{1});
        return result;
    }

    /**
     * @brief Creates a tensor whose elements are all zero.
     *
     * @return Value-initialized tensor.
     */
    [[nodiscard]] static constexpr Tensor Zeros( ) noexcept {
        return Tensor{};
    }

    /**
     * @brief Creates a tensor filled with random values.
     *
     * @return Tensor sampled from the default distribution with the default engine.
     *
     * @note `bool` uses a binomial distribution; integral types use `[0, 1]`; floating types
     *       use `[0, 1)`.
     */
    [[nodiscard]] static Tensor Randn( ) {
        Tensor result{};
        std::generate(result.begin( ), result.end( ), [ ] { return SampleDefault(DefaultEngine( )); });
        return result;
    }

    /**
     * @brief Creates a tensor filled with random values in a range.
     *
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Tensor sampled uniformly.
     *
     * @pre `minimum <= maximum`
     * @note Integral and `bool` elements use a closed interval; floating elements use
     *       `[minimum, maximum)`.
     * @note `bool` samples `binomial(maximum - minimum, 0.5)` and offsets it by `minimum`.
     */
    [[nodiscard]] static Tensor Randn(const T& minimum, const T& maximum) {
        Tensor result{};
        std::generate(result.begin( ), result.end( ), [&minimum, &maximum] { return SampleRange(DefaultEngine( ), minimum, maximum); });
        return result;
    }

    /**
     * @brief Creates a tensor filled with random values from a caller-supplied generator.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param generator Generator to draw from.
     * @return Tensor sampled from the default distribution.
     */
    template <typename Generator>
    requires std::uniform_random_bit_generator<std::remove_cvref_t<Generator>>
    [[nodiscard]] static Tensor Randn(Generator&& generator) {
        Tensor result{};
        std::generate(result.begin( ), result.end( ), [&generator] { return SampleDefault(generator); });
        return result;
    }

    /**
     * @brief Creates a value-initialized tensor with the same shape.
     *
     * @return Tensor of the same extents whose elements are `T{}`.
     */
    [[nodiscard]] constexpr Tensor Like( ) const noexcept {
        return Tensor{};
    }

    /**
     * @brief Creates an independent copy of this tensor.
     *
     * @return Deep copy of the tensor.
     */
    [[nodiscard]] constexpr Tensor Clone( ) const {
        return *this;
    }

    /**
     * @brief Returns a writable view over a contiguous range of stored elements.
     *
     * @param beginOffset First element of the view.
     * @param endOffset One past the last element; a negative value counts back from the end, and
     *                  `0` means the end.
     * @return View over `[beginOffset, endOffset)` in row-major storage order; bounds are clamped
     *         and an empty view is returned when the range is empty.
     *
     * @note The view remains valid only while this tensor is alive and not resized.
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
     * @return View over `[beginOffset, endOffset)` in row-major storage order; bounds are clamped.
     *
     * @note The view remains valid only while this tensor is alive and not resized.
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
            static_assert(std::is_arithmetic_v<T>, "linearx::Tensor Randn requires an arithmetic element type");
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
            static_assert(std::is_arithmetic_v<T>, "linearx::Tensor Randn requires an arithmetic element type");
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
     * @brief Maps logical coordinates to a row-major storage offset.
     *
     * @tparam S Axis positions; one position per extent.
     * @param indices Coordinate along every axis, outermost axis first.
     * @return Storage offset.
     */
    template <std::size_t... S>
    [[nodiscard]] static constexpr std::size_t RowMajorOffset(const std::array<std::size_t, sizeof...(D)>& indices,
                                                              std::index_sequence<S...>) noexcept {
        std::size_t offset = 0;
        ((offset = offset * Extents[S] + indices[S]), ...);
        return offset;
    }

    static constexpr std::array<std::size_t, sizeof...(D)> Extents{D...};

    T m_Data[(D * ...)]{};
};

/**
 * @brief Tensor whose rank and extents are fixed at run time.
 *
 * @tparam T Element type.
 *
 * @note Elements are stored in row-major order, so the last axis varies fastest.
 */
template <typename T>
class linearx::Tensor<T, 0> {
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
     * @brief Builds a tensor of run-time extents from an initializer list in row-major order.
     *
     * @param dimensions Extents, outermost axis first.
     * @param arguments Values in row-major order.
     * @return Constructed tensor; missing values are zero.
     */
    [[nodiscard]] static Tensor From(const std::initializer_list<std::size_t> dimensions, const std::initializer_list<T> arguments) {
        Tensor tensor(dimensions);
        std::ranges::copy_n(arguments.begin( ), std::min(tensor.Size( ), arguments.size( )), tensor.m_Data.begin( ));
        return tensor;
    }

    /**
     * @brief Builds a tensor of run-time extents from a span in row-major order.
     *
     * @param dimensions Extents, outermost axis first.
     * @param arguments Values in row-major order.
     * @return Constructed tensor; missing values are zero.
     */
    [[nodiscard]] static Tensor From(const std::span<const std::size_t> dimensions, const std::span<T> arguments) {
        Tensor tensor(dimensions);
        std::ranges::copy_n(arguments.begin( ), std::min(tensor.Size( ), arguments.size( )), tensor.m_Data.begin( ));
        return tensor;
    }

    /**
     * @brief Default constructor.
     *
     * @post `Rank( ) == 0`, `Size( ) == 0` and `Empty( ) == true`.
     */
    constexpr Tensor( ) noexcept = default;

    /**
     * @brief Constructs a tensor from its extents.
     *
     * @param dimensions Extents, outermost axis first.
     *
     * @post `Shape( )` equals `dimensions` and every element is value-initialized.
     */
    explicit constexpr Tensor(const std::initializer_list<std::size_t> dimensions)
        : m_Dimensions(dimensions)
        , m_Data(ElementCount(std::span{dimensions.begin( ), dimensions.size( )})) {}

    /**
     * @brief Constructs a tensor from its extents.
     *
     * @param dimensions Extents, outermost axis first.
     *
     * @post `Shape( )` equals `dimensions` and every element is value-initialized.
     */
    explicit constexpr Tensor(const std::span<const std::size_t> dimensions)
        : m_Dimensions(dimensions.begin( ), dimensions.end( ))
        , m_Data(ElementCount(dimensions)) {}

    /**
     * @brief Returns the element count.
     *
     * @return Current element count.
     */
    [[nodiscard]] constexpr std::size_t Size( ) const noexcept {
        return m_Data.size( );
    }

    /**
     * @brief Returns the element count the tensor can hold without reallocating.
     *
     * @return Current capacity; never less than `Size( )`.
     */
    [[nodiscard]] constexpr std::size_t Capacity( ) const noexcept {
        return m_Data.capacity( );
    }

    /**
     * @brief Reports whether the tensor holds no elements.
     *
     * @return `true` when `Size( ) == 0`.
     */
    [[nodiscard]] constexpr bool Empty( ) const noexcept {
        return m_Data.empty( );
    }

    /**
     * @brief Returns the number of axes.
     *
     * @return Current axis count.
     */
    [[nodiscard]] constexpr std::size_t Rank( ) const noexcept {
        return m_Dimensions.size( );
    }

    /**
     * @brief Returns the extent of one axis.
     *
     * @param index Axis position, outermost axis first.
     * @return Current extent of that axis.
     *
     * @pre `index < Rank( )`
     * @note Calls `Error` when `index` is not less than `Rank( )`.
     */
    [[nodiscard]] constexpr std::size_t Extent(const std::size_t index) const {
        if (index >= Rank( ))[[unlikely]] {
            Error("Tensor axis is out of range");
        }
        return m_Dimensions[index];
    }

    /**
     * @brief Returns the extents.
     *
     * @return Extents, outermost axis first.
     */
    [[nodiscard]] constexpr std::vector<std::size_t> Shape( ) const {
        return m_Dimensions;
    }

    /**
     * @brief Changes the extents without moving any element.
     *
     * @param dimensions New extents, outermost axis first.
     *
     * @post On success `Shape( )` equals `dimensions` and the storage is unchanged; when the
     *       product does not match `Size( )` the call has no effect.
     */
    void Reshape(const std::span<const std::size_t> dimensions) {
        if (ElementCount(dimensions) != Size( ))[[unlikely]] {
            return;
        }
        m_Dimensions.assign(dimensions.begin( ), dimensions.end( ));
    }

    /**
     * @brief Changes the extents without moving any element.
     *
     * @param dimensions New extents, outermost axis first.
     *
     * @post On success `Shape( )` equals `dimensions` and the storage is unchanged; when the
     *       product does not match `Size( )` the call has no effect.
     */
    void Reshape(const std::initializer_list<std::size_t> dimensions) {
        Reshape(std::span{dimensions.begin( ), dimensions.size( )});
    }

    /**
     * @brief Changes the extents, reallocating and zero-filling when the count grows.
     *
     * @param dimensions New extents, outermost axis first.
     *
     * @post `Shape( )` equals `dimensions` and `Size( )` equals their product.
     */
    void Resize(const std::span<const std::size_t> dimensions) {
        const std::size_t count = ElementCount(dimensions);
        m_Dimensions.assign(dimensions.begin( ), dimensions.end( ));
        m_Data.resize(count);
    }

    /**
     * @brief Changes the extents, reallocating and zero-filling when the count grows.
     *
     * @param dimensions New extents, outermost axis first.
     *
     * @post `Shape( )` equals `dimensions` and `Size( )` equals their product.
     */
    void Resize(const std::initializer_list<std::size_t> dimensions) {
        Resize(std::span{dimensions.begin( ), dimensions.size( )});
    }

    /**
     * @brief Returns a pointer to the first element in row-major storage order.
     *
     * @return Pointer to the storage; valid for `Size( )` consecutive elements.
     *
     * @note Returns `nullptr` when the tensor holds no elements.
     */
    [[nodiscard]] constexpr T* Data( ) noexcept {
        return m_Data.data( );
    }

    /**
     * @brief Returns a const pointer to the first element in row-major storage order.
     *
     * @return Const pointer to the storage; valid for `Size( )` consecutive elements.
     *
     * @note Returns `nullptr` when the tensor holds no elements.
     */
    [[nodiscard]] constexpr const T* Data( ) const noexcept {
        return m_Data.data( );
    }

    /**
     * @brief Returns a reference to an element in row-major addressing.
     *
     * @tparam I Index types; each must be an integral type.
     * @param indices Position along every axis, outermost axis first.
     * @return Reference to the element.
     *
     * @pre `sizeof...(I) == Rank( )`
     * @pre `indices[k] < Extent(k)` for every axis `k`
     * @note Calls `Error` when the index count or any index is out of range.
     */
    template <typename... I> requires ((std::is_integral_v<I>) && ...)
    [[nodiscard]] constexpr T& operator()(const I... indices) {
        return m_Data[CheckedOffset(std::array<std::size_t, sizeof...(I)>{static_cast<std::size_t>(indices)...})];
    }

    /**
     * @brief Returns a reference to an element in row-major addressing.
     *
     * @param indices Position along every axis, outermost axis first.
     * @return Reference to the element.
     *
     * @pre `indices.size( ) == Rank( )`
     * @note Calls `Error` when the index count or any index is out of range.
     */
    [[nodiscard]] constexpr T& operator()(const std::span<const std::size_t> indices) {
        return m_Data[CheckedOffset(indices)];
    }

    /**
     * @brief Returns a reference to an element in row-major addressing.
     *
     * @param indices Position along every axis, outermost axis first.
     * @return Reference to the element.
     *
     * @pre `indices.size( ) == Rank( )`
     * @note Calls `Error` when the index count or any index is out of range.
     */
    [[nodiscard]] constexpr T& operator()(const std::initializer_list<std::size_t> indices) {
        return m_Data[CheckedOffset(std::span{indices.begin( ), indices.size( )})];
    }

    /**
     * @brief Returns a const reference to an element in row-major addressing.
     *
     * @tparam I Index types; each must be an integral type.
     * @param indices Position along every axis, outermost axis first.
     * @return Const reference to the element.
     *
     * @pre `sizeof...(I) == Rank( )`
     * @pre `indices[k] < Extent(k)` for every axis `k`
     * @note Calls `Error` when the index count or any index is out of range.
     */
    template <typename... I> requires ((std::is_integral_v<I>) && ...)
    [[nodiscard]] constexpr const T& operator()(const I... indices) const {
        return m_Data[CheckedOffset(std::array<std::size_t, sizeof...(I)>{static_cast<std::size_t>(indices)...})];
    }

    /**
     * @brief Returns a const reference to an element in row-major addressing.
     *
     * @param indices Position along every axis, outermost axis first.
     * @return Const reference to the element.
     *
     * @pre `indices.size( ) == Rank( )`
     * @note Calls `Error` when the index count or any index is out of range.
     */
    [[nodiscard]] constexpr const T& operator()(const std::span<const std::size_t> indices) const {
        return m_Data[CheckedOffset(indices)];
    }

    /**
     * @brief Returns a const reference to an element in row-major addressing.
     *
     * @param indices Position along every axis, outermost axis first.
     * @return Const reference to the element.
     *
     * @pre `indices.size( ) == Rank( )`
     * @note Calls `Error` when the index count or any index is out of range.
     */
    [[nodiscard]] constexpr const T& operator()(const std::initializer_list<std::size_t> indices) const {
        return m_Data[CheckedOffset(std::span{indices.begin( ), indices.size( )})];
    }

    /**
     * @brief Returns an iterator to the first stored element.
     *
     * @return Iterator to storage position 0.
     *
     * @note Traversal follows row-major order, so the last axis varies fastest.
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
     * @note Traversal follows row-major order, so the last axis varies fastest.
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
     * @brief Creates a tensor of the given extents whose values are all one.
     *
     * @param dimensions Extents, outermost axis first.
     * @return Tensor with every element set to `T{1}`.
     */
    [[nodiscard]] static constexpr Tensor Ones(const std::span<const std::size_t> dimensions) {
        Tensor result(dimensions);
        std::fill(result.begin( ), result.end( ), T{1});
        return result;
    }

    /**
     * @brief Creates a tensor of the given extents whose values are all one.
     *
     * @param dimensions Extents, outermost axis first.
     * @return Tensor with every element set to `T{1}`.
     */
    [[nodiscard]] static constexpr Tensor Ones(const std::initializer_list<std::size_t> dimensions) {
        return Ones(std::span{dimensions.begin( ), dimensions.size( )});
    }

    /**
     * @brief Creates a tensor of the given extents whose values are all zero.
     *
     * @param dimensions Extents, outermost axis first.
     * @return Value-initialized tensor.
     */
    [[nodiscard]] static constexpr Tensor Zeros(const std::span<const std::size_t> dimensions) {
        return Tensor(dimensions);
    }

    /**
     * @brief Creates a tensor of the given extents whose values are all zero.
     *
     * @param dimensions Extents, outermost axis first.
     * @return Value-initialized tensor.
     */
    [[nodiscard]] static constexpr Tensor Zeros(const std::initializer_list<std::size_t> dimensions) {
        return Zeros(std::span{dimensions.begin( ), dimensions.size( )});
    }

    /**
     * @brief Creates a tensor of the given extents filled with random values.
     *
     * @param dimensions Extents, outermost axis first.
     * @return Tensor sampled from the default distribution with the default engine.
     *
     * @note `bool` uses a binomial distribution; integral types use `[0, 1]`; floating types
     *       use `[0, 1)`.
     */
    [[nodiscard]] static Tensor Randn(const std::span<const std::size_t> dimensions) {
        Tensor result(dimensions);
        std::generate(result.begin( ), result.end( ), [ ] { return SampleDefault(DefaultEngine( )); });
        return result;
    }

    /**
     * @brief Creates a tensor of the given extents filled with random values.
     *
     * @param dimensions Extents, outermost axis first.
     * @return Tensor sampled from the default distribution with the default engine.
     */
    [[nodiscard]] static Tensor Randn(const std::initializer_list<std::size_t> dimensions) {
        return Randn(std::span{dimensions.begin( ), dimensions.size( )});
    }

    /**
     * @brief Creates a tensor of the given extents filled with random values in a range.
     *
     * @param dimensions Extents, outermost axis first.
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Tensor sampled uniformly.
     *
     * @pre `minimum <= maximum`
     * @note Integral and `bool` elements use a closed interval; floating elements use
     *       `[minimum, maximum)`.
     * @note `bool` samples `binomial(maximum - minimum, 0.5)` and offsets it by `minimum`.
     */
    [[nodiscard]] static Tensor Randn(const std::span<const std::size_t> dimensions, const T& minimum, const T& maximum) {
        Tensor result(dimensions);
        std::generate(result.begin( ), result.end( ), [&minimum, &maximum] { return SampleRange(DefaultEngine( ), minimum, maximum); });
        return result;
    }

    /**
     * @brief Creates a tensor of the given extents filled with random values in a range.
     *
     * @param dimensions Extents, outermost axis first.
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Tensor sampled uniformly.
     *
     * @pre `minimum <= maximum`
     */
    [[nodiscard]] static Tensor Randn(const std::initializer_list<std::size_t> dimensions, const T& minimum, const T& maximum) {
        return Randn(std::span{dimensions.begin( ), dimensions.size( )}, minimum, maximum);
    }

    /**
     * @brief Creates a tensor of the given extents from a caller-supplied generator.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param dimensions Extents, outermost axis first.
     * @param generator Generator to draw from.
     * @return Tensor sampled from the default distribution.
     */
    template <typename Generator>
    requires std::uniform_random_bit_generator<std::remove_cvref_t<Generator>>
    [[nodiscard]] static Tensor Randn(const std::span<const std::size_t> dimensions, Generator&& generator) {
        Tensor result(dimensions);
        std::generate(result.begin( ), result.end( ), [&generator] { return SampleDefault(generator); });
        return result;
    }

    /**
     * @brief Creates a tensor of the given extents from a caller-supplied generator.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param dimensions Extents, outermost axis first.
     * @param generator Generator to draw from.
     * @return Tensor sampled from the default distribution.
     */
    template <typename Generator>
    requires std::uniform_random_bit_generator<std::remove_cvref_t<Generator>>
    [[nodiscard]] static Tensor Randn(const std::initializer_list<std::size_t> dimensions, Generator&& generator) {
        return Randn(std::span{dimensions.begin( ), dimensions.size( )}, std::forward<Generator>(generator));
    }

    /**
     * @brief Creates a value-initialized tensor with the same shape.
     *
     * @return Tensor of the same extents whose elements are `T{}`.
     */
    [[nodiscard]] constexpr Tensor Like( ) const {
        return Tensor(std::span{m_Dimensions.data( ), m_Dimensions.size( )});
    }

    /**
     * @brief Creates an independent copy of this tensor.
     *
     * @return Deep copy of the tensor.
     */
    [[nodiscard]] constexpr Tensor Clone( ) const {
        return *this;
    }

    /**
     * @brief Returns a writable view over a contiguous range of stored elements.
     *
     * @param beginOffset First element of the view.
     * @param endOffset One past the last element; a negative value counts back from the end, and
     *                  `0` means the end.
     * @return View over `[beginOffset, endOffset)` in row-major storage order; bounds are clamped
     *         and an empty view is returned when the range is empty.
     *
     * @note The view remains valid only while this tensor is alive and not resized.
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
     * @return View over `[beginOffset, endOffset)` in row-major storage order; bounds are clamped.
     *
     * @note The view remains valid only while this tensor is alive and not resized.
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
            static_assert(std::is_arithmetic_v<T>, "linearx::Tensor Randn requires an arithmetic element type");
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
            static_assert(std::is_arithmetic_v<T>, "linearx::Tensor Randn requires an arithmetic element type");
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
     * @brief Returns the element count implied by the extents.
     *
     * @param dimensions Extents, outermost axis first.
     * @return Product of the extents, or `0` when there is no axis.
     */
    [[nodiscard]] static constexpr std::size_t ElementCount(const std::span<const std::size_t> dimensions) noexcept {
        return dimensions.empty( )
               ? std::size_t{0}
               : std::accumulate(dimensions.begin( ), dimensions.end( ), std::size_t{1}, std::multiplies{});
    }

    /**
     * @brief Validates the coordinates and maps them to a row-major storage offset.
     *
     * @param indices Coordinate along every axis, outermost axis first.
     * @return Storage offset.
     *
     * @pre `indices.size( ) == Rank( )`
     * @note Calls `Error` when the index count or one coordinate is out of range.
     */
    [[nodiscard]] constexpr std::size_t CheckedOffset(const std::span<const std::size_t> indices) const {
        if (indices.size( ) != Rank( ))[[unlikely]] {
            Error("Tensor index count must equal Rank( )");
        }
        std::size_t offset = 0;
        std::ranges::for_each(std::views::iota(std::size_t{0}, indices.size( )), [&] (const std::size_t axis) {
            if (indices[axis] >= m_Dimensions[axis])[[unlikely]] {
                Error("Tensor index is out of range");
            }
            offset = offset * m_Dimensions[axis] + indices[axis];
        });
        return offset;
    }

    std::vector<std::size_t> m_Dimensions{};
    std::vector<T>           m_Data{};
};