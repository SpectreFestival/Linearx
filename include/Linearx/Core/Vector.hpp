/**
 * @file Vector.hpp
 * @brief Dense vector with a compile-time extent or a run-time extent.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 */

#pragma once

#include <cstddef>

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace linearx {
    /**
     * @brief Dense vector of `N` elements.
     *
     * @tparam T Element type.
     * @tparam N Number of elements; `0` selects the run-time extent specialization.
     */
    template <typename T, std::size_t N>
    class Vector;
}

/**
 * @brief Vector whose extent is a template argument.
 *
 * @tparam T Element type.
 * @tparam N Number of elements; must be greater than zero.
 */
template <typename T, std::size_t N>
class linearx::Vector {
public:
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

    static_assert(N != 0, "Extent of linearx::Vector<T, N> must be greater than zero");

    /**
     * @brief Builds a vector from a parameter pack.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param args Values assigned from index 0 upwards.
     * @return Constructed vector; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static Vector From(Args&&... args) noexcept {
        return Vector(std::forward<Args>(args)...);
    }

    /**
     * @brief Builds a vector from an initializer list.
     *
     * @param args Values assigned from index 0 upwards.
     * @return Constructed vector; missing values are zero.
     */
    [[nodiscard]] static Vector From(const std::initializer_list<T> args) noexcept {
        return Vector(args);
    }

    /**
     * @brief Builds a vector from a span.
     *
     * @param args Source elements.
     * @return Constructed vector; missing values are zero.
     */
    [[nodiscard]] static Vector From(const std::span<T, N> args) noexcept {
        return Vector(args);
    }

    /**
     * @brief Default constructor.
     *
     * @post Every element is value-initialized.
     */
    constexpr Vector( ) noexcept = default;

    /**
     * @brief Constructs a vector from a parameter pack.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param args Values assigned from index 0 upwards.
     *
     * @post Elements not covered by `args` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Vector(Args&&... args) noexcept
        : m_Data{static_cast<T>(std::forward<Args>(args))...} {}

    /**
     * @brief Constructs a vector from a span.
     *
     * @param args Source elements.
     *
     * @post At most `N` elements are copied; the remainder keeps `T{}`.
     */
    constexpr explicit Vector(const std::span<T, N> args) noexcept {
        std::ranges::copy_n(args.begin( ), std::min(N, args.size( )), m_Data);
    }

    /**
     * @brief Constructs a vector from an initializer list.
     *
     * @param args Source elements.
     *
     * @post At most `N` elements are copied; the remainder keeps `T{}`.
     */
    constexpr Vector(const std::initializer_list<T> args) noexcept {
        std::ranges::copy_n(args.begin( ), std::min(N, args.size( )), m_Data);
    }

    /**
     * @brief Returns the element count.
     *
     * @return `N`.
     */
    [[nodiscard]] static consteval std::size_t Size( ) noexcept {
        return N;
    }

    /**
     * @brief Returns the element count the vector can hold.
     *
     * @return `N`, identical to `Size( )`.
     */
    [[nodiscard]] static consteval std::size_t Capacity( ) noexcept {
        return N;
    }

    /**
     * @brief Reports whether the vector holds no elements.
     *
     * @return Always `false`, because `N` is greater than zero.
     */
    [[nodiscard]] static consteval bool Empty( ) noexcept {
        return false;
    }

    /**
     * @brief Returns a reference to an element.
     *
     * @param index Position of the element.
     * @return Reference to the element.
     *
     * @pre `index < N`
     */
    [[nodiscard]] constexpr T& operator[](const std::size_t index) noexcept {
        return m_Data[index];
    }

    /**
     * @brief Returns a const reference to an element.
     *
     * @param index Position of the element.
     * @return Const reference to the element.
     *
     * @pre `index < N`
     */
    [[nodiscard]] constexpr const T& operator[](const std::size_t index) const noexcept {
        return m_Data[index];
    }

    /**
     * @brief Returns a pointer to the first element.
     *
     * @return Pointer valid for `N` consecutive elements.
     */
    [[nodiscard]] constexpr T* Data( ) noexcept {
        return std::addressof(m_Data[0]);
    }

    /**
     * @brief Returns a const pointer to the first element.
     *
     * @return Const pointer valid for `N` consecutive elements.
     */
    [[nodiscard]] constexpr const T* Data( ) const noexcept {
        return std::addressof(m_Data[0]);
    }

    /**
     * @brief Returns an iterator to the first element.
     *
     * @return Iterator to position 0.
     */
    [[nodiscard]] constexpr iterator begin( ) noexcept {
        return m_Data;
    }

    /**
     * @brief Returns an iterator one past the last element.
     *
     * @return Iterator to position `N`.
     */
    [[nodiscard]] constexpr iterator end( ) noexcept {
        return m_Data + N;
    }

    /**
     * @brief Returns a const iterator to the first element.
     *
     * @return Const iterator to position 0.
     */
    [[nodiscard]] constexpr const_iterator begin( ) const noexcept {
        return m_Data;
    }

    /**
     * @brief Returns a const iterator one past the last element.
     *
     * @return Const iterator to position `N`.
     */
    [[nodiscard]] constexpr const_iterator end( ) const noexcept {
        return m_Data + N;
    }

    /**
     * @brief Returns a const iterator to the first element.
     *
     * @return Const iterator to position 0.
     */
    [[nodiscard]] constexpr const_iterator cbegin( ) const noexcept {
        return m_Data;
    }

    /**
     * @brief Returns a const iterator one past the last element.
     *
     * @return Const iterator to position `N`.
     */
    [[nodiscard]] constexpr const_iterator cend( ) const noexcept {
        return m_Data + N;
    }

    /**
     * @brief Returns a reverse iterator to the last element.
     *
     * @return Reverse iterator pointing at position `N - 1`.
     */
    [[nodiscard]] constexpr reverse_iterator rbegin( ) noexcept {
        return reverse_iterator{end( )};
    }

    /**
     * @brief Returns a reverse iterator one before the first element.
     *
     * @return Reverse iterator pointing one before position 0.
     */
    [[nodiscard]] constexpr reverse_iterator rend( ) noexcept {
        return reverse_iterator{begin( )};
    }

    /**
     * @brief Returns a const reverse iterator to the last element.
     *
     * @return Const reverse iterator pointing at position `N - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator rbegin( ) const noexcept {
        return const_reverse_iterator{end( )};
    }

    /**
     * @brief Returns a const reverse iterator one before the first element.
     *
     * @return Const reverse iterator pointing one before position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator rend( ) const noexcept {
        return const_reverse_iterator{begin( )};
    }

    /**
     * @brief Returns a const reverse iterator to the last element.
     *
     * @return Const reverse iterator pointing at position `N - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator crbegin( ) const noexcept {
        return const_reverse_iterator{cend( )};
    }

    /**
     * @brief Returns a const reverse iterator one before the first element.
     *
     * @return Const reverse iterator pointing one before position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator crend( ) const noexcept {
        return const_reverse_iterator{cbegin( )};
    }

    /**
     * @brief Creates a vector whose elements are all one.
     *
     * @return Vector with every element set to `T{1}`.
     */
    [[nodiscard]] static constexpr Vector Ones( ) noexcept {
        Vector result{};
        std::fill(result.begin( ), result.end( ), T{1});
        return result;
    }

    /**
     * @brief Creates a vector whose elements are all zero.
     *
     * @return Value-initialized vector.
     */
    [[nodiscard]] static constexpr Vector Zeros( ) noexcept {
        return Vector{};
    }

    /**
     * @brief Creates a vector filled with random values.
     *
     * @return Vector sampled from the default distribution with the default engine.
     *
     * @note `bool` uses a binomial distribution; integral types use `[0, 1]`; floating types
     *       use `[0, 1)`.
     */
    [[nodiscard]] static Vector Randn( ) {
        Vector result{};
        std::generate(result.begin( ), result.end( ), [ ] { return SampleDefault(DefaultEngine( )); });
        return result;
    }

    /**
     * @brief Creates a vector filled with random values in a range.
     *
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Vector sampled uniformly.
     *
     * @pre `minimum <= maximum`
     * @note Integral and `bool` elements use a closed interval; floating elements use
     *       `[minimum, maximum)`.
     * @note `bool` samples `binomial(maximum - minimum, 0.5)` and offsets it by `minimum`.
     */
    [[nodiscard]] static Vector Randn(const T& minimum, const T& maximum) {
        Vector result{};
        std::generate(result.begin( ), result.end( ), [&minimum, &maximum] { return SampleRange(DefaultEngine( ), minimum, maximum); });
        return result;
    }

    /**
     * @brief Creates a vector filled with random values from a caller-supplied generator.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param generator Generator to draw from.
     * @return Vector sampled from the default distribution.
     */
    template <typename Generator>
    requires std::uniform_random_bit_generator<std::remove_cvref_t<Generator>>
    [[nodiscard]] static Vector Randn(Generator&& generator) {
        Vector result{};
        std::generate(result.begin( ), result.end( ), [&generator] { return SampleDefault(generator); });
        return result;
    }

    /**
     * @brief Creates a value-initialized vector with the same shape.
     *
     * @return Vector of the same size whose elements are `T{}`.
     */
    [[nodiscard]] constexpr Vector Like( ) const noexcept {
        return Vector{};
    }

    /**
     * @brief Creates an independent copy of this vector.
     *
     * @return Deep copy of the vector.
     */
    [[nodiscard]] constexpr Vector Clone( ) const {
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
     * @note The view remains valid only while this vector is alive and not resized.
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
     * @note The view remains valid only while this vector is alive and not resized.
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
        static_assert(std::is_arithmetic_v<T>, "linearx::Vector Randn requires an arithmetic element type");
        if constexpr (std::is_same_v<T, bool>) {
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
        static_assert(std::is_arithmetic_v<T>, "linearx::Vector Randn requires an arithmetic element type");
        if constexpr (std::is_same_v<T, bool>) {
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

    T m_Data[N]{};
};

/**
 * @brief Vector whose extent is fixed at run time.
 *
 * @tparam T Element type.
 */
template <typename T>
class linearx::Vector<T, 0> {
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
     * @brief Builds a vector of compile-time extent from a parameter pack.
     *
     * @tparam N Number of elements.
     * @tparam Args Value types; each must be convertible to `T`.
     * @param args Values assigned from index 0 upwards.
     * @return Constructed vector; missing values are zero.
     */
    template <std::size_t N, typename... Args>
    [[nodiscard]] static Vector From(Args&&... args) noexcept {
        return Vector(N, std::forward<Args>(args)...);
    }

    /**
     * @brief Builds a vector of compile-time extent from an initializer list.
     *
     * @tparam N Number of elements.
     * @param args Values assigned from index 0 upwards.
     * @return Constructed vector; missing values are zero.
     */
    [[nodiscard]] static Vector From(const std::initializer_list<T> args) noexcept {
        return Vector(args.size( ), args);
    }

    /**
     * @brief Builds a vector of compile-time extent from a span.
     *
     * @tparam N Number of elements.
     * @param args Source elements.
     * @return Constructed vector; missing values are zero.
     */
    [[nodiscard]] static Vector From(const std::span<T> args) noexcept {
        return Vector(args.size( ), args);
    }

    /**
     * @brief Builds a vector of run-time extent from a parameter pack.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param args Values assigned from index 0 upwards.
     * @return Constructed vector; missing values are zero.
     */
    template <typename... Args>
    [[nodiscard]] static Vector From(Args&&... args) noexcept {
        return Vector(std::forward<Args>(args)...);
    }

    /**
     * @brief Builds a vector of run-time extent from an initializer list.
     *
     * @param n Number of elements.
     * @param args Values assigned from index 0 upwards.
     * @return Constructed vector; missing values are zero.
     */
    [[nodiscard]] static Vector From(const std::size_t n, const std::initializer_list<T> args) noexcept {
        return Vector(n, args);
    }

    /**
     * @brief Builds a vector of run-time extent from a span.
     *
     * @param n Number of elements.
     * @param args Source elements.
     * @return Constructed vector; missing values are zero.
     */
    [[nodiscard]] static Vector From(const std::size_t n, const std::span<T> args) noexcept {
        return Vector(n, args);
    }

    /**
     * @brief Default constructor.
     *
     * @post `Size( ) == 0`.
     */
    constexpr Vector( ) noexcept = default;

    /**
     * @brief Constructs a vector of `n` elements filled with one value.
     *
     * @param n Number of elements.
     * @param initializeState Value assigned to every element.
     *
     * @post `Size( ) == n`.
     */
    constexpr explicit Vector(const std::size_t n, const T& initializeState = T{}) noexcept
        : m_Data(n, initializeState) {}

    /**
     * @brief Constructs a vector of `n` elements from a parameter pack.
     *
     * @tparam Args Value types; each must be convertible to `T`.
     * @param args Values assigned from index 0 upwards.
     *
     * @post Elements not covered by `args` keep `T{}`.
     */
    template <typename... Args> requires ((std::is_convertible_v<Args, T>) && ...)
    constexpr explicit Vector(Args&&... args) noexcept
        : m_Data{static_cast<T>(std::forward<Args>(args))...} {}

    /**
     * @brief Constructs a vector of `n` elements from an initializer list.
     *
     * @param n Number of elements.
     * @param args Source elements.
     *
     * @post At most `n` elements are copied; the remainder keeps `T{}`.
     */
    constexpr explicit Vector(const std::size_t n, const std::initializer_list<T> args) noexcept
        : m_Data(n) {
        std::ranges::copy_n(args.begin( ), std::min(n, args.size( )), m_Data.begin( ));
    }

    /**
     * @brief Constructs a vector of `n` elements from a span.
     *
     * @param n Number of elements.
     * @param args Source elements.
     *
     * @post At most `n` elements are copied; the remainder keeps `T{}`.
     */
    constexpr explicit Vector(const std::size_t n, const std::span<T> args) noexcept
        : m_Data(n) {
        std::ranges::copy_n(args.begin( ), std::min(n, args.size( )), m_Data.begin( ));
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
     * @brief Returns the element count the vector can hold without reallocating.
     *
     * @return Current capacity; never less than `Size( )`.
     */
    [[nodiscard]] constexpr std::size_t Capacity( ) const noexcept {
        return m_Data.capacity( );
    }

    /**
     * @brief Reports whether the vector holds no elements.
     *
     * @return `true` when `Size( ) == 0`.
     */
    [[nodiscard]] constexpr bool Empty( ) const noexcept {
        return m_Data.empty( );
    }

    /**
     * @brief Changes the number of elements.
     *
     * @param n New element count.
     *
     * @post `Size( ) == n`; new elements keep `T{}`, removed elements are dropped.
     */
    void Resize(const std::size_t n) {
        m_Data.resize(n);
    }

    /**
     * @brief Returns a reference to an element.
     *
     * @param index Position of the element.
     * @return Reference to the element.
     *
     * @pre `index < Size( )`
     */
    [[nodiscard]] constexpr T& operator[](const std::size_t index) noexcept {
        return m_Data[index];
    }

    /**
     * @brief Returns a const reference to an element.
     *
     * @param index Position of the element.
     * @return Const reference to the element.
     *
     * @pre `index < Size( )`
     */
    [[nodiscard]] constexpr const T& operator[](const std::size_t index) const noexcept {
        return m_Data[index];
    }

    /**
     * @brief Returns a pointer to the first element.
     *
     * @return Pointer valid for `Size( )` consecutive elements.
     *
     * @note Returns `nullptr` when the vector holds no elements.
     */
    [[nodiscard]] constexpr T* Data( ) noexcept {
        return m_Data.data( );
    }

    /**
     * @brief Returns a const pointer to the first element.
     *
     * @return Const pointer valid for `Size( )` consecutive elements.
     *
     * @note Returns `nullptr` when the vector holds no elements.
     */
    [[nodiscard]] constexpr const T* Data( ) const noexcept {
        return m_Data.data( );
    }

    /**
     * @brief Returns an iterator to the first element.
     *
     * @return Iterator to position 0.
     */
    [[nodiscard]] constexpr iterator begin( ) noexcept {
        return m_Data.begin( );
    }

    /**
     * @brief Returns an iterator one past the last element.
     *
     * @return Iterator to position `Size( )`.
     */
    [[nodiscard]] constexpr iterator end( ) noexcept {
        return m_Data.end( );
    }

    /**
     * @brief Returns a const iterator to the first element.
     *
     * @return Const iterator to position 0.
     */
    [[nodiscard]] constexpr const_iterator begin( ) const noexcept {
        return m_Data.begin( );
    }

    /**
     * @brief Returns a const iterator one past the last element.
     *
     * @return Const iterator to position `Size( )`.
     */
    [[nodiscard]] constexpr const_iterator end( ) const noexcept {
        return m_Data.end( );
    }

    /**
     * @brief Returns a const iterator to the first element.
     *
     * @return Const iterator to position 0.
     */
    [[nodiscard]] constexpr const_iterator cbegin( ) const noexcept {
        return m_Data.cbegin( );
    }

    /**
     * @brief Returns a const iterator one past the last element.
     *
     * @return Const iterator to position `Size( )`.
     */
    [[nodiscard]] constexpr const_iterator cend( ) const noexcept {
        return m_Data.cend( );
    }

    /**
     * @brief Returns a reverse iterator to the last element.
     *
     * @return Reverse iterator pointing at position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr reverse_iterator rbegin( ) noexcept {
        return m_Data.rbegin( );
    }

    /**
     * @brief Returns a reverse iterator one before the first element.
     *
     * @return Reverse iterator pointing one before position 0.
     */
    [[nodiscard]] constexpr reverse_iterator rend( ) noexcept {
        return m_Data.rend( );
    }

    /**
     * @brief Returns a const reverse iterator to the last element.
     *
     * @return Const reverse iterator pointing at position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator rbegin( ) const noexcept {
        return m_Data.rbegin( );
    }

    /**
     * @brief Returns a const reverse iterator one before the first element.
     *
     * @return Const reverse iterator pointing one before position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator rend( ) const noexcept {
        return m_Data.rend( );
    }

    /**
     * @brief Returns a const reverse iterator to the last element.
     *
     * @return Const reverse iterator pointing at position `Size( ) - 1`.
     */
    [[nodiscard]] constexpr const_reverse_iterator crbegin( ) const noexcept {
        return m_Data.crbegin( );
    }

    /**
     * @brief Returns a const reverse iterator one before the first element.
     *
     * @return Const reverse iterator pointing one before position 0.
     */
    [[nodiscard]] constexpr const_reverse_iterator crend( ) const noexcept {
        return m_Data.crend( );
    }

    /**
     * @brief Creates a vector of `n` elements whose values are all one.
     *
     * @param n Number of elements.
     * @return Vector of size `n` with every element set to `T{1}`.
     */
    [[nodiscard]] static constexpr Vector Ones(const std::size_t n) {
        Vector result(n);
        std::fill(result.begin( ), result.end( ), T{1});
        return result;
    }

    /**
     * @brief Creates a vector of `n` elements whose values are all zero.
     *
     * @param n Number of elements.
     * @return Value-initialized vector of size `n`.
     */
    [[nodiscard]] static constexpr Vector Zeros(const std::size_t n) {
        return Vector(n);
    }

    /**
     * @brief Creates a vector of `n` random values.
     *
     * @param n Number of elements.
     * @return Vector sampled from the default distribution with the default engine.
     *
     * @note `bool` uses a binomial distribution; integral types use `[0, 1]`; floating types
     *       use `[0, 1)`.
     */
    [[nodiscard]] static Vector Randn(const std::size_t n) {
        Vector result(n);
        std::generate(result.begin( ), result.end( ), [ ] { return SampleDefault(DefaultEngine( )); });
        return result;
    }

    /**
     * @brief Creates a vector of `n` random values in a range.
     *
     * @param n Number of elements.
     * @param minimum Lower bound.
     * @param maximum Upper bound.
     * @return Vector sampled uniformly.
     *
     * @pre `minimum <= maximum`
     * @note Integral and `bool` elements use a closed interval; floating elements use
     *       `[minimum, maximum)`.
     * @note `bool` samples `binomial(maximum - minimum, 0.5)` and offsets it by `minimum`.
     */
    [[nodiscard]] static Vector Randn(const std::size_t n, const T& minimum, const T& maximum) {
        Vector result(n);
        std::generate(result.begin( ), result.end( ), [&minimum, &maximum] { return SampleRange(DefaultEngine( ), minimum, maximum); });
        return result;
    }

    /**
     * @brief Creates a vector of `n` random values from a caller-supplied generator.
     *
     * @tparam Generator Uniform random bit generator type.
     * @param n Number of elements.
     * @param generator Generator to draw from.
     * @return Vector sampled from the default distribution.
     */
    template <typename Generator>
    requires std::uniform_random_bit_generator<std::remove_cvref_t<Generator>>
    [[nodiscard]] static Vector Randn(const std::size_t n, Generator&& generator) {
        Vector result(n);
        std::generate(result.begin( ), result.end( ), [&generator] { return SampleDefault(generator); });
        return result;
    }

    /**
     * @brief Creates a value-initialized vector with the same shape.
     *
     * @return Vector of the same size whose elements are `T{}`.
     */
    [[nodiscard]] constexpr Vector Like( ) const {
        return Vector(Size( ));
    }

    /**
     * @brief Creates an independent copy of this vector.
     *
     * @return Deep copy of the vector.
     */
    [[nodiscard]] constexpr Vector Clone( ) const {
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
     * @note The view remains valid only while this vector is alive and not resized.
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
     * @note The view remains valid only while this vector is alive and not resized.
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
        static_assert(std::is_arithmetic_v<T>, "linearx::Vector Randn requires an arithmetic element type");
        if constexpr (std::is_same_v<T, bool>) {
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
        static_assert(std::is_arithmetic_v<T>, "linearx::Vector Randn requires an arithmetic element type");
        if constexpr (std::is_same_v<T, bool>) {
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

    std::vector<T> m_Data{};
};