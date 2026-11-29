// Verification for Linearx/Core/Tensor.hpp — compile with:
//   g++.exe -std=c++20 -Wall -Wextra -I A:\Linmxv\include Internal_Test_Tensor_Exception.cpp -o Internal_Test_Tensor_Exception.exe

#define LINEARX_ENABLE_EXCEPTION

#include <Linearx/Core/Tensor.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
    std::size_t g_Checks = 0;
    std::size_t g_Failures = 0;

    void Check(const bool condition, const char* const expression, const int line) {
        ++g_Checks;
        if (!condition) {
            ++g_Failures;
            std::cerr << "FAILED: " << expression << " (line " << line << ")\n";
        }
    }

    [[nodiscard]] auto Iota(const std::size_t count) {
        return std::views::iota(std::size_t{0}, count);
    }

    template <typename Function>
    bool ThrowsOutOfRange(Function&& function) {
        try {
            function( );
        } catch (const std::runtime_error&) {
            return true;
        } catch (...) {
            return false;
        }
        return false;
    }

    template <typename Tensor>
    void FillRowMajor(Tensor& tensor) {
        std::ranges::for_each(Iota(tensor.Size( )), [&] (const std::size_t index) {
            tensor.Data( )[index] = static_cast<int>(index);
        });
    }

    template <typename Tensor>
    bool IsRowMajor(Tensor& tensor) {
        return std::ranges::all_of(Iota(tensor.Size( )), [&] (const std::size_t index) {
            return tensor.Data( )[index] == static_cast<int>(index);
        });
    }
}

#define CHECK(...) Check(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __LINE__)

static_assert(linearx::Tensor<int, 2, 3>::Size( ) == 6);
static_assert(linearx::Tensor<int, 2, 3>::Rank( ) == 2);
static_assert(linearx::Tensor<int, 2, 3>::Extent(0) == 2);
static_assert(linearx::Tensor<int, 2, 3>::Extent(1) == 3);
static_assert(!linearx::Tensor<int, 2, 3>::Empty( ));
static_assert(linearx::Tensor<int, 3, 2, 2>::Size( ) == 12);
static_assert(linearx::Tensor<int, 3, 2, 2>::Rank( ) == 3);
static_assert(linearx::Tensor<int, 3, 2, 2>::Extent(2) == 2);

int main( ) {
    // --------------------------------------------------------------------------------------
    // Static 2 x 3 tensor.
    // --------------------------------------------------------------------------------------
    linearx::Tensor<int, 2, 3> t23;
    CHECK(t23.Size( ) == 6);
    CHECK(t23.Rank( ) == 2);
    CHECK(t23.Extent(0) == 2);
    CHECK(t23.Extent(1) == 3);
    CHECK(!t23.Empty( ));
    CHECK(t23.Data( ) != nullptr);
    CHECK(std::ranges::all_of(t23, [](const int value) { return value == 0; }));

    const std::size_t runtimeAxis = 1;
    CHECK(t23.Extent(runtimeAxis) == 3);

    std::ranges::for_each(Iota(2), [&] (const std::size_t rowIndex) {
        std::ranges::for_each(Iota(3), [&] (const std::size_t colIndex) {
            t23(rowIndex, colIndex) = static_cast<int>(rowIndex * 3 + colIndex);
        });
    });

    CHECK(t23(0, 0) == 0);
    CHECK(t23(0, 2) == 2);
    CHECK(t23(1, 0) == 3);
    CHECK(t23(1, 2) == 5);
    CHECK(t23.Data( )[0] == t23(0, 0));
    CHECK(t23.Data( )[2] == t23(0, 2));
    CHECK(t23.Data( )[3] == t23(1, 0));
    CHECK(t23.Data( )[5] == t23(1, 2));
    CHECK(IsRowMajor(t23));
    CHECK(std::accumulate(t23.begin( ), t23.end( ), 0) == 15);
    CHECK(std::distance(t23.cbegin( ), t23.cend( )) == 6);
    CHECK(*t23.rbegin( ) == 5);
    CHECK(*t23.crbegin( ) == 5);
    CHECK(std::distance(t23.rbegin( ), t23.rend( )) == 6);

    const linearx::Tensor<int, 2, 3>& c23 = t23;
    CHECK(c23(1, 2) == 5);
    CHECK(c23.Data( ) == t23.Data( ));
    CHECK(c23.begin( ) == t23.cbegin( ));
    CHECK(c23.end( ) - c23.begin( ) == 6);
    CHECK(*c23.crbegin( ) == 5);

    const auto fromPack = linearx::Tensor<int, 2, 3>::From(0, 1, 2, 3, 4, 5);
    CHECK(fromPack(0, 1) == 1);
    CHECK(fromPack(1, 2) == 5);

    const auto fromList = linearx::Tensor<int, 2, 3>::From({0, 1, 2, 3, 4, 5});
    CHECK(fromList(1, 0) == 3);

    std::array<int, 6> sourceValues{0, 1, 2, 3, 4, 5};
    const auto fromSpan = linearx::Tensor<int, 2, 3>::From(std::span<int>{sourceValues});
    CHECK(fromSpan(1, 1) == 4);

    const linearx::Tensor<int, 2, 3> fromConstructor(std::span<int>{sourceValues});
    CHECK(fromConstructor(0, 2) == 2);

    const linearx::Tensor<int, 2, 3> fromShortList({1, 2});
    CHECK(fromShortList(0, 0) == 1);
    CHECK(fromShortList(1, 2) == 0);

    // --------------------------------------------------------------------------------------
    // Static 3 x 2 x 2 tensor.
    // --------------------------------------------------------------------------------------
    linearx::Tensor<int, 3, 2, 2> t322;
    CHECK(t322.Size( ) == 12);
    CHECK(t322.Rank( ) == 3);
    CHECK(t322.Extent(0) == 3);
    CHECK(t322.Extent(1) == 2);
    CHECK(t322.Extent(2) == 2);
    CHECK(!t322.Empty( ));
    CHECK(std::ranges::all_of(t322, [](const int value) { return value == 0; }));

    std::ranges::for_each(Iota(3), [&] (const std::size_t firstIndex) {
        std::ranges::for_each(Iota(2), [&] (const std::size_t secondIndex) {
            std::ranges::for_each(Iota(2), [&] (const std::size_t thirdIndex) {
                t322(firstIndex, secondIndex, thirdIndex) = static_cast<int>(firstIndex * 4 + secondIndex * 2 + thirdIndex);
            });
        });
    });

    CHECK(t322(0, 0, 0) == 0);
    CHECK(t322(0, 1, 1) == 3);
    CHECK(t322(1, 0, 1) == 5);
    CHECK(t322(2, 1, 1) == 11);
    CHECK(t322.Data( )[11] == t322(2, 1, 1));
    CHECK(t322.Data( )[5] == t322(1, 0, 1));
    CHECK(IsRowMajor(t322));

    const linearx::Tensor<int, 3, 2, 2>& c322 = t322;
    CHECK(c322(2, 1, 0) == 10);
    CHECK(c322.Data( )[10] == 10);
    CHECK(*c322.crbegin( ) == 11);

    FillRowMajor(t322);
    CHECK(t322(1, 1, 0) == 6);
    CHECK(t322(2, 0, 1) == 9);

    // --------------------------------------------------------------------------------------
    // Dynamic tensor: construction, extents, row-major addressing.
    // --------------------------------------------------------------------------------------
    linearx::Tensor<int, 0> emptyTensor;
    CHECK(emptyTensor.Size( ) == 0);
    CHECK(emptyTensor.Rank( ) == 0);
    CHECK(emptyTensor.Empty( ));
    CHECK(emptyTensor.Data( ) == nullptr);
    CHECK(emptyTensor.Shape( ).empty( ));
    CHECK(emptyTensor.begin( ) == emptyTensor.end( ));

    linearx::Tensor<int, 0> d23({2, 3});
    CHECK(d23.Size( ) == 6);
    CHECK(d23.Rank( ) == 2);
    CHECK(d23.Extent(0) == 2);
    CHECK(d23.Extent(1) == 3);
    CHECK(d23.Shape( ) == std::vector<std::size_t>{2, 3});
    CHECK(!d23.Empty( ));
    CHECK(d23.Capacity( ) >= d23.Size( ));
    CHECK(std::ranges::all_of(d23, [](const int value) { return value == 0; }));

    std::ranges::for_each(Iota(d23.Extent(0)), [&] (const std::size_t rowIndex) {
        std::ranges::for_each(Iota(d23.Extent(1)), [&] (const std::size_t colIndex) {
            d23(rowIndex, colIndex) = static_cast<int>(rowIndex * d23.Extent(1) + colIndex);
        });
    });

    CHECK(d23(0, 0) == 0);
    CHECK(d23(0, 2) == 2);
    CHECK(d23(1, 0) == 3);
    CHECK(d23(1, 2) == 5);
    CHECK(d23.Data( )[5] == 5);
    CHECK(IsRowMajor(d23));
    CHECK(std::distance(d23.cbegin( ), d23.cend( )) == 6);
    CHECK(*d23.rbegin( ) == 5);
    CHECK(*d23.crbegin( ) == 5);

    const std::array<std::size_t, 3> dimensions{3, 2, 2};
    linearx::Tensor<int, 0> d322(std::span<const std::size_t>{dimensions});
    CHECK(d322.Size( ) == 12);
    CHECK(d322.Rank( ) == 3);
    CHECK(d322.Extent(0) == 3);
    CHECK(d322.Extent(1) == 2);
    CHECK(d322.Extent(2) == 2);
    CHECK(d322.Shape( ) == std::vector<std::size_t>(dimensions.begin( ), dimensions.end( )));
    CHECK(std::ranges::all_of(d322, [](const int value) { return value == 0; }));

    d322(2, 1, 1) = 11;
    d322(1, 0, 1) = 5;
    CHECK(d322.Data( )[11] == 11);
    CHECK(d322.Data( )[5] == 5);

    const linearx::Tensor<int, 0>& cd322 = d322;
    CHECK(cd322(2, 1, 1) == 11);
    CHECK(cd322.Data( )[5] == 5);
    CHECK(*cd322.crbegin( ) == d322.Data( )[11]);

    const auto dynamicFrom = linearx::Tensor<int, 0>::From({2, 3}, {1, 2, 3, 4, 5, 6});
    CHECK(dynamicFrom.Size( ) == 6);
    CHECK(dynamicFrom(0, 0) == 1);
    CHECK(dynamicFrom(1, 2) == 6);

    std::array<std::size_t, 2> sourceDimensions{2, 3};
    std::array<int, 6> sourceElements{1, 2, 3, 4, 5, 6};
    const auto dynamicFromSpan = linearx::Tensor<int, 0>::From(std::span<const std::size_t>{sourceDimensions}, std::span<int>{sourceElements});
    CHECK(dynamicFromSpan(1, 2) == 6);

    // --------------------------------------------------------------------------------------
    // Dynamic tensor: Reshape keeps the storage, rejects a mismatched product.
    // --------------------------------------------------------------------------------------
    std::vector<int> snapshot(d23.begin( ), d23.end( ));
    d23.Reshape({3, 2});
    CHECK(d23.Shape( ) == std::vector<std::size_t>{3, 2});
    CHECK(d23.Size( ) == 6);
    CHECK(std::ranges::equal(d23, snapshot));
    CHECK(d23(1, 0) == 2);
    CHECK(d23(2, 1) == 5);

    d23.Reshape({4, 2});
    CHECK(d23.Shape( ) == std::vector<std::size_t>{3, 2});
    CHECK(std::ranges::equal(d23, snapshot));

    const std::array<std::size_t, 3> reshapedDimensions{2, 1, 3};
    d23.Reshape(std::span<const std::size_t>{reshapedDimensions});
    CHECK(d23.Shape( ) == std::vector<std::size_t>(reshapedDimensions.begin( ), reshapedDimensions.end( )));
    CHECK(std::ranges::equal(d23, snapshot));
    CHECK(d23(1, 0, 2) == 5);

    // --------------------------------------------------------------------------------------
    // Dynamic tensor: Resize reallocates and zero-fills.
    // --------------------------------------------------------------------------------------
    d322.Resize({2, 2, 2});
    CHECK(d322.Size( ) == 8);
    CHECK(d322.Rank( ) == 3);
    CHECK(d322.Shape( ) == std::vector<std::size_t>{2, 2, 2});
    CHECK(d322(0, 0, 0) == 0);
    CHECK(d322(1, 1, 1) == 0);

    d322.Resize({2, 3});
    CHECK(d322.Size( ) == 6);
    CHECK(d322.Rank( ) == 2);
    CHECK(d322.Shape( ) == std::vector<std::size_t>{2, 3});

    d322.Resize(std::span<const std::size_t>{dimensions});
    CHECK(d322.Size( ) == 12);
    CHECK(d322.Shape( ) == std::vector<std::size_t>(dimensions.begin( ), dimensions.end( )));

    d23.Reshape({3, 2});
    CHECK(d23.Shape( ) == std::vector<std::size_t>{3, 2});

    // --------------------------------------------------------------------------------------
    // Dynamic tensor: run-time index validation.
    // --------------------------------------------------------------------------------------
    CHECK(ThrowsOutOfRange([&] { (void) d23(0); }));
    CHECK(ThrowsOutOfRange([&] { (void) d23(0, 0, 0); }));
    CHECK(ThrowsOutOfRange([&] { (void) d23(3, 0); }));
    CHECK(ThrowsOutOfRange([&] { (void) d23(0, 2); }));
    CHECK(ThrowsOutOfRange([&] { (void) cd322(0); }));
    CHECK(ThrowsOutOfRange([&] { (void) cd322(3, 0, 0); }));
    CHECK(ThrowsOutOfRange([&] { (void) d23.Extent(7); }));

    const std::array<std::size_t, 1> singleIndex{0};
    CHECK(ThrowsOutOfRange([&] { (void) d23(std::span<const std::size_t>{singleIndex}); }));
    CHECK(ThrowsOutOfRange([&] { (void) d23({1, 2, 3}); }));

    const std::array<std::size_t, 2> validIndices{1, 1};
    CHECK(d23(1, 1) == 3);
    CHECK(d23(std::span<const std::size_t>{validIndices}) == 3);
    CHECK(d23({1, 1}) == 3);

    std::cout << "checks passed: " << (g_Checks - g_Failures) << "/" << g_Checks << "\n";
    if (g_Failures != 0) {
        std::cerr << "checks failed: " << g_Failures << "\n";
        return 1;
    }
    return 0;
}
