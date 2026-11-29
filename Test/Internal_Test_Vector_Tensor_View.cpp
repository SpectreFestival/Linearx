#include <Linearx/Core/View.hpp>
#include <Linearx/Core/Tensor.hpp>
#include <Linearx/Core/Vector.hpp>

#include <cstddef>
#include <iostream>
#include <type_traits>

namespace {
    std::size_t g_Total = 0;
    std::size_t g_Passed = 0;

    void Check(const char* name, const bool condition) {
        ++g_Total;
        if (condition) {
            ++g_Passed;
            return;
        }
        std::cerr << "FAILED " << name << '\n';
    }

    struct VectorLike {
        std::size_t SizeValue{};
        int* DataValue{};

        [[nodiscard]] [[maybe_unused]] std::size_t Size( ) const noexcept { return SizeValue; }
        // ReSharper disable once CppMemberFunctionMayBeConst
        [[nodiscard]] [[maybe_unused]] int* Data( ) noexcept { return DataValue; }
    };

    struct TensorLike {
        int* DataValue{};

        // ReSharper disable once CppMemberFunctionMayBeStatic
        [[nodiscard]] [[maybe_unused]] std::size_t Rank( ) const noexcept { return 3; }
        // ReSharper disable once CppMemberFunctionMayBeStatic
        [[nodiscard]] [[maybe_unused]] std::size_t Extent(const std::size_t axis) const noexcept {
            constexpr std::size_t extents[3]{2, 3, 4};
            return extents[axis];
        }
        // ReSharper disable once CppMemberFunctionMayBeConst
        [[nodiscard]] [[maybe_unused]] int* Data( ) noexcept { return DataValue; }
    };
}

int main( ) {
    int vectorStorage[4]{1, 2, 3, 4};
    VectorLike vectorLike{.SizeValue = 4, .DataValue = vectorStorage};
    linearx::VectorView vectorView = vectorLike;
    static_assert(std::is_same_v<decltype(vectorView), linearx::VectorView<int>>);
    Check("vector-like conversion", vectorView.Size( ) == 4 && vectorView[2] == 3);
    Check("vector span", vectorView.Span( ).size( ) == 4 && vectorView.Span( )[3] == 4);

    constexpr linearx::Vector<int, 4> staticVector{1, 2, 3, 4};
    linearx::VectorView staticVectorView = staticVector;
    Check("static vector conversion", staticVectorView.Size( ) == 4
                                       && staticVectorView[0] == 1
                                       && staticVectorView[3] == 4);

    const linearx::Vector<int, 0> dynamicVector = linearx::Vector<int, 0>::From(4, {1, 2, 3, 4});
    linearx::VectorView dynamicVectorView = dynamicVector;
    Check("dynamic vector conversion", dynamicVectorView.Size( ) == 4
                                        && dynamicVectorView[1] == 2);

    int tensorStorage[24]{};
    for (int index = 0; index < 24; ++index) {
        tensorStorage[index] = index;
    }
    TensorLike tensorLike{tensorStorage};
    linearx::TensorView tensorView = tensorLike;
    static_assert(std::is_same_v<decltype(tensorView), linearx::TensorView<int>>);
    Check("tensor-like conversion", tensorView.Rank( ) == 3 && tensorView.Size( ) == 24);
    Check("tensor extents", tensorView.Extent(0) == 2 && tensorView.Extent(1) == 3
                             && tensorView.Extent(2) == 4);
    Check("tensor indexing", tensorView(1, 2, 3) == 23 && tensorView(0, 1, 2) == 6);

    constexpr linearx::Tensor<int, 2, 3> staticTensor{1, 2, 3, 4, 5, 6};
    linearx::TensorView staticTensorView = staticTensor;
    Check("static tensor conversion", staticTensorView.Rank( ) == 2
                                       && staticTensorView.Extent(0) == 2
                                       && staticTensorView.Extent(1) == 3
                                       && staticTensorView(1, 2) == 6);

    linearx::Tensor<int, 0> dynamicTensor;
    dynamicTensor.Resize({2, 3});
    for (std::size_t index = 0; index < dynamicTensor.Size( ); ++index) {
        dynamicTensor.Data( )[index] = static_cast<int>(index + 1);
    }
    const linearx::TensorView dynamicTensorView = dynamicTensor;
    Check("dynamic tensor conversion", dynamicTensorView.Rank( ) == 2
                                        && dynamicTensorView.Shape( ).size( ) == 2
                                        && dynamicTensorView(1, 2) == 6);

    std::cout << "vector/tensor view checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
