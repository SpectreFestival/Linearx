#include <Linearx/Core/Expression.hpp>

#include <cstdint>
#include <functional>
#include <iostream>
#include <type_traits>
#include <vector>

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
}

using VectorStatic  = linearx::Vector<int, 3>;
using VectorDynamic = linearx::Vector<int, 0>;
using MatrixStatic  = linearx::Matrix<int, 2, 3>;
using MatrixDynamic = linearx::Matrix<int, 0, 0>;
using TensorStatic  = linearx::Tensor<int, 2, 3>;
using TensorDynamic = linearx::Tensor<int, 0>;

static_assert(std::is_same_v<decltype(linearx::Expression::Comparsion(
                                 std::declval<const VectorStatic&>( ),
                                 std::declval<const VectorStatic&>( ),
                                 std::less{ })),
                             linearx::Vector<std::uint8_t, 3>>);
static_assert(std::is_same_v<decltype(linearx::Expression::Comparsion(
                                 std::declval<const VectorDynamic&>( ),
                                 std::declval<const VectorDynamic&>( ),
                                 std::less{ })),
                             linearx::Vector<std::uint8_t, 0>>);

int main( ) {
    constexpr VectorStatic vectorA{1, 2, 3};
    constexpr VectorStatic vectorB{2, 2, 2};
    const auto vectorMask = linearx::Expression::Comparsion(vectorA, vectorB, std::less{});
    Check("static vector mask", vectorMask[0] == 1 && vectorMask[1] == 0 && vectorMask[2] == 0);

    constexpr MatrixStatic matrixA{1, 2, 3, 4, 5, 6};
    constexpr MatrixStatic matrixB{6, 5, 4, 3, 2, 1};
    const auto matrixMask = linearx::Expression::Comparsion(matrixA, matrixB, std::less{});
    Check("static matrix mask", matrixMask.Rows( ) == 2 && matrixMask.Cols( ) == 3
                                && matrixMask(0, 0) == 1 && matrixMask(1, 0) == 0);

    constexpr TensorStatic tensorA{1, 2, 3, 4, 5, 6};
    constexpr TensorStatic tensorB{6, 5, 4, 3, 2, 1};
    const auto tensorMask = linearx::Expression::Comparsion(tensorA, tensorB, std::less{});
    // ReSharper disable once CppRedundantBooleanExpressionArgument
    // ReSharper disable once CppRedundantBooleanExpressionArgument
    // ReSharper disable once CppRedundantBooleanExpressionArgument
    Check("static tensor mask", tensorMask.Rank( ) == 2 && tensorMask.Extent(0) == 2
          && tensorMask.Extent(1) == 3
          && tensorMask(0, 0) == 1 && tensorMask(1, 0) == 0);

    const VectorDynamic vectorDynamicA = VectorDynamic::From(3, {1, 2, 3});
    const VectorDynamic vectorDynamicB = VectorDynamic::From(3, {2, 2, 2});
    const auto vectorDynamicMask = linearx::Expression::Comparsion(vectorDynamicA, vectorDynamicB, std::less{});
    Check("dynamic vector mask", vectorDynamicMask.Size( ) == 3
                                 && vectorDynamicMask[0] == 1
                                 && vectorDynamicMask[1] == 0
                                 && vectorDynamicMask[2] == 0);

    const MatrixDynamic matrixDynamicA = MatrixDynamic::From(2, 3, 1, 2, 3, 4, 5, 6);
    const MatrixDynamic matrixDynamicB = MatrixDynamic::From(2, 3, 6, 5, 4, 3, 2, 1);
    const auto matrixDynamicMask = linearx::Expression::Comparsion(matrixDynamicA, matrixDynamicB, std::less{});
    Check("dynamic matrix mask", matrixDynamicMask.Rows( ) == 2 && matrixDynamicMask.Cols( ) == 3
                                 && matrixDynamicMask(0, 0) == 1 && matrixDynamicMask(1, 2) == 0);

    const TensorDynamic tensorDynamicA = TensorDynamic::From({2, 3}, {1, 2, 3, 4, 5, 6});
    const TensorDynamic tensorDynamicB = TensorDynamic::From({2, 3}, {6, 5, 4, 3, 2, 1});
    const auto tensorDynamicMask = linearx::Expression::Comparsion(tensorDynamicA, tensorDynamicB, std::less{});
    Check("dynamic tensor mask", tensorDynamicMask.Shape( ) == std::vector<std::size_t>{2, 3}
                                 && tensorDynamicMask(0, 0) == 1
                                 && tensorDynamicMask(1, 2) == 0);

    std::cout << "comparsion checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
