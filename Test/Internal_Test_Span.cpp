#include <Linearx/Core/Vector.hpp>
#include <Linearx/Core/Matrix.hpp>
#include <Linearx/Core/Tensor.hpp>

#include <iostream>
#include <ranges>
#include <span>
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

static_assert(std::ranges::contiguous_range<const VectorStatic&>);
static_assert(std::ranges::contiguous_range<const VectorDynamic&>);
static_assert(std::ranges::contiguous_range<const MatrixStatic&>);
static_assert(std::ranges::contiguous_range<const MatrixDynamic&>);
static_assert(std::ranges::contiguous_range<const TensorStatic&>);
static_assert(std::ranges::contiguous_range<const TensorDynamic&>);

static_assert(std::ranges::sized_range<const VectorStatic&>);
static_assert(std::ranges::sized_range<const VectorDynamic&>);
static_assert(std::ranges::sized_range<const MatrixStatic&>);
static_assert(std::ranges::sized_range<const MatrixDynamic&>);
static_assert(std::ranges::sized_range<const TensorStatic&>);
static_assert(std::ranges::sized_range<const TensorDynamic&>);

static_assert(std::is_constructible_v<std::span<const int>, const VectorStatic&>);
static_assert(std::is_constructible_v<std::span<const int>, const VectorDynamic&>);
static_assert(std::is_constructible_v<std::span<const int>, const MatrixStatic&>);
static_assert(std::is_constructible_v<std::span<const int>, const MatrixDynamic&>);
static_assert(std::is_constructible_v<std::span<const int>, const TensorStatic&>);
static_assert(std::is_constructible_v<std::span<const int>, const TensorDynamic&>);

static_assert(std::is_constructible_v<std::span<int>, VectorStatic&>);
static_assert(std::is_constructible_v<std::span<int>, VectorDynamic&>);
static_assert(std::is_constructible_v<std::span<int>, MatrixStatic&>);
static_assert(std::is_constructible_v<std::span<int>, MatrixDynamic&>);
static_assert(std::is_constructible_v<std::span<int>, TensorStatic&>);
static_assert(std::is_constructible_v<std::span<int>, TensorDynamic&>);

static_assert(std::is_convertible_v<const VectorStatic&, std::span<const int>>);
static_assert(std::is_convertible_v<const MatrixStatic&, std::span<const int>>);
static_assert(std::is_convertible_v<const TensorStatic&, std::span<const int>>);

static_assert(std::is_constructible_v<std::span<const int, 3>, const VectorStatic&>);
static_assert(std::is_constructible_v<std::span<const int, 6>, const MatrixStatic&>);
static_assert(std::is_constructible_v<std::span<const int, 6>, const TensorStatic&>);
static_assert(!std::is_convertible_v<const VectorStatic&, std::span<const int, 3>>);

int main( ) {
    const VectorStatic vectorStatic{1, 2, 3};
    VectorDynamic vectorDynamic = VectorDynamic::From(5, {1, 2, 3, 4, 5});
    const MatrixStatic matrixStatic{1, 2, 3, 4, 5, 6};
    MatrixDynamic matrixDynamic = MatrixDynamic::From(2, 3, 1, 2, 3, 4, 5, 6);
    const TensorStatic tensorStatic{1, 2, 3, 4, 5, 6};
    TensorDynamic tensorDynamic = TensorDynamic::From({2, 3}, {1, 2, 3, 4, 5, 6});
    VectorDynamic vectorEmpty;
    MatrixDynamic matrixEmpty;
    TensorDynamic tensorEmpty;

    const std::span<const int> spanVectorStatic = vectorStatic;
    std::span<const int> spanVectorDynamic = vectorDynamic;
    const std::span<const int> spanMatrixStatic = matrixStatic;
    std::span<const int> spanMatrixDynamic = matrixDynamic;
    const std::span<const int> spanTensorStatic = tensorStatic;
    std::span<const int> spanTensorDynamic = tensorDynamic;
    const std::span<const int> spanVectorEmpty = vectorEmpty;
    const std::span<const int> spanMatrixEmpty = matrixEmpty;
    const std::span<const int> spanTensorEmpty = tensorEmpty;

    Check("vector static size", spanVectorStatic.size( ) == 3);
    Check("vector dynamic size", spanVectorDynamic.size( ) == 5);
    Check("matrix static size", spanMatrixStatic.size( ) == 6);
    Check("matrix dynamic size", spanMatrixDynamic.size( ) == 6);
    Check("tensor static size", spanTensorStatic.size( ) == 6);
    Check("tensor dynamic size", spanTensorDynamic.size( ) == 6);
    Check("vector empty size", spanVectorEmpty.size( ) == 0);
    Check("matrix empty size", spanMatrixEmpty.size( ) == 0);
    Check("tensor empty size", spanTensorEmpty.size( ) == 0);

    Check("vector data", spanVectorStatic.data( ) == vectorStatic.Data( ));
    Check("matrix data", spanMatrixStatic.data( ) == matrixStatic.Data( ));
    Check("tensor data", spanTensorStatic.data( ) == tensorStatic.Data( ));

    Check("matrix static storage order", spanMatrixStatic[0] == 1 && spanMatrixStatic[1] == 4 && spanMatrixStatic[2] == 2);
    Check("tensor static order", spanTensorStatic[0] == 1 && spanTensorStatic[5] == 6);

    std::span<int> mutableSpan = vectorDynamic;
    mutableSpan[1] = 20;
    Check("mutable span writes through", vectorDynamic[1] == 20);

    const std::span<const int, 3> fixedVectorSpan{vectorStatic};
    const std::span<const int, 6> fixedMatrixSpan{matrixStatic};
    const std::span<const int, 6> fixedTensorSpan{tensorStatic};
    Check("fixed vector span", fixedVectorSpan.size( ) == 3);
    Check("fixed matrix span", fixedMatrixSpan.size( ) == 6);
    Check("fixed tensor span", fixedTensorSpan.size( ) == 6);

    std::cout << "span checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
