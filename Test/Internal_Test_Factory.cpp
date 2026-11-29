#include <Linearx/Core/Vector.hpp>
#include <Linearx/Core/Matrix.hpp>
#include <Linearx/Core/Tensor.hpp>

#include <algorithm>
#include <iostream>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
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
using MatrixSquare  = linearx::Matrix<int, 3, 3>;
using MatrixDynamic = linearx::Matrix<int, 0, 0>;
using TensorStatic  = linearx::Tensor<int, 2, 3>;
using TensorDynamic = linearx::Tensor<int, 0>;

template <typename T>
concept HasIdentity = requires { T::Identity( ); };

static_assert(HasIdentity<MatrixSquare>);
static_assert(!HasIdentity<MatrixStatic>);
static_assert(std::is_same_v<decltype(std::declval<VectorStatic&>( ).Span( )), std::span<int>>);
static_assert(std::is_same_v<decltype(std::declval<const VectorStatic&>( ).Span( )), std::span<const int>>);
static_assert(std::is_same_v<decltype(std::declval<MatrixStatic&>( ).Span( )), std::span<int>>);
static_assert(std::is_same_v<decltype(std::declval<const TensorDynamic&>( ).Span( )), std::span<const int>>);

int main( ) {

    constexpr auto vectorOnes = VectorStatic::Ones( );
    constexpr auto vectorZeros = VectorStatic::Zeros( );
    Check("vector ones size", vectorOnes.Size( ) == 3);
    Check("vector ones values", std::ranges::all_of(vectorOnes, [ ](const int value) { return value == 1; }));
    Check("vector zeros", std::ranges::all_of(vectorZeros, [ ](const int value) { return value == 0; }));

    const auto vectorDynamicOnes = VectorDynamic::Ones(4);
    const auto vectorDynamicZeros = VectorDynamic::Zeros(4);
    Check("vector dynamic ones", vectorDynamicOnes.Size( ) == 4 && std::ranges::all_of(vectorDynamicOnes, [ ](const int value) { return value == 1; }));
    Check("vector dynamic zeros", vectorDynamicZeros.Size( ) == 4 && std::ranges::all_of(vectorDynamicZeros, [ ](const int value) { return value == 0; }));

    const auto vectorLike = vectorDynamicOnes.Like( );
    constexpr auto vectorStaticLike = vectorOnes.Like( );
    Check("vector like dynamic", vectorLike.Size( ) == 4 && std::ranges::all_of(vectorLike, [ ](const int value) { return value == 0; }));
    Check("vector like static", vectorStaticLike.Size( ) == 3 && std::ranges::all_of(vectorStaticLike, [ ](const int value) { return value == 0; }));

    auto vectorSource = VectorDynamic::Ones(3);
    auto vectorClone = vectorSource.Clone( );
    vectorClone[0] = 9;
    Check("vector clone deep", vectorSource[0] == 1 && vectorClone[0] == 9);
    auto vectorStaticClone = vectorOnes.Clone( );
    vectorStaticClone[0] = 9;
    Check("vector static clone", vectorOnes[0] == 1 && vectorStaticClone[0] == 9);

    VectorStatic sequenceVector{1, 2, 3};
    Check("vector span default", sequenceVector.Span( ).size( ) == 3 && sequenceVector.Span( ).data( ) == sequenceVector.Data( ));
    Check("vector span negative end", sequenceVector.Span(1, -1).size( ) == 1 && sequenceVector.Span(1, -1)[0] == 2);
    Check("vector span absolute end", sequenceVector.Span(1, 100).size( ) == 2 && sequenceVector.Span(1, 100)[1] == 3);
    Check("vector span clamp begin", sequenceVector.Span(10).empty( ));
    Check("vector span clamp negative", sequenceVector.Span(0, -10).empty( ));
    constexpr VectorStatic constVector{1, 2, 3};
    Check("vector const span", constVector.Span(1, -1).size( ) == 1 && constVector.Span(1, -1)[0] == 2);
    Check("vector dynamic span", vectorDynamicOnes.Span(1, -1).size( ) == 2);

    constexpr auto matrixOnes = MatrixStatic::Ones( );
    constexpr auto matrixZeros = MatrixStatic::Zeros( );
    Check("matrix ones", std::ranges::all_of(matrixOnes, [ ](const int value) { return value == 1; }));
    Check("matrix zeros", std::ranges::all_of(matrixZeros, [ ](const int value) { return value == 0; }));
    Check("matrix like", matrixZeros.Like( ).Rows( ) == 2 && matrixZeros.Like( ).Cols( ) == 3
                        && std::ranges::all_of(matrixZeros.Like( ), [ ](const int value) { return value == 0; }));

    auto matrixClone = matrixOnes.Clone( );
    matrixClone(0, 0) = 9;
    Check("matrix clone deep", matrixOnes(0, 0) == 1 && matrixClone(0, 0) == 9);

    const auto matrixIdentity = MatrixSquare::Identity( );
    Check("matrix identity diagonal", matrixIdentity(0, 0) == 1 && matrixIdentity(1, 1) == 1 && matrixIdentity(2, 2) == 1);
    Check("matrix identity off diagonal", matrixIdentity(0, 1) == 0 && matrixIdentity(2, 0) == 0);
    const auto matrixRowMajorIdentity = linearx::Matrix<int, 3, 3, linearx::Layout::RowMajor>::Identity( );
    Check("matrix identity rowmajor", matrixRowMajorIdentity(0, 0) == 1 && matrixRowMajorIdentity(2, 2) == 1 && matrixRowMajorIdentity(1, 2) == 0);

    const auto matrixDynamicOnes = MatrixDynamic::Ones(2, 3);
    const auto matrixDynamicZeros = MatrixDynamic::Zeros(2, 3);
    const auto matrixDynamicIdentity = MatrixDynamic::Identity(3);
    Check("matrix dynamic ones", matrixDynamicOnes.Rows( ) == 2 && matrixDynamicOnes.Cols( ) == 3
                                && std::ranges::all_of(matrixDynamicOnes, [ ](const int value) { return value == 1; }));
    Check("matrix dynamic zeros", matrixDynamicZeros.Rows( ) == 2 && matrixDynamicZeros.Cols( ) == 3
                                 && std::ranges::all_of(matrixDynamicZeros, [ ](const int value) { return value == 0; }));
    Check("matrix dynamic identity", matrixDynamicIdentity.Rows( ) == 3 && matrixDynamicIdentity.Cols( ) == 3
                                    && matrixDynamicIdentity(0, 0) == 1 && matrixDynamicIdentity(2, 2) == 1
                                    && matrixDynamicIdentity(0, 2) == 0);
    Check("matrix dynamic like", matrixDynamicOnes.Like( ).Rows( ) == 2 && matrixDynamicOnes.Like( ).Cols( ) == 3
                                && std::ranges::all_of(matrixDynamicOnes.Like( ), [ ](const int value) { return value == 0; }));

    auto matrixDynamicClone = matrixDynamicOnes.Clone( );
    matrixDynamicClone(0, 0) = 9;
    Check("matrix dynamic clone deep", matrixDynamicOnes(0, 0) == 1 && matrixDynamicClone(0, 0) == 9);

    constexpr MatrixStatic logicalMatrix{1, 2, 3, 4, 5, 6};
    const std::span<const int> matrixStorage = logicalMatrix.Span( );
    Check("matrix span size", matrixStorage.size( ) == 6);
    Check("matrix span storage order", matrixStorage[0] == 1 && matrixStorage[1] == 4 && matrixStorage[2] == 2 && matrixStorage[5] == 6);
    Check("matrix span negative end", logicalMatrix.Span(1, -1).size( ) == 4);
    Check("matrix span clamp", logicalMatrix.Span(0, 100).size( ) == 6 && logicalMatrix.Span(10).empty( ));

    constexpr auto tensorOnes = TensorStatic::Ones( );
    constexpr auto tensorZeros = TensorStatic::Zeros( );
    Check("tensor ones", std::ranges::all_of(tensorOnes, [ ](const int value) { return value == 1; }));
    Check("tensor zeros", std::ranges::all_of(tensorZeros, [ ](const int value) { return value == 0; }));
    Check("tensor like", tensorOnes.Like( ).Rank( ) == 2
                         && std::ranges::all_of(tensorOnes.Like( ), [ ](const int value) { return value == 0; }));

    auto tensorClone = tensorOnes.Clone( );
    tensorClone(0, 0) = 9;
    Check("tensor clone deep", tensorOnes(0, 0) == 1 && tensorClone(0, 0) == 9);

    constexpr TensorStatic logicalTensor{1, 2, 3, 4, 5, 6};
    const std::span<const int> tensorStorage = logicalTensor.Span( );
    Check("tensor span order", tensorStorage.size( ) == 6 && tensorStorage[0] == 1 && tensorStorage[5] == 6);
    Check("tensor span negative end", logicalTensor.Span(1, -1).size( ) == 4 && logicalTensor.Span(1, -1)[0] == 2);

    const auto tensorDynamicOnes = TensorDynamic::Ones({2, 3});
    const auto tensorDynamicZeros = TensorDynamic::Zeros({2, 3});
    Check("tensor dynamic ones", tensorDynamicOnes.Rank( ) == 2 && tensorDynamicOnes.Size( ) == 6
                                 && std::ranges::all_of(tensorDynamicOnes, [ ](const int value) { return value == 1; }));
    Check("tensor dynamic zeros", tensorDynamicZeros.Rank( ) == 2 && tensorDynamicZeros.Size( ) == 6
                                  && std::ranges::all_of(tensorDynamicZeros, [ ](const int value) { return value == 0; }));
    const auto tensorDynamicLike = tensorDynamicOnes.Like( );
    Check("tensor dynamic like", tensorDynamicLike.Shape( ) == std::vector<std::size_t>{2, 3}
                                 && std::ranges::all_of(tensorDynamicLike, [ ](const int value) { return value == 0; }));

    auto tensorDynamicClone = tensorDynamicOnes.Clone( );
    tensorDynamicClone(0, 0) = 9;
    Check("tensor dynamic clone deep", tensorDynamicOnes(0, 0) == 1 && tensorDynamicClone(0, 0) == 9);

    Check("tensor dynamic span", tensorDynamicOnes.Span(1, -1).size( ) == 4);
    Check("tensor dynamic span empty", tensorDynamicOnes.Span(3, 3).empty( ));
    const auto tensorDynamicRange = TensorDynamic::Randn({2, 3}, -1, 1);
    Check("tensor dynamic randn range", tensorDynamicRange.Shape( ) == std::vector<std::size_t>{2, 3}
                                         && std::ranges::all_of(tensorDynamicRange, [ ](const int value) { return value >= -1 && value <= 1; }));

    const VectorDynamic emptyVector;
    const MatrixDynamic emptyMatrix;
    const TensorDynamic emptyTensor;
    Check("empty vector span", emptyVector.Span( ).empty( ) && emptyVector.Span(0, -1).empty( ));
    Check("empty matrix span", emptyMatrix.Span( ).empty( ) && emptyMatrix.Span(0, -1).empty( ));
    Check("empty tensor span", emptyTensor.Span( ).empty( ) && emptyTensor.Span(0, -1).empty( ));
    Check("empty vector like", emptyVector.Like( ).Size( ) == 0);
    Check("empty matrix like", emptyMatrix.Like( ).Size( ) == 0 && emptyMatrix.Like( ).Rows( ) == 0);
    Check("empty tensor like", emptyTensor.Like( ).Size( ) == 0 && emptyTensor.Like( ).Rank( ) == 0);

    const auto vectorRandomDefault = VectorStatic::Randn( );
    Check("vector randn default range", std::ranges::all_of(vectorRandomDefault, [ ](const int value) { return value >= 0 && value <= 1; }));
    const auto vectorRandomRange = VectorStatic::Randn(5, 7);
    Check("vector randn range", std::ranges::all_of(vectorRandomRange, [ ](const int value) { return value >= 5 && value <= 7; }));
    const auto vectorDynamicRandom = VectorDynamic::Randn(64, -2, 2);
    Check("vector dynamic randn range", vectorDynamicRandom.Size( ) == 64
                                        && std::ranges::all_of(vectorDynamicRandom, [ ](const int value) { return value >= -2 && value <= 2; }));

    std::mt19937 generatorA{42};
    std::mt19937 generatorB{42};
    const auto vectorRandomA = VectorStatic::Randn(generatorA);
    const auto vectorRandomB = VectorStatic::Randn(generatorB);
    Check("vector randn generator reproducible", std::ranges::equal(vectorRandomA, vectorRandomB));
    Check("vector dynamic randn generator", VectorDynamic::Randn(8, generatorA).Size( ) == 8);

    const auto matrixRandom = MatrixStatic::Randn(1, 1);
    Check("matrix randn fixed", std::ranges::all_of(matrixRandom, [ ](const int value) { return value == 1; }));
    const auto matrixDynamicRandom = MatrixDynamic::Randn(2, 3, -1, 1);
    Check("matrix dynamic randn", matrixDynamicRandom.Size( ) == 6
                                 && std::ranges::all_of(matrixDynamicRandom, [ ](const int value) { return value >= -1 && value <= 1; }));

    const auto tensorRandom = TensorStatic::Randn(1, 1);
    Check("tensor randn fixed", std::ranges::all_of(tensorRandom, [ ](const int value) { return value == 1; }));
    const auto tensorDynamicRandom = TensorDynamic::Randn({2, 3}, generatorA);
    Check("tensor dynamic randn generator", tensorDynamicRandom.Shape( ) == std::vector<std::size_t>{2, 3});

    const auto boolVector = linearx::Vector<bool, 8>::Randn( );
    Check("bool randn size", boolVector.Size( ) == 8);
    const auto boolRange = linearx::Vector<bool, 8>::Randn(true, true);
    Check("bool randn fixed", std::ranges::all_of(boolRange, [ ](const bool value) { return value; }));
    constexpr auto boolOnes = linearx::Vector<bool, 4>::Ones( );
    constexpr auto boolZeros = linearx::Vector<bool, 4>::Zeros( );
    Check("bool ones", std::ranges::all_of(boolOnes, [ ](const bool value) { return value; }));
    Check("bool zeros", std::ranges::all_of(boolZeros, [ ](const bool value) { return !value; }));

    const auto doubleRandom = linearx::Vector<double, 16>::Randn(1.5, 2.5);
    Check("double randn range", std::ranges::all_of(doubleRandom, [ ](const double value) { return value >= 1.5 && value < 2.5; }));
    const auto doubleDefault = linearx::Vector<double, 16>::Randn( );
    Check("double randn default", std::ranges::all_of(doubleDefault, [ ](const double value) { return value >= 0.0 && value < 1.0; }));

    std::cout << "factory checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
