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

using VectorDynamic = linearx::Vector<int, 0>;
using MatrixDynamic = linearx::Matrix<int, 0, 0>;
using TensorDynamic = linearx::Tensor<int, 0>;

static_assert(std::is_same_v<decltype(linearx::Expression::Comparsion(
                                                                      std::declval<int>( ),
                                                                      std::declval<const VectorDynamic&>( ),
                                                                      std::less{})),
                             linearx::Vector<std::uint8_t, 0>>);
static_assert(std::is_same_v<decltype(linearx::Expression::Comparsion(
                                                                      std::declval<const VectorDynamic&>( ),
                                                                      std::declval<int>( ),
                                                                      std::less{})),
                             linearx::Vector<std::uint8_t, 0>>);

int main( ) {
    const VectorDynamic vector = VectorDynamic::From(3, {1, 2, 3});

    const auto scalarLeft = linearx::Expression::Comparsion(2, vector, std::less{});
    Check("scalar-left vector", scalarLeft[0] == 0 && scalarLeft[1] == 0 && scalarLeft[2] == 1);

    const auto scalarRight = linearx::Expression::Comparsion(vector, 2, std::less{});
    Check("scalar-right vector", scalarRight[0] == 1 && scalarRight[1] == 0 && scalarRight[2] == 0);

    const auto convertedScalar = linearx::Expression::Comparsion(vector, 3.5, std::less{});
    Check("scalar conversion", convertedScalar[0] == 1 && convertedScalar[1] == 1
          && convertedScalar[2] == 0);

    const MatrixDynamic matrix = MatrixDynamic::From(2, 3, 1, 2, 3, 4, 5, 6);
    const auto matrixLeft = linearx::Expression::Comparsion(3, matrix, std::less{});
    const auto matrixRight = linearx::Expression::Comparsion(matrix, 3, std::less{});
    Check("scalar-left matrix", matrixLeft.Rows( ) == 2 && matrixLeft.Cols( ) == 3
          && matrixLeft(0, 0) == 0 && matrixLeft(1, 2) == 1);
    Check("scalar-right matrix", matrixRight.Rows( ) == 2 && matrixRight.Cols( ) == 3
          && matrixRight(0, 0) == 1 && matrixRight(1, 2) == 0);

    const TensorDynamic tensor = TensorDynamic::From({2, 3}, {1, 2, 3, 4, 5, 6});
    const auto tensorLeft = linearx::Expression::Comparsion(3, tensor, std::less{});
    const auto tensorRight = linearx::Expression::Comparsion(tensor, 3, std::less{});
    Check("scalar-left tensor", tensorLeft.Shape( ) == std::vector<std::size_t>{2, 3}
          && tensorLeft(0, 0) == 0 && tensorLeft(1, 2) == 1);
    Check("scalar-right tensor", tensorRight.Shape( ) == std::vector<std::size_t>{2, 3}
          && tensorRight(0, 0) == 1 && tensorRight(1, 2) == 0);

    std::cout << "scalar comparsion checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}