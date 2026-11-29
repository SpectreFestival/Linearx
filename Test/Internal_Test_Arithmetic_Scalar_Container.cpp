#include <Linearx/Core/Arithmetic.hpp>

#include <iostream>

int main( ) {
    using Matrix = linearx::Matrix<int, 2, 3>;
    using Tensor = linearx::Tensor<int, 2, 3>;

    constexpr Matrix matrix{1, 2, 3, 4, 5, 6};
    constexpr Tensor tensor{1, 2, 3, 4, 5, 6};

    constexpr auto matrixRight = matrix + 2;
    constexpr auto matrixLeft  = 2 + matrix;
    constexpr auto tensorRight = tensor + 2;
    constexpr auto tensorLeft  = 2 + tensor;

    // ReSharper disable once CppRedundantBooleanExpressionArgument
    constexpr bool ok = matrixRight(0, 0) == 3 && matrixRight(1, 2) == 8
                     &&  matrixLeft(0, 0) == 3 &&  matrixLeft(1, 2) == 8
                     && tensorRight(0, 0) == 3 && tensorRight(1, 2) == 8
                     &&  tensorLeft(0, 0) == 3 &&  tensorLeft(1, 2) == 8;

    std::cout << (ok ? "matrix/tensor scalar arithmetic checks passed" : "FAILED") << '\n';
    return ok ? 0 : 1;
}
