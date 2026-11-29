#include <Linearx/Core/Arithmetic.hpp>

#include <iostream>

int main( ) {
    using Matrix = linearx::Matrix<int, 2, 3>;
    using Tensor = linearx::Tensor<int, 2, 3>;

    constexpr Matrix matrixA{1, 2, 3, 4, 5, 6};
    constexpr Matrix matrixB{6, 5, 4, 3, 2, 1};
    const auto matrixSum = matrixA + matrixB;
    const auto matrixDifference = matrixA - matrixB;

    constexpr Tensor tensorA{1, 2, 3, 4, 5, 6};
    constexpr Tensor tensorB{6, 5, 4, 3, 2, 1};
    const auto tensorSum = tensorA + tensorB;
    const auto tensorDifference = tensorA - tensorB;

    const bool ok = matrixSum(0, 0) == 7 && matrixSum(1, 2) == 7
                 && matrixDifference(0, 0) == -5 && matrixDifference(1, 2) == 5
                 && tensorSum(0, 0) == 7 && tensorSum(1, 2) == 7
                 && tensorDifference(0, 0) == -5 && tensorDifference(1, 2) == 5;

    std::cout << (ok ? "matrix/tensor arithmetic checks passed" : "FAILED") << '\n';
    return ok ? 0 : 1;
}
