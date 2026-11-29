#include <Linearx/Core/Traits.hpp>

#include <cstdint>

int main( ) {
    using MatrixMask = linearx::Comparsion_Template<linearx::Matrix<int, 0, 0>>;
    using TensorMask = linearx::Comparsion_Template<linearx::Tensor<int, 0>>;

    MatrixMask matrix = MatrixMask::Ones(2, 3);
    TensorMask tensor = TensorMask::Ones({2, 3});

    const std::uint8_t* matrixData = matrix.Data( );
    const std::uint8_t* tensorData = tensor.Data( );
    return matrixData != nullptr && tensorData != nullptr
        && matrix(0, 0) == 1 && tensor(0, 0) == 1 ? 0 : 1;
}
