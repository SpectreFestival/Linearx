#include <Linearx/Core/Production.hpp>

int main( ) {
    using Matrix = linearx::Matrix<int, 0, 0>;
    Matrix a = Matrix::Zeros(2, 2);
    const Matrix b = Matrix::Zeros(2, 3);
    a *= b;
}
