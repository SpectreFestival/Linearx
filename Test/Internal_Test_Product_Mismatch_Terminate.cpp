#include <Linearx/Core/Production.hpp>

int main( ) {
    using Matrix = linearx::Matrix<int, 0, 0>;
    const Matrix a = Matrix::Zeros(2, 2);
    const Matrix b = Matrix::Zeros(3, 3);
    const auto c = a * b;
    (void) c;
}
