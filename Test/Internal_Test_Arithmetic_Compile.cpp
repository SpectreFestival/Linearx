#include <Linearx/Core/Arithmetic.hpp>

#include <iostream>

int main( ) {
    using Vector = linearx::Vector<int, 0>;
    const Vector a = Vector::Ones(3);
    const Vector b = Vector::Ones(3);
    auto c = a + b;
    std::cout << c[0] << '\n';
}
