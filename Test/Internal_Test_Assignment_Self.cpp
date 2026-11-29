#include <Linearx/Core/Assignment.hpp>

#include <iostream>

int main( ) {
    using Vector = linearx::Vector<int, 0>;

    Vector a = Vector::From(3, {1, 2, 3});
    a += a;
    const bool plusOk = a[0] == 2 && a[1] == 4 && a[2] == 6;

    Vector b = Vector::From(3, {1, 2, 3});
    b *= 2;
    const bool scalarOk = b[0] == 2 && b[1] == 4 && b[2] == 6;

    std::cout << (plusOk ? "self assignment ok" : "self assignment FAILED") << '\n';
    std::cout << (scalarOk ? "scalar assignment ok" : "scalar assignment FAILED") << '\n';
    return plusOk && scalarOk ? 0 : 1;
}
