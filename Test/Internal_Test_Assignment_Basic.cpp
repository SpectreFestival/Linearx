#include <Linearx/Core/Expression.hpp>

#include <functional>
#include <iostream>
#include <utility>

int main( ) {
    using Vector = linearx::Vector<int, 0>;

    Vector a = Vector::From(3, {1, 2, 3});
    const Vector b = Vector::From(3, {4, 5, 6});
    const Vector& result = linearx::Expression::Assignment(a, b, std::plus{});
    const bool containerOk = &result == &a && a[0] == 5 && a[1] == 7 && a[2] == 9;

    Vector scalar = Vector::From(3, {1, 2, 3});
    const Vector& scalarResult = linearx::Expression::Assignment(scalar, 2, std::multiplies{});
    const bool scalarOk = &scalarResult == &scalar && scalar[0] == 2 && scalar[1] == 4 && scalar[2] == 6;

    std::cout << (containerOk ? "container assignment ok" : "container assignment FAILED") << '\n';
    std::cout << (scalarOk ? "scalar assignment ok" : "scalar assignment FAILED") << '\n';
    return containerOk && scalarOk ? 0 : 1;
}
