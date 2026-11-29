#include <Linearx/Core/Comparsion.hpp>

#include <cstdint>
#include <functional>

int main( ) {
    using Vector = linearx::Vector<int, 0>;
    const Vector a = Vector::From(3, {1, 2, 3});
    const Vector b = Vector::From(3, {1, 2, 4});

    const auto equal = a == b;
    const auto notEqual = a != b;
    const auto logicalAnd = a && b;
    const auto logicalOr = a || b;
    const auto greaterEqual = a >= b;
    const auto lessEqual = a <= b;
    const auto greater = a > b;
    const auto less = a < b;
    const auto scalarLeft = 2 < a;
    const auto scalarRight = a < 2;

    return equal[0] == 1 && notEqual[2] == 1
        && logicalAnd[0] == 1 && logicalOr[0] == 1
        && greaterEqual[0] == 1 && lessEqual[0] == 1
        && greater[2] == 0 && less[2] == 1
        && scalarLeft[2] == 1 && scalarRight[0] == 1 ? 0 : 1;
}
