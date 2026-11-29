#include <Linearx/Core/Assignment.hpp>

int main( ) {
    using Vector = linearx::Vector<int, 0>;
    Vector a = Vector::Ones(3);
    const Vector b = Vector::Ones(3);
    a += b;
}
