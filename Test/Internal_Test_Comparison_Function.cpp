#include <Linearx/Core/Expression.hpp>

#include <functional>

int main( ) {
    using Vector = linearx::Vector<int, 0>;
    const Vector a = Vector::Ones(3);
    const Vector b = Vector::Zeros(3);
    const auto result = linearx::Expression::Comparsion(a, b, std::less<>{});
    (void) result;
}
