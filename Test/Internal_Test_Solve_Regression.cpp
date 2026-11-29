#include <Linearx/Algorithm/Solve.hpp>

#include <cmath>
#include <iostream>

int main( ) {
    using Matrix = linearx::Matrix<double, 0, 0>;
    using Vector = linearx::Vector<double, 0>;

    const Matrix a = Matrix::From(2, 2, 4.0, 3.0, 2.0, 1.0);
    const Vector b = Vector::From(2, {10.0, 4.0});
    auto [x, ok] = linearx::Solve(a, b);

    std::cout << "ok=" << ok << " x=(" << x[0] << ", " << x[1] << ")\n";
    std::cout << "expected x=(1, 2)\n";
    return ok && std::abs(x[0] - 1.0) < 1e-12 && std::abs(x[1] - 2.0) < 1e-12 ? 0 : 1;
}
