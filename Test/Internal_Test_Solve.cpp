#include <Linearx/Algorithm/Solve.hpp>

#include <cmath>
#include <iostream>

namespace {
    std::size_t g_Total = 0;
    std::size_t g_Passed = 0;

    void Check(const char* name, const bool condition) {
        ++g_Total;
        if (condition) {
            ++g_Passed;
            return;
        }
        std::cerr << "FAILED " << name << '\n';
    }
}

int main( ) {
    using Matrix = linearx::Matrix<double, 0, 0>;
    using Vector = linearx::Vector<double, 0>;

    {
        const Matrix a = Matrix::From(2, 2, 4.0, 3.0, 2.0, 1.0);
        const Vector b = Vector::From(2, {10.0, 4.0});
        auto [x, ok] = linearx::Solve(a, b);
        Check("no-pivot solve", ok && std::abs(x[0] - 1.0) < 1e-12
                                  && std::abs(x[1] - 2.0) < 1e-12);
    }

    {
        const Matrix a = Matrix::From(2, 2, 0.0, 1.0, 1.0, 1.0);
        const Vector b = Vector::From(2, {1.0, 2.0});
        auto [x, ok] = linearx::Solve(a, b);
        Check("pivot solve", ok && std::abs(x[0] - 1.0) < 1e-12
                               && std::abs(x[1] - 1.0) < 1e-12);
    }

    {
        constexpr linearx::Matrix<double, 3, 3> a{4.0, 3.0, 2.0,
                                                  3.0, 4.0, 3.0,
                                                  2.0, 3.0, 4.0};
        constexpr linearx::Vector<double, 3> b{1.0, 2.0, 3.0};
        auto [x, ok] = linearx::Solve(a, b);
        const auto residual = a * x - b;
        Check("static solve", ok && residual[0] < 1e-12 && residual[1] < 1e-12
                              && residual[2] < 1e-12);
    }

    {
        constexpr linearx::Matrix<double, 3, 3, linearx::Layout::RowMajor> a{
                4.0, 3.0, 2.0,
                3.0, 4.0, 3.0,
                2.0, 3.0, 4.0};
        constexpr linearx::Vector<double, 3> b{1.0, 2.0, 3.0};
        auto [x, ok] = linearx::Solve(a, std::move(b));
        const auto residual = a * x - linearx::Vector<double, 3>{1.0, 2.0, 3.0};
        Check("static row-major solve", ok && residual[0] < 1e-12
                                        && residual[1] < 1e-12
                                        && residual[2] < 1e-12);
    }

    std::cout << "Solve checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
