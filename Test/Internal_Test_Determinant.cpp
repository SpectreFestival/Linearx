#include <Linearx/Algorithm/Determinant.hpp>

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
    using RowMajorMatrix = linearx::Matrix<double, 0, 0, linearx::Layout::RowMajor>;

    {
        const Matrix matrix = Matrix::From(2, 2, 4.0, 3.0, 2.0, 1.0);
        Check("2x2 determinant", std::abs(linearx::Determinate(matrix) + 2.0) < 1e-12);
    }

    {
        const Matrix matrix = Matrix::From(2, 2, 0.0, 1.0, 1.0, 1.0);
        Check("pivot determinant", std::abs(linearx::Determinate(matrix) + 1.0) < 1e-12);
    }

    {
        const Matrix matrix = Matrix::From(3, 3,
                                           1.0, 2.0, 3.0,
                                           0.0, 1.0, 4.0,
                                           5.0, 6.0, 0.0);
        Check("3x3 determinant", std::abs(linearx::Determinate(matrix) - 1.0) < 1e-12);
    }

    {
        const Matrix matrix = Matrix::From(2, 2, 1.0, 2.0, 2.0, 4.0);
        Check("singular determinant", linearx::Determinate(matrix) == 0.0);
    }

    {
        constexpr linearx::Matrix<double, 3, 3> matrix{1.0, 2.0, 3.0,
                                                       0.0, 1.0, 4.0,
                                                       5.0, 6.0, 0.0};
        Check("static determinant", std::abs(linearx::Determinate(matrix) - 1.0) < 1e-12);
    }

    {
        const RowMajorMatrix matrix = RowMajorMatrix::From(3, 3,
                                                          1.0, 2.0, 3.0,
                                                          0.0, 1.0, 4.0,
                                                          5.0, 6.0, 0.0);
        Check("row-major determinant", std::abs(linearx::Determinate(matrix) - 1.0) < 1e-12);
    }

    {
        Matrix matrix = Matrix::From(3, 3,
                                     1.0, 2.0, 3.0,
                                     0.0, 1.0, 4.0,
                                     5.0, 6.0, 0.0);
        const linearx::MatrixView view = matrix;
        Check("view determinant", std::abs(linearx::Internal_Determinant(view) - 1.0) < 1e-12);
    }

    {
        const Matrix matrix = Matrix::From(3, 3,
                                           1.0, 2.0, 3.0,
                                           0.0, 1.0, 4.0,
                                           5.0, 6.0, 0.0);
        Matrix copy = matrix;
        Check("rvalue determinant", std::abs(linearx::Determinate(std::move(copy)) - 1.0) < 1e-12);
    }

    std::cout << "Determinate checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
