#include <Linearx/Algorithm/Rank.hpp>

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
        constexpr linearx::Matrix<double, 3, 3> matrix{1.0, 0.0, 0.0,
                                                       0.0, 2.0, 0.0,
                                                       0.0, 0.0, 3.0};
        Check("static full rank", linearx::Rank(matrix) == 3);
    }

    {
        const Matrix matrix = Matrix::From(3, 3,
                                           1.0, 2.0, 3.0,
                                           2.0, 4.0, 6.0,
                                           0.0, 1.0, 1.0);
        Check("rank deficient", linearx::Rank(matrix) == 2);
    }

    {
        const Matrix matrix = Matrix::From(2, 3,
                                           1.0, 2.0, 3.0,
                                           4.0, 5.0, 6.0);
        Check("2x3 full row rank", linearx::Rank(matrix) == 2);
    }

    {
        const RowMajorMatrix matrix = RowMajorMatrix::From(3, 2,
                                                           1.0, 2.0,
                                                           3.0, 4.0,
                                                           5.0, 6.0);
        Check("3x2 full column rank", linearx::Rank(matrix) == 2);
    }

    {
        const Matrix matrix = Matrix::Zeros(4, 5);
        Check("zero rank", linearx::Rank(matrix) == 0);
    }

    {
        constexpr linearx::Matrix<int, 2, 3> matrix{1, 2, 3, 4, 5, 6};
        Check("integer rank", linearx::Rank(matrix) == 2);
    }

    {
        const Matrix matrix = Matrix::From(2, 2, 1.0, 1.0, 1.0, 1.0);
        const linearx::MatrixView view = matrix;
        Check("view rank", linearx::Internal_Rank(view, 0.0) == 1);
    }

    {
        const Matrix matrix = Matrix::From(2, 2, 1.0, 1.0, 1.0, 1.0 + 1e-10);
        Check("explicit tolerance", linearx::Rank(matrix, 1e-8) == 1);
    }

    std::cout << "Rank checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
