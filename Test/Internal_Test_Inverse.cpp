#include <Linearx/Algorithm/Inverse.hpp>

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

    template <typename Matrix>
    bool IsIdentity(const Matrix& matrix) {
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                const double expected = row == col ? 1.0 : 0.0;
                if (std::abs(matrix(row, col) - expected) > 1e-12) {
                    return false;
                }
            }
        }
        return true;
    }
}

int main( ) {
    using Matrix = linearx::Matrix<double, 0, 0>;
    using RowMajorMatrix = linearx::Matrix<double, 0, 0, linearx::Layout::RowMajor>;

    {
        const Matrix matrix = Matrix::From(2, 2, 4.0, 3.0, 2.0, 1.0);
        auto [inverse, success] = linearx::Inverse(matrix);
        Check("2x2 success", success);
        Check("2x2 values", std::abs(inverse(0, 0) + 0.5) < 1e-12
                            && std::abs(inverse(0, 1) - 1.5) < 1e-12
                            && std::abs(inverse(1, 0) - 1.0) < 1e-12
                            && std::abs(inverse(1, 1) + 2.0) < 1e-12);
        Check("2x2 residual", IsIdentity(matrix * inverse));
    }

    {
        const Matrix matrix = Matrix::From(2, 2, 0.0, 1.0, 1.0, 1.0);
        auto [inverse, success] = linearx::Inverse(matrix);
        Check("pivot inverse", success && IsIdentity(matrix * inverse));
    }

    {
        Matrix matrix = Matrix::From(3, 3,
                                     4.0, 3.0, 2.0,
                                     3.0, 4.0, 3.0,
                                     2.0, 3.0, 4.0);
        auto [inverse, success] = linearx::Inverse(std::move(matrix));
        Check("3x3 runtime inverse", success && IsIdentity(inverse * Matrix::From(3, 3,
                                                                                  4.0, 3.0, 2.0,
                                                                                  3.0, 4.0, 3.0,
                                                                                  2.0, 3.0, 4.0)));
    }

    {
        constexpr linearx::Matrix<double, 3, 3> matrix{4.0, 3.0, 2.0,
                                                       3.0, 4.0, 3.0,
                                                       2.0, 3.0, 4.0};
        auto [inverse, success] = linearx::Inverse(matrix);
        Check("static inverse", success);
        Check("static residual", IsIdentity(matrix * inverse));
    }

    {
        const RowMajorMatrix matrix = RowMajorMatrix::From(3, 3,
                                                           4.0, 3.0, 2.0,
                                                           3.0, 4.0, 3.0,
                                                           2.0, 3.0, 4.0);
        auto [inverse, success] = linearx::Inverse(matrix);
        Check("rowmajor inverse", success && IsIdentity(matrix * inverse));
    }

    {
        const Matrix matrix = Matrix::From(2, 2, 1.0, 2.0, 2.0, 4.0);
        Matrix original = matrix;
        auto [inverse, success] = linearx::Inverse(std::move(original));
        Check("singular rejected", !success);
        Check("singular unchanged", inverse(0, 0) == 1.0 && inverse(0, 1) == 2.0
                                    && inverse(1, 0) == 2.0 && inverse(1, 1) == 4.0);
    }

    {
        Matrix matrix = Matrix::From(2, 2, 4.0, 3.0, 2.0, 1.0);
        const Matrix original = matrix;
        linearx::MatrixView view = matrix;
        const bool success = linearx::InplaceInverse(view);
        Check("view inverse", success && IsIdentity(original * matrix));
    }

    std::cout << "Inverse checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
