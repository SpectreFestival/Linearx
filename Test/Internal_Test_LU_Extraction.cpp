#include <Linearx/Algorithm/LU.hpp>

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
    bool CheckExtraction(const Matrix& packed) {
        auto lower = packed;
        auto upper = packed;
        linearx::MatrixView lowerView = lower;
        linearx::MatrixView upperView = upper;
        linearx::Internal_Lower_Matrix_From_LU(lowerView);
        linearx::Internal_Upper_Matrix_From_LU(upperView);

        const typename Matrix::Scalar tolerance = 1e-12;
        for (std::size_t row = 0; row < packed.Rows( ); ++row) {
            for (std::size_t col = 0; col < packed.Cols( ); ++col) {
                const auto lowerValue = (row > col)
                        ? packed(row, col)
                        : (row == col ? typename Matrix::Scalar{1} : typename Matrix::Scalar{});
                if (std::abs(lower(row, col) - lowerValue) > tolerance) {
                    return false;
                }
                const auto upperValue = (row > col) ? typename Matrix::Scalar{} : packed(row, col);
                if (std::abs(upper(row, col) - upperValue) > tolerance) {
                    return false;
                }
            }
        }
        return true;
    }

    template <typename Matrix>
    bool CheckDecomposition(const Matrix& a) {
        auto [factors, pivots] = linearx::LU_Decomposition(a);
        auto lower = factors;
        auto upper = factors;
        linearx::MatrixView lowerView = lower;
        linearx::MatrixView upperView = upper;
        linearx::Internal_Lower_Matrix_From_LU(lowerView);
        linearx::Internal_Upper_Matrix_From_LU(upperView);

        const auto product = lower * upper;
        for (std::size_t row = 0; row < a.Rows( ); ++row) {
            for (std::size_t col = 0; col < a.Cols( ); ++col) {
                if (std::abs(product(row, col) - a(pivots[row], col)) > 1e-12) {
                    return false;
                }
            }
        }
        return true;
    }
}

int main( ) {
    constexpr linearx::Matrix<double, 3, 3> packed{2, 3, 4, 0.5, 1, 2, 0.25, 0.5, 3};
    Check("col-major extraction", CheckExtraction(packed));

    constexpr linearx::Matrix<double, 3, 3, linearx::Layout::RowMajor> packedRowMajor{
            2, 3, 4, 0.5, 1, 2, 0.25, 0.5, 3};
    Check("row-major extraction", CheckExtraction(packedRowMajor));

    const linearx::Matrix<double, 0, 0> matrix = linearx::Matrix<double, 0, 0>::From(
            4, 4,
            4, 3, 2, 1,
            3, 4, 3, 2,
            2, 3, 4, 3,
            1, 2, 3, 4);
    Check("col-major decomposition", CheckDecomposition(matrix));

    using RowMajorMatrix = linearx::Matrix<double, 0, 0, linearx::Layout::RowMajor>;
    const RowMajorMatrix rowMajorMatrix = RowMajorMatrix::From(
            4, 4,
            4, 3, 2, 1,
            3, 4, 3, 2,
            2, 3, 4, 3,
            1, 2, 3, 4);
    Check("row-major decomposition", CheckDecomposition(rowMajorMatrix));

    constexpr linearx::Matrix<double, 4, 4> staticMatrix{4, 3, 2, 1,
                                                         3, 4, 3, 2,
                                                         2, 3, 4, 3,
                                                         1, 2, 3, 4};
    Check("static col-major decomposition", CheckDecomposition(staticMatrix));

    constexpr linearx::Matrix<double, 4, 4, linearx::Layout::RowMajor> staticRowMajorMatrix{
            4, 3, 2, 1,
            3, 4, 3, 2,
            2, 3, 4, 3,
            1, 2, 3, 4};
    Check("static row-major decomposition", CheckDecomposition(staticRowMajorMatrix));

    std::cout << "LU extraction checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
