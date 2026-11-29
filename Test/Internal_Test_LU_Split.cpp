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
    bool Near(const Matrix& left, const Matrix& right) {
        for (std::size_t row = 0; row < left.Rows( ); ++row) {
            for (std::size_t col = 0; col < left.Cols( ); ++col) {
                if (std::abs(left(row, col) - right(row, col)) > 1e-12) {
                    return false;
                }
            }
        }
        return true;
    }
}

int main( ) {
    using Matrix = linearx::Matrix<double, 0, 0>;

    const Matrix matrix = Matrix::From(3, 3,
                                       4.0, 3.0, 2.0,
                                       3.0, 4.0, 3.0,
                                       2.0, 3.0, 4.0);

    auto [packed, ipiv] = linearx::LU_Decomposition(matrix);
    Check("decomposition result", packed.Rows( ) == 3 && ipiv.Size( ) == 3);

    auto [permutation, lower, upper] = linearx::LU(matrix);
    Check("permutation shape", permutation.Rows( ) == 3 && permutation.Cols( ) == 3);
    Check("lower unit diagonal", lower(0, 0) == 1.0 && lower(1, 1) == 1.0 && lower(2, 2) == 1.0);
    Check("lower strictly upper zero",
          lower(0, 1) == 0.0 && lower(0, 2) == 0.0 && lower(1, 2) == 0.0);
    Check("upper strictly lower zero",
          upper(1, 0) == 0.0 && upper(2, 0) == 0.0 && upper(2, 1) == 0.0);
    Check("P*L*U reconstruction", Near(permutation * lower * upper, matrix));

    auto originalCopy = matrix;
    auto [movedPermutation, movedLower, movedUpper] = linearx::LU(std::move(originalCopy));
    Check("rvalue LU overload",
          Near(movedPermutation * movedLower * movedUpper, matrix));

    std::cout << "LU checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
