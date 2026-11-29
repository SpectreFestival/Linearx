#include <Linearx/Core/Production.hpp>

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
    void Fill(Matrix& matrix) {
        const int rows = static_cast<int>(matrix.Rows( ));
        const int cols = static_cast<int>(matrix.Cols( ));
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                matrix(row, col) = static_cast<int>((row * 17 + col * 13 + 7) % 19) - 9;
            }
        }
    }

    template <typename Matrix>
    bool MatchesReference(const Matrix& actual, const Matrix& left, const Matrix& right) {
        const int rows = static_cast<int>(actual.Rows( ));
        const int inner = static_cast<int>(left.Cols( ));
        const int cols = static_cast<int>(actual.Cols( ));
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                long long expected = 0;
                for (int index = 0; index < inner; ++index) {
                    expected += static_cast<long long>(left(row, index)) * right(index, col);
                }
                if (actual(row, col) != static_cast<typename Matrix::Scalar>(expected)) {
                    return false;
                }
            }
        }
        return true;
    }
}

int main( ) {
    {
        linearx::Matrix<int, 0, 0> a(16, 16);
        linearx::Matrix<int, 0, 0> b(16, 16);
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("dynamic colmajor 16", MatchesReference(c, a, b));
    }

    {
        using Matrix = linearx::Matrix<int, 0, 0, linearx::Layout::RowMajor>;
        Matrix a(16, 16);
        Matrix b(16, 16);
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("dynamic rowmajor 16", MatchesReference(c, a, b));
    }

    {
        linearx::Matrix<int, 16, 16> a{};
        linearx::Matrix<int, 16, 16> b{};
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("static colmajor 16", MatchesReference(c, a, b));

        auto inPlace = a;
        inPlace *= b;
        Check("static colmajor in-place 16", MatchesReference(inPlace, a, b));
    }

    {
        using Matrix = linearx::Matrix<int, 16, 16, linearx::Layout::RowMajor>;
        Matrix a{};
        Matrix b{};
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("static rowmajor 16", MatchesReference(c, a, b));
    }

    std::cout << "large product checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
