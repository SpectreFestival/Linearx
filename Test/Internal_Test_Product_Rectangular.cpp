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

    template <typename Actual, typename Left, typename Right>
    bool MatchesReference(const Actual& actual, const Left& left, const Right& right) {
        if (actual.Rows( ) != left.Rows( ) || actual.Cols( ) != right.Cols( )) {
            return false;
        }
        const int rows = static_cast<int>(actual.Rows( ));
        const int inner = static_cast<int>(left.Cols( ));
        const int cols = static_cast<int>(actual.Cols( ));
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                long long expected = 0;
                for (int index = 0; index < inner; ++index) {
                    expected += static_cast<long long>(left(row, index)) * right(index, col);
                }
                if (actual(row, col) != static_cast<typename Actual::Scalar>(expected)) {
                    return false;
                }
            }
        }
        return true;
    }
}

int main( ) {
    {
        const linearx::Matrix<int, 2, 3> a{1, 2, 3, 4, 5, 6};
        const linearx::Matrix<int, 3, 2> b{1, 2, 3, 4, 5, 6};
        const auto c = a * b;
        Check("static 2x3 * 3x2 shape", c.Rows( ) == 2 && c.Cols( ) == 2);
        Check("static 2x3 * 3x2 values", c(0, 0) == 22 && c(0, 1) == 28
                                         && c(1, 0) == 49 && c(1, 1) == 64);
    }

    {
        linearx::Matrix<int, 3, 2> a{};
        linearx::Matrix<int, 2, 4> b{};
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("static 3x2 * 2x4", MatchesReference(c, a, b));
    }

    {
        linearx::Matrix<int, 2, 10> a{};
        linearx::Matrix<int, 10, 3> b{};
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("static rectangular large path", MatchesReference(c, a, b));
    }

    {
        const linearx::Matrix<int, 0, 0> a = linearx::Matrix<int, 0, 0>::From(2, 3, 1, 2, 3, 4, 5, 6);
        const linearx::Matrix<int, 0, 0> b = linearx::Matrix<int, 0, 0>::From(3, 2, 1, 2, 3, 4, 5, 6);
        const auto c = a * b;
        Check("dynamic 2x3 * 3x2 shape", c.Rows( ) == 2 && c.Cols( ) == 2);
        Check("dynamic 2x3 * 3x2 values", c(0, 0) == 22 && c(1, 1) == 64);
    }

    {
        using Matrix = linearx::Matrix<int, 0, 0, linearx::Layout::RowMajor>;
        Matrix a(2, 4);
        Matrix b(4, 3);
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("dynamic rowmajor rectangular", MatchesReference(c, a, b));
    }

    {
        linearx::Matrix<int, 0, 0> a = linearx::Matrix<int, 0, 0>::Zeros(10, 16);
        linearx::Matrix<int, 0, 0> b = linearx::Matrix<int, 0, 0>::Zeros(16, 12);
        Fill(a);
        Fill(b);
        const auto c = a * b;
        Check("dynamic rectangular large path", MatchesReference(c, a, b));
    }

    std::cout << "rectangular product checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
