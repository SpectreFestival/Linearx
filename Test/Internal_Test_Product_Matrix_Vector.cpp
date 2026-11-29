#include <Linearx/Core/Production.hpp>

#include <iostream>
#include <type_traits>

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

    template <typename Vector, typename Matrix>
    bool MatchesReference(const Vector& actual, const Matrix& matrix, const Vector& input) {
        if (actual.Size( ) != matrix.Rows( )) {
            return false;
        }
        for (std::size_t row = 0; row < matrix.Rows( ); ++row) {
            long long expected = 0;
            for (std::size_t col = 0; col < matrix.Cols( ); ++col) {
                expected += static_cast<long long>(matrix(row, col)) * input[col];
            }
            if (actual[row] != static_cast<Vector::Scalar>(expected)) {
                return false;
            }
        }
        return true;
    }
}

int main( ) {
    {
        constexpr linearx::Matrix<int, 2, 3> matrix{1, 2, 3, 4, 5, 6};
        constexpr linearx::Vector<int, 3> vector{1, 2, 3};
        constexpr auto result = matrix * vector;
        static_assert(std::is_same_v<decltype(result), const linearx::Vector<int, 2>>);
        Check("static colmajor matrix-vector", result[0] == 14 && result[1] == 32);
    }

    {
        using Matrix = linearx::Matrix<int, 2, 3, linearx::Layout::RowMajor>;
        constexpr Matrix matrix{1, 2, 3, 4, 5, 6};
        constexpr linearx::Vector<int, 3> vector{1, 2, 3};
        constexpr auto result = matrix * vector;
        Check("static rowmajor matrix-vector", result[0] == 14 && result[1] == 32);
    }

    {
        const linearx::Matrix<int, 0, 0> matrix = linearx::Matrix<int, 0, 0>::From(2, 3, 1, 2, 3, 4, 5, 6);
        const linearx::Vector<int, 0> vector = linearx::Vector<int, 0>::From(3, {1, 2, 3});
        const auto result = matrix * vector;
        Check("dynamic colmajor matrix-vector", result.Size( ) == 2
                                                && result[0] == 14 && result[1] == 32);
    }

    {
        using Matrix = linearx::Matrix<int, 0, 0, linearx::Layout::RowMajor>;
        const Matrix matrix = Matrix::From(2, 3, 1, 2, 3, 4, 5, 6);
        const linearx::Vector<int, 0> vector = linearx::Vector<int, 0>::From(3, {1, 2, 3});
        const auto result = matrix * vector;
        Check("dynamic rowmajor matrix-vector", result.Size( ) == 2
                                                && result[0] == 14 && result[1] == 32);
    }

    {
        using Matrix = linearx::Matrix<int, 16, 16>;
        Matrix matrix{};
        for (std::size_t row = 0; row < 16; ++row) {
            for (std::size_t col = 0; col < 16; ++col) {
                matrix(row, col) = static_cast<int>((row * 17 + col * 13 + 7) % 19) - 9;
            }
        }
        linearx::Vector<int, 16> vector{};
        for (std::size_t index = 0; index < 16; ++index) {
            vector[index] = static_cast<int>((index * 11 + 3) % 17) - 8;
        }
        const auto result = matrix * vector;
        Check("static large matrix-vector", MatchesReference(result, matrix, vector));
    }

    std::cout << "matrix-vector checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
