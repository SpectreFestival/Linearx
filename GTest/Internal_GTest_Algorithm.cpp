#include <Linearx/Algorithm.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

namespace {
    template <typename Matrix>
    bool Near(const Matrix& left, const Matrix& right, const double tolerance = 1e-12) {
        if (left.Rows( ) != right.Rows( ) || left.Cols( ) != right.Cols( )) {
            return false;
        }
        for (std::size_t row = 0; row < left.Rows( ); ++row) {
            for (std::size_t col = 0; col < left.Cols( ); ++col) {
                if (std::abs(left(row, col) - right(row, col)) > tolerance) {
                    return false;
                }
            }
        }
        return true;
    }
}

TEST(AlgorithmLU, Reconstruction) {
    using Matrix = linearx::Matrix<double, 0, 0>;
    const Matrix matrix = Matrix::From(3, 3,
                                       4.0, 3.0, 2.0,
                                       3.0, 4.0, 3.0,
                                       2.0, 3.0, 4.0);

    auto [permutation, lower, upper] = linearx::LU(matrix);
    EXPECT_TRUE(Near(permutation * lower * upper, matrix));
}

TEST(AlgorithmLU, DecompositionTuple) {
    using Matrix = linearx::Matrix<double, 0, 0>;
    const Matrix matrix = Matrix::From(2, 2, 4.0, 3.0, 2.0, 1.0);

    auto [packed, ipiv] = linearx::LU_Decomposition(matrix);
    EXPECT_EQ(packed.Rows( ), 2);
    EXPECT_EQ(packed.Cols( ), 2);
    EXPECT_EQ(ipiv.Size( ), 2);
}

TEST(AlgorithmSolve, Residual) {
    using Matrix = linearx::Matrix<double, 2, 2>;
    using Vector = linearx::Vector<double, 2>;

    constexpr Matrix matrix{4.0, 3.0, 2.0, 1.0};
    constexpr Vector rhs{11.0, 5.0};

    auto [solution, success] = linearx::Solve(matrix, rhs);
    EXPECT_TRUE(success);

    const Vector residual = matrix * solution - rhs;
    EXPECT_NEAR(residual[0], 0.0, 1e-12);
    EXPECT_NEAR(residual[1], 0.0, 1e-12);
}

TEST(AlgorithmDeterminant, Value) {
    using Matrix = linearx::Matrix<double, 2, 2>;
    constexpr Matrix matrix{4.0, 3.0, 2.0, 1.0};

    EXPECT_NEAR(linearx::Determinate(matrix), -2.0, 1e-12);
}

TEST(AlgorithmInverse, Residual) {
    using Matrix = linearx::Matrix<double, 0, 0>;
    const Matrix matrix = Matrix::From(2, 2, 4.0, 3.0, 2.0, 1.0);

    auto [inverse, success] = linearx::Inverse(matrix);
    EXPECT_TRUE(success);
    EXPECT_TRUE(Near(matrix * inverse, Matrix::Identity(2)));
}

TEST(AlgorithmRank, RankDeficient) {
    using Matrix = linearx::Matrix<double, 0, 0>;
    const Matrix matrix = Matrix::From(3, 3,
                                       1.0, 2.0, 3.0,
                                       2.0, 4.0, 6.0,
                                       0.0, 1.0, 1.0);

    EXPECT_EQ(linearx::Rank(matrix), 2);
}

TEST(AlgorithmTrace, Value) {
    using Matrix = linearx::Matrix<double, 2, 2>;
    constexpr Matrix matrix{1.0, 2.0, 3.0, 4.0};

    EXPECT_NEAR(linearx::Trace(matrix), 5.0, 1e-12);
}