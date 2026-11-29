#include <Linearx/Core.hpp>

#include <gtest/gtest.h>

#include <cmath>

TEST(CoreVector, Arithmetic) {
    linearx::Vector<double, 3> left{1.0, 2.0, 3.0};
    linearx::Vector<double, 3> right{4.0, 5.0, 6.0};

    const auto sum          = left  + right;
    const auto difference   = right -  left;
    const auto product      = left  * right;
    const auto quotient     = right /  left;

    EXPECT_DOUBLE_EQ(sum[0], 5.0);
    EXPECT_DOUBLE_EQ(sum[2], 9.0);
    EXPECT_DOUBLE_EQ(difference[1], 3.0);
    EXPECT_DOUBLE_EQ(product[2], 18.0);
    EXPECT_DOUBLE_EQ(quotient[0], 4.0);
}

TEST(CoreMatrix, ArithmeticAndProduct) {
    using Matrix = linearx::Matrix<double, 2, 2>;

    constexpr Matrix left {4.0, 3.0, 2.0, 1.0};
    constexpr Matrix right{1.0, 0.0, 0.0, 1.0};

    constexpr auto sum     = left + right;
    constexpr auto product = left * right;

    EXPECT_DOUBLE_EQ(sum(0, 0), 5.0);
    EXPECT_DOUBLE_EQ(sum(1, 1), 2.0);
    EXPECT_DOUBLE_EQ(product(0, 0), left(0, 0));
    EXPECT_DOUBLE_EQ(product(1, 0), left(1, 0));
}

TEST(CoreMatrix, View) {
    linearx::Matrix<double, 2, 3> matrix{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    linearx::MatrixView view = matrix;

    EXPECT_EQ(view.Rows( ), 2);
    EXPECT_EQ(view.Cols( ), 3);

    view(0, 0) = 10.0;
    EXPECT_DOUBLE_EQ(matrix(0, 0), 10.0);
}

TEST(CoreFormat, VectorAndMatrix) {
    constexpr linearx::Vector<int, 3> vector{1, 2, 3};
    constexpr linearx::Matrix<int, 2, 2> matrix{1, 2, 3, 4};

    const std::string vectorText = linearx::Format(vector);
    const std::string matrixText = linearx::Format(matrix);

    EXPECT_NE(vectorText.find("1"), std::string::npos);
    EXPECT_NE(matrixText.find('\n'), std::string::npos);
}