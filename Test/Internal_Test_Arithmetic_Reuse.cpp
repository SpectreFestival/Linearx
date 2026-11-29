#include <Linearx/Core/Arithmetic.hpp>

#include <iostream>
#include <utility>

int main( ) {
    using Vector = linearx::Vector<int, 0>;

    Vector a = Vector::From(3, {1, 2, 3});
    Vector b = Vector::From(3, {4, 5, 6});
    Vector c = Vector::From(3, {7, 8, 9});

    auto right = b + c;
    const int* rightBuffer = right.Data( );
    auto leftLvaluePlusRightRvalue = a + std::move(right);
    const bool reuseRight = leftLvaluePlusRightRvalue.Data( ) == rightBuffer;

    auto left = a + b;
    const int* leftBuffer = left.Data( );
    auto leftRvaluePlusRightLvalue = std::move(left) + c;
    const bool reuseLeft = leftRvaluePlusRightLvalue.Data( ) == leftBuffer;

    const Vector constLeft = Vector::From(3, {1, 2, 3});
    auto rightForConstLeft = b + c;
    const int* rightForConstLeftBuffer = rightForConstLeft.Data( );
    auto constLeftPlusRightRvalue = constLeft + std::move(rightForConstLeft);
    const bool reuseRightConstLeft = constLeftPlusRightRvalue.Data( ) == rightForConstLeftBuffer;

    std::cout << "reuse right (A lvalue + B rvalue): " << reuseRight << '\n'
              << "reuse left (A rvalue + B lvalue): " << reuseLeft << '\n'
              << "reuse right (const A + B rvalue): " << reuseRightConstLeft << '\n';
    return 0;
}
