#include <Linearx/Algorithm/LU.hpp>
#include <iostream>
#include <memory>

int main() {
    const auto A = linearx::Matrix<double, 0, 0, linearx::Layout::RowMajor>::Randn(5, 5, 10.f, 30.f);
    
    auto[P, L, U] = linearx::LU(A);
    
    // std::cout
    //         << "A =\n" << A << '\n'
    //         << "P =\n" << P << '\n'
    //         << "L =\n" << L << '\n'
    //         << "U =\n" << U << '\n'
    //         << "Verify\n" << (A - P * L * U) << std::endl;

}