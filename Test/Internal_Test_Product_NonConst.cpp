#include <Linearx/Core/Arithmetic.hpp>
#include <Linearx/Core/Assignment.hpp>
#include <Linearx/Core/Production.hpp>

#include <iostream>

int main( ) {
    linearx::Matrix<int, 2, 2> a{1, 2, 3, 4};
    linearx::Matrix<int, 2, 2> b{1, 2, 3, 4};
    const auto c = a * b;
    const bool staticOk = c(0, 0) == 7 && c(0, 1) == 10 && c(1, 0) == 15 && c(1, 1) == 22;

    linearx::Matrix<int, 0, 0> dynamicA = linearx::Matrix<int, 0, 0>::From(2, 3, 1, 2, 3, 4, 5, 6);
    linearx::Matrix<int, 0, 0> dynamicB = linearx::Matrix<int, 0, 0>::From(3, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9);
    const auto dynamicC = dynamicA * dynamicB;
    const bool dynamicOk = dynamicC(0, 0) == 30 && dynamicC(1, 2) == 96;

    std::cout << (staticOk ? "nonconst static product ok" : "FAILED") << '\n';
    std::cout << (dynamicOk ? "nonconst dynamic product ok" : "FAILED") << '\n';
    return staticOk && dynamicOk ? 0 : 1;
}
