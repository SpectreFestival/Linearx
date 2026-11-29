#include <Linearx/Core/Production.hpp>

int main( ) {
    using Matrix = linearx::Matrix<int, 2, 2>;
    Matrix a{};
    const linearx::Matrix<int, 2, 3> b{};
    a *= b;
}
