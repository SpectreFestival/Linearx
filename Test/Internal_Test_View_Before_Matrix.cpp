#include <Linearx/Core/View.hpp>
#include <Linearx/Core/Matrix.hpp>

#include <iostream>
#include <type_traits>

int main( ) {
    constexpr linearx::Matrix<int, 2, 3> matrix{1, 2, 3, 4, 5, 6};
    linearx::MatrixView view = matrix;
    static_assert(std::is_same_v<decltype(view),
                                 linearx::MatrixView<const int, linearx::ViewLayout::ColOrder>>);
    const bool ok = view.Rows( ) == 2 && view.Cols( ) == 3
                 && view(0, 0) == matrix(0, 0)
                 && view(0, 2) == matrix(0, 2)
                 && view(1, 1) == matrix(1, 1);
    std::cout << (ok ? "view-before-matrix ok" : "view-before-matrix FAILED") << '\n';
    return ok ? 0 : 1;
}
