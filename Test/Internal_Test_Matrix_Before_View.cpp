#include <Linearx/Core/Matrix.hpp>
#include <Linearx/Core/View.hpp>

#include <iostream>
#include <type_traits>

int main( ) {
    linearx::Matrix<int, 2, 3, linearx::Layout::RowMajor> matrix{1, 2, 3, 4, 5, 6};
    linearx::MatrixView view = matrix;
    static_assert(std::is_same_v<decltype(view),
                                 linearx::MatrixView<int, linearx::ViewLayout::RowOrder>>);
    view(1, 2) = 42;
    const bool ok = matrix(1, 2) == 42 && view(0, 0) == 1 && view(1, 0) == 4;
    std::cout << (ok ? "matrix-before-view ok" : "matrix-before-view FAILED") << '\n';
    return ok ? 0 : 1;
}
