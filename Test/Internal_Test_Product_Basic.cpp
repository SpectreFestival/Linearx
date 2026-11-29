#include <Linearx/Core/Arithmetic.hpp>
#include <Linearx/Core/Assignment.hpp>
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
}

int main( ) {
    using MatrixStatic  = linearx::Matrix<int, 2, 3>;
    using MatrixDynamic = linearx::Matrix<int, 0, 0>;
    using MatrixSquare  = linearx::Matrix<int, 3, 3>;

    const MatrixStatic A{1, 2, 3, 4, 5, 6};
    const MatrixSquare B{1, 2, 3, 4, 5, 6, 7, 8, 9};
    const auto C = A * B;
    Check("static product shape", C.Rows( ) == 2 && C.Cols( ) == 3);
    Check("static product values", C(0, 0) == 30 && C(0, 1) == 36 && C(0, 2) == 42
                                  && C(1, 0) == 66 && C(1, 1) == 81 && C(1, 2) == 96);

    const auto rowMajor = linearx::Matrix<int, 2, 2, linearx::Layout::RowMajor>{1, 2, 3, 4}
                        * linearx::Matrix<int, 2, 2, linearx::Layout::RowMajor>{1, 2, 3, 4};
    Check("static rowmajor product", rowMajor(0, 0) == 7 && rowMajor(0, 1) == 10
                                    && rowMajor(1, 0) == 15 && rowMajor(1, 1) == 22);

    MatrixStatic inPlaceStatic{1, 2, 3, 4, 5, 6};
    auto& inPlaceStaticResult = inPlaceStatic *= B;
    Check("static in-place identity", &inPlaceStaticResult == &inPlaceStatic);
    Check("static in-place values", inPlaceStatic(0, 0) == 30 && inPlaceStatic(1, 2) == 96);

    linearx::Matrix<int, 2, 2> alias{1, 2, 3, 4};
    alias *= alias;
    Check("static alias product", alias(0, 0) == 7 && alias(0, 1) == 10
                                 && alias(1, 0) == 15 && alias(1, 1) == 22);

    const MatrixDynamic dynamicA = MatrixDynamic::From(2, 3, 1, 2, 3, 4, 5, 6);
    const MatrixDynamic dynamicB = MatrixDynamic::From(3, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9);
    const auto dynamicC = dynamicA * dynamicB;
    Check("dynamic product shape", dynamicC.Rows( ) == 2 && dynamicC.Cols( ) == 3);
    Check("dynamic product values", dynamicC(0, 0) == 30 && dynamicC(1, 2) == 96);

    MatrixDynamic inPlaceDynamic = MatrixDynamic::From(2, 3, 1, 2, 3, 4, 5, 6);
    auto& inPlaceDynamicResult = inPlaceDynamic *= dynamicB;
    Check("dynamic in-place identity", &inPlaceDynamicResult == &inPlaceDynamic);
    Check("dynamic in-place values", inPlaceDynamic(0, 0) == 30 && inPlaceDynamic(1, 2) == 96);

    std::cout << "product checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
