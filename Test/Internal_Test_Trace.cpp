#include <Linearx/Algorithm/Trace.hpp>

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
    using Matrix = linearx::Matrix<double, 0, 0>;
    using RowMajorMatrix = linearx::Matrix<double, 0, 0, linearx::Layout::RowMajor>;

    constexpr linearx::Matrix<double, 2, 2> staticMatrix{1.0, 2.0, 3.0, 4.0};
    Check("static trace", linearx::Trace(staticMatrix) == 5.0);

    const Matrix dynamicMatrix = Matrix::From(3, 3,
                                              1.0, 2.0, 3.0,
                                              4.0, 5.0, 6.0,
                                              7.0, 8.0, 9.0);
    Check("dynamic trace", linearx::Trace(dynamicMatrix) == 15.0);

    const RowMajorMatrix rowMajor = RowMajorMatrix::From(2, 2, 2.0, 1.0, 5.0, 7.0);
    Check("row-major trace", linearx::Trace(rowMajor) == 9.0);

    const Matrix empty;
    Check("empty trace", linearx::Trace(empty) == 0.0);

    const linearx::MatrixView view = dynamicMatrix;
    Check("view trace", linearx::Internal_Trace(view) == 15.0);

    std::cout << "Trace checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
