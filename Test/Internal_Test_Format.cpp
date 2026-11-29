#include <Linearx/Core/Format.hpp>

#include <format>
#include <iostream>
#include <sstream>
#include <string>

namespace {
    std::size_t g_Total = 0;
    std::size_t g_Passed = 0;

    void Check(const char* name, const std::string& actual, const std::string& expected) {
        ++g_Total;
        if (actual == expected) {
            ++g_Passed;
            return;
        }
        std::cerr << "FAILED " << name << '\n'
                  << "  expected: [" << expected << "]\n"
                  << "  actual:   [" << actual << "]\n";
    }
}

int main( ) {
    using linearx::Format;
    using linearx::Layout;
    using linearx::Matrix;
    using linearx::Tensor;
    using linearx::Vector;

    Check("vector static", Format(Vector<int, 3>{1, 2, 3}), "[ 1,  2,  3]");

    Check("vector empty", Format(Vector<int, 0>{}), "[]");

    Check("vector dynamic", Format(Vector<int, 0>::From(5, {1, 2, 3, 4, 5})), "[ 1,  2,  3,  4,  5]");

    Check("vector float", Format(Vector<double, 2>{2.0, 3.5}), "[ 2.0,  3.5]");

    Check("scientific expansion",
          Format(Vector<double, 4>{1.0, -8.1956387e-07, 1.1920929e-07, 0.0}),
          "[ 1.00000000000000, -0.00000081956387,  0.00000011920929,  0.00000000000000]");

    const Matrix<int, 2, 3> staticMatrix{1, 2, 3, 4, 5, 6};
    Check("matrix static colmajor", Format(staticMatrix), "[ 1,  2,  3]\n[ 4,  5,  6]");

    Check("matrix dynamic rowmajor",
          Format(Matrix<int, 0, 0, Layout::RowMajor>::From(2, 3, 1, 2, 3, 4, 5, 6)),
          "[ 1,  2,  3]\n[ 4,  5,  6]");

    Check("matrix dynamic colmajor",
          Format(Matrix<int, 0, 0, Layout::ColMajor>::From(2, 3, 1, 2, 3, 4, 5, 6)),
          "[ 1,  2,  3]\n[ 4,  5,  6]");

    Check("matrix column", Format(Matrix<int, 3, 1>{1, 2, 3}), "[ 1]\n[ 2]\n[ 3]");

    Check("matrix empty", Format(Matrix<int, 0, 0>{}), "[]");

    Check("matrix decimal alignment",
          Format(Matrix<double, 2, 3>{1.0, -2.5, 10.25, -3.0, 4.5, -0.125}),
          "[ 1.0, -2.5,  10.250]\n[-3.0,  4.5, - 0.125]");

    Check("tensor rank 1", Format(Tensor<int, 3>{1, 2, 3}), "[ 1,  2,  3]");

    Check("tensor dynamic rank 1", Format(Tensor<int, 0>::From({3}, {1, 2, 3})), "[ 1,  2,  3]");

    Check("tensor rank 2", Format(Tensor<int, 2, 3>{1, 2, 3, 4, 5, 6}), "[[ 1,  2,  3],\n [ 4,  5,  6]]");

    Check("tensor rank 3 (2x2x2)", Format(Tensor<int, 2, 2, 2>{1, 2, 3, 4, 5, 6, 7, 8}), "[[[ 1,  2],\n  [ 3,  4]],\n\n [[ 5,  6],\n  [ 7,  8]]]");

    Check("tensor rank 3 (3x2x2)",
          Format(Tensor<int, 3, 2, 2>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
          "[[[  1,   2],\n  [  3,   4]],\n\n [[  5,   6],\n  [  7,   8]],\n\n [[  9,  10],\n  [ 11,  12]]]");

    Check("tensor dynamic rank 2", Format(Tensor<int, 0>::From({2, 3}, {1, 2, 3, 4, 5, 6})), "[[ 1,  2,  3],\n [ 4,  5,  6]]");

    Check("tensor dynamic rank 0", Format(Tensor<int, 0>{}), "[]");

    Check("format vector", std::format("{}", Vector<int, 3>{1, 2, 3}), Format(Vector<int, 3>{1, 2, 3}));

    Check("format matrix", std::format("{}", staticMatrix), Format(staticMatrix));

    Check("format tensor", std::format("{}", Tensor<int, 2, 2, 2>{1, 2, 3, 4, 5, 6, 7, 8}), Format(Tensor<int, 2, 2, 2>{1, 2, 3, 4, 5, 6, 7, 8}));

    Check("vector element spec",
          Format(Vector<double, 2>{1.0, -2.5}, ".2f"),
          "[ 1.00, -2.50]");
    Check("format vector element spec",
          std::format("{:.2f}", Vector<double, 2>{1.0, -2.5}),
          Format(Vector<double, 2>{1.0, -2.5}, ".2f"));
    Check("format matrix integer spec",
          std::format("{:d}", staticMatrix),
          Format(staticMatrix, "d"));

    {
        std::ostringstream stream;
        stream << Vector<int, 3>{1, 2, 3};
        Check("stream vector", stream.str( ), "[ 1,  2,  3]");
    }

    {
        std::ostringstream stream;
        stream << staticMatrix;
        Check("stream matrix", stream.str( ), "[ 1,  2,  3]\n[ 4,  5,  6]");
    }

    {
        std::ostringstream stream;
        stream << Tensor<int, 2, 2, 2>{1, 2, 3, 4, 5, 6, 7, 8};
        Check("stream tensor", stream.str( ), "[[[ 1,  2],\n  [ 3,  4]],\n\n [[ 5,  6],\n  [ 7,  8]]]");
    }

    bool threw = false;
    try {
        static_cast<void>(std::vformat("{:q}", std::make_format_args(staticMatrix)));
    } catch (const std::format_error&) {
        threw = true;
    }
    ++g_Total;
    if (threw) {
        ++g_Passed;
    } else {
        std::cerr << "FAILED invalid specifier did not throw std::format_error\n";
    }

    std::cout << "checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
