#include <Linearx/Algorithm/LU.hpp>

#include <cmath>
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
    using Vector = linearx::Vector<double, 0>;
    using IndexVector = linearx::Vector<std::size_t, 0>;

    {
        IndexVector ipiv = IndexVector::From(3, {2, 2, 2});
        IndexVector displacement = IndexVector::Zeros(3);
        linearx::VectorView ipivView = ipiv;
        linearx::VectorView displacementView = displacement;
        linearx::Internal_Displacement_From_Ipiv(ipivView, displacementView);
        Check("ipiv to displacement", displacement[0] == 2
                                      && displacement[1] == 0
                                      && displacement[2] == 1);
    }

    {
        IndexVector ipiv = IndexVector::From(3, {2, 2, 2});
        linearx::VectorView ipivView = ipiv;
        linearx::Internal_Displacement_From_Ipiv(ipivView);
        Check("in-place ipiv to displacement", ipiv[0] == 2 && ipiv[1] == 0 && ipiv[2] == 1);
    }

    const Matrix matrix = Matrix::From(
            3, 3,
            0.0, 2.0, 1.0,
            1.0, 1.0, 1.0,
            2.0, 1.0, 0.0);
    auto [factors, ipiv] = linearx::LU_Decomposition(matrix);

    IndexVector displacement = IndexVector::Zeros(3);
    linearx::VectorView ipivView = ipiv;
    linearx::VectorView displacementView = displacement;
    linearx::Internal_Displacement_From_Ipiv(ipivView, displacementView);

    auto lower = factors;
    auto upper = factors;
    linearx::MatrixView lowerView = lower;
    linearx::MatrixView upperView = upper;
    linearx::Internal_Lower_Matrix_From_LU(lowerView);
    linearx::Internal_Upper_Matrix_From_LU(upperView);
    const Matrix product = lower * upper;

    bool reconstructed = true;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            reconstructed = reconstructed
                    && std::abs(product(row, col) - matrix(displacement[row], col)) < 1e-12;
        }
    }
    Check("pivoted LU reconstruction", reconstructed);

    const Vector b = Vector::From(3, {1.0, 2.0, 3.0});
    Vector x = b.Clone( );
    for (std::size_t step = 0; step < 3; ++step) {
        if (ipiv[step] != step) {
            std::swap(x[step], x[ipiv[step]]);
        }
    }
    Check("ipiv swap sequence", x[0] == b[displacement[0]] &&
                                x[1] == b[displacement[1]] &&
                                x[2] == b[displacement[2]]);

    {
        Matrix permuted = matrix;
        linearx::MatrixView permutedView = permuted;
        linearx::Internal_Forward_Ipiv_To_Matrix(permutedView, ipivView);
        bool matches = true;
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t col = 0; col < 3; ++col) {
                matches = matches
                        && std::abs(permuted(row, col) - matrix(displacement[row], col)) < 1e-12;
            }
        }
        Check("apply ipiv to matrix", matches);

        linearx::Internal_Backward_Ipiv_To_Matrix(permutedView, ipivView);
        matches = true;
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t col = 0; col < 3; ++col) {
                matches = matches && std::abs(permuted(row, col) - matrix(row, col)) < 1e-12;
            }
        }
        Check("inverse ipiv to matrix", matches);
    }

    std::cout << "LU ipiv checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
