#include <Linearx/Core/Arithmetic.hpp>

#include <iostream>
#include <utility>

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

    template <typename VectorType, std::size_t N>
    bool Equals(const VectorType& vector, const int (&expected)[N]) {
        for (std::size_t index = 0; index < N; ++index) {
            if (vector[index] != expected[index]) {
                return false;
            }
        }
        return true;
    }
}

int main( ) {
    using Vector = linearx::Vector<int, 0>;

    const Vector vector = Vector::From(3, {1, 2, 3});
    constexpr int scalar = 2;

    const auto vectorPlusScalar = vector + scalar;
    const auto scalarPlusVector = scalar + vector;
    const auto vectorMinusScalar = vector - scalar;
    const auto scalarMinusVector = scalar - vector;
    const auto vectorTimesScalar = vector * scalar;
    const auto scalarTimesVector = scalar * vector;
    const auto vectorDivideScalar = vector / scalar;
    const auto scalarDivideVector = scalar / vector;
    const auto vectorModuloScalar = vector % scalar;
    const auto scalarModuloVector = scalar % vector;
    const auto vectorAndScalar = vector & scalar;
    const auto scalarAndVector = scalar & vector;
    const auto vectorOrScalar = vector | scalar;
    const auto scalarOrVector = scalar | vector;
    const auto vectorXorScalar = vector ^ scalar;
    const auto scalarXorVector = scalar ^ vector;

    constexpr int plusExpected[3] = {3, 4, 5};
    constexpr int minusExpected[3] = {-1, 0, 1};
    constexpr int minusReverseExpected[3] = {1, 0, -1};
    constexpr int timesExpected[3] = {2, 4, 6};
    constexpr int divideExpected[3] = {0, 1, 1};
    constexpr int divideReverseExpected[3] = {2, 1, 0};
    constexpr int moduloExpected[3] = {1, 0, 1};
    constexpr int moduloReverseExpected[3] = {0, 0, 2};
    constexpr int andExpected[3] = {0, 2, 2};
    constexpr int orExpected[3] = {3, 2, 3};
    constexpr int xorExpected[3] = {3, 0, 1};

    Check("vector + scalar", Equals(vectorPlusScalar, plusExpected));
    Check("scalar + vector", Equals(scalarPlusVector, plusExpected));
    Check("vector - scalar", Equals(vectorMinusScalar, minusExpected));
    Check("scalar - vector", Equals(scalarMinusVector, minusReverseExpected));
    Check("vector * scalar", Equals(vectorTimesScalar, timesExpected));
    Check("scalar * vector", Equals(scalarTimesVector, timesExpected));
    Check("vector / scalar", Equals(vectorDivideScalar, divideExpected));
    Check("scalar / vector", Equals(scalarDivideVector, divideReverseExpected));
    Check("vector % scalar", Equals(vectorModuloScalar, moduloExpected));
    Check("scalar % vector", Equals(scalarModuloVector, moduloReverseExpected));
    Check("vector & scalar", Equals(vectorAndScalar, andExpected));
    Check("scalar & vector", Equals(scalarAndVector, andExpected));
    Check("vector | scalar", Equals(vectorOrScalar, orExpected));
    Check("scalar | vector", Equals(scalarOrVector, orExpected));
    Check("vector ^ scalar", Equals(vectorXorScalar, xorExpected));
    Check("scalar ^ vector", Equals(scalarXorVector, xorExpected));

    auto left = vector + vector;
    const int* leftBuffer = left.Data( );
    auto leftReused = std::move(left) + scalar;
    Check("rvalue vector + scalar reuses left", leftReused.Data( ) == leftBuffer);

    auto right = vector + vector;
    const int* rightBuffer = right.Data( );
    auto rightReused = scalar + std::move(right);
    Check("scalar + rvalue vector reuses right", rightReused.Data( ) == rightBuffer);

    std::cout << "scalar arithmetic checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
