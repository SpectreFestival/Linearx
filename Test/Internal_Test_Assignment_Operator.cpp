#include <Linearx/Core/Assignment.hpp>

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

    const Vector base = Vector::From(3, {1, 2, 3});
    const Vector other = Vector::From(3, {4, 5, 6});

    {
        Vector value = base;
        const auto& result = (value += other);
        constexpr int expected[3] = {5, 7, 9};
        Check("operator+= container", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value -= other);
        constexpr int expected[3] = {-3, -3, -3};
        Check("operator-= container", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value *= other);
        constexpr int expected[3] = {4, 10, 18};
        Check("operator*= container", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value /= other);
        constexpr int expected[3] = {0, 0, 0};
        Check("operator/= container", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value %= other);
        constexpr int expected[3] = {1, 2, 3};
        Check("operator%= container", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value &= other);
        constexpr int expected[3] = {0, 0, 2};
        Check("operator&= container", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value |= other);
        constexpr int expected[3] = {5, 7, 7};
        Check("operator|= container", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value ^= other);
        constexpr int expected[3] = {5, 7, 5};
        Check("operator^= container", &result == &value && Equals(value, expected));
    }

    {
        Vector value = base;
        const auto& result = (value += 2);
        constexpr int expected[3] = {3, 4, 5};
        Check("operator+= scalar", &result == &value && Equals(value, expected));
    }
    {
        Vector value = base;
        const auto& result = (value *= 2);
        constexpr int expected[3] = {2, 4, 6};
        Check("operator*= scalar", &result == &value && Equals(value, expected));
    }

    std::cout << "assignment operator checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
