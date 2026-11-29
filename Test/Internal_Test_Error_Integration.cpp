#define LINEARX_ENABLE_EXCEPTION

#include <Linearx/Core/Arithmetic.hpp>
#include <Linearx/Core/Assignment.hpp>
#include <Linearx/Core/Production.hpp>
#include <Linearx/Core/Tensor.hpp>

#include <iostream>
#include <stdexcept>
#include <string>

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

    template <typename Function>
    bool ThrowsRuntimeError(Function&& function, const std::string_view expected) {
        try {
            function( );
        } catch (const std::runtime_error& error) {
            return std::string_view(error.what( )) == expected;
        } catch (...) {
            return false;
        }
        return false;
    }
}

int main( ) {
    linearx::Tensor<int, 0> tensor;
    tensor.Resize({2, 3});

    Check("tensor extent error", ThrowsRuntimeError(
        [&] { (void)tensor.Extent(2); },
        "Tensor axis is out of range"));
    Check("tensor index count error", ThrowsRuntimeError(
        [&] { (void)tensor(0, 0, 0); },
        "Tensor index count must equal Rank( )"));
    Check("tensor index error", ThrowsRuntimeError(
        [&] { (void)tensor(2, 0); },
        "Tensor index is out of range"));

    const linearx::Vector<int, 0> shortVector = linearx::Vector<int, 0>::Ones(3);
    const linearx::Vector<int, 0> longVector = linearx::Vector<int, 0>::Ones(4);
    Check("vector size error", ThrowsRuntimeError(
        [&] { (void)(shortVector + longVector); },
        "Operand sizes must match"));

    linearx::Vector<int, 0> destination = linearx::Vector<int, 0>::Ones(3);
    Check("assignment size error", ThrowsRuntimeError(
        [&] { destination += longVector; },
        "Operand sizes must match"));

    const linearx::Matrix<int, 0, 0> left = linearx::Matrix<int, 0, 0>::Ones(2, 2);
    const linearx::Matrix<int, 0, 0> right = linearx::Matrix<int, 0, 0>::Ones(3, 3);
    Check("product dimension error", ThrowsRuntimeError(
        [&] { (void)(left * right); },
        "Matrix inner dimensions must match"));

    const linearx::Matrix<int, 0, 0> matrixVectorMatrix = linearx::Matrix<int, 0, 0>::Ones(2, 3);
    const linearx::Vector<int, 0> matrixVectorVector = linearx::Vector<int, 0>::Ones(4);
    Check("matrix-vector dimension error", ThrowsRuntimeError(
        [&] { (void)(matrixVectorMatrix * matrixVectorVector); },
        "Matrix and vector dimensions must match"));

    linearx::Matrix<int, 0, 0> inPlace = linearx::Matrix<int, 0, 0>::Ones(2, 2);
    const linearx::Matrix<int, 0, 0> rectangular = linearx::Matrix<int, 0, 0>::Ones(2, 3);
    Check("in-place square error", ThrowsRuntimeError(
        [&] { inPlace *= rectangular; },
        "Second matrix must be square"));

    std::cout << "error integration checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
