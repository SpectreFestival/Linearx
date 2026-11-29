#include <Linearx/Algorithm/Determinant.hpp>

#include <cmath>
#include <iostream>

namespace {
    struct CustomMatrix {
        std::size_t RowsValue{};
        std::size_t ColsValue{};
        double* DataValue{};

        [[nodiscard]] std::size_t Rows( ) const noexcept {
            return RowsValue;
        }
        
        [[nodiscard]] std::size_t Cols( ) const noexcept {
            return ColsValue;
        }

        [[nodiscard]] double* Data( ) const noexcept {
            return DataValue;
        }
    };
}

int main( ) {
    double storage[4]{4.0, 3.0, 2.0, 1.0};
    CustomMatrix custom{.RowsValue = 2, .ColsValue = 2, .DataValue = storage};
    const linearx::MatrixView view = custom;
    const double value = linearx::Internal_Determinant(view);
    const bool ok = std::abs(value + 2.0) < 1e-12;
    std::cout << "custom MatrixView determinant: " << value << (ok ? " ok" : " FAILED") << '\n';
    return ok ? 0 : 1;
}
