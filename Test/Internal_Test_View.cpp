#include <Linearx/Core/View.hpp>

#include <cstddef>
#include <iostream>
#include <type_traits>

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

    struct RowMajorLike {
        std::size_t RowsValue{};
        std::size_t ColsValue{};
        int* DataValue{};

        [[nodiscard]] [[maybe_unused]] std::size_t Rows( ) const noexcept { return RowsValue; }
        [[nodiscard]] [[maybe_unused]] std::size_t Cols( ) const noexcept { return ColsValue; }
        // ReSharper disable once CppMemberFunctionMayBeConst
        [[nodiscard]] [[maybe_unused]] int* Data( ) noexcept { return DataValue; }
    };

    struct ConstRowMajorLike {
        std::size_t RowsValue{};
        std::size_t ColsValue{};
        const int* DataValue{};

        [[nodiscard]] [[maybe_unused]] std::size_t Rows( ) const noexcept { return RowsValue; }
        [[nodiscard]] [[maybe_unused]] std::size_t Cols( ) const noexcept { return ColsValue; }
        [[nodiscard]] [[maybe_unused]] const int* Data( ) const noexcept { return DataValue; }
    };
}

int main( ) {
    int storage[6]{1, 2, 3, 4, 5, 6};
    RowMajorLike rowMajor{.RowsValue = 2, .ColsValue = 3, .DataValue = storage};

    linearx::MatrixView view = rowMajor;
    static_assert(std::is_same_v<decltype(view), linearx::MatrixView<int>>);
    Check("matrix-like conversion", view.Rows( ) == 2 && view.Cols( ) == 3 && view.Size( ) == 6);
    Check("row-major indexing", view(0, 0) == 1 && view(0, 2) == 3 && view(1, 0) == 4);
    Check("storage indexing", view[0] == 1 && view[5] == 6);
    Check("span", view.Span( ).size( ) == 6 && view.Span( )[4] == 5);

    int columnStorage[6]{1, 2, 3, 4, 5, 6};
    linearx::MatrixView<int, linearx::ViewLayout::ColOrder> columnView(3, 2, columnStorage);
    Check("column-major indexing", columnView(0, 0) == 1 && columnView(2, 0) == 3
                                    && columnView(0, 1) == 4);

    const ConstRowMajorLike constRowMajor{.RowsValue = 2, .ColsValue = 3, .DataValue = storage};
    linearx::MatrixView constView = constRowMajor;
    static_assert(std::is_same_v<decltype(constView),
                                 linearx::MatrixView<const int>>);
    Check("const conversion", constView(1, 2) == 6);

    const auto mutableView = view;
    Check("copy view", mutableView(1, 1) == 5);

    std::cout << "view checks passed: " << g_Passed << '/' << g_Total << '\n';
    return g_Passed == g_Total ? 0 : 1;
}
