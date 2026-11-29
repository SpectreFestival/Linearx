#include <Linearx/Core/Macros.hpp>

#include <exception>

namespace {
    LINEARX_FORCEINLINE int ForceInline(const int value) {
        return value + 1;
    }
}

LINEARX_NOINLINE static int NoInline(const int value) {
    return value + 1;
}

LINEARX_NODISCARD static int NodiscardValue( ) {
    return 7;
}

LINEARX_NORETURN static void TerminateNow( ) {
    std::terminate( );
}

LINEARX_MAYBE_UNUSED constexpr int kUnused = 0;

int main( ) {
    int value = 1;
    int* LINEARX_RESTRICT pointer = &value;

    if (value == 1) LINEARX_LIKELY {
        *pointer = 2;
    }
    if (value == 0) LINEARX_UNLIKELY {
        *pointer = 3;
    }

    static_cast<void>(NodiscardValue( ));
    static_cast<void>(kUnused);
    static_cast<void>(TerminateNow);
    const int result = ForceInline(1) + NoInline(1) - *pointer;
    return result == 2 ? 0 : 1;
}
