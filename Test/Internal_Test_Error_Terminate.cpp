#include <Linearx/Core/Error.hpp>

#include <iostream>
#include <stdexcept>
#include <string>

int main( ) {
#ifdef LINEARX_ENABLE_EXCEPTION
    try {
        linearx::Error("expected error");
    } catch (const std::runtime_error& error) {
        std::cout << error.what( ) << '\n';
        return std::string(error.what( )) == "expected error" ? 0 : 1;
    }
    return 2;
#else
    linearx::Error("terminate path");
    return 0;
#endif
}
