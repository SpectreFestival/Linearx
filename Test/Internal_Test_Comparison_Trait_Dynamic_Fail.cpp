#include <Linearx/Core/Traits.hpp>

int main( ) {
    using Mask = linearx::Comparsion_Template<linearx::Vector<int, 0>>;
    Mask mask = Mask::Ones(3);
    const bool* data = mask.Data( );
    (void) data;
}
