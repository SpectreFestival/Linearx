#include <Linearx/Core/Expression.hpp>
#include <Linearx/Core/Traits.hpp>

#include <cstdint>
#include <functional>

int main( ) {
    using Mask = linearx::Comparsion_Template<linearx::Vector<int, 0>>;
    static_assert(std::is_same_v<Mask, linearx::Vector<std::uint8_t, 0>>);

    Mask mask = Mask::Ones(3);
    const std::uint8_t* data = mask.Data( );
    mask[1] = 0;
    const linearx::Vector<std::uint8_t, 0> other = Mask::Zeros(3);
    auto& result = linearx::Expression::Assignment(mask, other, std::logical_and<>{});

    return data != nullptr && result[0] == 0 && result[1] == 0 && result[2] == 0 ? 0 : 1;
}
