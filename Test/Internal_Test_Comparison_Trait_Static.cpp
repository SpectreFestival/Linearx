#include <Linearx/Core/Expression.hpp>
#include <Linearx/Core/Traits.hpp>

#include <cstdint>
#include <functional>
#include <type_traits>

using VectorStatic  = linearx::Vector<int, 3>;
using VectorDynamic = linearx::Vector<int, 0>;
using MatrixStatic  = linearx::Matrix<int, 2, 3>;
using MatrixDynamic = linearx::Matrix<int, 0, 0>;
using TensorStatic  = linearx::Tensor<int, 2, 3>;
using TensorDynamic = linearx::Tensor<int, 0>;

static_assert(std::is_same_v<linearx::Comparsion_Template<VectorStatic>, linearx::Vector<std::uint8_t, 3>>);
static_assert(std::is_same_v<linearx::Comparsion_Template<VectorDynamic>, linearx::Vector<std::uint8_t, 0>>);
static_assert(std::is_same_v<linearx::Comparsion_Template<MatrixStatic>, linearx::Matrix<std::uint8_t, 2, 3>>);
static_assert(std::is_same_v<linearx::Comparsion_Template<MatrixDynamic>, linearx::Matrix<std::uint8_t, 0, 0>>);
static_assert(std::is_same_v<linearx::Comparsion_Template<TensorStatic>, linearx::Tensor<std::uint8_t, 2, 3>>);
static_assert(std::is_same_v<linearx::Comparsion_Template<TensorDynamic>, linearx::Tensor<std::uint8_t, 0>>);
static_assert(std::is_same_v<linearx::Comparsion_Template<int>, void>);
static_assert(std::is_same_v<linearx::Comparsion_Template<const VectorStatic&>, linearx::Vector<std::uint8_t, 3>>);

int main( ) {
    linearx::Vector<std::uint8_t, 3> maskA{0, 0, 0};
    constexpr linearx::Vector<std::uint8_t, 3> maskB{1, 0, 1};
    auto& result = linearx::Expression::Assignment(maskA, maskB, std::logical_or<>{});
    return result[0] == 1 && result[1] == 0 && result[2] == 1 ? 0 : 1;
}
