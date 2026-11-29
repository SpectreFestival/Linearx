#include <Linearx/Core/Traits.hpp>

#include <type_traits>

using VectorStatic  = linearx::Vector<int, 3>;
using VectorDynamic = linearx::Vector<int, 0>;
using MatrixStatic  = linearx::Matrix<int, 2, 3>;
using MatrixDynamic = linearx::Matrix<int, 0, 0>;
using MatrixRow     = linearx::Matrix<int, 2, 3, linearx::Layout::RowMajor>;
using TensorStatic  = linearx::Tensor<int, 2, 3>;
using TensorDynamic = linearx::Tensor<int, 0>;

static_assert(linearx::Is_Internal_Template<VectorStatic>);
static_assert(linearx::Is_Internal_Template<VectorDynamic>);
static_assert(linearx::Is_Internal_Template<MatrixStatic>);
static_assert(linearx::Is_Internal_Template<MatrixDynamic>);
static_assert(linearx::Is_Internal_Template<TensorStatic>);
static_assert(linearx::Is_Internal_Template<TensorDynamic>);
static_assert(!linearx::Is_Internal_Template<int>);
static_assert(!linearx::Is_Internal_Template<const VectorStatic&>);
static_assert(!linearx::Is_Internal_Template<VectorStatic*>);
static_assert(!linearx::Is_Internal_Template<linearx::Tensor<int>>);
static_assert(!linearx::Is_Internal_Template<linearx::Tensor<int, 0, 0>>);

static_assert(linearx::Is_Internal_Trivally_Allocated<VectorStatic>);
static_assert(!linearx::Is_Internal_Trivally_Allocated<VectorDynamic>);
static_assert(linearx::Is_Internal_Trivally_Allocated<MatrixStatic>);
static_assert(linearx::Is_Internal_Trivally_Allocated<MatrixRow>);
static_assert(!linearx::Is_Internal_Trivally_Allocated<MatrixDynamic>);
static_assert(linearx::Is_Internal_Trivally_Allocated<TensorStatic>);
static_assert(!linearx::Is_Internal_Trivally_Allocated<TensorDynamic>);

static_assert(linearx::Is_Internal_Specific_Allocated<VectorDynamic>);
static_assert(!linearx::Is_Internal_Specific_Allocated<VectorStatic>);
static_assert(linearx::Is_Internal_Specific_Allocated<MatrixDynamic>);
static_assert(!linearx::Is_Internal_Specific_Allocated<MatrixStatic>);
static_assert(linearx::Is_Internal_Specific_Allocated<TensorDynamic>);
static_assert(!linearx::Is_Internal_Specific_Allocated<TensorStatic>);

static_assert(linearx::Is_Internal_Enable_Single_Operation<const VectorStatic&>);
static_assert(linearx::Is_Internal_Enable_Single_Operation<VectorDynamic&&>);
static_assert(linearx::Is_Internal_Enable_Single_Operation<MatrixStatic>);
static_assert(linearx::Is_Internal_Enable_Single_Operation<const TensorDynamic&>);
static_assert(!linearx::Is_Internal_Enable_Single_Operation<int>);
static_assert(!linearx::Is_Internal_Enable_Single_Operation<const int&>);
static_assert(!linearx::Is_Internal_Enable_Single_Operation<VectorStatic*>);

static_assert(linearx::Is_Internal_Lvalue_Template<const VectorStatic&, int>);
static_assert(!linearx::Is_Internal_Lvalue_Template<int, const VectorStatic&>);
static_assert(linearx::Is_Internal_Lvalue_Template<VectorStatic>);
static_assert(linearx::Is_Internal_Rvalue_Template<int, const VectorStatic&>);
static_assert(!linearx::Is_Internal_Rvalue_Template<const VectorStatic&, int>);
static_assert(linearx::Is_Internal_Rvalue_Template<VectorStatic>);

static_assert(linearx::Is_Internal_Enable_Binary_Operation<VectorStatic&, const VectorStatic&>);
static_assert(linearx::Is_Internal_Enable_Binary_Operation<VectorDynamic&&, VectorDynamic>);
static_assert(linearx::Is_Internal_Enable_Binary_Operation<MatrixStatic, const MatrixStatic&>);
static_assert(linearx::Is_Internal_Enable_Binary_Operation<TensorDynamic&, TensorDynamic&&>);
static_assert(!linearx::Is_Internal_Enable_Binary_Operation<VectorStatic, VectorDynamic>);
static_assert(!linearx::Is_Internal_Enable_Binary_Operation<VectorStatic, MatrixStatic>);
static_assert(!linearx::Is_Internal_Enable_Binary_Operation<int, VectorStatic>);
static_assert(!linearx::Is_Internal_Enable_Binary_Operation<VectorStatic*, VectorStatic>);

static_assert(linearx::Internal_Template<VectorStatic>);
static_assert(!linearx::Internal_Template<VectorStatic&>);
static_assert(!linearx::Internal_Template<const VectorStatic&>);

int main( ) {
    return 0;
}
