# Linearx Core 接口文档

本文档总结 `Linearx::Core` 模块的公开接口。聚合头文件：

```cpp
#include <Linearx/Core.hpp>
```

所有类型都位于 `linearx` 命名空间，要求 C++20。

---

## 1. 通用约定

- `T` 是标量/元素类型。
- 静态容器的 `N`、`R`、`C` 以及 Tensor 的维度都是编译期常量。
- 尺寸为 `0` 表示动态分配特化：
  - `Vector<T, 0>`
  - `Matrix<T, 0, 0, L>`
  - `Tensor<T, 0>`
- 静态特化的尺寸必须大于 0。
- Matrix 的存储顺序由 `Layout` 指定，默认 `Layout::ColMajor`。
- 元素存储在存储顺序下连续；`Data()` 和 `Span()` 都暴露存储顺序。
- 比较运算返回 `std::uint8_t` 掩码，而不是 `bool`：
  - `0` 表示 false；
  - 任意非零值表示 true。
- 动态尺寸/形状错误统一通过 `linearx::Error` 报错：
  - 默认调用 `std::terminate()`；
  - 定义 `LINEARX_ENABLE_EXCEPTION` 时抛出 `std::runtime_error`。
- `Vector` / `Matrix` 的 `operator[]` / `operator()` 不做边界检查。
- 动态 `Tensor::Extent` 和动态 `Tensor::operator()` 会检查索引并调用 `Error`。
- View 类型使用 `assert` 做调试期边界检查。

---

## 2. 头文件结构

| 头文件           | 内容                                                   |
|------------------|--------------------------------------------------------|
| `Core.hpp`       | 聚合以下所有 Core 头文件                               |
| `Error.hpp`      | `Error` 函数和异常策略                                 |
| `Macros.hpp`     | 编译器/属性宏                                          |
| `Traits.hpp`     | 容器、运算和比较掩码 Traits                            |
| `Vector.hpp`     | `Vector<T, N>`                                         |
| `Matrix.hpp`     | `Layout`、构造标签、`Matrix<T, R, C, L>`               |
| `Tensor.hpp`     | `Tensor<T, D...>`                                      |
| `View.hpp`       | `MatrixView`、`VectorView`、`TensorView`、`ViewLayout` |
| `Expression.hpp` | `Expression` 静态分派函数                              |
| `Arithmetic.hpp` | 二元算术运算符                                         |
| `Assignment.hpp` | 复合赋值运算符                                         |
| `Comparsion.hpp` | 逐元素比较运算符                                       |
| `Production.hpp` | 矩阵/矩阵、矩阵/向量乘法                               |
| `Format.hpp`     | 文本格式化、流输出、`std::formatter`                   |

---

## 3. 容器通用类型别名

静态和动态 `Vector`、`Matrix`、`Tensor` 都提供：

```cpp
using Scalar = T;
using value_type = T;
using pointer = ...;
using const_pointer = ...;
using reference = ...;
using const_reference = ...;
using iterator = ...;
using const_iterator = ...;
using reverse_iterator = ...;
using const_reverse_iterator = ...;
```

动态容器使用 `std::vector<T>` 对应的别名；静态容器使用指针迭代器。

容器还提供以下低层公共辅助接口：

```cpp
static std::size_t SpanEnd(std::size_t size, std::ptrdiff_t endOffset);
static std::mt19937& DefaultEngine();
static T SampleDefault(generator);
static T SampleRange(generator, minimum, maximum);
```

`Matrix` 另外提供静态特化的 `StorageIndex(row, col)` 和动态特化的
`StorageIndexOf(index, columnOrder)`。这些属于实现级辅助接口，普通使用应优先用
`operator()` 和 `Data()`。

---

## 4. `linearx::Vector`

### 4.1 静态：`Vector<T, N>`

```cpp
template <typename T, std::size_t N>
class Vector;
```

构造与工厂：

| 接口                                                       | 说明           |
|------------------------------------------------------------|----------------|
| `Vector()`                                                 | 值初始化       |
| `Vector(args...)`                                          | 逐元素构造     |
| `Vector(std::initializer_list<T>)`                         | 初始化列表     |
| `Vector(std::span<T, N>)`                                  | 从连续范围复制 |
| `Vector::From(args...)`                                    | 工厂形式       |
| `Vector::From(initializer_list)`                           | 工厂形式       |
| `Vector::From(std::span<T, N>)`                            | 工厂形式       |
| `Vector::Ones()`                                           | 全 1           |
| `Vector::Zeros()`                                          | 全 0           |
| `Vector::Randn()` / `Randn(min, max)` / `Randn(generator)` | 随机值         |

访问与迭代：

```cpp
static consteval std::size_t Size();
static consteval std::size_t Capacity();
static consteval bool Empty();

T& operator[](std::size_t);
const T& operator[](std::size_t) const;
T* Data(); const T* Data() const;
Span(beginOffset = 0, endOffset = 0);

begin/end, cbegin/cend, rbegin/rend, crbegin/crend
```

`Span` 返回存储顺序的 `std::span`。`endOffset` 为负时从末尾倒计数，并进行边界钳制；`0`
表示末尾。

其他工具：

```cpp
static Vector Like() const;
Vector Clone() const;
static std::mt19937& DefaultEngine();
static T SampleDefault(generator);
static T SampleRange(generator, min, max);
```

### 4.2 动态：`Vector<T, 0>`

额外接口：

```cpp
Vector(std::size_t n, const T& initializeState = T{});
Vector(std::size_t n, std::initializer_list<T>);
Vector(std::size_t n, std::span<T>);
Vector::From(std::size_t n, ...);
Vector::Ones(std::size_t n);
Vector::Zeros(std::size_t n);
Vector::Randn(std::size_t n, ...);

std::size_t Size() const;
std::size_t Capacity() const;
bool Empty() const;
void Resize(std::size_t n);
Vector Like() const;
Vector Clone() const;
```

---

## 5. `linearx::Matrix`

### 5.1 布局与构造标签

```cpp
enum class Layout : std::uint32_t {
    RowMajor,
    ColMajor
};

class RowInitializer {};
class ColInitializer {};
class NativeInitializer {};

template <typename T, std::size_t R, std::size_t C,
          Layout L = Layout::ColMajor>
class Matrix;
```

- `RowInitializer`：构造值按逻辑行顺序解释。
- `ColInitializer`：构造值按逻辑列顺序解释。
- `NativeInitializer`：构造值已经按存储顺序排列。
- `Layout` 参数用于指定构造值的顺序。

### 5.2 静态：`Matrix<T, R, C, L>`

构造：

```cpp
Matrix();
Matrix(args...);
Matrix(std::initializer_list<T>);
Matrix(std::span<T, R * C>);
Matrix(RowInitializer, ...);
Matrix(ColInitializer, ...);
Matrix(NativeInitializer, ...);
Matrix(Layout, ...);
```

工厂：

```cpp
Matrix::From(...);
Matrix::FromRows(...);
Matrix::FromCols(...);
Matrix::From(initializer_list / span);
Matrix::FromRows(initializer_list / span);
Matrix::FromCols(initializer_list / span);
```

生成与复制：

```cpp
Matrix::Ones();
Matrix::Zeros();
Matrix::Identity() requires (R == C);
Matrix::Randn() / Randn(min, max) / Randn(generator);
Matrix::Like() const;
Matrix::Clone() const;
```

访问：

```cpp
static consteval std::size_t Size();
static consteval std::size_t Capacity();
static consteval bool Empty();
static consteval std::size_t Rows();
static consteval std::size_t Cols();
static consteval std::tuple<std::size_t, std::size_t> Shape();

T& operator()(std::size_t row, std::size_t col);
const T& operator()(...) const;
T* Data(); const T* Data() const;
Span(beginOffset = 0, endOffset = 0);

begin/end, cbegin/cend, rbegin/rend, crbegin/crend;
```

### 5.3 动态：`Matrix<T, 0, 0, L>`

构造：

```cpp
Matrix();
Matrix(std::size_t r, std::size_t c, const T& initializeState = T{});
Matrix(std::size_t r, std::size_t c, args...);
Matrix(std::size_t r, std::size_t c, initializer_list / span);
Matrix(std::size_t r, std::size_t c, Row/Col/NativeInitializer, ...);
Matrix(std::size_t r, std::size_t c, Layout, ...);
```

工厂包含静态风格的工厂，以及带尺寸的版本：

```cpp
Matrix::From(r, c, ...);
Matrix::From<R, C>(...);
Matrix::FromRows(r, c, ...);
Matrix::FromRows<R, C>(...);
Matrix::FromCols(r, c, ...);
Matrix::FromCols<R, C>(...);
```

生成与调整尺寸：

```cpp
Matrix::Ones(rows, cols);
Matrix::Zeros(rows, cols);
Matrix::Identity(n);
Matrix::Randn(rows, cols, ...);
Matrix::Like() const;
Matrix::Clone() const;

void Reshape(std::size_t newRows, std::size_t newCols = 0);
void Resize(std::size_t newRows, std::size_t newCols = 0);
```

访问：

```cpp
Size(), Capacity(), Empty(), Rows(), Cols(), Shape();
operator()(row, col);
Data(); Span();
begin/end, cbegin/cend, rbegin/rend, crbegin/crend;
```

---

## 6. `linearx::Tensor`

### 6.1 静态：`Tensor<T, D...>`

构造与工厂：

```cpp
Tensor();
Tensor(args...);
Tensor(std::initializer_list<T>);
Tensor(std::span<T>);
Tensor::From(...);
Tensor::From(initializer_list / span);
```

生成与复制：

```cpp
Tensor::Ones();
Tensor::Zeros();
Tensor::Randn() / Randn(min, max) / Randn(generator);
Tensor::Like() const;
Tensor::Clone() const;
```

访问：

```cpp
static consteval std::size_t Size();
static consteval std::size_t Rank();
static constexpr std::size_t Extent(std::size_t axis);
static consteval bool Empty();

operator()(I... indices);        // 每个维度一个整数下标
operator()(indices) const;

T* Data(); const T* Data() const;
Span(beginOffset = 0, endOffset = 0);
begin/end, cbegin/cend, rbegin/rend, crbegin/crend;
```

`operator()` 要求下标数量等于 `sizeof...(D)`。

### 6.2 动态：`Tensor<T, 0>`

构造与工厂：

```cpp
Tensor();
Tensor(std::initializer_list<std::size_t> dimensions);
Tensor(std::span<const std::size_t> dimensions);

Tensor::From(dimensions, values);
Tensor::From(initializer_list dimensions, initializer_list values);
```

形状与存储：

```cpp
Size(), Capacity(), Empty(), Rank(), Extent(axis), Shape();

Reshape(std::span<const std::size_t>);
Reshape(std::initializer_list<std::size_t>);
Resize(std::span<const std::size_t>);
Resize(std::initializer_list<std::size_t>);

Data(); Span();
```

访问：

```cpp
operator()(I... indices);
operator()(std::span<const std::size_t>);
operator()(std::initializer_list<std::size_t>);

// 对应的 const 版本
begin/end, cbegin/cend, rbegin/rend, crbegin/crend;
```

动态 Tensor 会对下标数量、每个下标边界进行检查，错误通过 `Error` 报告。

---

## 7. View

`View.hpp` 提供非拥有视图，且不依赖 `Matrix.hpp`、`Vector.hpp`、`Tensor.hpp`。

### 7.1 `ViewLayout`

```cpp
enum class ViewLayout : std::uint32_t {
    RowOrder,
    ColOrder
};
```

### 7.2 视图能力

- `MatrixView<T, L>`：`Rows`、`Cols`、`Size`、`Empty`、`Data`、`Span`、
  `operator[]`、`operator()(row, col)`、迭代器。
- `VectorView<T>`：`Size`、`Empty`、`Data`、`Span`、`operator[]`、迭代器。
- `TensorView<T>`：`Rank`、`Size`、`Empty`、`Extent`、`Shape`、`Data`、`Span`、
  `operator[]`、变长下标 `operator()`、span/初始化列表版本 `operator()`、迭代器。

View 不拥有元素存储；`TensorView` 例外，它拥有一份 shape 向量。

### 7.3 自动转换

```cpp
MatrixView  <- 提供 .Rows()、.Cols()、.Data() 的对象
VectorView  <- 提供 .Size()、.Data() 的对象
TensorView  <- 提供 .Rank()、.Extent(i)、.Data() 的对象
```

`MatrixView` 无需包含 `Matrix.hpp` 即可识别 `linearx::Matrix`，并把 Matrix 的布局映射到
对应的 `ViewLayout`。普通 matrix-like 类型默认按 `RowOrder` 处理。

兼容别名：

```cpp
template <typename T, ViewLayout L = ViewLayout::RowOrder>
using Internal_Matrix_View = MatrixView<T, L>;
```

`Internal_MatrixView_Traits<T>` 暴露 `LayoutValue`，用于把 `linearx::Matrix` 的布局映射到
`ViewLayout`。

---

## 8. `Expression`

`Expression` 是非模板工具结构，提供静态分派函数。

### 8.1 比较

```cpp
ComparsionMask(A);                 // 形状与 A 相同的掩码
Comparsion(A, B, Op);              // 容器/容器
Comparsion(scalar, B, Op);         // 标量在左
Comparsion(A, scalar, Op);         // 标量在右
```

返回 `Comparsion_Template<Template>`：

- 元素类型为 `std::uint8_t`；
- 形状与容器操作数相同；
- `0` 表示 false，非零表示 true。

### 8.2 赋值

```cpp
Assignment(A, B, Op);              // A = Op(A, B)
Assignment(A, scalar, Op);         // A = Op(A, scalar)
```

返回 `A&`，不分配新容器。

### 8.3 算术

标量在左：

```cpp
Arithmetic(scalar, const B&, Op);  // 新结果
Arithmetic(scalar, B&&, Op);       // 复用右值 B
```

标量在右：

```cpp
Arithmetic(const A&, scalar, Op);  // 新结果
Arithmetic(A&&, scalar, Op);       // 复用右值 A
```

容器/容器：

```cpp
Arithmetic(const A&, const B&, Op);
Arithmetic(const A&, B&&, Op);
Arithmetic(A&&, const B&, Op);
Arithmetic(A&&, B&&, Op);
```

`Verify(A, B)` 检查尺寸和形状，不匹配时调用 `Error`。
`Like(A, B)` 在验证后返回 `A.Like()`。

---

## 9. 运算符

### 9.1 算术运算符

```cpp
+  -  *  /  %  &  |  ^
```

支持容器/容器和标量/容器组合。

包含 `Production.hpp` 时（`Core.hpp` 默认包含）：

- `Matrix * Matrix` 为矩阵乘法；
- `Matrix * Vector` 为矩阵-向量乘法；
- 其他容器组合按逐元素运算处理。

### 9.2 复合赋值

```cpp
+=  -=  *=  /=  %=  &=  |=  ^=
```

- `A` 必须是非 const 左值；
- 容器/容器形式要求形状一致；
- 支持别名操作；
- 不会为逐元素运算分配临时容器。

### 9.3 比较运算符

```cpp
==  !=  &&  ||  >=  <=  >  <
```

返回 `std::uint8_t` 掩码容器。

注意：

- `==` 返回掩码，不是 `bool`；
- `&&` / `||` 是逐元素运算；
- `&&` / `||` 不保留内置短路语义。

---

## 10. Production

`Production.hpp` 定义：

```cpp
inline constexpr std::size_t Internal_Product_Unroll_Threshold = 8;
```

静态辅助函数：

```cpp
Internal_Trivally_Multiply(Matrix<M,K>, Matrix<K,N>) -> Matrix<M,N>
Internal_Trivally_Multiply(Matrix<M,K>, Vector<K>)   -> Vector<M>
Internal_Specific_Multiply(Matrix<0,0>, Matrix<0,0>) -> Matrix<0,0>
Internal_Specific_Multiply(Matrix<0,0>, Vector<0>)   -> Vector<0>
```

公开运算符：

```cpp
Matrix<M,K> * Matrix<K,N> -> Matrix<M,N>
Matrix<M,K> * Vector<K>   -> Vector<M>

Matrix<M,K> *= Matrix<K,K>;   // 右操作数必须是方阵
```

- 矩阵乘法支持任意匹配的内维；
- `*=` 要求右侧为方阵，结果形状与左侧一致；
- 静态尺寸错误通过 `static_assert`；
- 动态尺寸错误通过 `Error`。

---

## 11. Traits

位于 `Traits.hpp`：

```cpp
Is_Internal_Trivally_Allocated<T>
Is_Internal_Specific_Allocated<T>
Is_Internal_Template<T>
concept Internal_Template<T>

Is_Internal_Matrix<T>
Internal_Matrix_Traits<Matrix<...>>
concept Internal_Matrix_Pair<L, R>

Is_Internal_Vector<T>
Internal_Vector_Traits<Vector<...>>
concept Internal_Matrix_Vector_Pair<M, V>

Is_Internal_Enable_Single_Operation<T>
Is_Internal_Lvalue_Template<T, U = T>
Is_Internal_Rvalue_Template<T, U = T>
Is_Internal_Enable_Binary_Operation<T, U>

Internal_Comparsion_Template<T>
Comparsion_Template<T>
```

`Internal_Matrix_Traits` 提供：

```cpp
Scalar, Rows, Cols, LayoutValue, IsStatic
```

`Internal_Vector_Traits` 提供：

```cpp
Scalar, Size, IsStatic
```

`Comparsion_Template<T>` 将容器映射为相同形状的 `std::uint8_t` 掩码容器。

---

## 12. 格式化

```cpp
std::string Format(const Vector<T,N>&, std::string_view spec = {});
std::string Format(const Matrix<T,R,C,L>&, std::string_view spec = {});
std::string Format(const Tensor<T,D...>&, std::string_view spec = {});

std::ostream& operator<<(std::ostream&, const Vector<...>&);
std::ostream& operator<<(std::ostream&, const Matrix<...>&);
std::ostream& operator<<(std::ostream&, const Tensor<...>&);
```

`spec` 是不带外层花括号的元素格式说明符，会应用到每个元素：

```cpp
Format(matrix, ".3f");              // 等价于 std::format("{:.3f}", matrix)
std::format("{:d}", intMatrix);     // formatter 同样接受元素说明符
```

符号列和小数点对齐在元素格式化之后统一处理。
`std::formatter` 特化支持相同的元素格式说明符。

格式约定：

- 每个数字字段保留一个独立的单字符符号列；
- 非负数在符号列使用空格，负数使用 `-`；
- Vector 在整个向量范围内按小数点对齐；
- Matrix 按每个逻辑列独立对齐小数点；
- Tensor 使用统一的全局数字宽度；
- 浮点数组至少保留一位小数；
- 科学计数法值在计算宽度前展开为定点数字；
- 空容器：`[]`；
- 不添加末尾换行。

---

## 13. Error 与宏

### Error

```cpp
[[noreturn]] inline void Error(std::string_view message);
```

- 默认：`std::terminate()`；
- 定义 `LINEARX_ENABLE_EXCEPTION`：抛出 `std::runtime_error(message)`。

### 公开宏

```cpp
LINEARX_COMPILER_MSVC
LINEARX_COMPILER_CLANG
LINEARX_COMPILER_GCC

LINEARX_FORCEINLINE
LINEARX_NOINLINE
LINEARX_RESTRICT

LINEARX_NODISCARD
LINEARX_NORETURN
LINEARX_MAYBE_UNUSED
LINEARX_DEPRECATED
LINEARX_LIKELY
LINEARX_UNLIKELY
```

---

## 14. 最小示例

```cpp
using linearx::Vector;
using linearx::Matrix;
using linearx::MatrixView;

Vector<double, 3> v{1.0, 2.0, 3.0};
Matrix<double, 2, 3> m{1.0, 2.0, 3.0,
                       4.0, 5.0, 6.0};

auto result = m * v;          // Vector<double, 2>
auto mask = (v > 1.5);        // Vector<std::uint8_t, 3>
m += 2.0;                     // 逐元素标量复合赋值
```

```cpp
double buffer[6]{1, 2, 3, 4, 5, 6};
linearx::MatrixView view{buffer, 2, 3};
view(1, 2) = 42.0;
```
