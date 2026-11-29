# Linearx Core Interface

This document summarizes the public interfaces of the `Linearx::Core` module. The umbrella header is:

```cpp
#include <Linearx/Core.hpp>
```

All Core types live in namespace `linearx`. The module requires C++20.

---

## 1. Conventions

- `T` is the scalar/element type.
- For static containers, `N`, `R`, `C` and tensor extents are compile-time sizes.
- A size of `0` selects the dynamically allocated specialization:
  - `Vector<T, 0>`
  - `Matrix<T, 0, 0, L>`
  - `Tensor<T, 0>`
- Static extents must be greater than zero for valid static specializations.
- Matrix storage order is selected by `Layout`; the default is `Layout::ColMajor`.
- All element storage is contiguous in storage order. `Data()` and `Span()` expose that order.
- Comparison operations return a `std::uint8_t` mask, never `bool`:
  - `0` means false;
  - any nonzero value means true.
- Dynamic shape/dispatch errors use `linearx::Error`. By default `Error` terminates; defining
  `LINEARX_ENABLE_EXCEPTION` makes it throw `std::runtime_error`.
- `Vector` and `Matrix` bounds checks are not performed by `operator[]` / `operator()`.
  Dynamic `Tensor::Extent` and dynamic `Tensor::operator()` validate indices and call `Error`.
  `MatrixView`, `VectorView`, and `TensorView` use debug `assert` for bounds.

---

## 2. Header Map

| Header           | Contents                                                 |
|------------------|----------------------------------------------------------|
| `Core.hpp`       | Aggregates all Core headers below                        |
| `Error.hpp`      | `Error` function and exception policy                    |
| `Macros.hpp`     | compiler/attribute macros                                |
| `Traits.hpp`     | container/operation traits and comparison mask mapping   |
| `Vector.hpp`     | `Vector<T, N>`                                           |
| `Matrix.hpp`     | `Layout`, initializer tags, `Matrix<T, R, C, L>`         |
| `Tensor.hpp`     | `Tensor<T, D...>`                                        |
| `View.hpp`       | `MatrixView`, `VectorView`, `TensorView`, `ViewLayout`   |
| `Expression.hpp` | `Expression` static dispatch functions                   |
| `Arithmetic.hpp` | binary arithmetic operators                              |
| `Assignment.hpp` | compound assignment operators                            |
| `Comparsion.hpp` | element-wise comparison operators                        |
| `Production.hpp` | matrix/matrix and matrix/vector products                 |
| `Format.hpp`     | text formatting, stream output, `std::formatter` support |

---

## 3. Common Container Aliases

Both static and dynamic `Vector`, `Matrix`, and `Tensor` provide:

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

Dynamic containers use the corresponding `std::vector<T>` aliases. Static containers use pointer
iterators.

Common low-level helpers exposed by the containers:

```cpp
static std::size_t SpanEnd(std::size_t size, std::ptrdiff_t endOffset);
static std::mt19937& DefaultEngine();
static T SampleDefault(generator);
static T SampleRange(generator, minimum, maximum);
```

`Matrix` additionally exposes `StorageIndex(row, col)` (static specialization) and
`StorageIndexOf(index, columnOrder)` (dynamic specialization). These are implementation-level
helpers; normal code should use `operator()` and `Data()`.

---

## 4. `linearx::Vector`

### 4.1 Static: `Vector<T, N>`

```cpp
template <typename T, std::size_t N>
class Vector;
```

Construction and factories:

| Interface                                                  | Description                                |
|------------------------------------------------------------|--------------------------------------------|
| `Vector()`                                                 | value-initialized vector                   |
| `Vector(args...)`                                          | element-wise construction / initialization |
| `Vector(std::initializer_list<T>)`                         | initializer-list construction              |
| `Vector(std::span<T, N>)`                                  | copy from contiguous range                 |
| `Vector::From(args...)`                                    | factory equivalent to construction         |
| `Vector::From(initializer_list)`                           | factory                                    |
| `Vector::From(std::span<T, N>)`                            | factory                                    |
| `Vector::Ones()`                                           | all elements one                           |
| `Vector::Zeros()`                                          | all elements zero                          |
| `Vector::Randn()` / `Randn(min, max)` / `Randn(generator)` | random values                              |

Inspection and access:

```cpp
static consteval std::size_t Size();
static consteval std::size_t Capacity();
static consteval bool Empty();
T& operator[](std::size_t);
const T& operator[](std::size_t) const;
T* Data(); const T* Data() const;
Span(beginOffset = 0, endOffset = 0);
```

`Span` returns a `std::span` over storage order. A negative `endOffset` counts from the end,
clamped to `[0, Size()]`; `0` means the end.

Iterators:

```cpp
begin/end, cbegin/cend, rbegin/rend, crbegin/crend
```

Other tools:

```cpp
static Vector Like() const;
Vector Clone() const;
static std::mt19937& DefaultEngine();
static T SampleDefault(generator);
static T SampleRange(generator, min, max);
```

### 4.2 Dynamic: `Vector<T, 0>`

Additional interfaces:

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

### 5.1 Layout and initializer tags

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

`RowInitializer` means constructor values are in logical row order. `ColInitializer` means logical
column order. `NativeInitializer` means values are already in storage order. The `Layout` argument
selects storage order for constructor values.

### 5.2 Static: `Matrix<T, R, C, L>`

Construction:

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

Factories:

```cpp
Matrix::From(...);
Matrix::FromRows(...);
Matrix::FromCols(...);
Matrix::From(initializer_list / span);
Matrix::FromRows(initializer_list / span);
Matrix::FromCols(initializer_list / span);
```

Generation and copying:

```cpp
Matrix::Ones();
Matrix::Zeros();
Matrix::Identity() requires (R == C);
Matrix::Randn() / Randn(min, max) / Randn(generator);
Matrix::Like() const;
Matrix::Clone() const;
```

Inspection and access:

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
```

Iterators:

```cpp
begin/end, cbegin/cend, rbegin/rend, crbegin/crend
```

### 5.3 Dynamic: `Matrix<T, 0, 0, L>`

Construction:

```cpp
Matrix();
Matrix(std::size_t r, std::size_t c, const T& initializeState = T{});
Matrix(std::size_t r, std::size_t c, args...);
Matrix(std::size_t r, std::size_t c, initializer_list / span);
Matrix(std::size_t r, std::size_t c, Row/Col/NativeInitializer, ...);
Matrix(std::size_t r, std::size_t c, Layout, ...);
```

Factories include the static-style factories plus dimension-taking forms:

```cpp
Matrix::From(r, c, ...);
Matrix::From<R, C>(...);
Matrix::FromRows(r, c, ...);
Matrix::FromRows<R, C>(...);
Matrix::FromCols(r, c, ...);
Matrix::FromCols<R, C>(...);
```

Generation and resizing:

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

Inspection and access:

```cpp
Size(), Capacity(), Empty(), Rows(), Cols(), Shape();
operator()(row, col);
Data(); Span();
begin/end, cbegin/cend, rbegin/rend, crbegin/crend;
```

---

## 6. `linearx::Tensor`

### 6.1 Static: `Tensor<T, D...>`

Construction and factories:

```cpp
Tensor();
Tensor(args...);
Tensor(std::initializer_list<T>);
Tensor(std::span<T>);
Tensor::From(...);
Tensor::From(initializer_list / span);
```

Generation and copying:

```cpp
Tensor::Ones();
Tensor::Zeros();
Tensor::Randn() / Randn(min, max) / Randn(generator);
Tensor::Like() const;
Tensor::Clone() const;
```

Inspection and access:

```cpp
static consteval std::size_t Size();
static consteval std::size_t Rank();
static constexpr std::size_t Extent(std::size_t axis);
static consteval bool Empty();
operator()(I... indices);       // one integral index per axis
operator()(indices) const;
T* Data(); const T* Data() const;
Span(beginOffset = 0, endOffset = 0);
begin/end, cbegin/cend, rbegin/rend, crbegin/crend;
```

`operator()` requires exactly `sizeof...(D)` integral indices.

### 6.2 Dynamic: `Tensor<T, 0>`

Construction and factories:

```cpp
Tensor();
Tensor(std::initializer_list<std::size_t> dimensions);
Tensor(std::span<const std::size_t> dimensions);
Tensor::From(dimensions, values);
Tensor::From(initializer_list dimensions, initializer_list values);
```

Inspection, shape and storage:

```cpp
Size(), Capacity(), Empty(), Rank(), Extent(axis), Shape();
Reshape(std::span<const std::size_t>);
Reshape(std::initializer_list<std::size_t>);
Resize(std::span<const std::size_t>);
Resize(std::initializer_list<std::size_t>);
Data(); Span();
```

Access:

```cpp
operator()(I... indices);
operator()(std::span<const std::size_t>);
operator()(std::initializer_list<std::size_t>);
operator()(...) const for all three forms;
begin/end, cbegin/cend, rbegin/rend, crbegin/crend;
```

Dynamic access validates rank/count and index bounds through `Error`.

---

## 7. Views

`View.hpp` defines non-owning views and is independent of `Matrix.hpp`, `Vector.hpp`, and
`Tensor.hpp`.

### 7.1 `ViewLayout`

```cpp
enum class ViewLayout : std::uint32_t {
    RowOrder,
    ColOrder
};
```

### 7.2 Common view capabilities

- `MatrixView<T, L>`: `Rows`, `Cols`, `Size`, `Empty`, `Data`, `Span`, `operator[]`,
  `operator()(row, col)`, iterators.
- `VectorView<T>`: `Size`, `Empty`, `Data`, `Span`, `operator[]`, iterators.
- `TensorView<T>`: `Rank`, `Size`, `Empty`, `Extent`, `Shape`, `Data`, `Span`, `operator[]`,
  variable-index `operator()`, span/initializer-list `operator()`, iterators.

Views are non-owning except that `TensorView` owns a copied shape vector.

### 7.3 Automatic conversion

```cpp
MatrixView  <- object with .Rows(), .Cols(), .Data()
VectorView  <- object with .Size(), .Data()
TensorView  <- object with .Rank(), .Extent(i), .Data()
```

`MatrixView` recognizes `linearx::Matrix` without including `Matrix.hpp`; a `Matrix` layout maps
to the corresponding `ViewLayout`. Generic matrix-like types default to `RowOrder`.

The compatibility alias is:

```cpp
template <typename T, ViewLayout L = ViewLayout::RowOrder>
using Internal_Matrix_View = MatrixView<T, L>;
```

`Internal_MatrixView_Traits<T>` exposes `LayoutValue` and is used by the deduction guides to map
`linearx::Matrix` layouts to `ViewLayout`.

---

## 8. `Expression`

`Expression` is a non-template utility struct with static dispatch functions.

### 8.1 Comparison

```cpp
ComparsionMask(A);                 // mask shaped like A
Comparsion(A, B, Op);              // container/container
Comparsion(scalar, B, Op);         // scalar left
Comparsion(A, scalar, Op);         // scalar right
```

Return type is `Comparsion_Template<Template>`: a container of `std::uint8_t` with the same shape.

### 8.2 Assignment

```cpp
Assignment(A, B, Op);              // in-place A = Op(A, B)
Assignment(A, scalar, Op);         // in-place A = Op(A, scalar)
```

Both return `A&` and do not allocate.

### 8.3 Arithmetic

Scalar-left overloads:

```cpp
Arithmetic(scalar, const B&, Op);  // new result
Arithmetic(scalar, B&&, Op);       // reuse right rvalue
```

Scalar-right overloads:

```cpp
Arithmetic(const A&, scalar, Op);  // new result
Arithmetic(A&&, scalar, Op);       // reuse left rvalue
```

Container/container overloads:

```cpp
Arithmetic(const A&, const B&, Op);
Arithmetic(const A&, B&&, Op);
Arithmetic(A&&, const B&, Op);
Arithmetic(A&&, B&&, Op);
```

`Verify(A, B)` checks equal size/shape using `Error`. `Like(A, B)` verifies and returns
`A.Like()`.

---

## 9. Operators

### 9.1 Arithmetic

```cpp
+  -  *  /  %  &  |  ^
```

Each accepts container/container or scalar/container combinations. `*` dispatches to matrix
multiplication when both operands are matrices or matrix/vector; otherwise it is element-wise.

### 9.2 Compound assignment

```cpp
+=  -=  *=  /=  %=  &=  |=  ^=
```

`A` must be a non-const lvalue. Container/container forms require matching shape. Aliasing is
supported where no restricted storage is assumed.

### 9.3 Comparison

```cpp
==  !=  &&  ||  >=  <=  >  <
```

Returns a `std::uint8_t` mask container. `&&` and `||` are element-wise and do **not** preserve
built-in short-circuit behavior.

---

## 10. Production

`Production.hpp` defines:

```cpp
inline constexpr std::size_t Internal_Product_Unroll_Threshold = 8;
```

Static helpers:

```cpp
Internal_Trivally_Multiply(Matrix<M,K>, Matrix<K,N>) -> Matrix<M,N>
Internal_Trivally_Multiply(Matrix<M,K>, Vector<K>)       -> Vector<M>
Internal_Specific_Multiply(Matrix<0,0>, Matrix<0,0>)     -> Matrix<0,0>
Internal_Specific_Multiply(Matrix<0,0>, Vector<0>)        -> Vector<0>
```

Public operators:

```cpp
Matrix<M,K> * Matrix<K,N> -> Matrix<M,N>
Matrix<M,K> * Vector<K>   -> Vector<M>
Matrix<M,K> *= Matrix<K,K>;     // RHS must be square
```

Matrix multiplication supports rectangular inner dimensions. `*=` requires a square right-hand
side and keeps the left-hand shape. Static dimension errors use `static_assert`; dynamic errors
use `Error`.

---

## 11. Traits

Defined in `Traits.hpp`:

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

`Internal_Matrix_Traits` exposes `Scalar`, `Rows`, `Cols`, `LayoutValue`, `IsStatic`.
`Internal_Vector_Traits` exposes `Scalar`, `Size`, `IsStatic`.
`Comparsion_Template<T>` maps a container to a `std::uint8_t` mask of the same shape.

---

## 12. Formatting

```cpp
std::string Format(const Vector<T,N>&, std::string_view spec = {});
std::string Format(const Matrix<T,R,C,L>&, std::string_view spec = {});
std::string Format(const Tensor<T,D...>&, std::string_view spec = {});

std::ostream& operator<<(std::ostream&, const Vector<...>&);
std::ostream& operator<<(std::ostream&, const Matrix<...>&);
std::ostream& operator<<(std::ostream&, const Tensor<...>&);
```

`spec` is the element format specifier without surrounding braces. It is applied to every element:

```cpp
Format(matrix, ".3f");              // equivalent to std::format("{:.3f}", matrix)
std::format("{:d}", intMatrix);     // element specifier through formatter
```

Sign-column and decimal alignment are applied after element formatting.
`std::formatter` specializations support the same element specifier.

Conventions:

- Every numeric field reserves a separate one-character sign column.
- Nonnegative values use a space in the sign column; negative values use `-`.
- Vector fields are decimal-aligned across the whole vector.
- Matrix fields are decimal-aligned independently per logical column.
- Tensor fields share one global decimal-aligned width.
- Floating-point groups reserve at least one fractional digit.
- Scientific-notation values are expanded to fixed-point digits before width calculation.
- Empty containers format as `[]`.
- No trailing newline is added.

---

## 13. Error and Macros

### Error

```cpp
[[noreturn]] inline void Error(std::string_view message);
```

- Default: `std::terminate()`.
- `LINEARX_ENABLE_EXCEPTION` defined: throws `std::runtime_error(message)`.

### Public macros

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

## 14. Minimal Examples

```cpp
using linearx::Vector;
using linearx::Matrix;
using linearx::MatrixView;

Vector<double, 3> v{1.0, 2.0, 3.0};
Matrix<double, 2, 3> m{1.0, 2.0, 3.0,
                       4.0, 5.0, 6.0};
auto result = m * v;          // Vector<double, 2>

auto mask = (v > 1.5);        // Vector<std::uint8_t, 3>
m += 2.0;                     // compound scalar assignment
```

```cpp
double buffer[6]{1, 2, 3, 4, 5, 6};
linearx::MatrixView view{buffer, 2, 3};
view(1, 2) = 42.0;
```
