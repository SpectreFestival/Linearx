# Linearx

**Linearx** is a C++20 linear algebra library.

The original goal of this project is to turn what I learn about linear algebra into code that can be
run, verified, and composed. Linear algebra spans many areas, so the repository intentionally
contains a number of empty files and directories. They are a development roadmap, not omissions.

Current version:

```text
0.0.0.1
```

License:

```text
Apache License 2.0
```

The project is still under development. Interfaces and implementations may continue to change.

---

## Design Goals

### Core: Containers That Behave Like Scalars

The primary goal of the Core module is not to implement every linear algebra algorithm. Instead, it
provides a unified container and expression foundation so that:

```cpp
Matrix
Vector
Tensor
```

can participate in:

```cpp
+
-
*
/
```

as well as assignment, comparison, and formatting, much like ordinary scalar values.

Core focuses on:

- Static and dynamic extents;
- RowMajor / ColMajor layouts;
- Uniform element access;
- Expression-based arithmetic;
- Consistent semantics across Matrix, Vector, and Tensor;
- Read-only and writable views;
- A usage experience close to ordinary scalar arithmetic.

Example:

```cpp
linearx::Vector<float, 3> a{1.0f, 2.0f, 3.0f};
linearx::Vector<float, 3> b{4.0f, 5.0f, 6.0f};

auto c = a + b;
auto d = a * 2.0f - b;
```

### Transpose and Other Transforms Are Not Part of Core

Core is responsible for containers and element-wise expression semantics only.

Transpose, rotation, scaling, Householder transforms, Givens transforms, and similar operations are
transformations. They belong to the `Transform` module, not to Core.

This keeps responsibilities clear:

```text
Core       containers + expressions + element-wise arithmetic
Transform  transpose, rotations, orthogonal transforms, ...
```

---

## Current Status

### Implemented

Core module:

- `Vector`
- `Matrix`
- `Tensor`
- `MatrixView`
- `VectorView`
- `TensorView`
- Arithmetic operators
- Compound assignment
- Comparisons
- Expression dispatch
- Matrix/vector multiplication
- Formatting
- Traits
- Unified error handling

Algorithm module, implemented or being completed:

- LU decomposition
- LAPACK-style `ipiv` permutation handling
- `P / L / U` factor extraction
- Linear system solving
- Determinant
- Matrix inverse
- Trace
- Element sum
- Numerical rank

### In Progress

Many Algorithm headers and the Transform, Signal, Geometry, Sparse, ML, and Image modules are
currently empty. They are future roadmap items, not finished features.

---

## Quick Start

### Requirements

- C++20;
- GCC, Clang, MSVC, or MinGW;
- AVX2-capable hardware when using the Sequence/AVX code.

### Include Headers

```cpp
#include <Linearx/Linearx.hpp>
```

You can also include only the required modules:

```cpp
#include <Linearx/Core.hpp>
#include <Linearx/Algorithm.hpp>
```

### Basic Containers

```cpp
#include <Linearx/Linearx.hpp>
#include <iostream>

int main() {
    linearx::Vector<float, 3> a{1.0f, 2.0f, 3.0f};
    linearx::Vector<float, 3> b{4.0f, 5.0f, 6.0f};

    auto sum = a + b;
    auto scaled = a * 2.0f;

    std::cout << "a + b = " << sum << '\n';
    std::cout << "a * 2 = " << scaled << '\n';
}
```

### LU Decomposition

```cpp
#include <Linearx/Linearx.hpp>
#include <iostream>

int main() {
    linearx::Matrix<double, 3, 3> A{
        4.0, 3.0, 2.0,
        3.0, 4.0, 3.0,
        2.0, 3.0, 4.0
    };

    auto [packed, ipiv] = linearx::LU_Decomposition(A);
    auto [P, L, U] = linearx::LU(A);

    std::cout << "P = " << P << '\n';
    std::cout << "L = " << L << '\n';
    std::cout << "U = " << U << '\n';

    // P * L * U == A
}
```

`LU_Decomposition` returns an `LUResult`. Because `LUResult` provides a tuple interface, it can be
used directly as:

```cpp
auto [packed, ipiv] = linearx::LU_Decomposition(A);
```

`LU` returns `(P, L, U)`:

```cpp
auto [P, L, U] = linearx::LU(A);
```

with:

```text
P * L * U == A
```

---

## Building

The library is currently organized as header-only code. CMake targets are used for the demo,
internal benchmarks, and tests.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

On Windows with MinGW or Clang:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

You can also compile directly with the include path:

```bash
g++ -std=c++20 -O3 -Iinclude main.cpp
```

When using Sequence/AVX code, enable AVX2:

```bash
g++ -std=c++20 -O3 -mavx2 -Iinclude main.cpp
```

### CMake Targets

```text
Linearx              demo executable
Linearx_Benchmark    internal Google Benchmark target
Linearx_GTest        GoogleTest target
```

Google Benchmark is taken from:

```text
ThirdPart/benchmark
```

If it is missing, CMake fetches Google Benchmark with `FetchContent`. GoogleTest is resolved with
`find_package(GTest)` first and fetched from upstream if it is not available.

The CMake configuration supports MSVC, MinGW, Clang, and GCC:

- MSVC: `/W4 /permissive- /O2`
- MinGW / GCC / Clang: `-Wall -Wextra -Wpedantic -O3`

AVX2 flags are intentionally not applied globally because most Core and Algorithm code is portable.
Add `-mavx2` only when a target uses the Sequence/AVX headers.

---

## Directory Layout

```text
Linearx/
├── include/
│   └── Linearx/
│       ├── Core/          containers, views, expressions, arithmetic, formatting
│       ├── Algorithm/     linear evaluation algorithms
│       ├── Transform/     transformation algorithms
│       ├── Signal/        signal-processing algorithms
│       ├── Geometry/      geometry algorithms
│       ├── Sparse/        sparse algorithms
│       ├── ML/            simple machine-learning algorithms
│       ├── Image/         image-processing algorithms
│       └── Extension/     extensions
├── Test/                  standalone internal tests
├── Benchmark/             internal Google Benchmark sources
├── GTest/                 GoogleTest sources
├── Python/                PyLinearx bindings for Core
├── ThirdPart/             vendored third-party dependencies
├── CMakeLists.txt
├── main.cpp
├── LICENSE
├── NOTICE
└── README.md
```

### Module Responsibilities

| Module      | Responsibility                                                            | Status      |
|-------------|---------------------------------------------------------------------------|-------------|
| `Core`      | `Vector`, `Matrix`, `Tensor`, views, expressions, basic arithmetic        | Implemented |
| `Algorithm` | LU, Solve, Determinant, Inverse, Trace, Sum, Rank, and related algorithms | In progress |
| `Transform` | Transpose, rotations, scaling, orthogonal transforms                      | Roadmap     |
| `Signal`    | FFT, DCT, convolution, and related algorithms                             | Roadmap     |
| `Geometry`  | Geometry transforms and calculations                                      | Roadmap     |
| `Sparse`    | Sparse matrices and sparse solving                                        | Roadmap     |
| `ML`        | Simple machine-learning algorithms                                        | Roadmap     |
| `Image`     | Image-processing algorithms                                               | Roadmap     |
| `Extension` | Extension features                                                        | Roadmap     |

---

## Testing

### Standalone Tests

The `Test/` directory contains standalone internal tests used during development.

Naming convention:

```text
Internal_Test_xxx.cpp
```

Current coverage includes:

- Container construction and sizes;
- Arithmetic, assignment, and comparison;
- Matrix/vector multiplication;
- Views;
- Formatting;
- LU decomposition and permutation;
- Solve;
- Determinant;
- Inverse;
- Trace;
- Sum;
- Rank.

### GoogleTest

The `GTest/` directory contains GoogleTest-based tests:

```text
GTest/Internal_GTest_Core.cpp
GTest/Internal_GTest_Algorithm.cpp
```

Build and run them with:

```bash
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

Disable the test target if needed:

```bash
cmake -S . -B build -DLINEARX_BUILD_TESTS=OFF
```

---

## Benchmarks

`Benchmark/` contains internal Google Benchmark sources:

```text
Internal_Benchmark_Main.cpp
Internal_Benchmark_Vector.cpp
Internal_Benchmark_Matrix.cpp
Internal_Benchmark_LU.cpp
```

The benchmarks compare Linearx only against itself. There is no Eigen comparison in this benchmark
suite.

Build:

```bash
cmake -S . -B build
cmake --build build --config Release --target Linearx_Benchmark
```

Disable benchmarks if needed:

```bash
cmake -S . -B build -DLINEARX_BUILD_BENCHMARKS=OFF
```

---

## Python Bindings

The `Python/` directory builds the `PyLinearx` extension module. The import name is `linearx`:

```python
import linearx

v = linearx.Vector([1, 2, 3])
m = linearx.Matrix([[1, 2], [3, 4]])

print(v + v)
print(m @ m)   # matrix product
print(m * m)   # element-wise product
```

The first Core binding supports dynamic `Vector`, `Matrix`, and `Tensor` with these runtime scalar
types:

```text
SSInt08, SSInt16, SSInt32, SSInt64
SUInt08, SUInt16, SUInt32, SUInt64
SSFloat, SDFloat
```

Build target:

```bash
cmake -S . -B build
cmake --build build --config Release --target PyLinearx
```

Disable Python bindings if needed:

```bash
cmake -S . -B build -DLINEARX_BUILD_PYTHON=OFF
```

---

## Design Notes

### Static and Dynamic Extents

```cpp
linearx::Vector<float, 3>   // static length
linearx::Vector<float, 0>   // dynamic length

linearx::Matrix<float, 3, 3>  // static shape
linearx::Matrix<float, 0, 0>  // dynamic shape
```

### Layouts

```cpp
linearx::Layout::RowMajor
linearx::Layout::ColMajor
```

The default layout is `ColMajor`.

### Views

Views are non-owning and do not copy data:

```cpp
linearx::Matrix<double, 0, 0> matrix = ...;
linearx::MatrixView view = matrix;
```

Views are suitable as algorithm parameters and help avoid unnecessary copies.

### Expressions and Arithmetic

Core arithmetic is dispatched through the Expression layer and supports:

- Container + container;
- Container + scalar;
- Scalar + container;
- Compound assignment;
- Comparison.

Matrix multiplication and matrix-vector multiplication are constrained separately by `Production` to
avoid confusing them with element-wise multiplication.

---

## Roadmap

Planned work includes:

- Completing additional algorithms;
- Implementing transpose and orthogonal transforms in `Transform`;
- Completing the `Signal`, `Geometry`, `Sparse`, `ML`, and `Image` modules;
- Expanding systematic tests and benchmarks;
- Improving API documentation;
- Optimizing AVX2 and memory-access paths;
- Keeping Core container semantics stable.

The library is still under development. The hope is that, once complete, it will be a useful tool
for learning linear algebra, validating algorithms, and understanding numerical computation.

---

## License

This project is licensed under the Apache License 2.0.

```text
Copyright 2026 SuXuanyu
Licensed under the Apache License, Version 2.0
```

See [LICENSE](<A:\Linearx\LICENSE>) for the full license text and [NOTICE](<A:\Linearx\NOTICE>) for
the project notice.
