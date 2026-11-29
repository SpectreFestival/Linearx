# PyLinearx Example

This directory is a complete, runnable PyLinearx example template.

After building the extension, the directory contains:

```text
Example/PyLinearx/
├── build.ps1          Windows build helper
├── build.sh           Linux/macOS build helper
├── run_demo.ps1       Windows build-and-run helper
├── run_demo.sh        Linux/macOS build-and-run helper
├── demo.py            runnable demonstration
├── linearx.pyi        Python type stub for IDE/type-checker support
└── linearx*.pyd       generated Windows extension (after build)
```

On Linux/macOS the generated extension is `linearx*.so`.

## Build

### Windows PowerShell

```powershell
cd A:\Linearx\Example\PyLinearx
.\build.ps1
```

If `python` does not resolve to the interpreter you intend to use:

```powershell
$env:PYTHON = "A:\Msys2\ucrt64\bin\python.exe"
.\build.ps1
```

The Python executable used for the build and the executable used to run the
demo must have the same ABI. On Windows, do not mix MSYS2/MinGW Python with an
MSVC-built extension.

### Linux / macOS

```bash
cd Example/PyLinearx
./build.sh
```

or select the interpreter explicitly:

```bash
PYTHON=/usr/bin/python3 ./build.sh
```

### Manual CMake build

```bash
cmake -S ../.. -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLINEARX_BUILD_BENCHMARKS=OFF \
  -DLINEARX_BUILD_TESTS=OFF \
  -DLINEARX_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE=/path/to/python

cmake --build build --config Release --target PyLinearx
```

Then copy the generated `linearx*.pyd` or `linearx*.so` and `linearx.pyi` into
this directory.

## Run

Build and run in one command:

```powershell
.\run_demo.ps1
```

Or run the already-built demo:

```powershell
python demo.py
```

or with the selected interpreter:

```powershell
& "A:\Msys2\ucrt64\bin\python.exe" demo.py
```

Expected sections include:

```text
PyLinearx demo
============================================================
int vector: [ 1,  2,  3]
dtype: DType.SSInt32
shape: (3,)
converted vector: [ 1.0,  2.0,  3.0]
...
matrix product @:
...
tensor rank/size/shape: 2 4 (2, 2)
```

## Python API

```python
import linearx

v = linearx.Vector([1, 2, 3])
m = linearx.Matrix([[1, 2], [3, 4]])
t = linearx.Tensor([2, 2], [1, 2, 3, 4])
```

### DType

```python
linearx.DType.SSInt08
linearx.DType.SSInt16
linearx.DType.SSInt32
linearx.DType.SSInt64
linearx.DType.SUInt08
linearx.DType.SUInt16
linearx.DType.SUInt32
linearx.DType.SUInt64
linearx.DType.SSFloat
linearx.DType.SDFloat
```

### Arithmetic

```python
a + b       # element-wise
a - b       # element-wise
a * b       # element-wise
a / b       # element-wise
m @ m       # matrix product
m @ v       # matrix-vector product
```

Matrix `*` is element-wise; matrix `@` is the matrix product.

### Type conversion

```python
v32 = v.astype(linearx.DType.SSInt32)
vf = v.astype(linearx.DType.SSFloat)
```

`astype` creates a new handle and new storage. The source handle is unchanged.

## Type Stub

`linearx.pyi` is copied next to the generated extension by `build.ps1` and
`build.sh`. IDEs such as Pylance and PyCharm use it to show:

- constructor overloads;
- `dtype`, `size`, `rows`, `cols`, `rank`, `shape`;
- `__getitem__` and `__setitem__` signatures;
- arithmetic return types;
- `astype` and matrix multiplication usage.

## Troubleshooting

### `ModuleNotFoundError: No module named 'linearx'`

Make sure the generated extension is in this directory, or run Python from this
directory. `build.ps1`/`build.sh` copy the extension here automatically.

### `ImportError: DLL load failed`

The MinGW runtime directory may not be on `PATH`:

```powershell
$env:Path = "A:\Msys2\ucrt64\bin;" + $env:Path
```

### Python ABI mismatch

Use the same Python executable for:

1. CMake configuration;
2. building the extension;
3. running `demo.py`.

Mixing Python versions or MSVC/MinGW ABIs produces import failures.
