#!/usr/bin/env sh
# Build PyLinearx and copy the extension plus its type stub into this example directory.
#
# Usage:
#   ./build.sh
#   PYTHON=/usr/bin/python3 ./build.sh
#
# The Python executable used here must match the executable used to run demo.py.

set -eu

EXAMPLE_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT_DIR=$(CDPATH= cd -- "$EXAMPLE_DIR/../.." && pwd)
BUILD_DIR="$EXAMPLE_DIR/build"
CMAKE_BIN=${CMAKE:-cmake}
PYTHON_BIN=${PYTHON:-python3}

echo "Root:      $ROOT_DIR"
echo "Build dir: $BUILD_DIR"
echo "Python:    $PYTHON_BIN"

"$CMAKE_BIN" -S "$ROOT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLINEARX_BUILD_BENCHMARKS=OFF \
    -DLINEARX_BUILD_TESTS=OFF \
    -DLINEARX_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="$PYTHON_BIN"

"$CMAKE_BIN" --build "$BUILD_DIR" --config Release --target PyLinearx

EXTENSION=$(find "$BUILD_DIR" -type f \( -name 'linearx*.so' -o -name 'linearx*.pyd' \) | head -n 1)
if [ -z "$EXTENSION" ]; then
    echo "Could not find linearx*.so or linearx*.pyd under $BUILD_DIR" >&2
    exit 1
fi

rm -f "$EXAMPLE_DIR"/linearx*.so "$EXAMPLE_DIR"/linearx*.pyd
cp "$EXTENSION" "$EXAMPLE_DIR/"
cp "$ROOT_DIR/Python/linearx.pyi" "$EXAMPLE_DIR/linearx.pyi"

echo "Copied: $(basename "$EXTENSION")"
echo "Run:"
echo "  $PYTHON_BIN $EXAMPLE_DIR/demo.py"
