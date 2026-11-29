#!/usr/bin/env sh
# Build PyLinearx when needed and run the demo with the selected Python interpreter.

set -eu

EXAMPLE_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON_BIN=${PYTHON:-python3}

if ! find "$EXAMPLE_DIR" -maxdepth 1 -type f \( -name 'linearx*.so' -o -name 'linearx*.pyd' \) | grep -q .; then
    "$EXAMPLE_DIR/build.sh"
fi

exec "$PYTHON_BIN" "$EXAMPLE_DIR/demo.py"
