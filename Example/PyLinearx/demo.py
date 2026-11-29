"""Minimal runnable PyLinearx demonstration.

Run this file after building the extension with ``build.ps1`` (Windows) or
``build.sh`` (Linux/macOS). The script expects the generated ``linearx*.pyd``
or ``linearx*.so`` to sit next to it.
"""

from __future__ import annotations

import linearx


def main() -> None:
    A = linearx.Tensor([2, 2, 3], [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], dtype=linearx.DType.SSFloat)
    print(A)


if __name__ == "__main__":
    main()
