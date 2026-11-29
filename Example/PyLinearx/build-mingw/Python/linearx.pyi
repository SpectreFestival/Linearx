"""Type stubs for the PyLinearx extension module.

The runtime implementation is a compiled extension named ``linearx``. This stub
describes the public API for IDEs, static type checkers, and interactive help.

Linearx exposes dynamically sized vectors, matrices, and tensors whose element
type is selected at construction time through :class:`DType`. All element-wise
operations require matching dtypes. Matrix multiplication uses the ``@``
operator; ``*`` is always element-wise.
"""

from __future__ import annotations

from enum import Enum
from typing import Sequence, Tuple, Union, overload

#: A Python scalar accepted by Linearx constructors and element access.
Scalar = Union[int, float]

#: A tensor index: a single integer for rank-1 tensors, otherwise a tuple.
TensorIndex = Union[int, Tuple[int, ...]]


class DType(Enum):
    """Runtime scalar tag used by all PyLinearx containers.

    The naming scheme follows the C++ library:

    ``SS``
        Signed scalar, followed by the bit width.
    ``SU``
        Unsigned scalar, followed by the bit width.
    ``SSFloat``
        Single-precision floating point.
    ``SDFloat``
        Double-precision floating point.

    A ``DType`` describes element semantics, not storage layout or SIMD
    backend. Operations between different dtypes are rejected; use
    :meth:`Vector.astype`,:meth:`Matrix.astype` or :meth:`Tensor.astype`
    to convert explicitly.
    """

    SSInt08: DType
    SSInt16: DType
    SSInt32: DType
    SSInt64: DType
    SUInt08: DType
    SUInt16: DType
    SUInt32: DType
    SUInt64: DType
    SSFloat: DType
    SDFloat: DType


class Vector:
    """A dynamically sized one-dimensional Linearx vector.

    A vector owns its storage. The element type is fixed when the handle is
    created and is reported by :attr:`dtype`. Assignment and element access
    convert Python values to that dtype.

    Examples:
        >>> v = linearx.Vector([1, 2, 3], dtype=linearx.DType.SSInt32)
        >>> len(v)
        3
        >>> v[0]
        1
    """

    @overload
    def __init__(
        self,
        values: Sequence[Scalar],
        dtype: DType = DType.SDFloat,
    ) -> None:
        """Construct a vector from a sequence.

        Args:
            values: Source values in logical index order.
            dtype: Element type of the new vector. Defaults to ``SDFloat``.

        Raises:
            TypeError: If ``values`` is not a sequence or ``dtype`` is
                unsupported.
            ValueError: If an integer value is outside the range of the
                selected dtype.
        """

    @overload
    def __init__(
        self,
        size: int,
        dtype: DType = DType.SDFloat,
    ) -> None:
        """Construct a zero-initialized vector of a given length.

        Args:
            size: Number of elements. Must be non-negative.
            dtype: Element type of the new vector. Defaults to ``SDFloat``.

        Raises:
            TypeError: If ``dtype`` is unsupported.
            ValueError: If ``size`` is negative.
        """

    @property
    def dtype(self) -> DType:
        """Element type of this vector.

        Returns:
            The runtime scalar tag selected at construction.
        """

    @property
    def size(self) -> int:
        """Number of stored elements.

        Returns:
            The current vector length.
        """

    @property
    def shape(self) -> Tuple[int]:
        """Logical shape of the vector.

        Returns:
            A one-element tuple ``(size),``.
        """

    def astype(self, dtype: DType) -> Vector:
        """Create a new vector with a converted element type.

        The conversion is element-wise. This method never reinterprets the
        old storage and leaves the source vector usable.

        Args:
            dtype: Destination element type.

        Returns:
            A new vector with independent storage.

        Raises:
            TypeError: If ``dtype`` is unsupported.
        """

    def __len__(self) -> int:
        """Return the number of elements.

        Returns:
            The vector length.
        """

    def __getitem__(self, index: int) -> Scalar:
        """Return one element.

        Args:
            index: Zero-based index. Negative indices count from the end.

        Returns:
            The element as a Python ``int`` or ``float``.

        Raises:
            IndexError: If the normalized index is outside the vector.
        """

    def __setitem__(self, index: int, value: Scalar) -> None:
        """Assign one element.

        Args:
            index: Zero-based index. Negative indices count from the end.
            value: Value converted to :attr:`dtype`.

        Raises:
            IndexError: If the normalized index is outside the vector.
            ValueError: If an integer value is outside the dtype range.
            TypeError: If the value cannot be converted to the dtype.
        """

    def __add__(self, other: Union[Vector, Scalar]) -> Vector:
        """Add another vector or a scalar element-wise.

        Args:
            other: Vector with the same dtype and size, or a scalar.

        Returns:
            A new vector containing the element-wise sum.

        Raises:
            ValueError: If dtypes or sizes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __sub__(self, other: Union[Vector, Scalar]) -> Vector:
        """Subtract another vector or a scalar element-wise.

        Args:
            other: Vector with the same dtype and size, or a scalar.

        Returns:
            A new vector containing the element-wise difference.

        Raises:
            ValueError: If dtypes or sizes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __mul__(self, other: Union[Vector, Scalar]) -> Vector:
        """Multiply by another vector or a scalar element-wise.

        Args:
            other: Vector with the same dtype and size, or a scalar.

        Returns:
            A new vector containing the element-wise product.

        Raises:
            ValueError: If dtypes or sizes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __truediv__(self, other: Union[Vector, Scalar]) -> Vector:
        """Divide by another vector or a scalar element-wise.

        Args:
            other: Vector with the same dtype and size, or a non-zero scalar.

        Returns:
            A new vector containing the element-wise quotient.

        Raises:
            ValueError: If dtypes or sizes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __str__(self) -> str:
        """Return the human-readable Linearx formatting.

        Returns:
            Bracketed, aligned vector text.
        """

    def __repr__(self) -> str:
        """Return the same representation as :meth:`__str__`."""


class Matrix:
    """A dynamically sized two-dimensional Linearx matrix.

    Matrices use column-major storage by default in the C++ layer. The Python
    API exposes only logical row/column indexing; storage layout is not part of
    the supported Python surface.

    ``*`` performs element-wise multiplication. Use ``@`` for the matrix
    product, and ``@`` with a :class:`Vector` for a matrix-vector product.

    Examples:
        >>> m = linearx.Matrix([[1.0, 2.0], [3.0, 4.0]])
        >>> (m @ m).shape
        (2, 2)
    """

    @overload
    def __init__(
        self,
        rows: Sequence[Sequence[Scalar]],
        dtype: DType = DType.SDFloat,
    ) -> None:
        """Construct a matrix from nested row sequences.

        Args:
            rows: Row-major nested values. Every row must have the same length.
            dtype: Element type of the new matrix.

        Raises:
            TypeError: If ``rows`` is not a sequence of sequences or ``dtype``
                is unsupported.
            ValueError: If rows are ragged or a value cannot be represented by
                the selected dtype.
        """

    @overload
    def __init__(
        self,
        rows: int,
        cols: int,
        dtype: DType = DType.SDFloat,
    ) -> None:
        """Construct a zero-initialized matrix.

        Args:
            rows: Number of rows. Must be non-negative.
            cols: Number of columns. Must be non-negative.
            dtype: Element type of the new matrix.

        Raises:
            TypeError: If ``dtype`` is unsupported.
            ValueError: If a dimension is negative.
        """

    @property
    def dtype(self) -> DType:
        """Element type of this matrix.

        Returns:
            The runtime scalar tag selected at construction.
        """

    @property
    def rows(self) -> int:
        """Number of logical rows."""

    @property
    def cols(self) -> int:
        """Number of logical columns."""

    @property
    def shape(self) -> Tuple[int, int]:
        """Logical matrix shape.

        Returns:
            A ``(rows, cols)`` tuple.
        """

    def astype(self, dtype: DType) -> Matrix:
        """Create a new matrix with a converted element type.

        Args:
            dtype: Destination element type.

        Returns:
            A new matrix with independent storage.

        Raises:
            TypeError: If ``dtype`` is unsupported.
        """

    def __getitem__(self, index: Tuple[int, int]) -> Scalar:
        """Return one matrix element.

        Args:
            index: A ``(row, col)`` tuple. Negative indices count from the end
                of each dimension.

        Returns:
            The element as a Python ``int`` or ``float``.

        Raises:
            IndexError: If the index is not a two-tuple or is out of range.
        """

    def __setitem__(self, index: Tuple[int, int], value: Scalar) -> None:
        """Assign one matrix element.

        Args:
            index: A ``(row, col)`` tuple. Negative indices count from the end.
            value: Value converted to :attr:`dtype`.

        Raises:
            IndexError: If the index is not a two-tuple or is out of range.
            ValueError: If an integer value is outside the dtype range.
            TypeError: If the value cannot be converted to the dtype.
        """

    def __add__(self, other: Union[Matrix, Scalar]) -> Matrix:
        """Add a matrix or scalar element-wise.

        Args:
            other: Matrix with the same dtype and shape, or a scalar.

        Returns:
            A new matrix containing the element-wise sum.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __sub__(self, other: Union[Matrix, Scalar]) -> Matrix:
        """Subtract a matrix or scalar element-wise.

        Args:
            other: Matrix with the same dtype and shape, or a scalar.

        Returns:
            A new matrix containing the element-wise difference.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __mul__(self, other: Union[Matrix, Scalar]) -> Matrix:
        """Multiply element-wise by a matrix or scalar.

        This is **not** matrix multiplication. Use :meth:`__matmul__` (``@``)
        for the matrix product.

        Args:
            other: Matrix with the same dtype and shape, or a scalar.

        Returns:
            A new matrix containing the element-wise product.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __truediv__(self, other: Union[Matrix, Scalar]) -> Matrix:
        """Divide a matrix or scalar element-wise.

        Args:
            other: Matrix with the same dtype and shape, or a scalar.

        Returns:
            A new matrix containing the element-wise quotient.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __matmul__(self, other: Union[Matrix, Vector]) -> Union[Matrix, Vector]:
        """Compute a matrix product with ``@``.

        Args:
            other: A matrix whose row count equals ``self.cols``, or a vector
                whose size equals ``self.cols``.

        Returns:
            A matrix when ``other`` is a matrix, or a vector when ``other`` is
            a vector.

        Raises:
            ValueError: If dtypes differ or inner dimensions do not match.
            TypeError: If ``other`` is neither a matrix nor a vector.
        """

    def __str__(self) -> str:
        """Return the human-readable Linearx formatting."""

    def __repr__(self) -> str:
        """Return the same representation as :meth:`__str__`."""


class Tensor:
    """A dynamically ranked Linearx tensor.

    Rank and shape are runtime values. Elements are stored in row-major order;
    values passed to the constructor are consumed in that order and missing
    values remain zero.

    Examples:
        >>> t = linearx.Tensor([2, 2], [1.0, 2.0, 3.0, 4.0])
        >>> t.rank, t.shape
        (2, (2, 2))
    """

    @overload
    def __init__(
        self,
        shape: Sequence[int],
        values: Sequence[Scalar],
        dtype: DType = DType.SDFloat,
    ) -> None:
        """Construct a tensor from a shape and row-major flat values.

        Args:
            shape: Extents, outermost axis first. Every extent must be
                non-negative.
            values: Row-major values. At most ``prod(shape)`` values are read;
                missing values remain zero.
            dtype: Element type of the new tensor.

        Raises:
            TypeError: If ``shape`` or ``values`` is not a sequence, or
                ``dtype`` is unsupported.
            ValueError: If an extent is negative or a value is outside the
                selected dtype range.
        """

    @overload
    def __init__(
        self,
        shape: Sequence[int],
        dtype: DType = DType.SDFloat,
    ) -> None:
        """Construct a zero-initialized tensor.

        Args:
            shape: Extents, outermost axis first.
            dtype: Element type of the new tensor.

        Raises:
            TypeError: If ``shape`` is not a sequence or ``dtype`` is
                unsupported.
            ValueError: If an extent is negative.
        """

    @property
    def dtype(self) -> DType:
        """Element type of this tensor."""

    @property
    def rank(self) -> int:
        """Number of tensor axes."""

    @property
    def size(self) -> int:
        """Total number of stored elements."""

    @property
    def shape(self) -> Tuple[int, ...]:
        """Runtime shape, outermost axis first."""

    def astype(self, dtype: DType) -> Tensor:
        """Create a new tensor with a converted element type.

        Args:
            dtype: Destination element type.

        Returns:
            A new tensor with independent storage.

        Raises:
            TypeError: If ``dtype`` is unsupported.
        """

    def __len__(self) -> int:
        """Return the total number of elements."""

    def __getitem__(self, index: TensorIndex) -> Scalar:
        """Return one tensor element.

        Args:
            index: A scalar index for rank-1 tensors, otherwise a tuple with
                exactly :attr:`rank` entries.

        Returns:
            The element as a Python ``int`` or ``float``.

        Raises:
            IndexError: If the index count does not match :attr:`rank` or an
                index is out of range.
        """

    def __setitem__(self, index: TensorIndex, value: Scalar) -> None:
        """Assign one tensor element.

        Args:
            index: A scalar index for rank-1 tensors, otherwise a tuple with
                exactly :attr:`rank` entries.
            value: Value converted to :attr:`dtype`.

        Raises:
            IndexError: If the index count does not match :attr:`rank` or an
                index is out of range.
            ValueError: If an integer value is outside the dtype range.
            TypeError: If the value cannot be converted to the dtype.
        """

    def __add__(self, other: Union[Tensor, Scalar]) -> Tensor:
        """Add a tensor or scalar element-wise.

        Args:
            other: Tensor with the same dtype and shape, or a scalar.

        Returns:
            A new tensor containing the element-wise sum.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __sub__(self, other: Union[Tensor, Scalar]) -> Tensor:
        """Subtract a tensor or scalar element-wise.

        Args:
            other: Tensor with the same dtype and shape, or a scalar.

        Returns:
            A new tensor containing the element-wise difference.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __mul__(self, other: Union[Tensor, Scalar]) -> Tensor:
        """Multiply by a tensor or scalar element-wise.

        Args:
            other: Tensor with the same dtype and shape, or a scalar.

        Returns:
            A new tensor containing the element-wise product.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __truediv__(self, other: Union[Tensor, Scalar]) -> Tensor:
        """Divide by a tensor or scalar element-wise.

        Args:
            other: Tensor with the same dtype and shape, or a scalar.

        Returns:
            A new tensor containing the element-wise quotient.

        Raises:
            ValueError: If dtypes or shapes do not match.
            TypeError: If a scalar cannot be converted to the dtype.
        """

    def __str__(self) -> str:
        """Return the human-readable Linearx formatting."""

    def __repr__(self) -> str:
        """Return the same representation as :meth:`__str__`."""
