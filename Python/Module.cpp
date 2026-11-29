/***********************************************************************************
 * @file Module.cpp
 * @brief PyLinearx module: Python bindings for the Linearx Core module.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#include "Matrix.hpp"
#include "Tensor.hpp"
#include "Types.hpp"
#include "Vector.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pylinearx = linearx::python;

namespace {
    /**
     * @brief Normalizes a Python index and validates its bounds.
     *
     * @param index Python index; negative values are counted from the end.
     * @param size Number of available elements.
     * @return Zero-based C++ index.
     *
     * @pre `index` must address an existing element after normalization.
     * @post The input object is not modified.
     * @throw pybind11::index_error when the normalized index is outside `[0, size)`.
     */
    std::size_t NormalizeIndex(const pybind11::ssize_t index, const std::size_t size) {
        pybind11::ssize_t normalized = index;
        if (normalized < 0) {
            normalized += static_cast<pybind11::ssize_t>(size);
        }
        if (normalized < 0 || normalized >= static_cast<pybind11::ssize_t>(size)) {
            throw pybind11::index_error("index out of range");
        }
        return static_cast<std::size_t>(normalized);
    }

    /**
     * @brief Converts a Python integer to a range-checked signed scalar.
     *
     * @tparam T Signed destination scalar type.
     * @param value Python integer object.
     * @return Converted runtime scalar.
     *
     * @pre `value` must be an integer representable by `T`.
     * @post The Python object is not modified.
     * @throw pybind11::value_error when the value is outside the `T` range.
     */
    template <typename T>
    pylinearx::Scalar SignedScalar(const pybind11::handle& value) {
        const auto number = pybind11::cast<std::int64_t>(value);
        if (number < static_cast<std::int64_t>(std::numeric_limits<T>::min( )) ||
            number > static_cast<std::int64_t>(std::numeric_limits<T>::max( ))) {
            throw pybind11::value_error("integer value out of range");
        }
        return static_cast<T>(number);
    }

    /**
     * @brief Converts a Python integer to a range-checked unsigned scalar.
     *
     * @tparam T Unsigned destination scalar type.
     * @param value Python integer object.
     * @return Converted runtime scalar.
     *
     * @pre `value` must be a non-negative integer representable by `T`.
     * @post The Python object is not modified.
     * @throw pybind11::value_error when the value is outside the `T` range.
     */
    template <typename T>
    pylinearx::Scalar UnsignedScalar(const pybind11::handle& value) {
        const auto number = pybind11::cast<std::uint64_t>(value);
        if (number > static_cast<std::uint64_t>(std::numeric_limits<T>::max( ))) {
            throw pybind11::value_error("unsigned integer value out of range");
        }
        return static_cast<T>(number);
    }

    /**
     * @brief Converts a Python scalar to the requested runtime dtype.
     *
     * @param value Python int or float.
     * @param dtype Requested destination tag.
     * @return Runtime scalar holding the converted value.
     *
     * @pre `dtype` must be one of the supported SS/SU/SSFloat/SDFloat tags.
     * @pre `value` must be representable by the destination scalar type.
     * @post The Python object is not modified.
     * @throw pybind11::value_error for out-of-range integers.
     * @throw pybind11::type_error for an unsupported dtype or Python type.
     */
    pylinearx::Scalar ScalarFromPython(const pybind11::handle& value, const pylinearx::DType dtype) {
        switch (dtype) {
        case pylinearx::DType::SSInt08: return SignedScalar<pylinearx::SSInt08>(value);
        case pylinearx::DType::SSInt16: return SignedScalar<pylinearx::SSInt16>(value);
        case pylinearx::DType::SSInt32: return SignedScalar<pylinearx::SSInt32>(value);
        case pylinearx::DType::SSInt64: return SignedScalar<pylinearx::SSInt64>(value);
        case pylinearx::DType::SUInt08: return UnsignedScalar<pylinearx::SUInt08>(value);
        case pylinearx::DType::SUInt16: return UnsignedScalar<pylinearx::SUInt16>(value);
        case pylinearx::DType::SUInt32: return UnsignedScalar<pylinearx::SUInt32>(value);
        case pylinearx::DType::SUInt64: return UnsignedScalar<pylinearx::SUInt64>(value);
        case pylinearx::DType::SSFloat: return static_cast<pylinearx::SSFloat>(pybind11::cast<pylinearx::SDFloat>(value));
        case pylinearx::DType::SDFloat: return pybind11::cast<pylinearx::SDFloat>(value);
        }
        throw pybind11::type_error("unsupported dtype");
    }

    /**
     * @brief Converts a runtime scalar to a Python int or float.
     *
     * @param value Runtime scalar variant.
     * @return Python integer for integral tags, Python float for floating tags.
     *
     * @pre The variant must contain one of the supported scalar alternatives.
     * @post The runtime scalar is not modified.
     */
    pybind11::object ScalarToPython(const pylinearx::Scalar& value) {
        return std::visit([]<typename T0> (const T0 item) -> pybind11::object {
            using T = std::decay_t<T0>;
            if constexpr (
                std::is_same_v<T, pylinearx::SSInt08> ||
                std::is_same_v<T, pylinearx::SSInt16> ||
                std::is_same_v<T, pylinearx::SSInt32> ||
                std::is_same_v<T, pylinearx::SSInt64>) {
                return pybind11::cast(static_cast<std::int64_t>(item));
            } else if constexpr (
                std::is_same_v<T, pylinearx::SUInt08> ||
                std::is_same_v<T, pylinearx::SUInt16> ||
                std::is_same_v<T, pylinearx::SUInt32> ||
                std::is_same_v<T, pylinearx::SUInt64>) {
                return pybind11::cast(static_cast<pylinearx::SUInt64>(item));
            } else {
                return pybind11::cast(static_cast<pylinearx::SDFloat>(item));
            }
        }, value);
    }

    /**
     * @brief Creates a dynamic vector model for a runtime dtype.
     *
     * @param dtype Requested element type.
     * @param size Number of elements.
     * @return Owning vector implementation.
     *
     * @pre `dtype` must be supported; `size` may be zero.
     * @post The returned vector is zero-initialized.
     * @throw pybind11::type_error for an unsupported dtype; allocation errors propagate.
     */
    std::unique_ptr<pylinearx::VectorConcept> MakeVectorImpl(const pylinearx::DType dtype, const std::size_t size) {
        switch (dtype) {
        case pylinearx::DType::SSInt08: return pylinearx::MakeVector<pylinearx::SSInt08>(size);
        case pylinearx::DType::SSInt16: return pylinearx::MakeVector<pylinearx::SSInt16>(size);
        case pylinearx::DType::SSInt32: return pylinearx::MakeVector<pylinearx::SSInt32>(size);
        case pylinearx::DType::SSInt64: return pylinearx::MakeVector<pylinearx::SSInt64>(size);
        case pylinearx::DType::SUInt08: return pylinearx::MakeVector<pylinearx::SUInt08>(size);
        case pylinearx::DType::SUInt16: return pylinearx::MakeVector<pylinearx::SUInt16>(size);
        case pylinearx::DType::SUInt32: return pylinearx::MakeVector<pylinearx::SUInt32>(size);
        case pylinearx::DType::SUInt64: return pylinearx::MakeVector<pylinearx::SUInt64>(size);
        case pylinearx::DType::SSFloat: return pylinearx::MakeVector<pylinearx::SSFloat>(size);
        case pylinearx::DType::SDFloat: return pylinearx::MakeVector<pylinearx::SDFloat>(size);
        }
        throw pybind11::type_error("unsupported dtype");
    }

    /**
     * @brief Creates a dynamic matrix model for a runtime dtype.
     *
     * @param dtype Requested element type.
     * @param rows Requested row count.
     * @param cols Requested column count.
     * @return Owning matrix implementation.
     *
     * @pre `dtype` must be supported; zero dimensions are allowed.
     * @post The returned matrix is zero-initialized.
     * @throw pybind11::type_error for an unsupported dtype; allocation errors propagate.
     */
    std::unique_ptr<pylinearx::MatrixConcept>
    MakeMatrixImpl(const pylinearx::DType dtype, const std::size_t rows, const std::size_t cols) {
        switch (dtype) {
        case pylinearx::DType::SSInt08: return pylinearx::MakeMatrix<pylinearx::SSInt08>(rows, cols);
        case pylinearx::DType::SSInt16: return pylinearx::MakeMatrix<pylinearx::SSInt16>(rows, cols);
        case pylinearx::DType::SSInt32: return pylinearx::MakeMatrix<pylinearx::SSInt32>(rows, cols);
        case pylinearx::DType::SSInt64: return pylinearx::MakeMatrix<pylinearx::SSInt64>(rows, cols);
        case pylinearx::DType::SUInt08: return pylinearx::MakeMatrix<pylinearx::SUInt08>(rows, cols);
        case pylinearx::DType::SUInt16: return pylinearx::MakeMatrix<pylinearx::SUInt16>(rows, cols);
        case pylinearx::DType::SUInt32: return pylinearx::MakeMatrix<pylinearx::SUInt32>(rows, cols);
        case pylinearx::DType::SUInt64: return pylinearx::MakeMatrix<pylinearx::SUInt64>(rows, cols);
        case pylinearx::DType::SSFloat: return pylinearx::MakeMatrix<pylinearx::SSFloat>(rows, cols);
        case pylinearx::DType::SDFloat: return pylinearx::MakeMatrix<pylinearx::SDFloat>(rows, cols);
        }
        throw pybind11::type_error("unsupported dtype");
    }

    /**
     * @brief Creates a dynamic tensor model for a runtime dtype and shape.
     *
     * @param dtype Requested element type.
     * @param shape Extents, outermost axis first.
     * @return Owning tensor implementation.
     *
     * @pre `dtype` must be supported and every extent's product must fit in `std::size_t`.
     * @post The returned tensor is zero-initialized.
     * @throw pybind11::type_error for an unsupported dtype; allocation errors propagate.
     */
    std::unique_ptr<pylinearx::TensorConcept> MakeTensorImpl(const pylinearx::DType dtype, const std::vector<std::size_t>& shape) {
        switch (dtype) {
        case pylinearx::DType::SSInt08: return pylinearx::MakeTensor<pylinearx::SSInt08>(shape);
        case pylinearx::DType::SSInt16: return pylinearx::MakeTensor<pylinearx::SSInt16>(shape);
        case pylinearx::DType::SSInt32: return pylinearx::MakeTensor<pylinearx::SSInt32>(shape);
        case pylinearx::DType::SSInt64: return pylinearx::MakeTensor<pylinearx::SSInt64>(shape);
        case pylinearx::DType::SUInt08: return pylinearx::MakeTensor<pylinearx::SUInt08>(shape);
        case pylinearx::DType::SUInt16: return pylinearx::MakeTensor<pylinearx::SUInt16>(shape);
        case pylinearx::DType::SUInt32: return pylinearx::MakeTensor<pylinearx::SUInt32>(shape);
        case pylinearx::DType::SUInt64: return pylinearx::MakeTensor<pylinearx::SUInt64>(shape);
        case pylinearx::DType::SSFloat: return pylinearx::MakeTensor<pylinearx::SSFloat>(shape);
        case pylinearx::DType::SDFloat: return pylinearx::MakeTensor<pylinearx::SDFloat>(shape);
        }
        throw pybind11::type_error("unsupported dtype");
    }

    /**
     * @brief Parses a Python shape and rejects negative extents.
     *
     * @param shape Python sequence of integer extents.
     * @return C++ extent vector.
     *
     * @pre Every item must be an integer.
     * @pre Every extent must be non-negative.
     * @post The Python sequence is not modified.
     * @throw pybind11::value_error for a negative extent.
     */
    std::vector<std::size_t> ShapeFromPython(const pybind11::sequence& shape) {
        std::vector<std::size_t> result;
        result.reserve(shape.size( ));
        for (const pybind11::handle& item: shape) {
            const auto dimension = pybind11::cast<std::int64_t>(item);
            if (dimension < 0) {
                throw pybind11::value_error("tensor dimensions must be non-negative");
            }
            result.push_back(static_cast<std::size_t>(dimension));
        }
        return result;
    }

    /**
     * @brief Parses a Python scalar or tuple tensor index.
     *
     * @param index Python integer or tuple of integers.
     * @param rank Expected tensor rank.
     * @return One index per tensor axis.
     *
     * @pre Tuple indices must contain exactly `rank` items.
     * @pre A scalar index is accepted only when `rank == 1`.
     * @post The Python object is not modified.
     * @throw pybind11::index_error for rank/count mismatch.
     */
    std::vector<std::size_t> IndicesFromPython(const pybind11::object& index, const std::size_t rank) {
        std::vector<std::size_t> indices;
        if (pybind11::isinstance<pybind11::tuple>(index)) {
            const auto tuple = pybind11::cast<pybind11::tuple>(index);
            indices.reserve(tuple.size( ));
            for (const pybind11::handle& item: tuple) {
                indices.push_back(static_cast<std::size_t>(pybind11::cast<pybind11::ssize_t>(item)));
            }
        } else {
            if (rank != 1) {
                throw pybind11::index_error("tensor index must be a tuple for rank > 1");
            }
            indices.push_back(static_cast<std::size_t>(pybind11::cast<pybind11::ssize_t>(index)));
        }
        if (indices.size( ) != rank) {
            throw pybind11::index_error("tensor index count does not match rank");
        }
        return indices;
    }

    /**
     * @brief Converts a C++ shape vector to a Python tuple.
     *
     * @param shape Extents, outermost axis first.
     * @return Python tuple of unsigned integers.
     *
     * @pre The shape is already validated.
     * @post The input vector is not modified.
     */
    pybind11::object ShapeTuple(const std::vector<std::size_t>& shape) {
        pybind11::tuple result(shape.size( ));
        for (std::size_t index = 0; index < shape.size( ); ++index) {
            result[index] = pybind11::cast(shape[index]);
        }
        return result;
    }

    /**
     * @brief Builds a vector from a Python sequence and dtype.
     *
     * @param values Python sequence of scalars.
     * @param dtype Destination element type.
     * @return Owning vector implementation.
     *
     * @pre Every element must be representable by `dtype`.
     * @post Returns a new vector; the Python sequence is unchanged.
     */
    std::unique_ptr<pylinearx::VectorConcept> VectorFromSequence(const pybind11::sequence& values, const pylinearx::DType dtype) {
        auto result = MakeVectorImpl(dtype, values.size( ));
        for (std::size_t index = 0; index < values.size( ); ++index) {
            result->Set(index, ScalarFromPython(values[index], dtype));
        }
        return result;
    }

    /**
     * @brief Builds a matrix from a rectangular nested Python sequence.
     *
     * @param rows Python sequence of row sequences.
     * @param dtype Destination element type.
     * @return Owning matrix implementation.
     *
     * @pre Every row must be a sequence of exactly the same length.
     * @pre Every element must be representable by `dtype`.
     * @post Returns a new matrix; the Python sequence is unchanged.
     * @throw pybind11::value_error for ragged rows.
     */
    std::unique_ptr<pylinearx::MatrixConcept> MatrixFromRows(const pybind11::sequence& rows, const pylinearx::DType dtype) {
        const std::size_t rowCount = rows.size( );
        if (rowCount == 0) {
            return MakeMatrixImpl(dtype, 0, 0);
        }

        const auto firstRow = pybind11::cast<pybind11::sequence>(rows[0]);
        const std::size_t colCount = firstRow.size( );
        auto result = MakeMatrixImpl(dtype, rowCount, colCount);

        for (std::size_t row = 0; row < rowCount; ++row) {
            const auto current = pybind11::cast<pybind11::sequence>(rows[row]);
            if (current.size( ) != colCount) {
                throw pybind11::value_error("Matrix rows must have equal length");
            }
            for (std::size_t col = 0; col < colCount; ++col) {
                result->Set(row, col, ScalarFromPython(current[col], dtype));
            }
        }
        return result;
    }

    /**
     * @brief Builds a tensor from a shape and row-major flat values.
     *
     * @param shape Destination extents, outermost axis first.
     * @param values Row-major flat Python sequence.
     * @param dtype Destination element type.
     * @return Owning tensor implementation.
     *
     * @pre Every extent must be valid and the shape product must fit in `std::size_t`.
     * @pre At most `prod(shape)` values are read; missing values remain zero.
     * @pre Every supplied value must be representable by `dtype`.
     * @post Returns a new tensor; the Python sequence is unchanged.
     */
    std::unique_ptr<pylinearx::TensorConcept> TensorFromValues(const std::vector<std::size_t>& shape,
                                                               const pybind11::sequence& values, const pylinearx::DType dtype) {
        auto result = MakeTensorImpl(dtype, shape);
        const std::size_t count = values.size( );

        std::vector<std::size_t> indices(shape.size( ), 0);
        for (std::size_t flat = 0; flat < count && flat < result->Size( ); ++flat) {
            std::size_t remainder = flat;
            for (std::size_t axis = shape.size( ); axis-- > 0;) {
                indices[axis] = remainder % shape[axis];
                remainder /= shape[axis];
            }
            result->Set(indices, ScalarFromPython(values[flat], dtype));
        }
        return result;
    }
}

/**
 * @brief Registers PyLinearx classes, enums, indexing and arithmetic operators.
 */
PYBIND11_MODULE(linearx, module) {
    module.doc( ) = "Linearx C++20 linear algebra library";

    pybind11::enum_<pylinearx::DType>(module, "DType")
            .value("SSInt08", pylinearx::DType::SSInt08)
            .value("SSInt16", pylinearx::DType::SSInt16)
            .value("SSInt32", pylinearx::DType::SSInt32)
            .value("SSInt64", pylinearx::DType::SSInt64)
            .value("SUInt08", pylinearx::DType::SUInt08)
            .value("SUInt16", pylinearx::DType::SUInt16)
            .value("SUInt32", pylinearx::DType::SUInt32)
            .value("SUInt64", pylinearx::DType::SUInt64)
            .value("SSFloat", pylinearx::DType::SSFloat)
            .value("SDFloat", pylinearx::DType::SDFloat);

    // Dynamic vector: one Python class over all supported element types.
    pybind11::class_<pylinearx::PyVector>(module, "Vector")
            .def(pybind11::init([] (const pybind11::sequence& values, const pylinearx::DType dtype) {
                return pylinearx::PyVector(VectorFromSequence(values, dtype));
            }), pybind11::arg("values"), pybind11::arg("dtype") = pylinearx::DType::SDFloat)
            .def(pybind11::init([] (const std::size_t size, const pylinearx::DType dtype) {
                return pylinearx::PyVector(MakeVectorImpl(dtype, size));
            }), pybind11::arg("size"), pybind11::arg("dtype") = pylinearx::DType::SDFloat)
            .def_property_readonly("dtype", &pylinearx::PyVector::Dtype)
            .def_property_readonly("size", &pylinearx::PyVector::Size)
            .def_property_readonly("shape", [] (const pylinearx::PyVector& vector) {
                return pybind11::make_tuple(vector.Size( ));
            })
            .def("astype", &pylinearx::PyVector::Astype, pybind11::arg("dtype"))
            .def("__len__", &pylinearx::PyVector::Size)
            .def("__getitem__", [] (const pylinearx::PyVector& vector, const pybind11::ssize_t index) {
                return ScalarToPython(vector.Get(NormalizeIndex(index, vector.Size( ))));
            })
            .def("__setitem__", [] (const pylinearx::PyVector& vector, const pybind11::ssize_t index,
                                    const pybind11::object& value) {
                vector.Set(NormalizeIndex(index, vector.Size( )),
                           ScalarFromPython(value, vector.Dtype( )));
            })
            .def("__str__", &pylinearx::PyVector::Format)
            .def("__repr__", &pylinearx::PyVector::Format)
            .def("__add__", [] (const pylinearx::PyVector& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyVector>(right)) {
                    return left.Add(pybind11::cast<const pylinearx::PyVector&>(right));
                }
                return left.AddScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__sub__", [] (const pylinearx::PyVector& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyVector>(right)) {
                    return left.Sub(pybind11::cast<const pylinearx::PyVector&>(right));
                }
                return left.SubScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__mul__", [] (const pylinearx::PyVector& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyVector>(right)) {
                    return left.Mul(pybind11::cast<const pylinearx::PyVector&>(right));
                }
                return left.MulScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__truediv__", [] (const pylinearx::PyVector& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyVector>(right)) {
                    return left.Div(pybind11::cast<const pylinearx::PyVector&>(right));
                }
                return left.DivScalar(ScalarFromPython(right, left.Dtype( )));
            });

    // Dynamic matrix: element-wise * and /, matrix product via @.
    pybind11::class_<pylinearx::PyMatrix>(module, "Matrix")
            .def(pybind11::init([] (const pybind11::sequence& rows, const pylinearx::DType dtype) {
                return pylinearx::PyMatrix(MatrixFromRows(rows, dtype));
            }), pybind11::arg("rows"), pybind11::arg("dtype") = pylinearx::DType::SDFloat)
            .def(pybind11::init([] (const std::size_t rows, const std::size_t cols, const pylinearx::DType dtype) {
                return pylinearx::PyMatrix(MakeMatrixImpl(dtype, rows, cols));
            }), pybind11::arg("rows"), pybind11::arg("cols"), pybind11::arg("dtype") = pylinearx::DType::SDFloat)
            .def_property_readonly("dtype", &pylinearx::PyMatrix::Dtype)
            .def_property_readonly("rows", &pylinearx::PyMatrix::Rows)
            .def_property_readonly("cols", &pylinearx::PyMatrix::Cols)
            .def_property_readonly("shape", [] (const pylinearx::PyMatrix& matrix) {
                return pybind11::make_tuple(matrix.Rows( ), matrix.Cols( ));
            })
            .def("astype", &pylinearx::PyMatrix::Astype, pybind11::arg("dtype"))
            .def("__getitem__", [] (const pylinearx::PyMatrix& matrix, const pybind11::tuple& index) {
                if (index.size( ) != 2) {
                    throw pybind11::index_error("matrix index must be (row, col)");
                }
                const auto row = NormalizeIndex(pybind11::cast<pybind11::ssize_t>(index[0]),
                                                matrix.Rows( ));
                const auto col = NormalizeIndex(pybind11::cast<pybind11::ssize_t>(index[1]),
                                                matrix.Cols( ));
                return ScalarToPython(matrix.Get(row, col));
            })
            .def("__setitem__", [] (const pylinearx::PyMatrix& matrix, const pybind11::tuple& index, const pybind11::object& value) {
                if (index.size( ) != 2) {
                    throw pybind11::index_error("matrix index must be (row, col)");
                }
                const auto row = NormalizeIndex(pybind11::cast<pybind11::ssize_t>(index[0]),
                                                matrix.Rows( ));
                const auto col = NormalizeIndex(pybind11::cast<pybind11::ssize_t>(index[1]),
                                                matrix.Cols( ));
                matrix.Set(row, col, ScalarFromPython(value, matrix.Dtype( )));
            })
            .def("__str__", &pylinearx::PyMatrix::Format)
            .def("__repr__", &pylinearx::PyMatrix::Format)
            .def("__add__", [] (const pylinearx::PyMatrix& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyMatrix>(right)) {
                    return left.Add(pybind11::cast<const pylinearx::PyMatrix&>(right));
                }
                return left.AddScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__sub__", [] (const pylinearx::PyMatrix& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyMatrix>(right)) {
                    return left.Sub(pybind11::cast<const pylinearx::PyMatrix&>(right));
                }
                return left.SubScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__mul__", [] (const pylinearx::PyMatrix& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyMatrix>(right)) {
                    return left.MulElementwise(pybind11::cast<const pylinearx::PyMatrix&>(right));
                }
                return left.MulScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__truediv__", [] (const pylinearx::PyMatrix& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyMatrix>(right)) {
                    return left.DivElementwise(pybind11::cast<const pylinearx::PyMatrix&>(right));
                }
                return left.DivScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__matmul__", [] (const pylinearx::PyMatrix& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyMatrix>(right)) {
                    return pybind11::cast(left.Matmul(pybind11::cast<const pylinearx::PyMatrix&>(right)));
                }
                if (pybind11::isinstance<pylinearx::PyVector>(right)) {
                    return pybind11::cast(left.MatmulVector(pybind11::cast<const pylinearx::PyVector&>(right)));
                }
                throw pybind11::type_error("Matrix @ requires Matrix or Vector");
            });

    // Dynamic-rank tensor with tuple/one-dimensional indexing.
    pybind11::class_<pylinearx::PyTensor>(module, "Tensor")
            .def(pybind11::init([] (const pybind11::sequence& shape, const pybind11::sequence& values, const pylinearx::DType dtype) {
                return pylinearx::PyTensor(TensorFromValues(ShapeFromPython(shape), values, dtype));
            }), pybind11::arg("shape"), pybind11::arg("values"), pybind11::arg("dtype") = pylinearx::DType::SDFloat)
            .def(pybind11::init([] (const pybind11::sequence& shape, const pylinearx::DType dtype) {
                return pylinearx::PyTensor(MakeTensorImpl(dtype, ShapeFromPython(shape)));
            }), pybind11::arg("shape"), pybind11::arg("dtype") = pylinearx::DType::SDFloat)
            .def_property_readonly("dtype", &pylinearx::PyTensor::Dtype)
            .def_property_readonly("rank", &pylinearx::PyTensor::Rank)
            .def_property_readonly("size", &pylinearx::PyTensor::Size)
            .def_property_readonly("shape", [] (const pylinearx::PyTensor& tensor) {
                return ShapeTuple(tensor.Shape( ));
            })
            .def("astype", &pylinearx::PyTensor::Astype, pybind11::arg("dtype"))
            .def("__len__", &pylinearx::PyTensor::Size)
            .def("__getitem__", [] (const pylinearx::PyTensor& tensor, const pybind11::object& index) {
                return ScalarToPython(tensor.Get(IndicesFromPython(index, tensor.Rank( ))));
            })
            .def("__setitem__", [] (const pylinearx::PyTensor& tensor, const pybind11::object& index, const pybind11::object& value) {
                tensor.Set(IndicesFromPython(index, tensor.Rank( )),
                           ScalarFromPython(value, tensor.Dtype( )));
            })
            .def("__str__", &pylinearx::PyTensor::Format)
            .def("__repr__", &pylinearx::PyTensor::Format)
            .def("__add__", [] (const pylinearx::PyTensor& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyTensor>(right)) {
                    return left.Add(pybind11::cast<const pylinearx::PyTensor&>(right));
                }
                return left.AddScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__sub__", [] (const pylinearx::PyTensor& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyTensor>(right)) {
                    return left.Sub(pybind11::cast<const pylinearx::PyTensor&>(right));
                }
                return left.SubScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__mul__", [] (const pylinearx::PyTensor& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyTensor>(right)) {
                    return left.Mul(pybind11::cast<const pylinearx::PyTensor&>(right));
                }
                return left.MulScalar(ScalarFromPython(right, left.Dtype( )));
            })
            .def("__truediv__", [] (const pylinearx::PyTensor& left, const pybind11::object& right) {
                if (pybind11::isinstance<pylinearx::PyTensor>(right)) {
                    return left.Div(pybind11::cast<const pylinearx::PyTensor&>(right));
                }
                return left.DivScalar(ScalarFromPython(right, left.Dtype( )));
            });
}