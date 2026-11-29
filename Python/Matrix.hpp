/***********************************************************************************
 * @file Matrix.hpp
 * @brief Type-erased Python Matrix binding layer for dynamic Linearx matrices.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>

#include "Types.hpp"
#include "Vector.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace linearx::python {
    /**
     * @brief Type-erased, dynamically sized matrix interface.
     *
     * The interface separates element type, shape and layout details from the single Python
     * `linearx.Matrix` class. Matrix product and element-wise product are intentionally distinct.
     */
    class MatrixConcept {
    public:
        /**
         * @brief Destroys the type-erased matrix interface.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        virtual ~MatrixConcept( ) = default;

        /**
         * @brief Returns the runtime scalar tag.
         *
         * @return Runtime scalar tag.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual DType Dtype( ) const noexcept = 0;

        /**
         * @brief Returns the number of logical rows.
         *
         * @return Row count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Rows( ) const noexcept = 0;

        /**
         * @brief Returns the number of logical columns.
         *
         * @return Column count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Cols( ) const noexcept = 0;

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param row Zero-based logical row index.
         * @param col Zero-based logical column index.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual Scalar Get(std::size_t row, std::size_t col) const = 0;

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param row Zero-based logical row index.
         * @param col Zero-based logical column index.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        virtual void Set(std::size_t row, std::size_t col, Scalar value) = 0;

        /**
         * @brief Formats the container as human-readable text.
         *
         * @return Formatted text.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::string Format( ) const = 0;

        /**
         * @brief Creates an independent deep copy.
         *
         * @return New owning implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post Returns a new independently owned copy.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Clone( ) const = 0;

        /**
         * @brief Creates a new handle with a converted element type.
         *
         * @param dtype Requested runtime scalar tag.
         *
         * @return New converted owning implementation.
         *
         * @pre The requested dtype must be one of the supported SS/SU/SSFloat/SDFloat tags.
         * @post Returns a new handle with new storage; the source is unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Astype(DType dtype) const = 0;

        /**
         * @brief Computes the element-wise sum of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Add(const MatrixConcept& other) const = 0;

        /**
         * @brief Computes the element-wise difference of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Sub(const MatrixConcept& other) const = 0;

        /**
         * @brief Computes the element-wise matrix product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and exactly matching rows and columns.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> MulElementwise(const MatrixConcept& other) const = 0;

        /**
         * @brief Computes the element-wise matrix quotient.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and exactly matching rows and columns; divisors must not be zero.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> DivElementwise(const MatrixConcept& other) const = 0;

        /**
         * @brief Computes the matrix product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and the left column count must equal the right row count.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Matmul(const MatrixConcept& other) const = 0;

        /**
         * @brief Computes the matrix-vector product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New vector implementation.
         *
         * @pre The matrix and vector must have the same dtype and matrix columns must equal vector size.
         * @post Returns a new independent vector.
         */
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> MatmulVector(const VectorConcept& other) const = 0;

        /**
         * @brief Adds one scalar to every element.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> AddScalar(Scalar value) const = 0;

        /**
         * @brief Subtracts one scalar from every element.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> SubScalar(Scalar value) const = 0;

        /**
         * @brief Multiplies every element by one scalar.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> MulScalar(Scalar value) const = 0;

        /**
         * @brief Divides every element by one scalar.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> DivScalar(Scalar value) const = 0;
    };

    /**
     * @brief Concrete matrix model backed by `linearx::Matrix<T, 0, 0>`.
     *
     * @tparam T One of the supported scalar types.
     */
    template <typename T>
    class MatrixModel final: public MatrixConcept {
    public:
        /**
         * @brief Constructs a matrix model from concrete matrix storage.
         *
         * @param storage Concrete dynamic container to take ownership of.
         *
         * @pre storage is a valid dynamic matrix.
         * @post The model owns the moved-in storage.
         */
        explicit MatrixModel(Matrix<T, 0, 0> storage)
            : m_Storage(std::move(storage)) {}

        /**
         * @brief Returns the runtime scalar tag.
         *
         * @return Runtime scalar tag.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual DType Dtype( ) const noexcept override {
            return DTypeOf<T>( );
        }

        /**
         * @brief Returns the number of logical rows.
         *
         * @return Row count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Rows( ) const noexcept override {
            return m_Storage.Rows( );
        }

        /**
         * @brief Returns the number of logical columns.
         *
         * @return Column count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Cols( ) const noexcept override {
            return m_Storage.Cols( );
        }

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param row Zero-based logical row index.
         * @param col Zero-based logical column index.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual Scalar Get(const std::size_t row, const std::size_t col) const override {
            if (row >= m_Storage.Rows( ) || col >= m_Storage.Cols( )) {
                throw std::out_of_range("Matrix index out of range");
            }
            return Scalar{std::in_place_type<T>, m_Storage(row, col)};
        }

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param row Zero-based logical row index.
         * @param col Zero-based logical column index.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        virtual void Set(const std::size_t row, const std::size_t col, const Scalar value) override {
            if (row >= m_Storage.Rows( ) || col >= m_Storage.Cols( )) {
                throw std::out_of_range("Matrix index out of range");
            }
            m_Storage(row, col) = ScalarCast<T>(value);
        }

        /**
         * @brief Formats the container as human-readable text.
         *
         * @return Formatted text.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::string Format( ) const override {
            return linearx::Format(m_Storage);
        }

        /**
         * @brief Creates an independent deep copy.
         *
         * @return New owning implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post Returns a new independently owned copy.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Clone( ) const override {
            return std::make_unique<MatrixModel>(m_Storage);
        }

        /**
         * @brief Creates a new handle with a converted element type.
         *
         * @param dtype Requested runtime scalar tag.
         *
         * @return New converted owning implementation.
         *
         * @pre The requested dtype must be one of the supported SS/SU/SSFloat/SDFloat tags.
         * @post Returns a new handle with new storage; the source is unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Astype(const DType dtype) const override {
            switch (dtype) {
            case DType::SSInt08: return ConvertTo<SSInt08>( );
            case DType::SSInt16: return ConvertTo<SSInt16>( );
            case DType::SSInt32: return ConvertTo<SSInt32>( );
            case DType::SSInt64: return ConvertTo<SSInt64>( );
            case DType::SUInt08: return ConvertTo<SUInt08>( );
            case DType::SUInt16: return ConvertTo<SUInt16>( );
            case DType::SUInt32: return ConvertTo<SUInt32>( );
            case DType::SUInt64: return ConvertTo<SUInt64>( );
            case DType::SSFloat: return ConvertTo<SSFloat>( );
            case DType::SDFloat: return ConvertTo<SDFloat>( );
            }
            throw std::invalid_argument("Unsupported dtype");
        }

        /**
         * @brief Computes the element-wise sum of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Add(const MatrixConcept& other) const override {
            const auto& typed = Require(other);
            RequireSameShape(typed);
            return Make(m_Storage + typed.m_Storage);
        }

        /**
         * @brief Computes the element-wise difference of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Sub(const MatrixConcept& other) const override {
            const auto& typed = Require(other);
            RequireSameShape(typed);
            return Make(m_Storage - typed.m_Storage);
        }

        /**
         * @brief Computes the element-wise matrix product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and exactly matching rows and columns.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> MulElementwise(const MatrixConcept& other) const override {
            const auto& typed = Require(other);
            RequireSameShape(typed);
            Matrix<T, 0, 0> result(m_Storage.Rows( ), m_Storage.Cols( ));
            for (std::size_t row = 0; row < m_Storage.Rows( ); ++row) {
                for (std::size_t col = 0; col < m_Storage.Cols( ); ++col) {
                    result(row, col) = m_Storage(row, col) * typed.m_Storage(row, col);
                }
            }
            return std::make_unique<MatrixModel>(std::move(result));
        }

        /**
         * @brief Computes the element-wise matrix quotient.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and exactly matching rows and columns; divisors must not be zero.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> DivElementwise(const MatrixConcept& other) const override {
            const auto& typed = Require(other);
            RequireSameShape(typed);
            Matrix<T, 0, 0> result(m_Storage.Rows( ), m_Storage.Cols( ));
            for (std::size_t row = 0; row < m_Storage.Rows( ); ++row) {
                for (std::size_t col = 0; col < m_Storage.Cols( ); ++col) {
                    result(row, col) = m_Storage(row, col) / typed.m_Storage(row, col);
                }
            }
            return std::make_unique<MatrixModel>(std::move(result));
        }

        /**
         * @brief Computes the matrix product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and the left column count must equal the right row count.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> Matmul(const MatrixConcept& other) const override {
            const auto& typed = Require(other);
            if (m_Storage.Cols( ) != typed.m_Storage.Rows( )) {
                throw std::invalid_argument("Matrix dimensions do not match for multiplication");
            }
            return Make(m_Storage * typed.m_Storage);
        }

        /**
         * @brief Computes the matrix-vector product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New vector implementation.
         *
         * @pre The matrix and vector must have the same dtype and matrix columns must equal vector size.
         * @post Returns a new independent vector.
         */
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> MatmulVector(const VectorConcept& other) const override {
            const auto* typed = dynamic_cast<const VectorModel<T>*>(&other);
            if (typed == nullptr) {
                throw std::invalid_argument("Matrix and vector dtypes must match");
            }
            if (m_Storage.Cols( ) != typed->Size( )) {
                throw std::invalid_argument("Matrix/vector dimensions do not match");
            }
            return std::make_unique<VectorModel<T>>(m_Storage * typed->Storage( ));
        }

        /**
         * @brief Adds one scalar to every element.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> AddScalar(const Scalar value) const override {
            return Make(m_Storage + ScalarCast<T>(value));
        }

        /**
         * @brief Subtracts one scalar from every element.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> SubScalar(const Scalar value) const override {
            return Make(m_Storage - ScalarCast<T>(value));
        }

        /**
         * @brief Multiplies every element by one scalar.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> MulScalar(const Scalar value) const override {
            return Make(m_Storage * ScalarCast<T>(value));
        }

        /**
         * @brief Divides every element by one scalar.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::unique_ptr<MatrixConcept> DivScalar(const Scalar value) const override {
            return Make(m_Storage / ScalarCast<T>(value));
        }

    private:
        template <typename U>
        /**
         * @brief Creates a model with every element converted to another scalar type.
         *
         * @tparam U Destination scalar type.
         *
         * @return New model containing converted values.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::unique_ptr<MatrixConcept> ConvertTo( ) const {
            Matrix<U, 0, 0> result(m_Storage.Rows( ), m_Storage.Cols( ));
            for (std::size_t row = 0; row < m_Storage.Rows( ); ++row) {
                for (std::size_t col = 0; col < m_Storage.Cols( ); ++col) {
                    result(row, col) = static_cast<U>(m_Storage(row, col));
                }
            }
            return std::make_unique<MatrixModel<U>>(std::move(result));
        }

        /**
         * @brief Wraps concrete typed storage in a model handle.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New owning model.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] static std::unique_ptr<MatrixConcept> Make(Matrix<T, 0, 0> value) {
            return std::make_unique<MatrixModel>(std::move(value));
        }

        /**
         * @brief Validates that two concrete models have equal shape.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return Result of the operation.
         *
         * @pre The two concrete models must have equal rows and columns.
         * @post The source object is left unchanged.
         */
        void RequireSameShape(const MatrixModel& other) const {
            if (m_Storage.Rows( ) != other.m_Storage.Rows( ) ||
                m_Storage.Cols( ) != other.m_Storage.Cols( )) {
                throw std::invalid_argument("Matrix shapes must match");
            }
        }

        /**
         * @brief Validates dtype compatibility and returns the concrete operand.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return Const reference to the validated concrete model.
         *
         * @pre The operand must be a concrete model with the same dtype.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] const MatrixModel& Require(const MatrixConcept& other) const {
            const auto* typed = dynamic_cast<const MatrixModel*>(&other);
            if (typed == nullptr || typed->Dtype( ) != Dtype( )) {
                throw std::invalid_argument("Matrix operands must have the same dtype");
            }
            return *typed;
        }

        Matrix<T, 0, 0> m_Storage;
    };

    /**
     * @brief Allocates a zero-initialized dynamic matrix model.
     *
     * @tparam T Concrete scalar type.
     * @param rows Requested number of matrix rows.
     * @param cols Requested number of matrix columns.
     * @return Owning matrix implementation.
     *
     * @pre `rows` and `cols` may be zero; allocation failure propagates as an exception.
     * @post Returns a zero-initialized matrix with runtime dtype matching `T`.
     */
    template <typename T>
    [[nodiscard]] std::unique_ptr<MatrixConcept> MakeMatrix(const std::size_t rows, const std::size_t cols) {
        return std::make_unique<MatrixModel<T>>(linearx::Matrix<T, 0, 0>(rows, cols));
    }

    /**
     * @brief Python-facing owning handle for a dynamic matrix.
     *
     * `Matmul()` implements `@`; `MulElementwise()` and `DivElementwise()` implement `*` and `/`.
     */
    class PyMatrix {
    public:
        /**
         * @brief Constructs or clones a Python-facing matrix handle.
         *
         * @param impl Owning type-erased implementation; must not be null.
         *
         * @pre impl must not be null.
         * @post The source object is left unchanged.
         */
        explicit PyMatrix(std::unique_ptr<MatrixConcept> impl)
            : m_Impl(std::move(impl)) {
            if (m_Impl == nullptr) {
                throw std::invalid_argument("Matrix implementation must not be null");
            }
        }

        /**
         * @brief Copy-constructs an independent matrix handle.
         *
         * @param other Source handle to clone.
         *
         * @pre `other` owns a valid implementation.
         * @post `*this` owns a deep copy; `other` is unchanged.
         */
        PyMatrix(const PyMatrix& other)
            : m_Impl(other.m_Impl->Clone( )) {}

        /**
         * @brief Move-constructs a matrix handle by transferring ownership.
         *
         * @param other Source handle whose implementation is transferred.
         *
         * @pre `other` owns a valid implementation (or is empty after a prior move).
         * @post `*this` owns the previous implementation; `other` becomes valid but unspecified.
         */
        PyMatrix(PyMatrix&& other) noexcept = default;

        /**
         * @brief Copy-assigns an independent matrix implementation.
         *
         * @param other Source handle to clone.
         *
         * @pre `other` owns a valid implementation.
         * @post `*this` owns a deep copy; `other` is unchanged.
         * @return Reference to `*this`.
         */
        PyMatrix& operator=(const PyMatrix& other) {
            if (this != &other) {
                m_Impl = other.m_Impl->Clone( );
            }
            return *this;
        }

        /**
         * @brief Move-assigns a matrix implementation.
         *
         * @param other Source handle whose implementation is transferred.
         *
         * @pre `other` owns a valid implementation (or is empty after a prior move).
         * @post `*this` owns the previous implementation; `other` becomes valid but unspecified.
         * @return Reference to `*this`.
         */
        PyMatrix& operator=(PyMatrix&& other) noexcept = default;

        /**
         * @brief Returns the runtime scalar tag.
         *
         * @return Runtime scalar tag.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] DType Dtype( ) const noexcept {
            return m_Impl->Dtype( );
        }

        /**
         * @brief Returns the number of logical rows.
         *
         * @return Row count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::size_t Rows( ) const noexcept {
            return m_Impl->Rows( );
        }

        /**
         * @brief Returns the number of logical columns.
         *
         * @return Column count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::size_t Cols( ) const noexcept {
            return m_Impl->Cols( );
        }

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param row Zero-based logical row index.
         * @param col Zero-based logical column index.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] Scalar Get(const std::size_t row, const std::size_t col) const {
            return m_Impl->Get(row, col);
        }

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param row Zero-based logical row index.
         * @param col Zero-based logical column index.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        void Set(const std::size_t row, const std::size_t col, const Scalar value) const {
            m_Impl->Set(row, col, value);
        }

        /**
         * @brief Formats the container as human-readable text.
         *
         * @return Formatted text.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::string Format( ) const {
            return m_Impl->Format( );
        }

        /**
         * @brief Creates a new handle with a converted element type.
         *
         * @param dtype Requested runtime scalar tag.
         *
         * @return New converted owning implementation.
         *
         * @pre The requested dtype must be one of the supported SS/SU/SSFloat/SDFloat tags.
         * @post Returns a new handle with new storage; the source is unchanged.
         */
        [[nodiscard]] PyMatrix Astype(const DType dtype) const {
            return PyMatrix(m_Impl->Astype(dtype));
        }

        /**
         * @brief Computes the element-wise sum of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] PyMatrix Add(const PyMatrix& other) const {
            return PyMatrix(m_Impl->Add(*other.m_Impl));
        }

        /**
         * @brief Computes the element-wise difference of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] PyMatrix Sub(const PyMatrix& other) const {
            return PyMatrix(m_Impl->Sub(*other.m_Impl));
        }

        /**
         * @brief Computes the element-wise matrix product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and exactly matching rows and columns.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] PyMatrix MulElementwise(const PyMatrix& other) const {
            return PyMatrix(m_Impl->MulElementwise(*other.m_Impl));
        }

        /**
         * @brief Computes the element-wise matrix quotient.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and exactly matching rows and columns; divisors must not be zero.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] PyMatrix DivElementwise(const PyMatrix& other) const {
            return PyMatrix(m_Impl->DivElementwise(*other.m_Impl));
        }

        /**
         * @brief Computes the matrix product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New matrix implementation.
         *
         * @pre Both matrices must have the same dtype and the left column count must equal the right row count.
         * @post Returns a new independent matrix.
         */
        [[nodiscard]] PyMatrix Matmul(const PyMatrix& other) const {
            return PyMatrix(m_Impl->Matmul(*other.m_Impl));
        }

        /**
         * @brief Computes the matrix-vector product.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New vector implementation.
         *
         * @pre The matrix and vector must have the same dtype and matrix columns must equal vector size.
         * @post Returns a new independent vector.
         */
        [[nodiscard]] PyVector MatmulVector(const PyVector& other) const;

        /**
         * @brief Adds one scalar to every element.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] PyMatrix AddScalar(const Scalar value) const {
            return PyMatrix(m_Impl->AddScalar(value));
        }

        /**
         * @brief Subtracts one scalar from every element.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] PyMatrix SubScalar(const Scalar value) const {
            return PyMatrix(m_Impl->SubScalar(value));
        }

        /**
         * @brief Multiplies every element by one scalar.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] PyMatrix MulScalar(const Scalar value) const {
            return PyMatrix(m_Impl->MulScalar(value));
        }

        /**
         * @brief Divides every element by one scalar.
         *
         * @param value Value converted to the destination element type.
         *
         * @return New result implementation.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] PyMatrix DivScalar(const Scalar value) const {
            return PyMatrix(m_Impl->DivScalar(value));
        }

    private:
        std::unique_ptr<MatrixConcept> m_Impl;
    };

    /**
     * @brief Computes the matrix-vector product.
     *
     * @param other Right-hand or source operand with matching dtype.
     *
     * @return New vector implementation.
     *
     * @pre The matrix and vector must have the same dtype and matrix columns must equal vector size.
     * @post Returns a new independent vector.
     */
    inline PyVector PyMatrix::MatmulVector(const PyVector& other) const {
        return PyVector(m_Impl->MatmulVector(other.Impl( )));
    }
}