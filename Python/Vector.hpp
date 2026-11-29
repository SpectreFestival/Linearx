/***********************************************************************************
 * @file Vector.hpp
 * @brief Type-erased Python Vector binding layer for dynamic Linearx vectors.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>

#include "Types.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace linearx::python {
    /**
     * @brief Type-erased, dynamically sized vector interface.
     *
     * The Python-facing PyVector owns one concrete VectorModel through this interface. Keeping
     * this layer virtual lets Python expose one `linearx.Vector` class while the element type
     * remains a run-time choice.
     */
    class VectorConcept {
    public:
        /**
         * @brief Destroys the type-erased vector interface.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        virtual ~VectorConcept( ) = default;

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
         * @brief Returns the number of stored elements.
         *
         * @return Element count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Size( ) const noexcept = 0;

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param index Zero-based element index.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual Scalar Get(std::size_t index) const = 0;

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param index Zero-based element index.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        virtual void Set(std::size_t index, Scalar value) = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Clone( ) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Astype(DType dtype) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Add(const VectorConcept& other) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Sub(const VectorConcept& other) const = 0;

        /**
         * @brief Computes the element-wise product of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Mul(const VectorConcept& other) const = 0;

        /**
         * @brief Computes the element-wise quotient of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes; divisors must not be zero.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Div(const VectorConcept& other) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> AddScalar(Scalar value) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> SubScalar(Scalar value) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> MulScalar(Scalar value) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> DivScalar(Scalar value) const = 0;
    };

    /**
     * @brief Concrete vector model backed by `linearx::Vector<T, 0>`.
     *
     * @tparam T One of the supported scalar types.
     */
    template <typename T>
    class VectorModel final: public VectorConcept {
    public:
        /**
         * @brief Constructs a vector model from concrete vector storage.
         *
         * @param storage Concrete dynamic container to take ownership of.
         *
         * @pre storage is a valid dynamic vector.
         * @post The model owns the moved-in storage.
         */
        explicit VectorModel(Vector<T, 0> storage)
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
         * @brief Returns the number of stored elements.
         *
         * @return Element count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Size( ) const noexcept override {
            return m_Storage.Size( );
        }

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param index Zero-based element index.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual Scalar Get(const std::size_t index) const override {
            if (index >= m_Storage.Size( )) {
                throw std::out_of_range("Vector index out of range");
            }
            return Scalar{std::in_place_type<T>, m_Storage[index]};
        }

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param index Zero-based element index.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        virtual void Set(const std::size_t index, const Scalar value) override {
            if (index >= m_Storage.Size( )) {
                throw std::out_of_range("Vector index out of range");
            }
            m_Storage[index] = ScalarCast<T>(value);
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Clone( ) const override {
            return std::make_unique<VectorModel>(m_Storage);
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Astype(const DType dtype) const override {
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Add(const VectorConcept& other) const override {
            const auto& typed = Require(other);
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Sub(const VectorConcept& other) const override {
            const auto& typed = Require(other);
            return Make(m_Storage - typed.m_Storage);
        }

        /**
         * @brief Computes the element-wise product of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Mul(const VectorConcept& other) const override {
            const auto& typed = Require(other);
            return Make(m_Storage * typed.m_Storage);
        }

        /**
         * @brief Computes the element-wise quotient of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes; divisors must not be zero.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> Div(const VectorConcept& other) const override {
            const auto& typed = Require(other);
            return Make(m_Storage / typed.m_Storage);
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> AddScalar(const Scalar value) const override {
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> SubScalar(const Scalar value) const override {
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> MulScalar(const Scalar value) const override {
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
        [[nodiscard]] virtual std::unique_ptr<VectorConcept> DivScalar(const Scalar value) const override {
            return Make(m_Storage / ScalarCast<T>(value));
        }

        /**
         * @brief Returns the concrete underlying container.
         *
         * @return Const reference to the concrete container.
         *
         * @pre The owning model is alive and not moved from.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] const Vector<T, 0>& Storage( ) const noexcept {
            return m_Storage;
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
        [[nodiscard]] std::unique_ptr<VectorConcept> ConvertTo( ) const {
            Vector<U, 0> result(m_Storage.Size( ));
            for (std::size_t index = 0; index < m_Storage.Size( ); ++index) {
                result[index] = static_cast<U>(m_Storage[index]);
            }
            return std::make_unique<VectorModel<U>>(std::move(result));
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
        [[nodiscard]] static std::unique_ptr<VectorConcept> Make(Vector<T, 0> value) {
            return std::make_unique<VectorModel>(std::move(value));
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
        [[nodiscard]] const VectorModel& Require(const VectorConcept& other) const {
            const auto* typed = dynamic_cast<const VectorModel*>(&other);
            if (typed == nullptr || typed->Dtype( ) != Dtype( )) {
                throw std::invalid_argument("Vector operands must have the same dtype");
            }
            return *typed;
        }

        Vector<T, 0> m_Storage;
    };

    /**
     * @brief Allocates a zero-initialized dynamic vector model.
     *
     * @tparam T Concrete scalar type.
     * @param size Requested number of vector elements.
     * @return Owning vector implementation.
     *
     * @pre `size` may be zero; allocation failure propagates as an exception.
     * @post Returns a zero-initialized vector with runtime dtype matching `T`.
     */
    template <typename T>
    [[nodiscard]] std::unique_ptr<VectorConcept> MakeVector(const std::size_t size) {
        return std::make_unique<VectorModel<T>>(linearx::Vector<T, 0>(size));
    }

    /**
     * @brief Python-facing owning handle for a dynamic vector.
     *
     * Copying clones the underlying vector; moving transfers ownership. Type conversions such as
     * Astype() create a new model rather than reinterpreting storage.
     */
    class PyVector {
    public:
        /**
         * @brief Constructs or clones a Python-facing vector handle.
         *
         * @param impl Owning type-erased implementation; must not be null.
         *
         * @pre impl must not be null.
         * @post The source object is left unchanged.
         */
        explicit PyVector(std::unique_ptr<VectorConcept> impl)
            : m_Impl(std::move(impl)) {
            if (m_Impl == nullptr) {
                throw std::invalid_argument("Vector implementation must not be null");
            }
        }

        /**
         * @brief Copy-constructs an independent vector handle.
         *
         * @param other Source handle to clone.
         *
         * @pre `other` owns a valid implementation.
         * @post `*this` owns a deep copy; `other` is unchanged.
         */
        PyVector(const PyVector& other)
            : m_Impl(other.m_Impl->Clone( )) {}

        /**
         * @brief Move-constructs a vector handle by transferring ownership.
         *
         * @param other Source handle whose implementation is transferred.
         *
         * @pre `other` owns a valid implementation (or is empty after a prior move).
         * @post `*this` owns the previous implementation; `other` becomes valid but unspecified.
         */
        PyVector(PyVector&& other) noexcept = default;

        /**
         * @brief Copy-assigns an independent vector implementation.
         *
         * @param other Source handle to clone.
         *
         * @pre `other` owns a valid implementation.
         * @post `*this` owns a deep copy; `other` is unchanged.
         * @return Reference to `*this`.
         */
        PyVector& operator=(const PyVector& other) {
            if (this != &other) {
                m_Impl = other.m_Impl->Clone( );
            }
            return *this;
        }

        /**
         * @brief Move-assigns a vector implementation.
         *
         * @param other Source handle whose implementation is transferred.
         *
         * @pre `other` owns a valid implementation (or is empty after a prior move).
         * @post `*this` owns the previous implementation; `other` becomes valid but unspecified.
         * @return Reference to `*this`.
         */
        PyVector& operator=(PyVector&& other) noexcept = default;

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
         * @brief Returns the number of stored elements.
         *
         * @return Element count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::size_t Size( ) const noexcept {
            return m_Impl->Size( );
        }

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param index Zero-based element index.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] Scalar Get(const std::size_t index) const {
            return m_Impl->Get(index);
        }

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param index Zero-based element index.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        void Set(const std::size_t index, const Scalar value) const {
            m_Impl->Set(index, value);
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
        [[nodiscard]] PyVector Astype(const DType dtype) const {
            return PyVector(m_Impl->Astype(dtype));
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
        [[nodiscard]] PyVector Add(const PyVector& other) const {
            return PyVector(m_Impl->Add(*other.m_Impl));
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
        [[nodiscard]] PyVector Sub(const PyVector& other) const {
            return PyVector(m_Impl->Sub(*other.m_Impl));
        }

        /**
         * @brief Computes the element-wise product of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] PyVector Mul(const PyVector& other) const {
            return PyVector(m_Impl->Mul(*other.m_Impl));
        }

        /**
         * @brief Computes the element-wise quotient of two equal-shaped operands.
         *
         * @param other Right-hand or source operand with matching dtype.
         *
         * @return New result implementation.
         *
         * @pre Both operands must have the same dtype and compatible shapes; divisors must not be zero.
         * @post Returns a new independent result; neither operand is modified.
         */
        [[nodiscard]] PyVector Div(const PyVector& other) const {
            return PyVector(m_Impl->Div(*other.m_Impl));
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
        [[nodiscard]] PyVector AddScalar(const Scalar value) const {
            return PyVector(m_Impl->AddScalar(value));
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
        [[nodiscard]] PyVector SubScalar(const Scalar value) const {
            return PyVector(m_Impl->SubScalar(value));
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
        [[nodiscard]] PyVector MulScalar(const Scalar value) const {
            return PyVector(m_Impl->MulScalar(value));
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
        [[nodiscard]] PyVector DivScalar(const Scalar value) const {
            return PyVector(m_Impl->DivScalar(value));
        }

        /**
         * @brief Returns the type-erased implementation interface.
         *
         * @return Const reference to the type-erased interface.
         *
         * @pre The owning handle contains a non-null implementation.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] const VectorConcept& Impl( ) const noexcept {
            return *m_Impl;
        }

    private:
        std::unique_ptr<VectorConcept> m_Impl;
    };
}