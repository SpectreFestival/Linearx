/***********************************************************************************
 * @file Tensor.hpp
 * @brief Type-erased Python Tensor binding layer for dynamic Linearx tensors.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/
#pragma once

#include <Linearx/Core.hpp>

#include "Types.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace linearx::python {
    /**
     * @brief Type-erased, dynamically ranked tensor interface.
     *
     * Shape and rank are runtime values; Python indexing is converted into a vector of indices
     * before reaching the concrete TensorModel.
     */
    class TensorConcept {
    public:
        /**
         * @brief Destroys the type-erased tensor interface.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        virtual ~TensorConcept( ) = default;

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
         * @brief Returns the runtime tensor rank.
         *
         * @return Tensor rank.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Rank( ) const noexcept = 0;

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
         * @brief Returns the runtime tensor shape, outermost axis first.
         *
         * @return Shape vector.
         *
         * @pre The tensor has a valid runtime shape.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::vector<std::size_t> Shape( ) const = 0;

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param indices One index per tensor axis, outermost axis first.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual Scalar Get(const std::vector<std::size_t>& indices) const = 0;

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param indices One index per tensor axis, outermost axis first.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        virtual void Set(const std::vector<std::size_t>& indices, Scalar value) = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Clone( ) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Astype(DType dtype) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Add(
            const TensorConcept& other) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Sub(
            const TensorConcept& other) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Mul(
            const TensorConcept& other) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Div(
            const TensorConcept& other) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> AddScalar(Scalar value) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> SubScalar(Scalar value) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> MulScalar(Scalar value) const = 0;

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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> DivScalar(Scalar value) const = 0;
    };

    /**
     * @brief Concrete tensor model backed by `linearx::Tensor<T, 0>`.
     *
     * @tparam T One of the supported scalar types.
     */
    template <typename T>
    class TensorModel final: public TensorConcept {
    public:
        /**
         * @brief Constructs a tensor model from concrete tensor storage.
         *
         * @param storage Concrete dynamic container to take ownership of.
         *
         * @pre storage is a valid dynamic tensor.
         * @post The model owns the moved-in storage.
         */
        explicit TensorModel(Tensor<T, 0> storage)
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
         * @brief Returns the runtime tensor rank.
         *
         * @return Tensor rank.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::size_t Rank( ) const noexcept override {
            return m_Storage.Rank( );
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
         * @brief Returns the runtime tensor shape, outermost axis first.
         *
         * @return Shape vector.
         *
         * @pre The tensor has a valid runtime shape.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual std::vector<std::size_t> Shape( ) const override {
            return m_Storage.Shape( );
        }

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param indices One index per tensor axis, outermost axis first.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] virtual Scalar Get(const std::vector<std::size_t>& indices) const override {
            return Scalar{std::in_place_type<T>, m_Storage(std::span{indices})};
        }

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param indices One index per tensor axis, outermost axis first.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        virtual void Set(const std::vector<std::size_t>& indices, const Scalar value) override {
            m_Storage(std::span{indices}) = ScalarCast<T>(value);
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Clone( ) const override {
            return std::make_unique<TensorModel>(m_Storage);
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Astype(const DType dtype) const override {
            switch (dtype) {
            case DType::SSInt08: return ConvertTo<std::int8_t>( );
            case DType::SSInt16: return ConvertTo<std::int16_t>( );
            case DType::SSInt32: return ConvertTo<std::int32_t>( );
            case DType::SSInt64: return ConvertTo<std::int64_t>( );
            case DType::SUInt08: return ConvertTo<std::uint8_t>( );
            case DType::SUInt16: return ConvertTo<std::uint16_t>( );
            case DType::SUInt32: return ConvertTo<std::uint32_t>( );
            case DType::SUInt64: return ConvertTo<std::uint64_t>( );
            case DType::SSFloat: return ConvertTo<float>( );
            case DType::SDFloat: return ConvertTo<double>( );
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Add(const TensorConcept& other) const override {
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Sub(const TensorConcept& other) const override {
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Mul(const TensorConcept& other) const override {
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> Div(const TensorConcept& other) const override {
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> AddScalar(const Scalar value) const override {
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> SubScalar(const Scalar value) const override {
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> MulScalar(const Scalar value) const override {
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
        [[nodiscard]] virtual std::unique_ptr<TensorConcept> DivScalar(const Scalar value) const override {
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
        [[nodiscard]] std::unique_ptr<TensorConcept> ConvertTo( ) const {
            Tensor<U, 0> result(std::span<const std::size_t>{m_Storage.Shape( )});
            for (std::size_t index = 0; index < m_Storage.Size( ); ++index) {
                result.Data( )[index] = static_cast<U>(m_Storage.Data( )[index]);
            }
            return std::make_unique<TensorModel<U>>(std::move(result));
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
        [[nodiscard]] static std::unique_ptr<TensorConcept> Make(Tensor<T, 0> value) {
            return std::make_unique<TensorModel>(std::move(value));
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
        [[nodiscard]] const TensorModel& Require(const TensorConcept& other) const {
            const auto* typed = dynamic_cast<const TensorModel*>(&other);
            if (typed == nullptr || typed->Dtype( ) != Dtype( )) {
                throw std::invalid_argument("Tensor operands must have the same dtype");
            }
            if (typed->Shape( ) != m_Storage.Shape( )) {
                throw std::invalid_argument("Tensor shapes must match");
            }
            return *typed;
        }

        Tensor<T, 0> m_Storage;
    };

    /**
     * @brief Allocates a zero-initialized dynamic tensor model.
     *
     * @tparam T Concrete scalar type.
     * @param shape Requested tensor extents, outermost axis first.
     * @return Owning tensor implementation.
     *
     * @pre Every extent must be non-negative and the element product must fit in `std::size_t`.
     * @post Returns a zero-initialized tensor with runtime dtype matching `T`.
     */
    template <typename T>
    [[nodiscard]] std::unique_ptr<TensorConcept> MakeTensor(
        const std::vector<std::size_t>& shape) {
        return std::make_unique<TensorModel<T>>(Tensor<T, 0>(std::span{shape}));
    }

    /**
     * @brief Python-facing owning handle for a dynamic tensor.
     *
     * Element access uses a vector of indices; shape conversion and mutation are handled by the
     * concrete TensorModel.
     */
    class PyTensor {
    public:
        /**
         * @brief Constructs or clones a Python-facing tensor handle.
         *
         * @param impl Owning type-erased implementation; must not be null.
         *
         * @pre impl must not be null.
         * @post The source object is left unchanged.
         */
        explicit PyTensor(std::unique_ptr<TensorConcept> impl)
            : m_Impl(std::move(impl)) {
            if (m_Impl == nullptr) {
                throw std::invalid_argument("Tensor implementation must not be null");
            }
        }

        /**
         * @brief Copy-constructs an independent tensor handle.
         *
         * @param other Source handle to clone.
         *
         * @pre `other` owns a valid implementation.
         * @post `*this` owns a deep copy; `other` is unchanged.
         */
        PyTensor(const PyTensor& other)
            : m_Impl(other.m_Impl->Clone( )) {}

        /**
         * @brief Move-constructs a tensor handle by transferring ownership.
         *
         * @param other Source handle whose implementation is transferred.
         *
         * @pre `other` owns a valid implementation (or is empty after a prior move).
         * @post `*this` owns the previous implementation; `other` becomes valid but unspecified.
         */
        PyTensor(PyTensor&& other) noexcept = default;

        /**
         * @brief Copy-assigns an independent tensor implementation.
         *
         * @param other Source handle to clone.
         *
         * @pre `other` owns a valid implementation.
         * @post `*this` owns a deep copy; `other` is unchanged.
         * @return Reference to `*this`.
         */
        PyTensor& operator=(const PyTensor& other) {
            if (this != &other) {
                m_Impl = other.m_Impl->Clone( );
            }
            return *this;
        }

        /**
         * @brief Move-assigns a tensor implementation.
         *
         * @param other Source handle whose implementation is transferred.
         *
         * @pre `other` owns a valid implementation (or is empty after a prior move).
         * @post `*this` owns the previous implementation; `other` becomes valid but unspecified.
         * @return Reference to `*this`.
         */
        PyTensor& operator=(PyTensor&& other) noexcept = default;

        /**
         * @brief Returns the runtime scalar tag.
         *
         * @return Runtime scalar tag.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] DType Dtype( ) const noexcept { return m_Impl->Dtype( ); }

        /**
         * @brief Returns the runtime tensor rank.
         *
         * @return Tensor rank.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::size_t Rank( ) const noexcept { return m_Impl->Rank( ); }

        /**
         * @brief Returns the number of stored elements.
         *
         * @return Element count.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::size_t Size( ) const noexcept { return m_Impl->Size( ); }

        /**
         * @brief Returns the runtime tensor shape, outermost axis first.
         *
         * @return Shape vector.
         *
         * @pre The tensor has a valid runtime shape.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::vector<std::size_t> Shape( ) const { return m_Impl->Shape( ); }

        /**
         * @brief Returns one element as a runtime scalar.
         *
         * @param indices One index per tensor axis, outermost axis first.
         *
         * @return Element value as a runtime scalar.
         *
         * @pre The index must be within the container bounds.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] Scalar Get(const std::vector<std::size_t>& indices) const {
            return m_Impl->Get(indices);
        }

        /**
         * @brief Stores one runtime scalar into an element.
         *
         * @param indices One index per tensor axis, outermost axis first.
         * @param value Value converted to the destination element type.
         *
         * @pre The index must be within the container bounds and value must be representable in the element type.
         * @post The selected element contains the converted value.
         */
        void Set(const std::vector<std::size_t>& indices, const Scalar value) const {
            m_Impl->Set(indices, value);
        }

        /**
         * @brief Formats the container as human-readable text.
         *
         * @return Formatted text.
         *
         * @pre The object is in a valid state and all arguments satisfy the declared types.
         * @post The source object is left unchanged.
         */
        [[nodiscard]] std::string Format( ) const { return m_Impl->Format( ); }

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
        [[nodiscard]] PyTensor Astype(const DType dtype) const {
            return PyTensor(m_Impl->Astype(dtype));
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
        [[nodiscard]] PyTensor Add(const PyTensor& other) const {
            return PyTensor(m_Impl->Add(*other.m_Impl));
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
        [[nodiscard]] PyTensor Sub(const PyTensor& other) const {
            return PyTensor(m_Impl->Sub(*other.m_Impl));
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
        [[nodiscard]] PyTensor Mul(const PyTensor& other) const {
            return PyTensor(m_Impl->Mul(*other.m_Impl));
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
        [[nodiscard]] PyTensor Div(const PyTensor& other) const {
            return PyTensor(m_Impl->Div(*other.m_Impl));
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
        [[nodiscard]] PyTensor AddScalar(const Scalar value) const {
            return PyTensor(m_Impl->AddScalar(value));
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
        [[nodiscard]] PyTensor SubScalar(const Scalar value) const {
            return PyTensor(m_Impl->SubScalar(value));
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
        [[nodiscard]] PyTensor MulScalar(const Scalar value) const {
            return PyTensor(m_Impl->MulScalar(value));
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
        [[nodiscard]] PyTensor DivScalar(const Scalar value) const {
            return PyTensor(m_Impl->DivScalar(value));
        }

    private:
        std::unique_ptr<TensorConcept> m_Impl;
    };
}