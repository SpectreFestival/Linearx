/***********************************************************************************
 * @file View.hpp
 * @brief Non-owning views over matrix-like storage.
 *
 * This header is intentionally independent of Matrix.hpp. Any type providing
 * `Rows( )`, `Cols( )` and `Data( )` can be converted to a `MatrixView`; `Matrix`
 * specializations additionally contribute their compile-time storage order.
 *
 * @author SuXuanyu
 * @copyright Copyright 2026 SuXuanyu. Distributed under the Apache License 2.0.
 ***********************************************************************************/

#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace linearx {
    /**
     * @enum ViewLayout
     * @brief Storage order used by a MatrixView.
     */
    enum class ViewLayout : std::uint32_t {
        RowOrder = 0xFFFF0000U,
        ColOrder = 0x0000FFFFU,
    };

    // Forward declarations only. Including Matrix.hpp here would make this view
    // depend on the owning container, which is deliberately avoided.
    enum class Layout : std::uint32_t;
    template <typename T, std::size_t R, std::size_t C, Layout L>
    class Matrix;

    /**
     * @brief Maps a matrix-like type to its view storage order.
     *
     * The primary template assumes row-major storage. A Matrix specialization is detected
     * without including Matrix.hpp, so a default column-major Matrix still produces the
     * correct view layout.
     */
    template <typename>
    struct Internal_MatrixView_Traits {
        static constexpr auto LayoutValue = ViewLayout::RowOrder;
    };

    /**
     * @brief Traits specialization for linearx::Matrix.
     *
     * Matrix.hpp defines `Layout::RowMajor` as `0x0000FFFF` and `Layout::ColMajor` as
     * `0xFFFF0000`; the raw values are compared here to avoid requiring the complete enum.
     */
    template <typename T, std::size_t R, std::size_t C, Layout L>
    struct Internal_MatrixView_Traits<Matrix<T, R, C, L>> {
        static constexpr ViewLayout LayoutValue = static_cast<std::uint32_t>(L) == 0x0000FFFFU
                                                  ? ViewLayout::RowOrder
                                                  : ViewLayout::ColOrder;
    };

    /**
     * @brief Non-owning two-dimensional view over contiguous storage.
     *
     * @tparam T Element type; `const T` creates a read-only view.
     * @tparam L Storage order.
     *
     * @note Constructing from a matrix-like object stores only its pointer and extents; it does
     *       not copy or own the referenced storage.
     * @note The referenced storage must outlive the view.
     */
    template <typename T, ViewLayout L = ViewLayout::RowOrder>
    class MatrixView {
    public:
        using Scalar = std::remove_const_t<T>;

        static constexpr ViewLayout LayoutValue = L;

        /**
         * @brief Constructs an empty view.
         */
        constexpr MatrixView( ) noexcept = default;

        /**
         * @brief Constructs a view over an existing buffer.
         *
         * @param data Pointer to the first stored element.
         * @param rows Number of logical rows.
         * @param cols Number of logical columns.
         *
         * @pre `data` references at least `rows * cols` elements.
         */
        constexpr MatrixView(T* data, const std::size_t rows, const std::size_t cols) noexcept
                : m_Rows(rows)
                , m_Cols(cols)
                , m_Data(data) {}

        /**
         * @brief Constructs a view over an existing buffer, with extents first.
         *
         * @param rows Number of logical rows.
         * @param cols Number of logical columns.
         * @param data Pointer to the first stored element.
         *
         * @pre `data` references at least `rows * cols` elements.
         */
        constexpr MatrixView(const std::size_t rows, const std::size_t cols, T* data) noexcept
                : m_Rows(rows)
                , m_Cols(cols)
                , m_Data(data) {}

        /**
         * @brief Constructs a view from any object exposing `Rows( )`, `Cols( )` and `Data( )`.
         *
         * @tparam MatrixLike Matrix-like source type.
         * @param matrix Object whose storage is viewed.
         *
         * @pre `matrix.Data( )` references at least `matrix.Rows( ) * matrix.Cols( )` elements.
         * @note The source object must outlive the view.
         */
        template <typename MatrixLike>
        requires (!std::is_same_v<std::remove_cvref_t<MatrixLike>, MatrixView>) &&
                 requires(MatrixLike& matrix) {
                     { matrix.Rows( ) } -> std::convertible_to<std::size_t>;
                     { matrix.Cols( ) } -> std::convertible_to<std::size_t>;
                     { matrix.Data( ) } -> std::convertible_to<T*>;
                 }
        // ReSharper disable once CppNonExplicitConvertingConstructor
        constexpr MatrixView(MatrixLike& matrix)
                : m_Rows(static_cast<std::size_t>(matrix.Rows( )))
                , m_Cols(static_cast<std::size_t>(matrix.Cols( )))
                , m_Data(matrix.Data( )) {}

        /**
         * @brief Returns the logical row count.
         */
        [[nodiscard]] constexpr std::size_t Rows( ) const noexcept {
            return m_Rows;
        }

        /**
         * @brief Returns the logical column count.
         */
        [[nodiscard]] constexpr std::size_t Cols( ) const noexcept {
            return m_Cols;
        }

        /**
         * @brief Returns the total number of elements.
         */
        [[nodiscard]] constexpr std::size_t Size( ) const noexcept {
            return m_Rows * m_Cols;
        }

        /**
         * @brief Returns whether the view has no elements.
         */
        [[nodiscard]] constexpr bool Empty( ) const noexcept {
            return Size( ) == 0;
        }

        /**
         * @brief Returns a mutable pointer to the storage.
         */
        [[nodiscard]] constexpr T* Data( ) noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only pointer to the storage.
         */
        [[nodiscard]] constexpr const T* Data( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a mutable span over the storage.
         */
        [[nodiscard]] constexpr std::span<T> Span( ) noexcept {
            return std::span<T>{m_Data, Size( )};
        }

        /**
         * @brief Returns a read-only span over the storage.
         */
        [[nodiscard]] constexpr std::span<const T> Span( ) const noexcept {
            return std::span<const T>{m_Data, Size( )};
        }

        /**
         * @brief Accesses an element by storage order.
         */
        [[nodiscard]] constexpr T& operator[](const std::size_t index) noexcept {
            assert(index < Size( ));
            return m_Data[index];
        }

        /**
         * @brief Accesses an element by storage order.
         */
        [[nodiscard]] constexpr const T& operator[](const std::size_t index) const noexcept {
            assert(index < Size( ));
            return m_Data[index];
        }

        /**
         * @brief Accesses an element by logical row and column.
         */
        [[nodiscard]] constexpr T& operator()(const std::size_t row, const std::size_t col) noexcept {
            assert(row < m_Rows && col < m_Cols);
            return m_Data[StorageIndex(row, col)];
        }

        /**
         * @brief Accesses an element by logical row and column.
         */
        [[nodiscard]] constexpr const T& operator()(const std::size_t row, const std::size_t col) const noexcept {
            assert(row < m_Rows && col < m_Cols);
            return m_Data[StorageIndex(row, col)];
        }

        /**
         * @brief Returns a mutable iterator to the first stored element.
         */
        [[nodiscard]] constexpr T* begin( ) noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a mutable iterator one past the last stored element.
         */
        [[nodiscard]] constexpr T* end( ) noexcept {
            return m_Data + Size( );
        }

        /**
         * @brief Returns a read-only iterator to the first stored element.
         */
        [[nodiscard]] constexpr const T* begin( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only iterator one past the last stored element.
         */
        [[nodiscard]] constexpr const T* end( ) const noexcept {
            return m_Data + Size( );
        }

        /**
         * @brief Returns a read-only iterator to the first stored element.
         */
        [[nodiscard]] constexpr const T* cbegin( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only iterator one past the last stored element.
         */
        [[nodiscard]] constexpr const T* cend( ) const noexcept {
            return m_Data + Size( );
        }

    private:
        /**
         * @brief Maps logical coordinates to a storage offset.
         *
         * @param row Logical row.
         * @param col Logical column.
         * @return Storage offset under `L`.
         */
        [[nodiscard]] constexpr std::size_t StorageIndex(const std::size_t row, const std::size_t col) const noexcept {
            if constexpr (L == ViewLayout::RowOrder) {
                return row * m_Cols + col;
            } else {
                return col * m_Rows + row;
            }
        }

        std::size_t m_Rows{};
        std::size_t m_Cols{};
        T*          m_Data{};
    };

    /**
     * @brief Non-owning one-dimensional view over contiguous storage.
     *
     * @tparam T Element type; `const T` creates a read-only view.
     *
     * @note Constructing from a vector-like object stores only its pointer and size; it does not
     *       copy or own the referenced storage.
     * @note The referenced storage must outlive the view.
     */
    template <typename T>
    class VectorView {
    public:
        using Scalar = std::remove_const_t<T>;

        /**
         * @brief Constructs an empty view.
         */
        constexpr VectorView( ) noexcept = default;

        /**
         * @brief Constructs a view over an existing buffer.
         *
         * @param data Pointer to the first stored element.
         * @param size Number of logical elements.
         *
         * @pre `data` references at least `size` elements.
         */
        constexpr VectorView(T* data, const std::size_t size) noexcept
                : m_Size(size)
                , m_Data(data) {}

        /**
         * @brief Constructs a view over an existing buffer, with size first.
         *
         * @param size Number of logical elements.
         * @param data Pointer to the first stored element.
         *
         * @pre `data` references at least `size` elements.
         */
        constexpr VectorView(const std::size_t size, T* data) noexcept
                : m_Size(size)
                , m_Data(data) {}

        /**
         * @brief Constructs a view from any object exposing `Size( )` and `Data( )`.
         *
         * @tparam VectorLike Vector-like source type.
         * @param vector Object whose storage is viewed.
         *
         * @pre `vector.Data( )` references at least `vector.Size( )` elements.
         * @note The source object must outlive the view.
         */
        template <typename VectorLike>
        requires (!std::is_same_v<std::remove_cvref_t<VectorLike>, VectorView>) &&
                 requires(VectorLike& vector) {
                     { vector.Size( ) } -> std::convertible_to<std::size_t>;
                     { vector.Data( ) } -> std::convertible_to<T*>;
                 }
        // ReSharper disable once CppNonExplicitConvertingConstructor
        constexpr VectorView(VectorLike& vector)
                : m_Size(static_cast<std::size_t>(vector.Size( )))
                , m_Data(vector.Data( )) {}

        /**
         * @brief Returns the logical element count.
         */
        [[nodiscard]] constexpr std::size_t Size( ) const noexcept {
            return m_Size;
        }

        /**
         * @brief Returns whether the view has no elements.
         */
        [[nodiscard]] constexpr bool Empty( ) const noexcept {
            return m_Size == 0;
        }

        /**
         * @brief Returns a mutable pointer to the storage.
         */
        [[nodiscard]] constexpr T* Data( ) noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only pointer to the storage.
         */
        [[nodiscard]] constexpr const T* Data( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a mutable span over the storage.
         */
        [[nodiscard]] constexpr std::span<T> Span( ) noexcept {
            return std::span<T>{m_Data, m_Size};
        }

        /**
         * @brief Returns a read-only span over the storage.
         */
        [[nodiscard]] constexpr std::span<const T> Span( ) const noexcept {
            return std::span<const T>{m_Data, m_Size};
        }

        /**
         * @brief Accesses an element by storage order.
         */
        [[nodiscard]] constexpr T& operator[](const std::size_t index) noexcept {
            assert(index < m_Size);
            return m_Data[index];
        }

        /**
         * @brief Accesses an element by storage order.
         */
        [[nodiscard]] constexpr const T& operator[](const std::size_t index) const noexcept {
            assert(index < m_Size);
            return m_Data[index];
        }

        /**
         * @brief Returns a mutable iterator to the first stored element.
         */
        [[nodiscard]] constexpr T* begin( ) noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a mutable iterator one past the last stored element.
         */
        [[nodiscard]] constexpr T* end( ) noexcept {
            return m_Data + m_Size;
        }

        /**
         * @brief Returns a read-only iterator to the first stored element.
         */
        [[nodiscard]] constexpr const T* begin( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only iterator one past the last stored element.
         */
        [[nodiscard]] constexpr const T* end( ) const noexcept {
            return m_Data + m_Size;
        }

        /**
         * @brief Returns a read-only iterator to the first stored element.
         */
        [[nodiscard]] constexpr const T* cbegin( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only iterator one past the last stored element.
         */
        [[nodiscard]] constexpr const T* cend( ) const noexcept {
            return m_Data + m_Size;
        }

    private:
        std::size_t m_Size{};
        T*          m_Data{};
    };

    /**
     * @brief Non-owning row-major view over contiguous tensor storage.
     *
     * @tparam T Element type; `const T` creates a read-only view.
     *
     * @note The view owns only its shape vector; the element storage is not owned.
     * @note The referenced storage must outlive the view.
     */
    template <typename T>
    class TensorView {
    public:
        using Scalar = std::remove_const_t<T>;

        /**
         * @brief Constructs an empty rank-zero view.
         */
        constexpr TensorView( ) noexcept = default;

        /**
         * @brief Constructs a view over an existing buffer.
         *
         * @param data Pointer to the first stored element.
         * @param shape Extents, outermost axis first.
         *
         * @pre `data` references at least the product of `shape`.
         */
        constexpr TensorView(T* data, const std::span<const std::size_t> shape)
                : m_Dimensions(shape.begin( ), shape.end( ))
                , m_Data(data) {}

        /**
         * @brief Constructs a view over an existing buffer.
         *
         * @param data Pointer to the first stored element.
         * @param shape Extents, outermost axis first.
         *
         * @pre `data` references at least the product of `shape`.
         */
        constexpr TensorView(T* data, const std::initializer_list<std::size_t> shape)
                : m_Dimensions(shape)
                , m_Data(data) {}

        /**
         * @brief Constructs a view from any object exposing `Rank( )`, `Extent( )` and `Data( )`.
         *
         * @tparam TensorLike Tensor-like source type.
         * @param tensor Object whose storage is viewed.
         *
         * @pre `tensor.Data( )` references at least the product of its extents.
         * @note The source object must outlive the view.
         */
        template <typename TensorLike>
        requires (!std::is_same_v<std::remove_cvref_t<TensorLike>, TensorView>) &&
                 requires(TensorLike& tensor) {
                     { tensor.Rank( ) } -> std::convertible_to<std::size_t>;
                     { tensor.Extent(std::size_t{0}) } -> std::convertible_to<std::size_t>;
                     { tensor.Data( ) } -> std::convertible_to<T*>;
                 }
        // ReSharper disable once CppNonExplicitConvertingConstructor
        constexpr TensorView(TensorLike& tensor)
                : m_Dimensions(static_cast<std::size_t>(tensor.Rank( )))
                , m_Data(tensor.Data( )) {
            for (std::size_t axis = 0; axis < m_Dimensions.size( ); ++axis) {
                m_Dimensions[axis] = static_cast<std::size_t>(tensor.Extent(axis));
            }
        }

        /**
         * @brief Returns the tensor rank.
         */
        [[nodiscard]] constexpr std::size_t Rank( ) const noexcept {
            return m_Dimensions.size( );
        }

        /**
         * @brief Returns the total number of elements.
         */
        [[nodiscard]] constexpr std::size_t Size( ) const noexcept {
            return std::accumulate(m_Dimensions.begin( ), m_Dimensions.end( ), std::size_t{1},
                                   std::multiplies{ });
        }

        /**
         * @brief Returns whether the view has no elements.
         */
        [[nodiscard]] constexpr bool Empty( ) const noexcept {
            return Size( ) == 0;
        }

        /**
         * @brief Returns one axis extent.
         *
         * @param axis Axis position, outermost first.
         */
        [[nodiscard]] constexpr std::size_t Extent(const std::size_t axis) const noexcept {
            assert(axis < Rank( ));
            return m_Dimensions[axis];
        }

        /**
         * @brief Returns the extents, outermost axis first.
         */
        [[nodiscard]] constexpr std::span<const std::size_t> Shape( ) const noexcept {
            return std::span{m_Dimensions.data( ), m_Dimensions.size( )};
        }

        /**
         * @brief Returns a mutable pointer to the storage.
         */
        [[nodiscard]] constexpr T* Data( ) noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only pointer to the storage.
         */
        [[nodiscard]] constexpr const T* Data( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a mutable span over the storage.
         */
        [[nodiscard]] constexpr std::span<T> Span( ) noexcept {
            return std::span<T>{m_Data, Size( )};
        }

        /**
         * @brief Returns a read-only span over the storage.
         */
        [[nodiscard]] constexpr std::span<const T> Span( ) const noexcept {
            return std::span<const T>{m_Data, Size( )};
        }

        /**
         * @brief Accesses an element by storage order.
         */
        [[nodiscard]] constexpr T& operator[](const std::size_t index) noexcept {
            assert(index < Size( ));
            return m_Data[index];
        }

        /**
         * @brief Accesses an element by storage order.
         */
        [[nodiscard]] constexpr const T& operator[](const std::size_t index) const noexcept {
            assert(index < Size( ));
            return m_Data[index];
        }

        /**
         * @brief Accesses an element by coordinates.
         *
         * @param indices One index per axis, outermost axis first.
         */
        template <typename... Indices>
        requires (sizeof...(Indices) > 0) && ((std::is_integral_v<Indices>) && ...)
        [[nodiscard]] constexpr T& operator()(const Indices... indices) noexcept {
            assert(sizeof...(Indices) == Rank( ));
            const std::array<std::size_t, sizeof...(Indices)> coordinates{
                    static_cast<std::size_t>(indices)...};
            return m_Data[StorageIndex(std::span<const std::size_t>{coordinates})];
        }

        /**
         * @brief Accesses an element by coordinates.
         *
         * @param indices One index per axis, outermost axis first.
         */
        template <typename... Indices>
        requires (sizeof...(Indices) > 0) && ((std::is_integral_v<Indices>) && ...)
        [[nodiscard]] constexpr const T& operator()(const Indices... indices) const noexcept {
            assert(sizeof...(Indices) == Rank( ));
            const std::array<std::size_t, sizeof...(Indices)> coordinates{
                    static_cast<std::size_t>(indices)...};
            return m_Data[StorageIndex(std::span<const std::size_t>{coordinates})];
        }

        /**
         * @brief Accesses an element by a coordinate span.
         */
        [[nodiscard]] constexpr T& operator()(const std::span<const std::size_t> indices) noexcept {
            assert(indices.size( ) == Rank( ));
            return m_Data[StorageIndex(indices)];
        }

        /**
         * @brief Accesses an element by a coordinate span.
         */
        [[nodiscard]] constexpr const T& operator()(const std::span<const std::size_t> indices) const noexcept {
            assert(indices.size( ) == Rank( ));
            return m_Data[StorageIndex(indices)];
        }

        /**
         * @brief Accesses an element by a coordinate initializer list.
         */
        [[nodiscard]] constexpr T& operator()(const std::initializer_list<std::size_t> indices) noexcept {
            return (*this)(std::span{indices.begin( ), indices.size( )});
        }

        /**
         * @brief Accesses an element by a coordinate initializer list.
         */
        [[nodiscard]] constexpr const T& operator()(const std::initializer_list<std::size_t> indices) const noexcept {
            return (*this)(std::span{indices.begin( ), indices.size( )});
        }

        /**
         * @brief Returns a mutable iterator to the first stored element.
         */
        [[nodiscard]] constexpr T* begin( ) noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a mutable iterator one past the last stored element.
         */
        [[nodiscard]] constexpr T* end( ) noexcept {
            return m_Data + Size( );
        }

        /**
         * @brief Returns a read-only iterator to the first stored element.
         */
        [[nodiscard]] constexpr const T* begin( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only iterator one past the last stored element.
         */
        [[nodiscard]] constexpr const T* end( ) const noexcept {
            return m_Data + Size( );
        }

        /**
         * @brief Returns a read-only iterator to the first stored element.
         */
        [[nodiscard]] constexpr const T* cbegin( ) const noexcept {
            return m_Data;
        }

        /**
         * @brief Returns a read-only iterator one past the last stored element.
         */
        [[nodiscard]] constexpr const T* cend( ) const noexcept {
            return m_Data + Size( );
        }

    private:
        /**
         * @brief Maps coordinates to a row-major storage offset.
         */
        [[nodiscard]] constexpr std::size_t StorageIndex(const std::span<const std::size_t> indices) const noexcept {
            std::size_t offset = 0;
            for (std::size_t axis = 0; axis < m_Dimensions.size( ); ++axis) {
                assert(indices[axis] < m_Dimensions[axis]);
                offset = offset * m_Dimensions[axis] + indices[axis];
            }
            return offset;
        }

        std::vector<std::size_t> m_Dimensions{};
        T*                       m_Data{};
    };

    /**
     * @brief Backwards-compatible name for the matrix view type.
     */
    template <typename T, ViewLayout L = ViewLayout::RowOrder>
    using Internal_Matrix_View = MatrixView<T, L>;

    /**
     * @brief Deduces a view from any matrix-like object.
     *
     * The element type comes from `Data( )`; the storage order comes from
     * `Internal_MatrixView_Traits`, which recognizes Matrix without including Matrix.hpp.
     */
    template <typename MatrixLike>
    MatrixView(MatrixLike&) -> MatrixView<std::remove_pointer_t<decltype(std::declval<MatrixLike&>( ).Data( ))>,
                                          Internal_MatrixView_Traits<std::remove_cvref_t<MatrixLike>>::LayoutValue>;

    /**
     * @brief Deduces a vector view from any vector-like object.
     */
    template <typename VectorLike>
    VectorView(VectorLike&) -> VectorView<
            std::remove_pointer_t<decltype(std::declval<VectorLike&>( ).Data( ))>>;

    /**
     * @brief Deduces a tensor view from any tensor-like object.
     */
    template <typename TensorLike>
    TensorView(TensorLike&) -> TensorView<std::remove_pointer_t<decltype(std::declval<TensorLike&>( ).Data( ))>>;
}