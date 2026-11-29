#include <Linearx/Core.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>

namespace {
    constexpr std::size_t N = 64;
    using Matrix = linearx::Matrix<double, N, N>;
    using Vector = linearx::Vector<double, N>;

    Matrix MakeMatrix(const double offset) {
        Matrix matrix;
        for (std::size_t row = 0; row < N; ++row) {
            for (std::size_t col = 0; col < N; ++col) {
                matrix(row, col) = offset
                        + static_cast<double>((row * 7 + col * 11) % 23) * 0.125;
            }
        }
        return matrix;
    }

    Vector MakeVector(const double offset) {
        Vector vector;
        for (std::size_t index = 0; index < N; ++index) {
            vector[index] = offset + static_cast<double>(index % 13) * 0.25;
        }
        return vector;
    }

    const Matrix& Left( ) {
        static const Matrix value = MakeMatrix(1.0);
        return value;
    }

    const Matrix& Right( ) {
        static const Matrix value = MakeMatrix(2.0);
        return value;
    }

    const Vector& Rhs( ) {
        static const Vector value = MakeVector(1.0);
        return value;
    }

    void MatrixAdd(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) + Right( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N * N);
    }

    void MatrixSub(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) - Right( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N * N);
    }

    void MatrixProduct(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) * Right( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N * N * N);
    }

    void MatrixVectorProduct(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) * Rhs( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N * N);
    }
}

BENCHMARK(MatrixAdd)->Unit(benchmark::kMicrosecond);
BENCHMARK(MatrixSub)->Unit(benchmark::kMicrosecond);
BENCHMARK(MatrixProduct)->Unit(benchmark::kMicrosecond);
BENCHMARK(MatrixVectorProduct)->Unit(benchmark::kMicrosecond);