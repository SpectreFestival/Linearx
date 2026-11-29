#include <Linearx/Core.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>

namespace {
    constexpr std::size_t N = 4096;
    using Vector = linearx::Vector<double, N>;

    Vector MakeVector(const double offset) {
        Vector vector;
        for (std::size_t index = 0; index < N; ++index) {
            vector[index] = offset + static_cast<double>(index % 17) * 0.25;
        }
        return vector;
    }

    const Vector& Left( ) {
        static const Vector value = MakeVector(1.0);
        return value;
    }

    const Vector& Right( ) {
        static const Vector value = MakeVector(2.0);
        return value;
    }

    void VectorAdd(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) + Right( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N);
    }

    void VectorSub(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) - Right( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N);
    }

    void VectorMul(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) * Right( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N);
    }

    void VectorDiv(benchmark::State& state) {
        for (auto _: state) {
            auto result = Left( ) / Right( );
            benchmark::DoNotOptimize(result.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N);
    }
}

BENCHMARK(VectorAdd)->Unit(benchmark::kMicrosecond);
BENCHMARK(VectorSub)->Unit(benchmark::kMicrosecond);
BENCHMARK(VectorMul)->Unit(benchmark::kMicrosecond);
BENCHMARK(VectorDiv)->Unit(benchmark::kMicrosecond);