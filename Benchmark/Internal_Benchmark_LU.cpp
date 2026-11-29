#include <Linearx/Algorithm.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>

namespace {
    constexpr std::size_t N = 48;
    using Matrix = linearx::Matrix<double, N, N>;
    using Vector = linearx::Vector<double, N>;

    Matrix MakeMatrix( ) {
        Matrix matrix;
        for (std::size_t row = 0; row < N; ++row) {
            for (std::size_t col = 0; col < N; ++col) {
                matrix(row, col) = static_cast<double>((row * 13 + col * 7) % 19) * 0.125;
            }
            matrix(row, row) += 10.0;
        }
        return matrix;
    }

    Vector MakeVector( ) {
        Vector vector;
        for (std::size_t index = 0; index < N; ++index) {
            vector[index] = 1.0 + static_cast<double>(index % 11) * 0.5;
        }
        return vector;
    }

    const Matrix& Input( ) {
        static const Matrix value = MakeMatrix( );
        return value;
    }

    const Vector& Rhs( ) {
        static const Vector value = MakeVector( );
        return value;
    }

    void LUDecomposition(benchmark::State& state) {
        for (auto _: state) {
            auto result = linearx::LU_Decomposition(Input( ));
            benchmark::DoNotOptimize(result.Mat( ).Data( ));
            benchmark::DoNotOptimize(result.Ipiv( ).Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N * N * N);
    }

    void LUFactors(benchmark::State& state) {
        for (auto _: state) {
            auto [permutation, lower, upper] = linearx::LU(Input( ));
            benchmark::DoNotOptimize(permutation.Data( ));
            benchmark::DoNotOptimize(lower.Data( ));
            benchmark::DoNotOptimize(upper.Data( ));
        }
        state.SetItemsProcessed(state.iterations( ) * N * N * N);
    }

    void Solve(benchmark::State& state) {
        for (auto _: state) {
            auto [solution, success] = linearx::Solve(Input( ), Rhs( ));
            benchmark::DoNotOptimize(solution.Data( ));
            benchmark::DoNotOptimize(success);
        }
        state.SetItemsProcessed(state.iterations( ) * N * N * N);
    }

    void Determinant(benchmark::State& state) {
        for (auto _: state) {
            const double value = linearx::Determinate(Input( ));
            benchmark::DoNotOptimize(value);
        }
        state.SetItemsProcessed(state.iterations( ) * N * N * N);
    }

    void Inverse(benchmark::State& state) {
        for (auto _: state) {
            auto [inverse, success] = linearx::Inverse(Input( ));
            benchmark::DoNotOptimize(inverse.Data( ));
            benchmark::DoNotOptimize(success);
        }
        state.SetItemsProcessed(state.iterations( ) * N * N * N);
    }

    void Rank(benchmark::State& state) {
        for (auto _: state) {
            const std::size_t value = linearx::Rank(Input( ));
            benchmark::DoNotOptimize(value);
        }
        state.SetItemsProcessed(state.iterations( ) * N * N * N);
    }

    void Trace(benchmark::State& state) {
        for (auto _: state) {
            const double value = linearx::Trace(Input( ));
            benchmark::DoNotOptimize(value);
        }
        state.SetItemsProcessed(state.iterations( ) * N);
    }
}

BENCHMARK(LUDecomposition)->Unit(benchmark::kMicrosecond);
BENCHMARK(LUFactors)->Unit(benchmark::kMicrosecond);
BENCHMARK(Solve)->Unit(benchmark::kMicrosecond);
BENCHMARK(Determinant)->Unit(benchmark::kMicrosecond);
BENCHMARK(Inverse)->Unit(benchmark::kMicrosecond);
BENCHMARK(Rank)->Unit(benchmark::kMicrosecond);
BENCHMARK(Trace)->Unit(benchmark::kMicrosecond);