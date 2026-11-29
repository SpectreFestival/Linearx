file(GLOB LINEARX_BENCHMARK_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/Internal_Benchmark_*.cpp"
)

if(LINEARX_BENCHMARK_SOURCES)
    add_executable(Linearx_Benchmark ${LINEARX_BENCHMARK_SOURCES})
    target_link_libraries(Linearx_Benchmark PRIVATE
            Linearx_Headers
            benchmark::benchmark
    )
    linearx_apply_build_flags(Linearx_Benchmark)
endif()
