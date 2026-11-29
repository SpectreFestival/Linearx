find_package(GTest QUIET)

if(NOT GTest_FOUND)
    include(FetchContent)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
    )
    FetchContent_MakeAvailable(googletest)
endif()

file(GLOB LINEARX_GTEST_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/Internal_GTest_*.cpp"
)

if(LINEARX_GTEST_SOURCES)
    add_executable(Linearx_GTest ${LINEARX_GTEST_SOURCES})
    target_link_libraries(Linearx_GTest PRIVATE
            Linearx_Headers
            GTest::gtest_main
    )
    linearx_apply_build_flags(Linearx_GTest)

    include(GoogleTest)
    gtest_discover_tests(Linearx_GTest)
endif()
