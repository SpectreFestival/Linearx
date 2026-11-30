# Python binding configuration for the PyLinearx extension module.

# Locate a Python interpreter and its module development headers. The same interpreter must be
# used at build time and at import time; on Windows this usually means matching MSYS2 UCRT64
# Python with the UCRT64 MinGW compiler, or official CPython with MSVC.
find_package(Python COMPONENTS Interpreter Development.Module QUIET)

if(NOT Python_FOUND)
    message(WARNING "Linearx: Python development components not found; skipping PyLinearx")
    return()
endif()

# Prefer the vendored pybind11 checkout. If it is absent, fetch a known release so the extension
# remains buildable from a clean source tree.
set(LINEARX_PYBIND11_DIR "${PROJECT_SOURCE_DIR}/ThirdPart/pybind11")
if(NOT TARGET pybind11::module)
    if(EXISTS "${LINEARX_PYBIND11_DIR}/CMakeLists.txt")
        add_subdirectory("${LINEARX_PYBIND11_DIR}" "${CMAKE_BINARY_DIR}/pybind11" EXCLUDE_FROM_ALL)
    else()
        include(FetchContent)
        message(STATUS "Linearx: ThirdPart/pybind11 not found, fetching pybind11")
        FetchContent_Declare(pybind11
                GIT_REPOSITORY https://github.com/pybind/pybind11.git
                GIT_TAG v2.13.6
        )
        FetchContent_MakeAvailable(pybind11)
    endif()
endif()

# The CMake target is named PyLinearx, but the Python module and import name are `linearx`.
pybind11_add_module(PyLinearx MODULE
        Module.cpp
)

# Core headers are header-only, so expose them through the common interface target.
target_link_libraries(PyLinearx PRIVATE Linearx_Headers)

# Core's default Error() terminates the process. The Python module must convert Core failures into
# Python exceptions instead, so this definition is intentionally target-local.
target_compile_definitions(PyLinearx PRIVATE LINEARX_ENABLE_EXCEPTION)
target_compile_features(PyLinearx PRIVATE cxx_std_20)

# Drop the default "PyLinearx" prefix so `import linearx` resolves the generated extension.
set_target_properties(PyLinearx PROPERTIES
        OUTPUT_NAME linearx
        PREFIX ""
)

# Keep the hand-maintained type stub next to the extension. IDEs and type checkers then discover
# `linearx.pyi` beside `linearx*.pyd` and expose the same signatures users see at runtime.
add_custom_command(TARGET PyLinearx POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/linearx.pyi"
                "$<TARGET_FILE_DIR:PyLinearx>/linearx.pyi"
        COMMENT "Copying linearx.pyi next to the Python extension"
)

# If pybind11-stubgen is installed, expose an explicit target for regenerating a stub from the
# built module. The checked-in linearx.pyi remains the default source for IDEs.
find_program(PYBIND11_STUBGEN_EXECUTABLE
        NAMES pybind11-stubgen pybind11_stubgen
)
if(PYBIND11_STUBGEN_EXECUTABLE)
    add_custom_target(PyLinearxStub
            COMMAND "${PYBIND11_STUBGEN_EXECUTABLE}" linearx
                    --output-dir "${CMAKE_CURRENT_BINARY_DIR}"
            WORKING_DIRECTORY "$<TARGET_FILE_DIR:PyLinearx>"
            DEPENDS PyLinearx
            COMMENT "Generating linearx.pyi with pybind11-stubgen"
    )
endif()

# Keep warning policy aligned with the rest of the project across MSVC and MinGW/GCC/Clang.
if(MSVC)
    target_compile_options(PyLinearx PRIVATE /W4 /permissive-)
else()
    target_compile_options(PyLinearx PRIVATE -Wall -Wextra -Wpedantic)
endif()
