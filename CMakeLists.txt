cmake_minimum_required(VERSION 3.20)

project(tinyxla LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(tinyxla_core
        src/shape.cpp
        src/hlo_instruction.cpp
        src/hlo_computation.cpp
        src/hlo_module.cpp
        src/hlo_verifier.cpp
        src/hlo_parser.cpp
        src/tensor.cpp
        src/hlo_evaluator.cpp
)
target_include_directories(tinyxla_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(tinyxla_core PRIVATE -Wall -Wextra)

enable_testing()

include(FetchContent)
FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
)
FetchContent_MakeAvailable(googletest)

add_executable(tinyxla_tests
        tests/shape_test.cpp
        tests/hlo_instruction_test.cpp
        tests/hlo_computation_test.cpp
        tests/hlo_module_test.cpp
        tests/hlo_verifier_test.cpp
        tests/hlo_parser_test.cpp
        tests/tensor_test.cpp
        tests/hlo_evaluator_test.cpp
)
target_link_libraries(tinyxla_tests PRIVATE tinyxla_core GTest::gtest_main)
target_compile_options(tinyxla_tests PRIVATE -Wall -Wextra)

include(GoogleTest)
gtest_discover_tests(tinyxla_tests)