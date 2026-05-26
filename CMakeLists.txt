cmake_minimum_required(VERSION 3.25)
project(NociSNNMetal VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NOCI_BUILD_TESTS "Build tests" ON)
option(NOCI_BUILD_PERSISTENCE "Build HTTPS/SQLite persistence service" ON)
option(NOCI_BUILD_LOGIC_WORKER "Build Turkish logic worker and verification runtime" ON)
option(NOCI_BUILD_METAL "Build the Metal-cpp runtime when headers are available" ON)
option(NOCI_BUILD_METAL_SHADERS "Compile Metal compute shaders when Xcode is available" ON)
set(NOCI_METAL_CPP_DIR "" CACHE PATH "Directory containing Metal/Metal.hpp and Foundation/Foundation.hpp")
set(NOCI_DEVELOPER_DIR "/Applications/Xcode.app/Contents/Developer" CACHE PATH "Xcode developer directory used to compile Metal shaders")

include(FetchContent)

add_library(noci_core
    src/model.cpp
    src/trainer.cpp
    src/metrics.cpp
    src/agent_adapter.cpp
)
target_include_directories(noci_core PUBLIC include)
target_compile_options(noci_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(noci_train src/main.cpp)
target_link_libraries(noci_train PRIVATE noci_core)

if(NOCI_BUILD_PERSISTENCE)
    find_package(SQLite3 REQUIRED)
    find_package(OpenSSL REQUIRED)

    FetchContent_Declare(
        nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
        URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
    )
    FetchContent_MakeAvailable(nlohmann_json)

    FetchContent_Declare(
        cpp_httplib
        GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
        GIT_TAG v0.18.7
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(cpp_httplib)

    add_library(noci_persistence
        src/persistence.cpp
        src/persistence_client.cpp
    )
    target_include_directories(noci_persistence PUBLIC include)
    target_compile_definitions(noci_persistence PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(noci_persistence
        PUBLIC SQLite::SQLite3 nlohmann_json::nlohmann_json httplib::httplib OpenSSL::SSL OpenSSL::Crypto
    )
    target_compile_options(noci_persistence PRIVATE -Wall -Wextra -Wpedantic)

    add_executable(noci_persistence_server src/persistence_server_main.cpp)
    target_link_libraries(noci_persistence_server PRIVATE noci_persistence)
    target_link_libraries(noci_train PRIVATE noci_persistence)
    target_compile_definitions(noci_train PRIVATE NOCI_WITH_PERSISTENCE=1)

    if(NOCI_BUILD_LOGIC_WORKER)
        add_library(noci_logic src/logic.cpp)
        target_include_directories(noci_logic PUBLIC include)
        target_link_libraries(noci_logic PUBLIC nlohmann_json::nlohmann_json)
        target_compile_options(noci_logic PRIVATE -Wall -Wextra -Wpedantic)

        add_executable(noci_logic_worker src/logic_worker_main.cpp)
        target_link_libraries(noci_logic_worker PRIVATE noci_logic noci_persistence noci_core)
    endif()
endif()

if(APPLE AND NOCI_BUILD_METAL_SHADERS)
    if(EXISTS "${NOCI_DEVELOPER_DIR}/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal")
        set(NOCI_METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/noci_kernels.air")
        set(NOCI_METAL_LIB "${CMAKE_CURRENT_BINARY_DIR}/noci_kernels.metallib")
        add_custom_command(
            OUTPUT "${NOCI_METAL_LIB}"
            COMMAND "${CMAKE_COMMAND}" -E env "DEVELOPER_DIR=${NOCI_DEVELOPER_DIR}"
                xcrun -sdk macosx metal -c "${CMAKE_CURRENT_SOURCE_DIR}/shaders/noci_kernels.metal" -o "${NOCI_METAL_AIR}"
            COMMAND "${CMAKE_COMMAND}" -E env "DEVELOPER_DIR=${NOCI_DEVELOPER_DIR}"
                xcrun -sdk macosx metallib "${NOCI_METAL_AIR}" -o "${NOCI_METAL_LIB}"
            DEPENDS shaders/noci_kernels.metal
            VERBATIM
            COMMENT "Compiling NociSNN Metal kernels"
        )
        add_custom_target(noci_metal_shaders ALL DEPENDS "${NOCI_METAL_LIB}")
    else()
        message(STATUS "Xcode Metal compiler not found at NOCI_DEVELOPER_DIR; shader compilation disabled.")
    endif()
endif()

if(APPLE AND NOCI_BUILD_METAL AND EXISTS "${NOCI_METAL_CPP_DIR}/Metal/Metal.hpp")
    add_library(noci_metal_runtime src/metal_runtime.cpp)
    target_include_directories(noci_metal_runtime PUBLIC include "${NOCI_METAL_CPP_DIR}")
    target_link_libraries(noci_metal_runtime PUBLIC "-framework Metal" "-framework Foundation" "-framework QuartzCore")
    target_compile_definitions(noci_metal_runtime PRIVATE NOCI_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/noci_kernels.metallib")
    if(TARGET noci_metal_shaders)
        add_dependencies(noci_metal_runtime noci_metal_shaders)
    endif()
    target_link_libraries(noci_train PRIVATE noci_metal_runtime)
    target_compile_definitions(noci_train PRIVATE NOCI_WITH_METAL=1 NOCI_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/noci_kernels.metallib")
elseif(APPLE AND NOCI_BUILD_METAL)
    message(STATUS "Metal-cpp headers not found; set NOCI_METAL_CPP_DIR to enable the Metal host runtime.")
endif()

if(NOCI_BUILD_TESTS)
    enable_testing()
    add_executable(noci_tests tests/test_main.cpp)
    target_link_libraries(noci_tests PRIVATE noci_core)
    if(NOCI_BUILD_PERSISTENCE)
        target_link_libraries(noci_tests PRIVATE noci_persistence)
        target_compile_definitions(noci_tests PRIVATE NOCI_WITH_PERSISTENCE=1)
        add_test(
            NAME noci_persistence_https_smoke
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/persistence_https_smoke.sh"
                "$<TARGET_FILE:noci_persistence_server>"
        )
    endif()
    if(TARGET noci_logic)
        target_link_libraries(noci_tests PRIVATE noci_logic)
        target_compile_definitions(noci_tests PRIVATE NOCI_WITH_LOGIC=1)
        find_package(Python3 COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME noci_hf_publisher_tests
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hf_publisher.py")
        endif()
    endif()
    if(TARGET noci_metal_runtime)
        target_link_libraries(noci_tests PRIVATE noci_metal_runtime)
        target_compile_definitions(noci_tests PRIVATE NOCI_WITH_METAL=1 NOCI_METALLIB_PATH="${CMAKE_CURRENT_BINARY_DIR}/noci_kernels.metallib")
    endif()
    add_test(NAME noci_tests COMMAND noci_tests)
endif()
