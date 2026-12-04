cmake_minimum_required(VERSION 3.20)
project(interview_cpp LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(IB_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(IB_TSAN "Enable thread sanitizer in a separate build" OFF)
if(IB_SANITIZE AND IB_TSAN)
    message(FATAL_ERROR "ASan and TSan require separate build directories")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-Wall -Wextra -Wpedantic -Werror)
    if(IB_SANITIZE)
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    elseif(IB_TSAN)
        add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
        add_link_options(-fsanitize=thread)
    endif()
elseif(MSVC)
    add_compile_options(/W4 /WX)
endif()

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter)
enable_testing()

add_library(byte_ops STATIC src/byte_ops.c)
target_include_directories(byte_ops PUBLIC include)
add_library(ib_backend SHARED src/c_api.cpp)
target_compile_definitions(ib_backend PRIVATE IB_BUILD)
target_include_directories(ib_backend PUBLIC include)
set_target_properties(ib_backend PROPERTIES CXX_VISIBILITY_PRESET hidden
                                           VISIBILITY_INLINES_HIDDEN YES)

function(ib_test name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE include tests)
    target_link_libraries(${name} PRIVATE Threads::Threads)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 60)
endfunction()

ib_test(test_bytes tests/test_bytes.c)
target_link_libraries(test_bytes PRIVATE byte_ops)
ib_test(test_core tests/test_core.cpp)
ib_test(test_queue tests/test_queue.cpp)
if(NOT IB_SANITIZE AND NOT IB_TSAN)
    # Deliberately replaces new/delete for deterministic allocation failures.
    ib_test(test_allocation_failure tests/test_allocation_failure.cpp)
endif()
ib_test(test_c_api tests/test_c_api.c)
target_link_libraries(test_c_api PRIVATE ib_backend)

foreach(name foundations layout lifetime ownership polymorphism publication snapshot)
    ib_test(${name} examples/${name}.cpp)
endforeach()

if(UNIX)
    add_executable(plugin_host examples/plugin_host.cpp)
    target_include_directories(plugin_host PRIVATE include tests)
    target_link_libraries(plugin_host PRIVATE ${CMAKE_DL_LIBS})
    add_test(NAME plugin_host COMMAND plugin_host $<TARGET_FILE:ib_backend>)
    add_test(NAME plugin_missing COMMAND plugin_host /definitely-missing-interview-plugin)
    set_tests_properties(plugin_missing PROPERTIES WILL_FAIL TRUE)
    if(APPLE)
        set(IB_SYSTEM_LIBRARY /usr/lib/libSystem.B.dylib)
    else()
        set(IB_SYSTEM_LIBRARY ${CMAKE_DL_LIBS})
    endif()
    if(APPLE)
        add_test(NAME plugin_missing_symbol COMMAND plugin_host ${IB_SYSTEM_LIBRARY})
        set_tests_properties(plugin_missing_symbol PROPERTIES WILL_FAIL TRUE)
    endif()
endif()

if(Python3_Interpreter_FOUND AND NOT IB_SANITIZE AND NOT IB_TSAN)
    add_test(NAME ctypes_abi COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/examples/ctypes_demo.py $<TARGET_FILE:ib_backend>)
endif()

# Probe the complete example, not just a header or an accepted -std flag.
function(ib_optional name source standard language)
    try_compile(supported_${name}
        ${CMAKE_BINARY_DIR}/probes/${name}
        SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/${source}
        CMAKE_FLAGS -DINCLUDE_DIRECTORIES=${CMAKE_CURRENT_SOURCE_DIR}/include\;${CMAKE_CURRENT_SOURCE_DIR}/tests
                    -DCMAKE_${language}_STANDARD=${standard}
                    -DCMAKE_${language}_STANDARD_REQUIRED=ON
                    -DCMAKE_${language}_EXTENSIONS=OFF
        LINK_LIBRARIES Threads::Threads
        OUTPUT_VARIABLE detail)
    file(WRITE ${CMAKE_BINARY_DIR}/probe_${name}.log "${detail}")
    if(supported_${name})
        ib_test(${name} ${source})
        set_property(TARGET ${name} PROPERTY ${language}_STANDARD ${standard})
        file(APPEND ${CMAKE_BINARY_DIR}/capabilities.txt "${name}: supported and built\n")
    else()
        file(APPEND ${CMAKE_BINARY_DIR}/capabilities.txt "${name}: unsupported; see probe_${name}.log\n")
    endif()
endfunction()

file(WRITE ${CMAKE_BINARY_DIR}/capabilities.txt
     "C: ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}\nCXX: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\n")
ib_optional(arena modern/arena.cpp 17 CXX)
ib_optional(views modern/views.cpp 20 CXX)
ib_optional(cancellation modern/cancellation.cpp 20 CXX)
ib_optional(coroutine modern/coroutine.cpp 20 CXX)
ib_optional(expected_parse modern/expected_parse.cpp 23 CXX)
ib_optional(tensor_view modern/tensor_view.cpp 23 CXX)
ib_optional(checked_c23 modern/checked_c23.c 23 C)

if(NOT IB_SANITIZE AND NOT IB_TSAN)
    add_executable(benchmark_interview benchmarks/benchmark.cpp)
    target_include_directories(benchmark_interview PRIVATE include tests)
    target_link_libraries(benchmark_interview PRIVATE byte_ops)
endif()
