cmake_minimum_required(VERSION 3.24)
project(kitchenguard_onnx_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio dnn)

set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime release root")
if(NOT ONNXRUNTIME_ROOT)
  set(ONNXRUNTIME_ROOT
      "${CMAKE_CURRENT_SOURCE_DIR}/../.deps/onnxruntime-osx-arm64-1.28.0")
endif()
set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
find_library(
  ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  PATHS "${ONNXRUNTIME_ROOT}/lib"
  NO_DEFAULT_PATH
)
if(NOT EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h"
   OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR
    "ONNX Runtime C++ release not found. Run cpp/setup_onnxruntime.sh "
    "or set ONNXRUNTIME_ROOT.")
endif()

add_library(kg_preprocessing src/preprocessing.cpp)
target_include_directories(kg_preprocessing PUBLIC include)
target_link_libraries(kg_preprocessing PUBLIC ${OpenCV_LIBS})
target_compile_options(kg_preprocessing PRIVATE -Wall -Wextra -Wpedantic)

add_executable(kg_onnx_runner src/main.cpp src/detector.cpp)
target_include_directories(
  kg_onnx_runner
  PRIVATE include "${ONNXRUNTIME_INCLUDE_DIR}"
)
target_link_libraries(
  kg_onnx_runner
  PRIVATE kg_preprocessing "${ONNXRUNTIME_LIBRARY}" ${OpenCV_LIBS}
)
target_compile_options(kg_onnx_runner PRIVATE -Wall -Wextra -Wpedantic)
if(APPLE)
  set_target_properties(
    kg_onnx_runner
    PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
  )
endif()

enable_testing()
add_executable(kg_preprocessing_tests tests/preprocessing_test.cpp)
target_link_libraries(kg_preprocessing_tests PRIVATE kg_preprocessing)
target_compile_options(kg_preprocessing_tests PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME kg_preprocessing_tests COMMAND kg_preprocessing_tests)
