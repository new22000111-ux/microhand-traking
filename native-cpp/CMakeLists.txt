cmake_minimum_required(VERSION 3.16)
project(microhand_pinch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_TFLITE "Enable optional TensorFlow Lite XNNPACK hand landmark anchor" OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc video videoio highgui)
find_package(Threads REQUIRED)

add_executable(microhand_pinch src/main.cpp)
target_include_directories(microhand_pinch PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(microhand_pinch PRIVATE ${OpenCV_LIBS} Threads::Threads)

# Aggressive lightweight release flags (ARM64 NEON friendly)
target_compile_options(microhand_pinch PRIVATE
  $<$<CONFIG:Release>:-O3 -DNDEBUG -fno-exceptions -ffast-math>
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  target_compile_options(microhand_pinch PRIVATE -march=armv8-a+simd)
endif()

if(USE_TFLITE)
  # Pass -DTFLITE_ROOT=/path/to/tflite when building with TFLite + XNNPACK
  if(NOT DEFINED TFLITE_ROOT)
    message(FATAL_ERROR "USE_TFLITE=ON requires -DTFLITE_ROOT=/path/to/tflite")
  endif()
  target_compile_definitions(microhand_pinch PRIVATE USE_TFLITE=1)
  target_include_directories(microhand_pinch PRIVATE "${TFLITE_ROOT}/include")
  target_link_libraries(microhand_pinch PRIVATE "${TFLITE_ROOT}/lib/libtensorflowlite_c.so")
endif()
