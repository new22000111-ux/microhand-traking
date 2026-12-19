cmake_minimum_required(VERSION 3.16)
project(microhand_pinch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Zero external dependencies by default (builds cleanly on 2 GB RAM Termux without OpenCV)
option(USE_OPENCV "Enable optional OpenCV camera/GUI backend (requires x11-repo + opencv on Termux)" OFF)

find_package(Threads REQUIRED)

add_executable(microhand_pinch src/main.cpp)
target_link_libraries(microhand_pinch PRIVATE m Threads::Threads)

target_compile_options(microhand_pinch PRIVATE
  $<$<CONFIG:Release>:-O3 -DNDEBUG -fno-exceptions -ffast-math>
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  target_compile_options(microhand_pinch PRIVATE -march=armv8-a+simd)
endif()

if(USE_OPENCV)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui)
  target_compile_definitions(microhand_pinch PRIVATE USE_OPENCV=1)
  target_include_directories(microhand_pinch PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(microhand_pinch PRIVATE ${OpenCV_LIBS})
endif()
