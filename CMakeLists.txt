cmake_minimum_required(VERSION 3.26)
project(drowsiness_detector_cpp)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(dlib CONFIG REQUIRED)

add_executable(drowsiness_detector_cpp main.cpp)

target_link_libraries(drowsiness_detector_cpp PRIVATE ${OpenCV_LIBS} dlib::dlib)

#target_include_directories(drowsiness_detector_cpp PRIVATE "${CMAKE_SOURCE_DIR}/vcpkg_installed/x64-windows/include")

