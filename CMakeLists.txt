cmake_minimum_required(VERSION 3.16)
project(SeaSurfacePlotCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(main_SurfacePlot_cpp main_SurfacePlot.cpp)
target_link_libraries(main_SurfacePlot_cpp PRIVATE ${OpenCV_LIBS})
