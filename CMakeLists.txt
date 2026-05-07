cmake_minimum_required(VERSION 3.16)
project(SeaSurfacePlotCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Matplot++ QUIET)
add_executable(SeaSurfacePlotCpp main_SurfacePlot.cpp)
target_link_libraries(SeaSurfacePlotCpp PRIVATE ${OpenCV_LIBS} Eigen3::Eigen)

add_executable(SeaSurfacePlotEigen main_SurfacePlot_eigen.cpp)
target_link_libraries(SeaSurfacePlotEigen PRIVATE ${OpenCV_LIBS} Eigen3::Eigen)
if(Matplot++_FOUND)
    target_link_libraries(SeaSurfacePlotEigen PRIVATE Matplot++::matplot)
    target_compile_definitions(SeaSurfacePlotEigen PRIVATE HAVE_MATPLOTCPP=1)
endif()

if(Matplot++_FOUND)
    add_executable(SeaSurfacePlotMatplot main_SurfacePlot_matplot.cpp)
    target_link_libraries(SeaSurfacePlotMatplot PRIVATE Eigen3::Eigen Matplot++::matplot)
endif()
