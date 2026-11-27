cmake_minimum_required(VERSION 3.21)
project(rooflean_hip_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(hip REQUIRED)

add_executable(run_verified_co run_verified_co.cpp)
target_link_libraries(run_verified_co PRIVATE hip::host)
target_compile_options(run_verified_co PRIVATE -Wall -Wextra -Wpedantic)
