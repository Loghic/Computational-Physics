cmake_minimum_required(VERSION 3.20)
project(cfphys_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

# The benchmark and profiling target. Keep frame pointers so `sample` can walk the stack.
add_executable(lj_md lj_md.cpp)
target_compile_options(lj_md PRIVATE -g -fno-omit-frame-pointer)

# The debugging exercise, built twice: plain, and under the sanitizers.
add_executable(md_buggy md_buggy.cpp)
target_compile_options(md_buggy PRIVATE -g -O0)

add_executable(md_buggy_asan md_buggy.cpp)
target_compile_options(md_buggy_asan PRIVATE -g -O1 -fno-omit-frame-pointer
                       -fsanitize=address,undefined)
target_link_options(md_buggy_asan PRIVATE -fsanitize=address,undefined)
