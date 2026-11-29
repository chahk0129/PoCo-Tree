cmake_minimum_required(VERSION 3.16)
project(PoCoTree)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -Wno-deprecated-declarations -Wno-address-of-packed-member")

set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS} -O3" CACHE INTERNAL "compiler options" FORCE)
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS} -g" CACHE INTERNAL "compiler options" FORCE)
#set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS} -g -fsanitize=address -fno-omit-frame-pointer" CACHE INTERNAL "compiler options" FORCE)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RELEASE)
endif()

include_directories(${PROJECT_SOURCE_DIR} system index benchmark util)

# Key codec for the compressed indexes (see system/global.h's CompressionType).
set(KEY_CODEC "FOR" CACHE STRING "Key codec for compressed indexes: FOR (frame of reference + bit packing) or DBP (delta + bit packing)")
set_property(CACHE KEY_CODEC PROPERTY STRINGS FOR DBP)
if(KEY_CODEC STREQUAL "FOR")
    add_compile_definitions(KEY_CODEC_FOR)
elseif(KEY_CODEC STREQUAL "DBP")
    add_compile_definitions(KEY_CODEC_DBP)
else()
    message(FATAL_ERROR "Unknown KEY_CODEC '${KEY_CODEC}' (expected FOR or DBP)")
endif()
message(STATUS "Key codec: ${KEY_CODEC}")

# PoCo-Tree design knobs (compile-time; the defaults are the full design). Used by the factor
# analysis, redistribution and kMaxPages experiments (scripts/experiments/), each variant in its own
# build directory.
#   POCO_SPLIT_POLICY    FULL | SMALL_MIGRATE
#   POCO_REDISTRIBUTION  NONE | FAIR | ADAPTIVE   (NONE = never redistribute before splitting)
#   POCO_MAX_PAGES       max pages per node block (kMaxPages)
set(POCO_SPLIT_POLICY "SMALL_MIGRATE" CACHE STRING "PoCo-Tree split policy: FULL or SMALL_MIGRATE")
set_property(CACHE POCO_SPLIT_POLICY PROPERTY STRINGS FULL SMALL_MIGRATE)
if(POCO_SPLIT_POLICY STREQUAL "FULL")
    add_compile_definitions(POCO_SPLIT_POLICY=0)
elseif(POCO_SPLIT_POLICY STREQUAL "SMALL_MIGRATE")
    add_compile_definitions(POCO_SPLIT_POLICY=1)
else()
    message(FATAL_ERROR "Unknown POCO_SPLIT_POLICY '${POCO_SPLIT_POLICY}' (expected FULL or SMALL_MIGRATE)")
endif()
set(POCO_REDISTRIBUTION "ADAPTIVE" CACHE STRING "PoCo-Tree redistribution: NONE, FAIR or ADAPTIVE")
set_property(CACHE POCO_REDISTRIBUTION PROPERTY STRINGS NONE FAIR ADAPTIVE)
if(POCO_REDISTRIBUTION STREQUAL "NONE")
    add_compile_definitions(POCO_REBALANCE=0 POCO_BALANCE_POLICY=1)
elseif(POCO_REDISTRIBUTION STREQUAL "FAIR")
    add_compile_definitions(POCO_REBALANCE=1 POCO_BALANCE_POLICY=0)
elseif(POCO_REDISTRIBUTION STREQUAL "ADAPTIVE")
    add_compile_definitions(POCO_REBALANCE=1 POCO_BALANCE_POLICY=1)
else()
    message(FATAL_ERROR "Unknown POCO_REDISTRIBUTION '${POCO_REDISTRIBUTION}' (expected NONE, FAIR or ADAPTIVE)")
endif()
set(POCO_MAX_PAGES "32" CACHE STRING "Max pages per PoCo-Tree node block (kMaxPages)")
if(NOT POCO_MAX_PAGES MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "POCO_MAX_PAGES must be a positive integer, got '${POCO_MAX_PAGES}'")
endif()
add_compile_definitions(POCO_MAX_PAGES=${POCO_MAX_PAGES})
message(STATUS "PoCo-Tree: split=${POCO_SPLIT_POLICY} redistribution=${POCO_REDISTRIBUTION} maxPages=${POCO_MAX_PAGES}")

# Structural-modification (grow / split / redistribute) counters in poco_tree and btree, printed in each
# benchmark phase summary. Off by default: without it the counting code is not compiled at all.
option(SMO_STATS "Count poco_tree / btree structural modifications (benchmark prints them per phase)" OFF)
if(SMO_STATS)
    add_compile_definitions(SMO_STATS)
endif()
message(STATUS "SMO stats: ${SMO_STATS}")

file(GLOB_RECURSE GLOBAL_SRC "*.cpp")

add_library(index ${GLOBAL_SRC})

add_executable(benchmark test/benchmark.cpp)
target_link_libraries(benchmark index)

add_executable(compression_integer test/compression_integer.cpp)
target_link_libraries(compression_integer index)
add_executable(compression_string test/compression_string.cpp)
target_link_libraries(compression_string index)
add_executable(compression_child_entry test/compression_child_entry.cpp)
target_link_libraries(compression_child_entry index)
add_executable(compression_for test/compression_for.cpp)
target_link_libraries(compression_for index)
add_executable(compression_dbp test/compression_dbp.cpp)
target_link_libraries(compression_dbp index)
add_executable(tree_correctness test/tree_correctness.cpp)
target_link_libraries(tree_correctness index)
