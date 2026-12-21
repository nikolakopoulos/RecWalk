cmake_minimum_required(VERSION 3.22)
project(RecWalkConsumer LANGUAGES C)
find_package(RecWalk 0.1 CONFIG REQUIRED)
add_executable(consumer ../../examples/quickstart.c)
target_link_libraries(consumer PRIVATE RecWalk::recwalk)
enable_testing()
add_test(NAME installed_example COMMAND consumer)
set_tests_properties(installed_example PROPERTIES PASS_REGULAR_EXPRESSION "Rank of target: 1")

# Exercise the static library's transitive LAPACK dependency as well.
add_executable(installed_api ../test_recwalk.c)
target_compile_definitions(installed_api PRIVATE _POSIX_C_SOURCE=200809L)
target_link_libraries(installed_api PRIVATE RecWalk::recwalk m)
add_test(NAME installed_api COMMAND installed_api)
