add_executable(lab_4 main.cpp matmul.cpp)
target_link_libraries(lab_4 PRIVATE ascend_cpu_debug)
add_test(NAME lab_4_matmul COMMAND lab_4)
