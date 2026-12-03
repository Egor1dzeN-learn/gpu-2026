add_executable(lab_3 main.cpp gelu.cpp)
target_link_libraries(lab_3 PRIVATE ascend_cpu_debug)
add_test(NAME lab_3_gelu COMMAND lab_3)
