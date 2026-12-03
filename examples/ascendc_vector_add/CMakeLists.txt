cmake_minimum_required(VERSION 3.16)
project(ascendc_vector_add LANGUAGES CXX)

set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit directory")
find_package(tikicpulib CONFIG REQUIRED
    HINTS "${CANN_ROOT}/tools/tikicpulib/lib/cmake")

add_executable(ascendc_vector_add main.cpp vector_add.cpp)
target_compile_features(ascendc_vector_add PRIVATE cxx_std_17)
target_include_directories(ascendc_vector_add SYSTEM PRIVATE "${CANN_ROOT}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc")
target_link_libraries(ascendc_vector_add PRIVATE tikicpulib::Ascend910B4)

enable_testing()
add_test(NAME ascendc_vector_add COMMAND ascendc_vector_add)
