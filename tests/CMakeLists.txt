add_executable(tensor_test core/tensor_test.cpp)
target_link_libraries(tensor_test PRIVATE axiom_core)
add_test(NAME tensor_test COMMAND tensor_test)