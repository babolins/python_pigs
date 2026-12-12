# Standalone C++ unit tests for the Python-free numerical kernels (CTest).
# Build and run from the repository root:
#   uv run cmake -B build/cpp-tests -DPIGS_BUILD_CPP_TESTS=ON
#   cmake --build build/cpp-tests --target pigs_cpp_tests -j
#   ctest --test-dir build/cpp-tests --output-on-failure

add_custom_target(pigs_cpp_tests)

function(pigs_add_cpp_test name)
  add_executable(${name} ${ARGN})
  target_include_directories(${name} PRIVATE
    "${PROJECT_SOURCE_DIR}/src/pigs/include"
    "${PROJECT_SOURCE_DIR}/cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${NUMPY_INCLUDE}"
    "${Python_INCLUDE_DIRS}"
    "${xsimd_include}")
  target_link_libraries(${name} PRIVATE "${NPYRANDOM}")
  target_compile_options(${name} PRIVATE ${pigs_flags})
  add_dependencies(pigs_cpp_tests ${name})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

pigs_add_cpp_test(test_cpp_geometry test_geometry.cpp)
pigs_add_cpp_test(test_cpp_boundary test_boundary.cpp)
pigs_add_cpp_test(test_cpp_action test_action.cpp)
pigs_add_cpp_test(test_cpp_rotor_propagator test_rotor_propagator.cpp
  "${PROJECT_SOURCE_DIR}/cpp/rotor_propagator.cpp")
pigs_add_cpp_test(test_cpp_dofs test_dofs.cpp
  "${PROJECT_SOURCE_DIR}/cpp/rotor_propagator.cpp")
