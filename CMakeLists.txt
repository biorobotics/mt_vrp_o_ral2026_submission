cmake_minimum_required(VERSION 3.0)
project(mt_vrp_o)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_compile_options(-fopenmp)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${PROJECT_SOURCE_DIR}/cmake_modules)

# When using valgrind, uncomment the below line
# add_definitions(-DCGAL_DISABLE_ROUNDING_MATH_CHECK)

find_package(pybind11 REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CGAL REQUIRED)
find_package(IPOPT REQUIRED)

include_directories(
  include
  $ENV{HOME}/gurobi1203/linux64/include/
  $ENV{HOME}/mosek/10.1/tools/platform/linux64x86/h
)

find_library(MOSEK_LIBRARIES mosek64 HINTS $ENV{HOME}/mosek/10.1/tools/platform/linux64x86/bin)

pybind11_add_module(polyanya_wrapper
  src/bind_polyanya_wrapper.cpp
  src/polyanya_wrapper.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/structs/mesh.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers/geometry.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers/timer.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers/scenario.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/search/expansion.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/search/searchinstance.cpp
)
target_include_directories(polyanya_wrapper PRIVATE
  $ENV{HOME}/polyanya/anyangle/polyanya/structs
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers
  $ENV{HOME}/polyanya/anyangle/polyanya/search
)

add_library(visibility SHARED
  src/visibility_wrapper.cpp
  src/point_to_point_vgraph_planner.cpp
  src/several_point_to_point_vgraph_planners.cpp
  src/cgal_visibility_example.cpp
)
target_link_libraries(visibility PUBLIC CGAL::CGAL OpenMP::OpenMP_CXX)

pybind11_add_module(visibility_bindings
  src/bind_visibility.cpp
)
target_link_libraries(visibility_bindings PRIVATE visibility)
install(TARGETS visibility_bindings
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

add_library(mtvg SHARED
  src/mtvg.cpp
  src/geometry_utils.cpp
)
target_link_libraries(mtvg PUBLIC visibility OpenMP::OpenMP_CXX pybind11::module pybind11::lto)

pybind11_add_module(dag_dfs_bindings
  src/mt_vrp_o_dag_dfs.cpp
  src/bind_dag_dfs.cpp
)
target_link_libraries(dag_dfs_bindings PRIVATE OpenMP::OpenMP_CXX mtvg)
install(TARGETS dag_dfs_bindings
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

pybind11_add_module(mtvg_bindings
  src/mtvg.cpp
  src/bind_mtvg.cpp
)
target_link_libraries(mtvg_bindings PRIVATE OpenMP::OpenMP_CXX mtvg)
install(TARGETS mtvg_bindings
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

pybind11_add_module(raycast
  src/raycast.cpp
  src/bind_raycast.cpp
)
install(TARGETS raycast
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

add_library(min_dist_mt_seq_planner SHARED
  src/sft_linear.cpp
  src/fixed_mt_seq_label.cpp
  src/path_unfolding_label.cpp
  src/gurobi_socp_solver.cpp
  src/raycast.cpp

  src/fixed_mt_seq_box_label.cpp
  src/min_dist_mt_seq_planner_box_gcs.cpp
  src/convex_set.cpp
  src/geometry_utils.cpp

  src/target_window_segmentation.cpp

  src/polyanya_wrapper.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/structs/mesh.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers/geometry.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers/timer.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers/scenario.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/search/expansion.cpp
  $ENV{HOME}/polyanya/anyangle/polyanya/search/searchinstance.cpp
)
target_include_directories(min_dist_mt_seq_planner PUBLIC
  $ENV{HOME}/polyanya/anyangle/polyanya/structs
  $ENV{HOME}/polyanya/anyangle/polyanya/helpers
  $ENV{HOME}/polyanya/anyangle/polyanya/search
)
target_link_directories(min_dist_mt_seq_planner PRIVATE /$ENV{HOME}/gurobi1203/linux64/lib/)
target_link_libraries(min_dist_mt_seq_planner PRIVATE OpenMP::OpenMP_CXX mtvg gurobi120)

pybind11_add_module(min_dist_mt_seq_planner_bindings
  src/bind_min_dist_mt_seq_planner.cpp
  src/target_window_segmentation.cpp
  src/min_dist_mt_seq_planner_box_gcs.cpp
)
target_link_directories(min_dist_mt_seq_planner_bindings PRIVATE /$ENV{HOME}/gurobi1203/linux64/lib/)
target_link_libraries(min_dist_mt_seq_planner_bindings PRIVATE min_dist_mt_seq_planner)
install(TARGETS min_dist_mt_seq_planner_bindings
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

pybind11_add_module(fast_targets_pricing_solver_bindings
  src/bind_fast_targets_pricing_solver.cpp
  src/fast_targets_pricing_solver.cpp
  src/fast_target_label.cpp
  src/partial_tour_tree.cpp
)
target_link_libraries(fast_targets_pricing_solver_bindings PRIVATE OpenMP::OpenMP_CXX min_dist_mt_seq_planner)
install(TARGETS fast_targets_pricing_solver_bindings
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

pybind11_add_module(fast_tw_pricing_solver_bindings
  src/bind_fast_tw_pricing_solver.cpp
  src/fast_tw_pricing_solver.cpp
  src/fast_target_label.cpp
  src/partial_tour_tree.cpp
)
target_link_libraries(fast_tw_pricing_solver_bindings PRIVATE OpenMP::OpenMP_CXX min_dist_mt_seq_planner)
install(TARGETS fast_tw_pricing_solver_bindings
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

pybind11_add_module(grid_2d_astar
  src/bind_grid_2d_astar.cpp
)
install(TARGETS grid_2d_astar
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)

pybind11_add_module(mosek_wrapper
  src/mosek_wrapper.cpp
  src/bind_mosek_wrapper.cpp
)
target_link_libraries(mosek_wrapper PRIVATE ${MOSEK_LIBRARIES})
install(TARGETS mosek_wrapper
  DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}"
)
