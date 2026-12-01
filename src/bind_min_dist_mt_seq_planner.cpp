#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/min_dist_mt_seq_planner_box_gcs.h"
#include "mt_vrp_o/target_window_segmentation.h"

namespace py = pybind11;
PYBIND11_MAKE_OPAQUE(std::vector<py::array_t<double>>)
PYBIND11_MAKE_OPAQUE(std::vector<py::array_t<long>>)
PYBIND11_MAKE_OPAQUE(std::vector<double>)
PYBIND11_MAKE_OPAQUE(std::vector<int>)
PYBIND11_MAKE_OPAQUE(std::vector<Vector2d>)
PYBIND11_MAKE_OPAQUE(std::vector<VectorXd>)
PYBIND11_MAKE_OPAQUE(std::vector<MatrixXd>)
PYBIND11_MAKE_OPAQUE(std::vector<VectorXl>)

PYBIND11_MODULE(min_dist_mt_seq_planner_bindings, m) {
  py::class_<MinDistMTSeqPlannerBoxGCS, std::shared_ptr<MinDistMTSeqPlannerBoxGCS>>(m, "MinDistMTSeqPlannerBoxGCS")
    .def(py::init<int,
                  double,        
                  const Ref<const Vector2d> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const VectorXl> &,
                  const std::vector<py::array_t<double>> &,
                  const std::vector<py::array_t<long>> &,
                  bool,
                  bool,
                  bool,
                  bool,
                  bool,
                  double,
                  std::shared_ptr<TargetWindowSegmentation>,
                  std::shared_ptr<TargetWindowSegmentation>,
                  bool>())
    .def(py::init<int,
                  double,        
                  const Ref<const Vector2d> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const VectorXl> &,
                  const std::vector<py::array_t<double>> &,
                  const std::vector<py::array_t<long>> &,
                  std::shared_ptr<MTVG>,
                  bool,
                  bool,
                  bool,
                  bool,
                  bool,
                  double,
                  std::shared_ptr<TargetWindowSegmentation>,
                  std::shared_ptr<TargetWindowSegmentation>,
                  bool>())
    .def("get_tour_cost_lb", py::overload_cast<const Ref<const VectorXl>&>(&MinDistMTSeqPlannerBoxGCS::get_tour_cost_lb))
    .def("get_target_seq_cost_lb", py::overload_cast<const Ref<const VectorXl>&>(&MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_lb))
    .def("get_target_seq_cost_lb", py::overload_cast<std::vector<int>&, const Ref<const VectorXl>&, bool>(&MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_lb))
    .def("get_num_gcs_nodes", &MinDistMTSeqPlannerBoxGCS::get_num_gcs_nodes)
    .def("get_num_gcs_edges", &MinDistMTSeqPlannerBoxGCS::get_num_gcs_edges)
    .def("get_tour_cost_ub", py::overload_cast<const Ref<const VectorXl> &>(&MinDistMTSeqPlannerBoxGCS::get_tour_cost_ub))
    .def("get_tour_cost_ub", py::overload_cast<std::vector<VectorXd> &, const Ref<const VectorXl> &, bool>(&MinDistMTSeqPlannerBoxGCS::get_tour_cost_ub))
    .def("get_target_seq_cost_ub", py::overload_cast<const Ref<const VectorXl> &>(&MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_ub))
    .def("get_target_seq_cost_ub", py::overload_cast<std::vector<VectorXd> &, const Ref<const VectorXl> &, bool>(&MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_ub))
    .def("solve", &MinDistMTSeqPlannerBoxGCS::solve)
    .def("solve_via_path_unfolding", &MinDistMTSeqPlannerBoxGCS::solve_via_path_unfolding)
    .def("set_triplet_costs", &MinDistMTSeqPlannerBoxGCS::set_triplet_costs)
    .def("solve_target_seq", &MinDistMTSeqPlannerBoxGCS::solve_target_seq)
    .def("get_successor_generation_time", &MinDistMTSeqPlannerBoxGCS::get_successor_generation_time)
    .def("get_sum_of_slowest_thread_successor_generation_times", &MinDistMTSeqPlannerBoxGCS::get_sum_of_slowest_thread_successor_generation_times)
    .def("get_dominance_operations_time", &MinDistMTSeqPlannerBoxGCS::get_dominance_operations_time)
    .def("get_socp_sparse_matrix_setup_time", &MinDistMTSeqPlannerBoxGCS::get_socp_sparse_matrix_setup_time)
    .def("get_socp_gurobi_setup_time", &MinDistMTSeqPlannerBoxGCS::get_socp_gurobi_setup_time)
    .def("get_socp_solve_time", &MinDistMTSeqPlannerBoxGCS::get_socp_solve_time)
    .def("get_total_solve_time", &MinDistMTSeqPlannerBoxGCS::get_total_solve_time)
    .def("get_lb_ub_search_time", &MinDistMTSeqPlannerBoxGCS::get_lb_ub_search_time)
    .def("get_num_expansions", &MinDistMTSeqPlannerBoxGCS::get_num_expansions)
    .def("get_num_f_vals_computed_per_call", &MinDistMTSeqPlannerBoxGCS::get_num_f_vals_computed_per_call)
    .def("get_num_expansions_per_call", &MinDistMTSeqPlannerBoxGCS::get_num_expansions_per_call)
    .def("get_refine_bounds", &MinDistMTSeqPlannerBoxGCS::get_refine_bounds)
    .def("get_target_seq_cost_lb_with_additional_time_windows", &MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_lb_with_additional_time_windows)
    .def("get_costs_to_go_for_target_seq", &MinDistMTSeqPlannerBoxGCS::get_costs_to_go_for_target_seq)
    .def("get_costs_to_go_for_tw_seq", py::overload_cast<std::vector<VectorXd> &, std::vector<MatrixXd> &, const Ref<const VectorXl> &, std::vector<VectorXd> &, std::vector<MatrixXd> &, bool, bool>(&MinDistMTSeqPlannerBoxGCS::get_costs_to_go_for_tw_seq))
    .def("get_heuristic_fitting_time", &MinDistMTSeqPlannerBoxGCS::get_heuristic_fitting_time)
    .def("get_adj_mat", &MinDistMTSeqPlannerBoxGCS::get_adj_mat)
    .def("get_tw_gcs_node_indices", &MinDistMTSeqPlannerBoxGCS::get_tw_gcs_node_indices)
    .def("get_depot_gcs_node_idx", &MinDistMTSeqPlannerBoxGCS::get_depot_gcs_node_idx)
    .def("get_box_gcs_node_indices", &MinDistMTSeqPlannerBoxGCS::get_box_gcs_node_indices)
    .def("set_lbg_dist_mat", &MinDistMTSeqPlannerBoxGCS::set_lbg_dist_mat)
    ;

  py::bind_vector<std::vector<py::array_t<double>>>(m, "VectorOfDoubleArrays");
  py::bind_vector<std::vector<py::array_t<long>>>(m, "VectorOfLongArrays");
  py::bind_vector<std::vector<double>>(m, "VectorOfDoubles");
  py::bind_vector<std::vector<int>>(m, "VectorOfInts");
  py::bind_vector<std::vector<Vector2d>>(m, "VectorOfVector2ds");
  py::bind_vector<std::vector<VectorXd>>(m, "VectorOfVectorXds");
  py::bind_vector<std::vector<MatrixXd>>(m, "VectorOfMatrixXds");
  py::bind_vector<std::vector<VectorXl>>(m, "VectorOfVectorXls");

  py::class_<TargetWindowSegmentation, std::shared_ptr<TargetWindowSegmentation>>(m, "TargetWindowSegmentation")
    .def(py::init<const Ref<const RowMatrixXd> &, const Ref<const RowMatrixXd> &, const Ref<const RowMatrixXd> &, const Ref<const VectorXl> &, const std::vector<py::array_t<long>> &, const Ref<const Vector2d> &, double, int, const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &, const std::string &, const std::string &, int , const Ref<const Vector2d> &, double, double, double, bool, bool>())
    .def(py::init<const Ref<const RowMatrixXd> &, const Ref<const RowMatrixXd> &, const Ref<const RowMatrixXd> &, const Ref<const VectorXl> &, const std::vector<py::array_t<long>> &, const Ref<const Vector2d> &, double, int, const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &, const std::string &, const std::string &, int , const Ref<const Vector2d> &, double, double, double, bool, bool, bool>())
    .def(py::init<const TargetWindowSegmentation&>())
    .def("get_segment_starts", &TargetWindowSegmentation::get_segment_starts)
    .def("get_segment_end_times", &TargetWindowSegmentation::get_segment_end_times)
    .def("get_depot_segment_idx", &TargetWindowSegmentation::get_depot_segment_idx)
    .def("get_segment_to_tw_ptr", &TargetWindowSegmentation::get_segment_to_tw_ptr)
    .def("get_efat_mat", &TargetWindowSegmentation::get_efat_mat)
    .def("get_lfdt_mat", &TargetWindowSegmentation::get_lfdt_mat)
    .def("set_cost_lb_mat", &TargetWindowSegmentation::set_cost_lb_mat)
    .def("get_cost_lb_mat", &TargetWindowSegmentation::get_cost_lb_mat)
    .def("get_segment_start_cost_mat", &TargetWindowSegmentation::get_segment_start_cost_mat)
    .def("get_segment_start_dist_mat", &TargetWindowSegmentation::get_segment_start_dist_mat)
    .def("get_segment_start_cost_mat_time", &TargetWindowSegmentation::get_segment_start_cost_mat_time)
    .def("get_segment_start_dist_mat_time", &TargetWindowSegmentation::get_segment_start_dist_mat_time)
    .def("compute_segment_start_dist_and_cost_mat", &TargetWindowSegmentation::compute_segment_start_dist_and_cost_mat)
    .def("set_segments", &TargetWindowSegmentation::set_segments)
    .def("make_segments", &TargetWindowSegmentation::make_segments)
    .def("initialize_vgraph", &TargetWindowSegmentation::initialize_vgraph)
    .def("initialize_vgraph_no_segments", &TargetWindowSegmentation::initialize_vgraph_no_segments)
    .def("compute_segment_start_vpolys_and_vgraph_node_indices", &TargetWindowSegmentation::compute_segment_start_vpolys_and_vgraph_node_indices)
    .def("initialize_vertex_locs", &TargetWindowSegmentation::initialize_vertex_locs)
    .def("compute_segment_cost_lb_mat", py::overload_cast<>(&TargetWindowSegmentation::compute_segment_cost_lb_mat))
    .def("compute_segment_cost_lb_mat_polyanya", &TargetWindowSegmentation::compute_segment_cost_lb_mat_polyanya)
    .def("get_augment_vgraph_time", &TargetWindowSegmentation::get_augment_vgraph_time)
    .def("get_segment_pairs_for_cost_lb_time", &TargetWindowSegmentation::get_segment_pairs_for_cost_lb_time)
    .def("get_segment_cost_lb_mat_time", &TargetWindowSegmentation::get_segment_cost_lb_mat_time)
    .def("get_remove_vgraph_nodes_time", &TargetWindowSegmentation::get_remove_vgraph_nodes_time)
    .def("compute_critical_times", &TargetWindowSegmentation::compute_critical_times)
    .def("compute_critical_point_segment_start_dist_mat", &TargetWindowSegmentation::compute_critical_point_segment_start_dist_mat)
    .def("get_critical_point_dist_mat_time", &TargetWindowSegmentation::get_critical_point_dist_mat_time)
    .def("get_critical_point_segment_start_dist_mat_time", &TargetWindowSegmentation::get_critical_point_segment_start_dist_mat_time)
    .def("get_refinement_time_besides_matrix_recomputation", &TargetWindowSegmentation::get_refinement_time_besides_matrix_recomputation)
    .def("get_cost_lb_mat_alloc_time", &TargetWindowSegmentation::get_cost_lb_mat_alloc_time)
    .def("get_max_polyanya_query_time", &TargetWindowSegmentation::get_max_polyanya_query_time)
    .def("refine_particular_segments", py::overload_cast<const Ref<const VectorXl> &, bool>(&TargetWindowSegmentation::refine_particular_segments))
    ;
}
