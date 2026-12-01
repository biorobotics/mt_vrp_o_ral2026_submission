#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/fast_targets_pricing_solver.h"

namespace py = pybind11;
PYBIND11_MAKE_OPAQUE(std::vector<VectorXl>)
PYBIND11_MAKE_OPAQUE(std::vector<VectorXd>)
PYBIND11_MAKE_OPAQUE(std::vector<double>)
PYBIND11_MAKE_OPAQUE(std::vector<py::array_t<long>>)

PYBIND11_MODULE(fast_targets_pricing_solver_bindings, m) {
  py::bind_vector<std::vector<VectorXl>>(m, "VectorOfVectorXls");
  py::bind_vector<std::vector<VectorXd>>(m, "VectorOfVectorXds");
  py::bind_vector<std::vector<double>>(m, "VectorOfDoubles");
  py::bind_vector<std::vector<py::array_t<long>>>(m, "VectorOfLongArrays");

  py::class_<FastTargetsPricingSolver, std::shared_ptr<FastTargetsPricingSolver>>(m, "FastTargetsPricingSolver")
    .def(py::init<const Ref<const RowMatrixXd> &,
                  const Ref<const RowMatrixXd> &,
                  const Ref<const RowMatrixXd> &,
                  const Ref<const VectorXl> &,
                  const std::vector<py::array_t<long>> &,
                  double,
                  const Ref<const Vector2d> &,
                  double,
                  int,
                  const Ref<const VectorXd> &,
                  double,
                  std::shared_ptr<MinDistMTSeqPlannerBoxGCS>,
                  std::shared_ptr<TargetWindowSegmentation>,
                  bool,
                  std::shared_ptr<MTVG>
                 >())
    .def(py::init<const Ref<const RowMatrixXd> &,
                  const Ref<const RowMatrixXd> &,
                  const Ref<const RowMatrixXd> &,
                  const Ref<const VectorXl> &,
                  const std::vector<py::array_t<long>> &,
                  double,
                  const Ref<const Vector2d> &,
                  double,
                  int,
                  const Ref<const VectorXd> &,
                  double,
                  std::shared_ptr<MinDistMTSeqPlannerBoxGCS>,
                  std::shared_ptr<TargetWindowSegmentation>,
                  bool
                 >())
    .def("remove_target_resources", &FastTargetsPricingSolver::remove_target_resources)
    .def("add_all_target_resources", &FastTargetsPricingSolver::add_all_target_resources)
    .def("solve", &FastTargetsPricingSolver::solve)
    .def("get_dominance_check_before_push_time", &FastTargetsPricingSolver::get_dominance_check_before_push_time)
    .def("get_dominance_filter_time", &FastTargetsPricingSolver::get_dominance_filter_time)
    .def("get_efat_time", &FastTargetsPricingSolver::get_efat_time)
    .def("get_backpointer_traversal_time", &FastTargetsPricingSolver::get_backpointer_traversal_time)
    .def("get_resource_vec_population_time", &FastTargetsPricingSolver::get_resource_vec_population_time)
    .def("get_label_creation_time", &FastTargetsPricingSolver::get_label_creation_time)
    .def("get_labels_per_node_update_time", &FastTargetsPricingSolver::get_labels_per_node_update_time)
    .def("get_successor_generation_time", &FastTargetsPricingSolver::get_successor_generation_time)
    .def("get_sum_of_slowest_thread_successor_generation_times", &FastTargetsPricingSolver::get_sum_of_slowest_thread_successor_generation_times)
    .def("get_bellman_update_time", &FastTargetsPricingSolver::get_bellman_update_time)
    .def("get_open_pop_push_time", &FastTargetsPricingSolver::get_open_pop_push_time)
    .def("get_pricing_time", &FastTargetsPricingSolver::get_pricing_time)
    .def("get_initial_cand_successor_pruning_time", &FastTargetsPricingSolver::get_initial_cand_successor_pruning_time)
    .def("get_max_recorded_labels_per_node", &FastTargetsPricingSolver::get_max_recorded_labels_per_node)
    .def("get_num_expansions", &FastTargetsPricingSolver::get_num_expansions)
    .def("get_num_labels_pruned_before_accept_via_dominance", &FastTargetsPricingSolver::get_num_labels_pruned_before_accept_via_dominance)
    .def("get_num_labels_filtered_via_dominance", &FastTargetsPricingSolver::get_num_labels_filtered_via_dominance)
    .def("set_memory_limit", &FastTargetsPricingSolver::set_memory_limit)
    .def("unset_memory_limit", &FastTargetsPricingSolver::unset_memory_limit)
    .def("get_reached_memory_limit", &FastTargetsPricingSolver::get_reached_memory_limit)
    .def("get_max_memory_used", &FastTargetsPricingSolver::get_max_memory_used)
    .def("add_tour_to_tour_cost_tree", &FastTargetsPricingSolver::add_tour_to_tour_cost_tree)
    .def("set_simplify_ub_computation_because_targets_are_slow", &FastTargetsPricingSolver::set_simplify_ub_computation_because_targets_are_slow)
    ;
}
