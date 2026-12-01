#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/fixed_sequence_gradient_based_planner.h"

namespace py = pybind11;
PYBIND11_MAKE_OPAQUE(std::vector<py::array_t<long>>)

PYBIND11_MODULE(fixed_sequence_gradient_based_planner_bindings, m) {
  py::class_<FixedSequenceGradientBasedPlanner, std::shared_ptr<FixedSequenceGradientBasedPlanner>>(m, "FixedSequenceGradientBasedPlanner")
    .def(py::init<int,
                  double,        
                  double,
                  const Ref<const Vector2d> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const std::vector<py::array_t<long>> &,
                  const Ref<const VectorXl>&,
                  std::shared_ptr<MTVG>,
                  std::shared_ptr<PointToPointVgraphPlanner>>())
    .def("solve_target_seq_min_time", &FixedSequenceGradientBasedPlanner::solve_target_seq_min_time)
    .def("solve_target_seq_min_dist", &FixedSequenceGradientBasedPlanner::solve_target_seq_min_dist)
    ;

  py::bind_vector<std::vector<py::array_t<long>>>(m, "VectorOfLongArrays");
}
