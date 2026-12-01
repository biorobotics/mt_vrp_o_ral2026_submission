#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/mtvg.h"

namespace py = pybind11;
PYBIND11_MAKE_OPAQUE(std::vector<py::array_t<double>>)
PYBIND11_MAKE_OPAQUE(std::vector<py::array_t<long>>)
PYBIND11_MAKE_OPAQUE(std::vector<double>)
PYBIND11_MAKE_OPAQUE(std::vector<Vector2d>)

PYBIND11_MODULE(mtvg_bindings, m) {
  py::class_<MTVG, std::shared_ptr<MTVG>>(m, "MTVG")
    .def(py::init<int,
                  double,        
                  int,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const VectorXl> &,
                  const Ref<const VectorXl> &,
                  const Ref<const VectorXl> &,
                  const Ref<const VectorXd> &,
                  const Ref<const MatrixXd> &,
                  const std::vector<py::array_t<double>> &,
                  const std::vector<py::array_t<long>> &,
                  const std::vector<py::array_t<double>> &,
                  std::shared_ptr<VisibilityWrapper>,
                  const Ref<const MatrixXl> &,
                  bool
                 >())
    .def(py::init<int,
                  double,        
                  int,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const MatrixXd> &,
                  const Ref<const VectorXl> &,
                  const Ref<const VectorXl> &,
                  const Ref<const VectorXl> &,
                  const Ref<const VectorXd> &,
                  const Ref<const MatrixXd> &,
                  const std::vector<py::array_t<double>> &,
                  const std::vector<py::array_t<long>> &,
                  const std::vector<py::array_t<double>> &,
                  std::shared_ptr<VisibilityWrapper>,
                  const Ref<const MatrixXl> &
                 >())
    .def("find_efat", &MTVG::find_efat)
    .def("find_lfdt", &MTVG::find_lfdt)
    .def("get_initial_efat_lfdt_time", &MTVG::get_initial_efat_lfdt_time)
    .def("compute_efat_mat", &MTVG::compute_efat_mat)
    .def("get_efat_mat", &MTVG::get_efat_mat)
    .def("get_efat_dist", &MTVG::get_efat_dist)
    .def("get_lfdt_mat", &MTVG::get_lfdt_mat)
    .def("find_min_time_trajectory_through_tw_seq", &MTVG::find_min_time_trajectory_through_tw_seq)
    .def("get_shortest_infeasible_prefix", &MTVG::get_shortest_infeasible_prefix)
    ;
  py::bind_vector<std::vector<py::array_t<double>>>(m, "VectorOfDoubleArrays");
  py::bind_vector<std::vector<py::array_t<long>>>(m, "VectorOfLongArrays");
  py::bind_vector<std::vector<double>>(m, "VectorOfDoubles");
  py::bind_vector<std::vector<Vector2d>>(m, "VectorOfVector2ds");
}
