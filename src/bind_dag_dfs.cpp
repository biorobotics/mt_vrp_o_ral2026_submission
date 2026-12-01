#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/mt_vrp_o_dag_dfs.h"

namespace py = pybind11;

PYBIND11_MODULE(dag_dfs_bindings, m) {
  py::bind_vector<std::vector<py::array_t<long>>>(m, "VectorOfLongArrays");
  m.def("mt_vrp_o_dag_dfs", &mt_vrp_o_dag_dfs);
}
