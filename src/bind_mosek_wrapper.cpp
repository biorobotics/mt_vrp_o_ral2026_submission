#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/mosek_wrapper.h"

namespace py = pybind11;

PYBIND11_MODULE(mosek_wrapper, m) {
  m.def("mosek_solve_socp", &mosek_solve_socp);
  m.def("mosek_solve_misocp", &mosek_solve_misocp);
}
