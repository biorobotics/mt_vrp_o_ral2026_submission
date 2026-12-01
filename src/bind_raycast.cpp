#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/raycast.h"

namespace py = pybind11;

PYBIND11_MODULE(raycast, m) {
  m.def("raycast", &raycast);
}
