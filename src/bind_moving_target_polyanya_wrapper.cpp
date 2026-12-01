#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/moving_target_polyanya_wrapper.h"

namespace py = pybind11;

PYBIND11_MODULE(moving_target_polyanya_wrapper, m) {
  py::class_<MTPolyanyaWrapper>(m, "MTPolyanyaWrapper")
    .def(py::init<const std::string&, const std::string&>())
    .def("shortest_path", &MTPolyanyaWrapper::shortest_path)
    ;
}
