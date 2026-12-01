#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl_bind.h>
#include "mt_vrp_o/visibility_wrapper.h"
#include "mt_vrp_o/cgal_visibility_example.h"
#include "mt_vrp_o/point_to_point_vgraph_planner.h"
#include "mt_vrp_o/several_point_to_point_vgraph_planners.h"

namespace py = pybind11;

PYBIND11_MAKE_OPAQUE(std::vector<Vector2d>)

PYBIND11_MODULE(visibility_bindings, m) {
  py::bind_vector<std::vector<Vector2d>>(m, "VectorOfVector2ds");

  m.def("cgal_visibility_example", &cgal_visibility_example);
  py::class_<VisibilityWrapper, std::shared_ptr<VisibilityWrapper>>(m, "VisibilityWrapper")
    .def(py::init<Ref<Matrix<double, Dynamic, Dynamic, RowMajor>>, Ref<Matrix<double, Dynamic, Dynamic, RowMajor>>, Ref<VectorXl>>())
    .def("visibility_polygon", &VisibilityWrapper::visibility_polygon)
    .def("visibility_polygon_interior", &VisibilityWrapper::visibility_polygon_interior)
    .def("point_in_obstacle", &VisibilityWrapper::point_in_obstacle)
    ;

  py::class_<PointToPointVgraphPlanner, std::shared_ptr<PointToPointVgraphPlanner>>(m, "PointToPointVgraphPlanner")
    .def(py::init<const Ref<const VectorXl> &, const Ref<const VectorXl> &, const Ref<const VectorXd> &, const Ref<const MatrixXd> &, std::shared_ptr<VisibilityWrapper>>())
    .def("plan", &PointToPointVgraphPlanner::plan)
    .def("plan_and_get_pos_seq", &PointToPointVgraphPlanner::plan_and_get_pos_seq)
    .def("plan_and_make_sure_graph_is_same_before_and_after", &PointToPointVgraphPlanner::plan_and_make_sure_graph_is_same_before_and_after)
    ;

  py::class_<SeveralPointToPointVgraphPlanners, std::shared_ptr<SeveralPointToPointVgraphPlanners>>(m, "SeveralPointToPointVgraphPlanners")
    .def(py::init<const Ref<const VectorXl> &, const Ref<const VectorXl> &, const Ref<const VectorXd> &, const Ref<const MatrixXd> &, std::shared_ptr<VisibilityWrapper>, int>())
    .def("get_distance_matrix", &SeveralPointToPointVgraphPlanners::get_distance_matrix)
    .def("get_planner", &SeveralPointToPointVgraphPlanners::get_planner)
    ;
}
