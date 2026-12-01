#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <Eigen/Dense>
#include <memory>

#include "mt_vrp_o/mtvg.h"
#include "mt_vrp_o/point_to_point_vgraph_planner.h"

using namespace Eigen;
namespace py = pybind11;

typedef Matrix<double, 1, 1> Vector1d;
typedef Matrix<long, 2, 1> Vector2l;
typedef Matrix<long, 3, 1> Vector3l;
typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<bool, Dynamic, Dynamic, RowMajor> RowMatrixXb;

class FixedSequenceGradientBasedPlanner {
  public:
    FixedSequenceGradientBasedPlanner(int num_threads,
                                      double vmax,
                                      double t0,
                                      const Ref<const Vector2d> &depot_pos,
                                      const Ref<const MatrixXd> &tws,
                                      const Ref<const MatrixXd> &tw_p0,
                                      const Ref<const MatrixXd> &tw_vels,
                                      const std::vector<py::array_t<long>> &target_to_tw_ptr,
                                      const Ref<const VectorXl> &tw_to_target_ptr,
                                      std::shared_ptr<MTVG> mtvg,
                                      std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner);

    double solve_target_seq_min_time(Ref<VectorXd> time_seq, const Ref<const VectorXl> &target_seq, double time_limit);

    double solve_target_seq_min_dist(Ref<VectorXd> time_seq, Ref<VectorXl> tw_seq, const Ref<const VectorXl> &target_seq, double time_limit);

  private:
    int num_threads;

    double vmax;
    double t0;
    Vector2d depot_pos;
    MatrixXd tws;
    MatrixXd tw_p0;
    MatrixXd tw_vels;
    VectorXl tw_to_target_ptr;
    int num_tw;
    std::shared_ptr<MTVG> mtvg;
    std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner;
    int dim_q;
    std::vector<VectorXi> target_to_tw_ptr;
    int num_targets;
};
