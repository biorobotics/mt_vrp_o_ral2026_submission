#include "mt_vrp_o/fixed_sequence_gradient_based_planner.h"
#include "mt_vrp_o/fixed_sequence_nlp.h"
#include <omp.h>
#include <queue>
#include <chrono>
#include <iostream>

FixedSequenceGradientBasedPlanner::FixedSequenceGradientBasedPlanner(int num_threads,
                                                                     double vmax,
                                                                     double t0,
                                                                     const Ref<const Vector2d> &depot_pos,
                                                                     const Ref<const MatrixXd> &tws,
                                                                     const Ref<const MatrixXd> &tw_p0,
                                                                     const Ref<const MatrixXd> &tw_vels,
                                                                     const std::vector<py::array_t<long>> &target_to_tw_ptr,
                                                                     const Ref<const VectorXl> &tw_to_target_ptr,
                                                                     std::shared_ptr<MTVG> mtvg,
                                                                     std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner): num_threads(num_threads),
                                                                                vmax(vmax),
                                                                                t0(t0),
                                                                                depot_pos(depot_pos),
                                                                                tws(tws),
                                                                                tw_p0(tw_p0),
                                                                                tw_vels(tw_vels),
                                                                                tw_to_target_ptr(tw_to_target_ptr),
                                                                                num_tw(tws.rows()),
                                                                                mtvg(mtvg),
                                                                                point_to_point_planner(point_to_point_planner) {
  dim_q = 2;

  num_targets = target_to_tw_ptr.size();
  this->target_to_tw_ptr.resize(num_targets);
  for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
    auto ptr = target_to_tw_ptr[target_idx].unchecked<1>();
    this->target_to_tw_ptr[target_idx].resize(ptr.size());
    for (int local_tw_idx = 0; local_tw_idx < ptr.size(); ++local_tw_idx) {
      this->target_to_tw_ptr[target_idx](local_tw_idx) = ptr(local_tw_idx);
      if (local_tw_idx != 0 && tws(ptr(local_tw_idx), 0) <= tws(ptr(local_tw_idx - 1), 0)) {
        throw std::runtime_error("local_tw_idx != 0 && tws(ptr(local_tw_idx), 0) <= tws(ptr(local_tw_idx - 1), 0)");
      }
    }
  }
}

double FixedSequenceGradientBasedPlanner::solve_target_seq_min_time(Ref<VectorXd> time_seq, const Ref<const VectorXl> &target_seq, double time_limit) {
  if (target_seq[0] != num_targets) {
    throw std::runtime_error("target_seq[0] != num_targets");
  }
  if (target_seq[target_seq.size() - 1] != num_targets) {
    throw std::runtime_error("target_seq.back() != num_targets");
  }
  if (time_seq.size() != target_seq.size()) {
    throw std::runtime_error("time_seq.size() != target_seq.size()");
  }

  Vector2d pos = depot_pos;
  time_seq[0] = t0;
  int prev_tw_idx = num_tw;
  for (int seq_idx = 1; seq_idx < target_seq.size(); ++seq_idx) {
    std::vector<double> dummy_time_seq;
    std::vector<Vector2d> dummy_pos_seq;
    int target_idx = target_seq[seq_idx];
    int tw_idx = -1;
    if (target_idx == num_targets) {
      tw_idx = num_tw;
      time_seq[seq_idx] = mtvg->find_efat(dummy_time_seq, dummy_pos_seq, time_seq[seq_idx - 1], prev_tw_idx, tw_idx, true, false);
      if (std::isinf(time_seq[seq_idx])) {
        throw std::runtime_error("Infinite efat when going to depot");
      }
    } else {
      for (int local_tw_idx = 0; local_tw_idx < target_to_tw_ptr[target_idx].size(); ++local_tw_idx) {
        tw_idx = target_to_tw_ptr[target_idx][local_tw_idx];
        time_seq[seq_idx] = mtvg->find_efat(dummy_time_seq, dummy_pos_seq, time_seq[seq_idx - 1], prev_tw_idx, tw_idx, true, false);
        if (std::isfinite(time_seq[seq_idx])) {
          break;
        }
      }
      if (std::isinf(time_seq[seq_idx])) {
        // Sequence is infeasible
        return std::numeric_limits<double>::infinity();
      }
    }
    prev_tw_idx = tw_idx;
  }
  return time_seq[time_seq.size() - 1];
}

double FixedSequenceGradientBasedPlanner::solve_target_seq_min_dist(Ref<VectorXd> time_seq, Ref<VectorXl> tw_seq, const Ref<const VectorXl> &target_seq, double time_limit) {
  if (target_seq[0] != num_targets) {
    throw std::runtime_error("target_seq[0] != num_targets");
  }
  if (target_seq[target_seq.size() - 1] != num_targets) {
    throw std::runtime_error("target_seq.back() != num_targets");
  }
  if (time_seq.size() != target_seq.size()) {
    throw std::runtime_error("time_seq.size() != target_seq.size()");
  }

  // Optimize interception times
  // int print_level = 5;
  int print_level = 0;
  FixedSequenceNLPSolver solver(point_to_point_planner, t0, depot_pos, tws, tw_p0, tw_vels, target_to_tw_ptr, target_seq, vmax, print_level);
  solver.set_warm_start(time_seq.segment(1, time_seq.size() - 2));
  bool restoration_invoked = false;
  bool restoration_failed  = false;
  double cost = solver.solve(time_seq, restoration_invoked, restoration_failed);
  if (std::isinf(cost)) {
    throw std::runtime_error("std::isinf(cost)");
  }
  tw_seq[0] = num_tw;
  tw_seq[target_seq.size() - 1] = num_tw;
  for (int seq_idx = 1; seq_idx < target_seq.size() - 1; ++seq_idx) {
    int target_idx = target_seq[seq_idx];
    double t = time_seq[seq_idx];
    bool found = false;
    int last_local_tw_idx = target_to_tw_ptr[target_idx].size() - 1;
    if (t < tws(target_to_tw_ptr[target_idx][0], 0) && t >= tws(target_to_tw_ptr[target_idx][0], 0) - 1e-4) {
      tw_seq[seq_idx] = target_to_tw_ptr[target_idx][0];
      found = true;
    } else if (t > tws(target_to_tw_ptr[target_idx][last_local_tw_idx], 1) && t <= tws(target_to_tw_ptr[target_idx][last_local_tw_idx], 1) + 1e-4) {
      tw_seq[seq_idx] = target_to_tw_ptr[target_idx][last_local_tw_idx];
      found = true;
    } else {
      for (int local_tw_idx = 0; local_tw_idx <= last_local_tw_idx; ++local_tw_idx) {
        int tw_idx = target_to_tw_ptr[target_idx][local_tw_idx];
        if (tws(tw_idx, 0) <= t && t <= tws(tw_idx, 1)) {
          tw_seq[seq_idx] = tw_idx;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      throw std::runtime_error("!found");
    }
  }
  return cost;
}
