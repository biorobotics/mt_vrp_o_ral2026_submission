#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <memory>
#include <vector>
#include <chrono>
#include <random>
#include <Eigen/Dense>
#include "mt_vrp_o/mtvg.h"

using namespace Eigen;

typedef const Ref<const Matrix<long, Dynamic, 1>> &VectorXlRef_const;
typedef const Ref<const Matrix<double, Dynamic, Dynamic, RowMajor>> &RowMatrixXdRef_const;
typedef const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &RowMatrixXbRef_const;
typedef const Ref<const Matrix<long, Dynamic, Dynamic, RowMajor>> &RowMatrixXlRef_const;
typedef Matrix<bool, Dynamic, Dynamic> MatrixXb;
typedef Matrix<bool, Dynamic, 1> VectorXb;
typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<double, Dynamic, Dynamic, RowMajor> RowMatrixXd;

template <typename T>
std::vector<size_t> sort_indexes(const std::vector<T> &v) {

  // initialize original index locations
  std::vector<size_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), 0);

  // sort indexes based on comparing values in v
  // using std::stable_sort instead of std::sort
  // to avoid unnecessary index re-orderings
  // when v contains elements of equal values
  std::stable_sort(idx.begin(), idx.end(),
       [&v](size_t i1, size_t i2) {return v[i1] < v[i2];});

  return idx;
}

// Taken from https://jimmy-shen.medium.com/stl-map-unordered-map-with-a-vector-for-the-key-f30e5f670bae#:~:text=unordered_map%20uses%20vector%20as%20the%20key&text=You%20can%20use%20the%20following,make%20the%20best%20of%20STL.&text=%7D%3B,so%20that%20collisions%20are%20minimized
struct key_hash {
  int operator()(const VectorXi &k) const {
    int hash = k.size();
    for(int i = 0; i < k.size(); ++i) {
      hash ^= k(i) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};

double sft_linear(Ref<Vector2d> next_pos, const Ref<const Vector2d> &pos, double t, double tw_start, double tw_end, double vmax, const Ref<const Vector2d> &target_p0, const Ref<const Vector2d> &target_vel);

namespace py = pybind11;

struct MTVRPODFSNode { 
  MTVRPODFSNode(std::shared_ptr<MTVRPODFSNode> parent, 
                                     double final_time,
                                     const Ref<const Vector2d> &final_pos,
                                     int final_tw_idx,
                                     int final_agent_idx,
                                     double remaining_capacity,
                                     const Ref<const VectorXl> &tw_to_target_ptr,
                                     int num_targets = 0) : parent(parent), 
                                                            final_time(final_time),
                                                            final_pos(final_pos),
                                                            final_tw_idx(final_tw_idx),
                                                            final_agent_idx(final_agent_idx),
                                                            remaining_capacity(remaining_capacity) {
    if (parent != nullptr) {
      visited_targets = parent->visited_targets;
      num_targets = visited_targets.size();
      if (final_tw_idx != tw_to_target_ptr.size()) {
        visited_targets(tw_to_target_ptr(final_tw_idx)) = true;
      }
    } else {
      if (num_targets == 0) {
        throw std::runtime_error("num_targets can't be zero if parent == nullptr");
      }
      visited_targets = VectorXb::Zero(num_targets);
    }
    num_targets = visited_targets.size();
    key = VectorXi::Zero(num_targets + 2);
    key.head(num_targets) = visited_targets.cast<int>();
    key(num_targets) = final_tw_idx;
    key(num_targets + 1) = final_agent_idx;
  }

  std::shared_ptr<MTVRPODFSNode> parent;
  VectorXb visited_targets;
  double final_time;
  Vector2d final_pos;
  int final_tw_idx;
  int final_agent_idx;
  double remaining_capacity;
  VectorXi key;
};


typedef std::shared_ptr<MTVRPODFSNode> MTVRPODFSNodePtr;

// num_tw in tw_seq indicates the end of one agent's tour, and we make tw_seq[0] = num_tw. So there should be 1 + num_targets + num_agents elements. Same deal with time_seq
VectorXd mt_vrp_o_dag_dfs(Ref<VectorXl> tw_seq, Ref<VectorXd> time_seq, const Ref<const RowMatrixXd> &tws, double vmax, const Ref<const RowMatrixXd> &start_positions, double t0, int num_threads, bool do_prune, bool do_sort, double time_limit, const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, RowMatrixXbRef_const allowed_edge_mat, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MTVG> mtvg);
