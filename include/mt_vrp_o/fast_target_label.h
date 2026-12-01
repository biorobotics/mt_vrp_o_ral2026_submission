#pragma once
#include  <vector>
#include  <numeric>
#include  <algorithm>
#include  <memory>
#include  <stdexcept>
#include <Eigen/Dense>
#include "mt_vrp_o/partial_tour_tree.h"

using namespace Eigen;

class FastTargetLabel {
  public:
    FastTargetLabel();
    FastTargetLabel(int node_idx, std::shared_ptr<FastTargetLabel> backpointer, double depleted_capacity, double accumulated_dual_cost, const std::vector<bool> &target_resource_vec, const Ref<const VectorXd> &reduced_cost_lb_per_segment, const Ref<const VectorXd> &reduced_cost_ub_per_segment, PartialTourTreeNodePtr ptt_ptr, double earliest_arrival_time, int tw_idx_at_earliest_arrival_time);
    int node_idx;
    std::shared_ptr<FastTargetLabel> backpointer;
    double depleted_capacity;
    double accumulated_dual_cost;
    std::vector<bool> target_resource_vec;
    VectorXd reduced_cost_lb_per_segment;
    VectorXd reduced_cost_ub_per_segment;
    double reduced_cost_lb;
    bool prune_upon_expansion;
    PartialTourTreeNodePtr ptt_ptr;
    double earliest_arrival_time;
    int tw_idx_at_earliest_arrival_time;
    Matrix<bool, Dynamic, 1> partial_dominance_mask;
};

typedef std::shared_ptr<FastTargetLabel> FastTargetLabelPtr;

struct compare_target_label_ptrs {
  bool operator() (FastTargetLabelPtr elem1,
                   FastTargetLabelPtr elem2) {
    if (elem2->earliest_arrival_time < elem1->earliest_arrival_time) {
      return true;
    }
    if (elem2->earliest_arrival_time > elem1->earliest_arrival_time) {
      return false;
    }

    if (elem2->depleted_capacity < elem1->depleted_capacity) {
      return true;
    }

    if (elem2->depleted_capacity > elem1->depleted_capacity) {
      return false;
    }

    if (elem2->reduced_cost_lb < elem1->reduced_cost_lb) {
      return true;
    }
    return false;
  }
};

void delete_labels(std::vector<FastTargetLabelPtr> &labels, const std::vector<bool> &removal_mask);
