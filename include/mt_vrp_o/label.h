#pragma once
#include  <vector>
#include  <numeric>
#include  <algorithm>
#include  <memory>
#include  <stdexcept>
#include <Eigen/Dense>

using namespace Eigen;

class Label {
  public:
    Label();
    Label(int node_idx, std::shared_ptr<Label> backpointer, double arrival_time_lb, double depleted_capacity, double accumulated_dual_cost, const std::vector<bool> &target_resource_vec, const Ref<const VectorXd> &reduced_cost_ub_per_segment_start, const Ref<const VectorXd> &reduced_cost_lb_per_segment, const Ref<const VectorXd> &reduced_cost_ub_per_segment, double min_time_dist);
    int node_idx;
    std::shared_ptr<Label> backpointer;
    double arrival_time_lb;
    double depleted_capacity;
    double accumulated_dual_cost;
    std::vector<bool> target_resource_vec;
    VectorXd reduced_cost_ub_per_segment_start;
    VectorXd reduced_cost_lb_per_segment;
    VectorXd reduced_cost_ub_per_segment;
    double reduced_cost_lb;
    double min_time_dist;
    bool prune_upon_expansion;
};

typedef std::shared_ptr<Label> LabelPtr;

struct compare_label_ptrs {
  bool operator() (LabelPtr elem1,
                   LabelPtr elem2) {
    if (elem2->arrival_time_lb < elem1->arrival_time_lb) {
      return true;
    }
    if (elem2->arrival_time_lb > elem1->arrival_time_lb) {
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

void delete_labels(std::vector<LabelPtr> &labels, const std::vector<bool> &removal_mask);
