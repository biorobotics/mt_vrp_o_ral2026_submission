#pragma once
#include <Eigen/Dense>
#include <memory>

using namespace Eigen;

class PartialTourTreeNode {
  public:
    PartialTourTreeNode(int node_idx, const Ref<const VectorXd> &cost_lb_per_segment, const Ref<const VectorXd> &cost_ub_per_segment_start, const Ref<const VectorXd> &cost_ub_per_segment);
    int node_idx;
    VectorXd cost_lb_per_segment;
    VectorXd cost_ub_per_segment_start;
    VectorXd cost_ub_per_segment;
    double cost_lb;
    std::vector<std::shared_ptr<PartialTourTreeNode>> successors;
};

typedef std::shared_ptr<PartialTourTreeNode> PartialTourTreeNodePtr;
