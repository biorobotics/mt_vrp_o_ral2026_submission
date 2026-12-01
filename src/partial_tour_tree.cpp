#include "mt_vrp_o/partial_tour_tree.h"

PartialTourTreeNode::PartialTourTreeNode(int node_idx, const Ref<const VectorXd> &cost_lb_per_segment, const Ref<const VectorXd> &cost_ub_per_segment_start, const Ref<const VectorXd> &cost_ub_per_segment) : node_idx(node_idx), cost_lb_per_segment(cost_lb_per_segment), cost_ub_per_segment_start(cost_ub_per_segment_start), cost_ub_per_segment(cost_ub_per_segment), cost_lb(cost_lb_per_segment.minCoeff()) {}
