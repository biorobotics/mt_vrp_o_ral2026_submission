#include "mt_vrp_o/fast_target_label.h"

FastTargetLabel::FastTargetLabel() {
}

FastTargetLabel::FastTargetLabel(int node_idx, std::shared_ptr<FastTargetLabel> backpointer, double depleted_capacity, double accumulated_dual_cost, const std::vector<bool> &target_resource_vec, const Ref<const VectorXd> &reduced_cost_lb_per_segment, const Ref<const VectorXd> &reduced_cost_ub_per_segment, PartialTourTreeNodePtr ptt_ptr, double earliest_arrival_time, int tw_idx_at_earliest_arrival_time) : node_idx(node_idx),
                                                                                                 backpointer(backpointer),
                                                                                                 depleted_capacity(depleted_capacity),
                                                                                                 accumulated_dual_cost(accumulated_dual_cost),
                                                                                                 target_resource_vec(target_resource_vec),
                                                                                                 reduced_cost_lb_per_segment(reduced_cost_lb_per_segment),
                                                                                                 reduced_cost_ub_per_segment(reduced_cost_ub_per_segment),
                                                                                                 reduced_cost_lb(reduced_cost_lb_per_segment.size() ? reduced_cost_lb_per_segment.minCoeff() : 0.),
                                                                                                 prune_upon_expansion(false),
                                                                                                 ptt_ptr(ptt_ptr),
                                                                                                 earliest_arrival_time(earliest_arrival_time),
                                                                                                 tw_idx_at_earliest_arrival_time(tw_idx_at_earliest_arrival_time),
                                                                                                 partial_dominance_mask(0) {
}

// https://stackoverflow.com/questions/4115279/most-efficient-way-of-erasing-deleting-multiple-stdvector-elements-while-retai
void delete_labels(std::vector<FastTargetLabelPtr> &labels, const std::vector<bool> &removal_mask) {
  if (labels.size() != removal_mask.size()) {
    throw std::runtime_error("labels.size() != removal_mask.size()");
  }

  int last = 0;
  for(int i=0; i<labels.size(); ++i, ++last)
  {
     while(i < labels.size() && removal_mask[i])
        ++i;
     if(i >= labels.size()) break;

     // At this point, either removal_mask[last] or labels[last] was moved to a lower position
     labels[last] = labels[i];
  }

  labels.resize(last);
}
