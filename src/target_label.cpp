#include "mt_vrp_o/target_label.h"

TargetLabel::TargetLabel() {
}

TargetLabel::TargetLabel(int node_idx, int tw_idx_at_earliest_arrival_time, std::shared_ptr<TargetLabel> backpointer, double arrival_time_lb, double depleted_capacity, double accumulated_dual_cost, const std::vector<bool> &target_resource_vec, const Ref<const VectorXd> &reduced_cost_ub_per_segment_start, const Ref<const VectorXd> &reduced_cost_lb_per_segment, const Ref<const VectorXd> &reduced_cost_ub_per_segment, double min_time_dist) : node_idx(node_idx),
                                                                  tw_idx_at_earliest_arrival_time(tw_idx_at_earliest_arrival_time),
                                                                  backpointer(backpointer),
                                                                  arrival_time_lb(arrival_time_lb),
                                                                  depleted_capacity(depleted_capacity),
                                                                  accumulated_dual_cost(accumulated_dual_cost),
                                                                  target_resource_vec(target_resource_vec),
                                                                  reduced_cost_ub_per_segment_start(reduced_cost_ub_per_segment_start),
                                                                  reduced_cost_lb_per_segment(reduced_cost_lb_per_segment),
                                                                  reduced_cost_ub_per_segment(reduced_cost_ub_per_segment),
                                                                  reduced_cost_lb(reduced_cost_lb_per_segment.size() ? reduced_cost_lb_per_segment.minCoeff() : 0.),
                                                                  min_time_dist(min_time_dist),
                                                                  prune_upon_expansion(false) {
}

// https://stackoverflow.com/questions/4115279/most-efficient-way-of-erasing-deleting-multiple-stdvector-elements-while-retai
void delete_labels(std::vector<TargetLabelPtr> &labels, const std::vector<bool> &removal_mask) {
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
