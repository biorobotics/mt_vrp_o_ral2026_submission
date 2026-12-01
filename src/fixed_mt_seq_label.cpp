#include "mt_vrp_o/fixed_mt_seq_label.h"

FixedMTSeqLabel::FixedMTSeqLabel(int next_tw_seq_idx, int node_idx, std::shared_ptr<FixedMTSeqLabel> backpointer, double f_val, double min_dist, double dist_ub, const Ref<const Vector2d> &dist_ub_pos, double min_time, const Ref<const Vector2d> &min_time_pos, double min_time_dist, const Ref<const Vector2d> &this_tw_visible_interval, const Ref<const Vector2d> &prev_tw_visible_interval) : next_tw_seq_idx(next_tw_seq_idx),
                                                                         node_idx(node_idx),
                                                                         backpointer(backpointer),
                                                                         f_val(f_val),
                                                                         min_dist(min_dist),
                                                                         dist_ub(dist_ub),
                                                                         dist_ub_pos(dist_ub_pos),
                                                                         min_time(min_time),
                                                                         min_time_pos(min_time_pos),
                                                                         min_time_dist(min_time_dist),
                                                                         this_tw_visible_interval(this_tw_visible_interval),
                                                                         prev_tw_visible_interval(prev_tw_visible_interval),
                                                                         prune_upon_expansion(false) {
}
