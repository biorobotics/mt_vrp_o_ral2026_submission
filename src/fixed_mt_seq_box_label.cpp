#include "mt_vrp_o/fixed_mt_seq_box_label.h"

FixedMTSeqBoxLabel::FixedMTSeqBoxLabel(int next_tw_seq_idx, int node_idx, std::shared_ptr<FixedMTSeqBoxLabel> backpointer, double f_val, double min_dist, double max_opt_dist, double min_time, double max_opt_time) : next_tw_seq_idx(next_tw_seq_idx),
                                                                                                                      node_idx(node_idx),
                                                                                                                      backpointer(backpointer),
                                                                                                                      f_val(f_val),
                                                                                                                      min_dist(min_dist),
                                                                                                                      max_opt_dist(max_opt_dist),
                                                                                                                      min_time(min_time),
                                                                                                                      max_opt_time(max_opt_time),
                                                                                                                      prune_upon_expansion(false) {
}
