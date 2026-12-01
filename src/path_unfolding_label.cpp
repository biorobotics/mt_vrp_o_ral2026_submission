#include "mt_vrp_o/path_unfolding_label.h"

PathUnfoldingLabel::PathUnfoldingLabel(int next_tw_seq_idx, int node_idx, std::shared_ptr<PathUnfoldingLabel> backpointer, double f_val, double g_val) : next_tw_seq_idx(next_tw_seq_idx),
                                                                                                                                                         node_idx(node_idx),
                                                                                                                                                         backpointer(backpointer),
                                                                                                                                                         f_val(f_val),
                                                                                                                                                         g_val(g_val) {
}
