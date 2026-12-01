#pragma once
#include <Eigen/Dense>
#include <memory>

using namespace Eigen;

class FixedMTSeqBoxLabel {
  public:
    FixedMTSeqBoxLabel();
    FixedMTSeqBoxLabel(int next_tw_seq_idx, int node_idx, std::shared_ptr<FixedMTSeqBoxLabel> backpointer, double f_val, double min_dist, double max_opt_dist, double min_time, double max_opt_time);

    int next_tw_seq_idx;
    int node_idx;
    std::shared_ptr<FixedMTSeqBoxLabel> backpointer;
    double f_val;
    double min_dist;
    double max_opt_dist;
    double min_time;
    double max_opt_time;
    bool prune_upon_expansion;
};

typedef std::shared_ptr<FixedMTSeqBoxLabel> FixedMTSeqBoxLabelPtr;

struct compare_fixed_mt_seq_label_ptrs {
  bool operator() (FixedMTSeqBoxLabelPtr elem1,
                   FixedMTSeqBoxLabelPtr elem2) {
    return elem2->f_val < elem1->f_val;
  }
};
