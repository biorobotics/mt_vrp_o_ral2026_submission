#pragma once
#include <Eigen/Dense>
#include <memory>

using namespace Eigen;

class FixedMTSeqLabel {
  public:
    FixedMTSeqLabel();
    FixedMTSeqLabel(int next_tw_seq_idx, int node_idx, std::shared_ptr<FixedMTSeqLabel> backpointer, double f_val, double min_dist, double dist_ub, const Ref<const Vector2d> &dist_ub_pos, double min_time, const Ref<const Vector2d> &min_time_pos, double min_time_dist, const Ref<const Vector2d> &this_tw_visible_interval, const Ref<const Vector2d> &prev_tw_visible_interval);

    int next_tw_seq_idx;
    int node_idx;
    std::shared_ptr<FixedMTSeqLabel> backpointer;
    double f_val;
    double min_dist;
    double dist_ub;
    Vector2d dist_ub_pos;
    double min_time;
    Vector2d min_time_pos;
    double min_time_dist;
    Vector2d this_tw_visible_interval;
    Vector2d prev_tw_visible_interval;
    bool prune_upon_expansion;
};

typedef std::shared_ptr<FixedMTSeqLabel> FixedMTSeqLabelPtr;

struct compare_fixed_mt_seq_label_ptrs {
  bool operator() (FixedMTSeqLabelPtr elem1,
                   FixedMTSeqLabelPtr elem2) {
    return elem2->f_val < elem1->f_val;
  }
};
