#pragma once
#include <Eigen/Dense>
#include <memory>

using namespace Eigen;

class PathUnfoldingLabel {
  public:
    PathUnfoldingLabel();
    PathUnfoldingLabel(int next_tw_seq_idx, int node_idx, std::shared_ptr<PathUnfoldingLabel> backpointer, double f_val, double g_val);

    int next_tw_seq_idx;
    int node_idx;
    std::shared_ptr<PathUnfoldingLabel> backpointer;
    double f_val;
    double g_val;
};

typedef std::shared_ptr<PathUnfoldingLabel> PathUnfoldingLabelPtr;

struct compare_path_unfolding_label_ptrs {
  bool operator() (PathUnfoldingLabelPtr elem1,
                   PathUnfoldingLabelPtr elem2) {
    return elem2->f_val < elem1->f_val;
  }
};
