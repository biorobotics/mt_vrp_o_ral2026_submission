#pragma once
#include <Eigen/Dense>
#include "mt_vrp_o/visibility_wrapper.h"
#include "mt_vrp_o/double_pair_hash.h"
#include <unordered_map>

using namespace Eigen;

typedef Matrix<double, Dynamic, Dynamic, RowMajor> RowMatrixXd;
typedef Matrix<long, Dynamic, 1> VectorXl;

double clip(double n, double lower, double upper);

class PointToPointVgraphPlanner {
  public:
    PointToPointVgraphPlanner(const Ref<const VectorXl> &vgraph_indptr, const Ref<const VectorXl> &vgraph_indices, const Ref<const VectorXd> &vgraph_data, const Ref<const MatrixXd> &obstacle_vertices, std::shared_ptr<VisibilityWrapper> visibility_wrapper);

    double plan(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos);

    double plan_and_maybe_get_node_seq(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos, std::vector<int> &node_seq, bool get_node_seq);

    double plan_and_make_sure_graph_is_same_before_and_after(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos);

    double plan_and_get_pos_seq(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos, std::vector<Vector2d> &pos_seq);

  protected:
    std::vector<std::vector<std::pair<int, double>>> vgraph_adj_list;
    MatrixXd obstacle_vertices;
    std::shared_ptr<VisibilityWrapper> visibility_wrapper;
    std::unordered_map<std::pair<double, double>, int, double_pair_hash> vertex_loc_to_idx_map;
};
