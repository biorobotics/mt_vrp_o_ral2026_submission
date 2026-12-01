#include "mt_vrp_o/several_point_to_point_vgraph_planners.h"
#include "omp.h"

SeveralPointToPointVgraphPlanners::SeveralPointToPointVgraphPlanners(const Ref<const VectorXl> &vgraph_indptr, const Ref<const VectorXl> &vgraph_indices, const Ref<const VectorXd> &vgraph_data, const Ref<const MatrixXd> &obstacle_vertices, std::shared_ptr<VisibilityWrapper> visibility_wrapper, int num_threads) {
  planners.resize(num_threads);
  planners[0] = std::make_shared<PointToPointVgraphPlanner>(vgraph_indptr, vgraph_indices, vgraph_data, obstacle_vertices, visibility_wrapper);
  for (int planner_idx = 1; planner_idx < num_threads; ++planner_idx) {
    planners[planner_idx] = std::make_shared<PointToPointVgraphPlanner>(*(planners[0]));
  }
}

void SeveralPointToPointVgraphPlanners::get_distance_matrix(Ref<RowMatrixXd> distance_matrix, const Ref<const RowMatrixXd> &points) {
  int num_points = points.rows();
  std::vector<std::pair<int, int>> idx_pairs((num_points*(num_points + 1))/2 - num_points);
  int pair_idx = 0;
  for (int point_idx1 = 0; point_idx1 < num_points; ++point_idx1) {
    for (int point_idx2 = point_idx1 + 1; point_idx2 < num_points; ++point_idx2) {
      if (pair_idx >= idx_pairs.size()) {
        throw std::runtime_error("pair_idx >= idx_pairs.size()");
      }
      idx_pairs[pair_idx].first = point_idx1;
      idx_pairs[pair_idx].second = point_idx2;
      ++pair_idx;
    }
  }
  if (pair_idx != idx_pairs.size()) {
    throw std::runtime_error("pair_idx != idx_pairs.size()");
  }
  idx_pairs.resize(pair_idx);
  omp_set_num_threads(planners.size());
  #pragma omp parallel for
  for (int pair_idx = 0; pair_idx < idx_pairs.size(); ++pair_idx) {
    int point_idx1 = idx_pairs[pair_idx].first;
    int point_idx2 = idx_pairs[pair_idx].second;
    double dist = planners[omp_get_thread_num()]->plan(points.row(point_idx1).transpose(), points.row(point_idx2).transpose());
    distance_matrix(point_idx1, point_idx2) = dist;
    distance_matrix(point_idx2, point_idx1) = dist;
  }
}

std::shared_ptr<PointToPointVgraphPlanner> SeveralPointToPointVgraphPlanners::get_planner(int planner_idx) {
  return planners[planner_idx];
}
