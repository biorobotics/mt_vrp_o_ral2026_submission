#pragma once
#include "mt_vrp_o/point_to_point_vgraph_planner.h"

class SeveralPointToPointVgraphPlanners {
  public:
    SeveralPointToPointVgraphPlanners(const Ref<const VectorXl> &vgraph_indptr, const Ref<const VectorXl> &vgraph_indices, const Ref<const VectorXd> &vgraph_data, const Ref<const MatrixXd> &obstacle_vertices, std::shared_ptr<VisibilityWrapper> visibility_wrapper, int num_threads);

    // If entry of distance_matrix is set to infinity, we don't compute the corresponding distance and leave it as infinity
    void get_distance_matrix(Ref<RowMatrixXd> distance_matrix, const Ref<const RowMatrixXd> &points);

    std::shared_ptr<PointToPointVgraphPlanner> get_planner(int planner_idx);

  protected:
    std::vector<std::shared_ptr<PointToPointVgraphPlanner>> planners;
};
