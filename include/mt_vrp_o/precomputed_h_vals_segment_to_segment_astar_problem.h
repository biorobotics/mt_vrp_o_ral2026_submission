#pragma once
#include "mt_vrp_o/astar_problem.h"
#include <memory>
#include "mt_vrp_o/arastar.h"

typedef Matrix<long, Dynamic, 1> VectorXl;

class SegmentToSegmentAStarProblem : public AStarProblem {
  public:
    SegmentToSegmentAStarProblem(const std::vector<std::vector<std::pair<int, double>>> &adj_list,
                                 const MatrixXd &vertex_locs,
                                 const Ref<const Vector2d> &goal_segment_start_pos,
                                 const Ref<const Vector2d> &goal_segment_end_pos,
                                 int segment_node_indices_start,
                                 int depot_node_idx,
                                 int start_node_idx,
                                 int goal_node_idx,
                                 const VectorXd &h_vals) : adj_list(adj_list), 
                                                           vertex_locs(vertex_locs),
                                                           goal_segment_start_pos(goal_segment_start_pos),
                                                           goal_segment_end_pos(goal_segment_end_pos),
                                                           segment_node_indices_start(segment_node_indices_start),
                                                           depot_node_idx(depot_node_idx),
                                                           start_node_idx(start_node_idx),
                                                           goal_node_idx(goal_node_idx),
                                                           h_vals(h_vals) {
    }

    virtual void generate_successors(std::vector<AStarCell> &succ, std::vector<double> &transition_costs, const AStarNodePtr &node) const override {
      succ.clear();
      transition_costs.clear();

      int node_idx = node->get_cell()(0);
      if (node_idx == goal_node_idx) {
        return;
      }

      VectorXi next_cell(1);

      for (const std::pair<int, double> &neighbor : adj_list[node_idx]) {
        if (neighbor.first != goal_node_idx && (neighbor.first >= segment_node_indices_start || neighbor.first == depot_node_idx)) {
          // Don't go to segments that we aren't trying to go to
          continue;
        }
        next_cell(0) = neighbor.first;
        succ.push_back(next_cell);
        transition_costs.push_back(neighbor.second);
      }
    }

    virtual bool is_goal(const AStarNodePtr &node) const override {
      return node->get_cell()(0) == goal_node_idx;
    }

    virtual double heuristic(const AStarCell &cell) const override {
      int node_idx = cell(0);
      if (node_idx == start_node_idx || node_idx == goal_node_idx) {
        return 0;
      }

      if (node_idx >= segment_node_indices_start) {
        throw std::runtime_error("We should not be computing the heuristic for a segment that is not the start or goal");
      } else {
        return h_vals[node_idx];
        return dist_point_to_line_segment(goal_segment_start_pos(0), goal_segment_start_pos(1),
                                          goal_segment_end_pos(0), goal_segment_end_pos(1),
                                          vertex_locs(node_idx, 0), vertex_locs(node_idx, 1));
      }
    }

  private:
    const std::vector<std::vector<std::pair<int, double>>> &adj_list;
    const MatrixXd &vertex_locs;
    Vector2d goal_segment_start_pos;
    Vector2d goal_segment_end_pos;
    int segment_node_indices_start;
    int depot_node_idx;
    int start_node_idx;
    int goal_node_idx;
    const VectorXd &h_vals;
};

double segment_to_segment_astar(const std::vector<std::vector<std::pair<int, double>>> &adj_list,
                                const MatrixXd &vertex_locs,
                                const Ref<const Vector2d> &goal_segment_start_pos,
                                const Ref<const Vector2d> &goal_segment_end_pos,
                                int segment_node_indices_start,
                                int depot_node_idx,
                                int start_node_idx,
                                int goal_node_idx,
                                const VectorXd &h_vals) {
  std::shared_ptr<SegmentToSegmentAStarProblem> problem =  std::make_shared<SegmentToSegmentAStarProblem>(adj_list,
                                                                                                          vertex_locs, 
                                                                                                          goal_segment_start_pos, 
                                                                                                          goal_segment_end_pos,
                                                                                                          segment_node_indices_start,
                                                                                                          depot_node_idx,
                                                                                                          start_node_idx,
                                                                                                          goal_node_idx,
                                                                                                          h_vals);

  AStarCell start_cell = VectorXi(1);
  start_cell(0) = start_node_idx;
  std::shared_ptr<ARAStarData> astar_data = std::make_shared<ARAStarData>(problem, start_cell);
  AStarPath path;
  if (arastar(path, astar_data, 1.0, 10, 10000)) {
    return astar_data->get_f_goal();
  } else {
    return std::numeric_limits<double>::infinity();
  }
}
