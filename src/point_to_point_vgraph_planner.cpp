#include "mt_vrp_o/point_to_point_vgraph_planner.h"
#include <chrono>
#include "mt_vrp_o/vgraph_astar_problem.h"

#include <fstream>

double clip(double n, double lower, double upper) {
  return std::max(lower, std::min(n, upper));
}

PointToPointVgraphPlanner::PointToPointVgraphPlanner(const Ref<const VectorXl> &vgraph_indptr, const Ref<const VectorXl> &vgraph_indices, const Ref<const VectorXd> &vgraph_data, const Ref<const MatrixXd> &obstacle_vertices, std::shared_ptr<VisibilityWrapper> visibility_wrapper) : obstacle_vertices(obstacle_vertices), visibility_wrapper(visibility_wrapper) {
  vgraph_adj_list.resize(vgraph_indptr.size() - 1);
  for (int node_idx = 0; node_idx < vgraph_indptr.size() - 1; ++node_idx) {
    for (int col_idx = vgraph_indptr(node_idx); col_idx < vgraph_indptr(node_idx + 1); ++col_idx) {
      vgraph_adj_list[node_idx].push_back(std::pair<int, double>(vgraph_indices(col_idx), vgraph_data(col_idx)));
    }
  }
  for (int vertex_idx = 0; vertex_idx < obstacle_vertices.rows(); ++vertex_idx) {
    vertex_loc_to_idx_map[std::pair<double, double>(obstacle_vertices(vertex_idx, 0), obstacle_vertices(vertex_idx, 1))] = vertex_idx;
  }
}

double PointToPointVgraphPlanner::plan(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos) {
  std::vector<int> node_seq;
  return plan_and_maybe_get_node_seq(start_pos, goal_pos, node_seq, false);
}

double PointToPointVgraphPlanner::plan_and_maybe_get_node_seq(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos, std::vector<int> &node_seq, bool get_node_seq) {
  node_seq.clear();
  MatrixXd vpoly = visibility_wrapper->visibility_polygon_interior(start_pos);
  if (is_point_in_polygon(goal_pos, vpoly)) {
    if (get_node_seq) {
      node_seq.push_back(vgraph_adj_list.size());
      node_seq.push_back(vgraph_adj_list.size() + 1);
    }
    return (goal_pos - start_pos).norm();
  }

  // Add two nodes
  int start_node_idx = vgraph_adj_list.size();
  int goal_node_idx = vgraph_adj_list.size() + 1;

  vgraph_adj_list.push_back(std::vector<std::pair<int, double>>());
  vgraph_adj_list.push_back(std::vector<std::pair<int, double>>());

  std::vector<std::tuple<int, int, double>> edges_to_add;

  for (int pos_idx = 0; pos_idx < 2; ++pos_idx) {
    Vector2d pos;
    int node_idx;
    if (pos_idx == 0) {
      pos = start_pos;
      node_idx = start_node_idx;
    } else {
      pos = goal_pos;
      node_idx = goal_node_idx;
    }
    MatrixXd vpoly = visibility_wrapper->visibility_polygon_interior(pos);
    for (int row = 0; row < vpoly.rows(); ++row) {
      auto it = vertex_loc_to_idx_map.find(std::pair<double, double>(vpoly(row, 0), vpoly(row, 1)));
      if (it != vertex_loc_to_idx_map.end()) {
        int obstacle_vertex_idx = it->second;
        double dist = (obstacle_vertices.row(obstacle_vertex_idx).transpose() - pos).norm();
        edges_to_add.push_back(std::tuple<int, int, double>(node_idx, obstacle_vertex_idx, dist));
      }
    }
  }

  // Add edges
  for (int edge_idx = 0; edge_idx < edges_to_add.size(); ++edge_idx) {
    std::tuple<int, int, double> edge_and_cost = edges_to_add[edge_idx];
    int node_idx1 = std::get<0>(edge_and_cost);
    int node_idx2 = std::get<1>(edge_and_cost);
    double cost = std::get<2>(edge_and_cost);
    vgraph_adj_list[node_idx1].push_back(std::pair<int, double>(node_idx2, cost));
    vgraph_adj_list[node_idx2].push_back(std::pair<int, double>(node_idx1, cost));
  }

  VectorXd h_vals_per_obstacle_vertex(obstacle_vertices.rows());
  for (int vertex_idx = 0; vertex_idx < obstacle_vertices.rows(); ++vertex_idx) {
    h_vals_per_obstacle_vertex(vertex_idx) = (goal_pos - obstacle_vertices.row(vertex_idx).transpose()).norm();
  }

  double dist = vgraph_astar(node_seq, get_node_seq, vgraph_adj_list, h_vals_per_obstacle_vertex, start_node_idx, goal_node_idx);

  // Remove nodes
  vgraph_adj_list.pop_back();
  vgraph_adj_list.pop_back();

  // Remove edges
  for (int edge_idx = 0; edge_idx < edges_to_add.size(); ++edge_idx) {
    std::tuple<int, int, double> edge_and_cost = edges_to_add[edge_idx];
    int node_idx2 = std::get<1>(edge_and_cost);
    // We know node_idx2 is an obstacle vertex
    vgraph_adj_list[node_idx2].pop_back();
  }

  return dist;
}

double PointToPointVgraphPlanner::plan_and_make_sure_graph_is_same_before_and_after(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos) {
  std::vector<std::vector<std::pair<int, double>>> vgraph_adj_list_copy = vgraph_adj_list;

  double dist = plan(start_pos, goal_pos);

  if (vgraph_adj_list.size() != vgraph_adj_list_copy.size()) {
    throw std::runtime_error("vgraph_adj_list.size() != vgraph_adj_list_copy.size()");
  }

  for (int node_idx = 0; node_idx < vgraph_adj_list.size(); ++node_idx) {
    if (vgraph_adj_list[node_idx].size() != vgraph_adj_list_copy[node_idx].size()) {
      throw std::runtime_error("vgraph_adj_list[" + std::to_string(node_idx) + "].size() != vgraph_adj_list_copy[" + std::to_string(node_idx) + "].size()");
    }
    for (int edge_idx = 0; edge_idx < vgraph_adj_list[node_idx].size(); ++edge_idx) {
      if (vgraph_adj_list[node_idx][edge_idx] != vgraph_adj_list_copy[node_idx][edge_idx]) {
        throw std::runtime_error("vgraph_adj_list[" + std::to_string(node_idx) + "][" + std::to_string(edge_idx) + "] != vgraph_adj_list_copy[" + std::to_string(node_idx) + "][" + std::to_string(edge_idx) + "]");
      }
    }
  }

  return dist;
}

double PointToPointVgraphPlanner::plan_and_get_pos_seq(const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &goal_pos, std::vector<Vector2d> &pos_seq) {
  std::vector<int> node_seq;
  double dist = plan_and_maybe_get_node_seq(start_pos, goal_pos, node_seq, true);
  pos_seq.resize(node_seq.size());
  pos_seq[0] = start_pos;
  pos_seq.back() = goal_pos;
  for (int seq_idx = 1; seq_idx + 1 < node_seq.size(); ++seq_idx) {
    pos_seq[seq_idx] = obstacle_vertices.row(node_seq[seq_idx]).transpose();
  }
  return dist;
}
