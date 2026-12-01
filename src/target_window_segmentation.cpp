#include "mt_vrp_o/target_window_segmentation.h"
#include "mt_vrp_o/socp_solver_enum.h"
#include "mt_vrp_o/geometry_utils.h"
#include "mt_vrp_o/segment_to_segment_astar_problem.h"
#include "mt_vrp_o/raycast.h"
#include <chrono>
#include "mt_vrp_o/vgraph_astar_problem.h"
#include <tuple>

double clip(double n, double lower, double upper) {
  return std::max(lower, std::min(n, upper));
}

TargetWindowSegmentation::TargetWindowSegmentation(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, const Ref<const Vector2d> &p0, double t0, int num_segments_per_target, const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &occupancy, const std::string &polyanya_path, const std::string &map_save_path, int num_threads, const Ref<const Vector2d> &map_lb, double cell_size_x, double cell_size_y, double vmax, bool use_vgraph_for_lb, bool use_vgraph_for_ub) : TargetWindowSegmentation(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, p0, t0, num_segments_per_target, occupancy, polyanya_path, map_save_path, num_threads, map_lb, cell_size_x, cell_size_y, vmax, use_vgraph_for_lb, use_vgraph_for_ub, true) {
}

TargetWindowSegmentation::TargetWindowSegmentation(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, const Ref<const Vector2d> &p0, double t0, int num_segments_per_target, const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &occupancy, const std::string &polyanya_path, const std::string &map_save_path, int num_threads, const Ref<const Vector2d> &map_lb, double cell_size_x, double cell_size_y, double vmax, bool use_vgraph_for_lb, bool use_vgraph_for_ub, bool do_make_segments) : tws(tws), tw_p0(tw_p0), tw_vels(tw_vels), num_threads(num_threads), vmax(vmax), tw_to_target_ptr(tw_to_target_ptr), t0(t0), p0(p0), occupancy(occupancy), map_lb(map_lb), cell_size_x(cell_size_x), cell_size_y(cell_size_y), use_vgraph_for_lb(use_vgraph_for_lb), use_vgraph_for_ub(use_vgraph_for_ub) {
  int num_tw = tws.rows();
  int num_targets = target_to_tw_ptr.size();

  if (tw_to_target_ptr.size() != tws.rows() + 1) {
    throw std::runtime_error("tw_to_target_ptr.size() != tws.rows() + 1. tw_to_target_ptr[num_tw] should equal num_targets, corresponding to the depot target-window");
  }

  this->target_to_tw_ptr.resize(num_targets);
  for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
    auto ptr = target_to_tw_ptr[target_idx].unchecked<1>();
    this->target_to_tw_ptr[target_idx].resize(ptr.size());
    for (int local_tw_idx = 0; local_tw_idx < ptr.size(); ++local_tw_idx) {
      this->target_to_tw_ptr[target_idx](local_tw_idx) = ptr(local_tw_idx);
    }
  }

  tw_speeds.resize(num_tw);
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    tw_speeds(tw_idx) = tw_vels.row(tw_idx).norm();
  }

  if (!use_vgraph_for_lb || !use_vgraph_for_ub) {
    for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      polyanya_wrapper_per_thread.push_back(std::make_shared<PolyanyaWrapper>(occupancy.transpose(), polyanya_path, map_save_path + "/thread" + std::to_string(thread_idx) + "/"));
    }
  }

  dim_q = p0.size();
  max_depot_return_time = 2*tws.maxCoeff();

  max_polyanya_time_per_thread = VectorXd::Zero(num_threads);

  if (do_make_segments) {
    make_segments(num_segments_per_target);
  }

  segment_start_dist_mat_time = 0.;
  segment_start_cost_mat_time = 0.;

  augment_vgraph_time = 0.;
  segment_pairs_for_cost_lb_time = 0.;
  segment_cost_lb_mat_time = 0.;
  remove_vgraph_nodes_time = 0.;
  cost_lb_mat_alloc_time = 0.;

  critical_point_dist_mat_time = 0.;
  critical_point_segment_start_dist_mat_time = 0.;

  refinement_time_besides_matrix_recomputation = 0.;

  initialized_cost_lb_mat = false;
  initialized_vgraph = false;
  initialized_vertex_locs = false;

  computed_critical_times = false;
}

void TargetWindowSegmentation::compute_segment_start_dist_and_cost_mat() {
  int num_tw = tws.rows();
  if (use_vgraph_for_ub) {
    int num_segments = num_segments_per_tw.sum();
    int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
    std::vector<int> new_segment_indices(num_segments_with_dummy);
    for (int segment_idx = 0; segment_idx < num_segments_with_dummy; ++segment_idx) {
      new_segment_indices[segment_idx] = segment_idx;
    }
    compute_segment_start_dist_mat_vgraph(false, VectorXl::Zero(0), MatrixXd::Zero(0, 0), MatrixXd::Zero(0, 0), new_segment_indices, true);
  } else {
    compute_segment_start_dist_mat(false, VectorXl::Zero(0), MatrixXd::Zero(0, 0), MatrixXd::Zero(0, 0));
  }
  compute_segment_start_cost_mat();
}

void TargetWindowSegmentation::compute_critical_times() {
  if (use_vgraph_for_lb) {
    throw std::runtime_error("Computing critical times with use_vgraph_for_lb = true");
  }
  if (!initialized_vertex_locs) {
    throw std::runtime_error("compute_critical_times called without initializing obstacle vertices");
  }
  int num_tw = tws.rows();
  critical_times_per_tw = std::vector<std::vector<double>>(num_tw);
  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    Vector2d p0 = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 0);
    Vector2d pf = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 1);
    for (int vertex_idx = 0; vertex_idx < vertex_locs.rows(); ++vertex_idx) {
      Vector2d vertex_pos = vertex_locs.row(vertex_idx).transpose();
      double percent;
      double dist = get_closest_point_percent_on_line_segment(percent, p0(0), p0(1), pf(0), pf(1), vertex_pos(0), vertex_pos(1));
      if (percent == 0 || percent == 1) {
        continue;
      }
      Vector2d closest_point = (1 - percent)*p0 + percent*pf;
      Vector2d intersect_pos;
      if (raycast(occupancy, closest_point, vertex_pos, map_lb, cell_size_x, cell_size_y, intersect_pos) == 1) {
        critical_times_per_tw[tw_idx].push_back((1 - percent)*tws(tw_idx, 0) + percent*tws(tw_idx, 1));
      }
    }
  }

  tw_to_critical_time_ptr = std::vector<std::vector<int>>(num_tw);
  critical_time_to_tw_ptr = std::vector<int>();
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    for (int local_critical_time_idx = 0; local_critical_time_idx < critical_times_per_tw[tw_idx].size(); ++local_critical_time_idx) {
      int global_critical_time_idx = critical_times.size();
      tw_to_critical_time_ptr[tw_idx].push_back(global_critical_time_idx); 
      critical_time_to_tw_ptr.push_back(tw_idx);
      critical_times.push_back(critical_times_per_tw[tw_idx][local_critical_time_idx]);
    }
  }

  int num_critical_times = critical_times.size();
  std::vector<std::pair<int, int>> critical_time_idx_pairs;
  for (int critical_time_idx1 = 0; critical_time_idx1 < num_critical_times; ++critical_time_idx1) {
    for (int critical_time_idx2 = critical_time_idx1 + 1; critical_time_idx2 < num_critical_times; ++critical_time_idx2) {
      if (tw_to_target_ptr(critical_time_to_tw_ptr[critical_time_idx1]) == tw_to_target_ptr(critical_time_to_tw_ptr[critical_time_idx2])) {
        continue;
      }
      critical_time_idx_pairs.push_back(std::pair<int, int>(critical_time_idx1, critical_time_idx2));
    }
  }

  auto start_time = std::chrono::high_resolution_clock::now();
  critical_point_dist_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_critical_times, num_critical_times);

  Array2d cell_size_arr(cell_size_x, cell_size_y);
  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int critical_time_pair_idx = 0; critical_time_pair_idx < critical_time_idx_pairs.size(); ++critical_time_pair_idx) {
    int critical_time_idx1 = critical_time_idx_pairs[critical_time_pair_idx].first;
    int critical_time_idx2 = critical_time_idx_pairs[critical_time_pair_idx].second;
    int tw_idx1 = critical_time_to_tw_ptr[critical_time_idx1];
    Vector2d start = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*critical_times[critical_time_idx1] - map_lb;
    start(0) /= cell_size_x;
    start(1) /= cell_size_y;

    int tw_idx2 = critical_time_to_tw_ptr[critical_time_idx2];
    Vector2d goal = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*critical_times[critical_time_idx2] - map_lb;
    goal(0) /= cell_size_x;
    goal(1) /= cell_size_y;

    MatrixXd shortest_path = polyanya_wrapper_per_thread[omp_get_thread_num()]->shortest_path(start, goal);

    double dist = 0.;
    if (shortest_path.rows() == 0) {
      continue;
    }

    shortest_path.col(0) = ((shortest_path.col(0)*cell_size_arr(0)).array() + map_lb(0)).matrix();
    shortest_path.col(1) = ((shortest_path.col(1)*cell_size_arr(1)).array() + map_lb(1)).matrix();
    for (int path_idx = 0; path_idx < shortest_path.rows() - 1; ++path_idx) {
      dist += (shortest_path.row(path_idx + 1) - shortest_path.row(path_idx)).norm();
    }

    critical_point_dist_mat(critical_time_idx1, critical_time_idx2) = dist;
    critical_point_dist_mat(critical_time_idx2, critical_time_idx1) = dist;
  }

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  critical_point_dist_mat_time += (double)nanos/1e9;

  computed_critical_times = true;
}

void TargetWindowSegmentation::compute_critical_point_segment_start_dist_mat(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const MatrixXd> &prev_critical_point_segment_start_dist_mat) {
  if (use_vgraph_for_lb) {
    throw std::runtime_error("Computing critical point to segment-start distance matrix with use_vgraph_for_lb = true");
  }
  if (!computed_critical_times) {
    throw std::runtime_error("Did not compute critical times");
  }

  auto start_time = std::chrono::high_resolution_clock::now();
  int num_segments = num_segments_per_tw.sum();
  int num_tw = tws.rows();
  // Associate a dummy segment with each tw. Dummy segment has length 0, and starts at the end of the last non-dummy segment for the tw
  int num_segments_with_dummy = num_segments + num_tw;
  int num_critical_times = critical_times.size();
  critical_point_segment_start_dist_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_critical_times, num_segments_with_dummy);

  std::vector<std::pair<int, int>> critical_time_segment_pairs;
  for (int critical_time_idx1 = 0; critical_time_idx1 < num_critical_times; ++critical_time_idx1) {
    int tw_idx1 = critical_time_to_tw_ptr[critical_time_idx1];
    for (int segment_idx2 = 0; segment_idx2 < num_segments_with_dummy; ++segment_idx2) {
      if (do_reuse) {
        if (segment_idx2 >= num_segments) {
          // We already computed the cost between these points
          critical_point_segment_start_dist_mat(critical_time_idx1, segment_idx2) = prev_critical_point_segment_start_dist_mat(critical_time_idx1, prev_segment_starts.rows() + segment_idx2 - num_segments);
          continue;
        } else {
          int prev_segment_idx2 = new_segment_to_prev_segment_ptr(segment_idx2);
          if (prev_segment_starts(prev_segment_idx2, 0) == segment_starts(segment_idx2, 0)) {
            // We already computed the cost between these points
            critical_point_segment_start_dist_mat(critical_time_idx1, segment_idx2) = prev_critical_point_segment_start_dist_mat(critical_time_idx1, prev_segment_idx2);
            continue;
          }
        }
      }
      int tw_idx2 = segment_idx2 >= num_segments ? segment_idx2 - num_segments : (segment_idx2 == depot_segment_idx ? num_tw : segment_to_tw_ptr(segment_idx2));
      if (tw_to_target_ptr(tw_idx1) == tw_to_target_ptr(tw_idx2)) {
        continue;
      }
      critical_time_segment_pairs.push_back(std::pair<int, int>(critical_time_idx1, segment_idx2));
    }
  }

  Array2d cell_size_arr(cell_size_x, cell_size_y);
  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int pair_idx = 0; pair_idx < critical_time_segment_pairs.size(); ++pair_idx) {
    int critical_time_idx1 = critical_time_segment_pairs[pair_idx].first;
    int segment_idx2 = critical_time_segment_pairs[pair_idx].second;
    int tw_idx1 = critical_time_to_tw_ptr[critical_time_idx1];
    Vector2d start = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*critical_times[critical_time_idx1] - map_lb;
    start(0) /= cell_size_x;
    start(1) /= cell_size_y;

    Vector2d goal;
    if (segment_idx2 >= num_segments) {
      // Dummy segment
      int tw_idx2 = segment_idx2 - num_segments;
      goal = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*tws(tw_idx2, 1) - map_lb;
    } else {
      goal = segment_starts.block(segment_idx2, 1, 1, 2).transpose() - map_lb;
    }
    goal(0) /= cell_size_x;
    goal(1) /= cell_size_y;

    MatrixXd shortest_path = polyanya_wrapper_per_thread[omp_get_thread_num()]->shortest_path(start, goal);

    double dist = 0.;
    if (shortest_path.rows() == 0) {
      continue;
    }

    shortest_path.col(0) = ((shortest_path.col(0)*cell_size_arr(0)).array() + map_lb(0)).matrix();
    shortest_path.col(1) = ((shortest_path.col(1)*cell_size_arr(1)).array() + map_lb(1)).matrix();
    for (int path_idx = 0; path_idx < shortest_path.rows() - 1; ++path_idx) {
      dist += (shortest_path.row(path_idx + 1) - shortest_path.row(path_idx)).norm();
    }

    critical_point_segment_start_dist_mat(critical_time_idx1, segment_idx2) = dist;
  }

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  critical_point_segment_start_dist_mat_time += (double)nanos/1e9;
}

void TargetWindowSegmentation::set_segments(const Ref<const VectorXd> &segment_start_times, const Ref<const VectorXi> &segment_to_tw_ptr, const std::vector<py::array_t<long>> &tw_to_segment_ptr) {
  int num_tw = tws.rows();
  int num_targets = target_to_tw_ptr.size();

  int num_segments = segment_start_times.size();
  segment_starts = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, 1 + dim_q);
  // Depot
  segment_end_times = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments);

  num_segments_per_tw = VectorXi::Zero(num_tw + 1);
  this->segment_to_tw_ptr = segment_to_tw_ptr;
  this->tw_to_segment_ptr = std::vector<std::vector<int>>(num_tw + 1);
  target_to_segment_ptr = std::vector<std::vector<int>>(num_targets + 1); // Can't simply resize, because then we'll keep old segments around when refining
  segment_traversal_costs_per_tw = std::vector<VectorXd>(num_tw + 1); // Can't simply resize, because then we'll keep old segments around when refining
  segment_traversal_costs_per_target = std::vector<VectorXd>(num_targets + 1); // Can't simply resize, because then we'll keep old segments around when refining
  for (int tw_idx = 0; tw_idx < num_tw + 1; ++tw_idx) {
    auto ptr = tw_to_segment_ptr[tw_idx].unchecked<1>();
    this->tw_to_segment_ptr[tw_idx].resize(ptr.size());
    for (int local_segment_idx = 0; local_segment_idx < ptr.size(); ++local_segment_idx) {
      this->tw_to_segment_ptr[tw_idx][local_segment_idx] = ptr(local_segment_idx);
    }
    num_segments_per_tw(tw_idx) = ptr.size();
    segment_traversal_costs_per_tw[tw_idx].resize(ptr.size());
  }

  for (int segment_idx = 0; segment_idx < num_segments; ++segment_idx) {
    double t = segment_start_times(segment_idx);
    int tw_idx = segment_to_tw_ptr(segment_idx);
    int target_idx = tw_to_target_ptr(tw_idx);
    segment_starts(segment_idx, 0) = t;
    if (tw_idx == num_tw) {
      segment_end_times(segment_idx) = t;
    } else if (segment_idx == this->tw_to_segment_ptr[tw_idx].back()) {
      segment_end_times(segment_idx) = tws(tw_idx, 1);
    } else {
      if (segment_idx + 1 == num_segments) {
        throw std::runtime_error("segment_idx == num_segments - 1");
      }
      if (segment_to_tw_ptr(segment_idx + 1) != tw_idx) {
        throw std::runtime_error("segment_to_tw_ptr(segment_idx + 1) != tw_idx");
      }
      segment_end_times(segment_idx) = segment_start_times(segment_idx + 1);
    }
    if (segment_end_times(segment_idx) < segment_start_times(segment_idx)) {
      throw std::runtime_error("segment_end_times(segment_idx) < segment_start_times(segment_idx)");
    }
    if (tw_idx == num_tw) {
      if (t != t0) {
        throw std::runtime_error("t != t0");
      }
      // Depot
      depot_segment_idx = segment_idx;
      segment_starts.block(depot_segment_idx, 1, 1, dim_q) = p0.transpose();
    } else {
      segment_starts.block(segment_idx, 1, 1, dim_q) = tw_p0.row(tw_idx) + tw_vels.row(tw_idx)*t;
    }
    target_to_segment_ptr[target_idx].push_back(segment_idx);
  }
  for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
    int local_segment_idx = 0;
    // segment_traversal_costs_per_target[target_idx].resize(0); // Not necessary, because default constructor makes matrices and vectors size 0
    if (segment_traversal_costs_per_target[target_idx].size() != 0) {
      throw std::runtime_error("segment_traversal_costs_per_target[target_idx].size() != 0");
    }
    for (int tw_idx : target_to_tw_ptr[target_idx]) {
      for (int local_segment_idx = 0; local_segment_idx < this->tw_to_segment_ptr[tw_idx].size(); ++local_segment_idx) {
        segment_traversal_costs_per_tw[tw_idx](local_segment_idx) = tw_speeds(tw_idx)*(segment_end_times(local_segment_idx) - segment_starts(local_segment_idx, 0));
      }
      segment_traversal_costs_per_target[target_idx].conservativeResize(segment_traversal_costs_per_target[target_idx].size() + segment_traversal_costs_per_tw[tw_idx].size());
      segment_traversal_costs_per_target[target_idx].segment(local_segment_idx, segment_traversal_costs_per_tw[tw_idx].size()) = segment_traversal_costs_per_tw[tw_idx];
      local_segment_idx += segment_traversal_costs_per_tw[tw_idx].size();
    }
  }
  segment_traversal_costs_per_tw.back() = VectorXd::Zero(1);
  segment_traversal_costs_per_target.back() = VectorXd::Zero(1);
}

void TargetWindowSegmentation::make_segments(int num_segments_per_target) {
  int num_tw = tws.rows();
  int num_targets = target_to_tw_ptr.size();

  if (num_segments_per_target < 1 && num_segments_per_target != -1) {
    throw std::runtime_error("num_segments_per_target < 1 && num_segments_per_target != -1");
  }

  num_segments_per_tw = VectorXi::Zero(num_tw + 1);
  num_segments_per_tw(num_tw) = 1;
  for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
    const VectorXi &ptr = this->target_to_tw_ptr[target_idx];
    int num_segments_for_this_target = std::max((int)(ptr.size()), num_segments_per_target);

    double sum_of_tw_lens = 0.;
    for (int local_tw_idx = 0; local_tw_idx < ptr.size(); ++local_tw_idx) {
      int tw_idx = ptr(local_tw_idx);
      double tw_len = tws(tw_idx, 1) - tws(tw_idx, 0);
      sum_of_tw_lens += tw_len;
    }

    int longest_tw_idx = -1;
    double longest_tw_len = -std::numeric_limits<double>::infinity();

    int num_allocated_segments = 0.;
    for (int local_tw_idx = 0; local_tw_idx < ptr.size(); ++local_tw_idx) {
      int tw_idx = ptr(local_tw_idx);
      double tw_len = tws(tw_idx, 1) - tws(tw_idx, 0);
      if (tw_len > longest_tw_len) {
        longest_tw_idx = local_tw_idx;
        longest_tw_len = tw_len;
      }
      int num_segments_to_allocate = std::max((int)((tw_len/sum_of_tw_lens)*num_segments_for_this_target), 1);
      num_segments_per_tw(tw_idx) += num_segments_to_allocate;
      num_allocated_segments += num_segments_to_allocate;
    }
    if (num_allocated_segments > num_segments_for_this_target) {
      num_segments_for_this_target = num_allocated_segments;
    } else {
      int num_unallocated_segments = num_segments_for_this_target - num_allocated_segments;
      num_segments_per_tw[ptr(longest_tw_idx)] += num_unallocated_segments;
    }

    int num_segments_check = 0;
    for (int local_tw_idx = 0; local_tw_idx < ptr.size(); ++local_tw_idx) {
      num_segments_check += num_segments_per_tw[ptr(local_tw_idx)];
    }
    if (num_segments_check != num_segments_for_this_target) {
      throw std::runtime_error("num_segments_check != num_segments_for_this_target");
    }
  }

  int num_segments = num_segments_per_tw.sum();
  segment_starts = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, 1 + dim_q);
  // Depot
  depot_segment_idx = 0;
  segment_starts(depot_segment_idx, 0) = t0;
  segment_starts.block(depot_segment_idx, 1, 1, dim_q) = p0.transpose();

  segment_end_times = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments);
  segment_end_times(depot_segment_idx, 0) = max_depot_return_time;

  segment_to_tw_ptr = -1*VectorXi::Ones(num_segments);
  segment_to_tw_ptr(depot_segment_idx) = num_tw;
  tw_to_segment_ptr = std::vector<std::vector<int>>(num_tw + 1); // Can't simply resize, because then we'll keep old segments around when refining
  target_to_segment_ptr = std::vector<std::vector<int>>(num_targets + 1); // Can't simply resize, because then we'll keep old segments around when refining
  segment_traversal_costs_per_tw = std::vector<VectorXd>(num_tw + 1); // Can't simply resize, because then we'll keep old segments around when refining
  segment_traversal_costs_per_target = std::vector<VectorXd>(num_targets + 1); // Can't simply resize, because then we'll keep old segments around when refining

  int global_segment_idx = 1;
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    double delta_t = (tws(tw_idx, 1) - tws(tw_idx, 0))/num_segments_per_tw(tw_idx);
    double traversal_cost = tw_speeds(tw_idx)*delta_t;
    segment_traversal_costs_per_tw[tw_idx] = traversal_cost*VectorXd::Ones(num_segments_per_tw(tw_idx));

    for (int local_segment_idx = 0; local_segment_idx < num_segments_per_tw(tw_idx); ++local_segment_idx) {
      double alpha = (double)local_segment_idx/num_segments_per_tw(tw_idx);
      double t = (1 - alpha)*tws(tw_idx, 0) + alpha*tws(tw_idx, 1);
      segment_starts(global_segment_idx, 0) = t;
      segment_starts.block(global_segment_idx, 1, 1, dim_q) = tw_p0.row(tw_idx) + tw_vels.row(tw_idx)*t;
      segment_to_tw_ptr(global_segment_idx) = tw_idx;
      tw_to_segment_ptr[tw_idx].push_back(global_segment_idx);
      target_to_segment_ptr[tw_to_target_ptr(tw_idx)].push_back(global_segment_idx);
      segment_end_times(global_segment_idx) = t + delta_t;
      ++global_segment_idx;
    }
  }
  for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
    int local_segment_idx = 0;
    if (segment_traversal_costs_per_target[target_idx].size() != 0) {
      throw std::runtime_error("segment_traversal_costs_per_target[target_idx].size() != 0");
    }
    for (int tw_idx : target_to_tw_ptr[target_idx]) {
      segment_traversal_costs_per_target[target_idx].conservativeResize(segment_traversal_costs_per_target[target_idx].size() + segment_traversal_costs_per_tw[tw_idx].size());
      segment_traversal_costs_per_target[target_idx].segment(local_segment_idx, segment_traversal_costs_per_tw[tw_idx].size()) = segment_traversal_costs_per_tw[tw_idx];
      local_segment_idx += segment_traversal_costs_per_tw[tw_idx].size();
    }
  }
  tw_to_segment_ptr.back().push_back(depot_segment_idx);
  target_to_segment_ptr.back().push_back(depot_segment_idx);
  segment_traversal_costs_per_tw.back() = VectorXd::Zero(1);
  segment_traversal_costs_per_target.back() = VectorXd::Zero(1);

  if (std::isinf(segment_starts.maxCoeff())) {
    throw std::runtime_error("Did not populate some element in segment_starts");
  }

  if (segment_to_tw_ptr.minCoeff() == -1) {
    throw std::runtime_error("Did not populate some element in segment_to_tw_ptr");
  }
}

void TargetWindowSegmentation::compute_segment_start_cost_mat() {
  auto start_time = std::chrono::high_resolution_clock::now();
  int num_segments = num_segments_per_tw.sum();
  segment_start_cost_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, num_segments);
  for (int segment_idx1 = 0; segment_idx1 < num_segments; ++segment_idx1) {
    for (int segment_idx2 = 0; segment_idx2 < num_segments; ++segment_idx2) {
      double dist = segment_start_dist_mat(segment_idx1, segment_idx2);

      if (dist <= vmax*(segment_starts(segment_idx2, 0) - segment_starts(segment_idx1, 0))) {
        segment_start_cost_mat(segment_idx1, segment_idx2) = dist;
      } else if (dist <= vmax*(segment_starts(segment_idx1, 0) - segment_starts(segment_idx2, 0))) {
        segment_start_cost_mat(segment_idx2, segment_idx1) = dist;
      }

      if (segment_idx1 == depot_segment_idx) {
        segment_start_cost_mat(segment_idx2, segment_idx1) = dist;
      }
    }
  }
  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  segment_start_cost_mat_time += (double)nanos/1e9;
}

void TargetWindowSegmentation::compute_segment_start_dist_mat_vgraph(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const MatrixXd> &prev_segment_start_dist_mat, const std::vector<int> &new_segment_indices, bool augment_vgraph) {
  auto start_time = std::chrono::high_resolution_clock::now();
  int num_tw = tws.rows();
  int num_segments = num_segments_per_tw.sum();
  // Associate a dummy segment with each tw. Dummy segment has length 0, and starts at the end of the last non-dummy segment for the tw
  int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
  segment_start_dist_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments_with_dummy, num_segments_with_dummy);

  if (do_reuse) {
    for (int segment_idx1 = 0; segment_idx1 < num_segments; ++segment_idx1) {
      int tw_idx1 = segment_to_tw_ptr(segment_idx1);
      for (int segment_idx2 = segment_idx1 + 1; segment_idx2 < num_segments; ++segment_idx2) {
        int tw_idx2 = segment_to_tw_ptr(segment_idx2);
        if (segment_idx1 != depot_segment_idx && segment_idx2 != depot_segment_idx && tw_to_target_ptr(tw_idx1) == tw_to_target_ptr(tw_idx2)) {
          continue;
        }

        int prev_num_segments = prev_segment_starts.rows();
        int prev_segment_idx1 = new_segment_to_prev_segment_ptr(segment_idx1);
        int prev_segment_idx2 = new_segment_to_prev_segment_ptr(segment_idx2);
        if (prev_segment_starts(prev_segment_idx1, 0) == segment_starts(segment_idx1, 0) &&
            prev_segment_starts(prev_segment_idx2, 0) == segment_starts(segment_idx2, 0)) {
          // We already computed the distance from start to start
          segment_start_dist_mat(segment_idx1, segment_idx2) = prev_segment_start_dist_mat(prev_segment_idx1, prev_segment_idx2);
          segment_start_dist_mat(segment_idx2, segment_idx1) = prev_segment_start_dist_mat(prev_segment_idx2, prev_segment_idx1);
        }

        if (use_vgraph_for_lb) {
          continue;
        }

        if (segment_idx1 != depot_segment_idx && segment_idx1 == tw_to_segment_ptr[tw_idx1].back()) {
          if (prev_segment_starts(prev_segment_idx2, 0) == segment_starts(segment_idx2)) {
            // We already computed the distance from end of tw to start
            segment_start_dist_mat(num_segments + tw_idx1, segment_idx2) = prev_segment_start_dist_mat(prev_num_segments + tw_idx1, prev_segment_idx2);
            segment_start_dist_mat(segment_idx2, num_segments + tw_idx1) = prev_segment_start_dist_mat(prev_segment_idx2, prev_num_segments + tw_idx1);
          }

          if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
            // We already computed the distance from end of tw to end of tw
            segment_start_dist_mat(num_segments + tw_idx1, num_segments + tw_idx2) = prev_segment_start_dist_mat(prev_num_segments + tw_idx1, prev_num_segments + tw_idx2);
            segment_start_dist_mat(num_segments + tw_idx2, num_segments + tw_idx1) = prev_segment_start_dist_mat(prev_num_segments + tw_idx2, prev_num_segments + tw_idx1);
          }
        }

        if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
          if (prev_segment_starts(prev_segment_idx1, 0) == segment_starts(segment_idx1)) {
            // We already computed the distance from start to end of tw
            segment_start_dist_mat(segment_idx1, num_segments + tw_idx2) = prev_segment_start_dist_mat(prev_segment_idx1, prev_num_segments + tw_idx2);
            segment_start_dist_mat(num_segments + tw_idx2, segment_idx1) = prev_segment_start_dist_mat(prev_num_segments + tw_idx2, prev_segment_idx1);
          }
        }
      }
    }
  }

  std::vector<bool> new_segment_mask(num_segments_with_dummy, false);
  for (int segment_idx : new_segment_indices) {
    new_segment_mask[segment_idx] = true;
  }

  if (augment_vgraph) {
    auto augment_vgraph_start_time = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<std::tuple<int, int, double>>> edges_to_add_per_thread(num_threads);
    omp_set_num_threads(num_threads);
    #pragma omp parallel for
    for (int new_segment_local_idx = 0; new_segment_local_idx < new_segment_indices.size(); ++new_segment_local_idx) {
      int new_segment_idx = new_segment_indices[new_segment_local_idx];
      int tw_idx;
      Vector2d segment_start_pos;
      if (new_segment_idx >= num_segments) {
        tw_idx = new_segment_idx - num_segments;
        segment_start_pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 1);
      } else {
        tw_idx = segment_to_tw_ptr[new_segment_idx];
        segment_start_pos = segment_starts.block(new_segment_idx, 1, 1, 2).transpose();
      }
      // Add edges to obstacle vertices. Depot is already in vgraph, so we don't need to do this for depot
      if (new_segment_idx != depot_segment_idx) {
        for (int row = 0; row < vpolys_per_segment_start[new_segment_idx].rows(); ++row) {
          auto it = vertex_loc_to_idx_map.find(std::pair<double, double>(vpolys_per_segment_start[new_segment_idx](row, 0), vpolys_per_segment_start[new_segment_idx](row, 1)));
          if (it != vertex_loc_to_idx_map.end()) {
            int vertex_idx = it->second;
            double dist = (vertex_locs.row(vertex_idx).transpose() - segment_start_pos).norm();
            edges_to_add_per_thread[omp_get_thread_num()].push_back(std::tuple<int, int, double>(segment_idx_to_vgraph_node_idx_ptr[new_segment_idx], vertex_idx, dist));
            edges_to_add_per_thread[omp_get_thread_num()].push_back(std::tuple<int, int, double>(vertex_idx, segment_idx_to_vgraph_node_idx_ptr[new_segment_idx], dist));
          }
        }
      }

      // Add edges to other segments
      for (int segment_idx2 = 0; segment_idx2 < num_segments_with_dummy; ++segment_idx2) {
        int tw_idx2;
        if (segment_idx2 >= num_segments) {
          tw_idx2 = segment_idx2 - num_segments;
        } else {
          tw_idx2 = segment_to_tw_ptr[segment_idx2];
        }
        if (tw_to_target_ptr(tw_idx) == tw_to_target_ptr(tw_idx2)) {
          continue;
        }

        Vector2d segment2_start_pos;
        if (segment_idx2 >= num_segments) {
          segment2_start_pos = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*tws(tw_idx2, 1);
        } else {
          segment2_start_pos = segment_starts.block(segment_idx2, 1, 1, dim_q).transpose();
        }

        double dist;
        if (is_point_in_polygon(segment2_start_pos, vpolys_per_segment_start[new_segment_idx])) {
          dist = (segment2_start_pos - segment_start_pos).norm();
          edges_to_add_per_thread[omp_get_thread_num()].push_back(std::tuple<int, int, double>(segment_idx_to_vgraph_node_idx_ptr[new_segment_idx], segment_idx_to_vgraph_node_idx_ptr[segment_idx2], dist));

          if (!new_segment_mask[segment_idx2]) {
            // If segment_idx2 isn't a new segment, we are not gonna be adding the edge from segment_idx2 to segment_idx1 later, so add the edge now
            edges_to_add_per_thread[omp_get_thread_num()].push_back(std::tuple<int, int, double>(segment_idx_to_vgraph_node_idx_ptr[segment_idx2], segment_idx_to_vgraph_node_idx_ptr[new_segment_idx], dist));
          }
        }
      }
    }

    for (int new_segment_idx : new_segment_indices) {
      if (new_segment_idx == depot_segment_idx) {
        continue;
      }
      vgraph_adj_list_for_ub.push_back(std::vector<std::pair<int, double>>());
    }

    for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      for (int edge_idx = 0; edge_idx < edges_to_add_per_thread[thread_idx].size(); ++edge_idx) {
        std::tuple<int, int, double> edge_and_cost = edges_to_add_per_thread[thread_idx][edge_idx];
        int node_idx1 = std::get<0>(edge_and_cost);
        int node_idx2 = std::get<1>(edge_and_cost);
        double cost = std::get<2>(edge_and_cost);
        vgraph_adj_list_for_ub[node_idx1].push_back(std::pair<int, double>(node_idx2, cost));
      }
    }

    auto augment_vgraph_stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(augment_vgraph_stop_time - augment_vgraph_start_time).count();
    augment_vgraph_time += (double)nanos/1e9;
    // std::cout << "added edges to vgraph" << std::endl;
  }

  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int segment_idx1 : new_segment_indices) {
    if (segment_start_is_in_obstacle[segment_idx1]) {
      continue;
    }
    // num_obstacle_vertices = vertex_locs.rows() - 1 because the last element of vertex_locs is the depot
    std::shared_ptr<ARAStarData> dijkstra_data = vgraph_dijkstra(vgraph_adj_list_for_ub, vertex_locs.rows() - 1, segment_idx_to_vgraph_node_idx_ptr[segment_idx1]);
    auto seen_nodes = dijkstra_data->get_seen_nodes();
    for (int segment_idx2 = 0; segment_idx2 < num_segments_with_dummy; ++segment_idx2) {
      if (segment_start_is_in_obstacle[segment_idx2]) {
        continue;
      }
      int tw_idx1;
      if (segment_idx1 >= num_segments) {
        tw_idx1 = segment_idx1 - num_segments;
      } else {
        tw_idx1 = segment_to_tw_ptr[segment_idx1];
      }

      int tw_idx2;
      if (segment_idx2 >= num_segments) {
        tw_idx2 = segment_idx2 - num_segments;
      } else {
        tw_idx2 = segment_to_tw_ptr[segment_idx2];
      }
      if (tw_to_target_ptr(tw_idx1) == tw_to_target_ptr(tw_idx2)) {
        continue;
      }

      AStarCell cell(1);
      cell(0) = segment_idx_to_vgraph_node_idx_ptr[segment_idx2];
      double dist = seen_nodes.at(cell)->get_g();

      segment_start_dist_mat(segment_idx1, segment_idx2) = dist;
      if (!new_segment_mask[segment_idx2]) {
        // If segment_idx2 isn't a new segment, we are not gonna be running the search from segment_idx2 to segment_idx1, so populate the reverse distance
        segment_start_dist_mat(segment_idx2, segment_idx1) = dist;
      }
    }
  }

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  segment_start_dist_mat_time += (double)nanos/1e9;
}

void TargetWindowSegmentation::compute_segment_start_dist_mat(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const MatrixXd> &prev_segment_start_dist_mat) {
  auto start_time = std::chrono::high_resolution_clock::now();
  int num_tw = tws.rows();
  int num_segments = num_segments_per_tw.sum();
  // If using polyanya for lower bounds, associate a dummy segment with each tw. Dummy segment has length 0, and starts at the end of the last non-dummy segment for the tw
  int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
  segment_start_dist_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments_with_dummy, num_segments_with_dummy);
  std::vector<std::pair<int, int>> segment_idx_pairs;
  for (int segment_idx1 = 0; segment_idx1 < num_segments; ++segment_idx1) {
    int tw_idx1 = segment_to_tw_ptr(segment_idx1);
    for (int segment_idx2 = segment_idx1 + 1; segment_idx2 < num_segments; ++segment_idx2) {
      int tw_idx2 = segment_to_tw_ptr(segment_idx2);
      if (segment_idx1 != depot_segment_idx && segment_idx2 != depot_segment_idx && tw_to_target_ptr(tw_idx1) == tw_to_target_ptr(tw_idx2)) {
        continue;
      }

      if (do_reuse) {
        int prev_num_segments = prev_segment_starts.rows();
        int prev_segment_idx1 = new_segment_to_prev_segment_ptr(segment_idx1);
        int prev_segment_idx2 = new_segment_to_prev_segment_ptr(segment_idx2);
        if (prev_segment_starts(prev_segment_idx1, 0) == segment_starts(segment_idx1, 0) &&
            prev_segment_starts(prev_segment_idx2, 0) == segment_starts(segment_idx2, 0)) {
          // We already computed the distance from start to start
          segment_start_dist_mat(segment_idx1, segment_idx2) = prev_segment_start_dist_mat(prev_segment_idx1, prev_segment_idx2);
          segment_start_dist_mat(segment_idx2, segment_idx1) = prev_segment_start_dist_mat(prev_segment_idx2, prev_segment_idx1);
        } else {
          // Start to start
          segment_idx_pairs.push_back(std::pair<int, int>(segment_idx1, segment_idx2));
        }

        if (use_vgraph_for_lb) {
          continue;
        }

        if (segment_idx1 != depot_segment_idx && segment_idx1 == tw_to_segment_ptr[tw_idx1].back()) {
          if (prev_segment_starts(prev_segment_idx2, 0) == segment_starts(segment_idx2)) {
            // We already computed the distance from end of tw to start
            segment_start_dist_mat(num_segments + tw_idx1, segment_idx2) = prev_segment_start_dist_mat(prev_num_segments + tw_idx1, prev_segment_idx2);
            segment_start_dist_mat(segment_idx2, num_segments + tw_idx1) = prev_segment_start_dist_mat(prev_segment_idx2, prev_num_segments + tw_idx1);
          } else {
            // End of tw to start
            segment_idx_pairs.push_back(std::pair<int, int>(num_segments + tw_idx1, segment_idx2));
          }

          if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
            // We already computed the distance from end of tw to end of tw
            segment_start_dist_mat(num_segments + tw_idx1, num_segments + tw_idx2) = prev_segment_start_dist_mat(prev_num_segments + tw_idx1, prev_num_segments + tw_idx2);
            segment_start_dist_mat(num_segments + tw_idx2, num_segments + tw_idx1) = prev_segment_start_dist_mat(prev_num_segments + tw_idx2, prev_num_segments + tw_idx1);
          }
        }

        if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
          if (prev_segment_starts(prev_segment_idx1, 0) == segment_starts(segment_idx1)) {
            // We already computed the distance from start to end of tw
            segment_start_dist_mat(segment_idx1, num_segments + tw_idx2) = prev_segment_start_dist_mat(prev_segment_idx1, prev_num_segments + tw_idx2);
            segment_start_dist_mat(num_segments + tw_idx2, segment_idx1) = prev_segment_start_dist_mat(prev_num_segments + tw_idx2, prev_segment_idx1);
          } else {
            // Start to end of tw
            segment_idx_pairs.push_back(std::pair<int, int>(segment_idx1, num_segments + tw_idx2));
          }
        }
      } else {
        // Start to start
        segment_idx_pairs.push_back(std::pair<int, int>(segment_idx1, segment_idx2));

        if (use_vgraph_for_lb) {
          continue;
        }

        if (segment_idx1 != depot_segment_idx && segment_idx1 == tw_to_segment_ptr[tw_idx1].back()) {
          // End of tw to start
          segment_idx_pairs.push_back(std::pair<int, int>(num_segments + tw_idx1, segment_idx2));

          if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
            // End of tw to end of tw
            segment_idx_pairs.push_back(std::pair<int, int>(num_segments + tw_idx1, num_segments + tw_idx2));
          }
        }

        if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
          // Start to end of tw
          segment_idx_pairs.push_back(std::pair<int, int>(segment_idx1, num_segments + tw_idx2));
        }
      }
    }
  }

  Array2d cell_size_arr(cell_size_x, cell_size_y);
  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int segment_pair_idx = 0; segment_pair_idx < segment_idx_pairs.size(); ++segment_pair_idx) {
    int segment_idx1 = segment_idx_pairs[segment_pair_idx].first;
    int segment_idx2 = segment_idx_pairs[segment_pair_idx].second;
    Vector2d start;
    if (segment_idx1 >= num_segments) {
      int tw_idx1 = segment_idx1 - num_segments;
      start = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*tws(tw_idx1, 1) - map_lb;
    } else {
      start = segment_starts.block(segment_idx1, 1, 1, dim_q).transpose() - map_lb;
    }
    start(0) /= cell_size_x;
    start(1) /= cell_size_y;

    Vector2d goal;
    if (segment_idx2 >= num_segments) {
      int tw_idx2 = segment_idx2 - num_segments;
      goal = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*tws(tw_idx2, 1) - map_lb;
    } else {
      goal = segment_starts.block(segment_idx2, 1, 1, dim_q).transpose() - map_lb;
    }
    goal(0) /= cell_size_x;
    goal(1) /= cell_size_y;

    auto polyanya_start_time = std::chrono::high_resolution_clock::now();
    MatrixXd shortest_path = polyanya_wrapper_per_thread[omp_get_thread_num()]->shortest_path(start, goal);
    auto polyanya_stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(polyanya_stop_time - polyanya_start_time).count();

    max_polyanya_time_per_thread(omp_get_thread_num()) = std::max(max_polyanya_time_per_thread(omp_get_thread_num()), (double)nanos/1e9);

    double dist = 0.;
    if (shortest_path.rows() == 0) {
      continue;
    }

    shortest_path.col(0) = ((shortest_path.col(0)*cell_size_arr(0)).array() + map_lb(0)).matrix();
    shortest_path.col(1) = ((shortest_path.col(1)*cell_size_arr(1)).array() + map_lb(1)).matrix();
    for (int path_idx = 0; path_idx < shortest_path.rows() - 1; ++path_idx) {
      dist += (shortest_path.row(path_idx + 1) - shortest_path.row(path_idx)).norm();
    }

    segment_start_dist_mat(segment_idx2, segment_idx1) = dist;
    segment_start_dist_mat(segment_idx1, segment_idx2) = dist;
  }

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  segment_start_dist_mat_time += (double)nanos/1e9;
}

double TargetWindowSegmentation::get_max_polyanya_query_time() {
  return max_polyanya_time_per_thread.maxCoeff();
}

const MatrixXd &TargetWindowSegmentation::get_segment_starts() {
  return segment_starts;
}

const VectorXd &TargetWindowSegmentation::get_segment_end_times() {
  return segment_end_times;
}

int TargetWindowSegmentation::get_depot_segment_idx() {
  return depot_segment_idx;
}

const VectorXi &TargetWindowSegmentation::get_segment_to_tw_ptr() {
  return segment_to_tw_ptr;
}

const std::vector<std::vector<int>> &TargetWindowSegmentation::get_tw_to_segment_ptr() {
  return tw_to_segment_ptr;
}

const std::vector<VectorXd> &TargetWindowSegmentation::get_segment_traversal_costs_per_tw() {
  return segment_traversal_costs_per_tw;
}

const std::vector<std::vector<int>> &TargetWindowSegmentation::get_target_to_segment_ptr() {
  return target_to_segment_ptr;
}

const std::vector<VectorXd> &TargetWindowSegmentation::get_segment_traversal_costs_per_target() {
  return segment_traversal_costs_per_target;
}

const MatrixXd &TargetWindowSegmentation::get_efat_mat() {
  return efat_mat;
}

const MatrixXd &TargetWindowSegmentation::get_lfdt_mat() {
  return lfdt_mat;
}

const MatrixXd &TargetWindowSegmentation::get_cost_lb_mat() {
  return cost_lb_mat;
}

/*
const MatrixXd &TargetWindowSegmentation::get_departure_times_per_cost_lb_mat_edge() {
  return departure_times_per_cost_lb_mat_edge;
}

const MatrixXd &TargetWindowSegmentation::get_arrival_times_per_cost_lb_mat_edge() {
  return arrival_times_per_cost_lb_mat_edge;
}
*/

void TargetWindowSegmentation::set_cost_lb_mat(const Ref<const MatrixXd> &cost_lb_mat) {
  initialized_cost_lb_mat = true;
  this->cost_lb_mat = cost_lb_mat;
}

bool TargetWindowSegmentation::get_initialized_cost_lb_mat() {
  return initialized_cost_lb_mat;
}

const MatrixXd &TargetWindowSegmentation::get_segment_start_cost_mat() {
  return segment_start_cost_mat;
}

const MatrixXd &TargetWindowSegmentation::get_segment_start_dist_mat() {
  return segment_start_dist_mat;
}

double TargetWindowSegmentation::get_segment_start_cost_mat_time() {
  return segment_start_cost_mat_time;
}

double TargetWindowSegmentation::get_segment_start_dist_mat_time() {
  return segment_start_dist_mat_time;
}

double TargetWindowSegmentation::get_critical_point_dist_mat_time() {
  return critical_point_dist_mat_time;
}

double TargetWindowSegmentation::get_critical_point_segment_start_dist_mat_time() {
  return critical_point_segment_start_dist_mat_time;
}

std::shared_ptr<PolyanyaWrapper> TargetWindowSegmentation::get_polyanya_wrapper(int thread_idx) {
  return polyanya_wrapper_per_thread[thread_idx];
}

double TargetWindowSegmentation::get_cell_size_x() {
  return cell_size_x;
}

double TargetWindowSegmentation::get_cell_size_y() {
  return cell_size_y;
}

const Vector2d &TargetWindowSegmentation::get_map_lb() {
  return map_lb;
}

double TargetWindowSegmentation::compute_distance_between_segments_ignoring_timing(int segment_idx1, int segment_idx2) {
  int num_tw = tws.rows();

  double segment1_start_time = segment_starts(segment_idx1, 0);
  double segment1_end_time = segment_end_times(segment_idx1);
  double segment2_start_time = segment_starts(segment_idx2, 0);
  double segment2_end_time = segment_end_times(segment_idx2);

  int tw_idx1 = segment_to_tw_ptr[segment_idx1];
  int tw_idx2 = segment_to_tw_ptr[segment_idx2];

  Vector2d segment1_start_pos;
  Vector2d segment1_end_pos;
  Vector2d segment2_start_pos;
  Vector2d segment2_end_pos;

  if (tw_idx1 == num_tw) {
    segment1_start_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
    segment1_end_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
  } else {
    segment1_start_pos = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*segment1_start_time;
    segment1_end_pos = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*segment1_end_time;
  }

  if (tw_idx2 == num_tw) {
    segment2_start_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
    segment2_end_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
  } else {
    segment2_start_pos = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*segment2_start_time;
    segment2_end_pos = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*segment2_end_time;
  }

  // First, check if obstacle-unaware shortest path is collision-free
  if (tw_idx1 == num_tw && tw_idx2 != num_tw) {
    Vector2d closest_pt;
    double dist = get_closest_point_on_line_segment(closest_pt, segment2_start_pos(0), segment2_start_pos(1), segment2_end_pos(0), segment2_end_pos(1), segment1_start_pos(0), segment1_start_pos(1));
    if (dist == 0 || is_point_in_polygon(closest_pt, vpolys_per_segment_start[depot_segment_idx])){
      return dist;
    }
  } else if (tw_idx1 != num_tw && tw_idx2 == num_tw) {
    Vector2d closest_pt;
    double dist = get_closest_point_on_line_segment(closest_pt, segment1_start_pos(0), segment1_start_pos(1), segment1_end_pos(0), segment1_end_pos(1), segment2_start_pos(0), segment2_start_pos(1));
    if (dist == 0 || is_point_in_polygon(closest_pt, vpolys_per_segment_start[depot_segment_idx])){
      return dist;
    }
  } else if (tw_idx1 != num_tw && tw_idx2 != num_tw) {
    double x1i = segment1_start_pos(0);
    double y1i = segment1_start_pos(1);
    double x1f = segment1_end_pos(0);
    double y1f = segment1_end_pos(1);

    double x2i = segment2_start_pos(0);
    double y2i = segment2_start_pos(1);
    double x2f = segment2_end_pos(0);
    double y2f = segment2_end_pos(1);

    Vector2d min_dist_segment_pt1;
    Vector2d min_dist_segment_pt2;
    double dist = min_dist_segment_connecting_line_segments(min_dist_segment_pt1,
                                                            min_dist_segment_pt2,
                                                            x1i, y1i, x1f, y1f,
                                                            x2i, y2i, x2f, y2f);

    if (dist == 0) {
      return dist;
    }
    if (min_dist_segment_pt1(0) == x1i && min_dist_segment_pt1(1) == y1i) {
      const MatrixXd &vpoly_start1 = vpolys_per_segment_start[segment_idx1];
      if (is_point_in_polygon(min_dist_segment_pt2, vpoly_start1)) {
        /*
        std::cout << "case1" << std::endl;
        Vector2d intersect_pos;
        if (raycast(occupancy, min_dist_segment_pt2, min_dist_segment_pt1, map_lb, cell_size_x, cell_size_y, intersect_pos) != 1) {
          throw std::runtime_error("Inconsistency with raycast result");
        }
        */
        return dist;
      }
    } else if (min_dist_segment_pt1(0) == x1f && min_dist_segment_pt1(1) == y1f) {
      const MatrixXd &vpoly_end1 = segment_idx1 == tw_to_segment_ptr[tw_idx1].back() ? tw_end_vpolys[tw_idx1] : vpolys_per_segment_start[segment_idx1 + 1];
      if (is_point_in_polygon(min_dist_segment_pt2, vpoly_end1)) {
        /*
        std::cout << "case2" << std::endl;
        Vector2d intersect_pos;
        if (raycast(occupancy, min_dist_segment_pt2, min_dist_segment_pt1, map_lb, cell_size_x, cell_size_y, intersect_pos) != 1) {
          throw std::runtime_error("Inconsistency with raycast result");
        }
        */
        return dist;
      }
    } else if (min_dist_segment_pt2(0) == x2i && min_dist_segment_pt2(1) == y2i) {
      const MatrixXd &vpoly_start2 = vpolys_per_segment_start[segment_idx2];
      if (is_point_in_polygon(min_dist_segment_pt1, vpoly_start2)) {
        /*
        std::cout << "case3" << std::endl;
        Vector2d intersect_pos;
        if (raycast(occupancy, min_dist_segment_pt2, min_dist_segment_pt1, map_lb, cell_size_x, cell_size_y, intersect_pos) != 1) {
          throw std::runtime_error("Inconsistency with raycast result");
        }
        */
        return dist;
      }
    } else if (min_dist_segment_pt2(0) == x2f && min_dist_segment_pt2(1) == y2f) {
      const MatrixXd &vpoly_end2 = segment_idx2 == tw_to_segment_ptr[tw_idx2].back() ? tw_end_vpolys[tw_idx2] : vpolys_per_segment_start[segment_idx2 + 1];
      if (is_point_in_polygon(min_dist_segment_pt1, vpoly_end2)) {
        /*
        std::cout << "case4" << std::endl;
        Vector2d intersect_pos;
        if (raycast(occupancy, min_dist_segment_pt2, min_dist_segment_pt1, map_lb, cell_size_x, cell_size_y, intersect_pos) != 1) {
          throw std::runtime_error("Inconsistency with raycast result");
        }
        */
        return dist;
      }
    }
    /*
    Vector2d intersect_pos;
    if (raycast(occupancy, min_dist_segment_pt2, min_dist_segment_pt1, map_lb, cell_size_x, cell_size_y, intersect_pos) == 1) {
      throw std::runtime_error("Inconsistency with raycast result");
    }
    */
  } else {
    throw std::runtime_error("Searching for path from depot to depot");
  }

  int node_idx1;
  if (tw_idx1 != num_tw) {
    // Not depot
    node_idx1 = num_original_vgraph_vertices + segment_idx1 - 1;
  } else {
    // Depot
    node_idx1 = depot_vgraph_vertex_idx;
  }

  int node_idx2;
  if (tw_idx2 != num_tw) {
    // Not depot
    node_idx2 = num_original_vgraph_vertices + segment_idx2 - 1;
  } else {
    // Depot
    node_idx2 = depot_vgraph_vertex_idx;
  }

  double dist = segment_to_segment_astar(vgraph_adj_list, vertex_locs, segment2_start_pos, segment2_end_pos, num_original_vgraph_vertices, depot_vgraph_vertex_idx, node_idx1, node_idx2);

  return dist;
}

double TargetWindowSegmentation::compute_distance_between_segments_ignoring_timing_polyanya(int segment_idx1, int segment_idx2, double &segment1_time, double &segment2_time) {
  int num_tw = tws.rows();

  double segment1_start_time = segment_starts(segment_idx1, 0);
  double segment1_end_time = segment_end_times(segment_idx1);
  double segment2_start_time = segment_starts(segment_idx2, 0);
  double segment2_end_time = segment_end_times(segment_idx2);

  int tw_idx1 = segment_to_tw_ptr[segment_idx1];
  int tw_idx2 = segment_to_tw_ptr[segment_idx2];

  Vector2d segment1_start_pos = segment_starts.block<1, 2>(segment_idx1, 1);
  Vector2d segment1_end_pos;
  Vector2d segment2_start_pos = segment_starts.block<1, 2>(segment_idx2, 1);
  Vector2d segment2_end_pos;

  if (tw_idx1 == num_tw) {
    segment1_end_pos = segment1_start_pos;
  } else {
    segment1_end_pos = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*segment1_end_time;
  }

  if (tw_idx2 == num_tw) {
    segment2_end_pos = segment2_start_pos;
  } else {
    segment2_end_pos = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*segment2_end_time;
  }

  if (tw_idx1 != num_tw && tw_idx2 != num_tw) {
    // First, check if obstacle-unaware shortest path is collision-free
    double x1i = segment1_start_pos(0);
    double y1i = segment1_start_pos(1);
    double x1f = segment1_end_pos(0);
    double y1f = segment1_end_pos(1);

    double x2i = segment2_start_pos(0);
    double y2i = segment2_start_pos(1);
    double x2f = segment2_end_pos(0);
    double y2f = segment2_end_pos(1);

    Vector2d min_dist_segment_pt1;
    Vector2d min_dist_segment_pt2;
    double dist = min_dist_segment_connecting_line_segments(min_dist_segment_pt1,
                                                            min_dist_segment_pt2,
                                                            x1i, y1i, x1f, y1f,
                                                            x2i, y2i, x2f, y2f);

    Vector2d intersect_pos;
    if (dist == 0 || raycast(occupancy, min_dist_segment_pt2, min_dist_segment_pt1, map_lb, cell_size_x, cell_size_y, intersect_pos) == 1) {
      double segment1_dist = (segment1_end_pos - segment1_start_pos).norm();
      double segment2_dist = (segment2_end_pos - segment2_start_pos).norm();

      double percent1;
      if (segment1_dist < 1e-4) {
        percent1 = 1.;
      } else {
        percent1 = (min_dist_segment_pt1 - segment1_start_pos).dot(segment1_end_pos - segment1_start_pos)/(segment1_dist*segment1_dist);
      }

      if (percent1 < -1e4 || percent1 > 1 + 1e-4) {
        throw std::runtime_error("percent1 < -1e4 || percent1 > 1 + 1e-4");
      }

      double percent2;
      if (segment2_dist < 1e-4) {
        percent2 = 1.;
      } else {
        percent2 = (min_dist_segment_pt2 - segment2_start_pos).dot(segment2_end_pos - segment2_start_pos)/(segment2_dist*segment2_dist);
      }

      if (percent2 < -1e4 || percent2 > 1 + 1e-4) {
        throw std::runtime_error("percent2 < -1e4 || percent2 > 1 + 1e-4");
      }

      segment1_time = (1 - percent1)*segment1_start_time + percent1*segment1_end_time;
      segment2_time = (1 - percent2)*segment2_start_time + percent2*segment2_end_time;
      return dist;
    }
  }

  int num_segments = num_segments_per_tw.sum();

  // Start-to-start
  double dist = segment_start_dist_mat(segment_idx1, segment_idx2);
  segment1_time = segment_starts(segment_idx1, 0);
  segment2_time = segment_starts(segment_idx2, 0);

  // End-to-start
  if (tw_idx1 != num_tw) {
    if (segment_idx1 == tw_to_segment_ptr[tw_idx1].back()) {
      if (segment_start_dist_mat(num_segments + tw_idx1, segment_idx2) < dist) {
        dist = segment_start_dist_mat(num_segments + tw_idx1, segment_idx2);
        segment1_time = segment1_end_time;
        segment2_time = segment2_start_time;
      }
    } else {
      if (segment_start_dist_mat(segment_idx1 + 1, segment_idx2) < dist) {
        dist = segment_start_dist_mat(segment_idx1 + 1, segment_idx2);
        segment1_time = segment1_end_time;
        segment2_time = segment2_start_time;
      }
    }
  }

  // Start-to-end
  if (tw_idx2 != num_tw) {
    if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
      if (segment_start_dist_mat(segment_idx1, num_segments + tw_idx2) < dist) {
        dist = segment_start_dist_mat(segment_idx1, num_segments + tw_idx2);
        segment1_time = segment1_start_time;
        segment2_time = segment2_end_time;
      }
    } else {
      if (segment_start_dist_mat(segment_idx1, segment_idx2 + 1) < dist) {
        dist = segment_start_dist_mat(segment_idx1, segment_idx2 + 1);
        segment1_time = segment1_start_time;
        segment2_time = segment2_end_time;
      }
    }
  }

  // End-to-end
  if (tw_idx1 != num_tw && tw_idx2 != num_tw) {
    if (segment_idx1 == tw_to_segment_ptr[tw_idx1].back()) {
      if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
        if (segment_start_dist_mat(num_segments + tw_idx1, num_segments + tw_idx2) < dist) {
          dist = segment_start_dist_mat(num_segments + tw_idx1, num_segments + tw_idx2);
          segment1_time = segment1_end_time;
          segment2_time = segment2_end_time;
        }
      } else {
        if (segment_start_dist_mat(num_segments + tw_idx1, segment_idx2 + 1) < dist) {
          dist = segment_start_dist_mat(num_segments + tw_idx1, segment_idx2 + 1);
          segment1_time = segment1_end_time;
          segment2_time = segment2_end_time;
        }
      }
    } else {
      if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
        if (segment_start_dist_mat(segment_idx1 + 1, num_segments + tw_idx2) < dist) {
          dist = segment_start_dist_mat(segment_idx1 + 1, num_segments + tw_idx2);
          segment1_time = segment1_end_time;
          segment2_time = segment2_end_time;
        }
      } else {
        if (segment_start_dist_mat(segment_idx1 + 1, segment_idx2 + 1) < dist) {
          dist = segment_start_dist_mat(segment_idx1 + 1, segment_idx2 + 1);
          segment1_time = segment_end_times(segment_idx1);
          segment2_time = segment_end_times(segment_idx2);
        }
      }
    }
  }

  if (tw_idx1 != num_tw) {
    for (int critical_time_idx1 : tw_to_critical_time_ptr[tw_idx1]) {
      double critical_time1 = critical_times[critical_time_idx1];
      if (segment_starts(segment_idx1, 0) < critical_time1 && critical_time1 < segment_end_times(segment_idx1)) {
        // Critical time to start
        if (critical_point_segment_start_dist_mat(critical_time_idx1, segment_idx2) < dist) {
          dist = critical_point_segment_start_dist_mat(critical_time_idx1, segment_idx2);
          segment1_time = critical_time1;
          segment2_time = segment2_start_time;
        }

        if (tw_idx2 != num_tw) {
          // Critical time to end
          if (segment_idx2 == tw_to_segment_ptr[tw_idx2].back()) {
            if (critical_point_segment_start_dist_mat(critical_time_idx1, num_segments + tw_idx2) < dist) {
              dist = critical_point_segment_start_dist_mat(critical_time_idx1, num_segments + tw_idx2);
              segment1_time = critical_time1;
              segment2_time = segment2_end_time;
            }
          } else {
            if (critical_point_segment_start_dist_mat(critical_time_idx1, segment_idx2 + 1) < dist) {
              dist = critical_point_segment_start_dist_mat(critical_time_idx1, segment_idx2 + 1);
              segment1_time = critical_time1;
              segment2_time = segment2_end_time;
            }
          }

          for (int critical_time_idx2 : tw_to_critical_time_ptr[tw_idx2]) {
            double critical_time2 = critical_times[critical_time_idx2];
            if (segment_starts(segment_idx2, 0) < critical_time2 && critical_time2 < segment_end_times(segment_idx2)) {
              // Critical time to critical time
              if (critical_point_dist_mat(critical_time_idx1, critical_time_idx2) < dist) {
                dist = critical_point_dist_mat(critical_time_idx1, critical_time_idx2);
                segment1_time = critical_time1;
                segment2_time = critical_time2;
              }
            }
          }
        }
      }
    }
  }

  if (tw_idx2 != num_tw) {
    for (int critical_time_idx2 : tw_to_critical_time_ptr[tw_idx2]) {
      double critical_time2 = critical_times[critical_time_idx2];
      if (segment_starts(segment_idx2, 0) < critical_time2 && critical_time2 < segment_end_times(segment_idx2)) {
        // Start to critical time
        if (critical_point_segment_start_dist_mat(critical_time_idx2, segment_idx1) < dist) {
          dist = critical_point_segment_start_dist_mat(critical_time_idx2, segment_idx1);
          segment1_time = segment1_start_time;
          segment2_time = critical_time2;
        }

        if (tw_idx1 != num_tw) {
          // End to critical time
          if (segment_idx1 == tw_to_segment_ptr[tw_idx1].back()) {
            if (critical_point_segment_start_dist_mat(critical_time_idx2, num_segments + tw_idx1) < dist) {
              dist = critical_point_segment_start_dist_mat(critical_time_idx2, num_segments + tw_idx1);
              segment1_time = segment1_end_time;
              segment2_time = critical_time2;
            }
          } else {
            if (critical_point_segment_start_dist_mat(critical_time_idx2, segment_idx1 + 1) < dist) {
              dist = critical_point_segment_start_dist_mat(critical_time_idx2, segment_idx1 + 1);
              segment1_time = segment1_end_time;
              segment2_time = critical_time2;
            }
          }
        }
      }
    }
  }

  return dist;
}

void TargetWindowSegmentation::initialize_vgraph(const Ref<const VectorXl> &vgraph_indptr,
                                                 const Ref<const VectorXl> &vgraph_indices,
                                                 const Ref<const VectorXd> &vgraph_data,
                                                 const Ref<const MatrixXd> &vertex_locs,
                                                 int depot_vertex_idx,
                                                 const std::vector<py::array_t<long>> &visible_vertices_per_tw,
                                                 const std::vector<py::array_t<double>> &visible_intervals_per_tw,
                                                 std::shared_ptr<VisibilityWrapper> visibility_wrapper) {
  this->vertex_locs = vertex_locs;
  this->depot_vgraph_vertex_idx = depot_vertex_idx;
  this->visibility_wrapper = visibility_wrapper;
  if (depot_vertex_idx != vertex_locs.rows() - 1) {
    throw std::runtime_error("depot_vertex_idx != vertex_locs.rows() - 1");
  }

  this->visible_vertices_per_tw.resize(visible_vertices_per_tw.size());
  this->visible_intervals_per_tw.resize(visible_intervals_per_tw.size());
  int num_tw = tws.rows();
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    auto visible_vertices = visible_vertices_per_tw[tw_idx].unchecked<1>();
    auto visible_intervals = visible_intervals_per_tw[tw_idx].unchecked<2>();
    if (visible_vertices.size() != visible_intervals.shape(0)) {
      throw std::runtime_error("visible_vertices.size() != visible_intervals.rows()");
    }
    if (visible_intervals.shape(1) != 2) {
      throw std::runtime_error("visible_intervals.shape(1) != 2");
    }
    this->visible_vertices_per_tw[tw_idx].resize(visible_vertices.size());
    this->visible_intervals_per_tw[tw_idx].resize(visible_vertices.size());
    for (int visible_vertex_idx = 0; visible_vertex_idx < visible_vertices.size(); ++visible_vertex_idx) {
      this->visible_vertices_per_tw[tw_idx][visible_vertex_idx] = visible_vertices(visible_vertex_idx);
      this->visible_intervals_per_tw[tw_idx][visible_vertex_idx] = Vector2d(visible_intervals(visible_vertex_idx, 0), visible_intervals(visible_vertex_idx, 1));
    }
  }

  vgraph_adj_list = std::vector<std::vector<std::pair<int, double>>>(vgraph_indptr.size() - 1);
  for (int node_idx = 0; node_idx < vgraph_indptr.size() - 1; ++node_idx) {
    for (int col_idx = vgraph_indptr(node_idx); col_idx < vgraph_indptr(node_idx + 1); ++col_idx) {
      vgraph_adj_list[node_idx].push_back(std::pair<int, double>(vgraph_indices(col_idx), vgraph_data(col_idx)));
    }
  }
  num_original_vgraph_vertices = vgraph_adj_list.size();
  if (use_vgraph_for_ub) {
    for (int vertex_idx = 0; vertex_idx < vertex_locs.rows(); ++vertex_idx) {
      vertex_loc_to_idx_map[std::pair<double, double>(vertex_locs(vertex_idx, 0), vertex_locs(vertex_idx, 1))] = vertex_idx;
    }
  }
  initialized_vgraph = true;
  initialized_vertex_locs = true;

  if (use_vgraph_for_ub || use_vgraph_for_lb) {
    if (visibility_wrapper == nullptr) {
      throw std::runtime_error("use_vgraph_for_ub && visibility_wrapper == nullptr");
    }
    int num_segments = segment_starts.rows();
    int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
    vpolys_per_segment_start.resize(num_segments_with_dummy);
    segment_start_is_in_obstacle.resize(num_segments_with_dummy);
    #pragma omp parallel for
    for (int segment_idx = 0; segment_idx < num_segments_with_dummy; ++segment_idx) {
      Vector2d pos;
      if (segment_idx < num_segments) {
        pos = segment_starts.block(segment_idx, 1, 1, 2).transpose();
      } else {
        int tw_idx = segment_idx - num_segments;
        pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 1);
      }
      if (visibility_wrapper->point_in_obstacle(pos)) {
        segment_start_is_in_obstacle[segment_idx] = true;
        vpolys_per_segment_start[segment_idx] = MatrixXd::Zero(0, 4);
      } else {
        segment_start_is_in_obstacle[segment_idx] = false;
        vpolys_per_segment_start[segment_idx] = visibility_wrapper->visibility_polygon_interior(pos);
      }
    }

    tw_end_vpolys.resize(num_tw);
    if (num_segments_with_dummy == num_segments + num_tw) {
      for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
        tw_end_vpolys[tw_idx] = vpolys_per_segment_start[num_segments + tw_idx];
      }
    } else {
      #pragma omp parallel for
      for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
        Vector2d pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 1);
        if (visibility_wrapper->point_in_obstacle(pos)) {
          tw_end_vpolys[tw_idx] = MatrixXd::Zero(0, 4);
        } else {
          tw_end_vpolys[tw_idx] = visibility_wrapper->visibility_polygon_interior(pos);
        }
      }
    }
  }

  if (use_vgraph_for_ub) {
    vgraph_adj_list_for_ub = vgraph_adj_list;
    int num_segments = segment_starts.rows();
    int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
    segment_idx_to_vgraph_node_idx_ptr.resize(num_segments_with_dummy);
    #pragma omp parallel for
    for (int segment_idx = 0; segment_idx < num_segments_with_dummy; ++segment_idx) {
      if (segment_idx == depot_segment_idx) {
        // Depot is already in vgraph
        segment_idx_to_vgraph_node_idx_ptr[segment_idx] = depot_vgraph_vertex_idx;
      } else {
        segment_idx_to_vgraph_node_idx_ptr[segment_idx] = num_original_vgraph_vertices + segment_idx - 1;
      }
    }
  }

  successor_mask_per_thread.resize(num_threads);
  for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
    successor_mask_per_thread[thread_idx].resize(num_original_vgraph_vertices);
    for (int vertex_idx = 0; vertex_idx < num_original_vgraph_vertices - 1; ++vertex_idx) {
      successor_mask_per_thread[thread_idx][vertex_idx] = -1;
    }
    int vertex_idx = depot_vgraph_vertex_idx;
    successor_mask_per_thread[thread_idx][vertex_idx] = -2;
  }
}

void TargetWindowSegmentation::initialize_vgraph_no_segments(const Ref<const VectorXl> &vgraph_indptr,
                                                             const Ref<const VectorXl> &vgraph_indices,
                                                             const Ref<const VectorXd> &vgraph_data,
                                                             const Ref<const MatrixXd> &vertex_locs,
                                                             int depot_vertex_idx,
                                                             const std::vector<py::array_t<long>> &visible_vertices_per_tw,
                                                             const std::vector<py::array_t<double>> &visible_intervals_per_tw,
                                                             std::shared_ptr<VisibilityWrapper> visibility_wrapper) {
  this->vertex_locs = vertex_locs;
  this->depot_vgraph_vertex_idx = depot_vertex_idx;
  this->visibility_wrapper = visibility_wrapper;
  if (depot_vertex_idx != vertex_locs.rows() - 1) {
    throw std::runtime_error("depot_vertex_idx != vertex_locs.rows() - 1");
  }

  this->visible_vertices_per_tw.resize(visible_vertices_per_tw.size());
  this->visible_intervals_per_tw.resize(visible_intervals_per_tw.size());
  int num_tw = tws.rows();
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    auto visible_vertices = visible_vertices_per_tw[tw_idx].unchecked<1>();
    auto visible_intervals = visible_intervals_per_tw[tw_idx].unchecked<2>();
    if (visible_vertices.size() != visible_intervals.shape(0)) {
      throw std::runtime_error("visible_vertices.size() != visible_intervals.rows()");
    }
    if (visible_intervals.shape(1) != 2) {
      throw std::runtime_error("visible_intervals.shape(1) != 2");
    }
    this->visible_vertices_per_tw[tw_idx].resize(visible_vertices.size());
    this->visible_intervals_per_tw[tw_idx].resize(visible_vertices.size());
    for (int visible_vertex_idx = 0; visible_vertex_idx < visible_vertices.size(); ++visible_vertex_idx) {
      this->visible_vertices_per_tw[tw_idx][visible_vertex_idx] = visible_vertices(visible_vertex_idx);
      this->visible_intervals_per_tw[tw_idx][visible_vertex_idx] = Vector2d(visible_intervals(visible_vertex_idx, 0), visible_intervals(visible_vertex_idx, 1));
    }
  }

  vgraph_adj_list = std::vector<std::vector<std::pair<int, double>>>(vgraph_indptr.size() - 1);
  for (int node_idx = 0; node_idx < vgraph_indptr.size() - 1; ++node_idx) {
    for (int col_idx = vgraph_indptr(node_idx); col_idx < vgraph_indptr(node_idx + 1); ++col_idx) {
      vgraph_adj_list[node_idx].push_back(std::pair<int, double>(vgraph_indices(col_idx), vgraph_data(col_idx)));
    }
  }
  num_original_vgraph_vertices = vgraph_adj_list.size();
  if (use_vgraph_for_ub) {
    for (int vertex_idx = 0; vertex_idx < vertex_locs.rows(); ++vertex_idx) {
      vertex_loc_to_idx_map[std::pair<double, double>(vertex_locs(vertex_idx, 0), vertex_locs(vertex_idx, 1))] = vertex_idx;
    }
  }
  initialized_vgraph = true;
  initialized_vertex_locs = true;
}

void TargetWindowSegmentation::compute_segment_start_vpolys_and_vgraph_node_indices() {
  int num_tw = tws.rows();
  if (use_vgraph_for_ub || use_vgraph_for_lb) {
    if (visibility_wrapper == nullptr) {
      throw std::runtime_error("use_vgraph_for_ub && visibility_wrapper == nullptr");
    }
    int num_segments = segment_starts.rows();
    int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
    vpolys_per_segment_start.resize(num_segments_with_dummy);
    segment_start_is_in_obstacle.resize(num_segments_with_dummy);
    #pragma omp parallel for
    for (int segment_idx = 0; segment_idx < num_segments_with_dummy; ++segment_idx) {
      Vector2d pos;
      if (segment_idx < num_segments) {
        pos = segment_starts.block(segment_idx, 1, 1, 2).transpose();
      } else {
        int tw_idx = segment_idx - num_segments;
        pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 1);
      }
      if (visibility_wrapper->point_in_obstacle(pos)) {
        segment_start_is_in_obstacle[segment_idx] = true;
        vpolys_per_segment_start[segment_idx] = MatrixXd::Zero(0, 4);
      } else {
        segment_start_is_in_obstacle[segment_idx] = false;
        vpolys_per_segment_start[segment_idx] = visibility_wrapper->visibility_polygon_interior(pos);
      }
    }
  }

  if (use_vgraph_for_ub) {
    vgraph_adj_list_for_ub = vgraph_adj_list;
    int num_segments = segment_starts.rows();
    int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
    segment_idx_to_vgraph_node_idx_ptr.resize(num_segments_with_dummy);
    #pragma omp parallel for
    for (int segment_idx = 0; segment_idx < num_segments_with_dummy; ++segment_idx) {
      if (segment_idx == depot_segment_idx) {
        // Depot is already in vgraph
        segment_idx_to_vgraph_node_idx_ptr[segment_idx] = depot_vgraph_vertex_idx;
      } else {
        segment_idx_to_vgraph_node_idx_ptr[segment_idx] = num_original_vgraph_vertices + segment_idx - 1;
      }
    }
  }
}

void TargetWindowSegmentation::initialize_vertex_locs(const Ref<const MatrixXd> &vertex_locs) {
  this->vertex_locs = vertex_locs;
  initialized_vertex_locs = true;
}

void TargetWindowSegmentation::compute_segment_cost_lb_mat() {
  int num_segments = num_segments_per_tw.sum();
  std::vector<int> new_segment_indices(num_segments);
  for (int segment_idx = 0; segment_idx < num_segments; ++segment_idx) {
    new_segment_indices[segment_idx] = segment_idx;
  }
  compute_segment_cost_lb_mat(false, VectorXl::Zero(0), MatrixXd::Zero(0, 0), VectorXd::Zero(0), MatrixXd::Zero(0, 0), new_segment_indices);
}

void TargetWindowSegmentation::compute_segment_cost_lb_mat(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const VectorXd> &prev_segment_end_times, const Ref<const MatrixXd> &prev_segment_cost_lb_mat, const std::vector<int> &new_segment_indices) {
  if (!initialized_vgraph) {
    throw std::runtime_error("compute_segment_cost_lb_mat called without initializing vgraph");
  }
  int num_segments = num_segments_per_tw.sum();

  cost_lb_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, num_segments);

  auto augment_vgraph_start_time = std::chrono::high_resolution_clock::now();

  // Add one node per segment (except depot segment, because we already have a depot node)
  vgraph_adj_list.resize(num_original_vgraph_vertices + num_segments - 1);

  omp_set_num_threads(num_threads);
  std::vector<std::vector<std::tuple<int, int, double>>> edges_to_add_per_thread(num_threads);

  #pragma omp parallel for
  for (int segment_idx = 0; segment_idx < num_segments; ++segment_idx) {
    if (segment_idx == depot_segment_idx) {
      continue;
    }

    int tw_idx = segment_to_tw_ptr[segment_idx];

    int prev_vertex_idx = -1;
    double dist = std::numeric_limits<double>::infinity();
    for (int visible_vertex_idx = 0; visible_vertex_idx < visible_vertices_per_tw[tw_idx].size(); ++visible_vertex_idx) {
      int vertex_idx = visible_vertices_per_tw[tw_idx][visible_vertex_idx];
      if (vertex_idx == depot_vgraph_vertex_idx) {
        // Don't connect segments to the depot. To make sure the implementation matches the paper, we'll
        // first compute the shortest path from depot to segment ignoring obstaces, and if that's collision-free,
        // we'll return that path. Otherwise, we'll search the vgraph
        continue;
      }
      const Ref<const Vector2d> &interval = visible_intervals_per_tw[tw_idx][visible_vertex_idx];
      if (vertex_idx != prev_vertex_idx) {
        // This assumes that repeated vertices in visible_vertices appear contiguously
        if (prev_vertex_idx != -1 && std::isfinite(dist)) {
          int segment_node_idx = num_original_vgraph_vertices + segment_idx - 1;
          edges_to_add_per_thread[omp_get_thread_num()].push_back(std::tuple<int, int, double>(segment_node_idx, prev_vertex_idx, dist));
        }

        dist = std::numeric_limits<double>::infinity();
      }
      prev_vertex_idx = vertex_idx;

      if (segment_end_times(segment_idx) < interval(0) || segment_starts(segment_idx, 0) > interval(1)) {
        continue;
      }

      double t0_clip = clip(segment_starts(segment_idx, 0), interval(0), interval(1));
      double tf_clip = clip(segment_end_times(segment_idx), interval(0), interval(1));

      Vector2d p0_clip = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*t0_clip;
      Vector2d pf_clip = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tf_clip;
      dist = std::min(dist, dist_point_to_line_segment(p0_clip(0), p0_clip(1), pf_clip(0), pf_clip(1), vertex_locs(vertex_idx, 0), vertex_locs(vertex_idx, 1)));
    }

    if (prev_vertex_idx != -1 && std::isfinite(dist)) {
      int segment_node_idx = num_original_vgraph_vertices + segment_idx - 1;
      edges_to_add_per_thread[omp_get_thread_num()].push_back(std::tuple<int, int, double>(segment_node_idx, prev_vertex_idx, dist));
    }
  }

  for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
    for (int edge_idx = 0; edge_idx < edges_to_add_per_thread[thread_idx].size(); ++edge_idx) {
      std::tuple<int, int, double> edge_and_cost = edges_to_add_per_thread[thread_idx][edge_idx];
      int node_idx1 = std::get<0>(edge_and_cost);
      int node_idx2 = std::get<1>(edge_and_cost);
      double cost = std::get<2>(edge_and_cost);
      vgraph_adj_list[node_idx1].push_back(std::pair<int, double>(node_idx2, cost));
      vgraph_adj_list[node_idx2].push_back(std::pair<int, double>(node_idx1, cost));
    }
  }
  auto augment_vgraph_stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(augment_vgraph_stop_time - augment_vgraph_start_time).count();
  augment_vgraph_time += (double)nanos/1e9;

  bool use_dijkstra = true;

  std::vector<std::pair<int, int>> segment_idx_pairs;
  if (!use_dijkstra) {
    auto segment_pairs_start_time = std::chrono::high_resolution_clock::now();

    for (int segment_idx1 = 0; segment_idx1 < num_segments; ++segment_idx1) {
      for (int segment_idx2 = segment_idx1 + 1; segment_idx2 < num_segments; ++segment_idx2) {
        if (segment_idx1 != depot_segment_idx && segment_idx2 != depot_segment_idx && tw_to_target_ptr(segment_to_tw_ptr(segment_idx1)) == tw_to_target_ptr(segment_to_tw_ptr(segment_idx2))) {
          continue;
        }
        if (do_reuse) {
          int prev_num_segments = prev_segment_starts.rows();
          int prev_segment_idx1 = new_segment_to_prev_segment_ptr(segment_idx1);
          int prev_segment_idx2 = new_segment_to_prev_segment_ptr(segment_idx2);
          if (prev_segment_starts(prev_segment_idx1, 0) == segment_starts(segment_idx1, 0) &&
              prev_segment_starts(prev_segment_idx2, 0) == segment_starts(segment_idx2, 0) &&
              prev_segment_end_times(prev_segment_idx1) == segment_end_times(segment_idx1) &&
              prev_segment_end_times(prev_segment_idx2) == segment_end_times(segment_idx2)) {
            // We already computed the distance
            cost_lb_mat(segment_idx1, segment_idx2) = prev_segment_cost_lb_mat(prev_segment_idx1, prev_segment_idx2);
            cost_lb_mat(segment_idx2, segment_idx1) = prev_segment_cost_lb_mat(prev_segment_idx2, prev_segment_idx1);
          } else {
            // Start to start
            segment_idx_pairs.push_back(std::pair<int, int>(segment_idx1, segment_idx2));
          }
        } else {
          segment_idx_pairs.push_back(std::pair<int, int>(segment_idx1, segment_idx2));
        }
      }
    }

    auto segment_pairs_stop_time = std::chrono::high_resolution_clock::now();
    nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(segment_pairs_stop_time - segment_pairs_start_time).count();
    segment_pairs_for_cost_lb_time += (double)nanos/1e9;
  } else if (do_reuse) {
    for (int segment_idx1 = 0; segment_idx1 < num_segments; ++segment_idx1) {
      for (int segment_idx2 = segment_idx1 + 1; segment_idx2 < num_segments; ++segment_idx2) {
        if (segment_idx1 != depot_segment_idx && segment_idx2 != depot_segment_idx && tw_to_target_ptr(segment_to_tw_ptr(segment_idx1)) == tw_to_target_ptr(segment_to_tw_ptr(segment_idx2))) {
          continue;
        }
        int prev_num_segments = prev_segment_starts.rows();
        int prev_segment_idx1 = new_segment_to_prev_segment_ptr(segment_idx1);
        int prev_segment_idx2 = new_segment_to_prev_segment_ptr(segment_idx2);
        if (prev_segment_starts(prev_segment_idx1, 0) == segment_starts(segment_idx1, 0) &&
            prev_segment_starts(prev_segment_idx2, 0) == segment_starts(segment_idx2, 0) &&
            prev_segment_end_times(prev_segment_idx1) == segment_end_times(segment_idx1) &&
            prev_segment_end_times(prev_segment_idx2) == segment_end_times(segment_idx2)) {
          // We already computed the distance
          cost_lb_mat(segment_idx1, segment_idx2) = prev_segment_cost_lb_mat(prev_segment_idx1, prev_segment_idx2);
          cost_lb_mat(segment_idx2, segment_idx1) = prev_segment_cost_lb_mat(prev_segment_idx2, prev_segment_idx1);
        }
      }
    }
  }

  auto segment_cost_lb_mat_start_time = std::chrono::high_resolution_clock::now();

  if (use_dijkstra) {
    int num_tw = tws.rows();
    std::vector<bool> new_segment_mask(num_segments, false);
    for (int segment_idx : new_segment_indices) {
      new_segment_mask[segment_idx] = true;
    }

    for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      int prev_size = successor_mask_per_thread[thread_idx].size();
      successor_mask_per_thread[thread_idx].resize(vgraph_adj_list.size());
      for (int vgraph_node_idx = prev_size; vgraph_node_idx < vgraph_adj_list.size(); ++vgraph_node_idx) {
        successor_mask_per_thread[thread_idx][vgraph_node_idx] = -2;
      }
    }

    omp_set_num_threads(num_threads);
    #pragma omp parallel for
    for (int segment_idx1 : new_segment_indices) {
      int segment_node_idx1 = num_original_vgraph_vertices + segment_idx1 - 1;
      successor_mask_per_thread[omp_get_thread_num()][segment_node_idx1] = -1;
      std::shared_ptr<ARAStarData> dijkstra_data = vgraph_dijkstra_successor_mask(vgraph_adj_list, num_original_vgraph_vertices - 1, segment_node_idx1, successor_mask_per_thread[omp_get_thread_num()]);

      double segment1_start_time = segment_starts(segment_idx1, 0);
      double segment1_end_time = segment_end_times(segment_idx1);
      int tw_idx1 = segment_to_tw_ptr[segment_idx1];
      Vector2d segment1_start_pos;
      Vector2d segment1_end_pos;

      if (tw_idx1 == num_tw) {
        segment1_start_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
        segment1_end_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
      } else {
        segment1_start_pos = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*segment1_start_time;
        segment1_end_pos = tw_p0.row(tw_idx1).transpose() + tw_vels.row(tw_idx1).transpose()*segment1_end_time;
      }

      auto seen_nodes = dijkstra_data->get_seen_nodes();
      for (int segment_idx2 = 0; segment_idx2 < num_segments; ++segment_idx2) {
        int tw_idx2 = segment_to_tw_ptr[segment_idx2];
        if (tw_to_target_ptr(tw_idx1) == tw_to_target_ptr(tw_idx2)) {
          continue;
        }

        double segment2_start_time = segment_starts(segment_idx2, 0);
        double segment2_end_time = segment_end_times(segment_idx2);
        Vector2d segment2_start_pos;
        Vector2d segment2_end_pos;
        if (tw_idx2 == num_tw) {
          segment2_start_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
          segment2_end_pos = vertex_locs.row(depot_vgraph_vertex_idx).transpose();
        } else {
          segment2_start_pos = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*segment2_start_time;
          segment2_end_pos = tw_p0.row(tw_idx2).transpose() + tw_vels.row(tw_idx2).transpose()*segment2_end_time;
        }

        double dist = std::numeric_limits<double>::infinity();
        // First, check if obstacle-unaware shortest path is collision-free
        if (tw_idx1 == num_tw && tw_idx2 != num_tw) {
          Vector2d closest_pt;
          double tmp_dist = get_closest_point_on_line_segment(closest_pt, segment2_start_pos(0), segment2_start_pos(1), segment2_end_pos(0), segment2_end_pos(1), segment1_start_pos(0), segment1_start_pos(1));
          if (tmp_dist == 0 || is_point_in_polygon(closest_pt, vpolys_per_segment_start[depot_segment_idx])){
            dist = tmp_dist;
          }
        } else if (tw_idx1 != num_tw && tw_idx2 == num_tw) {
          Vector2d closest_pt;
          double tmp_dist = get_closest_point_on_line_segment(closest_pt, segment1_start_pos(0), segment1_start_pos(1), segment1_end_pos(0), segment1_end_pos(1), segment2_start_pos(0), segment2_start_pos(1));
          if (tmp_dist == 0 || is_point_in_polygon(closest_pt, vpolys_per_segment_start[depot_segment_idx])){
            dist = tmp_dist;
          }
        } else if (tw_idx1 != num_tw && tw_idx2 != num_tw) {
          double x1i = segment1_start_pos(0);
          double y1i = segment1_start_pos(1);
          double x1f = segment1_end_pos(0);
          double y1f = segment1_end_pos(1);

          double x2i = segment2_start_pos(0);
          double y2i = segment2_start_pos(1);
          double x2f = segment2_end_pos(0);
          double y2f = segment2_end_pos(1);

          Vector2d min_dist_segment_pt1;
          Vector2d min_dist_segment_pt2;
          double tmp_dist = min_dist_segment_connecting_line_segments(min_dist_segment_pt1,
                                                                  min_dist_segment_pt2,
                                                                  x1i, y1i, x1f, y1f,
                                                                  x2i, y2i, x2f, y2f);

          if (tmp_dist == 0) {
            dist = tmp_dist;
          } else if (min_dist_segment_pt1(0) == x1i && min_dist_segment_pt1(1) == y1i) {
            const MatrixXd &vpoly_start1 = vpolys_per_segment_start[segment_idx1];
            if (is_point_in_polygon(min_dist_segment_pt2, vpoly_start1)) {
              dist = tmp_dist;
            }
          } else if (min_dist_segment_pt1(0) == x1f && min_dist_segment_pt1(1) == y1f) {
            const MatrixXd &vpoly_end1 = segment_idx1 == tw_to_segment_ptr[tw_idx1].back() ? tw_end_vpolys[tw_idx1] : vpolys_per_segment_start[segment_idx1 + 1];
            if (is_point_in_polygon(min_dist_segment_pt2, vpoly_end1)) {
              dist = tmp_dist;
            }
          } else if (min_dist_segment_pt2(0) == x2i && min_dist_segment_pt2(1) == y2i) {
            const MatrixXd &vpoly_start2 = vpolys_per_segment_start[segment_idx2];
            if (is_point_in_polygon(min_dist_segment_pt1, vpoly_start2)) {
              dist = tmp_dist;
            }
          } else if (min_dist_segment_pt2(0) == x2f && min_dist_segment_pt2(1) == y2f) {
            const MatrixXd &vpoly_end2 = segment_idx2 == tw_to_segment_ptr[tw_idx2].back() ? tw_end_vpolys[tw_idx2] : vpolys_per_segment_start[segment_idx2 + 1];
            if (is_point_in_polygon(min_dist_segment_pt1, vpoly_end2)) {
              dist = tmp_dist;
            }
          }
        }

        if (std::isinf(dist)) {
          AStarCell cell(1);
          cell(0) = num_original_vgraph_vertices + segment_idx2 - 1;
          auto it = seen_nodes.find(cell);
          if (it != seen_nodes.end()) {
            dist = it->second->get_g();
          }
        }

        if (segment_starts(segment_idx1, 0) + dist/vmax <= segment_end_times(segment_idx2)) {
          cost_lb_mat(segment_idx1, segment_idx2) = dist;
        }
        if (!new_segment_mask[segment_idx2] && segment_starts(segment_idx2, 0) + dist/vmax <= segment_end_times(segment_idx1)) {
          // If segment_idx2 isn't a new segment, we are not gonna be running the search from segment_idx2 to segment_idx1, so populate the reverse distance
          cost_lb_mat(segment_idx2, segment_idx1) = dist;
        }
      }
      successor_mask_per_thread[omp_get_thread_num()][segment_node_idx1] = -2;
    }
  } else {
    omp_set_num_threads(num_threads);
    #pragma omp parallel for
    for (int pair_idx = 0; pair_idx < segment_idx_pairs.size(); ++pair_idx) {
      int segment_idx1 = segment_idx_pairs[pair_idx].first;
      int segment_idx2 = segment_idx_pairs[pair_idx].second;
      double dist = compute_distance_between_segments_ignoring_timing(segment_idx1, segment_idx2);
      if (segment_starts(segment_idx1, 0) + dist/vmax <= segment_end_times(segment_idx2)) {
        cost_lb_mat(segment_idx1, segment_idx2) = dist;
      }
      if (segment_starts(segment_idx2, 0) + dist/vmax <= segment_end_times(segment_idx1)) {
        cost_lb_mat(segment_idx2, segment_idx1) = dist;
      }
    }
  }

  auto segment_cost_lb_mat_stop_time = std::chrono::high_resolution_clock::now();
  nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(segment_cost_lb_mat_stop_time - segment_cost_lb_mat_start_time).count();
  segment_cost_lb_mat_time += (double)nanos/1e9;

  auto remove_vgraph_nodes_start_time = std::chrono::high_resolution_clock::now();

  // Remove segment nodes and outgoing edges
  vgraph_adj_list.resize(num_original_vgraph_vertices);

  // Remove edges entering segment nodes
  for (int node_idx = 0; node_idx < num_original_vgraph_vertices; ++node_idx) {
    while (vgraph_adj_list[node_idx].size() && vgraph_adj_list[node_idx].back().first >= num_original_vgraph_vertices) {
      vgraph_adj_list[node_idx].pop_back();
    }
  }

  auto remove_vgraph_nodes_stop_time = std::chrono::high_resolution_clock::now();
  nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(remove_vgraph_nodes_stop_time - remove_vgraph_nodes_start_time).count();
  remove_vgraph_nodes_time += (double)nanos/1e9;

  initialized_cost_lb_mat = true;

  /*
  MatrixXd vgraph_cost_lb_mat = cost_lb_mat;
  compute_critical_point_segment_start_dist_mat(false, VectorXl::Zero(0), MatrixXd::Zero(0, 0), MatrixXd::Zero(0, 0));
  compute_segment_cost_lb_mat_polyanya();
  double max_diff = 0.;
  for (int segment_idx1 = 0; segment_idx1 < num_segments; ++segment_idx1) {
    for (int segment_idx2 = 0; segment_idx2 < num_segments; ++segment_idx2) {
      if (std::isinf(vgraph_cost_lb_mat(segment_idx1, segment_idx2)) != std::isinf(cost_lb_mat(segment_idx1, segment_idx2))) {
        throw std::runtime_error("std::isinf(vgraph_cost_lb_mat(segment_idx1, segment_idx2)) != std::isinf(cost_lb_mat(segment_idx1, segment_idx2))");
      }
      if (std::isinf(vgraph_cost_lb_mat(segment_idx1, segment_idx2))) {
        continue;
      }

      if (std::abs(vgraph_cost_lb_mat(segment_idx1, segment_idx2) - cost_lb_mat(segment_idx1, segment_idx2)) >= 1e-4) {
        std::cout << segment_idx1 << " " << segment_idx2 << std::endl;
        std::cout << vgraph_cost_lb_mat(segment_idx1, segment_idx2) - cost_lb_mat(segment_idx1, segment_idx2) << std::endl;
        throw std::runtime_error("std::abs(vgraph_cost_lb_mat(segment_idx1, segment_idx2) - cost_lb_mat(segment_idx1, segment_idx2)) >= 1e-4");
      }
      max_diff = std::max(max_diff, std::abs(vgraph_cost_lb_mat(segment_idx1, segment_idx2) - cost_lb_mat(segment_idx1, segment_idx2)));
    }
  }
  std::cout << max_diff << std::endl;
  std::cout << "all tests passed" << std::endl;
  */
}

void TargetWindowSegmentation::compute_segment_cost_lb_mat_polyanya() {
  if (!initialized_vertex_locs) {
    throw std::runtime_error("compute_segment_cost_lb_mat_polyanya called without initializing vertex_locs");
  }
  
  auto cost_lb_mat_alloc_start_time = std::chrono::high_resolution_clock::now();
  int num_segments = num_segments_per_tw.sum();
  cost_lb_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, num_segments);
  // departure_times_per_cost_lb_mat_edge = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, num_segments);
  // arrival_times_per_cost_lb_mat_edge = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, num_segments);

  auto cost_lb_mat_alloc_stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(cost_lb_mat_alloc_stop_time - cost_lb_mat_alloc_start_time).count();
  cost_lb_mat_alloc_time += (double)nanos/1e9;

  auto segment_pairs_start_time = std::chrono::high_resolution_clock::now();

  std::vector<std::pair<int, int>> segment_idx_pairs;
  segment_idx_pairs.clear();
  for (int segment_idx1 = 0; segment_idx1 < num_segments; ++segment_idx1) {
    for (int segment_idx2 = segment_idx1 + 1; segment_idx2 < num_segments; ++segment_idx2) {
      if (segment_idx1 != depot_segment_idx && segment_idx2 != depot_segment_idx && tw_to_target_ptr(segment_to_tw_ptr(segment_idx1)) == tw_to_target_ptr(segment_to_tw_ptr(segment_idx2))) {
        continue;
      }
      segment_idx_pairs.push_back(std::pair<int, int>(segment_idx1, segment_idx2));
    }
  }

  auto segment_pairs_stop_time = std::chrono::high_resolution_clock::now();
  nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(segment_pairs_stop_time - segment_pairs_start_time).count();
  segment_pairs_for_cost_lb_time += (double)nanos/1e9;

  auto segment_cost_lb_mat_start_time = std::chrono::high_resolution_clock::now();

  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int pair_idx = 0; pair_idx < segment_idx_pairs.size(); ++pair_idx) {
    int segment_idx1 = segment_idx_pairs[pair_idx].first;
    int segment_idx2 = segment_idx_pairs[pair_idx].second;
    double segment1_time;
    double segment2_time;
    double dist = compute_distance_between_segments_ignoring_timing_polyanya(segment_idx1, segment_idx2, segment1_time, segment2_time);
    if (segment_starts(segment_idx1, 0) + dist/vmax <= segment_end_times(segment_idx2)) {
      cost_lb_mat(segment_idx1, segment_idx2) = dist;
      // departure_times_per_cost_lb_mat_edge(segment_idx1, segment_idx2) = segment1_time;
      // arrival_times_per_cost_lb_mat_edge(segment_idx1, segment_idx2) = segment2_time;
    }
    if (segment_starts(segment_idx2, 0) + dist/vmax <= segment_end_times(segment_idx1)) {
      cost_lb_mat(segment_idx2, segment_idx1) = dist;
      // departure_times_per_cost_lb_mat_edge(segment_idx2, segment_idx1) = segment2_time;
      // arrival_times_per_cost_lb_mat_edge(segment_idx2, segment_idx1) = segment1_time;
    }
  }

  auto segment_cost_lb_mat_stop_time = std::chrono::high_resolution_clock::now();
  nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(segment_cost_lb_mat_stop_time - segment_cost_lb_mat_start_time).count();
  segment_cost_lb_mat_time += (double)nanos/1e9;

  initialized_cost_lb_mat = true;
}

void TargetWindowSegmentation::refine() {
  auto start_time = std::chrono::high_resolution_clock::now();
  // For now, refine for all target-windows
  const VectorXi &ptr = target_to_tw_ptr[0];
  int prev_num_segments_per_target = 0;
  for (int local_tw_idx = 0; local_tw_idx < ptr.size(); ++local_tw_idx) {
    prev_num_segments_per_target += num_segments_per_tw[ptr(local_tw_idx)];
  }
  make_segments(prev_num_segments_per_target*2);
  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  refinement_time_besides_matrix_recomputation += (double)nanos/1e9;

  int num_tw = tws.rows();

  if (use_vgraph_for_ub) {
    vgraph_adj_list_for_ub = vgraph_adj_list;
    int num_segments = num_segments_per_tw.sum();
    int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
    std::vector<int> new_segment_indices(num_segments_with_dummy);
    for (int segment_idx = 0; segment_idx < num_segments_with_dummy; ++segment_idx) {
      new_segment_indices[segment_idx] = segment_idx;
    }
    compute_segment_start_dist_mat_vgraph(false, VectorXl::Zero(0), MatrixXd::Zero(0, 0), MatrixXd::Zero(0, 0), new_segment_indices, true);
  } else {
    compute_segment_start_dist_mat(false, VectorXl::Zero(0), MatrixXd::Zero(0, 0), MatrixXd::Zero(0, 0));
  }

  compute_segment_start_cost_mat();
  compute_critical_point_segment_start_dist_mat(false, VectorXl::Zero(0), MatrixXd::Zero(0, 0), MatrixXd::Zero(0, 0));
  if (use_vgraph_for_lb) {
    compute_segment_cost_lb_mat();
  } else {
    compute_segment_cost_lb_mat_polyanya();
  }
}

void TargetWindowSegmentation::refine(const Ref<const VectorXl> &tws_to_refine) {
  if (use_vgraph_for_ub) {
    throw std::runtime_error("refine() called with use_vgraph_for_ub");
  }
  auto start_time = std::chrono::high_resolution_clock::now();
  int num_tw = tws.rows();
  int num_targets = target_to_tw_ptr.size();
  Matrix<bool, Dynamic, 1> refine_mask = Matrix<bool, Dynamic, 1>::Zero(num_tw + 1); // +1 to account for depot (dummy target window)
  for (long tw_idx : tws_to_refine) {
    if (tw_idx == num_tw) {
      throw std::runtime_error("Cannot refine depot segment");
    }
    if (refine_mask(tw_idx)) {
      throw std::runtime_error("tw appears more than once in tws_to_refine");
    }
    refine_mask(tw_idx) = true;
  }

  VectorXi prev_num_segments_per_tw = num_segments_per_tw;
  MatrixXd prev_segment_starts = segment_starts;
  VectorXd prev_segment_end_times = segment_end_times;
  std::vector<std::vector<int>> prev_tw_to_segment_ptr = tw_to_segment_ptr;
  std::vector<std::vector<int>> prev_target_to_segment_ptr = target_to_segment_ptr;
  std::vector<VectorXd> prev_segment_traversal_costs_per_tw = segment_traversal_costs_per_tw;
  std::vector<VectorXd> prev_segment_traversal_costs_per_target = segment_traversal_costs_per_target;
  MatrixXd prev_segment_start_dist_mat = segment_start_dist_mat;
  MatrixXd prev_segment_cost_lb_mat(0, 0);
  if (use_vgraph_for_lb) {
    prev_segment_cost_lb_mat = cost_lb_mat;
  }
  MatrixXd prev_critical_point_segment_start_dist_mat = critical_point_segment_start_dist_mat;
  VectorXi prev_segment_to_tw_ptr = segment_to_tw_ptr;

  int prev_num_segments = prev_segment_starts.rows();

  for (long tw_idx : tws_to_refine) {
    num_segments_per_tw(tw_idx) *= 2;
  }
  int num_segments = num_segments_per_tw.sum();

  segment_starts = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, 1 + dim_q);
  segment_end_times = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments);
  segment_to_tw_ptr = -1*VectorXi::Ones(num_segments);

  for (int tw_idx = 0; tw_idx < num_tw + 1; ++tw_idx) {
    tw_to_segment_ptr[tw_idx].clear();
    segment_traversal_costs_per_tw[tw_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_per_tw(tw_idx));
  }

  for (int target_idx = 0; target_idx < num_targets + 1; ++target_idx) {
    target_to_segment_ptr[target_idx].clear();
    int num_segments_this_target = 0;
    if (target_idx == num_targets) {
      num_segments_this_target = 1;
    } else {
      for (int tw_idx : target_to_tw_ptr[target_idx]) {
        num_segments_this_target += num_segments_per_tw(tw_idx);
      }
    }
    segment_traversal_costs_per_target[target_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_this_target);
  }

  VectorXl new_segment_to_prev_segment_ptr(num_segments);
  int new_segment_idx = 0;
  std::vector<int> new_segment_indices;
  for (int prev_segment_idx = 0; prev_segment_idx < prev_num_segments; ++prev_segment_idx) {
    int tw_idx = prev_segment_to_tw_ptr(prev_segment_idx);
    int target_idx = tw_to_target_ptr(tw_idx);
    if (!refine_mask(tw_idx)) {
      new_segment_to_prev_segment_ptr(new_segment_idx) = prev_segment_idx;
      segment_starts.row(new_segment_idx) = prev_segment_starts.row(prev_segment_idx);
      segment_end_times(new_segment_idx) = prev_segment_end_times(prev_segment_idx);
      segment_to_tw_ptr(new_segment_idx) = tw_idx;
      if (tw_idx == num_tw) {
        segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = 0.;
        segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = 0.;
      } else {
        segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
        segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
      }
      tw_to_segment_ptr[tw_idx].push_back(new_segment_idx);
      target_to_segment_ptr[target_idx].push_back(new_segment_idx);
      ++new_segment_idx;
      continue;
    }

    // Create two segments by dividing the existing segment at time t
    double t = 0.5*(prev_segment_starts(prev_segment_idx, 0) + prev_segment_end_times(prev_segment_idx));

    new_segment_to_prev_segment_ptr(new_segment_idx) = prev_segment_idx;
    segment_starts.row(new_segment_idx) = prev_segment_starts.row(prev_segment_idx);
    segment_end_times(new_segment_idx) = t;
    segment_to_tw_ptr(new_segment_idx) = tw_idx;
    segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
    segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
    tw_to_segment_ptr[tw_idx].push_back(new_segment_idx);
    target_to_segment_ptr[target_idx].push_back(new_segment_idx);
    ++new_segment_idx;

    new_segment_to_prev_segment_ptr(new_segment_idx) = prev_segment_idx;
    Vector2d pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*t;
    segment_starts(new_segment_idx, 0) = t;
    int local_segment_idx = tw_to_segment_ptr[tw_idx].size();
    segment_starts(new_segment_idx, 1) = pos(0);
    segment_starts(new_segment_idx, 2) = pos(1);
    segment_end_times(new_segment_idx) = prev_segment_end_times(prev_segment_idx);
    segment_to_tw_ptr(new_segment_idx) = tw_idx;
    segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
    segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
    tw_to_segment_ptr[tw_idx].push_back(new_segment_idx);
    target_to_segment_ptr[target_idx].push_back(new_segment_idx);
    ++new_segment_idx;
  }

  for (long tw_idx : tws_to_refine) {
    for (int local_segment_idx = 0; local_segment_idx < segment_traversal_costs_per_tw[tw_idx].size(); ++local_segment_idx) {
      if (std::isinf(segment_traversal_costs_per_tw[tw_idx](local_segment_idx))) {
        throw std::runtime_error("std::isinf(segment_traversal_costs_per_tw[tw_idx](local_segment_idx))");
      }
    }
  }
  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  refinement_time_besides_matrix_recomputation += (double)nanos/1e9;

  if (use_vgraph_for_ub) {
    compute_segment_start_dist_mat_vgraph(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_segment_start_dist_mat, new_segment_indices, true);
  } else {
    compute_segment_start_dist_mat(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_segment_start_dist_mat);
  }
  compute_segment_start_cost_mat();

  if (use_vgraph_for_lb) {
    compute_segment_cost_lb_mat(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_segment_end_times, prev_segment_cost_lb_mat, new_segment_indices);
  } else {
    compute_critical_point_segment_start_dist_mat(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_critical_point_segment_start_dist_mat);
    compute_segment_cost_lb_mat_polyanya();
  }
}

void TargetWindowSegmentation::refine_particular_segments(const Ref<const VectorXl> &segments_to_refine) {
  refine_particular_segments(segments_to_refine, true);
}

void TargetWindowSegmentation::refine_particular_segments(const Ref<const VectorXl> &segments_to_refine, bool update_segment_start_cost_mat) {
  std::vector<std::vector<double>> subdivision_times(segments_to_refine.size());
  for (int local_segment_idx = 0; local_segment_idx < segments_to_refine.size(); ++local_segment_idx) {
    int global_segment_idx = segments_to_refine(local_segment_idx);
    subdivision_times[local_segment_idx].push_back(0.5*(segment_starts(global_segment_idx, 0) + segment_end_times(global_segment_idx)));
  }
  refine_particular_segments(segments_to_refine, subdivision_times, update_segment_start_cost_mat);
}

void TargetWindowSegmentation::refine_particular_segments(const Ref<const VectorXl> &segments_to_refine, const std::vector<std::vector<double>> &subdivision_times) {
  refine_particular_segments(segments_to_refine, subdivision_times, true);
}

void TargetWindowSegmentation::refine_particular_segments(const Ref<const VectorXl> &segments_to_refine, const std::vector<std::vector<double>> &subdivision_times, bool update_segment_start_cost_mat) {
  auto start_time = std::chrono::high_resolution_clock::now();
  int num_tw = tws.rows();
  int num_targets = target_to_tw_ptr.size();

  VectorXi prev_num_segments_per_tw = num_segments_per_tw;
  MatrixXd prev_segment_starts = segment_starts;
  VectorXd prev_segment_end_times = segment_end_times;
  std::vector<std::vector<int>> prev_tw_to_segment_ptr = tw_to_segment_ptr;
  std::vector<std::vector<int>> prev_target_to_segment_ptr = target_to_segment_ptr;
  std::vector<VectorXd> prev_segment_traversal_costs_per_tw = segment_traversal_costs_per_tw;
  std::vector<VectorXd> prev_segment_traversal_costs_per_target = segment_traversal_costs_per_target;
  MatrixXd prev_segment_start_dist_mat = segment_start_dist_mat;
  MatrixXd prev_segment_cost_lb_mat(0, 0);
  if (use_vgraph_for_lb) {
    prev_segment_cost_lb_mat = cost_lb_mat;
  }
  MatrixXd prev_critical_point_segment_start_dist_mat = critical_point_segment_start_dist_mat;
  VectorXi prev_segment_to_tw_ptr = segment_to_tw_ptr;
  std::vector<MatrixXd> prev_vpolys_per_segment_start = vpolys_per_segment_start;
  std::vector<int> prev_segment_idx_to_vgraph_node_idx_ptr = segment_idx_to_vgraph_node_idx_ptr;
  std::vector<bool> prev_segment_start_is_in_obstacle = segment_start_is_in_obstacle;

  int prev_num_segments = prev_segment_starts.rows();

  Matrix<bool, Dynamic, 1> refine_mask = Matrix<bool, Dynamic, 1>::Zero(prev_num_segments);
  for (long segment_idx : segments_to_refine) {
    if (segment_idx == depot_segment_idx) {
      throw std::runtime_error("Cannot refine depot segment");
    }
    if (refine_mask(segment_idx)) {
      throw std::runtime_error("segment appears more than once in segments_to_refine");
    }
    refine_mask(segment_idx) = true;
  }

  for (int local_segment_idx = 0; local_segment_idx < segments_to_refine.size(); ++local_segment_idx) {
    int global_segment_idx = segments_to_refine(local_segment_idx);
    num_segments_per_tw(segment_to_tw_ptr(global_segment_idx)) += subdivision_times[local_segment_idx].size();
  }
  int num_segments = num_segments_per_tw.sum();

  segment_starts = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_segments, 1 + dim_q);
  segment_end_times = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments);
  segment_to_tw_ptr = -1*VectorXi::Ones(num_segments);

  if (use_vgraph_for_ub) {
    int num_segments_with_dummy = use_vgraph_for_lb ? num_segments : num_segments + num_tw;
    vpolys_per_segment_start.resize(num_segments_with_dummy);
    segment_idx_to_vgraph_node_idx_ptr.resize(num_segments_with_dummy);
    segment_start_is_in_obstacle.resize(num_segments_with_dummy);
  }

  for (int tw_idx = 0; tw_idx < num_tw + 1; ++tw_idx) {
    tw_to_segment_ptr[tw_idx].clear();
    segment_traversal_costs_per_tw[tw_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_per_tw(tw_idx));
  }

  for (int target_idx = 0; target_idx < num_targets + 1; ++target_idx) {
    target_to_segment_ptr[target_idx].clear();
    int num_segments_this_target = 0;
    if (target_idx == num_targets) {
      num_segments_this_target = 1;
    } else {
      for (int tw_idx : target_to_tw_ptr[target_idx]) {
        num_segments_this_target += num_segments_per_tw(tw_idx);
      }
    }
    segment_traversal_costs_per_target[target_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_this_target);
  }

  VectorXl new_segment_to_prev_segment_ptr(num_segments);
  int new_segment_idx = 0;
  std::vector<int> new_segment_indices;
  for (int prev_segment_idx = 0; prev_segment_idx < prev_num_segments; ++prev_segment_idx) {
    int tw_idx = prev_segment_to_tw_ptr(prev_segment_idx);
    int target_idx = tw_to_target_ptr(tw_idx);
    if (!refine_mask(prev_segment_idx)) {
      new_segment_to_prev_segment_ptr(new_segment_idx) = prev_segment_idx;
      segment_starts.row(new_segment_idx) = prev_segment_starts.row(prev_segment_idx);
      segment_end_times(new_segment_idx) = prev_segment_end_times(prev_segment_idx);
      segment_to_tw_ptr(new_segment_idx) = tw_idx;
      if (tw_idx == num_tw) {
        segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = 0.;
        segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = 0.;
      } else {
        segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
        segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
      }
      tw_to_segment_ptr[tw_idx].push_back(new_segment_idx);
      target_to_segment_ptr[target_idx].push_back(new_segment_idx);

      if (use_vgraph_for_ub) {
        vpolys_per_segment_start[new_segment_idx] = prev_vpolys_per_segment_start[prev_segment_idx];
        segment_idx_to_vgraph_node_idx_ptr[new_segment_idx] = prev_segment_idx_to_vgraph_node_idx_ptr[prev_segment_idx];
        segment_start_is_in_obstacle[new_segment_idx] = prev_segment_start_is_in_obstacle[prev_segment_idx];
      }

      ++new_segment_idx;
      continue;
    }

    int refined_segment_idx = 0;
    for (; refined_segment_idx < segments_to_refine.size(); ++refined_segment_idx) {
      if (segments_to_refine(refined_segment_idx) == prev_segment_idx) {
        break;
      }
    }
    if (refined_segment_idx == segments_to_refine.size()) {
      throw std::runtime_error("refined_segment_idx == segments_to_refine.size()");
    }

    double prev_t = prev_segment_starts(prev_segment_idx, 0);
    for (double t : subdivision_times[refined_segment_idx]) {
      if (prev_segment_starts(prev_segment_idx, 0) > t) {
        throw std::runtime_error("prev_segment_starts(prev_segment_idx, 0) > t");
      }
      if (prev_segment_end_times(prev_segment_idx) < t) {
        throw std::runtime_error("prev_segment_end_times(prev_segment_idx) < t");
      }
      new_segment_to_prev_segment_ptr(new_segment_idx) = prev_segment_idx;
      Vector2d pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*prev_t;
      segment_starts(new_segment_idx, 0) = prev_t;
      segment_starts(new_segment_idx, 1) = pos(0);
      segment_starts(new_segment_idx, 2) = pos(1);
      segment_end_times(new_segment_idx) = t;
      segment_to_tw_ptr(new_segment_idx) = tw_idx;
      segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
      segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
      tw_to_segment_ptr[tw_idx].push_back(new_segment_idx);
      target_to_segment_ptr[target_idx].push_back(new_segment_idx);

      if (use_vgraph_for_ub) {
        if (visibility_wrapper->point_in_obstacle(pos)) {
          segment_start_is_in_obstacle[new_segment_idx] = true;
          vpolys_per_segment_start[new_segment_idx] = MatrixXd::Zero(0, 4);
        } else {
          segment_start_is_in_obstacle[new_segment_idx] = false;
          vpolys_per_segment_start[new_segment_idx] = visibility_wrapper->visibility_polygon_interior(pos);
        }
        segment_idx_to_vgraph_node_idx_ptr[new_segment_idx] = vgraph_adj_list_for_ub.size() + new_segment_indices.size();

        new_segment_indices.push_back(new_segment_idx);
      }

      ++new_segment_idx;
      prev_t = t;
    }

    new_segment_to_prev_segment_ptr(new_segment_idx) = prev_segment_idx;
    Vector2d pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*prev_t;
    segment_starts(new_segment_idx, 0) = prev_t;
    segment_starts(new_segment_idx, 1) = pos(0);
    segment_starts(new_segment_idx, 2) = pos(1);
    segment_end_times(new_segment_idx) = prev_segment_end_times(prev_segment_idx);
    segment_to_tw_ptr(new_segment_idx) = tw_idx;
    segment_traversal_costs_per_tw[tw_idx](tw_to_segment_ptr[tw_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
    segment_traversal_costs_per_target[target_idx](target_to_segment_ptr[target_idx].size()) = tw_speeds(tw_idx)*(segment_end_times(new_segment_idx) - segment_starts(new_segment_idx, 0));
    tw_to_segment_ptr[tw_idx].push_back(new_segment_idx);
    target_to_segment_ptr[target_idx].push_back(new_segment_idx);

    if (use_vgraph_for_ub) {
      if (visibility_wrapper->point_in_obstacle(pos)) {
        segment_start_is_in_obstacle[new_segment_idx] = true;
        vpolys_per_segment_start[new_segment_idx] = MatrixXd::Zero(0, 4);
      } else {
        segment_start_is_in_obstacle[new_segment_idx] = false;
        vpolys_per_segment_start[new_segment_idx] = visibility_wrapper->visibility_polygon_interior(pos);
      }
      segment_idx_to_vgraph_node_idx_ptr[new_segment_idx] = vgraph_adj_list_for_ub.size() + new_segment_indices.size();
      
      new_segment_indices.push_back(new_segment_idx);
    }

    ++new_segment_idx;
  }

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  refinement_time_besides_matrix_recomputation += (double)nanos/1e9;

  if (update_segment_start_cost_mat || !use_vgraph_for_lb) {
    if (use_vgraph_for_ub) {
      compute_segment_start_dist_mat_vgraph(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_segment_start_dist_mat, new_segment_indices, true);
    } else {
      compute_segment_start_dist_mat(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_segment_start_dist_mat);
    }
  }
  if (update_segment_start_cost_mat) {
    compute_segment_start_cost_mat();
  }

  if (use_vgraph_for_lb) {
    compute_segment_cost_lb_mat(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_segment_end_times, prev_segment_cost_lb_mat, new_segment_indices);
  } else {
    compute_critical_point_segment_start_dist_mat(true, new_segment_to_prev_segment_ptr, prev_segment_starts, prev_critical_point_segment_start_dist_mat);
    compute_segment_cost_lb_mat_polyanya();
  }
}

double TargetWindowSegmentation::get_augment_vgraph_time() {
  return augment_vgraph_time;
}

double TargetWindowSegmentation::get_segment_pairs_for_cost_lb_time() {
  return segment_pairs_for_cost_lb_time;
}

double TargetWindowSegmentation::get_segment_cost_lb_mat_time() {
  return segment_cost_lb_mat_time;
}

double TargetWindowSegmentation::get_remove_vgraph_nodes_time() {
  return remove_vgraph_nodes_time;
}

double TargetWindowSegmentation::get_refinement_time_besides_matrix_recomputation() {
  return refinement_time_besides_matrix_recomputation;
}

double TargetWindowSegmentation::get_cost_lb_mat_alloc_time() {
  return cost_lb_mat_alloc_time;
}

const std::vector<VectorXi> &TargetWindowSegmentation::get_target_to_tw_ptr() {
  return target_to_tw_ptr;
}
