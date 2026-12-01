#include "mt_vrp_o/mtvg.h"
#include "mt_vrp_o/geometry_utils.h"
#include "mt_vrp_o/min_time_segment_interception_astar_problem.h"
#include <omp.h>

MTVG::MTVG(int num_threads,
           double vmax_agent,
           int depot_vertex_idx,
           const Ref<const MatrixXd> &tws,
           const Ref<const MatrixXd> &tw_p0,
           const Ref<const MatrixXd> &tw_vels,
           const Ref<const VectorXl> &tw_to_target_ptr,
           const Ref<const VectorXl> &vgraph_indptr,
           const Ref<const VectorXl> &vgraph_indices,
           const Ref<const VectorXd> &vgraph_data,
           const Ref<const MatrixXd> &vertex_locs,
           const std::vector<py::array_t<double>> &vpolys,
           const std::vector<py::array_t<long>> &visible_vertices_per_tw,
           const std::vector<py::array_t<double>> &visible_intervals_per_tw,
           std::shared_ptr<VisibilityWrapper> visibility_wrapper,
           const Ref<const MatrixXl> &tw_endpoint_vertex_locs_idx) : MTVG(num_threads,
                                                                          vmax_agent,
                                                                          depot_vertex_idx,
                                                                          tws,
                                                                          tw_p0,
                                                                          tw_vels,
                                                                          tw_to_target_ptr,
                                                                          vgraph_indptr,
                                                                          vgraph_indices,
                                                                          vgraph_data,
                                                                          vertex_locs,
                                                                          vpolys,
                                                                          visible_vertices_per_tw,
                                                                          visible_intervals_per_tw,
                                                                          visibility_wrapper,
                                                                          tw_endpoint_vertex_locs_idx,
                                                                          true) {}

MTVG::MTVG(int num_threads,
           double vmax_agent,
           int depot_vertex_idx,
           const Ref<const MatrixXd> &tws,
           const Ref<const MatrixXd> &tw_p0,
           const Ref<const MatrixXd> &tw_vels,
           const Ref<const VectorXl> &tw_to_target_ptr,
           const Ref<const VectorXl> &vgraph_indptr,
           const Ref<const VectorXl> &vgraph_indices,
           const Ref<const VectorXd> &vgraph_data,
           const Ref<const MatrixXd> &vertex_locs,
           const std::vector<py::array_t<double>> &vpolys,
           const std::vector<py::array_t<long>> &visible_vertices_per_tw,
           const std::vector<py::array_t<double>> &visible_intervals_per_tw,
           std::shared_ptr<VisibilityWrapper> visibility_wrapper,
           const Ref<const MatrixXl> &tw_endpoint_vertex_locs_idx,
           bool do_compute_lfdt_mat) : num_threads(num_threads),
                                    vmax_agent(vmax_agent),
                                    depot_vertex_idx(depot_vertex_idx),
                                    tws(tws),
                                    tw_p0(tw_p0),
                                    tw_vels(tw_vels),
                                    tw_to_target_ptr(tw_to_target_ptr),
                                    visibility_wrapper(visibility_wrapper),
                                    tw_endpoint_vertex_locs_idx(tw_endpoint_vertex_locs_idx),
                                    num_original_vertices(vertex_locs.rows()) {

  num_tw = tws.rows();
  max_depot_return_time = tws.col(1).maxCoeff()*2;

  if (vgraph_indptr.size() != vertex_locs.rows() + 1) {
    throw std::runtime_error("vgraph_indptr.size() != vertex_locs.rows() + 1");
  }

  this->vgraph_indptr.resize(vgraph_indptr.size());
  this->vertex_locs.resize(vertex_locs.rows());

  for (int node_idx = 0; node_idx < vertex_locs.rows(); ++node_idx) {
    this->vgraph_indptr[node_idx] = vgraph_indptr(node_idx);
    this->vertex_locs[node_idx] = vertex_locs.row(node_idx).transpose();
  }
  this->vgraph_indptr[vgraph_indptr.size() - 1] = vgraph_indptr(vgraph_indptr.size() - 1);

  if (vgraph_indices.size() != vgraph_data.size()) {
    throw std::runtime_error("vgraph_indices.size() != vgraph_data.size()");
  }

  this->vgraph_indices.resize(vgraph_indices.size());
  this->vgraph_data.resize(vgraph_data.size());
  for (int nnz_idx = 0; nnz_idx < vgraph_indices.size(); ++nnz_idx) {
    this->vgraph_indices[nnz_idx] = vgraph_indices(nnz_idx);
    this->vgraph_data[nnz_idx] = vgraph_data(nnz_idx);
  }

  if (vpolys.size() != vertex_locs.rows()) {
    throw std::runtime_error("vpolys.size() != vertex_locs.rows()");
  }
  this->vpolys.resize(vpolys.size());
  for (int node_idx = 0; node_idx < vpolys.size(); ++node_idx) {
    auto vpoly = vpolys[node_idx].unchecked<2>();
    this->vpolys[node_idx].resize(vpoly.shape(0), vpoly.shape(1));
    for (int row = 0; row < vpoly.shape(0); ++row) {
      for (int col = 0; col < vpoly.shape(1); ++col) {
        this->vpolys[node_idx](row, col) = vpoly(row, col);
      }
    }
  }

  if (visible_vertices_per_tw.size() != visible_intervals_per_tw.size()) {
    throw std::runtime_error("visible_vertices_per_tw.size() != visible_intervals_per_tw.size()");
  }
  this->visible_vertices_per_tw.resize(visible_vertices_per_tw.size());
  this->visible_intervals_per_tw.resize(visible_intervals_per_tw.size());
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

  intercept_nodes.resize(num_tw + 1);

  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    intercept_nodes[tw_idx][tws(tw_idx, 0)] = tw_endpoint_vertex_locs_idx(tw_idx, 0);
    intercept_nodes[tw_idx][tws(tw_idx, 1)] = tw_endpoint_vertex_locs_idx(tw_idx, 1);
  }
  intercept_nodes[num_tw][0.] = depot_vertex_idx;
  intercept_nodes[num_tw][max_depot_return_time] = depot_vertex_idx;

  intercept_nodes_locks.resize(num_tw + 1);
  for (auto &intercept_node_lock : intercept_nodes_locks) {
    omp_init_lock(&intercept_node_lock);
  }

  efat_maps.resize(num_tw + 1);
  efat_dist_maps.resize(num_tw + 1);
  lfdt_maps.resize(num_tw + 1);
  for (auto &efat_map : efat_maps) {
    efat_map.resize(num_tw + 1);
  }
  for (auto &efat_dist_map : efat_dist_maps) {
    efat_dist_map.resize(num_tw + 1);
  }
  for (auto &lfdt_map : lfdt_maps) {
    lfdt_map.resize(num_tw + 1);
  }

  efat_locks.resize(num_tw + 1);
  efat_dist_locks.resize(num_tw + 1);
  lfdt_locks.resize(num_tw + 1);
  for (auto &efat_lock_vec : efat_locks) {
    efat_lock_vec.resize(num_tw + 1);
    for (auto &efat_lock : efat_lock_vec) {
      omp_init_lock(&efat_lock);
    }
  }
  for (auto &efat_dist_lock_vec : efat_dist_locks) {
    efat_dist_lock_vec.resize(num_tw + 1);
    for (auto &efat_dist_lock : efat_dist_lock_vec) {
      omp_init_lock(&efat_dist_lock);
    }
  }
  for (auto &lfdt_lock_vec : lfdt_locks) {
    lfdt_lock_vec.resize(num_tw + 1);
    for (auto &lfdt_lock : lfdt_lock_vec) {
      omp_init_lock(&lfdt_lock);
    }
  }

  computed_efat_mat = false;

  if (do_compute_lfdt_mat) {
    auto start_time = std::chrono::high_resolution_clock::now();
    compute_lfdt_mat();
    auto stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
    initial_efat_lfdt_time = ((double)nanos)/1e9;
    std::cout << "Computing initial LFDT matrix took " << initial_efat_lfdt_time << " s" << std::endl;
  } else {
    initial_efat_lfdt_time = 0.;
  }
}

double MTVG::get_initial_efat_lfdt_time() {
  return initial_efat_lfdt_time;
}

void MTVG::add_mtvg_node(const Ref<const Vector2d> &pos, int tw_idx, double t) {
  if (tw_idx != -1) {
    omp_set_lock(&intercept_nodes_locks[tw_idx]);
    auto it = intercept_nodes[tw_idx].find(t);
    if (it != intercept_nodes[tw_idx].end()) {
      omp_unset_lock(&intercept_nodes_locks[tw_idx]);
      return;
    }
    omp_unset_lock(&intercept_nodes_locks[tw_idx]);
  }

  mtvg_mutex.lock();
  MatrixXd vpoly = visibility_wrapper->visibility_polygon_interior(pos);
  int row_end = vgraph_indices.size();
  MatrixXd coords(vpoly.rows() + 1, 2);
  coords.row(0) = vpoly.block(0, 0, 1, 2);
  coords.bottomRows(vpoly.rows()) = vpoly.rightCols(2);
  std::vector<long> cols_to_append;
  std::vector<double> data_to_append;
  bool appended_depot = false;
  for (int col = 0; col < num_original_vertices; ++col) {
    bool visible = false;
    for (int coord_idx = 0; coord_idx < coords.rows(); ++coord_idx) {
      if (coords(coord_idx, 0) == vertex_locs[col](0) && coords(coord_idx, 1) == vertex_locs[col](1)) {
        visible = true;
        break;
      }
    }
    if (!visible) {
      continue;
    }
    cols_to_append.push_back(col);
    data_to_append.push_back((pos - vertex_locs[col]).norm()/vmax_agent);
    ++row_end;
    if (col == depot_vertex_idx) {
      appended_depot = true;
    }
  }

  if (!appended_depot) {
    int col = depot_vertex_idx;
    if (is_point_in_polygon(vertex_locs[col], vpoly)) {
      cols_to_append.push_back(col);
      data_to_append.push_back((pos - vertex_locs[col]).norm()/vmax_agent);
      ++row_end;
    }
  }

  vgraph_indices.insert(vgraph_indices.end(), cols_to_append.begin(), cols_to_append.end());
  vgraph_data.insert(vgraph_data.end(), data_to_append.begin(), data_to_append.end());
  vgraph_indptr.push_back(row_end);

  int next_node_idx = vertex_locs.size();
  vertex_locs.push_back(pos);
  vpolys.push_back(vpoly);
  mtvg_mutex.unlock();

  if (tw_idx != -1) {
    omp_set_lock(&intercept_nodes_locks[tw_idx]);
    intercept_nodes[tw_idx][t] = next_node_idx;
    omp_unset_lock(&intercept_nodes_locks[tw_idx]);
  }
}

double MTVG::find_efat(std::vector<double> &time_seq, std::vector<Vector2d> &pos_seq, double start_time, int start_tw_idx, int goal_tw_idx, bool store_value_and_add_node, bool populate_trj) {
  if (start_tw_idx >= intercept_nodes.size()) {
    std::cout << start_tw_idx << " " << intercept_nodes.size() << std::endl;
    throw std::runtime_error("start_tw_idx >= intercept_nodes.size()");
  }
  if (goal_tw_idx >= intercept_nodes.size()) {
    std::cout << goal_tw_idx << " " << intercept_nodes.size() << std::endl;
    throw std::runtime_error("goal_tw_idx >= intercept_nodes.size()");
  }

  if (!populate_trj) {
    omp_set_lock(&efat_locks[start_tw_idx][goal_tw_idx]);
    auto it = efat_maps[start_tw_idx][goal_tw_idx].find(start_time);
    if (it != efat_maps[start_tw_idx][goal_tw_idx].end()) {
      omp_unset_lock(&efat_locks[start_tw_idx][goal_tw_idx]);
      return it->second;
    }
    omp_unset_lock(&efat_locks[start_tw_idx][goal_tw_idx]);
  }

  omp_set_lock(&intercept_nodes_locks[start_tw_idx]);
  auto it = intercept_nodes[start_tw_idx].find(start_time);
  if (it == intercept_nodes[start_tw_idx].end()) {
    std::cout << start_tw_idx << " " << start_time << std::endl;
    throw std::runtime_error("it == intercept_nodes[start_tw_idx].end()");
  }
  omp_unset_lock(&intercept_nodes_locks[start_tw_idx]);
  int start_node_idx = it->second;

  mtvg_mutex.lock_shared();
  std::vector<long> visible_vertices_for_goal_node(1, -1);
  std::vector<Vector2d> visible_intervals_for_goal_node(1, -Vector2d::Ones());
  if (goal_tw_idx != num_tw) {
    // Check whether start_node_idx can see goal_tw_idx
    double t0 = tws(goal_tw_idx, 0);
    double t1 = tws(goal_tw_idx, 1);

    Vector2d p0 = tw_p0.row(goal_tw_idx).transpose() + tw_vels.row(goal_tw_idx).transpose()*t0;
    Vector2d p1 = tw_p0.row(goal_tw_idx).transpose() + tw_vels.row(goal_tw_idx).transpose()*t1;
    // Find polygon crossings
    std::vector<double> ts;
    if (is_point_in_polygon(p0, vpolys[start_node_idx])) {
      ts.push_back(t0);
    }
    if (is_point_in_polygon(p1, vpolys[start_node_idx])) {
      ts.push_back(t1);
    }
    for (int row = 0; row < vpolys[start_node_idx].rows(); ++row) {
      double percent = lineSegmentsIntersectPercent(p0(0), p0(1), p1(0), p1(1),
                                                    vpolys[start_node_idx](row, 0), vpolys[start_node_idx](row, 1), vpolys[start_node_idx](row, 2), vpolys[start_node_idx](row, 3),
                                                    true);
      if (std::isfinite(percent)) {
        ts.push_back(t0 + percent*(t1 - t0));
      }
    }

    std::sort(ts.begin(), ts.end());
    visible_vertices_for_goal_node = visible_vertices_per_tw[goal_tw_idx];
    visible_intervals_for_goal_node = visible_intervals_per_tw[goal_tw_idx];
    for (int seq_idx = 0; seq_idx + 1 < ts.size(); seq_idx += 2) {
      visible_vertices_for_goal_node.push_back(start_node_idx);  
      double start = ts[seq_idx];
      double end = ts[1 + seq_idx];
      visible_intervals_for_goal_node.push_back(Vector2d(start, end));
    }
  }

  Matrix<double, 1, 1> cost;
  VectorXl vgraph_node_seq = solve_min_time_segment_interception_astar_problem(cost,
                                                                               start_node_idx,
                                                                               vgraph_indptr,
                                                                               vgraph_indices, 
                                                                               vgraph_data, 
                                                                               visible_vertices_for_goal_node,
                                                                               visible_intervals_for_goal_node,
                                                                               vertex_locs,
                                                                               goal_tw_idx == num_tw ? vertex_locs[depot_vertex_idx] : Vector2d(tw_p0.row(goal_tw_idx).transpose()),
                                                                               goal_tw_idx == num_tw ? Vector2d::Zero() : Vector2d(tw_vels.row(goal_tw_idx).transpose()),
                                                                               goal_tw_idx == num_tw ? 0. : tws(goal_tw_idx, 0),
                                                                               goal_tw_idx == num_tw ? max_depot_return_time : tws(goal_tw_idx, 1),
                                                                               vmax_agent,
                                                                               goal_tw_idx == num_tw ? depot_vertex_idx : vertex_locs.size(),
                                                                               start_time,
                                                                               depot_vertex_idx);

  if (std::isinf(cost(0))) {
    mtvg_mutex.unlock_shared();
    return std::numeric_limits<double>::infinity();
  }

  double end_time = start_time + cost(0);

  Vector2d final_pos;
  if (goal_tw_idx == num_tw) {
    final_pos = vertex_locs[depot_vertex_idx];
  } else {
    final_pos = tw_p0.row(goal_tw_idx).transpose() + tw_vels.row(goal_tw_idx).transpose()*end_time;
  }

  time_seq.clear();
  pos_seq.clear();

  double prev_t = start_time;
  Vector2d prev_pos = vertex_locs[start_node_idx];
  int prev_vgraph_node_idx = vgraph_node_seq(0);
  for (int seq_idx = 1; seq_idx < vgraph_node_seq.size(); ++seq_idx) {
    int vgraph_node_idx = vgraph_node_seq(seq_idx);
    pos_seq.push_back(vertex_locs[vgraph_node_idx]);
    int row_start = vgraph_indptr[prev_vgraph_node_idx];
    int row_end = vgraph_indptr[prev_vgraph_node_idx + 1];
    for (int local_idx = 0; local_idx < row_end - row_start; ++local_idx) {
      if (vgraph_indices[row_start + local_idx] == vgraph_node_idx) {
        time_seq.push_back(prev_t + vgraph_data[row_start + local_idx]);
        break;
      }
    }
    prev_t = time_seq.back();
    prev_pos = pos_seq.back();
    prev_vgraph_node_idx = vgraph_node_idx;
  }

  if (goal_tw_idx == num_tw) {
    pos_seq.push_back(final_pos);
    time_seq.push_back(end_time);
  } else {
    pos_seq.push_back(final_pos);
    time_seq.push_back(prev_t + (final_pos - prev_pos).norm()/vmax_agent);
    if (end_time > time_seq.back()) {
      // Handle waiting for target
      pos_seq.push_back(final_pos);
      time_seq.push_back(end_time);
    } else if (end_time < time_seq.back()) {
      if (end_time < time_seq.back() - 1e-4) {
        throw std::runtime_error("end_time < time_seq.back() - 1e-4");
      }
      time_seq.back() = end_time;
    }
  }
  mtvg_mutex.unlock_shared();

  if (!store_value_and_add_node) {
    return end_time;
  }

  add_mtvg_node(final_pos, goal_tw_idx, end_time);

  omp_set_lock(&efat_locks[start_tw_idx][goal_tw_idx]);
  efat_maps[start_tw_idx][goal_tw_idx][start_time] = end_time;
  omp_unset_lock(&efat_locks[start_tw_idx][goal_tw_idx]);

  double dist = (pos_seq[0] - vertex_locs[start_node_idx]).norm();
  for (int seq_idx = 1; seq_idx < pos_seq.size(); ++seq_idx) {
    dist += (pos_seq[seq_idx] - pos_seq[seq_idx - 1]).norm();
  }
  omp_set_lock(&efat_dist_locks[start_tw_idx][goal_tw_idx]);
  efat_dist_maps[start_tw_idx][goal_tw_idx][start_time] = dist;
  omp_unset_lock(&efat_dist_locks[start_tw_idx][goal_tw_idx]);

  return end_time;
}

double MTVG::get_efat_dist(double start_time, int start_tw_idx, int goal_tw_idx) {
  if (start_tw_idx >= intercept_nodes.size()) {
    std::cout << start_tw_idx << " " << intercept_nodes.size() << std::endl;
    throw std::runtime_error("start_tw_idx >= intercept_nodes.size()");
  }
  if (goal_tw_idx >= intercept_nodes.size()) {
    std::cout << goal_tw_idx << " " << intercept_nodes.size() << std::endl;
    throw std::runtime_error("goal_tw_idx >= intercept_nodes.size()");
  }

  omp_set_lock(&efat_dist_locks[start_tw_idx][goal_tw_idx]);
  auto it = efat_dist_maps[start_tw_idx][goal_tw_idx].find(start_time);
  if (it != efat_dist_maps[start_tw_idx][goal_tw_idx].end()) {
    omp_unset_lock(&efat_dist_locks[start_tw_idx][goal_tw_idx]);
    return it->second;
  }
  omp_unset_lock(&efat_dist_locks[start_tw_idx][goal_tw_idx]);
  throw std::runtime_error("Never computed EFAT for start_time, start_tw_idx, goal_tw_idx with store_value_and_add_node = true");
}

double MTVG::find_lfdt(std::vector<double> &time_seq, std::vector<Vector2d> &pos_seq, int start_tw_idx, int goal_tw_idx, double end_time, bool store_value_and_add_node, bool populate_trj) {
  if (start_tw_idx >= intercept_nodes.size()) {
    std::cout << start_tw_idx << " " << intercept_nodes.size() << std::endl;
    throw std::runtime_error("start_tw_idx >= intercept_nodes.size()");
  }
  if (goal_tw_idx >= intercept_nodes.size()) {
    std::cout << goal_tw_idx << " " << intercept_nodes.size() << std::endl;
    throw std::runtime_error("goal_tw_idx >= intercept_nodes.size()");
  }

  if (!populate_trj) {
    omp_set_lock(&lfdt_locks[start_tw_idx][goal_tw_idx]);
    auto it = lfdt_maps[start_tw_idx][goal_tw_idx].find(end_time);
    if (it != lfdt_maps[start_tw_idx][goal_tw_idx].end()) {
      omp_unset_lock(&lfdt_locks[start_tw_idx][goal_tw_idx]);
      return it->second;
    }
    omp_unset_lock(&lfdt_locks[start_tw_idx][goal_tw_idx]);
  }

  omp_set_lock(&intercept_nodes_locks[goal_tw_idx]);
  auto it = intercept_nodes[goal_tw_idx].find(end_time);
  if (it == intercept_nodes[goal_tw_idx].end()) {
    std::cout << goal_tw_idx << " " << end_time << std::endl;
    throw std::runtime_error("it == intercept_nodes[goal_tw_idx].end()");
  }
  omp_unset_lock(&intercept_nodes_locks[goal_tw_idx]);
  int end_node_idx = it->second;

  mtvg_mutex.lock_shared();

  std::vector<long> visible_vertices_for_start_node(1, -1);
  std::vector<Vector2d> visible_intervals_for_start_node(1, -Vector2d::Ones());
  if (start_tw_idx != num_tw) {
    // Check whether end_node_idx can see start_tw_idx
    double t0 = tws(start_tw_idx, 0);
    double t1 = tws(start_tw_idx, 1);

    Vector2d p0 = tw_p0.row(start_tw_idx).transpose() + tw_vels.row(start_tw_idx).transpose()*t0;
    Vector2d p1 = tw_p0.row(start_tw_idx).transpose() + tw_vels.row(start_tw_idx).transpose()*t1;
    // Find polygon crossings
    std::vector<double> ts;
    if (is_point_in_polygon(p0, vpolys[end_node_idx])) {
      ts.push_back(t0);
    }
    if (is_point_in_polygon(p1, vpolys[end_node_idx])) {
      ts.push_back(t1);
    }
    for (int row = 0; row < vpolys[end_node_idx].rows(); ++row) {
      double percent = lineSegmentsIntersectPercent(p0(0), p0(1), p1(0), p1(1),
                                                    vpolys[end_node_idx](row, 0), vpolys[end_node_idx](row, 1), vpolys[end_node_idx](row, 2), vpolys[end_node_idx](row, 3),
                                                    true);
      if (std::isfinite(percent)) {
        ts.push_back(t0 + percent*(t1 - t0));
      }
    }

    std::sort(ts.begin(), ts.end());
    visible_vertices_for_start_node = visible_vertices_per_tw[start_tw_idx];
    visible_intervals_for_start_node = visible_intervals_per_tw[start_tw_idx];
    for (int seq_idx = 0; seq_idx + 1 < ts.size(); seq_idx += 2) {
      visible_vertices_for_start_node.push_back(end_node_idx);  
      double start = ts[seq_idx];
      double end = ts[1 + seq_idx];
      visible_intervals_for_start_node.push_back(Vector2d(start, end));
    }
    for (int visible_interval_idx = 0; visible_interval_idx < visible_intervals_for_start_node.size(); ++visible_interval_idx) {
      visible_intervals_for_start_node[visible_interval_idx] = Vector2d(-visible_intervals_for_start_node[visible_interval_idx](1),
                                                                        -visible_intervals_for_start_node[visible_interval_idx](0));
    }
  }

  Matrix<double, 1, 1> cost;
  VectorXl vgraph_node_seq = solve_min_time_segment_interception_astar_problem(cost,
                                                                               end_node_idx,
                                                                               vgraph_indptr,
                                                                               vgraph_indices, 
                                                                               vgraph_data, 
                                                                               visible_vertices_for_start_node,
                                                                               visible_intervals_for_start_node,
                                                                               vertex_locs,
                                                                               start_tw_idx == num_tw ? vertex_locs[depot_vertex_idx] : Vector2d(tw_p0.row(start_tw_idx).transpose()),
                                                                               start_tw_idx == num_tw ? Vector2d::Zero() : Vector2d(-tw_vels.row(start_tw_idx).transpose()),
                                                                               start_tw_idx == num_tw ? -max_depot_return_time : -tws(start_tw_idx, 1),
                                                                               start_tw_idx == num_tw ? 0. : -tws(start_tw_idx, 0),
                                                                               vmax_agent,
                                                                               start_tw_idx == num_tw ? depot_vertex_idx : vertex_locs.size(),
                                                                               -end_time,
                                                                               depot_vertex_idx);

  if (std::isinf(cost(0))) {
    mtvg_mutex.unlock_shared();
    return -std::numeric_limits<double>::infinity();
  }

  double start_time = -(cost(0, 0) - end_time);
  if (start_tw_idx == num_tw && start_time < 0.) {
    mtvg_mutex.unlock_shared();
    return -std::numeric_limits<double>::infinity();
  }

  Vector2d start_pos;
  if (start_tw_idx == num_tw) {
    start_pos = vertex_locs[depot_vertex_idx];
  } else {
    start_pos = tw_p0.row(start_tw_idx).transpose() + tw_vels.row(start_tw_idx).transpose()*start_time;
  }

  if (populate_trj) {
    vgraph_node_seq.reverseInPlace();
    time_seq.clear();
    pos_seq.clear();

    double prev_t = start_time;
    Vector2d prev_pos = start_pos;
    int prev_vgraph_node_idx = vgraph_node_seq(0);
    for (int seq_idx = 1; seq_idx < vgraph_node_seq.size(); ++seq_idx) {
      int vgraph_node_idx = vgraph_node_seq(seq_idx);
      pos_seq.push_back(vertex_locs[vgraph_node_idx]);
      int row_start = vgraph_indptr[prev_vgraph_node_idx];
      int row_end = vgraph_indptr[prev_vgraph_node_idx + 1];
      for (int local_idx = 0; local_idx < row_end - row_start; ++local_idx) {
        if (vgraph_indices[row_start + local_idx] == vgraph_node_idx) {
          time_seq.push_back(prev_t + vgraph_data[row_start + local_idx]);
          break;
        }
      }
      prev_t = time_seq.back();
      prev_pos = pos_seq.back();
      prev_vgraph_node_idx = vgraph_node_idx;
    }

    pos_seq.push_back(vertex_locs[end_node_idx]);
    time_seq.push_back(prev_t + (vertex_locs[end_node_idx] - prev_pos).norm()/vmax_agent);
    if (end_time > time_seq.back()) {
      // Handle waiting for target
      pos_seq.push_back(vertex_locs[end_node_idx]);
      time_seq.push_back(end_time);
    } else if (end_time < time_seq.back()) {
      if (end_time < time_seq.back() - 1e-4) {
        throw std::runtime_error("end_time < time_seq.back() - 1e-4");
      }
      time_seq.back() = end_time;
    }
  }
  mtvg_mutex.unlock_shared();


  if (!store_value_and_add_node) {
    return start_time;
  }

  add_mtvg_node(start_pos, start_tw_idx, start_time);
  omp_set_lock(&lfdt_locks[start_tw_idx][goal_tw_idx]);
  lfdt_maps[start_tw_idx][goal_tw_idx][end_time] = start_time;
  omp_unset_lock(&lfdt_locks[start_tw_idx][goal_tw_idx]);

  return start_time;
}

const MatrixXd &MTVG::get_efat_mat() {
  if (!computed_efat_mat) {
    throw std::runtime_error("We did not compute EFAT matrix");
  }
  return efat_mat;
}

const MatrixXd &MTVG::get_lfdt_mat() {
  return lfdt_mat;
}

void MTVG::compute_efat_mat() {
  efat_mat = std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_tw + 1, num_tw + 1);;
  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int flattened_idx = 0; flattened_idx < (num_tw + 1)*(num_tw + 1); ++flattened_idx) {
    int tw_idx1 = flattened_idx/(num_tw + 1);
    int tw_idx2 = flattened_idx%(num_tw + 1);
    if (tw_idx1 == tw_idx2) {
      continue;
    }
    if (tw_idx1 != num_tw && tw_idx2 != num_tw && tw_to_target_ptr(tw_idx1) == tw_to_target_ptr(tw_idx2)) {
      continue;
    }

    std::vector<double> dummy_time_seq;
    std::vector<Vector2d> dummy_pos_seq;
    efat_mat(tw_idx1, tw_idx2) = find_efat(dummy_time_seq,
                                           dummy_pos_seq,
                                           tw_idx1 == num_tw ? 0. : tws(tw_idx1, 0),
                                           tw_idx1,
                                           tw_idx2,
                                           true,
                                           false);
  }
  computed_efat_mat = true;
}

void MTVG::compute_lfdt_mat() {
  lfdt_mat = -std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_tw + 1, num_tw + 1);
  omp_set_num_threads(num_threads);
  #pragma omp parallel for
  for (int flattened_idx = 0; flattened_idx < (num_tw + 1)*(num_tw + 1); ++flattened_idx) {
    int tw_idx1 = flattened_idx/(num_tw + 1);
    int tw_idx2 = flattened_idx%(num_tw + 1);
    if (tw_idx1 == tw_idx2) {
      continue;
    }
    if (tw_idx1 != num_tw && tw_idx2 != num_tw && tw_to_target_ptr(tw_idx1) == tw_to_target_ptr(tw_idx2)) {
      continue;
    }

    std::vector<double> dummy_time_seq;
    std::vector<Vector2d> dummy_pos_seq;
    lfdt_mat(tw_idx1, tw_idx2) = find_lfdt(dummy_time_seq,
                                           dummy_pos_seq,
                                           tw_idx1,
                                           tw_idx2,
                                           tw_idx2 == num_tw ? max_depot_return_time : tws(tw_idx2, 1),
                                           true,
                                           false);
  }
}

double MTVG::find_min_time_trajectory_through_tw_seq(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &tw_seq, double t0, bool populate_trj) {
  if (tw_seq[0] != num_tw) {
    throw std::runtime_error("tw_seq[0] != num_tw");
  }
  double t = t0;
  Vector3d wp(vertex_locs[depot_vertex_idx](0), vertex_locs[depot_vertex_idx](1), t0);
  wp_seq.push_back(wp);
  for (int seq_idx = 1; seq_idx < tw_seq.size(); ++seq_idx) {
    std::vector<double> time_seq;
    std::vector<Vector2d> pos_seq;
    t = find_efat(time_seq, pos_seq, t, tw_seq[seq_idx - 1], tw_seq[seq_idx], true, populate_trj);
    if (std::isinf(t)) {
      wp_seq.clear();
      return std::numeric_limits<double>::infinity();
    }
    if (populate_trj) {
      Vector3d wp(pos_seq.back()(0), pos_seq.back()(1), time_seq.back());
      wp_seq.push_back(wp);
    }
  }
  return t;
}

VectorXl MTVG::get_shortest_infeasible_prefix(Ref<VectorXd> interception_times, const Ref<const VectorXl> &tw_seq, double t0) {
  if (tw_seq[0] != num_tw) {
    throw std::runtime_error("tw_seq[0] != num_tw");
  }
  double t = t0;
  interception_times[0] = t;
  for (int seq_idx = 1; seq_idx < tw_seq.size(); ++seq_idx) {
    std::vector<double> time_seq;
    std::vector<Vector2d> pos_seq;
    t = find_efat(time_seq, pos_seq, t, tw_seq[seq_idx - 1], tw_seq[seq_idx], true, false);
    if (std::isinf(t)) {
      return VectorXl(tw_seq.head(seq_idx + 1));
    }
    interception_times[seq_idx] = t;
  }
  return VectorXl::Zero(0);
}
