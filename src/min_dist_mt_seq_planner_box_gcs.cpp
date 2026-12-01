#include "mt_vrp_o/min_dist_mt_seq_planner_box_gcs.h"
#include <unordered_set>
#include "mt_vrp_o/fixed_mt_seq_box_label.h"
#include "mt_vrp_o/geometry_utils.h"
#include "mt_vrp_o/sft_linear.h"
#include <omp.h>
#include <queue>
#include <chrono>
#include <iostream>
#include <CGAL/convex_hull_2.h>
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include "mt_vrp_o/path_unfolding_label.h"

typedef CGAL::Exact_predicates_exact_constructions_kernel K;
typedef K::Point_2 Point;

MinDistMTSeqPlannerBoxGCS::MinDistMTSeqPlannerBoxGCS(int num_threads,
                                         double vmax,
                                         const Ref<const Vector2d> &depot_pos,
                                         const Ref<const MatrixXd> &tws,
                                         const Ref<const MatrixXd> &tw_p0,
                                         const Ref<const MatrixXd> &tw_vels,
                                         const Ref<const VectorXl> &tw_to_target_ptr,
                                         const std::vector<py::array_t<double>> &boxes,
                                         const std::vector<py::array_t<long>> &box_adj_list,
                                         bool use_dominance,
                                         bool use_affine_h_val,
                                         bool use_lbg,
                                         bool use_path_unfolding,
                                         bool use_affine_ub,
                                         double subopt_factor,
                                         std::shared_ptr<TargetWindowSegmentation> tw_segmentation,
                                         std::shared_ptr<TargetWindowSegmentation> refined_tw_segmentation,
                                         bool refine_bounds) : MinDistMTSeqPlannerBoxGCS(num_threads,
                                                                                         vmax,
                                                                                         depot_pos,
                                                                                         tws,
                                                                                         tw_p0,
                                                                                         tw_vels,
                                                                                         tw_to_target_ptr,
                                                                                         boxes,
                                                                                         box_adj_list,
                                                                                         nullptr,
                                                                                         use_dominance,
                                                                                         use_affine_h_val,
                                                                                         use_lbg,
                                                                                         use_path_unfolding,
                                                                                         use_affine_ub,
                                                                                         subopt_factor,
                                                                                         tw_segmentation,
                                                                                         refined_tw_segmentation,
                                                                                         refine_bounds) {
}

MinDistMTSeqPlannerBoxGCS::MinDistMTSeqPlannerBoxGCS(int num_threads,
                                         double vmax,
                                         const Ref<const Vector2d> &depot_pos,
                                         const Ref<const MatrixXd> &tws,
                                         const Ref<const MatrixXd> &tw_p0,
                                         const Ref<const MatrixXd> &tw_vels,
                                         const Ref<const VectorXl> &tw_to_target_ptr,
                                         const std::vector<py::array_t<double>> &boxes,
                                         const std::vector<py::array_t<long>> &box_adj_list,
                                         std::shared_ptr<MTVG> mtvg,
                                         bool use_dominance,
                                         bool use_affine_h_val,
                                         bool use_lbg,
                                         bool use_path_unfolding,
                                         bool use_affine_ub,
                                         double subopt_factor,
                                         std::shared_ptr<TargetWindowSegmentation> tw_segmentation,
                                         std::shared_ptr<TargetWindowSegmentation> refined_tw_segmentation,
                                         bool refine_bounds) : num_threads(num_threads),
                                                               vmax(vmax),
                                                               depot_pos(depot_pos),
                                                               tws(tws),
                                                               tw_p0(tw_p0),
                                                               tw_vels(tw_vels),
                                                               tw_to_target_ptr(tw_to_target_ptr),
                                                               num_tw(tws.rows()),
                                                               mtvg(mtvg),
                                                               use_dominance(use_dominance),
                                                               use_affine_h_val(use_affine_h_val),
                                                               use_lbg(use_lbg),
                                                               use_path_unfolding(use_path_unfolding),
                                                               use_affine_ub(use_affine_ub),
                                                               subopt_factor(subopt_factor),
                                                               tw_segmentation(tw_segmentation),
                                                               refined_tw_segmentation(refined_tw_segmentation),
                                                               refine_bounds(refine_bounds) {
  max_depot_return_time = tws.col(1).maxCoeff()*2;

  tw_speeds = VectorXd::Zero(num_tw);
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    tw_speeds(tw_idx) = tw_vels.row(tw_idx).norm();
  }

  dim_q = 2;

  for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
    gurobi_socp_solver_per_thread.push_back(std::make_shared<GurobiSOCPSolver>(false));
  }

  // Node indexing
  if (boxes.size() != box_adj_list.size()) {
    throw std::runtime_error("boxes.size() != box_adj_list.size()");
  }

  int num_nodes = boxes.size() + num_tw + 1; // boxes, tws, depot
  adj_list.resize(num_nodes);
  intersections_per_edge.resize(num_nodes);

  box_nodes_start_idx = 0;
  box_nodes_end_idx = boxes.size();
  tw_nodes_start_idx = box_nodes_end_idx;
  tw_nodes_end_idx = tw_nodes_start_idx + num_tw;
  depot_node_idx = tw_nodes_end_idx;

  // This loop needs to be separate from the following one because we access arbitrary pairs of box indices in the next one
  for (int box_idx = 0; box_idx < boxes.size(); ++box_idx) {
    this->boxes.push_back(MatrixXd(2, dim_q));
    MatrixXd &box = this->boxes.back();
    auto box_arr = boxes[box_idx].unchecked<2>();
    for (int q_idx = 0; q_idx < dim_q; ++q_idx) {
      box(0, q_idx) = box_arr(0, q_idx);
      box(1, q_idx) = box_arr(1, q_idx);
    }
  }

  // Box-to-box adjacency
  for (int box_idx = 0; box_idx < boxes.size(); ++box_idx) {
    int node_idx = box_idx_to_gcs_node_idx(box_idx);
    const MatrixXd &box = this->boxes[box_idx];

    auto neighbors = box_adj_list[box_idx].unchecked<1>();

    adj_list[node_idx].resize(neighbors.size());

    for (int neighbor_idx = 0; neighbor_idx < neighbors.size(); ++neighbor_idx) {
      int adj_box_idx = neighbors(neighbor_idx);
      int neighbor_node_idx = box_idx_to_gcs_node_idx(adj_box_idx);
      adj_list[node_idx][neighbor_idx] = neighbor_node_idx;

      // Compute intersection
      const MatrixXd &adj_box = this->boxes[adj_box_idx];
      double xlow = std::max(box(0, 0), adj_box(0, 0));
      double xhigh = std::min(box(1, 0), adj_box(1, 0));

      double ylow = std::max(box(0, 1), adj_box(0, 1));
      double yhigh = std::min(box(1, 1), adj_box(1, 1));

      if (!(xlow == xhigh || ylow == yhigh)) {
        throw std::runtime_error("Boxes do not share boundary");
      }

      VectorXd lb(dim_q + 1);
      lb(0) = xlow;
      lb(1) = ylow;
      lb(2) = -std::numeric_limits<double>::infinity();
      VectorXd ub(dim_q + 1);
      ub(0) = xhigh;
      ub(1) = yhigh;
      ub(2) = std::numeric_limits<double>::infinity();
      intersections_per_edge[node_idx].push_back(ConvexSet(lb, ub));
    }
  }

  // Depot-to-box adjacency
  bool found = false;
  int depot_box_idx = -1;
  for (int box_idx = 0; box_idx < boxes.size(); ++box_idx) {
    const MatrixXd &box = this->boxes[box_idx];
    if (box(0, 0) <= depot_pos(0) && depot_pos(0) <= box(1, 0) &&
        box(0, 1) <= depot_pos(1) && depot_pos(1) <= box(1, 1)) {
      int box_node_idx = box_idx_to_gcs_node_idx(box_idx);
      adj_list[depot_node_idx].push_back(box_node_idx);
      VectorXd lb(dim_q + 1);
      lb(0) = depot_pos(0);
      lb(1) = depot_pos(1);
      lb(2) = 0.; // Assume agent starts at depot at t = 0
      VectorXd ub(dim_q + 1);
      ub(0) = depot_pos(0);
      ub(1) = depot_pos(1);
      ub(2) = std::numeric_limits<double>::infinity();
      intersections_per_edge[depot_node_idx].push_back(ConvexSet(lb, ub));

      adj_list[box_node_idx].push_back(depot_node_idx);
      intersections_per_edge[box_node_idx].push_back(ConvexSet(lb, ub));

      // std::cout << depot is in box " << box_idx << std::endl;
      found = true;
      break;
    }
  }
  if (!found) {
    std::cout << "depot is not contained in any box" << std::endl;
  }

  // Initial SOCP setup
  z_dim = dim_q + 1; // Position and time
  l_dim = dim_q + 1; // Displacement, distance
  z_idx = 0;
  l_idx = z_idx + z_dim;
  vars_per_edge = l_idx + l_dim;

  // Interception constraints are incorporated within the convex sets per node, not incorporated in zero_cone_per_edge

  // z_x' - target_v_x*z_t' = target_p0_x
  // z_y' - target_v_y*z_t' = target_p0_y
  interception_nnz_per_row = 2;
  num_interception_rows = dim_q;
  interception_nnz = interception_nnz_per_row*num_interception_rows;
  interception_rows.resize(interception_nnz);
  interception_cols.resize(interception_nnz);
  interception_vals.resize(interception_nnz);
  interception_b = VectorXd::Zero(num_interception_rows); // Dummy RHS. Needs to be replaced with target_p0.row(target_idx).transpose()
  for (int q_idx = 0; q_idx < dim_q; ++q_idx) {
    interception_rows(interception_nnz_per_row*q_idx + 0) = q_idx;
    interception_rows(interception_nnz_per_row*q_idx + 1) = q_idx;

    interception_cols(interception_nnz_per_row*q_idx + 0) = z_idx + q_idx;
    interception_cols(interception_nnz_per_row*q_idx + 1) = z_idx + dim_q;

    interception_vals(interception_nnz_per_row*q_idx + 0) = 1.;
    interception_vals(interception_nnz_per_row*q_idx + 1) = 0.; // Dummy. Needs to be replaced with -target_vels(target_idx, q_idx).transpose()
  }

  // Box-to-target-window adjacency
  for (int box_idx = 0; box_idx < boxes.size(); ++box_idx) {
    int box_node_idx = box_idx_to_gcs_node_idx(box_idx);
    for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
      int tw_node_idx = tw_nodes_start_idx + tw_idx;
      Vector2d p0 = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 0);
      Vector2d p1 = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*tws(tw_idx, 1);

      if (line_segment_intersects_rect(p0(0), p0(1), p1(0), p1(1),
                                       this->boxes[box_idx](0, 0), this->boxes[box_idx](0, 1),
                                       this->boxes[box_idx](1, 0), this->boxes[box_idx](1, 1))) {
        adj_list[tw_node_idx].push_back(box_node_idx);
        VectorXd lb(dim_q + 1);
        lb(0) = this->boxes[box_idx](0, 0);
        lb(1) = this->boxes[box_idx](0, 1);
        lb(2) = tws(tw_idx, 0);
        VectorXd ub(dim_q + 1);
        ub(0) = this->boxes[box_idx](1, 0);
        ub(1) = this->boxes[box_idx](1, 1);
        ub(2) = tws(tw_idx, 1);
        interception_b = tw_p0.row(tw_idx).transpose();
        for (int q_idx = 0; q_idx < dim_q; ++q_idx) {
          interception_vals(interception_nnz_per_row*q_idx + 1) = -tw_vels(tw_idx, q_idx);
        }
        intersections_per_edge[tw_node_idx].push_back(ConvexSet(lb, ub, interception_rows, interception_cols, interception_vals, interception_b, VectorXl(0), VectorXl(0), VectorXd(0), VectorXd(0)));

        adj_list[box_node_idx].push_back(tw_node_idx);
        intersections_per_edge[box_node_idx].push_back(intersections_per_edge[tw_node_idx].back());
      }
    }
  }

  // Initial zero cone

  // l_x - (z_x' - p0_x) == 0
  // l_y - (z_y' - p0_y) == 0
  int initial_displacement_cons_nnz_per_row = 2;
  num_initial_displacement_cons_rows = dim_q;
  initial_displacement_cons_nnz = initial_displacement_cons_nnz_per_row*num_initial_displacement_cons_rows;
  VectorXl initial_displacement_cons_rows(initial_displacement_cons_nnz);
  VectorXl initial_displacement_cons_cols(initial_displacement_cons_nnz);
  VectorXd initial_displacement_cons_vals(initial_displacement_cons_nnz);
  VectorXd initial_displacement_cons_b = -depot_pos;
  for (int q_idx = 0; q_idx < dim_q; ++q_idx) {
    initial_displacement_cons_rows(initial_displacement_cons_nnz_per_row*q_idx + 0) = q_idx;
    initial_displacement_cons_rows(initial_displacement_cons_nnz_per_row*q_idx + 1) = q_idx;

    initial_displacement_cons_cols(initial_displacement_cons_nnz_per_row*q_idx + 0) = l_idx + q_idx;
    initial_displacement_cons_cols(initial_displacement_cons_nnz_per_row*q_idx + 1) = z_idx + q_idx;

    initial_displacement_cons_vals(initial_displacement_cons_nnz_per_row*q_idx + 0) = 1.;
    initial_displacement_cons_vals(initial_displacement_cons_nnz_per_row*q_idx + 1) = -1.;
  }
  // std::cout << "Set up initial displacement consistency constraint arrays" << std::endl;


  num_initial_zero_cone = num_initial_displacement_cons_rows;
  initial_zero_cone_nnz = initial_displacement_cons_nnz;

  initial_zero_cone_rows = initial_displacement_cons_rows;
  initial_zero_cone_cols = initial_displacement_cons_cols;
  initial_zero_cone_vals = initial_displacement_cons_vals;
  initial_zero_cone_b = initial_displacement_cons_b;

  /*
  MatrixXd initial_zero_cone_A = MatrixXd::Zero(num_initial_zero_cone, vars_per_edge);
  for (int nnz_idx = 0; nnz_idx < initial_zero_cone_nnz; ++nnz_idx) {
    initial_zero_cone_A(initial_zero_cone_rows(nnz_idx), initial_zero_cone_cols(nnz_idx)) = initial_zero_cone_vals(nnz_idx);
  }
  std::cout << "initial_zero_cone_A = " << std::endl;
  std::cout << initial_zero_cone_A << std::endl;

  std::cout << "initial_zero_cone_b = " << std::endl;
  std::cout << initial_zero_cone_b << std::endl;

  std::cout << "Set up initial zero cone arrays" << std::endl;
  */

  // l_x - (z_x' - z_x) == 0
  // l_y - (z_y' - z_y) == 0
  int displacement_cons_nnz_per_row = 3;
  num_displacement_cons_rows = dim_q;
  displacement_cons_nnz = displacement_cons_nnz_per_row*num_displacement_cons_rows;
  VectorXl displacement_cons_rows(displacement_cons_nnz);
  VectorXl displacement_cons_cols(displacement_cons_nnz);
  VectorXd displacement_cons_vals(displacement_cons_nnz);
  VectorXd displacement_cons_b = VectorXd::Zero(num_displacement_cons_rows);
  for (int q_idx = 0; q_idx < dim_q; ++q_idx) {
    displacement_cons_rows(displacement_cons_nnz_per_row*q_idx + 0) = q_idx;
    displacement_cons_rows(displacement_cons_nnz_per_row*q_idx + 1) = q_idx;
    displacement_cons_rows(displacement_cons_nnz_per_row*q_idx + 2) = q_idx;

    displacement_cons_cols(displacement_cons_nnz_per_row*q_idx + 0) = l_idx + q_idx;
    displacement_cons_cols(displacement_cons_nnz_per_row*q_idx + 1) = z_idx + q_idx;
    displacement_cons_cols(displacement_cons_nnz_per_row*q_idx + 2) = -vars_per_edge + z_idx + q_idx;

    displacement_cons_vals(displacement_cons_nnz_per_row*q_idx + 0) = 1.;
    displacement_cons_vals(displacement_cons_nnz_per_row*q_idx + 1) = -1.;
    displacement_cons_vals(displacement_cons_nnz_per_row*q_idx + 2) = 1.;
  }

  // std::cout << "Set up displacement consistency constraint arrays" << std::endl;

  num_zero_cone_per_edge = num_displacement_cons_rows;
  zero_cone_nnz_per_edge = displacement_cons_nnz;

  zero_cone_rows_per_edge = displacement_cons_rows;
  zero_cone_cols_per_edge = displacement_cons_cols;
  zero_cone_vals_per_edge = displacement_cons_vals;
  zero_cone_b_per_edge = displacement_cons_b;

  /*
  MatrixXd zero_cone_A_per_edge = MatrixXd::Zero(num_zero_cone_per_edge, 2*vars_per_edge);
  for (int nnz_idx = 0; nnz_idx < zero_cone_nnz_per_edge; ++nnz_idx) {
    zero_cone_A_per_edge(zero_cone_rows_per_edge(nnz_idx), vars_per_edge + zero_cone_cols_per_edge(nnz_idx)) = zero_cone_vals_per_edge(nnz_idx);
  }
  std::cout << "zero_cone_A_per_edge = " << std::endl;
  std::cout << zero_cone_A_per_edge << std::endl;
  std::cout << "In the above matrix, the first vars_per_edge columns correspond to the previous edge" << std::endl;

  std::cout << "zero_cone_b_per_edge = " << std::endl;
  std::cout << zero_cone_b_per_edge << std::endl;

  std::cout << "Set up zero cone arrays" << std::endl;
  */

  // l_dist - vmax*(z_t' - t0) <= 0
  int initial_vel_cons_nnz_per_row = 2;
  int num_initial_vel_cons_rows = 1;
  int initial_vel_cons_nnz = initial_vel_cons_nnz_per_row*num_initial_vel_cons_rows;

  Vector2l initial_vel_cons_rows(0, 0);
  Vector2l initial_vel_cons_cols(l_idx + dim_q, 
                                 z_idx + dim_q);
  Vector2d initial_vel_cons_vals(1., -vmax);
  Vector1d initial_vel_cons_b(0.);

  initial_linear_cone_rows = initial_vel_cons_rows;
  initial_linear_cone_cols = initial_vel_cons_cols;
  initial_linear_cone_vals = initial_vel_cons_vals;
  initial_linear_cone_b = initial_vel_cons_b;
  num_initial_linear_cone = num_initial_vel_cons_rows;
  initial_linear_cone_nnz = initial_vel_cons_nnz;

  /*
  MatrixXd initial_linear_cone_A = MatrixXd::Zero(num_initial_linear_cone, vars_per_edge);
  for (int nnz_idx = 0; nnz_idx < initial_linear_cone_nnz; ++nnz_idx) {
    initial_linear_cone_A(initial_linear_cone_rows(nnz_idx), initial_linear_cone_cols(nnz_idx)) = initial_linear_cone_vals(nnz_idx);
  }
  std::cout << "initial_linear_cone_A = " << std::endl;
  std::cout << initial_linear_cone_A << std::endl;

  std::cout << "initial_linear_cone_b = " << std::endl;
  std::cout << initial_linear_cone_b << std::endl;

  std::cout << "Set up initial linear cone arrays" << std::endl;
  */

  // l_dist - vmax*(z_t' - z_t) <= 0
  int vel_cons_nnz_per_row = 3;
  int num_vel_cons_rows = 1;
  int vel_cons_nnz = vel_cons_nnz_per_row*num_vel_cons_rows;

  Vector3l vel_cons_rows(0, 0, 0);
  Vector3l vel_cons_cols(l_idx + dim_q, 
                         z_idx + dim_q,
                         -vars_per_edge + z_idx + dim_q);
  Vector3d vel_cons_vals(1., -vmax, vmax);
  Vector1d vel_cons_b(0);

  linear_cone_rows_per_edge = vel_cons_rows;
  linear_cone_cols_per_edge = vel_cons_cols;
  linear_cone_vals_per_edge = vel_cons_vals;
  linear_cone_b_per_edge = vel_cons_b;
  num_linear_cone_per_edge = num_vel_cons_rows;
  linear_cone_nnz_per_edge = vel_cons_nnz;

  /*
  MatrixXd linear_cone_A_per_edge = MatrixXd::Zero(num_linear_cone_per_edge, 2*vars_per_edge);
  for (int nnz_idx = 0; nnz_idx < linear_cone_nnz_per_edge; ++nnz_idx) {
    linear_cone_A_per_edge(linear_cone_rows_per_edge(nnz_idx), vars_per_edge + linear_cone_cols_per_edge(nnz_idx)) = linear_cone_vals_per_edge(nnz_idx);
  }
  std::cout << "linear_cone_A_per_edge = " << std::endl;
  std::cout << linear_cone_A_per_edge << std::endl;
  std::cout << "In the above matrix, the first vars_per_edge columns correspond to the previous edge" << std::endl;

  std::cout << "linear_cone_b_per_edge = " << std::endl;
  std::cout << linear_cone_b_per_edge << std::endl;

  std::cout << "Set up linear cone arrays" << std::endl;
  */

  // Profiling data

  // Runtime profiling
  successor_generation_time = 0.;
  sum_of_slowest_thread_successor_generation_times = 0.;
  dominance_operations_time = 0.;
  socp_sparse_matrix_setup_time = 0.;
  socp_gurobi_setup_time = 0.;
  socp_solve_time = 0.;
  total_solve_time = 0.;
  lb_ub_search_time = 0.;

  // Other profiling
  num_expansions = 0;

  heuristic_fitting_time = 0.;
}

// https://stackoverflow.com/questions/4115279/most-efficient-way-of-erasing-deleting-multiple-stdvector-elements-while-retai
void delete_labels(std::vector<FixedMTSeqBoxLabelPtr> &labels, const std::vector<bool> &removal_mask) {
  if (labels.size() != removal_mask.size()) {
    throw std::runtime_error("labels.size() != removal_mask.size()");
  }

  int last = 0;
  for(int i=0; i<labels.size(); ++i, ++last)
  {
     while(i < labels.size() && removal_mask[i])
        ++i;
     if(i >= labels.size()) break;

     // At this point, either removal_mask[last] or labels[last] was moved to a lower position
     labels[last] = labels[i];
  }

  labels.resize(last);
}

// Doesn't strengthen with LFDT
double MinDistMTSeqPlannerBoxGCS::get_tour_cost_lb_backward(const Ref<const VectorXl> &tw_seq) {
  if (tw_seq(0) != num_tw) {
    throw std::runtime_error("tw_seq(0) != num_tw");
  }
  if (tw_seq(tw_seq.size() - 1) != num_tw) {
    throw std::runtime_error("tw_seq(tw_seq.size() - 1) != num_tw");
  }
  if (refined_tw_segmentation == nullptr) {
    throw std::runtime_error("refined_tw_segmentation == nullptr");
  }
  if (!refined_tw_segmentation->get_initialized_cost_lb_mat()) {
    throw std::runtime_error("!refined_tw_segmentation->initialized_cost_lb_mat()");
  }
  // Compute heuristic at each segment
  std::vector<VectorXd> h_vals_per_segment(tw_seq.size());
  const std::vector<std::vector<int>> &tw_to_segment_ptr = refined_tw_segmentation->get_tw_to_segment_ptr();
  h_vals_per_segment.back() = VectorXd::Zero(tw_to_segment_ptr[tw_seq(tw_seq.size() - 1)].size()); // h-value for final tw's segments are zero
  const MatrixXd &segment_cost_lb_mat = refined_tw_segmentation->get_cost_lb_mat();
  for (int tw_seq_idx = tw_seq.size() - 2; tw_seq_idx >= 0; --tw_seq_idx) {
    h_vals_per_segment[tw_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(tw_to_segment_ptr[tw_seq[tw_seq_idx]].size());
    for (int local_segment_idx = 0; local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx]].size(); ++local_segment_idx) {
      int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
      for (int next_local_segment_idx = 0; next_local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx + 1]].size(); ++next_local_segment_idx) {
        int next_global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx + 1]][next_local_segment_idx];
        double cand_h_val = segment_cost_lb_mat(global_segment_idx, next_global_segment_idx) + h_vals_per_segment[tw_seq_idx + 1](next_local_segment_idx);
        if (cand_h_val < h_vals_per_segment[tw_seq_idx](local_segment_idx)) {
          h_vals_per_segment[tw_seq_idx](local_segment_idx) = cand_h_val;
        }
      }
    }
  }
  return h_vals_per_segment[0](0);
}


double MinDistMTSeqPlannerBoxGCS::get_tour_cost_lb(const Ref<const VectorXl> &tw_seq) {
  std::vector<int> segment_seq;
  return get_tour_cost_lb(segment_seq, tw_seq, false);
}

double MinDistMTSeqPlannerBoxGCS::get_tour_cost_lb(std::vector<int> &segment_seq, const Ref<const VectorXl> &tw_seq, bool populate_segment_seq) {
  if (tw_seq(0) != num_tw) {
    throw std::runtime_error("tw_seq(0) != num_tw");
  }
  if (tw_seq(tw_seq.size() - 1) != num_tw) {
    throw std::runtime_error("tw_seq(tw_seq.size() - 1) != num_tw");
  }
  if (refined_tw_segmentation == nullptr) {
    throw std::runtime_error("refined_tw_segmentation == nullptr");
  }
  if (!refined_tw_segmentation->get_initialized_cost_lb_mat()) {
    throw std::runtime_error("!refined_tw_segmentation->initialized_cost_lb_mat()");
  }

  // Compute cost-to-come at each segment
  std::vector<VectorXd> g_vals_per_segment(tw_seq.size());
  const std::vector<std::vector<int>> &tw_to_segment_ptr = refined_tw_segmentation->get_tw_to_segment_ptr();
  g_vals_per_segment[0] = VectorXd::Zero(1);
  const MatrixXd &segment_cost_lb_mat = refined_tw_segmentation->get_cost_lb_mat();
  const VectorXd &segment_end_times = refined_tw_segmentation->get_segment_end_times();
  double efat_val = 0.;
  for (int tw_seq_idx = 1; tw_seq_idx < tw_seq.size(); ++tw_seq_idx) {
    std::vector<double> time_seq;
    std::vector<Vector2d> pos_seq;
    if (mtvg != nullptr) {
      efat_val = mtvg->find_efat(time_seq, pos_seq, efat_val, tw_seq[tw_seq_idx - 1], tw_seq[tw_seq_idx], true, false);
    }

    g_vals_per_segment[tw_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(tw_to_segment_ptr[tw_seq[tw_seq_idx]].size());
    for (int local_segment_idx = 0; local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx]].size(); ++local_segment_idx) {
      int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
      if (mtvg != nullptr && segment_end_times(global_segment_idx) < efat_val) {
        continue;
      }
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]][prev_local_segment_idx];
        double cand_g_val = g_vals_per_segment[tw_seq_idx - 1](prev_local_segment_idx) + segment_cost_lb_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_g_val < g_vals_per_segment[tw_seq_idx](local_segment_idx)) {
          g_vals_per_segment[tw_seq_idx](local_segment_idx) = cand_g_val;
        }
      }

      // We can definitely get to this segment because it ends no sooner than the EFAT value
      if (mtvg != nullptr && std::isinf(g_vals_per_segment[tw_seq_idx](local_segment_idx))) {
        throw std::runtime_error("mtvg != nullptr && std::isinf(g_vals_per_segment[tw_seq_idx](local_segment_idx))");
      }
    }
  }

  if (populate_segment_seq && std::isfinite(g_vals_per_segment[tw_seq.size() - 1](0))) {
    int local_segment_idx = 0;
    int global_segment_idx = tw_to_segment_ptr[num_tw][0];
    segment_seq.clear();
    segment_seq.push_back(global_segment_idx);
    for (int tw_seq_idx = tw_seq.size() - 1; tw_seq_idx > 0; --tw_seq_idx) {
      int best_prev_global = -1;
      int best_prev_local = -1;
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]][prev_local_segment_idx];
        double cand_lb = g_vals_per_segment[tw_seq_idx - 1](prev_local_segment_idx) + segment_cost_lb_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_lb == g_vals_per_segment[tw_seq_idx](local_segment_idx)) {
          best_prev_global = prev_global_segment_idx;
          best_prev_local = prev_local_segment_idx;
          break;
        }
      }
      if (best_prev_global == -1) {
        throw std::runtime_error("best_prev_global == -1");
      }
      global_segment_idx = best_prev_global;
      local_segment_idx = best_prev_local;
      segment_seq.push_back(global_segment_idx);
    }
    std::reverse(segment_seq.begin(), segment_seq.end());
  }

  return g_vals_per_segment.back()(0);
}

double MinDistMTSeqPlannerBoxGCS::get_tour_cost_ub(const Ref<const VectorXl> &tw_seq) {
  std::vector<VectorXd> wp_seq;
  return get_tour_cost_ub(wp_seq, tw_seq, false);
}

double MinDistMTSeqPlannerBoxGCS::get_tour_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &tw_seq, bool populate_wp_seq) {
  return get_tour_cost_ub(wp_seq, tw_seq, populate_wp_seq, refined_tw_segmentation);
}

double MinDistMTSeqPlannerBoxGCS::get_tour_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &tw_seq, bool populate_wp_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation) {
  if (tw_seq(0) != num_tw) {
    throw std::runtime_error("tw_seq(0) != num_tw");
  }
  if (tw_seq(tw_seq.size() - 1) != num_tw) {
    throw std::runtime_error("tw_seq(tw_seq.size() - 1) != num_tw");
  }
  if (tw_segmentation == nullptr) {
    throw std::runtime_error("tw_segmentation == nullptr");
  }

  // Uncomment to use the EFAT-based strengthening
  /*
  double prev_tw_efat = 0.;
  Vector2d prev_tw_efat_pos = depot_pos;
  double efat_dist = 0.;
  std::vector<VectorXd> efat_wp_seq;
  if (populate_wp_seq) {
    efat_wp_seq.push_back(Vector3d(depot_pos(0), depot_pos(1), 0.));
  }
  */

  const MatrixXd& segment_starts = tw_segmentation->get_segment_starts();

  std::vector<VectorXd> ub_per_segment_start(tw_seq.size());
  const std::vector<std::vector<int>> &tw_to_segment_ptr = tw_segmentation->get_tw_to_segment_ptr();
  ub_per_segment_start[0] = VectorXd::Zero(tw_to_segment_ptr[tw_seq[0]].size());
  const MatrixXd &segment_start_cost_mat = tw_segmentation->get_segment_start_cost_mat();
  for (int tw_seq_idx = 1; tw_seq_idx < tw_seq.size(); ++tw_seq_idx) {
    double this_tw_efat = std::numeric_limits<double>::infinity();
    /*
    if (mtvg != nullptr) {
      // Uncomment to use the EFAT-based strengthening
      std::vector<double> time_seq;
      std::vector<Vector2d> pos_seq;
      this_tw_efat = mtvg->find_efat(time_seq, pos_seq, prev_tw_efat, tw_seq[tw_seq_idx - 1], tw_seq[tw_seq_idx], true, false);
      Vector2d this_tw_efat_pos = depot_pos;
      if (tw_seq[tw_seq_idx] != num_tw) {
        this_tw_efat_pos = (tw_p0.row(tw_seq[tw_seq_idx]) + tw_vels.row(tw_seq[tw_seq_idx])*this_tw_efat).transpose();
      }
      if (populate_wp_seq) {
        efat_wp_seq.push_back(Vector3d(this_tw_efat_pos(0), this_tw_efat_pos(1), this_tw_efat));
      }

      efat_dist += mtvg->get_efat_dist(prev_tw_efat, tw_seq[tw_seq_idx - 1], tw_seq[tw_seq_idx]);

      prev_tw_efat = this_tw_efat;
      prev_tw_efat_pos = this_tw_efat_pos;
    }
    */

    int num_segments_this_tw = tw_to_segment_ptr[tw_seq[tw_seq_idx]].size();
    ub_per_segment_start[tw_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_this_tw);
    for (int local_segment_idx = 0; local_segment_idx < num_segments_this_tw; ++local_segment_idx) {
      int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]][prev_local_segment_idx];
        double cand_ub = ub_per_segment_start[tw_seq_idx - 1](prev_local_segment_idx) + segment_start_cost_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_ub < ub_per_segment_start[tw_seq_idx](local_segment_idx)) {
          ub_per_segment_start[tw_seq_idx](local_segment_idx) = cand_ub;
        }
      }

      /*
      if (mtvg != nullptr) {
        // Uncomment to use the EFAT-based strengthening
        if (segment_starts(global_segment_idx, 0) >= this_tw_efat || tw_seq[tw_seq_idx] == num_tw) {
          double cand_ub = efat_dist + (tw_seq[tw_seq_idx] == num_tw ? 0. : tw_speeds[tw_seq[tw_seq_idx]]*(segment_starts(global_segment_idx, 0) - this_tw_efat));
          ub_per_segment_start[tw_seq_idx](local_segment_idx) = std::min(ub_per_segment_start[tw_seq_idx](local_segment_idx), cand_ub);
        } else if (segment_starts(global_segment_idx, 0) < this_tw_efat - 1e-4) {
          if (std::isfinite(ub_per_segment_start[tw_seq_idx](local_segment_idx))) {
            throw std::runtime_error("segment_starts(global_segment_idx, 0) < this_tw_efat - 1e-4 && std::isfinite(ub_per_segment_start[tw_seq_idx](local_segment_idx))");
          }
        }
      }
      */
    }
  }

  if (populate_wp_seq && std::isfinite(ub_per_segment_start[tw_seq.size() - 1](0))) {
    const MatrixXd &segment_starts = tw_segmentation->get_segment_starts();
    int local_segment_idx = 0;
    int global_segment_idx = tw_to_segment_ptr[num_tw][0];
    wp_seq.clear();
    wp_seq.push_back(Vector3d(depot_pos(0), depot_pos(1), 0.));
    for (int tw_seq_idx = tw_seq.size() - 1; tw_seq_idx > 0; --tw_seq_idx) {
      int best_prev_global = -1;
      int best_prev_local = -1;
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx - 1]][prev_local_segment_idx];
        double cand_ub = ub_per_segment_start[tw_seq_idx - 1](prev_local_segment_idx) + segment_start_cost_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_ub == ub_per_segment_start[tw_seq_idx](local_segment_idx)) {
          best_prev_global = prev_global_segment_idx;
          best_prev_local = prev_local_segment_idx;
          if (tw_seq_idx == tw_seq.size() - 1) {
            wp_seq.back()(2) = segment_starts(prev_global_segment_idx, 0) + segment_start_cost_mat(prev_global_segment_idx, global_segment_idx)/vmax;
          }
          break;
        }
      }
      if (best_prev_global == -1) {
        if (tw_seq_idx == tw_seq.size() - 1) {
          if (wp_seq.size() != 1) {
            throw std::runtime_error("best_prev_global == -1 && tw_seq_idx == tw_seq.size() - 1 && wp_seq.size() != 1");
          }
          wp_seq.pop_back();
        }
        break;
      }
      global_segment_idx = best_prev_global;
      local_segment_idx = best_prev_local;
      wp_seq.push_back(Vector3d(segment_starts(global_segment_idx, 1), segment_starts(global_segment_idx, 2), segment_starts(global_segment_idx, 0)));
    }
    std::reverse(wp_seq.begin(), wp_seq.end());

    /*
    if (mtvg != nullptr) {
      // Uncomment to use the EFAT-based strengthening
      wp_seq.insert(wp_seq.begin(), efat_wp_seq.begin(), efat_wp_seq.begin() + tw_seq.size() - wp_seq.size());
    }
    */
  }

  return ub_per_segment_start[tw_seq.size() - 1](0);
}

double MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_lb(const Ref<const VectorXl> &target_seq) {
  std::vector<int> segment_seq;
  return get_target_seq_cost_lb(segment_seq, target_seq, false);
}

double MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_lb(std::vector<int> &segment_seq, const Ref<const VectorXl> &target_seq, bool populate_segment_seq) {
  return get_target_seq_cost_lb(segment_seq, target_seq, populate_segment_seq, refined_tw_segmentation);
}

double MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_lb(std::vector<int> &segment_seq, const Ref<const VectorXl> &target_seq, bool populate_segment_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation) {
  int num_targets = tw_segmentation->get_target_to_tw_ptr().size();
  if (target_seq(0) != num_targets) {
    throw std::runtime_error("target_seq(0) != num_targets");
  }
  if (target_seq(target_seq.size() - 1) != num_targets) {
    throw std::runtime_error("target_seq(target_seq.size() - 1) != num_targets");
  }
  if (tw_segmentation == nullptr) {
    throw std::runtime_error("tw_segmentation == nullptr");
  }
  if (!tw_segmentation->get_initialized_cost_lb_mat()) {
    throw std::runtime_error("!tw_segmentation->initialized_cost_lb_mat()");
  }

  // Compute cost-to-come at each segment
  std::vector<VectorXd> g_vals_per_segment(target_seq.size());
  const std::vector<std::vector<int>> &target_to_segment_ptr = tw_segmentation->get_target_to_segment_ptr();
  g_vals_per_segment[0] = VectorXd::Zero(1);
  const MatrixXd &segment_cost_lb_mat = tw_segmentation->get_cost_lb_mat();
  const VectorXd &segment_end_times = tw_segmentation->get_segment_end_times();
  double efat_val = 0.;
  int efat_tw_idx = num_tw;
  for (int target_seq_idx = 1; target_seq_idx < target_seq.size(); ++target_seq_idx) {
    /*
    if (mtvg != nullptr) {
      std::vector<double> time_seq;
      std::vector<Vector2d> pos_seq;
      if (target_seq[target_seq_idx] == num_targets) {
        efat_val = mtvg->find_efat(time_seq, pos_seq, efat_val, efat_tw_idx, num_tw, true, false);
      } else {
        bool obtained_efat = false;
        for (int tw_idx : tw_segmentation->get_target_to_tw_ptr()[target_seq[target_seq_idx]]) {
          if (efat_val > mtvg->get_lfdt_mat()(efat_tw_idx, tw_idx)) {
            continue;
          }
          efat_val = mtvg->find_efat(time_seq, pos_seq, efat_val, efat_tw_idx, tw_idx, true, false);
          if (std::isinf(efat_val)) {
            throw std::runtime_error("std::isinf(efat_val) but efat_val <= mtvg->get_lfdt_mat()(efat_tw_idx, tw_idx)");
          }
          efat_tw_idx = tw_idx;
          obtained_efat = true;
          break;
        }
        if (!obtained_efat) {
          throw std::runtime_error("!obtained_efat");
        }
      }
    }
    */

    g_vals_per_segment[target_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[target_seq[target_seq_idx]].size());
    for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx]].size(); ++local_segment_idx) {
      int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx];
      /*
      if (mtvg != nullptr && segment_end_times(global_segment_idx) < efat_val) {
        continue;
      }
      */
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx - 1]][prev_local_segment_idx];
        double cand_g_val = g_vals_per_segment[target_seq_idx - 1](prev_local_segment_idx) + segment_cost_lb_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_g_val < g_vals_per_segment[target_seq_idx](local_segment_idx)) {
          g_vals_per_segment[target_seq_idx](local_segment_idx) = cand_g_val;
        }
      }
    }
  }

  if (populate_segment_seq && std::isfinite(g_vals_per_segment[target_seq.size() - 1](0))) {
    int local_segment_idx = 0;
    int global_segment_idx = target_to_segment_ptr[num_targets][0];
    segment_seq.clear();
    segment_seq.push_back(global_segment_idx);
    for (int target_seq_idx = target_seq.size() - 1; target_seq_idx > 0; --target_seq_idx) {
      int best_prev_global = -1;
      int best_prev_local = -1;
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx - 1]][prev_local_segment_idx];
        double cand_lb = g_vals_per_segment[target_seq_idx - 1](prev_local_segment_idx) + segment_cost_lb_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_lb == g_vals_per_segment[target_seq_idx](local_segment_idx)) {
          best_prev_global = prev_global_segment_idx;
          best_prev_local = prev_local_segment_idx;
          break;
        }
      }
      if (best_prev_global == -1) {
        throw std::runtime_error("best_prev_global == -1");
      }
      global_segment_idx = best_prev_global;
      local_segment_idx = best_prev_local;
      segment_seq.push_back(global_segment_idx);
    }
    std::reverse(segment_seq.begin(), segment_seq.end());
  }

  return g_vals_per_segment.back()(0);
}

double MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_lb_with_additional_time_windows(const Ref<const VectorXl> &target_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, const Ref<const MatrixXd> &additional_time_windows) {
  int num_targets = tw_segmentation->get_target_to_tw_ptr().size();
  if (target_seq(0) != num_targets) {
    throw std::runtime_error("target_seq(0) != num_targets");
  }
  if (target_seq(target_seq.size() - 1) != num_targets) {
    throw std::runtime_error("target_seq(target_seq.size() - 1) != num_targets");
  }
  if (tw_segmentation == nullptr) {
    throw std::runtime_error("tw_segmentation == nullptr");
  }
  if (!tw_segmentation->get_initialized_cost_lb_mat()) {
    throw std::runtime_error("!tw_segmentation->initialized_cost_lb_mat()");
  }

  // Compute cost-to-come at each segment
  std::vector<VectorXd> g_vals_per_segment(target_seq.size());
  const std::vector<std::vector<int>> &target_to_segment_ptr = tw_segmentation->get_target_to_segment_ptr();
  g_vals_per_segment[0] = VectorXd::Zero(1);
  const MatrixXd &segment_cost_lb_mat = tw_segmentation->get_cost_lb_mat();
  const VectorXd &segment_end_times = tw_segmentation->get_segment_end_times();
  double efat_val = 0.;
  int efat_tw_idx = num_tw;
  for (int target_seq_idx = 1; target_seq_idx < target_seq.size(); ++target_seq_idx) {
    /*
    if (mtvg != nullptr) {
      std::vector<double> time_seq;
      std::vector<Vector2d> pos_seq;
      if (target_seq[target_seq_idx] == num_targets) {
        efat_val = mtvg->find_efat(time_seq, pos_seq, efat_val, efat_tw_idx, num_tw, true, false);
      } else {
        bool obtained_efat = false;
        for (int tw_idx : tw_segmentation->get_target_to_tw_ptr()[target_seq[target_seq_idx]]) {
          if (efat_val > mtvg->get_lfdt_mat()(efat_tw_idx, tw_idx)) {
            continue;
          }
          efat_val = mtvg->find_efat(time_seq, pos_seq, efat_val, efat_tw_idx, tw_idx, true, false);
          if (std::isinf(efat_val)) {
            throw std::runtime_error("std::isinf(efat_val) but efat_val <= mtvg->get_lfdt_mat()(efat_tw_idx, tw_idx)");
          }
          efat_tw_idx = tw_idx;
          obtained_efat = true;
          break;
        }
        if (!obtained_efat) {
          throw std::runtime_error("!obtained_efat");
        }
      }
    }
    */
    const MatrixXd& segment_starts = tw_segmentation->get_segment_starts();

    g_vals_per_segment[target_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[target_seq[target_seq_idx]].size());
    for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx]].size(); ++local_segment_idx) {
      int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx];
      if (segment_end_times(global_segment_idx) < additional_time_windows(target_seq_idx, 0) || segment_starts(global_segment_idx, 0) > additional_time_windows(target_seq_idx, 1)) {
        continue;
      }
      /*
      if (mtvg != nullptr && segment_end_times(global_segment_idx) < efat_val) {
        continue;
      }
      */
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx - 1]][prev_local_segment_idx];
        double cand_g_val = g_vals_per_segment[target_seq_idx - 1](prev_local_segment_idx) + segment_cost_lb_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_g_val < g_vals_per_segment[target_seq_idx](local_segment_idx)) {
          g_vals_per_segment[target_seq_idx](local_segment_idx) = cand_g_val;
        }
      }
    }
  }

  return g_vals_per_segment.back()(0);
}

double MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_ub(const Ref<const VectorXl> &target_seq) {
  std::vector<VectorXd> wp_seq;
  return get_target_seq_cost_ub(wp_seq, target_seq, false);
}

double MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &target_seq, bool populate_wp_seq) {
  return get_target_seq_cost_ub(wp_seq, target_seq, populate_wp_seq, refined_tw_segmentation);
}

double MinDistMTSeqPlannerBoxGCS::get_target_seq_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &target_seq, bool populate_wp_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation) {
  int num_targets = tw_segmentation->get_target_to_tw_ptr().size();
  if (target_seq(0) != num_targets) {
    throw std::runtime_error("target_seq(0) != num_targets");
  }
  if (target_seq(target_seq.size() - 1) != num_targets) {
    throw std::runtime_error("target_seq(target_seq.size() - 1) != num_targets");
  }
  if (tw_segmentation == nullptr) {
    throw std::runtime_error("tw_segmentation == nullptr");
  }

  // Uncomment to use the EFAT-based strengthening
  /*
  double prev_target_efat = 0.;
  int prev_efat_tw_idx = num_tw;
  Vector2d prev_target_efat_pos = depot_pos;
  double efat_dist = 0.;
  std::vector<VectorXd> efat_wp_seq;
  if (populate_wp_seq) {
    efat_wp_seq.push_back(Vector3d(depot_pos(0), depot_pos(1), 0.));
  }
  */

  const MatrixXd& segment_starts = tw_segmentation->get_segment_starts();

  std::vector<VectorXd> ub_per_segment_start(target_seq.size());
  const std::vector<std::vector<int>> &target_to_segment_ptr = tw_segmentation->get_target_to_segment_ptr();
  ub_per_segment_start[0] = VectorXd::Zero(target_to_segment_ptr[target_seq[0]].size());
  const MatrixXd &segment_start_cost_mat = tw_segmentation->get_segment_start_cost_mat();
  for (int target_seq_idx = 1; target_seq_idx < target_seq.size(); ++target_seq_idx) {
    double this_target_efat = std::numeric_limits<double>::infinity();
    /*
    if (mtvg != nullptr) {
      // Uncomment to use the EFAT-based strengthening
      std::vector<double> time_seq;
      std::vector<Vector2d> pos_seq;
      int this_efat_tw_idx;
      if (target_seq[target_seq_idx] == num_targets) {
        this_target_efat = mtvg->find_efat(time_seq, pos_seq, prev_target_efat, prev_efat_tw_idx, num_tw, true, false);
        this_efat_tw_idx = num_tw;
      } else {
        for (int tw_idx : tw_segmentation->get_target_to_tw_ptr()[target_seq[target_seq_idx]]) {
          if (prev_target_efat > mtvg->get_lfdt_mat()(prev_efat_tw_idx, tw_idx)) {
            continue;
          }

          this_target_efat = mtvg->find_efat(time_seq, pos_seq, prev_target_efat, prev_efat_tw_idx, tw_idx, true, false);
          if (std::isinf(this_target_efat)) {
            throw std::runtime_error("std::isinf(this_target_efat) but prev_target_efat <= mtvg->get_lfdt_mat()(prev_efat_tw_idx, tw_idx)");
          }
          this_efat_tw_idx = tw_idx;
          break;
        }
      }
      if (std::isinf(this_target_efat)) {
        throw std::runtime_error("std::isinf(this_target_efat)");
      }
      Vector2d this_target_efat_pos = depot_pos;
      if (target_seq[target_seq_idx] != num_targets) {
        this_target_efat_pos = (tw_p0.row(this_efat_tw_idx) + tw_vels.row(this_efat_tw_idx)*this_target_efat).transpose();
      }
      if (populate_wp_seq) {
        efat_wp_seq.push_back(Vector3d(this_target_efat_pos(0), this_target_efat_pos(1), this_target_efat));
      }

      efat_dist += mtvg->get_efat_dist(prev_target_efat, prev_efat_tw_idx, this_efat_tw_idx);

      prev_target_efat = this_target_efat;
      prev_target_efat_pos = this_target_efat_pos;
      prev_efat_tw_idx = this_efat_tw_idx;
    }
    */

    int num_segments_this_target = target_to_segment_ptr[target_seq[target_seq_idx]].size();
    ub_per_segment_start[target_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_this_target);
    for (int local_segment_idx = 0; local_segment_idx < num_segments_this_target; ++local_segment_idx) {
      int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx];
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx - 1]][prev_local_segment_idx];
        double cand_ub = ub_per_segment_start[target_seq_idx - 1](prev_local_segment_idx) + segment_start_cost_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_ub < ub_per_segment_start[target_seq_idx](local_segment_idx)) {
          ub_per_segment_start[target_seq_idx](local_segment_idx) = cand_ub;
        }
      }

      /*
      if (mtvg != nullptr) {
        // Uncomment to use the EFAT-based strengthening
        if (segment_starts(global_segment_idx, 0) >= this_target_efat || target_seq[target_seq_idx] == num_targets) {
          double follow_dist = 0.;
          for (int local_segment_idx2 = 0; local_segment_idx2 < local_segment_idx; ++local_segment_idx2) {
            int global_segment_idx2 = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx2];
            double start_time2 = tw_segmentation->get_segment_starts()(global_segment_idx2, 0);
            double end_time2 = tw_segmentation->get_segment_end_times()(global_segment_idx2);
            if (end_time2 < this_target_efat) {
              continue;
            }
            if (start_time2 <= this_target_efat && this_target_efat <= end_time2) {
              follow_dist += (end_time2 - this_target_efat)/(end_time2 - start_time2)*tw_segmentation->get_segment_traversal_costs_per_target()[target_seq[target_seq_idx]](local_segment_idx2);
            } else {
              follow_dist += tw_segmentation->get_segment_traversal_costs_per_target()[target_seq[target_seq_idx]](local_segment_idx2);
            }
          }

          double cand_ub = efat_dist + follow_dist;
          ub_per_segment_start[target_seq_idx](local_segment_idx) = std::min(ub_per_segment_start[target_seq_idx](local_segment_idx), cand_ub);
        } else if (segment_starts(global_segment_idx, 0) < this_target_efat - 1e-4) {
          if (std::isfinite(ub_per_segment_start[target_seq_idx](local_segment_idx))) {
            throw std::runtime_error("segment_starts(global_segment_idx, 0) < this_target_efat - 1e-4 && std::isfinite(ub_per_segment_start[target_seq_idx](local_segment_idx))");
          }
        }
      }
      */
    }

  }

  if (populate_wp_seq && std::isfinite(ub_per_segment_start[target_seq.size() - 1](0))) {
    const MatrixXd &segment_starts = tw_segmentation->get_segment_starts();
    int local_segment_idx = 0;
    int global_segment_idx = target_to_segment_ptr[num_targets][0];
    wp_seq.clear();
    wp_seq.push_back(Vector3d(depot_pos(0), depot_pos(1), 0.));
    for (int target_seq_idx = target_seq.size() - 1; target_seq_idx > 0; --target_seq_idx) {
      int best_prev_global = -1;
      int best_prev_local = -1;
      for (int prev_local_segment_idx = 0; prev_local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx - 1]].size(); ++prev_local_segment_idx) {
        int prev_global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx - 1]][prev_local_segment_idx];
        double cand_ub = ub_per_segment_start[target_seq_idx - 1](prev_local_segment_idx) + segment_start_cost_mat(prev_global_segment_idx, global_segment_idx);
        if (cand_ub == ub_per_segment_start[target_seq_idx](local_segment_idx)) {
          best_prev_global = prev_global_segment_idx;
          best_prev_local = prev_local_segment_idx;
          if (target_seq_idx == target_seq.size() - 1) {
            wp_seq.back()(2) = segment_starts(prev_global_segment_idx, 0) + segment_start_cost_mat(prev_global_segment_idx, global_segment_idx)/vmax;
          }
          break;
        }
      }
      if (best_prev_global == -1) {
        if (target_seq_idx == target_seq.size() - 1) {
          if (wp_seq.size() != 1) {
            throw std::runtime_error("best_prev_global == -1 && target_seq_idx == target_seq.size() - 1 && wp_seq.size() != 1");
          }
          wp_seq.pop_back();
        }
        break;
      }
      global_segment_idx = best_prev_global;
      local_segment_idx = best_prev_local;
      wp_seq.push_back(Vector3d(segment_starts(global_segment_idx, 1), segment_starts(global_segment_idx, 2), segment_starts(global_segment_idx, 0)));
    }
    std::reverse(wp_seq.begin(), wp_seq.end());

    /*
    if (mtvg != nullptr) {
      // Uncomment to use the EFAT-based strengthening
      wp_seq.insert(wp_seq.begin(), efat_wp_seq.begin(), efat_wp_seq.begin() + target_seq.size() - wp_seq.size());
    }
    */
  }

  return ub_per_segment_start[target_seq.size() - 1](0);
}

Vector2d MinDistMTSeqPlannerBoxGCS::solve_target_seq(std::vector<VectorXd> &best_wp_seq, const Ref<const VectorXl> &target_seq, double time_limit, double cost_ub, Ref<Matrix<bool, 1, 1>> found_bounded_subopt_soln_or_proved_infeasible) {
  auto start_time = std::chrono::high_resolution_clock::now();
  omp_set_num_threads(num_threads);

  if (use_lbg) {
    throw std::runtime_error("solve_target_seq invoked with use_lbg");
  }

  if (refine_bounds) {
    if (subopt_factor == 1) {
      throw std::runtime_error("refine_bounds && subopt_factor == 1");
    }
    found_bounded_subopt_soln_or_proved_infeasible(0) = false;
    double prev_ub = std::numeric_limits<double>::infinity();
    double prev_lb = 0.;
    int num_refinements = 0;
    while (true) {
      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
      if (((double)nanos)/1e9 > time_limit) {
        std::cout << "Timed out" << std::endl;
        break;
      }

      auto lb_ub_search_start_time = std::chrono::high_resolution_clock::now();

      std::vector<int> segment_seq;
      double target_seq_cost_lb = get_target_seq_cost_lb(segment_seq, target_seq, true);

      /*
      const MatrixXd &departure_times_per_cost_lb_mat_edge = refined_tw_segmentation->get_departure_times_per_cost_lb_mat_edge();
      const MatrixXd &arrival_times_per_cost_lb_mat_edge = refined_tw_segmentation->get_arrival_times_per_cost_lb_mat_edge();
      double prev_arrival_time = 0.;
      for (int seq_idx = 0; seq_idx + 1 < segment_seq.size(); ++seq_idx) {
        // std::cout << departure_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1]) - prev_arrival_time << std::endl;
        std::cout << "seq_idx = " << seq_idx << ", departure_time = " << departure_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1]) << ", arrival_time = " << arrival_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1]) << " departure time == arrival time? " << (departure_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1]) == prev_arrival_time) << std::endl;
        prev_arrival_time = arrival_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1]);
      }
      std::cout << std::endl;
      */

      best_wp_seq.clear();
      double target_seq_cost_ub = get_target_seq_cost_ub(best_wp_seq, target_seq, true);

      auto lb_ub_search_stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(lb_ub_search_stop_time - lb_ub_search_start_time).count();
      lb_ub_search_time += ((double)nanos)/1e9;

      // I think since we reallocate segments in the non-selective refinement, these errors are not valid
      /*
      if (target_seq_cost_lb < prev_lb) {
        throw std::runtime_error("Refined and lower bound went down (or we did not refine and lower bound < 0)");
      }
      if (target_seq_cost_ub > prev_ub) {
        throw std::runtime_error("Refined and upper bound went up (or we did not refine and upper bound > inf)");
      }
      */
      prev_ub = target_seq_cost_ub;
      prev_lb = target_seq_cost_lb;
      found_bounded_subopt_soln_or_proved_infeasible(0) = target_seq_cost_ub <= subopt_factor*target_seq_cost_lb;
      std::cout << "current suboptimality bound is " << target_seq_cost_ub/target_seq_cost_lb << ", and desired is " << subopt_factor << ". Upper bound is " << target_seq_cost_ub << ". Lower bound is " << target_seq_cost_lb << std::endl;
      if (found_bounded_subopt_soln_or_proved_infeasible(0)) {
        std::cout << "returning" << std::endl;
        break;
      } else {
        if (std::isinf(target_seq_cost_lb)) {
          throw std::runtime_error("std::isinf(target_seq_cost_lb) but not found_bounded_subopt_soln_or_proved_infeasible(0)");
        }
        if (segment_seq.size() < 2) {
          throw std::runtime_error("segment_seq.size() < 2 but not found_bounded_subopt_soln_or_proved_infeasible(0)");
        }
        std::cout << "refining" << std::endl;
        // refined_tw_segmentation->refine();
        // refined_tw_segmentation->refine(tw_seq.segment(1, tw_seq.size() - 2));
        VectorXl segments_to_refine(segment_seq.size() - 2);
        std::vector<std::vector<double>> subdivision_times(segment_seq.size() - 2);
        const MatrixXd& segment_starts = refined_tw_segmentation->get_segment_starts();
        const MatrixXd& segment_end_times = refined_tw_segmentation->get_segment_end_times();
        const MatrixXd &segment_cost_lb_mat = refined_tw_segmentation->get_cost_lb_mat();
        for (int seq_idx = 1; seq_idx < segment_seq.size() - 1; ++seq_idx) {
          segments_to_refine(seq_idx - 1) = segment_seq[seq_idx];

          /*
          int num_subdivisions_this_segment = num_refinements + 1;
          for (int subdivision = 0; subdivision < num_subdivisions_this_segment; ++subdivision) {
            double percent = (subdivision + 1)/(double)(num_subdivisions_this_segment + 1);
            subdivision_times[seq_idx - 1].push_back((1 - percent)*segment_starts(segment_seq[seq_idx], 0) + percent*segment_end_times(segment_seq[seq_idx]));
          }
          */
          subdivision_times[seq_idx - 1].push_back(0.5*(segment_starts(segment_seq[seq_idx], 0) + segment_end_times(segment_seq[seq_idx])));

          /*
          if (arrival_times_per_cost_lb_mat_edge(segment_seq[seq_idx - 1], segment_seq[seq_idx]) != departure_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1])) {
            std::cout << "seq_idx = " << seq_idx << ", discontinuity of " << departure_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1]) - arrival_times_per_cost_lb_mat_edge(segment_seq[seq_idx - 1], segment_seq[seq_idx]) << " s" << std::endl;
            subdivision_times[seq_idx - 1].push_back(0.5*(arrival_times_per_cost_lb_mat_edge(segment_seq[seq_idx - 1], segment_seq[seq_idx]) + departure_times_per_cost_lb_mat_edge(segment_seq[seq_idx], segment_seq[seq_idx + 1])));
            if (segment_starts(segment_seq[seq_idx], 0) > subdivision_times[seq_idx - 1].back()) {
              throw std::runtime_error("segment_starts(segment_seq[seq_idx], 0) > subdivision_times[seq_idx - 1].back()");
            }

            if (segment_end_times(segment_seq[seq_idx]) < subdivision_times[seq_idx - 1].back()) {
              throw std::runtime_error("segment_end_times(segment_seq[seq_idx]) < subdivision_times[seq_idx - 1].back()");
            }
          } else {
            // If there's no discontinuity, subdivide current and previous segment at points such that timing constraint is violated (if possible)
            double t = departure_times_per_cost_lb_mat_edge(segment_seq[seq_idx - 1], segment_seq[seq_idx]);
            double Delta_t = segment_cost_lb_mat(segment_seq[seq_idx - 1], segment_seq[seq_idx])/vmax;
            double t_prime = arrival_times_per_cost_lb_mat_edge(segment_seq[seq_idx - 1], segment_seq[seq_idx]);
            if (t + Delta_t > t_prime) {
              std::cout << "seq_idx = " << seq_idx << ", timing violation" << std::endl;
              double overline_t_prime = segment_end_times(segment_seq[seq_idx]);
              double underline_t = segment_starts(segment_seq[seq_idx - 1], 0);

              // We're in a scenario where t' - t < \Delta t \leq \overline{t}' - \underline{t}
              // Let \delta_1 = \Delta t - (t' - t)
              // Let \delta_2 = \overline{t}' - \underline{t} - \Delta t
              // We want to move \overline{t}' - \underline{t} down by \delta_1/2 + \delta_2

              double delta_1 = Delta_t - (t_prime - t);
              double delta_2 = overline_t_prime - underline_t - Delta_t;
              double delta = delta_1/2 + delta_2;

              double percent = (t - underline_t)/(overline_t_prime - t_prime + t - underline_t);
              double percent_prime = (overline_t_prime - t_prime)/(overline_t_prime - t_prime + t - underline_t);
              if (percent != 0) {
                if (seq_idx == 1) {
                  throw std::runtime_error("percent != 0 && seq_idx == 1");
                }
                subdivision_times[seq_idx - 2].push_back(underline_t + percent*delta);

                if (segment_starts(segment_seq[seq_idx - 1], 0) > subdivision_times[seq_idx - 2].back()) {
                  throw std::runtime_error("segment_starts(segment_seq[seq_idx - 1], 0) > subdivision_times[seq_idx - 2].back()");
                }

                if (segment_end_times(segment_seq[seq_idx - 1]) < subdivision_times[seq_idx - 2].back()) {
                  throw std::runtime_error("segment_end_times(segment_seq[seq_idx - 1]) < subdivision_times[seq_idx - 2].back()");
                }
              }
              if (percent_prime != 0) {
                subdivision_times[seq_idx - 1].push_back(overline_t_prime - percent_prime*delta);
                if (segment_starts(segment_seq[seq_idx], 0) > subdivision_times[seq_idx - 1].back()) {
                  throw std::runtime_error("segment_starts(segment_seq[seq_idx], 0) > subdivision_times[seq_idx - 1].back()");
                }

                if (segment_end_times(segment_seq[seq_idx]) < subdivision_times[seq_idx - 1].back()) {
                  throw std::runtime_error("segment_end_times(segment_seq[seq_idx]) < subdivision_times[seq_idx - 1].back()");
                }
              }
            }
          }
          */
        }
        refined_tw_segmentation->refine_particular_segments(segments_to_refine, subdivision_times);
        std::cout << "refined" << std::endl;
        ++num_refinements;
      }
    }

    auto stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
    total_solve_time += ((double)nanos)/1e9;

    return Vector2d(prev_ub, prev_lb);
  }

  throw std::runtime_error("Did not implement lower convex hull heuristic for target-tours");

  const std::vector<VectorXi> target_to_tw_ptr = tw_segmentation->get_target_to_tw_ptr();
  int num_targets = target_to_tw_ptr.size();

  if (target_seq.size() < 2) {
    throw std::runtime_error("target_seq.size() < 2");
  }

  if (target_seq[0] != num_targets) {
    throw std::runtime_error("target_seq[0] != num_targets");
  }
  for (int seq_idx = 1; seq_idx < target_seq.size(); ++seq_idx) {
    if (target_seq[seq_idx] == num_targets && seq_idx + 1 != target_seq.size()) {
      throw std::runtime_error("target_seq[seq_idx] == num_targets && seq_idx + 1 != target_seq.size()");
    }
  }

  VectorXd lfdt_chain = -std::numeric_limits<double>::infinity()*VectorXd::Ones(target_seq.size());
  if (use_affine_h_val && mtvg != nullptr) {
    /*
    // If we aren't using the affine h-value, we compute an obstacle-unaware heuristic through the remaining targets which will satisfy the LFDT constraints anyway
    if (target_seq(target_seq.size() - 1) == num_targets) {
      lfdt_chain(target_seq.size() - 1) = max_depot_return_time;
    } else {
      lfdt_chain(target_seq.size() - 1) = tws(target_to_tw_ptr[target_seq(target_seq.size() - 1)].tail<1>()(0), 1);
    }
    int next_tw_idx = num_tw;
    for (int target_seq_idx = target_seq.size() - 2; target_seq_idx >= 0; --target_seq_idx) {
      int num_tw_this_target = target_seq_idx == 0 ? 1 : target_to_tw_ptr[target_seq[target_seq_idx]].size();
      for (int local_tw_idx = num_tw_this_target - 1; local_tw_idx >= 0; --local_tw_idx) {
        int tw_idx = target_seq_idx == 0 ? num_tw : target_to_tw_ptr[target_seq[target_seq_idx]][local_tw_idx];
        std::vector<double> dummy_time_seq;
        std::vector<Vector2d> dummy_pos_seq;
        lfdt_chain(target_seq_idx) = mtvg->find_lfdt(dummy_time_seq, dummy_pos_seq, tw_idx, next_tw_idx, lfdt_chain(target_seq_idx + 1), true, false);
        if (std::isfinite(lfdt_chain(target_seq_idx))) {
          next_tw_idx = tw_idx;
          break;
        }
      }
      if (std::isinf(lfdt_chain(target_seq_idx))) {
        found_bounded_subopt_soln_or_proved_infeasible(0) = true;
        return Vector2d(std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity());
        // I am not throwing the error below in case we want to take MTVG out of pricing
        // throw std::runtime_error("Target sequence is infeasible. We should not be passing infeasible sequences when we are using mtvg");
      }
    }
    */
  }

  std::vector<VectorXd> h_val_affine_fn_per_target;
  if (use_affine_h_val) {
    auto heuristic_fitting_start_time = std::chrono::high_resolution_clock::now();

    std::vector<VectorXd> h_vals_per_segment;
    std::vector<VectorXd> start_times_per_segment;
    get_costs_to_go_for_target_seq(h_vals_per_segment, h_val_affine_fn_per_target, target_seq, start_times_per_segment, false);

    auto heuristic_fitting_stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(heuristic_fitting_stop_time - heuristic_fitting_start_time).count();
    heuristic_fitting_time += ((double)nanos)/1e9;
  }

  if (use_affine_ub) {
    throw std::runtime_error("use_affine_ub obsolete");
  }

  std::vector<long> best_node_seq;

  // Each label corresponds to a node.
  std::priority_queue<FixedMTSeqBoxLabelPtr, std::vector<FixedMTSeqBoxLabelPtr>, compare_fixed_mt_seq_label_ptrs> open_list;
  open_list.push(std::make_shared<FixedMTSeqBoxLabel>(1, depot_node_idx, nullptr, 0., 0., 0., 0., 0.));

  std::unordered_map<int, std::vector<FixedMTSeqBoxLabelPtr>> labels_per_node;

  num_f_vals_computed_per_call.push_back(1);
  num_expansions_per_call.push_back(0);

  omp_lock_t cost_ub_lock;
  omp_init_lock(&cost_ub_lock);

  while (open_list.size() && open_list.top()->f_val < cost_ub) {
    auto stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
    if (((double)nanos)/1e9 > time_limit) {
      std::cout << "Timed out" << std::endl;
      break;
    }

    FixedMTSeqBoxLabelPtr pop = open_list.top();
    open_list.pop();
    if (pop->prune_upon_expansion) {
      continue;
    }
    num_expansions_per_call.back() += 1;

    /*
    if (true) {
      std::vector<long> node_seq = {};
      FixedMTSeqBoxLabelPtr label = pop;
      while (label->backpointer != nullptr) {
        node_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(node_seq.begin(), node_seq.end());
      for (long node_idx : node_seq) {
        std::cout << node_idx << " ";
      }
      std::cout << std::endl;
      std::cout << "pop f val = " << pop->f_val << " cost_ub = " << cost_ub << std::endl;
    }
    */
    // std::cout << "pop next_tw_seq_idx = " << pop->next_tw_seq_idx << " pop f val = " << pop->f_val << " cost_ub = " << cost_ub << std::endl;

    std::vector<int> successor_node_indices;

    int pop_next_target_idx = target_seq[pop->next_tw_seq_idx];

    for (int cand_successor_node_idx : adj_list[pop->node_idx]) {
      if (gcs_node_is_tw(cand_successor_node_idx) && tw_to_target_ptr(gcs_node_idx_to_tw_idx(cand_successor_node_idx)) != pop_next_target_idx) {
        continue;
      }
      if (cand_successor_node_idx == depot_node_idx && pop_next_target_idx != num_targets) {
        continue;
      }
      successor_node_indices.push_back(cand_successor_node_idx);
    }

    std::vector<std::vector<FixedMTSeqBoxLabelPtr>> successor_labels_per_thread(num_threads);

    VectorXd dominance_operations_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd successor_generation_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd socp_sparse_matrix_setup_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd socp_gurobi_setup_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd socp_solve_time_per_thread = VectorXd::Zero(num_threads);

    for (int successor_node_idx : successor_node_indices) {
      // std::cout << successor_node_idx << std::endl;
      if (labels_per_node.find(successor_node_idx) == labels_per_node.end()) {
        labels_per_node[successor_node_idx] = std::vector<FixedMTSeqBoxLabelPtr>();
      }
    }
    // throw std::runtime_error("intentional error");

    VectorXi num_f_vals_computed_per_thread = VectorXi::Zero(num_threads);

    auto successor_generation_start_time = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for 
    for (int successor_idx = 0; successor_idx < successor_node_indices.size(); ++successor_idx) {
      auto successor_generation_thread_start_time = std::chrono::high_resolution_clock::now();
      int successor_node_idx = successor_node_indices[successor_idx];
      
      // This block is here just so I don't forget to create a thread-local nanos variable later
      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();

      // Don't allow revisits between interceptions of targets
      FixedMTSeqBoxLabelPtr label = pop;
      bool revisit = false;
      while (label->backpointer != nullptr) {
        if (label->node_idx == successor_node_idx) {
          revisit = true;
          break;
        }
        if (gcs_node_is_tw(label->node_idx)) {
          // Target-window
          break;
        }
        label = label->backpointer;
      }
      if (revisit) {
        auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
        successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
        continue;
      }

      bool successor_is_tw = gcs_node_is_tw(successor_node_idx);
      int successor_tw_idx = gcs_node_idx_to_tw_idx(successor_node_idx);

      int next_target_seq_idx;

      if ((successor_is_tw && tw_to_target_ptr(successor_tw_idx) == target_seq[pop->next_tw_seq_idx]) ||
          (successor_node_idx == depot_node_idx && target_seq[pop->next_tw_seq_idx] == num_targets)) {
        next_target_seq_idx = pop->next_tw_seq_idx + 1;
      } else {
        next_target_seq_idx = pop->next_tw_seq_idx;
      }

      label = pop;
      std::vector<long> node_seq = {successor_node_idx}; 
      while (label != nullptr) {
        node_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(node_seq.begin(), node_seq.end());

      /*
      bool on_known_node_seq = true;
      for (int seq_idx = 0; seq_idx < node_seq.size(); ++seq_idx) {
        if (seq_idx >= known_node_seq.size()) {
          on_known_node_seq = false;
          break;
        }
        if (node_seq[seq_idx] != known_node_seq[seq_idx]) {
          on_known_node_seq = false;
          break;
        }
      }
      */
      /*
      if (on_known_node_seq) {
        std::cout << std::endl;
        for (int seq_idx = 0; seq_idx < node_seq.size(); ++seq_idx) {
          std::cout << node_seq[seq_idx] << " ";
        }
        std::cout << "on known node seq" << std::endl;
      }
      */

      VectorXd socp_profiling_data = VectorXd::Zero(3);

      double min_dist = 0.;
      Vector2d min_dist_pos(0, 0);
      double min_time = 0.;
      Vector2d min_time_pos(0, 0);
      double min_time_dist = 0.;
      if (use_dominance && next_target_seq_idx != target_seq.size()) {
        throw std::runtime_error("use_dominance option obsolete");
      }

      std::vector<long> f_val_node_seq = node_seq;
      std::vector<VectorXd> f_val_wp_seq;
      double f_val = std::numeric_limits<double>::infinity();
      if (!use_affine_h_val) {
        throw std::runtime_error("!use_affine_h_val");
      }
      if (next_target_seq_idx == target_seq.size()) {
        stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
        double socp_time_limit = time_limit - ((double)nanos)/1e9;

        f_val = compute_trajectory(f_val_wp_seq, f_val_node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), 0, false);
      } else {
        std::vector<long> tmp_f_val_node_seq = f_val_node_seq;
        int num_tw_next_target = target_seq[next_target_seq_idx] == num_targets ? 1 : target_to_tw_ptr[target_seq[next_target_seq_idx]].size();
        for (int local_tw_idx = 0; local_tw_idx < num_tw_next_target; ++local_tw_idx) {
          if (std::isinf(h_val_affine_fn_per_target[next_target_seq_idx](2*local_tw_idx))) {
            if (std::isfinite(h_val_affine_fn_per_target[next_target_seq_idx](2*local_tw_idx + 1))) {
              throw std::runtime_error("std::isinf(h_val_affine_fn_per_target[next_target_seq_idx](2*local_tw_idx)) but std::isfinite(h_val_affine_fn_per_target[next_target_seq_idx](2*local_tw_idx + 1))");
            }
            continue;
          }

          if (std::isinf(h_val_affine_fn_per_target[next_target_seq_idx](2*local_tw_idx + 1))) {
            throw std::runtime_error("std::isfinite(h_val_affine_fn_per_target[next_target_seq_idx](2*local_tw_idx)) but std::isinf(h_val_affine_fn_per_target[next_target_seq_idx](2*local_tw_idx + 1))");
          }

          int tw_idx;
          if (target_seq[next_target_seq_idx] == num_targets) {
            tw_idx = num_tw;
            tmp_f_val_node_seq.push_back(depot_node_idx);
          } else {
            tw_idx = target_to_tw_ptr[target_seq[next_target_seq_idx]][local_tw_idx];
            tmp_f_val_node_seq.push_back(tw_idx_to_gcs_node_idx(tw_idx));
          }
          std::vector<VectorXd> tmp_f_val_wp_seq;

          stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
          double socp_time_limit = time_limit - ((double)nanos)/1e9;

          double max_interception_time_at_next_unvisited = std::numeric_limits<double>::infinity();
          if (mtvg != nullptr && tw_idx != num_tw) {
            // lfdt_chain is the chain of LFDT values from target to target, which is why we have to take the min
            // with the time window's end time
            // max_interception_time_at_next_unvisited = std::min(lfdt_chain(next_target_seq_idx), tws(tw_idx, 1));
          }
          std::vector<Vector2d> h_vec;
          h_vec.emplace_back(h_val_affine_fn_per_target[next_target_seq_idx].segment<2>(2*local_tw_idx));
          double tmp_f_val = compute_trajectory(tmp_f_val_wp_seq, tmp_f_val_node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), 1, false, h_vec, std::vector<Vector2d>(), max_interception_time_at_next_unvisited);
          if (tmp_f_val < f_val) {
            f_val = tmp_f_val;
            f_val_node_seq = tmp_f_val_node_seq;
            f_val_wp_seq = tmp_f_val_wp_seq;
          }
          tmp_f_val_node_seq.pop_back();
        }
      }

      socp_sparse_matrix_setup_time_per_thread(omp_get_thread_num()) += socp_profiling_data(0);
      socp_gurobi_setup_time_per_thread(omp_get_thread_num()) += socp_profiling_data(1);
      socp_solve_time_per_thread(omp_get_thread_num()) += socp_profiling_data(2);
      num_f_vals_computed_per_thread(omp_get_thread_num()) += 1;
 
      omp_set_lock(&cost_ub_lock);
      if (f_val >= cost_ub) {
        omp_unset_lock(&cost_ub_lock);
        auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
        successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
        continue;
      }
      omp_unset_lock(&cost_ub_lock);

      if (next_target_seq_idx == target_seq.size()) {
        if (target_seq(target_seq.size() - 1) == num_targets) {
          if (successor_node_idx != depot_node_idx) {
            throw std::runtime_error("target_seq(target_seq.size() - 1) == num_targets && successor_node_idx != depot_node_idx");
          }
        } else {
          if (!gcs_node_is_tw(successor_node_idx)) {
            throw std::runtime_error("!gcs_node_is_tw(successor_node_idx)");
          }
          if (gcs_node_idx_to_tw_idx(successor_node_idx) != target_seq(target_seq.size() - 1)) {
            throw std::runtime_error("gcs_node_idx_to_tw_idx(successor_node_idx) != target_seq(target_seq.size() - 1)");
          }
        }
        best_node_seq = f_val_node_seq;
        best_wp_seq = f_val_wp_seq;
        omp_set_lock(&cost_ub_lock);
        cost_ub = f_val;
        omp_unset_lock(&cost_ub_lock);

        auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
        successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
        continue;
      }

      double max_opt_time = 0.;
      double max_opt_dist = 0.;
      if (use_dominance) {
        throw std::runtime_error("use_dominance option obsolete");
      }

      FixedMTSeqBoxLabelPtr successor_label = std::make_shared<FixedMTSeqBoxLabel>(next_target_seq_idx, successor_node_idx, pop, f_val, min_dist, max_opt_dist, min_time, max_opt_time);

      if (use_dominance) {
        throw std::runtime_error("use_dominance option obsolete");
      }

      successor_labels_per_thread[omp_get_thread_num()].push_back(successor_label);

      auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
      successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
    }

    auto successor_generation_stop_time = std::chrono::high_resolution_clock::now();
    nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_stop_time - successor_generation_start_time).count();
    successor_generation_time += ((double)nanos)/1e9;

    num_f_vals_computed_per_call.back() += num_f_vals_computed_per_thread.sum();

    int max_idx = 0;
    for (int thread_idx = 1; thread_idx < num_threads; ++thread_idx) {
      if (successor_generation_time_per_thread(thread_idx) > successor_generation_time_per_thread(max_idx)) {
        max_idx = thread_idx;
      }
    }
    sum_of_slowest_thread_successor_generation_times += successor_generation_time_per_thread(max_idx);
    dominance_operations_time += dominance_operations_time_per_thread(max_idx);
    socp_sparse_matrix_setup_time += socp_sparse_matrix_setup_time_per_thread(max_idx);
    socp_gurobi_setup_time += socp_gurobi_setup_time_per_thread(max_idx);
    socp_solve_time += socp_solve_time_per_thread(max_idx);

    ++num_expansions;

    for (auto &successor_labels : successor_labels_per_thread) {
      for (auto &successor_label : successor_labels) {
        open_list.push(successor_label);
      }
    }
  }

  found_bounded_subopt_soln_or_proved_infeasible(0) = open_list.size() == 0 || open_list.top()->f_val >= cost_ub;

  // Modify best_wp_seq so it only contains waypoints for the target-windows and depot, not other nodes
  std::vector<VectorXd> best_wp_seq_tws_only;
  for (int seq_idx = 0; seq_idx < best_node_seq.size(); ++seq_idx) {
    // std::cout << best_node_seq[seq_idx] << " ";
    if (best_node_seq[seq_idx] == depot_node_idx || gcs_node_is_tw(best_node_seq[seq_idx])) {
      best_wp_seq_tws_only.push_back(best_wp_seq[seq_idx]);
    }
  }
  // std::cout << std::endl;
  best_wp_seq = best_wp_seq_tws_only;

  omp_destroy_lock(&cost_ub_lock);

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  total_solve_time += ((double)nanos)/1e9;

  return Vector2d(cost_ub, cost_ub/subopt_factor);
}

Vector2d MinDistMTSeqPlannerBoxGCS::solve(std::vector<VectorXd> &best_wp_seq, const Ref<const VectorXl> &tw_seq, double time_limit, double cost_ub, Ref<Matrix<bool, 1, 1>> found_bounded_subopt_soln_or_proved_infeasible) {
  if (use_path_unfolding) {
    return solve_via_path_unfolding(best_wp_seq, tw_seq, time_limit, cost_ub, found_bounded_subopt_soln_or_proved_infeasible);
  }
  auto start_time = std::chrono::high_resolution_clock::now();
  omp_set_num_threads(num_threads);

  if (refine_bounds) {
    if (subopt_factor == 1) {
      throw std::runtime_error("refine_bounds && subopt_factor == 1");
    }
    found_bounded_subopt_soln_or_proved_infeasible(0) = false;
    double prev_ub = std::numeric_limits<double>::infinity();
    double prev_lb = 0.;
    while (true) {
      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
      if (((double)nanos)/1e9 > time_limit) {
        std::cout << "Timed out" << std::endl;
        break;
      }

      auto lb_ub_search_start_time = std::chrono::high_resolution_clock::now();

      std::vector<int> segment_seq;
      double tour_cost_lb = get_tour_cost_lb(segment_seq, tw_seq, true);
      best_wp_seq.clear();
      double tour_cost_ub = get_tour_cost_ub(best_wp_seq, tw_seq, true);

      auto lb_ub_search_stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(lb_ub_search_stop_time - lb_ub_search_start_time).count();
      lb_ub_search_time += ((double)nanos)/1e9;

      // I think since we reallocate segments in the non-selective refinement, these errors are not valid
      /*
      if (tour_cost_lb < prev_lb) {
        throw std::runtime_error("Refined and lower bound went down (or we did not refine and lower bound < 0)");
      }
      if (tour_cost_ub > prev_ub) {
        throw std::runtime_error("Refined and upper bound went up (or we did not refine and upper bound > inf)");
      }
      */
      prev_ub = tour_cost_ub;
      prev_lb = tour_cost_lb;
      found_bounded_subopt_soln_or_proved_infeasible(0) = tour_cost_ub <= subopt_factor*tour_cost_lb;
      std::cout << "current suboptimality bound is " << tour_cost_ub/tour_cost_lb << ", and desired is " << subopt_factor << ". Upper bound is " << tour_cost_ub << ". Lower bound is " << tour_cost_lb << std::endl;
      if (found_bounded_subopt_soln_or_proved_infeasible(0)) {
        std::cout << "returning" << std::endl;
        break;
      } else {
        std::cout << "refining" << std::endl;
        // refined_tw_segmentation->refine();
        // refined_tw_segmentation->refine(tw_seq.segment(1, tw_seq.size() - 2));
        VectorXl segments_to_refine(segment_seq.size() - 2);
        for (int i = 1; i < segment_seq.size() - 1; ++i) {
          segments_to_refine(i - 1) = segment_seq[i];
        }
        refined_tw_segmentation->refine_particular_segments(segments_to_refine);
        std::cout << "refined" << std::endl;
      }
    }
    return Vector2d(prev_ub, prev_lb);
  }

  if (tw_seq.size() < 2) {
    throw std::runtime_error("tw_seq.size() < 2");
  }

  if (tw_seq[0] != num_tw) {
    throw std::runtime_error("tw_seq[0] != num_tw");
  }
  for (int seq_idx = 1; seq_idx < tw_seq.size(); ++seq_idx) {
    if (tw_seq[seq_idx] == num_tw && seq_idx + 1 != tw_seq.size()) {
      throw std::runtime_error("tw_seq[seq_idx] == num_tw && seq_idx + 1 != tw_seq.size()");
    }
  }

  // std::vector<long> known_node_seq = {185, 33, 43, 39, 23, 28, 56, 61, 66, 48, 32, 69, 77, 165, 77, 54, 59, 53, 65, 68, 75, 46, 74, 10, 24, 73, 76, 72, 67, 45, 167, 45, 51, 169, 51, 90, 101, 72, 76, 102, 91, 96, 80, 114, 92, 68, 119, 109, 97, 120, 77, 140, 121, 135, 115, 136, 111, 171};

  VectorXd lfdt_chain(tw_seq.size());
  if (use_affine_h_val && mtvg != nullptr) {
    /*
    // If we aren't using the affine h-value, we compute an obstacle-unaware heuristic through the remaining targets which will satisfy the LFDT constraints anyway
    if (tw_seq(tw_seq.size() - 1) == num_tw) {
      lfdt_chain(tw_seq.size() - 1) = max_depot_return_time;
    } else {
      lfdt_chain(tw_seq.size() - 1) = tws(tw_seq(tw_seq.size() - 1), 1);
    }
    for (int tw_seq_idx = tw_seq.size() - 2; tw_seq_idx >= 0; --tw_seq_idx) {
      std::vector<double> dummy_time_seq;
      std::vector<Vector2d> dummy_pos_seq;
      lfdt_chain(tw_seq_idx) = mtvg->find_lfdt(dummy_time_seq, dummy_pos_seq, tw_seq[tw_seq_idx], tw_seq[tw_seq_idx + 1], lfdt_chain(tw_seq_idx + 1), true, false);
      if (std::isinf(lfdt_chain(tw_seq_idx))) {
        found_bounded_subopt_soln_or_proved_infeasible(0) = true;
        return Vector2d(std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity());
        // I am not throwing the error below in case we want to take MTVG out of pricing
        // throw std::runtime_error("tw sequence is infeasible. We should not be passing infeasible sequences when we are using mtvg");
      }
    }
    */
  }

  int num_nodes = adj_list.size();
  MatrixXd lbg_h_vals;
  if (use_lbg) {
    if (lbg_dists_from_nodes_to_tws.rows() == 0) {
      throw std::runtime_error("lbg_dists_from_nodes_to_tws.rows() == 0");
    }
    // lbg_h_vals(tw_seq_idx, node_idx) is the h-value for node_idx after visiting tws up to and including tw_seq[tw_seq_idx]
    lbg_h_vals = MatrixXd::Zero(tw_seq.size() - 1, num_nodes);
    for (int tw_seq_idx = tw_seq.size() - 2; tw_seq_idx >= 0; --tw_seq_idx) {
      int next_tw_gcs_node_idx = tw_idx_to_gcs_node_idx(tw_seq[tw_seq_idx + 1]);
      double next_h_val = (tw_seq_idx == tw_seq.size() - 2) ? 0. : lbg_h_vals(tw_seq_idx + 1, next_tw_gcs_node_idx);
      for (int node_idx = 0; node_idx < num_nodes; ++node_idx) {
        lbg_h_vals(tw_seq_idx, node_idx) = lbg_dists_from_nodes_to_tws(node_idx, tw_seq[tw_seq_idx + 1]) + next_h_val;
      }
    }
  }

  std::vector<double> h_vals_per_tw;
  std::vector<std::vector<Vector2d>> h_val_affine_fns_per_tw;
  std::vector<Vector2d> ub_affine_fn_per_tw;
  if (use_affine_h_val) {
    auto heuristic_fitting_start_time = std::chrono::high_resolution_clock::now();

    std::vector<VectorXd> h_vals_per_segment;
    std::vector<VectorXd> start_times_per_segment;
    get_costs_to_go_for_tw_seq(h_vals_per_segment, h_val_affine_fns_per_tw, tw_seq, start_times_per_segment, false);

    auto heuristic_fitting_stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(heuristic_fitting_stop_time - heuristic_fitting_start_time).count();
    heuristic_fitting_time += ((double)nanos)/1e9;
  }

  if (use_affine_ub) {
    throw std::runtime_error("I am taking out the EFAT-based strengthening of the upper bounds to make the paper simpler. use_affine_ub requires the strengthening");
  }

  std::vector<long> best_node_seq;

  // Each label corresponds to a node.
  std::priority_queue<FixedMTSeqBoxLabelPtr, std::vector<FixedMTSeqBoxLabelPtr>, compare_fixed_mt_seq_label_ptrs> open_list;
  open_list.push(std::make_shared<FixedMTSeqBoxLabel>(1, depot_node_idx, nullptr, 0., 0., 0., 0., 0.));

  std::unordered_map<int, std::vector<FixedMTSeqBoxLabelPtr>> labels_per_node;

  num_f_vals_computed_per_call.push_back(1);
  num_expansions_per_call.push_back(0);

  omp_lock_t cost_ub_lock;
  omp_init_lock(&cost_ub_lock);

  while (open_list.size() && open_list.top()->f_val < cost_ub) {
    auto stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
    if (((double)nanos)/1e9 > time_limit) {
      std::cout << "Timed out" << std::endl;
      break;
    }

    FixedMTSeqBoxLabelPtr pop = open_list.top();
    open_list.pop();
    if (pop->prune_upon_expansion) {
      continue;
    }
    num_expansions_per_call.back() += 1;

    /*
    if (true) {
      std::vector<long> node_seq = {};
      FixedMTSeqBoxLabelPtr label = pop;
      while (label->backpointer != nullptr) {
        node_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(node_seq.begin(), node_seq.end());
      for (long node_idx : node_seq) {
        std::cout << node_idx << " ";
      }
      std::cout << std::endl;
      std::cout << "pop f val = " << pop->f_val << " cost_ub = " << cost_ub << std::endl;
    }
    */
    // std::cout << "pop next_tw_seq_idx = " << pop->next_tw_seq_idx << " pop f val = " << pop->f_val << " cost_ub = " << cost_ub << std::endl;

    std::vector<int> successor_node_indices;

    int pop_next_tw_idx = tw_seq[pop->next_tw_seq_idx];

    for (int cand_successor_node_idx : adj_list[pop->node_idx]) {
      if (gcs_node_is_tw(cand_successor_node_idx) && gcs_node_idx_to_tw_idx(cand_successor_node_idx) != pop_next_tw_idx) {
        continue;
      }
      if (cand_successor_node_idx == depot_node_idx && pop_next_tw_idx != num_tw) {
        continue;
      }
      successor_node_indices.push_back(cand_successor_node_idx);
    }

    std::vector<std::vector<FixedMTSeqBoxLabelPtr>> successor_labels_per_thread(num_threads);

    VectorXd dominance_operations_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd successor_generation_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd socp_sparse_matrix_setup_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd socp_gurobi_setup_time_per_thread = VectorXd::Zero(num_threads);
    VectorXd socp_solve_time_per_thread = VectorXd::Zero(num_threads);

    for (int successor_node_idx : successor_node_indices) {
      // std::cout << successor_node_idx << std::endl;
      if (labels_per_node.find(successor_node_idx) == labels_per_node.end()) {
        labels_per_node[successor_node_idx] = std::vector<FixedMTSeqBoxLabelPtr>();
      }
    }
    // throw std::runtime_error("intentional error");

    VectorXi num_f_vals_computed_per_thread = VectorXi::Zero(num_threads);

    auto successor_generation_start_time = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for 
    for (int successor_idx = 0; successor_idx < successor_node_indices.size(); ++successor_idx) {
      auto successor_generation_thread_start_time = std::chrono::high_resolution_clock::now();
      int successor_node_idx = successor_node_indices[successor_idx];
      
      // This block is here just so I don't forget to create a thread-local nanos variable later
      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();

      // Don't allow revisits between interceptions of targets
      FixedMTSeqBoxLabelPtr label = pop;
      bool revisit = false;
      while (label->backpointer != nullptr) {
        if (label->node_idx == successor_node_idx) {
          revisit = true;
          break;
        }
        if (gcs_node_is_tw(label->node_idx)) {
          // Target-window
          break;
        }
        label = label->backpointer;
      }
      if (revisit) {
        auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
        successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
        continue;
      }

      bool successor_is_tw = gcs_node_is_tw(successor_node_idx);
      int successor_tw_idx = gcs_node_idx_to_tw_idx(successor_node_idx);

      int next_tw_seq_idx;

      if ((successor_is_tw && successor_tw_idx == tw_seq[pop->next_tw_seq_idx]) ||
          (successor_node_idx == depot_node_idx && tw_seq[pop->next_tw_seq_idx] == num_tw)) {
        next_tw_seq_idx = pop->next_tw_seq_idx + 1;
      } else {
        next_tw_seq_idx = pop->next_tw_seq_idx;
      }

      label = pop;
      std::vector<long> node_seq = {successor_node_idx}; 
      while (label != nullptr) {
        node_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(node_seq.begin(), node_seq.end());

      /*
      bool on_known_node_seq = true;
      for (int seq_idx = 0; seq_idx < node_seq.size(); ++seq_idx) {
        if (seq_idx >= known_node_seq.size()) {
          on_known_node_seq = false;
          break;
        }
        if (node_seq[seq_idx] != known_node_seq[seq_idx]) {
          on_known_node_seq = false;
          break;
        }
      }
      */
      /*
      if (on_known_node_seq) {
        std::cout << std::endl;
        for (int seq_idx = 0; seq_idx < node_seq.size(); ++seq_idx) {
          std::cout << node_seq[seq_idx] << " ";
        }
        std::cout << "on known node seq" << std::endl;
      }
      */

      VectorXd socp_profiling_data = VectorXd::Zero(3);

      double min_dist = 0.;
      Vector2d min_dist_pos(0, 0);
      double min_time = 0.;
      Vector2d min_time_pos(0, 0);
      double min_time_dist = 0.;
      if (use_dominance && next_tw_seq_idx != tw_seq.size()) {
        throw std::runtime_error("use_dominance option obsolete");
      }

      std::vector<long> f_val_node_seq = node_seq;
      std::vector<VectorXd> f_val_wp_seq;
      double f_val;
      if (!use_affine_h_val || next_tw_seq_idx == tw_seq.size()) {
        if (use_lbg && next_tw_seq_idx != tw_seq.size()) {
          if (use_affine_ub) {
            throw std::runtime_error("use_lbg && use_affine_ub");
          }
          if (f_val_node_seq.size() == 2) {
            double g_val = 0.;
            double h_val = lbg_h_vals(next_tw_seq_idx - 1, successor_node_idx);
            f_val = g_val + h_val;
          } else {
            stop_time = std::chrono::high_resolution_clock::now();
            nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
            double socp_time_limit = time_limit - ((double)nanos)/1e9;
            double g_val = compute_trajectory(f_val_wp_seq, f_val_node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), 0, false);
            double h_val = lbg_h_vals(next_tw_seq_idx - 1, successor_node_idx);
            f_val = g_val + h_val;
          }
        } else {
          for (int seq_idx = next_tw_seq_idx; seq_idx < tw_seq.size(); ++seq_idx) {
            if (tw_seq[seq_idx] == num_tw) {
              f_val_node_seq.push_back(depot_node_idx);
            } else {
              f_val_node_seq.push_back(tw_idx_to_gcs_node_idx(tw_seq[seq_idx]));
            }
          }

          stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
          double socp_time_limit = time_limit - ((double)nanos)/1e9;

          if (use_affine_ub) {
            f_val = compute_trajectory(f_val_wp_seq, f_val_node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), tw_seq.size() - next_tw_seq_idx, false, std::vector<Vector2d>(), ub_affine_fn_per_tw, std::numeric_limits<double>::infinity());
          } else {
            f_val = compute_trajectory(f_val_wp_seq, f_val_node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), tw_seq.size() - next_tw_seq_idx, false);
          }
        }
      } else {
        if (tw_seq[next_tw_seq_idx] == num_tw) {
          f_val_node_seq.push_back(depot_node_idx);
        } else {
          f_val_node_seq.push_back(tw_idx_to_gcs_node_idx(tw_seq[next_tw_seq_idx]));
        }

        stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
        double socp_time_limit = time_limit - ((double)nanos)/1e9;

        double max_interception_time_at_next_unvisited = std::numeric_limits<double>::infinity();
        if (mtvg != nullptr) {
          // max_interception_time_at_next_unvisited = lfdt_chain(next_tw_seq_idx);
        }

        // std::cout << "computing trj" << std::endl;
        if (use_affine_ub) {
          f_val = compute_trajectory(f_val_wp_seq, f_val_node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), 1, false, h_val_affine_fns_per_tw[next_tw_seq_idx], ub_affine_fn_per_tw, max_interception_time_at_next_unvisited);
        } else {
          f_val = compute_trajectory(f_val_wp_seq, f_val_node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), 1, false, h_val_affine_fns_per_tw[next_tw_seq_idx], std::vector<Vector2d>(), max_interception_time_at_next_unvisited);
        }
        // std::cout << "done computing trj" << std::endl;
      }

      socp_sparse_matrix_setup_time_per_thread(omp_get_thread_num()) += socp_profiling_data(0);
      socp_gurobi_setup_time_per_thread(omp_get_thread_num()) += socp_profiling_data(1);
      socp_solve_time_per_thread(omp_get_thread_num()) += socp_profiling_data(2);

      num_f_vals_computed_per_thread(omp_get_thread_num()) += 1;
 
      omp_set_lock(&cost_ub_lock);
      if (f_val >= cost_ub) {
        omp_unset_lock(&cost_ub_lock);
        auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
        successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
        continue;
      }
      omp_unset_lock(&cost_ub_lock);

      if (next_tw_seq_idx == tw_seq.size()) {
        if (tw_seq(tw_seq.size() - 1) == num_tw) {
          if (successor_node_idx != depot_node_idx) {
            throw std::runtime_error("tw_seq(tw_seq.size() - 1) == num_tw && successor_node_idx != depot_node_idx");
          }
        } else {
          if (!gcs_node_is_tw(successor_node_idx)) {
            throw std::runtime_error("!gcs_node_is_tw(successor_node_idx)");
          }
          if (gcs_node_idx_to_tw_idx(successor_node_idx) != tw_seq(tw_seq.size() - 1)) {
            throw std::runtime_error("gcs_node_idx_to_tw_idx(successor_node_idx) != tw_seq(tw_seq.size() - 1)");
          }
        }
        best_node_seq = f_val_node_seq;
        best_wp_seq = f_val_wp_seq;
        omp_set_lock(&cost_ub_lock);
        cost_ub = f_val;
        omp_unset_lock(&cost_ub_lock);

        auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
        successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
        continue;
      }

      // Determine max optimal time and distance to get to any point in the box
      double max_opt_time = 0.;
      double max_opt_dist = 0.;
      if (use_dominance) {
        throw std::runtime_error("use_dominance option obsolete");
      }

      FixedMTSeqBoxLabelPtr successor_label = std::make_shared<FixedMTSeqBoxLabel>(next_tw_seq_idx, successor_node_idx, pop, f_val, min_dist, max_opt_dist, min_time, max_opt_time);

      if (use_dominance) {
        throw std::runtime_error("use_dominance option obsolete");
      }

      /*
      if (on_known_node_seq) {
        std::cout << "f_val = " << successor_label->f_val << std::endl;
      }
      */

      successor_labels_per_thread[omp_get_thread_num()].push_back(successor_label);
      // std::cout << "check8" << std::endl;

      auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
      successor_generation_time_per_thread(omp_get_thread_num()) += ((double)nanos)/1e9;
    }

    auto successor_generation_stop_time = std::chrono::high_resolution_clock::now();
    nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_stop_time - successor_generation_start_time).count();
    successor_generation_time += ((double)nanos)/1e9;

    num_f_vals_computed_per_call.back() += num_f_vals_computed_per_thread.sum();

    int max_idx = 0;
    for (int thread_idx = 1; thread_idx < num_threads; ++thread_idx) {
      if (successor_generation_time_per_thread(thread_idx) > successor_generation_time_per_thread(max_idx)) {
        max_idx = thread_idx;
      }
    }
    sum_of_slowest_thread_successor_generation_times += successor_generation_time_per_thread(max_idx);
    dominance_operations_time += dominance_operations_time_per_thread(max_idx);
    socp_sparse_matrix_setup_time += socp_sparse_matrix_setup_time_per_thread(max_idx);
    socp_gurobi_setup_time += socp_gurobi_setup_time_per_thread(max_idx);
    socp_solve_time += socp_solve_time_per_thread(max_idx);

    ++num_expansions;

    for (auto &successor_labels : successor_labels_per_thread) {
      for (auto &successor_label : successor_labels) {
        open_list.push(successor_label);
      }
    }
  }

  found_bounded_subopt_soln_or_proved_infeasible(0) = open_list.size() == 0 || open_list.top()->f_val >= cost_ub;

  // Modify best_wp_seq so it only contains waypoints for the target-windows and depot, not other nodes
  std::vector<VectorXd> best_wp_seq_tws_only;
  for (int seq_idx = 0; seq_idx < best_node_seq.size(); ++seq_idx) {
    // std::cout << std::fixed << std::setprecision(std::numeric_limits<double>::max_digits10) << best_wp_seq[seq_idx].transpose() << std::endl;
    // std::cout << best_node_seq[seq_idx] << " ";
    if (best_node_seq[seq_idx] == depot_node_idx || gcs_node_is_tw(best_node_seq[seq_idx])) {
      best_wp_seq_tws_only.push_back(best_wp_seq[seq_idx]);
    }
  }
  // std::cout << std::endl;
  best_wp_seq = best_wp_seq_tws_only;

  omp_destroy_lock(&cost_ub_lock);

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  total_solve_time += ((double)nanos)/1e9;

  return Vector2d(cost_ub, cost_ub/subopt_factor);
}

Vector2d MinDistMTSeqPlannerBoxGCS::solve_via_path_unfolding(std::vector<VectorXd> &best_wp_seq, const Ref<const VectorXl> &tw_seq, double time_limit, double cost_ub, Ref<Matrix<bool, 1, 1>> found_bounded_subopt_soln_or_proved_infeasible) {
  auto start_time = std::chrono::high_resolution_clock::now();
  omp_set_num_threads(num_threads);

  if (refine_bounds) {
    throw std::runtime_error("solve_via_path_unfolding called with refine_bounds == true");
  }

  if (subopt_factor != 1.) {
    throw std::runtime_error("solve_via_path_unfolding called with subopt_factor != 1.");
  }

  int num_nodes = adj_list.size();
  MatrixXd lbg_h_vals;
  if (lbg_dists_from_nodes_to_tws.rows() == 0) {
    throw std::runtime_error("lbg_dists_from_nodes_to_tws.rows() == 0");
  }
  // lbg_h_vals(tw_seq_idx, node_idx) is the h-value for node_idx after visiting tws up to and including tw_seq[tw_seq_idx]
  lbg_h_vals = MatrixXd::Zero(tw_seq.size() - 1, num_nodes);
  for (int tw_seq_idx = tw_seq.size() - 2; tw_seq_idx >= 0; --tw_seq_idx) {
    int next_tw_gcs_node_idx = tw_idx_to_gcs_node_idx(tw_seq[tw_seq_idx + 1]);
    double next_h_val = (tw_seq_idx == tw_seq.size() - 2) ? 0. : lbg_h_vals(tw_seq_idx + 1, next_tw_gcs_node_idx);
    for (int node_idx = 0; node_idx < num_nodes; ++node_idx) {
      lbg_h_vals(tw_seq_idx, node_idx) = lbg_dists_from_nodes_to_tws(node_idx, tw_seq[tw_seq_idx + 1]) + next_h_val;
    }
  }

  std::vector<long> best_node_seq;

  // Each label corresponds to a node.
  std::priority_queue<PathUnfoldingLabelPtr, std::vector<PathUnfoldingLabelPtr>, compare_path_unfolding_label_ptrs> open_list;
  PathUnfoldingLabelPtr initial_ptr = std::make_shared<PathUnfoldingLabel>(1, depot_node_idx, nullptr, 0., 0.);

  for (int node_idx1 : adj_list[depot_node_idx]) {
    int next_tw_seq_idx;
    bool node_idx1_is_tw = gcs_node_is_tw(node_idx1);
    int node_idx1_tw_idx = gcs_node_idx_to_tw_idx(node_idx1);
    if ((node_idx1_is_tw && node_idx1_tw_idx == tw_seq[initial_ptr->next_tw_seq_idx]) ||
        (node_idx1 == depot_node_idx && tw_seq[initial_ptr->next_tw_seq_idx] == num_tw)) {
      next_tw_seq_idx = initial_ptr->next_tw_seq_idx + 1;
    } else {
      next_tw_seq_idx = initial_ptr->next_tw_seq_idx;
    }

    PathUnfoldingLabelPtr node1_ptr = std::make_shared<PathUnfoldingLabel>(next_tw_seq_idx, node_idx1, initial_ptr, 0., 0.);
    for (int node_idx2 : adj_list[node_idx1]) {
      int next_tw_seq_idx;
      bool node_idx2_is_tw = gcs_node_is_tw(node_idx2);
      int node_idx2_tw_idx = gcs_node_idx_to_tw_idx(node_idx2);
      if ((node_idx2_is_tw && node_idx2_tw_idx == tw_seq[node1_ptr->next_tw_seq_idx]) ||
          (node_idx2 == depot_node_idx && tw_seq[node1_ptr->next_tw_seq_idx] == num_tw)) {
        next_tw_seq_idx = node1_ptr->next_tw_seq_idx + 1;
      } else {
        next_tw_seq_idx = node1_ptr->next_tw_seq_idx;
      }

      double g_val = triplet_costs[depot_node_idx][node_idx1][node_idx2];
      double h_val = lbg_h_vals(next_tw_seq_idx - 1, node_idx2);
      double f_val = g_val + h_val;
      if (std::isfinite(f_val)) {
        PathUnfoldingLabelPtr node2_ptr = std::make_shared<PathUnfoldingLabel>(next_tw_seq_idx, node_idx2, node1_ptr, f_val, g_val);
        open_list.push(node2_ptr);
      }
    }
  }

  while (open_list.size() && open_list.top()->f_val < cost_ub) {
    auto stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
    if (((double)nanos)/1e9 > time_limit) {
      std::cout << "Timed out" << std::endl;
      break;
    }

    PathUnfoldingLabelPtr pop = open_list.top();
    open_list.pop();

    /*
    if (true) {
      std::vector<long> node_seq = {};
      PathUnfoldingLabelPtr label = pop;
      while (label->backpointer != nullptr) {
        node_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(node_seq.begin(), node_seq.end());
      for (long node_idx : node_seq) {
        std::cout << node_idx << " ";
      }
      std::cout << std::endl;
      std::cout << "pop f val = " << pop->f_val << " cost_ub = " << cost_ub << std::endl;
    }
    */
    // std::cout << "pop next_tw_seq_idx = " << pop->next_tw_seq_idx << " pop f val = " << pop->f_val << " cost_ub = " << cost_ub << std::endl;

    if (pop->next_tw_seq_idx == tw_seq.size()) {
      PathUnfoldingLabelPtr label = pop;
      
      VectorXd socp_profiling_data = VectorXd::Zero(3);

      std::vector<VectorXd> wp_seq;
      std::vector<long> node_seq; 
      while (label != nullptr) {
        node_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(node_seq.begin(), node_seq.end());

      stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
      double socp_time_limit = time_limit - ((double)nanos)/1e9;

      double trajopt_cost = compute_trajectory(wp_seq, node_seq, socp_time_limit, socp_profiling_data, omp_get_thread_num(), 0, false);
      if (trajopt_cost < pop->f_val) {
        throw std::runtime_error("trajopt_cost < pop->f_val");
      }
      // std::cout << "pop->f_val = " << pop->f_val << " SOCP cost = " << trajopt_cost << std::endl;

      socp_sparse_matrix_setup_time += socp_profiling_data(0);
      socp_gurobi_setup_time += socp_profiling_data(1);
      socp_solve_time += socp_profiling_data(2);

      if (trajopt_cost < cost_ub) {
        best_node_seq = node_seq;
        best_wp_seq = wp_seq;
        cost_ub = trajopt_cost;
        // std::cout << "Updated ub to " << cost_ub << ". lb is " << std::min(open_list.top()->f_val, trajopt_cost) << std::endl;
      }
      continue;
    }

    std::vector<int> successor_node_indices;

    int pop_next_tw_idx = tw_seq[pop->next_tw_seq_idx];

    for (int cand_successor_node_idx : adj_list[pop->node_idx]) {
      if (gcs_node_is_tw(cand_successor_node_idx) && gcs_node_idx_to_tw_idx(cand_successor_node_idx) != pop_next_tw_idx) {
        continue;
      }
      if (cand_successor_node_idx == depot_node_idx && pop_next_tw_idx != num_tw) {
        continue;
      }
      successor_node_indices.push_back(cand_successor_node_idx);
    }

    std::vector<std::vector<PathUnfoldingLabelPtr>> successor_labels_per_thread(num_threads);

    // throw std::runtime_error("intentional error");

    auto successor_generation_start_time = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for 
    for (int successor_idx = 0; successor_idx < successor_node_indices.size(); ++successor_idx) {
      int successor_node_idx = successor_node_indices[successor_idx];
      
      // This block is here just so I don't forget to create a thread-local nanos variable later
      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();

      // Don't allow revisits between interceptions of targets
      PathUnfoldingLabelPtr label = pop;
      bool revisit = false;
      while (label->backpointer != nullptr) {
        if (label->node_idx == successor_node_idx) {
          revisit = true;
          break;
        }
        if (gcs_node_is_tw(label->node_idx)) {
          // Target-window
          break;
        }
        label = label->backpointer;
      }
      if (revisit) {
        continue;
      }

      bool successor_is_tw = gcs_node_is_tw(successor_node_idx);
      int successor_tw_idx = gcs_node_idx_to_tw_idx(successor_node_idx);

      int next_tw_seq_idx;

      if ((successor_is_tw && successor_tw_idx == tw_seq[pop->next_tw_seq_idx]) ||
          (successor_node_idx == depot_node_idx && tw_seq[pop->next_tw_seq_idx] == num_tw)) {
        next_tw_seq_idx = pop->next_tw_seq_idx + 1;
      } else {
        next_tw_seq_idx = pop->next_tw_seq_idx;
      }

      if (pop->backpointer == nullptr) {
        throw std::runtime_error("pop->backpointer == nullptr");
      }
      double g_val = pop->g_val + triplet_costs[pop->backpointer->node_idx][pop->node_idx][successor_node_idx];
      double h_val = next_tw_seq_idx == tw_seq.size() ? 0. : lbg_h_vals(next_tw_seq_idx - 1, successor_node_idx);
      double f_val = g_val + h_val;

      if (f_val >= cost_ub) {
        continue;
      }

      PathUnfoldingLabelPtr successor_label = std::make_shared<PathUnfoldingLabel>(next_tw_seq_idx, successor_node_idx, pop, f_val, g_val);

      /*
      if (on_known_node_seq) {
        std::cout << "f_val = " << successor_label->f_val << std::endl;
      }
      */

      successor_labels_per_thread[omp_get_thread_num()].push_back(successor_label);
      // std::cout << "check8" << std::endl;
    }

    auto successor_generation_stop_time = std::chrono::high_resolution_clock::now();
    nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_stop_time - successor_generation_start_time).count();
    successor_generation_time += ((double)nanos)/1e9;

    ++num_expansions;

    for (auto &successor_labels : successor_labels_per_thread) {
      for (auto &successor_label : successor_labels) {
        open_list.push(successor_label);
      }
    }
  }

  found_bounded_subopt_soln_or_proved_infeasible(0) = open_list.size() == 0 || open_list.top()->f_val >= cost_ub;

  // Modify best_wp_seq so it only contains waypoints for the target-windows and depot, not other nodes
  std::vector<VectorXd> best_wp_seq_tws_only;
  for (int seq_idx = 0; seq_idx < best_node_seq.size(); ++seq_idx) {
    // std::cout << std::fixed << std::setprecision(std::numeric_limits<double>::max_digits10) << best_wp_seq[seq_idx].transpose() << std::endl;
    // std::cout << best_node_seq[seq_idx] << " ";
    if (best_node_seq[seq_idx] == depot_node_idx || gcs_node_is_tw(best_node_seq[seq_idx])) {
      best_wp_seq_tws_only.push_back(best_wp_seq[seq_idx]);
    }
  }
  // std::cout << std::endl;
  best_wp_seq = best_wp_seq_tws_only;

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
  total_solve_time += ((double)nanos)/1e9;

  return Vector2d(cost_ub, cost_ub/subopt_factor);
}

double MinDistMTSeqPlannerBoxGCS::compute_trajectory(std::vector<VectorXd> &wp_seq, const std::vector<long> &node_seq, double time_limit, Ref<VectorXd> profiling_data, int thread_idx, int num_nodes_for_heuristic, bool min_time) {
  return compute_trajectory(wp_seq, node_seq, time_limit, profiling_data, thread_idx, num_nodes_for_heuristic, min_time, std::vector<Vector2d>(), std::vector<Vector2d>(), std::numeric_limits<double>::infinity());
}

double MinDistMTSeqPlannerBoxGCS::compute_trajectory(std::vector<VectorXd> &wp_seq, const std::vector<long> &node_seq, double time_limit, Ref<VectorXd> profiling_data, int thread_idx, int num_nodes_for_heuristic, bool min_time, double max_interception_time_at_next_unvisited) {
  return compute_trajectory(wp_seq, node_seq, time_limit, profiling_data, thread_idx, num_nodes_for_heuristic, min_time, std::vector<Vector2d>(), std::vector<Vector2d>(), max_interception_time_at_next_unvisited);
}

double MinDistMTSeqPlannerBoxGCS::compute_trajectory(std::vector<VectorXd> &wp_seq, const std::vector<long> &node_seq, double time_limit, Ref<VectorXd> profiling_data, int thread_idx, int num_nodes_for_heuristic, bool min_time, const std::vector<Vector2d> &h_val_affine_fns, const std::vector<Vector2d> &ub_affine_fn_per_tw, double max_interception_time_at_next_unvisited) {
  // Point-to-point shortest path time, socp sparse matrix setup time, socp gurobi setup time, socp solve time
  if (profiling_data.size() != 3) {
    throw std::runtime_error("profiling_data.size() != 3");
  }

  auto start_time = std::chrono::high_resolution_clock::now();

  auto socp_sparse_matrix_setup_start_time = std::chrono::high_resolution_clock::now();

  if (node_seq.size() <= 2) {
    throw std::runtime_error("node_seq.size() <= 2");
  }
  if (node_seq[0] != depot_node_idx) {
    throw std::runtime_error("node_seq[0] != depot_node_idx");
  }
  
  if (gcs_node_is_tw(node_seq[1])) {
    throw std::runtime_error("gcs_node_is_tw(node_seq[1])");
  }

  bool use_affine_h_val_this_time = h_val_affine_fns.size();

  // Solve SOCP
  int num_edges = node_seq.size() - 1;
  int num_edges_except_heuristic = num_edges - num_nodes_for_heuristic;
  int num_edges_for_socp = num_edges - 1; // Disregard first edge from depot to the box containing it
  int num_decision_vars = vars_per_edge*num_edges_for_socp + (int)use_affine_h_val_this_time; // Last variable is an auxiliary variable used when taking max of the lines making up the lower convex hull

  VectorXd soln_lb = -std::numeric_limits<double>::infinity()*VectorXd::Ones(num_decision_vars);
  VectorXd soln_ub = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_decision_vars);

  int num_interception_constraints_to_add = 0;
  for (int edge_idx = 1; edge_idx < num_edges_except_heuristic; ++edge_idx) {
    int node_idx = node_seq[edge_idx + 1];
    if (gcs_node_is_tw(node_idx)) {
      if (edge_idx == num_edges_except_heuristic - 1) {
        ++num_interception_constraints_to_add;
      } else {
        // One for when we go from box to target, another when we go from target to box
        num_interception_constraints_to_add += 2;
      }
    }
  }

  for (int edge_idx = num_edges_except_heuristic; edge_idx < num_edges; ++edge_idx) {
    int node_idx = node_seq[edge_idx + 1];
    if (gcs_node_is_tw(node_idx)) {
      ++num_interception_constraints_to_add;
    }
  }

  // std::cout << "adding " << num_interception_constraints_to_add << " interception constraints" << std::endl;

  int zero_cone_nnz = initial_zero_cone_nnz + zero_cone_nnz_per_edge*(num_edges_for_socp - 1) + interception_nnz*num_interception_constraints_to_add;
  int num_zero_cone = num_initial_zero_cone + num_zero_cone_per_edge*(num_edges_for_socp - 1) + num_interception_rows*num_interception_constraints_to_add;

  VectorXl zero_cone_rows(zero_cone_nnz);
  VectorXl zero_cone_cols(zero_cone_nnz);
  VectorXd zero_cone_vals(zero_cone_nnz);
  VectorXd zero_cone_b(num_zero_cone);


  bool add_ub_constraint = ub_affine_fn_per_tw.size();

  // phi >= h_val_affine_fn(0)*t + h_val_affine_fn(1)
  int affine_heuristic_nnz = 2*h_val_affine_fns.size();

  int linear_cone_nnz = initial_linear_cone_nnz + linear_cone_nnz_per_edge*(num_edges_for_socp - 1) + (affine_heuristic_nnz)*(int)use_affine_h_val_this_time;
  int num_linear_cone = num_initial_linear_cone + num_linear_cone_per_edge*(num_edges_for_socp - 1) + (h_val_affine_fns.size())*(int)use_affine_h_val_this_time;

  if (add_ub_constraint) {
    for (int edge_idx = 1; edge_idx < num_edges; ++edge_idx) {
      if (gcs_node_is_tw(node_seq[edge_idx + 1])) {
        linear_cone_nnz += edge_idx + 1;
        ++num_linear_cone;
      }
    }
  }

  VectorXl linear_cone_rows(linear_cone_nnz);
  VectorXl linear_cone_cols(linear_cone_nnz);
  VectorXd linear_cone_vals(linear_cone_nnz);
  VectorXd linear_cone_b(num_linear_cone);

  VectorXd gradient = VectorXd::Zero(num_decision_vars);
  if (use_affine_h_val_this_time) {
    gradient(num_decision_vars - 1) = 1.; // Minimize auxiliary value taking max of lines making up lower convex hull
  }
  std::vector<int> soc_edges;

  int num_vars_so_far = 0;

  int num_zero_cone_so_far = 0;
  int zero_cone_nnz_so_far = 0;

  int num_linear_cone_so_far = 0;
  int linear_cone_nnz_so_far = 0;

  int num_interception_constraints_added = 0;
  int tw_seq_idx = 1;
  for (int edge_idx = 1; edge_idx < num_edges; ++edge_idx) {
    if (edge_idx < num_edges_except_heuristic) {
      // std::cout << "not heuristic edge" << std::endl;
      bool found = false;
      int neighbor_idx = 0;
      for (; neighbor_idx < adj_list[node_seq[edge_idx]].size(); ++neighbor_idx) {
        if (adj_list[node_seq[edge_idx]][neighbor_idx] == node_seq[edge_idx + 1]) {
          found = true;
          break;
        }
      }

      if (!found) {
        throw std::runtime_error("Consecutive nodes in sequence are not adjacent in GCS");
      }

      soln_lb.segment(num_vars_so_far + z_idx, dim_q + 1) = intersections_per_edge[node_seq[edge_idx]][neighbor_idx].lb;
      soln_ub.segment(num_vars_so_far + z_idx, dim_q + 1) = intersections_per_edge[node_seq[edge_idx]][neighbor_idx].ub;

      if (intersections_per_edge[node_seq[edge_idx]][neighbor_idx].A_eq_rows.size()) {
        const VectorXl &A_eq_rows = intersections_per_edge[node_seq[edge_idx]][neighbor_idx].A_eq_rows;
        const VectorXl &A_eq_cols = intersections_per_edge[node_seq[edge_idx]][neighbor_idx].A_eq_cols;
        const VectorXd &A_eq_vals = intersections_per_edge[node_seq[edge_idx]][neighbor_idx].A_eq_vals;
        const VectorXd &b_eq = intersections_per_edge[node_seq[edge_idx]][neighbor_idx].b_eq;
        zero_cone_rows.segment(zero_cone_nnz_so_far, A_eq_rows.size()) = num_zero_cone_so_far*VectorXl::Ones(A_eq_rows.size()) + A_eq_rows;
        zero_cone_cols.segment(zero_cone_nnz_so_far, A_eq_cols.size()) = num_vars_so_far*VectorXl::Ones(A_eq_cols.size()) + A_eq_cols;
        zero_cone_vals.segment(zero_cone_nnz_so_far, A_eq_vals.size()) = A_eq_vals;
        zero_cone_b.segment(num_zero_cone_so_far, b_eq.size()) = b_eq;

        num_zero_cone_so_far += b_eq.size();
        zero_cone_nnz_so_far += A_eq_rows.size();

        ++num_interception_constraints_added;
        // std::cout << "Added " << num_interception_constraints_added << " interception constraints so far" << std::endl;
      }
      
      if (intersections_per_edge[node_seq[edge_idx]][neighbor_idx].A_ineq_rows.size()) {
        throw std::runtime_error("intersections_per_edge[node_seq[edge_idx]][neighbor_idx].A_ineq_rows.size()");
      }
      // std::cout << "done not heuristic edge" << std::endl;
    } else {
      // std::cout << "heuristic edge" << std::endl;
      if (gcs_node_is_tw(node_seq[edge_idx + 1])) {
        int tw_idx = gcs_node_idx_to_tw_idx(node_seq[edge_idx + 1]);
        soln_lb(num_vars_so_far + z_idx + dim_q) = tws(tw_idx, 0);
        soln_ub(num_vars_so_far + z_idx + dim_q) = tws(tw_idx, 1);

        // Need to create temporary variables to multithread
        VectorXd interception_b_tmp = tw_p0.row(tw_idx).transpose();
        VectorXd interception_vals_tmp = interception_vals;
        for (int q_idx = 0; q_idx < dim_q; ++q_idx) {
          interception_vals_tmp(interception_nnz_per_row*q_idx + 1) = -tw_vels(tw_idx, q_idx);
        }

        const VectorXl &A_eq_rows = interception_rows;
        const VectorXl &A_eq_cols = interception_cols;
        const VectorXd &A_eq_vals = interception_vals_tmp;
        const VectorXd &b_eq = interception_b_tmp;
        zero_cone_rows.segment(zero_cone_nnz_so_far, A_eq_rows.size()) = num_zero_cone_so_far*VectorXl::Ones(A_eq_rows.size()) + A_eq_rows;
        zero_cone_cols.segment(zero_cone_nnz_so_far, A_eq_cols.size()) = num_vars_so_far*VectorXl::Ones(A_eq_cols.size()) + A_eq_cols;
        zero_cone_vals.segment(zero_cone_nnz_so_far, A_eq_vals.size()) = A_eq_vals;
        zero_cone_b.segment(num_zero_cone_so_far, b_eq.size()) = b_eq;

        num_zero_cone_so_far += b_eq.size();
        zero_cone_nnz_so_far += A_eq_rows.size();

        ++num_interception_constraints_added;
        // std::cout << "Added " << num_interception_constraints_added << " interception constraints so far" << std::endl;
      } else if (node_seq[edge_idx + 1] == depot_node_idx) {
        soln_lb.segment(num_vars_so_far + z_idx, dim_q) = depot_pos;
        soln_ub.segment(num_vars_so_far + z_idx, dim_q) = depot_pos;
      } else {
        throw std::runtime_error("nodes in heuristic portion of the sequence must be target-windows or depot");
      }
      // std::cout << "done heuristic edge" << std::endl;
    }

    // Distance auxiliary variable >= 0
    soln_lb(num_vars_so_far + l_idx + dim_q) = 0.;

    // std::cout << "set bounds for edge " << edge_idx << std::endl;

    if (edge_idx == 1) {
      zero_cone_rows.segment(zero_cone_nnz_so_far, initial_zero_cone_nnz) = num_zero_cone_so_far*VectorXl::Ones(initial_zero_cone_nnz) + initial_zero_cone_rows;
      // std::cout << "set zero cone rows for edge " << edge_idx << std::endl;
      zero_cone_cols.segment(zero_cone_nnz_so_far, initial_zero_cone_nnz) = num_vars_so_far*VectorXl::Ones(initial_zero_cone_nnz) + initial_zero_cone_cols;
      // std::cout << "set zero cone cols for edge " << edge_idx << std::endl;
      zero_cone_vals.segment(zero_cone_nnz_so_far, initial_zero_cone_nnz) = initial_zero_cone_vals;
      // std::cout << "set zero cone vals for edge " << edge_idx << std::endl;
      zero_cone_b.segment(num_zero_cone_so_far, num_initial_zero_cone) = initial_zero_cone_b;

      num_zero_cone_so_far += initial_zero_cone_b.size();
      zero_cone_nnz_so_far += initial_zero_cone_rows.size();

      linear_cone_rows.head(initial_linear_cone_nnz) = initial_linear_cone_rows;
      linear_cone_cols.head(initial_linear_cone_nnz) = initial_linear_cone_cols;
      linear_cone_vals.head(initial_linear_cone_nnz) = initial_linear_cone_vals;
      linear_cone_b.head(num_initial_linear_cone) = initial_linear_cone_b;

      num_linear_cone_so_far += initial_linear_cone_b.size();
      linear_cone_nnz_so_far += initial_linear_cone_rows.size();

      // std::cout << "set up initial zero cone" << std::endl;
    } else {
      // std::cout << "here" << std::endl;
      zero_cone_rows.segment(zero_cone_nnz_so_far, zero_cone_nnz_per_edge) = num_zero_cone_so_far*VectorXl::Ones(zero_cone_nnz_per_edge) + zero_cone_rows_per_edge;
      // std::cout << "set zero cone rows for edge " << edge_idx << std::endl;
      zero_cone_cols.segment(zero_cone_nnz_so_far, zero_cone_nnz_per_edge) = num_vars_so_far*VectorXl::Ones(zero_cone_nnz_per_edge) + zero_cone_cols_per_edge;
      // std::cout << "set zero cone cols for edge " << edge_idx << std::endl;
      zero_cone_vals.segment(zero_cone_nnz_so_far, zero_cone_nnz_per_edge) = zero_cone_vals_per_edge;
      // std::cout << "set zero cone vals for edge " << edge_idx << std::endl;
      zero_cone_b.segment(num_zero_cone_so_far, num_zero_cone_per_edge) = zero_cone_b_per_edge;
      // std::cout << "set zero cone b for edge " << edge_idx << std::endl;

      // std::cout << "set zero cone for edge " << edge_idx << std::endl;
      // std::cout << "there" << std::endl;

      num_zero_cone_so_far += zero_cone_b_per_edge.size();
      zero_cone_nnz_so_far += zero_cone_rows_per_edge.size();

      linear_cone_rows.segment(linear_cone_nnz_so_far, linear_cone_nnz_per_edge) = num_linear_cone_so_far*VectorXl::Ones(linear_cone_nnz_per_edge) + linear_cone_rows_per_edge;
      linear_cone_cols.segment(linear_cone_nnz_so_far, linear_cone_nnz_per_edge) = num_vars_so_far*VectorXl::Ones(linear_cone_nnz_per_edge) + linear_cone_cols_per_edge;
      linear_cone_vals.segment(linear_cone_nnz_so_far, linear_cone_nnz_per_edge) = linear_cone_vals_per_edge;
      linear_cone_b.segment(num_linear_cone_so_far, num_linear_cone_per_edge) = linear_cone_b_per_edge;

      num_linear_cone_so_far += linear_cone_b_per_edge.size();
      linear_cone_nnz_so_far += linear_cone_rows_per_edge.size();
    }

    if (!min_time) {
      if (edge_idx >= num_edges_except_heuristic) {
        gradient(num_vars_so_far + l_idx + dim_q) = subopt_factor;
      } else {
        gradient(num_vars_so_far + l_idx + dim_q) = 1.;
      }
    }
    if (min_time && edge_idx == num_edges - 1) {
      gradient(num_vars_so_far + z_idx + dim_q) = 1.;
    }
    soc_edges.push_back(edge_idx - 1);

    if (use_affine_h_val_this_time && edge_idx == num_edges_except_heuristic) {
      for (const Vector2d &h_val_affine_fn : h_val_affine_fns) {
        // h_val_affine_fn(0)*t - phi <= -subopt_factor*h_val_affine_fn(1)
        linear_cone_rows.segment(linear_cone_nnz_so_far, 2) = num_linear_cone_so_far*VectorXl::Ones(2);
        linear_cone_cols(linear_cone_nnz_so_far) = num_decision_vars - 1; // phi
        linear_cone_cols(linear_cone_nnz_so_far + 1) = num_vars_so_far + z_idx + dim_q; // t
        linear_cone_vals(linear_cone_nnz_so_far) = -1.; // phi
        linear_cone_vals(linear_cone_nnz_so_far + 1) = subopt_factor*h_val_affine_fn(0); // t
        linear_cone_b(num_linear_cone_so_far) = -subopt_factor*h_val_affine_fn(1);

        num_linear_cone_so_far += 1;
        linear_cone_nnz_so_far += 2;
      }
    }

    num_vars_so_far += vars_per_edge;

    // std::cout << "done edge = " << edge_idx << std::endl;

    if (add_ub_constraint && gcs_node_is_tw(node_seq[edge_idx + 1])) {
      int inner_num_vars_so_far = 0;
      for (int inner_edge_idx = 1; inner_edge_idx <= edge_idx; ++inner_edge_idx) {
        linear_cone_rows(linear_cone_nnz_so_far) = num_linear_cone_so_far;
        linear_cone_cols(linear_cone_nnz_so_far) = inner_num_vars_so_far + l_idx + dim_q;
        linear_cone_vals(linear_cone_nnz_so_far) = 1.;
        ++linear_cone_nnz_so_far;
        inner_num_vars_so_far += vars_per_edge;
      }
      linear_cone_rows(linear_cone_nnz_so_far) = num_linear_cone_so_far;
      linear_cone_cols(linear_cone_nnz_so_far) = inner_num_vars_so_far - vars_per_edge + z_idx + dim_q;
      linear_cone_vals(linear_cone_nnz_so_far) = -ub_affine_fn_per_tw[tw_seq_idx](0);
      linear_cone_b(num_linear_cone_so_far) = ub_affine_fn_per_tw[tw_seq_idx](1);
      ++linear_cone_nnz_so_far;
      ++num_linear_cone_so_far;
    }

    if (gcs_node_is_tw(node_seq[edge_idx + 1])) {
      ++tw_seq_idx;
    }
  }

  if (std::isfinite(max_interception_time_at_next_unvisited)) {
    if (max_interception_time_at_next_unvisited > soln_ub(vars_per_edge*(num_edges_except_heuristic - 1) + z_idx + dim_q) + 1e-4) {
      // Some floating point arithmetic error may cause max_interception_time_at_next_unvisited to be slightly larger than the end of the time window when max_interception_time_at_next_unvisited
      // is computed via LFDT. But if it's more than 1e-4 larger there's definitely an issue
      throw std::runtime_error("max_interception_time_at_next_unvisited > soln_ub(vars_per_edge*(num_edges_except_heuristic - 1) + z_idx + dim_q) + 1e-4");
    }
    soln_ub(vars_per_edge*(num_edges_except_heuristic - 1) + z_idx + dim_q) = max_interception_time_at_next_unvisited;
  }
  
  // std::cout << "Added " << num_interception_constraints_added << " interception constraints" << std::endl;

  // std::cout << "set up bounds and zero cone and linear cone and gradient" << std::endl;

  int A_nnz = zero_cone_nnz + linear_cone_nnz;
  VectorXl A_rows(A_nnz);
  VectorXl A_cols(A_nnz);
  VectorXd A_vals(A_nnz);

  for (int nnz_idx = 0; nnz_idx < A_nnz; ++nnz_idx) {
    if (nnz_idx < zero_cone_nnz) {
      A_rows(nnz_idx) = zero_cone_rows(nnz_idx);
      A_cols(nnz_idx) = zero_cone_cols(nnz_idx);
      A_vals(nnz_idx) = zero_cone_vals(nnz_idx);
    } else if (nnz_idx < zero_cone_nnz + linear_cone_nnz) {
      A_rows(nnz_idx) = num_zero_cone + linear_cone_rows(nnz_idx - zero_cone_nnz);
      A_cols(nnz_idx) = linear_cone_cols(nnz_idx - zero_cone_nnz);
      A_vals(nnz_idx) = linear_cone_vals(nnz_idx - zero_cone_nnz);
    } else {
      throw std::runtime_error("Out of bounds while populating A_rows and A_cols and A_vals");
    }
  }

  // std::cout << "set up aggregate COO arrays" << std::endl;

  // The above sparse matrix data is in COO format, but the elements of the rows, cols, and vals arrays are ordered by increasing row indices. Thus, the cols array is the same as the equivalent CSR indices array, and the vals array is the same as the equivalent CSR data array.
  // We now just need to construct the indptr array

  int num_rows = num_zero_cone + num_linear_cone;
  VectorXl A_csr_indptr(num_rows + 1);
  A_csr_indptr.setZero();
  for (int nnz_idx = 0; nnz_idx < A_nnz; ++nnz_idx) {
    // For each row, we're incrementing where the NEXT row begins within the indices array, relative to where this row begins.
    // At the end of this loop, for each row, A_csr_indptr(row + 1) will be equal to the nnz in row
    ++A_csr_indptr(A_rows(nnz_idx) + 1); 
  }
  for (int row_idx = 1; row_idx < num_rows; ++row_idx) {
    A_csr_indptr(row_idx + 1) += A_csr_indptr(row_idx);
  }
  /*
  std::cout << "COO arrays" << std::endl;
  std::cout << A_rows.transpose() << std::endl;
  std::cout << A_cols.transpose() << std::endl;
  std::cout << A_vals.transpose() << std::endl;

  std::cout << "CSR indptr" << std::endl;
  std::cout << A_csr_indptr.transpose() << std::endl;
  */

  // std::cout << "set up CSR indptr" << std::endl;

  VectorXd b(num_rows);
  for (int row_idx = 0; row_idx < num_rows; ++row_idx) {
    if (row_idx < num_zero_cone) {
      b(row_idx) = zero_cone_b(row_idx);
    } else if (row_idx < num_zero_cone + num_linear_cone) {
      b(row_idx) = linear_cone_b(row_idx - num_zero_cone);
    } else {
      throw std::runtime_error("Out of bounds while populating b");
    }
  }
  
  /*
  if (thread_idx == 0) {
    MatrixXd A_from_COO = MatrixXd::Zero(num_rows, num_decision_vars);
    for (int nnz_idx = 0; nnz_idx < A_nnz; ++nnz_idx) {
      A_from_COO(A_rows(nnz_idx), A_cols(nnz_idx)) = A_vals(nnz_idx);
    }

    std::cout << "soln_lb = " << soln_lb.transpose() << std::endl;
    std::cout << "soln_ub = " << soln_ub.transpose() << std::endl;

    std::cout << "A = " << std::endl;
    std::cout << A_from_COO << std::endl;
    std::cout << "b = " << std::endl;
    std::cout << b << std::endl;

    MatrixXd A_from_CSR = MatrixXd::Zero(num_rows, num_decision_vars);
    for (int row = 0; row < num_rows; ++row) {
      int col_start_idx = A_csr_indptr(row);
      int col_end_idx = A_csr_indptr(row + 1);
      for (int col_idx = col_start_idx; col_idx < col_end_idx; ++col_idx) {
        A_from_CSR(row, A_cols(col_idx)) = A_vals(col_idx);
      }
    }

    for (int row = 0; row < num_rows; ++row) {
      for (int col = 0; col < num_decision_vars; ++col) {
        if (A_from_COO(row, col) != A_from_CSR(row, col)) {
          throw std::runtime_error("COO to CSR conversion not correct");
        }
      }
    }
    std::cout << "A from CSR = " << std::endl;
    std::cout << A_from_CSR << std::endl;
    std::cout << "b = " << std::endl;
    std::cout << b << std::endl;
  }
  */

  VectorXd socp_soln(num_decision_vars);

  auto socp_sparse_matrix_setup_stop_time = std::chrono::high_resolution_clock::now();
  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(socp_sparse_matrix_setup_stop_time - socp_sparse_matrix_setup_start_time).count();
  profiling_data(0) = ((double)nanos)/1e9;

  VectorXd ret = gurobi_socp_solver_per_thread[thread_idx]->solve_socp(socp_soln, soln_lb, soln_ub, A_csr_indptr, A_cols, A_vals, b, VectorXl::Zero(0), VectorXl::Zero(0), VectorXd::Zero(0), gradient, num_zero_cone, num_linear_cone, soc_edges, l_dim, l_idx, dim_q, vars_per_edge, num_edges_for_socp, num_decision_vars, std::max(time_limit, 0.), false);
  double cost = ret(0);

  profiling_data(1) = ret(1);
  profiling_data(2) = ret(2);

  wp_seq.clear();
  
  // Depot
  Vector3d wp;
  wp.head<2>() = depot_pos;
  wp(2) = 0.;
  wp_seq.push_back(wp);
  wp_seq.push_back(wp);
  // std::cout << wp.transpose() << std::endl;

  for (int edge_idx = 1; edge_idx < num_edges; ++edge_idx) {
    int num_vars_so_far = vars_per_edge*(edge_idx - 1);
    wp.head<2>() = socp_soln.segment<2>(num_vars_so_far + z_idx);
    wp(2) = socp_soln(num_vars_so_far + z_idx + dim_q);
    wp_seq.push_back(wp);

    /*
    if (gcs_node_is_tw(node_seq[seq_idx]) || gcs_node_is_tw(node_seq[seq_idx + 1])) {
      std::cout << "not point-to-point" << std::endl;
    } else {
      std::cout << "point-to-point" << std::endl;
    }
    std::cout << "wp = " << wp.transpose() << std::endl;
    std::cout << "dist = " << socp_soln(num_vars_so_far + l_idx + dim_q) << std::endl;
    */
  }
  // throw std::runtime_error("err");
  return cost;
}

double MinDistMTSeqPlannerBoxGCS::get_successor_generation_time() {
  return successor_generation_time;
}

double MinDistMTSeqPlannerBoxGCS::get_sum_of_slowest_thread_successor_generation_times() {
  return sum_of_slowest_thread_successor_generation_times;
}

double MinDistMTSeqPlannerBoxGCS::get_dominance_operations_time() {
  return dominance_operations_time;
}

double MinDistMTSeqPlannerBoxGCS::get_socp_sparse_matrix_setup_time() {
  return socp_sparse_matrix_setup_time;
}

double MinDistMTSeqPlannerBoxGCS::get_socp_gurobi_setup_time() {
  return socp_gurobi_setup_time;
}

double MinDistMTSeqPlannerBoxGCS::get_socp_solve_time() {
  return socp_solve_time;
}

double MinDistMTSeqPlannerBoxGCS::get_total_solve_time() {
  return total_solve_time;
}

int MinDistMTSeqPlannerBoxGCS::get_num_expansions() {
  return num_expansions;
}

VectorXi MinDistMTSeqPlannerBoxGCS::get_num_f_vals_computed_per_call() {
  return Map<VectorXi>(num_f_vals_computed_per_call.data(), num_f_vals_computed_per_call.size());
}

VectorXi MinDistMTSeqPlannerBoxGCS::get_num_expansions_per_call() {
  return Map<VectorXi>(num_expansions_per_call.data(), num_expansions_per_call.size());
}

bool MinDistMTSeqPlannerBoxGCS::gcs_node_is_tw(int node_idx) {
  return tw_nodes_start_idx <= node_idx && node_idx < tw_nodes_end_idx;
}

int MinDistMTSeqPlannerBoxGCS::gcs_node_idx_to_tw_idx(int node_idx) {
  return node_idx - tw_nodes_start_idx;
}

int MinDistMTSeqPlannerBoxGCS::tw_idx_to_gcs_node_idx(int tw_idx) {
  return tw_nodes_start_idx + tw_idx;
}

int MinDistMTSeqPlannerBoxGCS::box_idx_to_gcs_node_idx(int box_idx) {
  return box_nodes_start_idx + box_idx;
}
int MinDistMTSeqPlannerBoxGCS::gcs_node_idx_to_box_idx(int node_idx) {
  return node_idx - box_nodes_start_idx;
}

bool MinDistMTSeqPlannerBoxGCS::gcs_node_is_box(int node_idx) {
  return box_nodes_start_idx <= node_idx && node_idx < box_nodes_end_idx;
}

int MinDistMTSeqPlannerBoxGCS::get_num_gcs_nodes() {
  return adj_list.size();
}

int MinDistMTSeqPlannerBoxGCS::get_num_gcs_edges() {
  int num_edges = 0;
  for (int node_idx = 0; node_idx < adj_list.size(); ++node_idx) {
    num_edges += adj_list.size();
  }
  return num_edges;
}

void MinDistMTSeqPlannerBoxGCS::get_costs_to_go_for_target_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<VectorXd> &piecewise_affine_costs_to_go, const Ref<const VectorXl> &target_seq, std::vector<VectorXd> &start_times_per_segment, bool populate_start_times) {
  const std::vector<VectorXi> target_to_tw_ptr = tw_segmentation->get_target_to_tw_ptr();
  int num_targets = target_to_tw_ptr.size();

  if (target_seq.size() < 2) {
    throw std::runtime_error("target_seq.size() < 2");
  }

  if (target_seq[0] != num_targets) {
    throw std::runtime_error("target_seq[0] != num_targets");
  }
  for (int seq_idx = 1; seq_idx < target_seq.size(); ++seq_idx) {
    if (target_seq[seq_idx] == num_targets && seq_idx + 1 != target_seq.size()) {
      throw std::runtime_error("target_seq[seq_idx] == num_targets && seq_idx + 1 != target_seq.size()");
    }
  }

  if (!use_affine_h_val) {
    throw std::runtime_error("!use_affine_h_val");
  }

  if (mtvg == nullptr) {
    throw std::runtime_error("mtvg == nullptr");
  }

  std::vector<std::vector<Vector2d>> h_val_affine_fn_per_target;
  if (!tw_segmentation->get_initialized_cost_lb_mat()) {
    throw std::runtime_error("!tw_segmentation->initialized_cost_lb_mat()");
  }
  // Compute heuristic at each segment
  h_vals_per_segment.resize(target_seq.size());
  h_val_affine_fn_per_target.resize(target_seq.size());
  h_val_affine_fn_per_target.back().push_back(Vector2d::Zero());

  const std::vector<std::vector<int>> &tw_to_segment_ptr = tw_segmentation->get_tw_to_segment_ptr();
  const std::vector<std::vector<int>> &target_to_segment_ptr = tw_segmentation->get_target_to_segment_ptr();
  h_vals_per_segment.back() = VectorXd::Zero(target_to_segment_ptr[target_seq(target_seq.size() - 1)].size()); // h-value for final target's segments are zero
  const MatrixXd &segment_cost_lb_mat = tw_segmentation->get_cost_lb_mat();
  const MatrixXd &segment_starts = tw_segmentation->get_segment_starts();
  const MatrixXd &segment_end_times = tw_segmentation->get_segment_end_times();

  if (populate_start_times) {
    start_times_per_segment.resize(target_seq.size());
    start_times_per_segment[0] = VectorXd::Zero(1);
    start_times_per_segment.back() = VectorXd::Zero(1);
    for (int target_seq_idx = 1; target_seq_idx < target_seq.size() - 1; ++target_seq_idx) {
      int num_segments_this_target = target_to_segment_ptr[target_seq[target_seq_idx]].size();
      start_times_per_segment[target_seq_idx].resize(num_segments_this_target + 1);
      for (int local_segment_idx = 0; local_segment_idx < num_segments_this_target; ++local_segment_idx) {
        int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx];
        start_times_per_segment[target_seq_idx](local_segment_idx) = segment_starts(global_segment_idx, 0);
      }
      int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][num_segments_this_target - 1];
      start_times_per_segment[target_seq_idx](num_segments_this_target) = segment_end_times(global_segment_idx);
    }
  }

  for (int target_seq_idx = target_seq.size() - 2; target_seq_idx >= 0; --target_seq_idx) {
    int num_segments_this_target = target_to_segment_ptr[target_seq[target_seq_idx]].size();
    h_vals_per_segment[target_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_this_target);

    int num_tw_this_target = target_seq_idx == 0 ? 1 : target_to_tw_ptr[target_seq[target_seq_idx]].size();
    VectorXi num_regression_points_per_tw = VectorXi::Zero(num_tw_this_target);

    int num_prev_segments_this_target = 0;
    for (int local_tw_idx = 0; local_tw_idx < num_tw_this_target; ++local_tw_idx) {
      int tw_idx = target_seq_idx == 0 ? num_tw : target_to_tw_ptr[target_seq[target_seq_idx]][local_tw_idx];
      int num_segments_this_tw = tw_to_segment_ptr[tw_idx].size();
      for (int local_segment_idx = num_prev_segments_this_target; local_segment_idx < num_prev_segments_this_target + num_segments_this_tw; ++local_segment_idx) {
        int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx];
        for (int next_local_segment_idx = 0; next_local_segment_idx < target_to_segment_ptr[target_seq[target_seq_idx + 1]].size(); ++next_local_segment_idx) {
          int next_global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx + 1]][next_local_segment_idx];
          double cand_h_val = segment_cost_lb_mat(global_segment_idx, next_global_segment_idx) + h_vals_per_segment[target_seq_idx + 1](next_local_segment_idx);
          if (cand_h_val < h_vals_per_segment[target_seq_idx](local_segment_idx)) {
            h_vals_per_segment[target_seq_idx](local_segment_idx) = cand_h_val;
          }
        }
        if (std::isfinite(h_vals_per_segment[target_seq_idx](local_segment_idx))) {
          ++num_regression_points_per_tw(local_tw_idx);
        }
      }
      num_prev_segments_this_target += num_segments_this_tw;
    }

    if (target_seq_idx == 0) {
      h_val_affine_fn_per_target[target_seq_idx].push_back(Vector2d(0., h_vals_per_segment[target_seq_idx].minCoeff()));
      break;
    }

    num_prev_segments_this_target = 0;
    for (int local_tw_idx = 0; local_tw_idx < target_to_tw_ptr[target_seq[target_seq_idx]].size(); ++local_tw_idx) {
      int tw_idx = target_to_tw_ptr[target_seq[target_seq_idx]][local_tw_idx];
      int num_segments_this_tw = tw_to_segment_ptr[tw_idx].size();
      if (num_regression_points_per_tw(local_tw_idx) == 0) {
        h_val_affine_fn_per_target[target_seq_idx].push_back(std::numeric_limits<double>::infinity()*Vector2d::Ones());
        num_prev_segments_this_target += num_segments_this_tw;
        continue;
      }
      MatrixXd LHS(num_regression_points_per_tw(local_tw_idx), 2);
      VectorXd RHS(num_regression_points_per_tw(local_tw_idx));
      int regression_point_idx = 0;
      for (int local_segment_idx = num_prev_segments_this_target; local_segment_idx < num_prev_segments_this_target + num_segments_this_tw; ++local_segment_idx) {
        if (std::isinf(h_vals_per_segment[target_seq_idx](local_segment_idx))) {
          continue;
        }
        int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx];
        LHS(regression_point_idx, 0) = tw_segmentation->get_segment_starts()(global_segment_idx, 0);
        LHS(regression_point_idx, 1) = 1.;
        RHS(regression_point_idx) = h_vals_per_segment[target_seq_idx](local_segment_idx);
        ++regression_point_idx;
      }
      if (num_regression_points_per_tw(local_tw_idx) == 1) {
        VectorXd coeffs = LHS.colPivHouseholderQr().solve(RHS);
        // Max overestimation of heuristic at segment start times
        double max_resid = (LHS*coeffs - RHS).maxCoeff();
        // Max overestimation of heuristic at segment end times

        // If we ensure we don't overestimate at start or end, then we won't overestimate in the middle
        regression_point_idx = 0;
        for (int local_segment_idx = num_prev_segments_this_target; local_segment_idx < num_prev_segments_this_target + num_segments_this_tw; ++local_segment_idx) {
          if (std::isinf(h_vals_per_segment[target_seq_idx](local_segment_idx))) {
            continue;
          }
          int global_segment_idx = target_to_segment_ptr[target_seq[target_seq_idx]][local_segment_idx];
          LHS(regression_point_idx, 0) = tw_segmentation->get_segment_end_times()(global_segment_idx);
          ++regression_point_idx;
        }
        max_resid = std::max(max_resid, (LHS*coeffs - RHS).maxCoeff());
        coeffs(1) -= max_resid;
        h_val_affine_fn_per_target[target_seq_idx].push_back(coeffs.head<2>());
      } else {
        h_val_affine_fn_per_target[target_seq_idx].push_back(Vector2d(0., RHS(0)));
      }
      num_prev_segments_this_target += num_segments_this_tw;
    }
  }
  piecewise_affine_costs_to_go.resize(target_seq.size());
  for (int target_seq_idx = 0; target_seq_idx < target_seq.size(); ++target_seq_idx) {
    piecewise_affine_costs_to_go[target_seq_idx].resize(2*h_val_affine_fn_per_target[target_seq_idx].size());
    for (int local_tw_idx = 0; local_tw_idx < h_val_affine_fn_per_target[target_seq_idx].size(); ++local_tw_idx) {
      piecewise_affine_costs_to_go[target_seq_idx].segment<2>(local_tw_idx*2) = h_val_affine_fn_per_target[target_seq_idx][local_tw_idx];
    }
  }
}

void MinDistMTSeqPlannerBoxGCS::get_costs_to_go_for_tw_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<MatrixXd> &h_val_affine_fns_per_tw, const Ref<const VectorXl> &tw_seq, std::vector<VectorXd> &start_times_per_segment, std::vector<MatrixXd> &chull_points, bool populate_start_times, bool populate_chull_points) {
  std::vector<std::vector<Vector2d>> h_val_affine_fns_per_tw_tmp;
  get_costs_to_go_for_tw_seq(h_vals_per_segment, h_val_affine_fns_per_tw_tmp, tw_seq, start_times_per_segment, chull_points, populate_start_times, populate_chull_points);
  h_val_affine_fns_per_tw.resize(h_val_affine_fns_per_tw_tmp.size());
  for (int seq_idx = 0; seq_idx < h_val_affine_fns_per_tw.size(); ++seq_idx) {
    h_val_affine_fns_per_tw[seq_idx].resize(h_val_affine_fns_per_tw_tmp[seq_idx].size(), 2);
    for (int fn_idx = 0; fn_idx < h_val_affine_fns_per_tw_tmp[seq_idx].size(); ++fn_idx) {
      h_val_affine_fns_per_tw[seq_idx].row(fn_idx) = h_val_affine_fns_per_tw_tmp[seq_idx][fn_idx].transpose();
    }
  }
}

void MinDistMTSeqPlannerBoxGCS::get_costs_to_go_for_tw_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<std::vector<Vector2d>> &h_val_affine_fns_per_tw, const Ref<const VectorXl> &tw_seq, std::vector<VectorXd> &start_times_per_segment, bool populate_start_times) {
  std::vector<MatrixXd> chull_points;
  get_costs_to_go_for_tw_seq(h_vals_per_segment, h_val_affine_fns_per_tw, tw_seq, start_times_per_segment, chull_points, populate_start_times, false);
}

void MinDistMTSeqPlannerBoxGCS::get_costs_to_go_for_tw_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<std::vector<Vector2d>> &h_val_affine_fns_per_tw, const Ref<const VectorXl> &tw_seq, std::vector<VectorXd> &start_times_per_segment, std::vector<MatrixXd> &chull_points, bool populate_start_times, bool populate_chull_points) {
  const std::vector<VectorXi> target_to_tw_ptr = tw_segmentation->get_target_to_tw_ptr();
  int num_tw = tws.rows();

  if (tw_seq.size() < 2) {
    throw std::runtime_error("tw_seq.size() < 2");
  }

  if (tw_seq[0] != num_tw) {
    throw std::runtime_error("tw_seq[0] != num_tw");
  }
  for (int seq_idx = 1; seq_idx < tw_seq.size(); ++seq_idx) {
    if (tw_seq[seq_idx] == num_tw && seq_idx + 1 != tw_seq.size()) {
      throw std::runtime_error("tw_seq[seq_idx] == num_tw && seq_idx + 1 != tw_seq.size()");
    }
  }

  if (!use_affine_h_val) {
    throw std::runtime_error("!use_affine_h_val");
  }

  if (mtvg == nullptr) {
    throw std::runtime_error("mtvg == nullptr");
  }

  if (!tw_segmentation->get_initialized_cost_lb_mat()) {
    throw std::runtime_error("!tw_segmentation->initialized_cost_lb_mat()");
  }

  VectorXd efat_chain = VectorXd::Zero(tw_seq.size());
  for (int tw_seq_idx = 1; tw_seq_idx < tw_seq.size(); ++tw_seq_idx) {
    std::vector<double> time_seq;
    std::vector<Vector2d> pos_seq;
    efat_chain(tw_seq_idx) = mtvg->find_efat(time_seq, pos_seq, efat_chain(tw_seq_idx - 1), tw_seq[tw_seq_idx - 1], tw_seq[tw_seq_idx], true, false);
  }
  if (std::isinf(efat_chain(tw_seq.size() - 1))) {
    throw std::runtime_error("std::isinf(efat_chain(tw_seq.size() - 1))");
  }

  // Compute heuristic at each segment
  h_vals_per_segment.resize(tw_seq.size());
  h_val_affine_fns_per_tw.resize(tw_seq.size());
  h_val_affine_fns_per_tw.back().push_back(Vector2d::Zero());
  const std::vector<std::vector<int>> &tw_to_segment_ptr = tw_segmentation->get_tw_to_segment_ptr();
  h_vals_per_segment.back() = VectorXd::Zero(tw_to_segment_ptr[tw_seq(tw_seq.size() - 1)].size()); // h-value for final tw's segments are zero
  const MatrixXd &segment_cost_lb_mat = tw_segmentation->get_cost_lb_mat();
  const MatrixXd &segment_starts = tw_segmentation->get_segment_starts();
  const MatrixXd &segment_end_times = tw_segmentation->get_segment_end_times();

  if (populate_start_times) {
    start_times_per_segment.resize(tw_seq.size());
    start_times_per_segment[0] = VectorXd::Zero(1);
    start_times_per_segment.back() = VectorXd::Zero(1);
    for (int tw_seq_idx = tw_seq.size() - 2; tw_seq_idx >= 0; --tw_seq_idx) {
      int num_segments_this_tw = tw_to_segment_ptr[tw_seq[tw_seq_idx]].size();
      start_times_per_segment[tw_seq_idx].resize(num_segments_this_tw + 1);
      for (int local_segment_idx = 0; local_segment_idx < num_segments_this_tw; ++local_segment_idx) {
        int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
        start_times_per_segment[tw_seq_idx](local_segment_idx) = segment_starts(global_segment_idx, 0);
      }
      int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][num_segments_this_tw - 1];
      start_times_per_segment[tw_seq_idx](num_segments_this_tw) = segment_end_times(global_segment_idx);
    }
  }

  if (populate_chull_points) {
    chull_points.resize(tw_seq.size());
    chull_points.back() = MatrixXd::Zero(2, 2);
  }
   
  for (int tw_seq_idx = tw_seq.size() - 2; tw_seq_idx >= 0; --tw_seq_idx) {
    int num_segments_this_tw = tw_to_segment_ptr[tw_seq[tw_seq_idx]].size();
    h_vals_per_segment[tw_seq_idx] = std::numeric_limits<double>::infinity()*VectorXd::Ones(num_segments_this_tw);
    int num_finite_points = 0.;
    for (int local_segment_idx = 0; local_segment_idx < num_segments_this_tw; ++local_segment_idx) {
      int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
      if (segment_end_times(global_segment_idx) < efat_chain(tw_seq_idx)) {
        continue;
      }
      for (int next_local_segment_idx = 0; next_local_segment_idx < tw_to_segment_ptr[tw_seq[tw_seq_idx + 1]].size(); ++next_local_segment_idx) {
        int next_global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx + 1]][next_local_segment_idx];
        double cand_h_val = segment_cost_lb_mat(global_segment_idx, next_global_segment_idx) + h_vals_per_segment[tw_seq_idx + 1](next_local_segment_idx);
        if (cand_h_val < h_vals_per_segment[tw_seq_idx](local_segment_idx)) {
          h_vals_per_segment[tw_seq_idx](local_segment_idx) = cand_h_val;
        }
      }
      if (std::isfinite(h_vals_per_segment[tw_seq_idx](local_segment_idx))) {
        ++num_finite_points;
      }
    }

    if (num_finite_points == 0) {
      throw std::runtime_error("num_finite_points == 0");
    }

    if (num_finite_points == 1) {
      for (int local_segment_idx = 0; local_segment_idx < num_segments_this_tw; ++local_segment_idx) {
        if (std::isinf(h_vals_per_segment[tw_seq_idx](local_segment_idx))) {
          continue;
        }
        h_val_affine_fns_per_tw[tw_seq_idx].push_back(Vector2d(0., h_vals_per_segment[tw_seq_idx](local_segment_idx)));

        if (populate_chull_points) {
          chull_points[tw_seq_idx] = MatrixXd(2, 2);
          int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
          chull_points[tw_seq_idx](0, 0) = tw_segmentation->get_segment_starts()(global_segment_idx, 0);
          chull_points[tw_seq_idx](1, 0) = tw_segmentation->get_segment_end_times()(global_segment_idx);
          chull_points[tw_seq_idx](0, 1) = h_vals_per_segment[tw_seq_idx](local_segment_idx);
          chull_points[tw_seq_idx](1, 1) = h_vals_per_segment[tw_seq_idx](local_segment_idx);
        }
        break;
      }   
    } else {
      std::vector<Point> points(2*num_finite_points);
      int finite_point_idx = 0;
      for (int local_segment_idx = 0; local_segment_idx < num_segments_this_tw; ++local_segment_idx) {
        if (std::isinf(h_vals_per_segment[tw_seq_idx](local_segment_idx))) {
          continue;
        }
        int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
        points[2*finite_point_idx] = Point(tw_segmentation->get_segment_starts()(global_segment_idx, 0), h_vals_per_segment[tw_seq_idx](local_segment_idx));
        points[2*finite_point_idx + 1] = Point(tw_segmentation->get_segment_end_times()(global_segment_idx), h_vals_per_segment[tw_seq_idx](local_segment_idx));
        ++finite_point_idx;
      }

      std::vector<Point> convex_hull_points_cgal;
      lower_hull_points_2(points.begin(), points.end(), std::back_inserter(convex_hull_points_cgal));
      convex_hull_points_cgal.push_back(points.back()); // CGAL doesn't include rightmost point
      std::vector<Vector2d> convex_hull_points(convex_hull_points_cgal.size());
      for (int chull_point_idx = 0; chull_point_idx < convex_hull_points_cgal.size(); ++chull_point_idx) {
        convex_hull_points[chull_point_idx][0] = CGAL::to_double(convex_hull_points_cgal[chull_point_idx].x());
        convex_hull_points[chull_point_idx][1] = CGAL::to_double(convex_hull_points_cgal[chull_point_idx].y());
      }
      if (convex_hull_points[convex_hull_points.size() - 1][0] == convex_hull_points[convex_hull_points_cgal.size() - 2][0]) {
        throw std::runtime_error("convex_hull_points[convex_hull_points.size() - 1][0] == convex_hull_points[convex_hull_points_cgal.size() - 2][0]");
      }
      for (int chull_point_idx = 0; chull_point_idx + 1 < convex_hull_points.size(); ++chull_point_idx) {
        double slope = (convex_hull_points[chull_point_idx + 1][1] - convex_hull_points[chull_point_idx][1])/(convex_hull_points[chull_point_idx + 1][0] - convex_hull_points[chull_point_idx][0]);
        double intercept = convex_hull_points[chull_point_idx][1] - slope*convex_hull_points[chull_point_idx][0];
        h_val_affine_fns_per_tw[tw_seq_idx].emplace_back(slope, intercept);
      }

      if (populate_chull_points) {
        chull_points[tw_seq_idx] = MatrixXd(convex_hull_points.size(), 2);
        for (int chull_point_idx = 0; chull_point_idx < convex_hull_points.size(); ++chull_point_idx) {
          chull_points[tw_seq_idx].row(chull_point_idx) = convex_hull_points[chull_point_idx].transpose();
        }
      }

      /*
      MatrixXd LHS(num_finite_points, 2);
      VectorXd RHS(num_finite_points);
      int finite_point_idx = 0;
      for (int local_segment_idx = 0; local_segment_idx < num_segments_this_tw; ++local_segment_idx) {
        if (std::isinf(h_vals_per_segment[tw_seq_idx](local_segment_idx))) {
          continue;
        }
        int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
        LHS(finite_point_idx, 0) = tw_segmentation->get_segment_starts()(global_segment_idx, 0);
        LHS(finite_point_idx, 1) = 1.;
        RHS(finite_point_idx) = h_vals_per_segment[tw_seq_idx](local_segment_idx);
        ++finite_point_idx;
      }

      VectorXd coeffs = LHS.colPivHouseholderQr().solve(RHS);
      // Max overestimation of heuristic at segment start times
      double max_resid = (LHS*coeffs - RHS).maxCoeff();
      // Max overestimation of heuristic at segment end times

      // If we ensure we don't overestimate at start or end, then we won't overestimate in the middle
      finite_point_idx = 0;
      for (int local_segment_idx = 0; local_segment_idx < num_segments_this_tw; ++local_segment_idx) {
        if (std::isinf(h_vals_per_segment[tw_seq_idx](local_segment_idx))) {
          continue;
        }
        int global_segment_idx = tw_to_segment_ptr[tw_seq[tw_seq_idx]][local_segment_idx];
        LHS(finite_point_idx, 0) = tw_segmentation->get_segment_end_times()(global_segment_idx);
        ++finite_point_idx;
      }
      max_resid = std::max(max_resid, (LHS*coeffs - RHS).maxCoeff());
      coeffs(1) -= max_resid;
      h_val_affine_fns_per_tw[tw_seq_idx].push_back(coeffs.head<2>());
      */
    }
  }
}

double MinDistMTSeqPlannerBoxGCS::get_lb_ub_search_time() {
  return lb_ub_search_time;
}

double MinDistMTSeqPlannerBoxGCS::get_subopt_factor() {
  return subopt_factor;
}

std::shared_ptr<TargetWindowSegmentation> MinDistMTSeqPlannerBoxGCS::get_refined_tw_segmentation() {
  return refined_tw_segmentation;
}

bool MinDistMTSeqPlannerBoxGCS::get_refine_bounds() {
  return refine_bounds;
}

double MinDistMTSeqPlannerBoxGCS::get_heuristic_fitting_time() {
  return heuristic_fitting_time;
}

void MinDistMTSeqPlannerBoxGCS::set_lbg_dist_mat(const Ref<const MatrixXd> &lbg_dists_from_nodes_to_tws) {
  this->lbg_dists_from_nodes_to_tws = lbg_dists_from_nodes_to_tws;
}

RowMatrixXb MinDistMTSeqPlannerBoxGCS::get_adj_mat() {
  int num_nodes = adj_list.size();
  RowMatrixXb ret = RowMatrixXb::Zero(num_nodes, num_nodes);
  for (int node_idx1 = 0; node_idx1 < num_nodes; ++node_idx1) {
    for (int node_idx2 : adj_list[node_idx1]) {
      ret(node_idx1, node_idx2) = true;
    }
  }
  return ret;
}

VectorXl MinDistMTSeqPlannerBoxGCS::get_tw_gcs_node_indices() {
  VectorXl ret(num_tw);
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    ret(tw_idx) = tw_idx_to_gcs_node_idx(tw_idx);
  }
  return ret;
}

int MinDistMTSeqPlannerBoxGCS::get_depot_gcs_node_idx() {
  return depot_node_idx;
}

VectorXl MinDistMTSeqPlannerBoxGCS::get_box_gcs_node_indices() {
  VectorXl ret(boxes.size());
  for (int box_idx = 0; box_idx < boxes.size(); ++box_idx) {
    ret(box_idx) = box_idx_to_gcs_node_idx(box_idx);
  }
  return ret;
}

void MinDistMTSeqPlannerBoxGCS::set_triplet_costs(const py::array_t<double> &triplet_costs) {
  auto ptr = triplet_costs.unchecked<3>();
  this->triplet_costs.resize(ptr.shape(0));
  for (int node_idx1 = 0; node_idx1 < ptr.shape(0); ++node_idx1) {
    this->triplet_costs[node_idx1].resize(ptr.shape(1));
    for (int node_idx2 = 0; node_idx2 < ptr.shape(1); ++node_idx2) {
      this->triplet_costs[node_idx1][node_idx2].resize(ptr.shape(2));
      for (int node_idx3 = 0; node_idx3 < ptr.shape(2); ++node_idx3) {
        this->triplet_costs[node_idx1][node_idx2][node_idx3] = ptr(node_idx1, node_idx2, node_idx3);
      }
    }
  }
}
