#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <Eigen/Dense>
#include <memory>

#include "mt_vrp_o/gurobi_socp_solver.h"
#include "mt_vrp_o/convex_set.h"

#include "mt_vrp_o/target_window_segmentation.h"
#include "mt_vrp_o/mtvg.h"

using namespace Eigen;
namespace py = pybind11;

typedef Matrix<double, 1, 1> Vector1d;
typedef Matrix<long, 2, 1> Vector2l;
typedef Matrix<long, 3, 1> Vector3l;
typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<bool, Dynamic, Dynamic, RowMajor> RowMatrixXb;

class MinDistMTSeqPlannerBoxGCS {
  public:
    MinDistMTSeqPlannerBoxGCS(int num_threads,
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
                              bool refine_bounds);

    MinDistMTSeqPlannerBoxGCS(int num_threads,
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
                              bool refine_bounds);

    double get_tour_cost_lb_backward(const Ref<const VectorXl> &tw_seq);
    double get_tour_cost_lb(const Ref<const VectorXl> &tw_seq);
    double get_tour_cost_lb(std::vector<int> &segment_seq, const Ref<const VectorXl> &tw_seq, bool populate_segment_seq);
    double get_tour_cost_ub(const Ref<const VectorXl> &tw_seq);
    double get_tour_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &tw_seq, bool populate_wp_seq);
    double get_tour_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &tw_seq, bool populate_wp_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation);

    double get_target_seq_cost_lb(const Ref<const VectorXl> &target_seq);
    double get_target_seq_cost_lb(std::vector<int> &segment_seq, const Ref<const VectorXl> &target_seq, bool populate_segment_seq);
    double get_target_seq_cost_lb(std::vector<int> &segment_seq, const Ref<const VectorXl> &target_seq, bool populate_segment_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation);
    double get_target_seq_cost_lb_with_additional_time_windows(const Ref<const VectorXl> &target_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, const Ref<const MatrixXd> &additional_time_windows);
    double get_target_seq_cost_ub(const Ref<const VectorXl> &target_seq);
    double get_target_seq_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &target_seq, bool populate_wp_seq);
    double get_target_seq_cost_ub(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &target_seq, bool populate_wp_seq, std::shared_ptr<TargetWindowSegmentation> tw_segmentation);

    // Stores distances from GCS nodes to target-windows
    void set_lbg_dist_mat(const Ref<const MatrixXd> &lbg_dists_from_nodes_to_tws);

    int get_num_gcs_nodes();
    int get_num_gcs_edges();

    void get_costs_to_go_for_target_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<VectorXd> &piecewise_affine_costs_to_go, const Ref<const VectorXl> &target_seq, std::vector<VectorXd> &start_times_per_segment, bool populate_start_times);

    void get_costs_to_go_for_tw_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<MatrixXd> &h_val_affine_fn_per_tw, const Ref<const VectorXl> &tw_seq, std::vector<VectorXd> &start_times_per_segment, std::vector<MatrixXd> &chull_points, bool populate_start_times, bool populate_chull_points);

    void get_costs_to_go_for_tw_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<std::vector<Vector2d>> &h_val_affine_fn_per_tw, const Ref<const VectorXl> &tw_seq, std::vector<VectorXd> &start_times_per_segment, bool populate_start_times);

    void get_costs_to_go_for_tw_seq(std::vector<VectorXd> &h_vals_per_segment, std::vector<std::vector<Vector2d>> &h_val_affine_fns_per_tw, const Ref<const VectorXl> &tw_seq, std::vector<VectorXd> &start_times_per_segment, std::vector<MatrixXd> &chull_points, bool populate_start_times, bool populate_chull_points);

    Vector2d solve_target_seq(std::vector<VectorXd> &best_wp_seq, const Ref<const VectorXl> &target_seq, double time_limit, double cost_ub, Ref<Matrix<bool, 1, 1>> found_bounded_subopt_soln_or_proved_infeasible);
    Vector2d solve(std::vector<VectorXd> &best_wp_seq, const Ref<const VectorXl> &tw_seq, double time_limit, double cost_ub, Ref<Matrix<bool, 1, 1>> found_bounded_subopt_soln_or_proved_infeasible);

    Vector2d solve_via_path_unfolding(std::vector<VectorXd> &best_wp_seq, const Ref<const VectorXl> &tw_seq, double time_limit, double cost_ub, Ref<Matrix<bool, 1, 1>> found_bounded_subopt_soln_or_proved_infeasible);

    double compute_trajectory(std::vector<VectorXd> &wp_seq, const std::vector<long> &node_seq, double time_limit, Ref<VectorXd> profiling_data, int thread_idx, int num_nodes_for_heuristic, bool min_time);
    double compute_trajectory(std::vector<VectorXd> &wp_seq, const std::vector<long> &node_seq, double time_limit, Ref<VectorXd> profiling_data, int thread_idx, int num_nodes_for_heuristic, bool min_time, double max_final_time);
    double compute_trajectory(std::vector<VectorXd> &wp_seq, const std::vector<long> &node_seq, double time_limit, Ref<VectorXd> profiling_data, int thread_idx, int num_nodes_for_heuristic, bool min_time, const std::vector<Vector2d> &h_val_affine_fns, const std::vector<Vector2d> &ub_affine_fn_per_tw, double max_final_time);

    // Runtime profiling
    double get_successor_generation_time();
    double get_sum_of_slowest_thread_successor_generation_times();
    double get_dominance_operations_time();
    double get_socp_sparse_matrix_setup_time();
    double get_socp_gurobi_setup_time();
    double get_socp_solve_time();
    double get_total_solve_time();
    double get_lb_ub_search_time();

    std::shared_ptr<TargetWindowSegmentation> get_refined_tw_segmentation();

    // Other profiling
    int get_num_expansions();

    VectorXi get_num_f_vals_computed_per_call();
    VectorXi get_num_expansions_per_call();

    double get_subopt_factor();

    bool get_refine_bounds();

    double get_heuristic_fitting_time();

    RowMatrixXb get_adj_mat();
    VectorXl get_tw_gcs_node_indices();
    int get_depot_gcs_node_idx();
    VectorXl get_box_gcs_node_indices();

    void set_triplet_costs(const py::array_t<double> &triplet_costs);

  private:
    bool gcs_node_is_tw(int node_idx);
    int gcs_node_idx_to_tw_idx(int node_idx);
    int tw_idx_to_gcs_node_idx(int tw_idx);
    int box_idx_to_gcs_node_idx(int box_idx);
    int gcs_node_idx_to_box_idx(int node_idx);
    bool gcs_node_is_box(int node_idx);

    int num_threads;

    double vmax;
    Vector2d depot_pos;
    MatrixXd tws;
    MatrixXd tw_p0;
    MatrixXd tw_vels;
    VectorXl tw_to_target_ptr;
    int num_tw;
    std::shared_ptr<MTVG> mtvg;
    bool use_dominance;
    bool use_affine_h_val;
    bool use_lbg;
    bool use_path_unfolding;
    bool use_affine_ub;
    double subopt_factor;

    std::vector<MatrixXd> boxes;

    int depot_node_idx;
    int box_nodes_start_idx;
    int box_nodes_end_idx;
    int tw_nodes_start_idx;
    int tw_nodes_end_idx;
    std::vector<std::vector<int>> adj_list;

    // One element for each element of adj_list
    std::vector<std::vector<ConvexSet>> intersections_per_edge;

    int dim_q;

    std::vector<std::shared_ptr<GurobiSOCPSolver>> gurobi_socp_solver_per_thread;

    double max_depot_return_time;
    VectorXd tw_speeds;

    std::shared_ptr<TargetWindowSegmentation> tw_segmentation;
    std::shared_ptr<TargetWindowSegmentation> refined_tw_segmentation;
    bool refine_bounds;

    // For SOCP

    int num_initial_displacement_cons_rows;
    int initial_displacement_cons_nnz;

    int num_displacement_cons_rows;
    int displacement_cons_nnz;

    int interception_nnz_per_row;
    int interception_nnz;
    int num_interception_rows;

    VectorXl interception_rows;
    VectorXl interception_cols;
    VectorXd interception_vals;
    VectorXd interception_b;

    VectorXl initial_zero_cone_rows;
    VectorXl initial_zero_cone_cols;
    VectorXd initial_zero_cone_vals;
    VectorXd initial_zero_cone_b;
    int num_initial_zero_cone;
    int initial_zero_cone_nnz;

    VectorXl zero_cone_rows_per_edge;
    VectorXl zero_cone_cols_per_edge;
    VectorXd zero_cone_vals_per_edge;
    VectorXd zero_cone_b_per_edge;
    int num_zero_cone_per_edge;
    int zero_cone_nnz_per_edge;

    VectorXl initial_linear_cone_rows;
    VectorXl initial_linear_cone_cols;
    VectorXd initial_linear_cone_vals;
    VectorXd initial_linear_cone_b;
    int num_initial_linear_cone;
    int initial_linear_cone_nnz;

    VectorXl linear_cone_rows_per_edge;
    VectorXl linear_cone_cols_per_edge;
    VectorXd linear_cone_vals_per_edge;
    VectorXd linear_cone_b_per_edge;
    int num_linear_cone_per_edge;
    int linear_cone_nnz_per_edge;

    int z_dim;
    int l_dim;
    int z_idx;
    int l_idx;
    int vars_per_edge;

    // Profiling data

    // Runtime profiling
    double successor_generation_time;
    double sum_of_slowest_thread_successor_generation_times;
    double dominance_operations_time;
    double socp_sparse_matrix_setup_time;
    double socp_gurobi_setup_time;
    double socp_solve_time;
    double total_solve_time;
    double lb_ub_search_time; // For the refine_bounds option. We aren't including the time spent refining because we can get the time spent refining from refined_tw_segmentation

    // Other profiling
    int num_expansions;

    std::vector<int> num_f_vals_computed_per_call;
    std::vector<int> num_expansions_per_call;

    double heuristic_fitting_time;

    MatrixXd lbg_dists_from_nodes_to_tws;

    std::vector<std::vector<std::vector<double>>> triplet_costs;
};
