#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <Eigen/Dense>
#include <memory>

#include "mt_vrp_o/polyanya_wrapper.h"
#include "mt_vrp_o/gurobi_socp_solver.h"
#include "mt_vrp_o/mtvg.h"

using namespace Eigen;
namespace py = pybind11;

typedef Matrix<double, 1, 1> Vector1d;
typedef Matrix<long, 2, 1> Vector2l;
typedef Matrix<long, 3, 1> Vector3l;
typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<bool, Dynamic, Dynamic, RowMajor> RowMatrixXb;

class MinDistMTSeqPlanner {
  public:
    MinDistMTSeqPlanner(int num_threads,
                        double vmax,
                        int depot_vertex_idx,
                        const Ref<const MatrixXd> &tws,
                        const Ref<const MatrixXd> &tw_p0,
                        const Ref<const MatrixXd> &tw_vels,
                        const Ref<const VectorXl> &tw_to_target_ptr,
                        const Ref<const MatrixXd> &vertex_locs,
                        const std::vector<py::array_t<long>> &visible_vertices_per_tw,
                        const std::vector<py::array_t<double>> &visible_intervals_per_tw,
                        const Ref<const RowMatrixXb> &occupancy,
                        const Ref<const Vector2d> &map_lb,
                        double cell_size_x, double cell_size_y,
                        const std::string &polyanya_path,
                        const std::string &map_save_path,
                        bool use_dominance,
                        std::shared_ptr<MTVG> mtvg);

    double solve(std::vector<VectorXd> &best_wp_seq, const Ref<const VectorXl> &tw_seq, double time_limit, double cost_ub, Ref<Matrix<bool, 1, 1>> found_optimum);

    double compute_trajectory(std::vector<VectorXd> &wp_seq, const std::vector<long> &node_seq, const std::vector<Vector2d> &interval_seq, double time_limit, Ref<VectorXd> profiling_data, int thread_idx);

    // Runtime profiling
    double get_successor_generation_time();
    double get_sum_of_slowest_thread_successor_generation_times();
    double get_dominance_operations_time();
    double get_point_to_point_shortest_path_time();
    double get_socp_sparse_matrix_setup_time();
    double get_socp_gurobi_setup_time();
    double get_socp_solve_time();

    // Other profiling
    int get_num_expansions();

  private:
    bool gcs_node_is_tw(int node_idx);
    int gcs_node_idx_to_tw_idx(int node_idx);
    int tw_idx_to_gcs_node_idx(int tw_idx);

    int num_threads;

    double vmax;
    int depot_vertex_idx;
    MatrixXd tws;
    MatrixXd tw_p0;
    MatrixXd tw_vels;
    VectorXl tw_to_target_ptr;
    int num_tw;

    RowMatrixXb occupancy;
    Vector2d map_lb;
    Array<double, 2, 1> cell_size_arr;
    bool use_dominance;
    std::shared_ptr<MTVG> mtvg;

    int dim_q;
    std::vector<std::shared_ptr<PolyanyaWrapper>> polyanya_wrapper_per_thread;

    std::vector<std::shared_ptr<GurobiSOCPSolver>> gurobi_socp_solver_per_thread;

    std::vector<Vector2d> vertex_locs;

    MatrixXd vertex_to_vertex_dists;

    std::vector<std::vector<long>> visible_vertices_per_tw;
    std::vector<std::vector<Vector2d>> visible_intervals_per_tw;

    std::vector<std::vector<int>> visible_tw_per_vertex;
    std::vector<std::vector<Vector2d>> visible_intervals_per_vertex;

    VectorXd tw_speeds;

    // For SOCP

    int num_initial_displacement_cons_rows;
    int initial_displacement_cons_nnz;

    int num_displacement_cons_rows;
    int displacement_cons_nnz;

    int interception_nnz_per_row;
    int num_interception_rows;

    VectorXl initial_zero_cone_rows;
    VectorXl initial_zero_cone_cols;
    VectorXd initial_zero_cone_vals;
    VectorXd initial_zero_cone_b;
    int num_initial_zero_cone;
    int initial_zero_cone_nnz;

    VectorXl zero_cone_rows_per_step;
    VectorXl zero_cone_cols_per_step;
    VectorXd zero_cone_vals_per_step;
    VectorXd zero_cone_b_per_step;
    int num_zero_cone_per_step;
    int zero_cone_nnz_per_step;

    VectorXl initial_linear_cone_rows;
    VectorXl initial_linear_cone_cols;
    VectorXd initial_linear_cone_vals;
    VectorXd initial_linear_cone_b;
    int num_initial_linear_cone;
    int initial_linear_cone_nnz;

    VectorXl linear_cone_rows_per_step;
    VectorXl linear_cone_cols_per_step;
    VectorXd linear_cone_vals_per_step;
    VectorXd linear_cone_b_per_step;
    int num_linear_cone_per_step;
    int linear_cone_nnz_per_step;

    int z_dim;
    int l_dim;
    int z_idx;
    int l_idx;
    int vars_per_step;

    // Profiling data

    // Runtime profiling
    double successor_generation_time;
    double sum_of_slowest_thread_successor_generation_times;
    double dominance_operations_time;
    double point_to_point_shortest_path_time;
    double socp_sparse_matrix_setup_time;
    double socp_gurobi_setup_time;
    double socp_solve_time;

    // Other profiling
    int num_expansions;
};
