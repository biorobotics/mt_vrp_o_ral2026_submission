#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <Eigen/Dense>
#include "mt_vrp_o/polyanya_wrapper.h"
#include "mt_vrp_o/visibility_wrapper.h"

using namespace Eigen;

namespace py = pybind11;

typedef Matrix<double, Dynamic, Dynamic, RowMajor> RowMatrixXd;
typedef Matrix<long, Dynamic, 1> VectorXl;

class double_pair_hash {
  public:
    std::size_t operator()(const std::pair<double, double> &pair) const {
        return std::hash<double>()(pair.first) ^ std::hash<double>()(pair.second);
    }
};

class TargetWindowSegmentation {
  public:
    TargetWindowSegmentation(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, const Ref<const Vector2d> &p0, double t0, int num_segments_per_target, const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &occupancy, const std::string &polyanya_path, const std::string &map_save_path, int num_threads, const Ref<const Vector2d> &map_lb, double cell_size_x, double cell_size_y, double vmax, bool use_vgraph_for_lb, bool use_vgraph_for_ub);

    TargetWindowSegmentation(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, const Ref<const Vector2d> &p0, double t0, int num_segments_per_target, const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &occupancy, const std::string &polyanya_path, const std::string &map_save_path, int num_threads, const Ref<const Vector2d> &map_lb, double cell_size_x, double cell_size_y, double vmax, bool use_vgraph_for_lb, bool use_vgraph_for_ub, bool do_make_segments);

    const MatrixXd &get_segment_starts();
    const VectorXd &get_segment_end_times();
    int get_depot_segment_idx();
    const VectorXi &get_segment_to_tw_ptr();

    // Includes tw endpoint vpolys (dummy segment starts)
    std::vector<MatrixXd> vpolys_per_segment_start;
    std::vector<int> segment_idx_to_vgraph_node_idx_ptr;
    std::vector<bool> segment_start_is_in_obstacle;
    std::vector<std::vector<std::pair<int, double>>> vgraph_adj_list_for_ub;

    const std::vector<VectorXi> &get_target_to_tw_ptr();

    const std::vector<std::vector<int>> &get_tw_to_segment_ptr();
    const std::vector<std::vector<int>> &get_target_to_segment_ptr();
    const std::vector<VectorXd> &get_segment_traversal_costs_per_tw();
    const std::vector<VectorXd> &get_segment_traversal_costs_per_target();
    
    const MatrixXd &get_efat_mat();
    const MatrixXd &get_lfdt_mat();

    void set_cost_lb_mat(const Ref<const MatrixXd> &cost_lb_mat);
    const MatrixXd &get_cost_lb_mat();
    // const MatrixXd &get_departure_times_per_cost_lb_mat_edge();
    // const MatrixXd &get_arrival_times_per_cost_lb_mat_edge();
    bool get_initialized_cost_lb_mat();

    const MatrixXd &get_segment_start_cost_mat();
    const MatrixXd &get_segment_start_dist_mat();

    void compute_obstacle_unaware_cost_lb_mat();

    double get_segment_start_cost_mat_time();
    double get_segment_start_dist_mat_time();

    double get_augment_vgraph_time();
    double get_segment_pairs_for_cost_lb_time();
    double get_segment_cost_lb_mat_time();
    double get_remove_vgraph_nodes_time();

    std::shared_ptr<PolyanyaWrapper> get_polyanya_wrapper(int thread_idx);

    double get_cell_size_x();
    double get_cell_size_y();
    const Vector2d &get_map_lb();

    void initialize_vgraph(const Ref<const VectorXl> &vgraph_indptr,
                           const Ref<const VectorXl> &vgraph_indices,
                           const Ref<const VectorXd> &vgraph_data,
                           const Ref<const MatrixXd> &vertex_locs,
                           int depot_vertex_idx,
                           const std::vector<py::array_t<long>> &visible_vertices_per_tw,
                           const std::vector<py::array_t<double>> &visible_intervals_per_tw,
                           std::shared_ptr<VisibilityWrapper> visibility_wrapper);

    void initialize_vgraph_no_segments(const Ref<const VectorXl> &vgraph_indptr,
                                       const Ref<const VectorXl> &vgraph_indices,
                                       const Ref<const VectorXd> &vgraph_data,
                                       const Ref<const MatrixXd> &vertex_locs,
                                       int depot_vertex_idx,
                                       const std::vector<py::array_t<long>> &visible_vertices_per_tw,
                                       const std::vector<py::array_t<double>> &visible_intervals_per_tw,
                                       std::shared_ptr<VisibilityWrapper> visibility_wrapper);

    void compute_segment_start_vpolys_and_vgraph_node_indices();

    void initialize_vertex_locs(const Ref<const MatrixXd> &vertex_locs);

    // Reallocates segments to target-windows
    void refine();

    // Does not reallocate
    void refine(const Ref<const VectorXl> &tws_to_refine);

    void refine_particular_segments(const Ref<const VectorXl> &segments_to_refine);
    void refine_particular_segments(const Ref<const VectorXl> &segments_to_refine, bool update_segment_start_cost_mat);
    void refine_particular_segments(const Ref<const VectorXl> &segments_to_refine, const std::vector<std::vector<double>> &subdivision_times);
    void refine_particular_segments(const Ref<const VectorXl> &segments_to_refine, const std::vector<std::vector<double>> &subdivision_times, bool update_segment_start_cost_mat);

    void compute_segment_cost_lb_mat();
    void compute_segment_cost_lb_mat(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const VectorXd> &prev_segment_end_times, const Ref<const MatrixXd> &prev_segment_cost_lb_mat, const std::vector<int> &new_segment_indices);
    void compute_critical_point_segment_start_dist_mat(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const MatrixXd> &prev_critical_point_segment_start_dist_mat);
    void compute_segment_cost_lb_mat_polyanya();
    void compute_critical_times();

    double get_critical_point_dist_mat_time();
    double get_critical_point_segment_start_dist_mat_time();
    double get_refinement_time_besides_matrix_recomputation();
    double get_cost_lb_mat_alloc_time();

    double get_max_polyanya_query_time();

    void compute_segment_start_dist_and_cost_mat();

    void set_segments(const Ref<const VectorXd> &segment_start_times, const Ref<const VectorXi> &segment_to_tw_ptr, const std::vector<py::array_t<long>> &tw_to_segment_ptr);

    void make_segments(int num_segments_per_target);

  private:
    std::vector<VectorXi> target_to_tw_ptr;

    VectorXi num_segments_per_tw;
    MatrixXd segment_starts;
    VectorXd segment_end_times;
    int depot_segment_idx;
    VectorXi segment_to_tw_ptr;

    std::vector<std::vector<int>> tw_to_segment_ptr;
    std::vector<VectorXd> segment_traversal_costs_per_tw;
    
    std::vector<std::vector<int>> target_to_segment_ptr;
    std::vector<VectorXd> segment_traversal_costs_per_target;

    MatrixXd efat_mat;
    MatrixXd lfdt_mat;

    // Doesn't include dummy segments
    MatrixXd cost_lb_mat;
    bool initialized_cost_lb_mat;
    // MatrixXd departure_times_per_cost_lb_mat_edge;
    // MatrixXd arrival_times_per_cost_lb_mat_edge;

    // Doesn't include dummy segments
    MatrixXd segment_start_cost_mat;

    std::vector<std::vector<double>> critical_times_per_tw;
    std::vector<std::vector<int>> tw_to_critical_time_ptr;
    std::vector<int> critical_time_to_tw_ptr;
    std::vector<double> critical_times;
    MatrixXd critical_point_dist_mat;
    bool computed_critical_times;

    double refinement_time_besides_matrix_recomputation;

    // Includes dummy segments
    MatrixXd segment_start_dist_mat;

    // Includes dummy segments
    MatrixXd critical_point_segment_start_dist_mat;
    
    RowMatrixXd tws;
    RowMatrixXd tw_p0;
    RowMatrixXd tw_vels;
    VectorXd tw_speeds;
    int num_threads;
    double vmax;
    VectorXl tw_to_target_ptr;
    double t0;
    Vector2d p0;
    int dim_q;
    double max_depot_return_time;

    Matrix<bool, Dynamic, Dynamic, RowMajor> occupancy;
    Vector2d map_lb;
    double cell_size_x;
    double cell_size_y;
    bool use_vgraph_for_lb;
    bool use_vgraph_for_ub;
    std::shared_ptr<VisibilityWrapper> visibility_wrapper;
    std::unordered_map<std::pair<double, double>, int, double_pair_hash> vertex_loc_to_idx_map;

    std::vector<MatrixXd> tw_end_vpolys;

    double segment_start_dist_mat_time;
    double segment_start_cost_mat_time;

    std::vector<std::shared_ptr<PolyanyaWrapper>> polyanya_wrapper_per_thread;

    std::vector<std::vector<std::pair<int, double>>> vgraph_adj_list;
    int num_original_vgraph_vertices;
    int depot_vgraph_vertex_idx;
    MatrixXd vertex_locs;
    bool initialized_vgraph;
    bool initialized_vertex_locs;

    std::vector<std::vector<long>> visible_vertices_per_tw;
    std::vector<std::vector<Vector2d>> visible_intervals_per_tw;

    double augment_vgraph_time;
    double segment_pairs_for_cost_lb_time;
    double segment_cost_lb_mat_time;
    double remove_vgraph_nodes_time;
    double cost_lb_mat_alloc_time;

    double critical_point_dist_mat_time;
    double critical_point_segment_start_dist_mat_time;

    VectorXd max_polyanya_time_per_thread;

    std::vector<std::vector<int>> successor_mask_per_thread;

    std::vector<VectorXd> h_vals_per_segment_per_vertex_loc;

    double compute_distance_between_segments_ignoring_timing(int segment_idx1, int segment_idx2);
    double compute_distance_between_segments_ignoring_timing_polyanya(int segment_idx1, int segment_idx2, double &segment1_time, double &segment2_time);

    void compute_segment_start_cost_mat();

    void compute_segment_start_dist_mat(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const MatrixXd> &prev_segment_start_dist_mat);
    void compute_segment_start_dist_mat_vgraph(bool do_reuse, const Ref<const VectorXl> &new_segment_to_prev_segment_ptr, const Ref<const MatrixXd> &prev_segment_starts, const Ref<const MatrixXd> &prev_segment_start_dist_mat, const std::vector<int> &new_segment_indices, bool augment_vgraph);

};
