#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <Eigen/Dense>
#include <unordered_map>
#include <vector>
#include "mt_vrp_o/int_pair_hash.h"
#include "mt_vrp_o/visibility_wrapper.h"
#include <memory>
#include <omp.h>
#include <shared_mutex>

using namespace Eigen;
namespace py = pybind11;

typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<long, Dynamic, Dynamic> MatrixXl;

class MTVG {
  public:
    MTVG(int num_threads,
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
         const Ref<const MatrixXl> &tw_endpoint_vertex_locs_idx);

    MTVG(int num_threads,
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
         bool do_compute_lfdt_mat);

    double find_efat(std::vector<double> &time_seq, std::vector<Vector2d> &pos_seq, double start_time, int start_tw_idx, int goal_tw_idx, bool store_value_and_add_node, bool populate_trj);
    double get_efat_dist(double start_time, int start_tw_idx, int goal_tw_idx);
    double find_lfdt(std::vector<double> &time_seq, std::vector<Vector2d> &pos_seq, int start_tw_idx, int goal_tw_idx, double end_time, bool store_value_and_add_node, bool populate_trj);

    void add_mtvg_node(const Ref<const Vector2d> &pos, int tw_idx, double t);

    double find_min_time_trajectory_through_tw_seq(std::vector<VectorXd> &wp_seq, const Ref<const VectorXl> &tw_seq, double t0, bool populate_trj);
    VectorXl get_shortest_infeasible_prefix(Ref<VectorXd> interception_times, const Ref<const VectorXl> &tw_seq, double t0);

    void compute_efat_mat();
    const MatrixXd &get_efat_mat();
    const MatrixXd &get_lfdt_mat();

    double get_initial_efat_lfdt_time();

  private:
    void compute_lfdt_mat();

    double max_depot_return_time;
    int num_threads;
    double vmax_agent;
    int depot_vertex_idx;
    MatrixXd tws;
    MatrixXd tw_p0;
    MatrixXd tw_vels;
    VectorXl tw_to_target_ptr;
    std::shared_ptr<VisibilityWrapper> visibility_wrapper;
    MatrixXl tw_endpoint_vertex_locs_idx;

    std::vector<long> vgraph_indptr;
    std::vector<long> vgraph_indices;
    std::vector<double> vgraph_data;
    std::vector<Vector2d> vertex_locs;
    std::vector<MatrixXd> vpolys;
    std::vector<std::vector<long>> visible_vertices_per_tw;
    std::vector<std::vector<Vector2d>> visible_intervals_per_tw;
    int num_original_vertices;
    int num_tw;

    bool computed_efat_mat;
    MatrixXd efat_mat;
    MatrixXd lfdt_mat;

    double initial_efat_lfdt_time;

    // One element for each target-window (including depot). Each element maps an interception time to a node in the vgraph
    std::vector<std::unordered_map<double, int>> intercept_nodes;
    std::vector<omp_lock_t> intercept_nodes_locks;

    // One element for each target-window (including depot). Each element is a vector of unordered maps with one element per target-window.
    // Key for unordered map is start time. Value is efat at inner target-window when starting at outer target-window at start time
    std::vector<std::vector<std::unordered_map<double, double>>> efat_maps;

    std::vector<std::vector<std::unordered_map<double, double>>> efat_dist_maps;

    // Key for unordered map is end time. Value is lfdt from outer target-window to arrive at inner target-window at end time
    std::vector<std::vector<std::unordered_map<double, double>>> lfdt_maps;

    std::shared_mutex mtvg_mutex;
    std::vector<std::vector<omp_lock_t>> efat_locks;
    std::vector<std::vector<omp_lock_t>> efat_dist_locks;
    std::vector<std::vector<omp_lock_t>> lfdt_locks;
};
