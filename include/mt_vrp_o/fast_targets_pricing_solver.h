#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <queue>
#include <memory>
#include <numeric>
#include "mt_vrp_o/fast_target_label.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "mt_vrp_o/min_dist_mt_seq_planner_box_gcs.h"
#include "mt_vrp_o/target_window_segmentation.h"
#include "mt_vrp_o/mtvg.h"

using namespace Eigen;
typedef Matrix<double, Dynamic, Dynamic, RowMajor> RowMatrixXd;
typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<double, 1, 1> Vector1d;
typedef const Ref<const Matrix<long, Dynamic, Dynamic, RowMajor>> &RowMatrixXlRef_const;
typedef const Ref<const Matrix<bool, Dynamic, Dynamic, RowMajor>> &RowMatrixXbRef_const;
typedef Matrix<long, 2, 1> Vector2l;
typedef Matrix<long, 3, 1> Vector3l;

namespace py = pybind11;

class TourCostTreeNode {
  public:
    TourCostTreeNode(int node_idx, double cost_lb, double cost_ub);
    int node_idx;
    double cost_lb;
    double cost_ub;
    std::vector<std::shared_ptr<TourCostTreeNode>> successors;
    VectorXd interception_time_seq;
};

typedef std::shared_ptr<TourCostTreeNode> TourCostTreeNodePtr;

// Can accomodate target speeds > max agent speed. But if all target speeds <= max agent speed, we can pass mtvg for potential speedup
class FastTargetsPricingSolver {
  public:
    FastTargetsPricingSolver(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool evaluate_tours, std::shared_ptr<MTVG> mtvg);

    FastTargetsPricingSolver(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool evaluate_tours);

    void remove_target_resources();

    void add_all_target_resources();

    virtual void solve(std::vector<VectorXl> &target_seqs, std::vector<VectorXd> &interception_time_seq_per_target_seq, std::vector<double> &cost_lb_per_target_seq, std::vector<double> &cost_ub_per_target_seq, const Ref<const VectorXd> &rmp_dual_soln, bool return_opt_soln, RowMatrixXbRef_const allowed_edge_mat, int num_target_seqs_to_return, int max_labels_per_node, double time_limit, bool farkas, bool lb_heuristic_pricing, bool ub_heuristic_pricing, bool use_dominance_not_at_depot, bool use_dominance_at_depot, bool use_partial_dominance);
    
    double get_dominance_check_before_push_time();
    double get_dominance_filter_time();
    double get_efat_time();
    double get_backpointer_traversal_time();
    double get_resource_vec_population_time();
    double get_label_creation_time();
    double get_labels_per_node_update_time();
    double get_successor_generation_time();
    double get_sum_of_slowest_thread_successor_generation_times();
    double get_bellman_update_time();
    double get_open_pop_push_time();
    double get_pricing_time();
    double get_initial_cand_successor_pruning_time();

    int get_max_recorded_labels_per_node();
    
    int get_num_expansions();

    int get_num_labels_pruned_before_accept_via_dominance();
    int get_num_labels_filtered_via_dominance();

    void set_memory_limit(long max_KiB);
    void unset_memory_limit();
    bool get_reached_memory_limit();
    long get_max_memory_used();

    // target_seq should begin and end with num_targets (i.e. depot)
    void add_tour_to_tour_cost_tree(const Ref<const VectorXl> &target_seq, double cost_lb, double cost_ub, const Ref<const VectorXd> &interception_time_seq);

    void set_simplify_ub_computation_because_targets_are_slow(bool simplify_ub_computation_because_targets_are_slow);

  protected:
    RowMatrixXd tw_p0;
    RowMatrixXd tw_vels;
    RowMatrixXd tws;
    VectorXl tw_to_target_ptr;
    std::vector<VectorXi> target_to_tw_ptr;
    int num_tw;
    double vmax;
    Vector2d p0;
    double t0;
    int num_threads;
    std::shared_ptr<MTVG> mtvg;
    MatrixXd lfdt_mat_to_targets;
    std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner;
    std::shared_ptr<TargetWindowSegmentation> tw_segmentation;
    bool evaluate_tours;

    int num_targets;

    VectorXd demand_per_target;
    double capacity_per_agent;

    int num_nodes;
    int num_target_resources;
    std::vector<int> resource_idx_per_target;

    VectorXd successor_generation_time_per_thread;
    VectorXd socp_gurobi_setup_time_per_thread;
    VectorXd socp_sparse_matrix_setup_time_per_thread;
    VectorXd socp_solve_time_per_thread;
    VectorXd dominance_check_before_push_time_per_thread;
    VectorXd dominance_filter_time_per_thread;
    VectorXd efat_time_per_thread;
    VectorXd backpointer_traversal_time_per_thread;
    VectorXd resource_vec_population_time_per_thread;
    VectorXd label_creation_time_per_thread;
    VectorXd labels_per_node_update_time_per_thread;

    double successor_generation_time;
    double sum_of_slowest_thread_successor_generation_times;
    double socp_gurobi_setup_time;
    double socp_sparse_matrix_setup_time;
    double socp_solve_time;
    double dominance_check_before_push_time;
    double dominance_filter_time;
    double efat_time;
    double backpointer_traversal_time;
    double resource_vec_population_time;
    double label_creation_time;
    double labels_per_node_update_time;
    
    VectorXd bellman_update_time_per_thread;
    double bellman_update_time;
    double open_pop_push_time;
    double pricing_time;
    int max_recorded_labels_per_node;
    int num_expansions;

    int num_labels_pruned_before_accept_via_dominance;
    int num_labels_filtered_via_dominance;

    double initial_cand_successor_pruning_time;

    long memory_limit; // In KiB
    bool using_memory_limit;
    long max_memory_used; // In KiB
    bool reached_memory_limit;

    TourCostTreeNodePtr tour_cost_tree;
    PartialTourTreeNodePtr partial_tour_tree;
    bool simplify_ub_computation_because_targets_are_slow;
};
