#include "mt_vrp_o/pricing_solver.h"
#include "mt_vrp_o/sort_indexes.h"
#include "mt_vrp_o/sft_linear.h"
#include <omp.h>
#include <queue>
#include <unordered_map>
#include <iostream>
#include <numeric>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sys/time.h>
#include <sys/resource.h>

TourCostTreeNode::TourCostTreeNode(int node_idx, double cost_ub) : node_idx(node_idx), cost_ub(cost_ub), interception_time_seq(0) {}

PricingSolver::PricingSolver(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MTVG> mtvg, std::shared_ptr<MinDistMTSeqPlannerNoObstacles> min_dist_planner_no_obstacles, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool invoke_min_dist_planner, bool compute_min_time_trj) : PricingSolver(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, demand_per_target, capacity_per_agent, mtvg, nullptr, min_dist_planner_no_obstacles, tw_segmentation, invoke_min_dist_planner, compute_min_time_trj) {}

PricingSolver::PricingSolver(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MTVG> mtvg, std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool invoke_min_dist_planner, bool compute_min_time_trj) : PricingSolver(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, demand_per_target, capacity_per_agent, mtvg, min_dist_planner, nullptr, tw_segmentation, invoke_min_dist_planner, compute_min_time_trj) {}

PricingSolver::PricingSolver(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MTVG> mtvg, std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner, std::shared_ptr<MinDistMTSeqPlannerNoObstacles> min_dist_planner_no_obstacles, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool invoke_min_dist_planner, bool compute_min_time_trj) : tw_p0(tw_p0),
                                      tw_vels(tw_vels),
                                      tws(tws),
                                      tw_to_target_ptr(tw_to_target_ptr),
                                      vmax(vmax),
                                      p0(p0),
                                      t0(t0),
                                      num_threads(num_threads),
                                      demand_per_target(demand_per_target),
                                      capacity_per_agent(capacity_per_agent),
                                      mtvg(mtvg),
                                      min_dist_planner(min_dist_planner),
                                      min_dist_planner_no_obstacles(min_dist_planner_no_obstacles),
                                      tw_segmentation(tw_segmentation),
                                      invoke_min_dist_planner(invoke_min_dist_planner),
                                      compute_min_time_trj(compute_min_time_trj) {
  
  using_memory_limit = true;
  memory_limit = 100*1024*1024; // 100 GiB
  reached_memory_limit = false;
  max_memory_used = 0;

  num_labels_pruned_before_accept_via_dominance = 0;
  num_labels_filtered_via_dominance = 0;

  if (tw_to_target_ptr.size() != tws.rows() + 1) {
    throw std::runtime_error("tw_to_target_ptr.size() != tws.rows() + 1. tw_to_target_ptr[num_tw] should equal num_targets, corresponding to the depot target-window");
  }

  if (target_to_tw_ptr.size() != demand_per_target.size()) {
    throw std::runtime_error("target_to_tw_ptr.size() != demand_per_target.size()");
  }
  num_tw = tws.rows();

  tw_speeds = VectorXd::Zero(num_tw);
  for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
    tw_speeds(tw_idx) = tw_vels.row(tw_idx).norm();
  }

  omp_set_num_threads(num_threads);

  successor_generation_time_per_thread = VectorXd::Zero(num_threads);
  bellman_update_time_per_thread = VectorXd::Zero(num_threads);
  dominance_check_before_push_time_per_thread = VectorXd::Zero(num_threads);
  dominance_filter_time_per_thread = VectorXd::Zero(num_threads);
  efat_time_per_thread = VectorXd::Zero(num_threads);
  backpointer_traversal_time_per_thread = VectorXd::Zero(num_threads);
  resource_vec_population_time_per_thread = VectorXd::Zero(num_threads);
  label_creation_time_per_thread = VectorXd::Zero(num_threads);
  labels_per_node_update_time_per_thread = VectorXd::Zero(num_threads);
  
  num_targets = target_to_tw_ptr.size();

  this->target_to_tw_ptr.resize(num_targets);
  for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
    auto ptr = target_to_tw_ptr[target_idx].unchecked<1>();
    this->target_to_tw_ptr[target_idx].resize(ptr.size());
    for (int local_tw_idx = 0; local_tw_idx < ptr.size(); ++local_tw_idx) {
      this->target_to_tw_ptr[target_idx](local_tw_idx) = ptr(local_tw_idx);
    }
  }

  const MatrixXd &lfdt_mat = mtvg->get_lfdt_mat();
  lfdt_mat_to_targets = -std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_tw + 1, num_targets);
  for (int tw_idx1 = 0; tw_idx1 < num_tw + 1; ++tw_idx1) {
    for (int target_idx2 = 0; target_idx2 < num_targets; ++target_idx2) {
      if (tw_to_target_ptr(tw_idx1) == target_idx2) {
        continue;
      }
      for (int local_tw_idx2 = 0; local_tw_idx2 < this->target_to_tw_ptr[target_idx2].size(); ++local_tw_idx2) {
        int tw_idx2 = this->target_to_tw_ptr[target_idx2](local_tw_idx2);
        lfdt_mat_to_targets(tw_idx1, target_idx2) = std::max(lfdt_mat_to_targets(tw_idx1, target_idx2), lfdt_mat(tw_idx1, tw_idx2));
      }
    }
  }

  num_nodes = num_tw + 1; // Target-windows, depot

  remove_target_resources();

  initial_cand_successor_pruning_time = 0.;
  successor_generation_time = 0.;
  sum_of_slowest_thread_successor_generation_times = 0.;
  bellman_update_time = 0.;
  dominance_check_before_push_time = 0.;
  dominance_filter_time = 0.;
  efat_time = 0.;
  backpointer_traversal_time = 0.;
  resource_vec_population_time = 0.;
  label_creation_time = 0.;
  labels_per_node_update_time = 0.;

  num_expansions = 0;

  open_pop_push_time = 0.;

  pricing_time = 0.;

  max_recorded_labels_per_node = 0;

  tour_cost_tree = std::make_shared<TourCostTreeNode>(num_tw, 0.);
}

void PricingSolver::remove_target_resources() {
  num_target_resources = 0;

  // If resource_idx_per_target[target_idx] == -1, there is no node resource for target_idx.
  // Otherwise, target_idx is associated with resource resource_idx_per_target[target_idx]
  resource_idx_per_target = std::vector(num_targets + 1, -1);
}

void PricingSolver::add_all_target_resources() {
  num_target_resources = num_targets + 1;
  resource_idx_per_target = std::vector(num_targets + 1, -1);
  for (int target_idx = 0; target_idx < num_targets + 1; ++target_idx) {
    resource_idx_per_target[target_idx] = target_idx;
  }
}

void PricingSolver::solve(std::vector<VectorXl> &tw_seqs, std::vector<VectorXd> &interception_time_seq_per_tw_seq, std::vector<double> &cost_lb_per_tw_seq, std::vector<double> &cost_ub_per_tw_seq, const Ref<const VectorXd> &rmp_dual_soln, bool return_opt_soln, RowMatrixXbRef_const allowed_edge_mat, int num_tw_seqs_to_return, int max_labels_per_node, double time_limit) {
  throw std::runtime_error("I still have to fix up the dominance checks");
  omp_set_num_threads(num_threads);
  auto start_time = std::chrono::high_resolution_clock::now();

  const MatrixXd &lfdt_mat = mtvg->get_lfdt_mat();
  const MatrixXd &segment_cost_lb_mat = tw_segmentation->get_cost_lb_mat();
  const MatrixXd &segment_start_cost_mat = tw_segmentation->get_segment_start_cost_mat();
  const MatrixXd &segment_starts = tw_segmentation->get_segment_starts();

  double tol = 1e-4;

  /*
  std::vector<long> known_node_seq = {num_tw, 5, num_tw};
  double reduced_cost_lb = min_dist_planner->get_tour_cost_lb(Map<VectorXl>(known_node_seq.data(), known_node_seq.size()));
  reduced_cost_lb -= rmp_dual_soln(num_targets);
  for (int seq_idx = 0; seq_idx < known_node_seq.size() - 1; ++seq_idx) {
    reduced_cost_lb -= rmp_dual_soln(tw_to_target_ptr(known_node_seq[seq_idx]));
  }
  std::cout << "reduced_cost_lb for known_node_seq = " << reduced_cost_lb << std::endl;
  */

  while (true) {
    // std::cout << "starting loop" << std::endl;
    std::vector<std::vector<LabelPtr>> labels_per_node(num_nodes);
    std::priority_queue<LabelPtr, std::vector<LabelPtr>, compare_label_ptrs> open_list;

    std::vector<bool> target_resource_vec(num_target_resources, false);

    auto open_pop_start_time = std::chrono::high_resolution_clock::now();
    open_list.push(std::make_shared<Label>(num_tw, nullptr, t0, 0., -rmp_dual_soln(num_targets), target_resource_vec, -rmp_dual_soln(num_targets)*VectorXd::Ones(1), -rmp_dual_soln(num_targets)*VectorXd::Ones(1), -rmp_dual_soln(num_targets)*VectorXd::Ones(1), 0.));
    auto open_pop_stop_time = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(open_pop_stop_time - open_pop_start_time).count();
    open_pop_push_time += (double)nanos/1e9;

    while (open_list.size()) {
      struct rusage usage;
      getrusage(RUSAGE_SELF, &usage);
      max_memory_used = std::max(usage.ru_maxrss, max_memory_used);
      if (using_memory_limit && usage.ru_maxrss > memory_limit) {
        reached_memory_limit = true;

        auto stop_time = std::chrono::high_resolution_clock::now();
        auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
        pricing_time += (double)nanos/1e9;

        for (auto const &labels : labels_per_node) {
          if (labels.size() > max_recorded_labels_per_node) {
            max_recorded_labels_per_node = labels.size();
          }
        }

        return;
      }
      auto open_pop_start_time = std::chrono::high_resolution_clock::now();
      LabelPtr pop = open_list.top();
      open_list.pop();
      auto open_pop_stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(open_pop_stop_time - open_pop_start_time).count();
      open_pop_push_time += (double)nanos/1e9;

      if (pop->prune_upon_expansion) {
        continue;
      }

      /*
      LabelPtr label = pop;
      std::vector<long> tmp_tw_seq;
      while (label != nullptr) {
        tmp_tw_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(tmp_tw_seq.begin(), tmp_tw_seq.end());
      for (long tw_idx : tmp_tw_seq) {
        std::cout << tw_idx << ", ";
      }
      std::cout << std::endl;
      */

      double pop_earliest_arrival_time = pop->arrival_time_lb;
      Vector2d pop_pos_at_earliest_arrival_time = pop->node_idx == num_tw ? p0 : tw_p0.row(pop->node_idx).transpose() + tw_vels.row(pop->node_idx).transpose()*pop_earliest_arrival_time;
      double pop_depleted_capacity = pop->depleted_capacity;
      // num_successors_per_expansion.push_back(0);
      std::vector<int> candidate_successor_nodes;
      auto initial_cand_successor_pruning_start_time = std::chrono::high_resolution_clock::now();
      for (int successor_node_idx = 0; successor_node_idx < num_nodes; ++successor_node_idx) {
        auto stop_time = std::chrono::high_resolution_clock::now();
        auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
        if ((double)nanos/1e9 > time_limit) {
          pricing_time += (double)nanos/1e9;

          for (auto const &labels : labels_per_node) {
            if (labels.size() > max_recorded_labels_per_node) {
              max_recorded_labels_per_node = labels.size();
            }
          }

          return;
        }
        int successor_target_idx = tw_to_target_ptr(successor_node_idx);

        if (successor_node_idx != num_tw && capacity_per_agent - pop_depleted_capacity < demand_per_target(successor_target_idx)) {
          continue;
        }

        if (!allowed_edge_mat(pop->node_idx, successor_node_idx)) {
          continue;
        }

        if (pop_earliest_arrival_time > lfdt_mat(pop->node_idx, successor_node_idx)) {
          // Candidate successor node can't be visited after departing from node_idx at time t
          continue;
        }

        if (resource_idx_per_target[successor_target_idx] != -1 && pop->target_resource_vec[resource_idx_per_target[successor_target_idx]]) {
          // Candidate successor node has already been visited
          continue;
        }

        // num_successors_per_expansion.back() += 1;

        candidate_successor_nodes.push_back(successor_node_idx);
      }
      auto initial_cand_successor_pruning_stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(initial_cand_successor_pruning_stop_time - initial_cand_successor_pruning_start_time).count();
      initial_cand_successor_pruning_time += (double)nanos/1e9;

      std::vector<std::vector<LabelPtr>> successor_labels_per_thread(num_threads);
      std::vector<std::vector<VectorXd>> successor_interception_time_seqs_per_thread(num_threads);

      successor_generation_time_per_thread.setZero();
      bellman_update_time_per_thread.setZero();
      dominance_check_before_push_time_per_thread.setZero();
      dominance_filter_time_per_thread.setZero();
      efat_time_per_thread.setZero();
      backpointer_traversal_time_per_thread.setZero();
      resource_vec_population_time_per_thread.setZero();
      label_creation_time_per_thread.setZero();
      labels_per_node_update_time_per_thread.setZero();

      auto successor_generation_start_time = std::chrono::high_resolution_clock::now();

      VectorXi num_dominance_prune_before_accept_per_thread = VectorXi::Zero(num_threads);
      VectorXi num_dominance_filter_per_thread = VectorXi::Zero(num_threads);

      #pragma omp parallel for 
      for (auto successor_node_idx : candidate_successor_nodes) {
        auto successor_generation_thread_start_time = std::chrono::high_resolution_clock::now();

        /*
        LabelPtr label = pop;
        std::vector<long> node_seq = {successor_node_idx};
        while (label != nullptr) {
          node_seq.push_back(label->node_idx);
          label = label->backpointer;
        }
        std::reverse(node_seq.begin(), node_seq.end());

        bool on_known_node_seq = true;
        for (int seq_idx = 0; seq_idx < node_seq.size(); ++seq_idx) {
          if (seq_idx >= known_node_seq.size()) {
            break;
          }
          if (node_seq[seq_idx] != known_node_seq[seq_idx]) {
            on_known_node_seq = false;
            break;
          }
        }

        if (on_known_node_seq) {
          std::cout << "successor is prefix of known_node_seq: ";
          for (auto node_idx : node_seq) {
            std::cout << node_idx << " ";
          }
          std::cout << std::endl;
        }
        */

        int successor_target_idx = tw_to_target_ptr(successor_node_idx);

        auto efat_start_time = std::chrono::high_resolution_clock::now();

        std::vector<bool> target_resource_vec(num_target_resources, false);

        double arrival_time_lb;
        double min_time_dist;
        if (compute_min_time_trj) {
          std::vector<double> time_seq;
          std::vector<Vector2d> pos_seq;

          arrival_time_lb = mtvg->find_efat(time_seq, pos_seq, pop_earliest_arrival_time, pop->node_idx, successor_node_idx, true, false);
          min_time_dist = pop->min_time_dist + mtvg->get_efat_dist(pop_earliest_arrival_time, pop->node_idx, successor_node_idx);
        } else {
          throw std::runtime_error("TODO: implement segment-based arrival time lb");
        }
        if (std::isinf(arrival_time_lb)) {
          throw std::runtime_error("arrival_time_lb should be finite because we prune via LFDT before attempting to compute arrival_time_lb");
        }
        auto efat_stop_time = std::chrono::high_resolution_clock::now();
        auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(efat_stop_time - efat_start_time).count();
        efat_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        double accumulated_dual_cost = pop->accumulated_dual_cost - (successor_node_idx == num_tw ? 0. : rmp_dual_soln(tw_to_target_ptr(successor_node_idx)));

        const std::vector<std::vector<int>> &tw_to_segment_ptr = tw_segmentation->get_tw_to_segment_ptr();
        const VectorXd &segment_end_times = tw_segmentation->get_segment_end_times();
        
        auto bellman_update_thread_start_time = std::chrono::high_resolution_clock::now();
        VectorXd reduced_cost_ub_per_segment_start = std::numeric_limits<double>::infinity()*VectorXd::Ones(tw_to_segment_ptr[successor_node_idx].size());
        VectorXd reduced_cost_lb_per_segment = std::numeric_limits<double>::infinity()*VectorXd::Ones(tw_to_segment_ptr[successor_node_idx].size());

        for (int local_segment_idx = 0; local_segment_idx < reduced_cost_lb_per_segment.size(); ++local_segment_idx) {
          int global_segment_idx = tw_to_segment_ptr[successor_node_idx][local_segment_idx];

          // We can't reach this segment
          if (segment_end_times(global_segment_idx) < arrival_time_lb) {
            continue;
          }

          // Uncomment to use EFAT-based strengthening
          if (successor_node_idx == num_tw) {
            reduced_cost_ub_per_segment_start(local_segment_idx) = min_time_dist + pop->accumulated_dual_cost;
          } else {
            if (tw_segmentation->get_segment_starts()(global_segment_idx, 0) >= arrival_time_lb) {
              reduced_cost_ub_per_segment_start(local_segment_idx) = min_time_dist + tw_speeds(successor_node_idx)*(tw_segmentation->get_segment_starts()(global_segment_idx, 0) - arrival_time_lb) + pop->accumulated_dual_cost;
            }
          }

          // std::cout << "global_segment_idx = " << global_segment_idx << std::endl;
          for (int pop_local_segment_idx = 0; pop_local_segment_idx < pop->reduced_cost_lb_per_segment.size(); ++pop_local_segment_idx) {
            int pop_global_segment_idx = tw_to_segment_ptr[pop->node_idx][pop_local_segment_idx];

            // std::cout << "pop_global_segment_idx = " << pop_global_segment_idx << std::endl;
            double cand_reduced_cost_ub_to_start = pop->reduced_cost_ub_per_segment_start(pop_local_segment_idx) + segment_start_cost_mat(pop_global_segment_idx, global_segment_idx);
            if (cand_reduced_cost_ub_to_start < reduced_cost_ub_per_segment_start(local_segment_idx)) {
              reduced_cost_ub_per_segment_start(local_segment_idx) = cand_reduced_cost_ub_to_start;
            }

            double cand_reduced_cost_lb = pop->reduced_cost_lb_per_segment(pop_local_segment_idx) + segment_cost_lb_mat(pop_global_segment_idx, global_segment_idx);
            if (cand_reduced_cost_lb < reduced_cost_lb_per_segment(local_segment_idx)) {
              reduced_cost_lb_per_segment(local_segment_idx) = cand_reduced_cost_lb;
            }
          }
        }
        if (successor_node_idx != num_tw) {
          reduced_cost_ub_per_segment_start.array() -= rmp_dual_soln(tw_to_target_ptr(successor_node_idx));
          reduced_cost_lb_per_segment.array() -= rmp_dual_soln(tw_to_target_ptr(successor_node_idx));
        }

        auto bellman_update_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(bellman_update_thread_stop_time - bellman_update_thread_start_time).count();
        bellman_update_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        const std::vector<VectorXd> &segment_traversal_costs_per_tw = tw_segmentation->get_segment_traversal_costs_per_tw();
        VectorXd reduced_cost_ub_per_segment = reduced_cost_ub_per_segment_start + segment_traversal_costs_per_tw[successor_node_idx];

        VectorXd interception_time_seq(0);

        double reduced_cost_lb = reduced_cost_lb_per_segment.minCoeff();
        if (successor_node_idx == num_tw && reduced_cost_lb < -tol) {
          auto backpointer_traversal_thread_start_time = std::chrono::high_resolution_clock::now();
          // Backpointer traversal to get the node sequence
          LabelPtr label = pop;
          std::vector<long> tw_seq = {successor_node_idx};
          while (label != nullptr) {
            tw_seq.push_back(label->node_idx);
            label = label->backpointer;
          }
          std::reverse(tw_seq.begin(), tw_seq.end());

          auto backpointer_traversal_thread_stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(backpointer_traversal_thread_stop_time - backpointer_traversal_thread_start_time).count();
          backpointer_traversal_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

          // Check if we already computed this tour's cost
          bool already_computed_cost = false;
          TourCostTreeNodePtr ptr = tour_cost_tree;
          double tour_cost_ub = std::numeric_limits<double>::infinity();
          for (int seq_idx = 1; seq_idx < tw_seq.size(); ++seq_idx) {
            bool found = false;
            for (int tour_cost_tree_successor_idx = 0; tour_cost_tree_successor_idx < ptr->successors.size(); ++tour_cost_tree_successor_idx) {
              if (ptr->successors[tour_cost_tree_successor_idx]->node_idx == tw_seq[seq_idx]) {
                found = true;
                ptr = ptr->successors[tour_cost_tree_successor_idx];
                break;
              }
            }
            if (!found) {
              break;
            }
            if (seq_idx == tw_seq.size() - 1) {
              already_computed_cost = true;
              tour_cost_ub = ptr->cost_ub;
              interception_time_seq = ptr->interception_time_seq;
            }
          }

          if (already_computed_cost) {
            // We can just use the upper bound here. It is a lower bound on subopt_factor times the optimal tour cost
            reduced_cost_lb = tour_cost_ub + accumulated_dual_cost;
            if (reduced_cost_lb >= -tol) {
              // If we are returning to the depot, and the reduced cost >= 0, prune this successor
              auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
              nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
              successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
              continue;
            }
            reduced_cost_lb_per_segment(0) = tour_cost_ub + accumulated_dual_cost;
            reduced_cost_ub_per_segment(0) = tour_cost_ub + accumulated_dual_cost;
            reduced_cost_ub_per_segment_start(0) = tour_cost_ub + accumulated_dual_cost;
          } else {
            if (invoke_min_dist_planner) {
              double ub = std::numeric_limits<double>::infinity();
              if (labels_per_node[num_tw].size()) {
                // Before computing actual tour cost, check if actual cost of existing label at depot <= lower bound for this candidate successor label.
                // Note that we set reduced_cost_lb to the actual cost for labels at depot.
                // Also note that there is at most one label at the depot when we compute actual tour costs.
                if (labels_per_node[num_tw][0]->reduced_cost_lb <= reduced_cost_lb) {
                  auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
                  nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
                  successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
                  continue;
                }
                ub = labels_per_node[num_tw][0]->reduced_cost_lb - accumulated_dual_cost;
              }

              auto stop_time = std::chrono::high_resolution_clock::now();
              auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
              double tour_cost_time_limit = time_limit - ((double)nanos)/1e9;

              std::vector<VectorXd> wp_seq;
              Matrix<bool, 1, 1> found_optimum;
              found_optimum(0, 0) = false;
              if (min_dist_planner == nullptr) {
                throw std::runtime_error("min_dist_planner == nullptr");
              }
              Vector2d tour_cost_ub_lb = min_dist_planner->solve(wp_seq, Map<VectorXl>(tw_seq.data(), tw_seq.size()), tour_cost_time_limit, ub, found_optimum);
              double tour_cost_ub = tour_cost_ub_lb(0);

              if (!found_optimum(0, 0)) {
                auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
                nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
                successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
                continue;
              }

              TourCostTreeNodePtr ptr = tour_cost_tree;
              for (int seq_idx = 1; seq_idx < tw_seq.size(); ++seq_idx) {
                bool found = false;
                for (int tour_cost_tree_successor_idx = 0; tour_cost_tree_successor_idx < ptr->successors.size(); ++tour_cost_tree_successor_idx) {
                  if (ptr->successors[tour_cost_tree_successor_idx]->node_idx == tw_seq[seq_idx]) {
                    found = true;
                    ptr = ptr->successors[tour_cost_tree_successor_idx];
                    break;
                  }
                }
                if (!found) {
                  double successor_cost_ub = seq_idx == tw_seq.size() - 1 ? tour_cost_ub : std::numeric_limits<double>::quiet_NaN();
                  ptr->successors.push_back(std::make_shared<TourCostTreeNode>(tw_seq[seq_idx], successor_cost_ub));
                  ptr = ptr->successors.back();
                }
              }

              interception_time_seq.resize(tw_seq.size());
              for (int seq_idx = 0; seq_idx < tw_seq.size(); ++seq_idx) {
                interception_time_seq(seq_idx) = wp_seq[seq_idx](2);
              }
              ptr->interception_time_seq = interception_time_seq;

              // We can just use the upper bound here. It is a lower bound on subopt_factor times the optimal tour cost
              reduced_cost_lb = tour_cost_ub + accumulated_dual_cost;
              if (reduced_cost_lb >= -tol) {
                // If we are returning to the depot, and the reduced cost >= 0, prune this successor
                auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
                nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
                successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
                continue;
              }
              reduced_cost_lb_per_segment(0) = tour_cost_ub + accumulated_dual_cost;
              reduced_cost_ub_per_segment(0) = tour_cost_ub + accumulated_dual_cost;
              reduced_cost_ub_per_segment_start(0) = tour_cost_ub + accumulated_dual_cost;
            } else if (std::isfinite(reduced_cost_ub_per_segment_start(0))) {
              // Get the interception time sequence associated with the upper bound
              std::vector<double> interception_time_vec;
              auto backpointer_traversal_thread_start_time = std::chrono::high_resolution_clock::now();

              int cur_local_segment_idx = 0;
              int cur_global_segment_idx = tw_to_segment_ptr[num_tw][0];
              int cur_node_idx = num_tw;
              VectorXd cur_reduced_cost_ub_per_segment_start = reduced_cost_ub_per_segment_start;

              bool use_efat_wps = false;

              // Backpointer traversal to get the interception time sequence
              LabelPtr prev_label = pop;
              while (prev_label != nullptr) {
                if (use_efat_wps) {
                  double prev_label_efat = prev_label->arrival_time_lb;
                  if (prev_label == pop) {
                    interception_time_vec.push_back(arrival_time_lb);
                  }
                  interception_time_vec.push_back(prev_label_efat);
                } else {
                  int best_prev_global = -1;
                  int best_prev_local = -1;
                  for (int prev_local_segment_idx = 0; prev_local_segment_idx < tw_to_segment_ptr[prev_label->node_idx].size(); ++prev_local_segment_idx) {
                    int prev_global_segment_idx = tw_to_segment_ptr[prev_label->node_idx][prev_local_segment_idx];
                    double cand_ub = prev_label->reduced_cost_ub_per_segment_start(prev_local_segment_idx) + segment_start_cost_mat(prev_global_segment_idx, cur_global_segment_idx);
                    if (prev_label != pop) {
                      cand_ub -= rmp_dual_soln(tw_to_target_ptr(cur_node_idx));
                    }
                    if (cand_ub == cur_reduced_cost_ub_per_segment_start(cur_local_segment_idx)) {
                      best_prev_global = prev_global_segment_idx;
                      best_prev_local = prev_local_segment_idx;
                      if (prev_label == pop) {
                        interception_time_vec.push_back(segment_starts(prev_global_segment_idx, 0) + segment_start_cost_mat(prev_global_segment_idx, cur_global_segment_idx)/vmax);
                      }
                      break;
                    }
                  }
                  if (best_prev_global == -1) {
                    use_efat_wps = true;
                    continue;
                  }

                  cur_local_segment_idx = best_prev_local;
                  cur_global_segment_idx = best_prev_global;
                  interception_time_vec.push_back(segment_starts(cur_global_segment_idx, 0));
                }
                cur_node_idx = prev_label->node_idx;
                cur_reduced_cost_ub_per_segment_start = prev_label->reduced_cost_ub_per_segment_start;
                prev_label = prev_label->backpointer;
              }
              std::reverse(interception_time_vec.begin(), interception_time_vec.end());
              interception_time_seq.resize(interception_time_vec.size());
              interception_time_seq = Map<VectorXd>(interception_time_vec.data(), interception_time_vec.size());
              auto backpointer_traversal_thread_stop_time = std::chrono::high_resolution_clock::now();
              nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(backpointer_traversal_thread_stop_time - backpointer_traversal_thread_start_time).count();
              backpointer_traversal_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
            }
          }
        } else if (successor_node_idx == num_tw) {
          // If we are returning to the depot, and the reduced cost lower bound >= 0, prune this successor
          auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
          successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
          continue;
        }

        double depleted_capacity = successor_node_idx == num_tw ? pop->depleted_capacity : pop->depleted_capacity + demand_per_target(successor_target_idx);

        auto resource_vec_population_thread_start_time = std::chrono::high_resolution_clock::now();

        for (int target_resource_idx = 0; target_resource_idx < num_target_resources; ++target_resource_idx) {
          target_resource_vec[target_resource_idx] = pop->target_resource_vec[target_resource_idx];
        }

        if (resource_idx_per_target[successor_target_idx] != -1) {
          target_resource_vec[resource_idx_per_target[successor_target_idx]] = 1;
        }

        // For targets that we cannot visit, set their resource consumption to 1
        for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
          if (resource_idx_per_target[target_idx] != -1 && (arrival_time_lb > lfdt_mat_to_targets(successor_node_idx, target_idx) || capacity_per_agent - depleted_capacity < demand_per_target(target_idx))) {
            target_resource_vec[resource_idx_per_target[target_idx]] = 1;
          }
        }

        auto resource_vec_population_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(resource_vec_population_thread_stop_time - resource_vec_population_thread_start_time).count();
        resource_vec_population_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        auto dominance_check_before_push_start_time = std::chrono::high_resolution_clock::now();

        // Check if candidate successor label is dominated
        bool dominated = false;

        // std::cout << "checking dominance" << std::endl;
        for (auto const &label : labels_per_node[successor_node_idx]) {
          bool all_leq = true;

          if (successor_node_idx != num_tw) {
            // Compare capacities
            if (label->depleted_capacity > depleted_capacity) {
              all_leq = false;
            }

            // Compare unreachable targets
            if (all_leq) {
              for (int resource_idx = 0; resource_idx < target_resource_vec.size(); ++resource_idx) {
                if (label->target_resource_vec[resource_idx] > target_resource_vec[resource_idx]) {
                  all_leq = false;
                  break;
                }
              }
            }
          }

          // Compare segment cost bounds
          if (all_leq) {
            for (int local_segment_idx = 0; local_segment_idx < tw_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
              double val1 = label->reduced_cost_ub_per_segment(local_segment_idx);
              double val2 = reduced_cost_lb_per_segment(local_segment_idx);

              if (val1 > val2) {
                all_leq = false;
                break;
              }
            }
          }

          if (all_leq) {
            dominated = true;

            /*
            if (on_known_node_seq) {
              std::cout << "Pruning successor on known node seq because dominated" << std::endl;

              std::cout << "Dominating label node seq" << std::endl;
              std::vector<long> label_node_seq = {successor_node_idx};
              LabelPtr tmp_label = label->backpointer;
              while (tmp_label != nullptr) {
                label_node_seq.push_back(tmp_label->node_idx);
                tmp_label = tmp_label->backpointer;
              }
              std::reverse(label_node_seq.begin(), label_node_seq.end());
              for (auto node_idx : label_node_seq) {
                std::cout << node_idx << ", ";
              }
              std::cout << std::endl;
            }
            */

            break;
          }
        }

        auto dominance_check_before_push_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(dominance_check_before_push_stop_time - dominance_check_before_push_start_time).count();
        dominance_check_before_push_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        if (dominated) {
          num_dominance_prune_before_accept_per_thread(omp_get_thread_num()) += 1;
          auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
          auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
          successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

          continue;
        }

        auto label_creation_thread_start_time = std::chrono::high_resolution_clock::now();

        LabelPtr successor_label = std::make_shared<Label>(successor_node_idx, pop, arrival_time_lb, depleted_capacity, accumulated_dual_cost, target_resource_vec, reduced_cost_ub_per_segment_start, reduced_cost_lb_per_segment, reduced_cost_ub_per_segment, min_time_dist);

        auto label_creation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(label_creation_thread_stop_time - label_creation_thread_start_time).count();
        label_creation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        std::chrono::time_point<std::chrono::high_resolution_clock> labels_per_node_update_thread_start_time;

        auto dominance_filter_start_time = std::chrono::high_resolution_clock::now();

        std::vector<bool> removal_mask(labels_per_node[successor_node_idx].size(), false);

        // Filter dominated labels at successor node
        // std::cout << "filtering" << std::endl;
        for (int index_within_labels = 0; index_within_labels < labels_per_node[successor_node_idx].size(); ++index_within_labels) {
          const LabelPtr &label = labels_per_node[successor_node_idx][index_within_labels];
          bool all_leq = true;

          if (successor_node_idx != num_tw) {
            // Compare capacities
            if (depleted_capacity > label->depleted_capacity) {
              all_leq = false;
            }

            // Compare unreachable targets
            if (all_leq) {
              for (int resource_idx = 0; resource_idx < target_resource_vec.size(); ++resource_idx) {
                if (target_resource_vec[resource_idx] > label->target_resource_vec[resource_idx]) {
                  all_leq = false;
                  break;
                }
              }
            }
          }

          // Compare segment cost bounds
          if (all_leq) {
            for (int local_segment_idx = 0; local_segment_idx < tw_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
              double val1 = reduced_cost_ub_per_segment(local_segment_idx);
              double val2 = label->reduced_cost_lb_per_segment(local_segment_idx);

              if (val1 > val2) {
                all_leq = false;
                break;
              }
            }
          }

          if (all_leq) {
            num_dominance_filter_per_thread(omp_get_thread_num()) += 1;
            removal_mask[index_within_labels] = true;
            label->prune_upon_expansion = true;

            /*
            LabelPtr tmp_label = label;
            std::vector<long> node_seq;
            while (tmp_label != nullptr) {
              node_seq.push_back(tmp_label->node_idx);
              tmp_label = tmp_label->backpointer;
            }
            std::reverse(node_seq.begin(), node_seq.end());
            filtered_seqs.push_back(Map<VectorXl>(node_seq.data(), node_seq.size()));
            
            tmp_label = successor_label;
            node_seq.clear();
            while (tmp_label != nullptr) {
              node_seq.push_back(tmp_label->node_idx);
              tmp_label = tmp_label->backpointer;
            }
            std::reverse(node_seq.begin(), node_seq.end());
            dominating_seqs.push_back(Map<VectorXl>(node_seq.data(), node_seq.size()));

            if (num_labels_filtered_via_dominance + num_dominance_filter_per_thread(omp_get_thread_num()) == 41) {
              std::cout << filtered_seqs.back().transpose() << std::endl;
              std::cout << reduced_cost_ub_per_segment.transpose() << std::endl;
              std::cout << label->reduced_cost_lb_per_segment.transpose() << std::endl;
            }
            */
          }
        }

        auto dominance_filter_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(dominance_filter_stop_time - dominance_filter_start_time).count();
        dominance_filter_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        labels_per_node_update_thread_start_time = std::chrono::high_resolution_clock::now();
        delete_labels(labels_per_node[successor_node_idx], removal_mask);

        labels_per_node[successor_node_idx].push_back(successor_label);

        // std::cout << "done filtering" << std::endl;
        if (!return_opt_soln && max_labels_per_node != -1 && labels_per_node[successor_node_idx].size() > max_labels_per_node) {
          if (labels_per_node[successor_node_idx].size() != max_labels_per_node + 1) {
            std::cout << labels_per_node[successor_node_idx].size() << " " <<  max_labels_per_node + 1 << std::endl;
            throw std::runtime_error("labels_per_node[successor_node_idx].size() != max_labels_per_node + 1");
          }
          std::vector<double> label_reduced_cost_lbs(labels_per_node[successor_node_idx].size());
          for (int i = 0; i < labels_per_node[successor_node_idx].size(); ++i) {
            label_reduced_cost_lbs[i] = labels_per_node[successor_node_idx][i]->reduced_cost_lb;
          }
          std::vector<size_t> sort_idx = sort_indexes(label_reduced_cost_lbs);
          bool prune_successor = true;
          for (int i = 0; i < max_labels_per_node; ++i) {
            if (labels_per_node[successor_node_idx][sort_idx[i]] == successor_label) {
              if (sort_idx[i] != labels_per_node[successor_node_idx].size() - 1) {
                throw std::runtime_error("labels_per_node[successor_node_idx][sort_idx[i]] == successor_label && sort_idx[i] != labels_per_node[successor_node_idx].size() - 1");
              }
              prune_successor = false;
              break;
            }
          }
          if (prune_successor) {
            labels_per_node[successor_node_idx].pop_back();

            auto labels_per_node_update_thread_stop_time = std::chrono::high_resolution_clock::now();
            nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(labels_per_node_update_thread_stop_time - labels_per_node_update_thread_start_time).count();
            labels_per_node_update_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

            auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
            nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
            successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
            continue;
          }
          std::vector<LabelPtr> reordered_labels(max_labels_per_node);
          for (int i = 0; i < max_labels_per_node; ++i) {
            reordered_labels[i] = labels_per_node[successor_node_idx][sort_idx[i]];
          }
          labels_per_node[successor_node_idx] = reordered_labels;
        }

        auto labels_per_node_update_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(labels_per_node_update_thread_stop_time - labels_per_node_update_thread_start_time).count();
        labels_per_node_update_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        successor_labels_per_thread[omp_get_thread_num()].push_back(successor_label);
        successor_interception_time_seqs_per_thread[omp_get_thread_num()].push_back(interception_time_seq);

        auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
        successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
      }

      auto successor_generation_stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_stop_time - successor_generation_start_time).count();
      successor_generation_time += (double)nanos/1e9;

      int max_idx = 0;
      for (int thread_idx = 1; thread_idx < num_threads; ++thread_idx) {
        if (successor_generation_time_per_thread(thread_idx) > successor_generation_time_per_thread(max_idx)) {
          max_idx = thread_idx;
        }
      }
      sum_of_slowest_thread_successor_generation_times += successor_generation_time_per_thread(max_idx);

      ++num_expansions; // I'm incrementing num_expansions here because I'm using the number of expansions to determine how many dummy expansions to perform in measure_thread_overhead.cpp

      dominance_check_before_push_time += dominance_check_before_push_time_per_thread(max_idx);
      dominance_filter_time += dominance_filter_time_per_thread(max_idx);
      efat_time += efat_time_per_thread(max_idx);
      backpointer_traversal_time += backpointer_traversal_time_per_thread(max_idx);
      resource_vec_population_time += resource_vec_population_time_per_thread(max_idx);
      label_creation_time += label_creation_time_per_thread(max_idx);
      labels_per_node_update_time += labels_per_node_update_time_per_thread(max_idx);
      bellman_update_time += bellman_update_time_per_thread(max_idx);

      num_labels_pruned_before_accept_via_dominance += num_dominance_prune_before_accept_per_thread.sum();
      num_labels_filtered_via_dominance += num_dominance_filter_per_thread.sum();

      for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
        for (int successor_label_idx = 0; successor_label_idx < successor_labels_per_thread[thread_idx].size(); ++successor_label_idx) {
          LabelPtr successor_label = successor_labels_per_thread[thread_idx][successor_label_idx];
          int successor_node_idx = successor_label->node_idx;
          if (successor_node_idx == num_tw &&
              (successor_label->reduced_cost_lb < -tol && !return_opt_soln)) {
            bool elementary = true;

            // Backpointer traversal to make sure label represents an elementary path
            LabelPtr label = pop;
            std::vector<long> tw_seq;
            std::vector<bool> visited_target_mask(num_targets + 1, false);
            visited_target_mask[num_targets] = 1; // We returned to the depot
            while (label->backpointer != nullptr) {
              int target_idx = tw_to_target_ptr(label->node_idx);
              if (visited_target_mask[target_idx]) {
                elementary = false;
                break;
              }
              visited_target_mask[target_idx] = true;
              tw_seq.push_back(label->node_idx);
              label = label->backpointer;
            }

            if (elementary) {
              std::reverse(tw_seq.begin(), tw_seq.end());
              if (successor_label->reduced_cost_lb < -tol && !return_opt_soln) {
                tw_seqs.push_back(Map<VectorXl>(tw_seq.data(), tw_seq.size()));
                interception_time_seq_per_tw_seq.push_back(successor_interception_time_seqs_per_thread[thread_idx][successor_label_idx]);
                cost_lb_per_tw_seq.push_back(successor_label->reduced_cost_lb - successor_label->accumulated_dual_cost);
                cost_ub_per_tw_seq.push_back(successor_label->reduced_cost_ub_per_segment_start(0) - successor_label->accumulated_dual_cost);

                if (tw_seqs.size() == num_tw_seqs_to_return) {
                  // std::cout << "terminating early" << std::endl;
                  // std::cout << "Median number of successors per expansion = " << median(num_successors_per_expansion) << std::endl;
                  auto stop_time = std::chrono::high_resolution_clock::now();
                  auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
                  pricing_time += (double)nanos/1e9;

                  for (auto const &labels : labels_per_node) {
                    if (labels.size() > max_recorded_labels_per_node) {
                      max_recorded_labels_per_node = labels.size();
                    }
                  }

                  return;
                }
              }
            }
          }

          if (successor_node_idx == num_tw) {
            // Don't push labels onto open whose paths return to depot
            continue;
          }

          // std::cout << "pushing " << successor_node_idx << std::endl << std::endl;
          auto open_push_start_time = std::chrono::high_resolution_clock::now();
          open_list.push(successor_label);
          auto open_push_stop_time = std::chrono::high_resolution_clock::now();
          auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(open_push_stop_time - open_push_start_time).count();
          open_pop_push_time += (double)nanos/1e9;

          /*
          LabelPtr label = successor_label;
          std::vector<long> tmp_tw_seq;
          while (label != nullptr) {
            tmp_tw_seq.push_back(label->node_idx);
            label = label->backpointer;
          }
          std::reverse(tmp_tw_seq.begin(), tmp_tw_seq.end());
          std::cout << "pushed ";
          for (long tw_idx : tmp_tw_seq) {
            std::cout << tw_idx << ", ";
          }
          std::cout << std::endl;
          */
        }
      }
    }

    if (labels_per_node[num_tw].size() == 0) {
      // I used to throw an error here, but now we don't store any labels at the depot with negative reduced cost,
      // so if there really are no tours with negative reduced cost, we may terminate the search without any labels at the depot
      // throw std::runtime_error("Terminated search without label at depot");

      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
      pricing_time += (double)nanos/1e9;

      for (auto const &labels : labels_per_node) {
        if (labels.size() > max_recorded_labels_per_node) {
          max_recorded_labels_per_node = labels.size();
        }
      }
      return;
    }

    // Find cheapest label at depot
    int min_idx_within_labels_at_depot = 0;
    for (int idx_within_labels_at_depot = 1; idx_within_labels_at_depot < labels_per_node[num_tw].size(); ++idx_within_labels_at_depot) {
      if (labels_per_node[num_tw][idx_within_labels_at_depot]->reduced_cost_lb < 
          labels_per_node[num_tw][min_idx_within_labels_at_depot]->reduced_cost_lb) {
        min_idx_within_labels_at_depot = idx_within_labels_at_depot;
      }
    }

    if (labels_per_node[num_tw][min_idx_within_labels_at_depot]->reduced_cost_lb >= -tol) {
      // No solution with negative reduced cost
      if (tw_seqs.size() != 0) {
        throw std::runtime_error("tw_seqs.size() != 0 even though we do not have any labels with negative reduced cost");
      }

      if (cost_lb_per_tw_seq.size() != 0) {
        throw std::runtime_error("cost_lb_per_tw_seq.size() != 0 even though we do not have any labels with negative reduced cost");
      }

      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
      pricing_time += (double)nanos/1e9;

      for (auto const &labels : labels_per_node) {
        if (labels.size() > max_recorded_labels_per_node) {
          max_recorded_labels_per_node = labels.size();
        }
      }

      return;
    }
    // std::cout << "cheapest tour has significantly negative reduced cost " << labels_per_node[num_targets][min_idx_within_labels_at_depot]->reduced_cost_lb << " and unadjusted cost " << unadjusted_solution_cost(0) << std::endl;

    // Backpointer traversal
    LabelPtr label = labels_per_node[num_tw][min_idx_within_labels_at_depot]->backpointer;
    std::vector<long> tw_seq;
    std::vector<int> target_multiplicities(num_targets + 1, 0);
    target_multiplicities[num_targets] = 1; // We returned to the depot
    int highest_multiplicity_target_idx = num_targets;
    while (label->backpointer != nullptr) {
      int target_idx = tw_to_target_ptr(label->node_idx);
      ++target_multiplicities[target_idx];
      if (target_multiplicities[target_idx] > target_multiplicities[highest_multiplicity_target_idx]) {
        highest_multiplicity_target_idx = target_idx;
      }
      tw_seq.push_back(label->node_idx);
      label = label->backpointer;
    }

    if (target_multiplicities[highest_multiplicity_target_idx] == 1) {
      if (return_opt_soln) {
        // We didn't push anything to tw_seqs before, so do so now
        if (tw_seqs.size() != 0) {
          throw std::runtime_error("tw_seqs.size() != 0");
        }
        if (cost_lb_per_tw_seq.size() != 0) {
          throw std::runtime_error("cost_lb_per_tw_seq.size() != 0");
        }
        std::reverse(tw_seq.begin(), tw_seq.end());
        tw_seqs.push_back(Map<VectorXl>(tw_seq.data(), tw_seq.size()));
        cost_lb_per_tw_seq.push_back(labels_per_node[num_tw][min_idx_within_labels_at_depot]->reduced_cost_lb - labels_per_node[num_tw][min_idx_within_labels_at_depot]->accumulated_dual_cost);
        cost_ub_per_tw_seq.push_back(labels_per_node[num_tw][min_idx_within_labels_at_depot]->reduced_cost_ub_per_segment_start(0) - labels_per_node[num_tw][min_idx_within_labels_at_depot]->accumulated_dual_cost);
      } else {
        if (tw_seqs.size() == 0) {
          throw std::runtime_error("tw_seqs.size() == 0");
        }
        if (cost_lb_per_tw_seq.size() == 0) {
          throw std::runtime_error("cost_lb_per_tw_seq.size() == 0");
        }

        if (tw_seqs.size() >= num_tw_seqs_to_return) {
          throw std::runtime_error("tw_seqs.size() >= num_tw_seqs_to_return. Should have returned before now");
        }
      }
      // std::cout << "Median number of successors per expansion = " << median(num_successors_per_expansion) << std::endl;
      auto stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
      pricing_time += (double)nanos/1e9;

      for (auto const &labels : labels_per_node) {
        if (labels.size() > max_recorded_labels_per_node) {
          max_recorded_labels_per_node = labels.size();
        }
      }
      return;
    } else if (target_multiplicities[highest_multiplicity_target_idx] < 1) {
      throw std::runtime_error("Highest target multiplicity in path was computed as " + std::to_string(target_multiplicities[highest_multiplicity_target_idx]) + ", which is < 1");
    }

    // std::cout << "cheapest tour has node " << highest_multiplicity_target_idx << " repeated" << std::endl;

    resource_idx_per_target[highest_multiplicity_target_idx] = num_target_resources;
    ++num_target_resources;
  }
  // std::cout << "num_target_resources = " << num_target_resources << std::endl;

  throw std::runtime_error("Should not reach this return statement");
  return;
}

double PricingSolver::get_successor_generation_time() {
  return successor_generation_time;
}

double PricingSolver::get_sum_of_slowest_thread_successor_generation_times() {
  return sum_of_slowest_thread_successor_generation_times;
}

double PricingSolver::get_dominance_check_before_push_time() {
  return dominance_check_before_push_time;
}

double PricingSolver::get_dominance_filter_time() {
  return dominance_filter_time;
}

double PricingSolver::get_efat_time() {
  return efat_time;
}

double PricingSolver::get_backpointer_traversal_time() {
  return backpointer_traversal_time;
}

double PricingSolver::get_resource_vec_population_time() {
  return resource_vec_population_time;
}

double PricingSolver::get_label_creation_time() {
  return label_creation_time;
}

double PricingSolver::get_labels_per_node_update_time() {
  return labels_per_node_update_time;
}

double PricingSolver::get_bellman_update_time() {
  return bellman_update_time;
}

double PricingSolver::get_open_pop_push_time() {
  return open_pop_push_time;
}

double PricingSolver::get_pricing_time() {
  return pricing_time;
}

int PricingSolver::get_max_recorded_labels_per_node() {
  return max_recorded_labels_per_node;
}

int PricingSolver::get_num_expansions() {
  return num_expansions;
}

int PricingSolver::get_num_labels_pruned_before_accept_via_dominance() {
  return num_labels_pruned_before_accept_via_dominance;
}

int PricingSolver::get_num_labels_filtered_via_dominance() {
  return num_labels_filtered_via_dominance;
}

double PricingSolver::get_initial_cand_successor_pruning_time() {
  return initial_cand_successor_pruning_time;
}

void PricingSolver::set_memory_limit(long max_KiB) {
  memory_limit = max_KiB;
  using_memory_limit = true;
}

void PricingSolver::unset_memory_limit() {
  using_memory_limit = false;
}

bool PricingSolver::get_reached_memory_limit() {
  return reached_memory_limit;
}

long PricingSolver::get_max_memory_used() {
  return max_memory_used;
}

const std::vector<VectorXl>& PricingSolver::get_filtered_seqs() {
  return filtered_seqs;
}

const std::vector<VectorXl>& PricingSolver::get_dominating_seqs() {
  return dominating_seqs;
}

void PricingSolver::add_tour_to_tour_cost_tree(const Ref<const VectorXl> &tw_seq, double cost_ub, const Ref<const VectorXd> &interception_time_seq) {
  TourCostTreeNodePtr ptr = tour_cost_tree;
  for (int seq_idx = 1; seq_idx < tw_seq.size(); ++seq_idx) {
    bool found = false;
    for (int tour_cost_tree_successor_idx = 0; tour_cost_tree_successor_idx < ptr->successors.size(); ++tour_cost_tree_successor_idx) {
      if (ptr->successors[tour_cost_tree_successor_idx]->node_idx == tw_seq[seq_idx]) {
        found = true;
        ptr = ptr->successors[tour_cost_tree_successor_idx];
        break;
      }
    }
    if (!found) {
      double successor_cost_ub = seq_idx == tw_seq.size() - 1 ? cost_ub : std::numeric_limits<double>::quiet_NaN();
      ptr->successors.push_back(std::make_shared<TourCostTreeNode>(tw_seq[seq_idx], successor_cost_ub));
      ptr = ptr->successors.back();
    }
  }

  ptr->interception_time_seq = interception_time_seq;
}
