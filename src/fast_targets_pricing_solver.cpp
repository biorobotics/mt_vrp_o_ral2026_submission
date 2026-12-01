#include "mt_vrp_o/fast_targets_pricing_solver.h"
#include "mt_vrp_o/sort_indexes.h"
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

TourCostTreeNode::TourCostTreeNode(int node_idx, double cost_lb, double cost_ub) : node_idx(node_idx), cost_lb(cost_lb), cost_ub(cost_ub), interception_time_seq(0) {}

FastTargetsPricingSolver::FastTargetsPricingSolver(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool evaluate_tours, std::shared_ptr<MTVG> mtvg) : tw_p0(tw_p0),
                                  tw_vels(tw_vels),
                                  tws(tws),
                                  tw_to_target_ptr(tw_to_target_ptr),
                                  vmax(vmax),
                                  p0(p0),
                                  t0(t0),
                                  num_threads(num_threads),
                                  demand_per_target(demand_per_target),
                                  capacity_per_agent(capacity_per_agent),
                                  min_dist_planner(min_dist_planner),
                                  tw_segmentation(tw_segmentation),
                                  evaluate_tours(evaluate_tours),
                                  mtvg(mtvg) {

  simplify_ub_computation_because_targets_are_slow = false;
  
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

  omp_set_num_threads(num_threads);
  omp_set_max_active_levels(omp_get_supported_active_levels());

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

  if (mtvg != nullptr) {
    const MatrixXd &lfdt_mat = mtvg->get_lfdt_mat();
    lfdt_mat_to_targets = -std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_targets + 1, num_targets + 1);
    for (int target_idx1 = 0; target_idx1 < num_targets + 1; ++target_idx1) {
      for (int target_idx2 = 0; target_idx2 < num_targets + 1; ++target_idx2) {
        if (target_idx1 == target_idx2) {
          continue;
        }
        int num_tw_target1 = target_idx1 == num_targets ? 1 : this->target_to_tw_ptr[target_idx1].size();
        for (int local_tw_idx1 = 0; local_tw_idx1 < num_tw_target1; ++local_tw_idx1) {
          int tw_idx1 = target_idx1 == num_targets ? num_tw : this->target_to_tw_ptr[target_idx1](local_tw_idx1);
          int num_tw_target2 = target_idx2 == num_targets ? 1 : this->target_to_tw_ptr[target_idx2].size();
          for (int local_tw_idx2 = 0; local_tw_idx2 < num_tw_target2; ++local_tw_idx2) {
            int tw_idx2 = target_idx2 == num_targets ? num_tw : this->target_to_tw_ptr[target_idx2](local_tw_idx2);
            lfdt_mat_to_targets(target_idx1, target_idx2) = std::max(lfdt_mat_to_targets(target_idx1, target_idx2), lfdt_mat(tw_idx1, tw_idx2));
          }
        }
      }
    }
  }

  num_nodes = num_targets + 1; // Targets, depot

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

  tour_cost_tree = std::make_shared<TourCostTreeNode>(num_targets, 0., 0.);
  partial_tour_tree = std::make_shared<PartialTourTreeNode>(num_targets, VectorXd::Zero(1), VectorXd::Zero(1), VectorXd::Zero(1));
}

FastTargetsPricingSolver::FastTargetsPricingSolver(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool evaluate_tours) : FastTargetsPricingSolver(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, demand_per_target, capacity_per_agent, min_dist_planner, tw_segmentation, evaluate_tours, nullptr) {
}

void FastTargetsPricingSolver::remove_target_resources() {
  num_target_resources = 0;

  // If resource_idx_per_target[target_idx] == -1, there is no node resource for target_idx.
  // Otherwise, target_idx is associated with resource resource_idx_per_target[target_idx]
  resource_idx_per_target = std::vector(num_targets + 1, -1);
}

void FastTargetsPricingSolver::add_all_target_resources() {
  num_target_resources = num_targets + 1;
  resource_idx_per_target = std::vector(num_targets + 1, -1);
  for (int target_idx = 0; target_idx < num_targets + 1; ++target_idx) {
    resource_idx_per_target[target_idx] = target_idx;
  }
}

void FastTargetsPricingSolver::solve(std::vector<VectorXl> &target_seqs, std::vector<VectorXd> &interception_time_seq_per_target_seq, std::vector<double> &cost_lb_per_target_seq, std::vector<double> &cost_ub_per_target_seq, const Ref<const VectorXd> &rmp_dual_soln, bool return_opt_soln, RowMatrixXbRef_const allowed_edge_mat, int num_target_seqs_to_return, int max_labels_per_node, double time_limit, bool farkas, bool lb_heuristic_pricing, bool ub_heuristic_pricing, bool use_dominance_not_at_depot, bool use_dominance_at_depot, bool use_partial_dominance) {
  omp_set_num_threads(num_threads);
  auto start_time = std::chrono::high_resolution_clock::now();

  std::shared_ptr<TargetWindowSegmentation> tw_segmentation = this->tw_segmentation;
  if (evaluate_tours && tw_segmentation == min_dist_planner->get_refined_tw_segmentation()) {
    tw_segmentation = std::make_shared<TargetWindowSegmentation>(*tw_segmentation);
  }

  const MatrixXd &segment_cost_lb_mat = tw_segmentation->get_cost_lb_mat();
  const MatrixXd &segment_start_cost_mat = tw_segmentation->get_segment_start_cost_mat();
  const MatrixXd &segment_starts = tw_segmentation->get_segment_starts();

  std::vector<double> accumulated_dual_cost_per_target_seq;

  double tol = 1e-4;
  
  while (true) {
    // std::cout << "starting loop" << std::endl;
    std::vector<std::vector<FastTargetLabelPtr>> labels_per_node(num_nodes);
    std::priority_queue<FastTargetLabelPtr, std::vector<FastTargetLabelPtr>, compare_target_label_ptrs> open_list;

    std::vector<bool> target_resource_vec(num_target_resources, false);
    if (mtvg != nullptr) {
      for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
        if (resource_idx_per_target[target_idx] == -1) {
          continue;
        }
        if (t0 > lfdt_mat_to_targets(num_targets, target_idx)) {
          target_resource_vec[resource_idx_per_target[target_idx]] = 1;
        }
      }
    }

    auto open_pop_start_time = std::chrono::high_resolution_clock::now();
    FastTargetLabelPtr initial_label = std::make_shared<FastTargetLabel>(num_targets, nullptr, 0., -rmp_dual_soln(num_targets), target_resource_vec, -rmp_dual_soln(num_targets)*VectorXd::Ones(1), -rmp_dual_soln(num_targets)*VectorXd::Ones(1), partial_tour_tree, t0, num_tw);
    if (use_partial_dominance && use_dominance_at_depot) {
      initial_label->partial_dominance_mask = Matrix<bool, Dynamic, 1>::Zero(1);
    }
    open_list.push(initial_label);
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
      FastTargetLabelPtr pop = open_list.top();
      open_list.pop();
      auto open_pop_stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(open_pop_stop_time - open_pop_start_time).count();
      open_pop_push_time += (double)nanos/1e9;

      if (pop->prune_upon_expansion) {
        continue;
      }

      /*
      FastTargetLabelPtr label = pop;
      std::vector<long> tmp_target_seq;
      while (label != nullptr) {
        tmp_target_seq.push_back(label->node_idx);
        label = label->backpointer;
      }
      std::reverse(tmp_target_seq.begin(), tmp_target_seq.end());
      for (long target_idx : tmp_target_seq) {
        std::cout << target_idx << ", ";
      }
      std::cout << std::endl;
      */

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

        if (successor_node_idx != num_targets && capacity_per_agent - pop_depleted_capacity < demand_per_target(successor_node_idx)) {
          continue;
        }

        if (!allowed_edge_mat(pop->node_idx, successor_node_idx)) {
          continue;
        }

        if (pop->node_idx == num_targets && successor_node_idx == num_targets) {
          // Don't go from depot to depot
          continue;
        }

        if (resource_idx_per_target[successor_node_idx] != -1 && pop->target_resource_vec[resource_idx_per_target[successor_node_idx]]) {
          // Candidate successor node has already been visited
          continue;
        }

        // num_successors_per_expansion.back() += 1;

        candidate_successor_nodes.push_back(successor_node_idx);
      }
      auto initial_cand_successor_pruning_stop_time = std::chrono::high_resolution_clock::now();
      nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(initial_cand_successor_pruning_stop_time - initial_cand_successor_pruning_start_time).count();
      initial_cand_successor_pruning_time += (double)nanos/1e9;

      std::vector<std::vector<FastTargetLabelPtr>> successor_labels_per_thread(num_threads);
      std::vector<std::vector<VectorXd>> successor_interception_time_seqs_per_thread(num_threads);
      std::vector<std::vector<double>> successor_cost_ubs_per_thread(num_threads);
      std::vector<std::vector<double>> successor_cost_lbs_per_thread(num_threads);
      std::vector<std::vector<PartialTourTreeNodePtr>> new_ptt_successors_per_thread(num_threads);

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

      // #pragma omp parallel for 
      for (auto successor_node_idx : candidate_successor_nodes) {
        auto successor_generation_thread_start_time = std::chrono::high_resolution_clock::now();

        double earliest_arrival_time = -std::numeric_limits<double>::infinity();
        int tw_idx_at_earliest_arrival_time = -1;
        if (mtvg != nullptr) {
          auto efat_start_time = std::chrono::high_resolution_clock::now();

          std::vector<double> time_seq;
          std::vector<Vector2d> pos_seq;

          if (successor_node_idx == num_targets) {
            tw_idx_at_earliest_arrival_time = num_tw;
            earliest_arrival_time = mtvg->find_efat(time_seq, pos_seq, pop->earliest_arrival_time, pop->tw_idx_at_earliest_arrival_time, num_tw, true, false);
          } else {
            earliest_arrival_time = std::numeric_limits<double>::infinity();
            for (int local_tw_idx = 0; local_tw_idx < target_to_tw_ptr[successor_node_idx].size(); ++local_tw_idx) {
              tw_idx_at_earliest_arrival_time = target_to_tw_ptr[successor_node_idx](local_tw_idx);
              if (pop->earliest_arrival_time > mtvg->get_lfdt_mat()(pop->tw_idx_at_earliest_arrival_time, tw_idx_at_earliest_arrival_time)) {
                continue;
              }
              earliest_arrival_time = mtvg->find_efat(time_seq, pos_seq, pop->earliest_arrival_time, pop->tw_idx_at_earliest_arrival_time, tw_idx_at_earliest_arrival_time, true, false);
              if (std::isinf(earliest_arrival_time)) {
                throw std::runtime_error("std::isinf(earliest_arrival_time) but pop->earliest_arrival_time <= mtvg->get_lfdt_mat()(pop->tw_idx_at_earliest_arrival_time, tw_idx_at_earliest_arrival_time)");
              }
              break;
            }
          }
          if (std::isinf(earliest_arrival_time)) {
            throw std::runtime_error("earliest_arrival_time should be finite because we prune via LFDT before attempting to compute earliest_arrival_time");
          }
          auto efat_stop_time = std::chrono::high_resolution_clock::now();
          auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(efat_stop_time - efat_start_time).count();
          efat_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
        }


        std::vector<bool> target_resource_vec(num_target_resources, false);

        double accumulated_dual_cost = pop->accumulated_dual_cost - (successor_node_idx == num_targets ? 0. : rmp_dual_soln(successor_node_idx));

        const std::vector<std::vector<int>> &target_to_segment_ptr = tw_segmentation->get_target_to_segment_ptr();
        const VectorXd &segment_end_times = tw_segmentation->get_segment_end_times();
        const std::vector<VectorXd> &segment_traversal_costs_per_target = tw_segmentation->get_segment_traversal_costs_per_target();
        
        auto bellman_update_thread_start_time = std::chrono::high_resolution_clock::now();

        // Lower bound on reduced cost for master problem
        VectorXd reduced_cost_lb_per_segment = std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[successor_node_idx].size());

        // Check if we already computed the bounds for this partial tour
        PartialTourTreeNodePtr ptt_ptr = nullptr;
        for (int ptt_successor_idx = 0; ptt_successor_idx < pop->ptt_ptr->successors.size(); ++ptt_successor_idx) {
          if (pop->ptt_ptr->successors[ptt_successor_idx]->node_idx == successor_node_idx) {
            ptt_ptr = pop->ptt_ptr->successors[ptt_successor_idx];
            break;
          }
        }

        bool ptt_ptr_was_null = ptt_ptr == nullptr;

        if (ptt_ptr_was_null) {
          ptt_ptr = std::make_shared<PartialTourTreeNode>(successor_node_idx,
                                                          std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[successor_node_idx].size()),
                                                          std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[successor_node_idx].size()),
                                                          std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[successor_node_idx].size()));
          new_ptt_successors_per_thread[omp_get_thread_num()].push_back(ptt_ptr);

          for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
            int global_segment_idx = target_to_segment_ptr[successor_node_idx][local_segment_idx];

            // std::cout << "global_segment_idx = " << global_segment_idx << std::endl;
            for (int pop_local_segment_idx = 0; pop_local_segment_idx < target_to_segment_ptr[pop->node_idx].size(); ++pop_local_segment_idx) {
              int pop_global_segment_idx = target_to_segment_ptr[pop->node_idx][pop_local_segment_idx];

              // std::cout << "pop_global_segment_idx = " << pop_global_segment_idx << std::endl;
              double cand_cost_ub_to_start = pop->ptt_ptr->cost_ub_per_segment_start(pop_local_segment_idx) + segment_start_cost_mat(pop_global_segment_idx, global_segment_idx);
              if (cand_cost_ub_to_start < ptt_ptr->cost_ub_per_segment_start(local_segment_idx)) {
                ptt_ptr->cost_ub_per_segment_start(local_segment_idx) = cand_cost_ub_to_start;
              }

              double cand_cost_lb = pop->ptt_ptr->cost_lb_per_segment(pop_local_segment_idx) + segment_cost_lb_mat(pop_global_segment_idx, global_segment_idx);
              if (cand_cost_lb < ptt_ptr->cost_lb_per_segment(local_segment_idx)) {
                ptt_ptr->cost_lb_per_segment(local_segment_idx) = cand_cost_lb;
              }
            }
          }
          ptt_ptr->cost_lb = ptt_ptr->cost_lb_per_segment.minCoeff();
        }

        if (farkas) {
          for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
            if (std::isfinite(ptt_ptr->cost_lb_per_segment(local_segment_idx))) {
              reduced_cost_lb_per_segment(local_segment_idx) = accumulated_dual_cost;
            }
          }
        } else {
          // May be updated later in code if we are at depot
          reduced_cost_lb_per_segment = (ptt_ptr->cost_lb_per_segment.array() + accumulated_dual_cost).matrix();
        }

        if (std::isinf(reduced_cost_lb_per_segment.minCoeff())) {
          auto bellman_update_thread_stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(bellman_update_thread_stop_time - bellman_update_thread_start_time).count();
          bellman_update_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

          auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
          successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
          continue;
        }

        // Upper bound on reduced cost for master problem
        VectorXd reduced_cost_ub_per_segment(0);
        if ((use_dominance_not_at_depot && successor_node_idx != num_targets) || (use_dominance_at_depot && successor_node_idx == num_targets)) {
          reduced_cost_ub_per_segment = std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[successor_node_idx].size());

          if (ptt_ptr_was_null) {
            for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
              int global_segment_idx = target_to_segment_ptr[successor_node_idx][local_segment_idx];

              if (simplify_ub_computation_because_targets_are_slow) {
                ptt_ptr->cost_ub_per_segment(local_segment_idx) = ptt_ptr->cost_ub_per_segment_start(local_segment_idx) + segment_traversal_costs_per_target[successor_node_idx](local_segment_idx);
                continue;
              }

              // std::cout << "global_segment_idx = " << global_segment_idx << std::endl;
              for (int pop_local_segment_idx = 0; pop_local_segment_idx < target_to_segment_ptr[pop->node_idx].size(); ++pop_local_segment_idx) {
                int pop_global_segment_idx = target_to_segment_ptr[pop->node_idx][pop_local_segment_idx];

                double arrival_time_to_start = segment_starts(pop_global_segment_idx, 0) + segment_start_cost_mat(pop_global_segment_idx, global_segment_idx)/vmax;
                double arrival_time_to_end = arrival_time_to_start + segment_traversal_costs_per_target[successor_node_idx](local_segment_idx)/vmax;
                if (arrival_time_to_end > segment_end_times(global_segment_idx)) {
                  continue;
                }

                // std::cout << "pop_global_segment_idx = " << pop_global_segment_idx << std::endl;
                double cand_cost_ub = pop->ptt_ptr->cost_ub_per_segment_start(pop_local_segment_idx) + segment_start_cost_mat(pop_global_segment_idx, global_segment_idx) + segment_traversal_costs_per_target[successor_node_idx](local_segment_idx);
                if (cand_cost_ub < ptt_ptr->cost_ub_per_segment(local_segment_idx)) {
                  ptt_ptr->cost_ub_per_segment(local_segment_idx) = cand_cost_ub;
                }
              }
            }
          }

          if (farkas) {
            for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
              if (std::isfinite(ptt_ptr->cost_ub_per_segment(local_segment_idx))) {
                reduced_cost_ub_per_segment(local_segment_idx) = accumulated_dual_cost;
              }
            }
          } else {
            // May be updated later in code if we are at depot
            reduced_cost_ub_per_segment = (ptt_ptr->cost_ub_per_segment.array() + accumulated_dual_cost).matrix();
          }
        }

        auto bellman_update_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(bellman_update_thread_stop_time - bellman_update_thread_start_time).count();
        bellman_update_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        VectorXd interception_time_seq(0);
        double tour_cost_lb = 0.;
        double tour_cost_ub = std::numeric_limits<double>::infinity();

        if (successor_node_idx == num_targets && reduced_cost_lb_per_segment(0) < -tol) {
          auto backpointer_traversal_thread_start_time = std::chrono::high_resolution_clock::now();
          // Backpointer traversal to get the node sequence
          FastTargetLabelPtr label = pop;
          std::vector<long> target_seq = {successor_node_idx};
          while (label != nullptr) {
            target_seq.push_back(label->node_idx);
            label = label->backpointer;
          }
          std::reverse(target_seq.begin(), target_seq.end());

          auto backpointer_traversal_thread_stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(backpointer_traversal_thread_stop_time - backpointer_traversal_thread_start_time).count();
          backpointer_traversal_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

          // Check if we already computed this tour's cost
          bool already_computed_cost = false;
          TourCostTreeNodePtr ptr = tour_cost_tree;
          for (int seq_idx = 1; seq_idx < target_seq.size(); ++seq_idx) {
            bool found = false;
            for (int tour_cost_tree_successor_idx = 0; tour_cost_tree_successor_idx < ptr->successors.size(); ++tour_cost_tree_successor_idx) {
              if (ptr->successors[tour_cost_tree_successor_idx]->node_idx == target_seq[seq_idx]) {
                found = true;
                ptr = ptr->successors[tour_cost_tree_successor_idx];
                break;
              }
            }
            if (!found) {
              break;
            }
            if (seq_idx == target_seq.size() - 1) {
              already_computed_cost = true;
              tour_cost_lb = ptr->cost_lb;
              tour_cost_ub = ptr->cost_ub;
              interception_time_seq = ptr->interception_time_seq;
            }
          }

          if (!already_computed_cost && evaluate_tours) {
            if (use_dominance_at_depot) {
              bool dominated = false;
              for (auto const &label : labels_per_node[successor_node_idx]) {
                double val1 = lb_heuristic_pricing ? label->reduced_cost_lb_per_segment(0) : label->reduced_cost_ub_per_segment(0);
                double val2 = ub_heuristic_pricing ? reduced_cost_ub_per_segment(0) : reduced_cost_lb_per_segment(0);

                if (val1 <= val2) {
                  dominated = true;
                  break;
                }
              }
              if (dominated) {
                num_dominance_prune_before_accept_per_thread(omp_get_thread_num()) += 1;
                auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
                nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
                successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
                continue;
              }
            }

            Matrix<bool, 1, 1> found_bounded_subopt_soln_or_proved_infeasible;
            std::vector<VectorXd> wp_seq;
            auto stop_time = std::chrono::high_resolution_clock::now();
            nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
            double tour_eval_time_limit = time_limit - ((double)nanos)/1e9;
            Vector2d ub_lb = min_dist_planner->solve_target_seq(wp_seq, Map<VectorXl>(target_seq.data(), target_seq.size()), tour_eval_time_limit, std::numeric_limits<double>::infinity(), found_bounded_subopt_soln_or_proved_infeasible);
            tour_cost_ub = ub_lb(0);
            tour_cost_lb = ub_lb(1);

            if (min_dist_planner->get_subopt_factor() > 1. && !min_dist_planner->get_refine_bounds() && tour_cost_lb < ptt_ptr->cost_lb_per_segment(0)) {
              // It is possible that we run solve_target_seq using wIxG* and the lower bound from wIxG* is worse than the lower bound from segmentation
              tour_cost_lb = ptt_ptr->cost_lb_per_segment(0);
            }

            interception_time_seq.resize(wp_seq.size());
            for (int seq_idx = 0; seq_idx < wp_seq.size(); ++seq_idx) {
              interception_time_seq(seq_idx) = wp_seq[seq_idx](2);
            }

            add_tour_to_tour_cost_tree(Map<VectorXl>(target_seq.data(), target_seq.size()), tour_cost_lb, tour_cost_ub, interception_time_seq);

            already_computed_cost = true;
          }

          if (already_computed_cost) {
            if (std::isinf(tour_cost_ub)) {
              auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
              nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
              successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
              continue;
            }

            if (!farkas) {
              reduced_cost_lb_per_segment(0) = tour_cost_lb + accumulated_dual_cost;
              if (reduced_cost_lb_per_segment(0) >= -tol) {
                // If we are returning to the depot, and the reduced cost >= 0, prune this successor
                auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
                nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
                successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
                continue;
              }
              if (use_dominance_at_depot) {
                reduced_cost_ub_per_segment(0) = tour_cost_ub + accumulated_dual_cost;
              }
            }
          } else {
            tour_cost_lb = ptt_ptr->cost_lb_per_segment(0);

            if (std::isfinite(ptt_ptr->cost_ub_per_segment_start(0))) {
              std::vector<VectorXd> wp_seq;
              tour_cost_ub = min_dist_planner->get_target_seq_cost_ub(wp_seq, Map<VectorXl>(target_seq.data(), target_seq.size()), true, tw_segmentation);
              interception_time_seq.resize(wp_seq.size());
              for (int seq_idx = 0; seq_idx < wp_seq.size(); ++seq_idx) {
                interception_time_seq(seq_idx) = wp_seq[seq_idx](2);
              }
            }

            if (tour_cost_ub <= min_dist_planner->get_subopt_factor()*tour_cost_lb) {
              add_tour_to_tour_cost_tree(Map<VectorXl>(target_seq.data(), target_seq.size()), tour_cost_lb, tour_cost_ub, interception_time_seq);
            }
          }
        } else if (successor_node_idx == num_targets) {
          // If we are returning to the depot, and the reduced cost lower bound >= 0, prune this successor
          auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
          nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
          successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
          continue;
        }

        double depleted_capacity = successor_node_idx == num_targets ? pop->depleted_capacity : pop->depleted_capacity + demand_per_target(successor_node_idx);

        auto resource_vec_population_thread_start_time = std::chrono::high_resolution_clock::now();

        for (int target_resource_idx = 0; target_resource_idx < num_target_resources; ++target_resource_idx) {
          target_resource_vec[target_resource_idx] = pop->target_resource_vec[target_resource_idx];
        }

        if (resource_idx_per_target[successor_node_idx] != -1) {
          target_resource_vec[resource_idx_per_target[successor_node_idx]] = 1;
        }

        // For targets that we cannot visit, set their resource consumption to 1
        for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
          /*
          if (resource_idx_per_target[target_idx] != -1 && capacity_per_agent - depleted_capacity < demand_per_target(target_idx)) {
            target_resource_vec[resource_idx_per_target[target_idx]] = 1;
          }
          */

          if (resource_idx_per_target[target_idx] != -1) {
            if (target_resource_vec[resource_idx_per_target[target_idx]]) {
              continue;
            }
            if (capacity_per_agent - depleted_capacity < demand_per_target(target_idx)) {
              target_resource_vec[resource_idx_per_target[target_idx]] = 1;
              continue;
            }

            if (mtvg != nullptr) {
              if (earliest_arrival_time > lfdt_mat_to_targets(successor_node_idx, target_idx)) {
                target_resource_vec[resource_idx_per_target[target_idx]] = 1;
              }
              continue;
            }

            // Check if some segment that can be reached on the successor target can reach some segment on target_idx. If not, also set target_resource_vec[resource_idx_per_target[target_idx]] = 1

            // Check if we already computed the bounds for this partial tour
            PartialTourTreeNodePtr other_ptt_ptr = nullptr;
            for (int ptt_successor_idx = 0; ptt_successor_idx < ptt_ptr->successors.size(); ++ptt_successor_idx) {
              if (ptt_ptr->successors[ptt_successor_idx]->node_idx == target_idx) {
                other_ptt_ptr = ptt_ptr->successors[ptt_successor_idx];
                break;
              }
            }

            bool reachable = false;

            if (other_ptt_ptr == nullptr) {
              for (int successor_local_segment_idx = 0; !reachable && successor_local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++successor_local_segment_idx) {
                int successor_global_segment_idx = target_to_segment_ptr[successor_node_idx][successor_local_segment_idx];

                if (std::isinf(ptt_ptr->cost_lb_per_segment(successor_local_segment_idx))) {
                  continue;
                }

                for (int local_segment_idx = 0; !reachable && local_segment_idx < target_to_segment_ptr[target_idx].size(); ++local_segment_idx) {
                  int global_segment_idx = target_to_segment_ptr[target_idx][local_segment_idx];

                  if (std::isfinite(segment_cost_lb_mat(successor_global_segment_idx, global_segment_idx))) {
                    reachable = true;
                  }
                }
              }

              if (!reachable) {
                other_ptt_ptr = std::make_shared<PartialTourTreeNode>(target_idx,
                                                                      std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[target_idx].size()),
                                                                      std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[target_idx].size()),
                                                                      std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[target_idx].size()));
                ptt_ptr->successors.push_back(other_ptt_ptr);
              }
            } else {
              reachable = std::isfinite(other_ptt_ptr->cost_lb);
            }

            if (!reachable) {
              target_resource_vec[resource_idx_per_target[target_idx]] = 1;
            }
          }
        }

        auto resource_vec_population_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(resource_vec_population_thread_stop_time - resource_vec_population_thread_start_time).count();
        resource_vec_population_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        auto dominance_check_before_push_start_time = std::chrono::high_resolution_clock::now();

        // Check if candidate successor label is dominated
        bool dominated = false;
        Matrix<bool, Dynamic, 1> partial_dominance_mask(0);
        if ((use_partial_dominance && successor_node_idx != num_targets && use_dominance_not_at_depot) || (use_partial_dominance && successor_node_idx == num_targets && use_dominance_at_depot)) {
          partial_dominance_mask = Matrix<bool, Dynamic, 1>::Zero(target_to_segment_ptr[successor_node_idx].size());
        }

        // std::cout << "checking dominance" << std::endl;
        for (auto const &label : labels_per_node[successor_node_idx]) {
          if (successor_node_idx != num_targets && !use_dominance_not_at_depot) {
            break;
          }

          if (successor_node_idx == num_targets && !use_dominance_at_depot) {
            break;
          }

          bool all_leq = true;

          if (successor_node_idx != num_targets) {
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
            if (lb_heuristic_pricing && ub_heuristic_pricing) {
              for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
                if (use_partial_dominance && partial_dominance_mask(local_segment_idx)) {
                  continue;
                }
                double val1 = label->reduced_cost_lb_per_segment(local_segment_idx);
                double val2 = reduced_cost_lb_per_segment(local_segment_idx);

                bool lb_dominance = val1 <= val2;

                val1 = label->reduced_cost_ub_per_segment(local_segment_idx);
                val2 = reduced_cost_ub_per_segment(local_segment_idx);

                bool ub_dominance = val1 <= val2;

                if (!(lb_dominance || ub_dominance)) {
                  all_leq = false;
                  if (!use_partial_dominance) {
                    // When using partial dominance, results indicate that it's beneficial to have this break here, but then the algorithm seems unnecessarily complicated
                    break;
                  }
                } else if (use_partial_dominance) {
                  partial_dominance_mask(local_segment_idx) = true;
                }
              }
            } else {
              for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
                if (use_partial_dominance && partial_dominance_mask(local_segment_idx)) {
                  continue;
                }
                double val1 = lb_heuristic_pricing ? label->reduced_cost_lb_per_segment(local_segment_idx) : label->reduced_cost_ub_per_segment(local_segment_idx);
                double val2 = ub_heuristic_pricing ? reduced_cost_ub_per_segment(local_segment_idx) : reduced_cost_lb_per_segment(local_segment_idx);

                if (val1 > val2) {
                  all_leq = false;
                  if (!use_partial_dominance) {
                    // When using partial dominance, results indicate that it's beneficial to have this break here, but then the algorithm seems unnecessarily complicated
                    break;
                  }
                } else if (use_partial_dominance) {
                  partial_dominance_mask(local_segment_idx) = true;
                }
              }
            }
          }

          if (all_leq) {
            dominated = true;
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

        FastTargetLabelPtr successor_label = std::make_shared<FastTargetLabel>(successor_node_idx, pop, depleted_capacity, accumulated_dual_cost, target_resource_vec, reduced_cost_lb_per_segment, reduced_cost_ub_per_segment, ptt_ptr, earliest_arrival_time, tw_idx_at_earliest_arrival_time);
        successor_label->partial_dominance_mask = partial_dominance_mask;

        auto label_creation_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(label_creation_thread_stop_time - label_creation_thread_start_time).count();
        label_creation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        std::chrono::time_point<std::chrono::high_resolution_clock> labels_per_node_update_thread_start_time;

        auto dominance_filter_start_time = std::chrono::high_resolution_clock::now();

        std::vector<bool> removal_mask(labels_per_node[successor_node_idx].size(), false);

        // Filter dominated labels at successor node
        // std::cout << "filtering" << std::endl;
        for (int index_within_labels = 0; index_within_labels < labels_per_node[successor_node_idx].size(); ++index_within_labels) {
          if (successor_node_idx != num_targets && !use_dominance_not_at_depot) {
            break;
          }

          if (successor_node_idx == num_targets && !use_dominance_at_depot) {
            break;
          }

          FastTargetLabelPtr label = labels_per_node[successor_node_idx][index_within_labels];
          bool all_leq = true;

          if (successor_node_idx != num_targets) {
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
            if (lb_heuristic_pricing && ub_heuristic_pricing) {
              for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
                if (use_partial_dominance && label->partial_dominance_mask(local_segment_idx)) {
                  continue;
                }
                double val1 = reduced_cost_lb_per_segment(local_segment_idx);
                double val2 = label->reduced_cost_lb_per_segment(local_segment_idx);

                bool lb_dominance = val1 <= val2;

                val1 = reduced_cost_ub_per_segment(local_segment_idx);
                val2 = label->reduced_cost_ub_per_segment(local_segment_idx);

                bool ub_dominance = val1 <= val2;

                if (!(lb_dominance || ub_dominance)) {
                  all_leq = false;
                  if (!use_partial_dominance) {
                    // When using partial dominance, results indicate that it's beneficial to have this break here, but then the algorithm seems unnecessarily complicated
                    break;
                  }
                } else if (use_partial_dominance) {
                  label->partial_dominance_mask(local_segment_idx) = true;
                }
              }
            } else {
              for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
                if (use_partial_dominance && label->partial_dominance_mask(local_segment_idx)) {
                  continue;
                }
                double val1 = lb_heuristic_pricing ? reduced_cost_lb_per_segment(local_segment_idx) : reduced_cost_ub_per_segment(local_segment_idx);
                double val2 = ub_heuristic_pricing ? label->reduced_cost_ub_per_segment(local_segment_idx) : label->reduced_cost_lb_per_segment(local_segment_idx);

                if (val1 > val2) {
                  all_leq = false;
                  if (!use_partial_dominance) {
                    // When using partial dominance, results indicate that it's beneficial to have this break here, but then the algorithm seems unnecessarily complicated
                    break;
                  }
                } else if (use_partial_dominance) {
                  label->partial_dominance_mask(local_segment_idx) = true;
                }
              }
            }
          }

          if (all_leq) {
            num_dominance_filter_per_thread(omp_get_thread_num()) += 1;
            removal_mask[index_within_labels] = true;
            label->prune_upon_expansion = true;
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
          std::vector<FastTargetLabelPtr> reordered_labels(max_labels_per_node);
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
        successor_cost_ubs_per_thread[omp_get_thread_num()].push_back(tour_cost_ub);
        successor_cost_lbs_per_thread[omp_get_thread_num()].push_back(tour_cost_lb);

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
      backpointer_traversal_time += backpointer_traversal_time_per_thread(max_idx);
      resource_vec_population_time += resource_vec_population_time_per_thread(max_idx);
      label_creation_time += label_creation_time_per_thread(max_idx);
      labels_per_node_update_time += labels_per_node_update_time_per_thread(max_idx);
      bellman_update_time += bellman_update_time_per_thread(max_idx);

      num_labels_pruned_before_accept_via_dominance += num_dominance_prune_before_accept_per_thread.sum();
      num_labels_filtered_via_dominance += num_dominance_filter_per_thread.sum();

      for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
        for (PartialTourTreeNodePtr ptt_ptr : new_ptt_successors_per_thread[thread_idx]) {
          pop->ptt_ptr->successors.push_back(ptt_ptr);
        }
        for (int successor_label_idx = 0; successor_label_idx < successor_labels_per_thread[thread_idx].size(); ++successor_label_idx) {
          FastTargetLabelPtr successor_label = successor_labels_per_thread[thread_idx][successor_label_idx];
          int successor_node_idx = successor_label->node_idx;
          if (successor_node_idx == num_targets &&
              (successor_label->reduced_cost_lb < -tol && !return_opt_soln)) {
            bool elementary = true;

            // Backpointer traversal to make sure label represents an elementary path
            FastTargetLabelPtr label = pop;
            std::vector<long> target_seq;
            std::vector<bool> visited_target_mask(num_targets + 1, false);
            visited_target_mask[num_targets] = 1; // We returned to the depot
            while (label->backpointer != nullptr) {
              if (visited_target_mask[label->node_idx]) {
                elementary = false;
                break;
              }
              visited_target_mask[label->node_idx] = true;
              target_seq.push_back(label->node_idx);
              label = label->backpointer;
            }

            if (elementary) {
              std::reverse(target_seq.begin(), target_seq.end());
              if (successor_label->reduced_cost_lb < -tol && !return_opt_soln) {
                target_seqs.push_back(Map<VectorXl>(target_seq.data(), target_seq.size()));
                interception_time_seq_per_target_seq.push_back(successor_interception_time_seqs_per_thread[thread_idx][successor_label_idx]);

                cost_lb_per_target_seq.push_back(successor_cost_lbs_per_thread[thread_idx][successor_label_idx]);
                cost_ub_per_target_seq.push_back(successor_cost_ubs_per_thread[thread_idx][successor_label_idx]);

                if (target_seqs.size() == num_target_seqs_to_return) {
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

          if (successor_node_idx == num_targets) {
            // Don't push labels onto open whose paths return to depot
            continue;
          }

          // std::cout << "pushing " << successor_node_idx << std::endl << std::endl;
          auto open_push_start_time = std::chrono::high_resolution_clock::now();
          open_list.push(successor_label);
          auto open_push_stop_time = std::chrono::high_resolution_clock::now();
          auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(open_push_stop_time - open_push_start_time).count();
          open_pop_push_time += (double)nanos/1e9;
        }
      }
    }

    if (labels_per_node[num_targets].size() == 0) {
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
    for (int idx_within_labels_at_depot = 1; idx_within_labels_at_depot < labels_per_node[num_targets].size(); ++idx_within_labels_at_depot) {
      if (labels_per_node[num_targets][idx_within_labels_at_depot]->reduced_cost_lb < 
          labels_per_node[num_targets][min_idx_within_labels_at_depot]->reduced_cost_lb) {
        min_idx_within_labels_at_depot = idx_within_labels_at_depot;
      }
    }

    if (labels_per_node[num_targets][min_idx_within_labels_at_depot]->reduced_cost_lb >= -tol) {
      throw std::runtime_error("Cheapest label at depot should have reduced cost lb < tol, or we would not kept this label.");
    }
    // std::cout << "cheapest tour has significantly negative reduced cost " << labels_per_node[num_targets][min_idx_within_labels_at_depot]->reduced_cost_lb << " and unadjusted cost " << unadjusted_solution_cost(0) << std::endl;

    // Backpointer traversal
    FastTargetLabelPtr label = labels_per_node[num_targets][min_idx_within_labels_at_depot]->backpointer;
    std::vector<long> target_seq;
    std::vector<int> target_multiplicities(num_targets + 1, 0);
    target_multiplicities[num_targets] = 1; // We returned to the depot
    int highest_multiplicity_target_idx = num_targets;
    while (label->backpointer != nullptr) {
      ++target_multiplicities[label->node_idx];
      if (target_multiplicities[label->node_idx] > target_multiplicities[highest_multiplicity_target_idx]) {
        highest_multiplicity_target_idx = label->node_idx;
      }
      target_seq.push_back(label->node_idx);
      label = label->backpointer;
    }

    if (target_multiplicities[highest_multiplicity_target_idx] == 1) {
      if (return_opt_soln) {
        // We didn't push anything to target_seqs before, so do so now
        throw std::runtime_error("Did not implement this case");
      } else {
        if (target_seqs.size() == 0) {
          throw std::runtime_error("target_seqs.size() == 0");
        }
        if (cost_lb_per_target_seq.size() == 0) {
          throw std::runtime_error("cost_lb_per_target_seq.size() == 0");
        }

        if (target_seqs.size() >= num_target_seqs_to_return) {
          throw std::runtime_error("target_seqs.size() >= num_target_seqs_to_return. Should have returned before now");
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

    std::cout << "cheapest tour has node " << highest_multiplicity_target_idx << " repeated" << std::endl;

    if (!return_opt_soln && target_seqs.size()) {
      std::cout << "We are returning whatever elementary target sequences we found" << std::endl;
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

    resource_idx_per_target[highest_multiplicity_target_idx] = num_target_resources;
    ++num_target_resources;
  }
  // std::cout << "num_target_resources = " << num_target_resources << std::endl;

  throw std::runtime_error("Should not reach this return statement");
  return;
}

double FastTargetsPricingSolver::get_successor_generation_time() {
  return successor_generation_time;
}

double FastTargetsPricingSolver::get_sum_of_slowest_thread_successor_generation_times() {
  return sum_of_slowest_thread_successor_generation_times;
}

double FastTargetsPricingSolver::get_dominance_check_before_push_time() {
  return dominance_check_before_push_time;
}

double FastTargetsPricingSolver::get_dominance_filter_time() {
  return dominance_filter_time;
}

double FastTargetsPricingSolver::get_efat_time() {
  return efat_time;
}

double FastTargetsPricingSolver::get_backpointer_traversal_time() {
  return backpointer_traversal_time;
}

double FastTargetsPricingSolver::get_resource_vec_population_time() {
  return resource_vec_population_time;
}

double FastTargetsPricingSolver::get_label_creation_time() {
  return label_creation_time;
}

double FastTargetsPricingSolver::get_labels_per_node_update_time() {
  return labels_per_node_update_time;
}

double FastTargetsPricingSolver::get_bellman_update_time() {
  return bellman_update_time;
}

double FastTargetsPricingSolver::get_open_pop_push_time() {
  return open_pop_push_time;
}

double FastTargetsPricingSolver::get_pricing_time() {
  return pricing_time;
}

int FastTargetsPricingSolver::get_max_recorded_labels_per_node() {
  return max_recorded_labels_per_node;
}

int FastTargetsPricingSolver::get_num_expansions() {
  return num_expansions;
}

int FastTargetsPricingSolver::get_num_labels_pruned_before_accept_via_dominance() {
  return num_labels_pruned_before_accept_via_dominance;
}

int FastTargetsPricingSolver::get_num_labels_filtered_via_dominance() {
  return num_labels_filtered_via_dominance;
}

double FastTargetsPricingSolver::get_initial_cand_successor_pruning_time() {
  return initial_cand_successor_pruning_time;
}

void FastTargetsPricingSolver::set_memory_limit(long max_KiB) {
  memory_limit = max_KiB;
  using_memory_limit = true;
}

void FastTargetsPricingSolver::unset_memory_limit() {
  using_memory_limit = false;
}

bool FastTargetsPricingSolver::get_reached_memory_limit() {
  return reached_memory_limit;
}

long FastTargetsPricingSolver::get_max_memory_used() {
  return max_memory_used;
}

void FastTargetsPricingSolver::add_tour_to_tour_cost_tree(const Ref<const VectorXl> &target_seq, double cost_lb, double cost_ub, const Ref<const VectorXd> &interception_time_seq) {
  TourCostTreeNodePtr ptr = tour_cost_tree;
  for (int seq_idx = 1; seq_idx < target_seq.size(); ++seq_idx) {
    bool found = false;
    for (int tour_cost_tree_successor_idx = 0; tour_cost_tree_successor_idx < ptr->successors.size(); ++tour_cost_tree_successor_idx) {
      if (ptr->successors[tour_cost_tree_successor_idx]->node_idx == target_seq[seq_idx]) {
        found = true;
        ptr = ptr->successors[tour_cost_tree_successor_idx];
        break;
      }
    }
    if (!found) {
      ptr->successors.push_back(std::make_shared<TourCostTreeNode>(target_seq[seq_idx], std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()));
      ptr = ptr->successors.back();
    }
  }

  ptr->cost_lb = cost_lb;
  ptr->cost_ub = cost_ub;
  ptr->interception_time_seq = interception_time_seq;
}

void FastTargetsPricingSolver::set_simplify_ub_computation_because_targets_are_slow(bool simplify_ub_computation_because_targets_are_slow) {
  this->simplify_ub_computation_because_targets_are_slow = simplify_ub_computation_because_targets_are_slow;
}
