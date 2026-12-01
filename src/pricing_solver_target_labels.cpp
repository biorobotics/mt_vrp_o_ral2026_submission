#include "mt_vrp_o/pricing_solver_target_labels.h"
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

PricingSolverTargetLabels::PricingSolverTargetLabels(const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const RowMatrixXd> &tws, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, double vmax, const Ref<const Vector2d> &p0, double t0, int num_threads, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MTVG> mtvg, std::shared_ptr<MinDistMTSeqPlannerBoxGCS> min_dist_planner, std::shared_ptr<TargetWindowSegmentation> tw_segmentation, bool use_dominance_not_at_depot, bool evaluate_tours) : tw_p0(tw_p0),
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
                                      tw_segmentation(tw_segmentation),
                                      use_dominance_not_at_depot(use_dominance_not_at_depot),
                                      evaluate_tours(evaluate_tours) {
  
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

  tour_cost_tree = std::make_shared<TourCostTreeNode>(num_targets, 0.);
}

void PricingSolverTargetLabels::remove_target_resources() {
  num_target_resources = 0;

  // If resource_idx_per_target[target_idx] == -1, there is no node resource for target_idx.
  // Otherwise, target_idx is associated with resource resource_idx_per_target[target_idx]
  resource_idx_per_target = std::vector(num_targets + 1, -1);
}

void PricingSolverTargetLabels::add_all_target_resources() {
  num_target_resources = num_targets + 1;
  resource_idx_per_target = std::vector(num_targets + 1, -1);
  for (int target_idx = 0; target_idx < num_targets + 1; ++target_idx) {
    resource_idx_per_target[target_idx] = target_idx;
  }
}

void PricingSolverTargetLabels::solve(std::vector<VectorXl> &target_seqs, std::vector<VectorXd> &interception_time_seq_per_target_seq, std::vector<double> &cost_lb_per_target_seq, std::vector<double> &cost_ub_per_target_seq, const Ref<const VectorXd> &rmp_dual_soln, bool return_opt_soln, RowMatrixXbRef_const allowed_edge_mat, int num_target_seqs_to_return, int max_labels_per_node, double time_limit) {
  throw std::runtime_error("I still have to fix up the dominance checks");
  omp_set_num_threads(num_threads);
  auto start_time = std::chrono::high_resolution_clock::now();

  std::shared_ptr<TargetWindowSegmentation> tw_segmentation = this->tw_segmentation;
  if (evaluate_tours && tw_segmentation == min_dist_planner->get_refined_tw_segmentation()) {
    tw_segmentation = std::make_shared<TargetWindowSegmentation>(*tw_segmentation);
  }

  const MatrixXd &segment_cost_lb_mat = tw_segmentation->get_cost_lb_mat();
  const MatrixXd &segment_start_cost_mat = tw_segmentation->get_segment_start_cost_mat();
  const MatrixXd &segment_starts = tw_segmentation->get_segment_starts();

  double tol = 1e-4;
  
  while (true) {
    // std::cout << "starting loop" << std::endl;
    std::vector<std::vector<TargetLabelPtr>> labels_per_node(num_nodes);
    std::priority_queue<TargetLabelPtr, std::vector<TargetLabelPtr>, compare_target_label_ptrs> open_list;

    std::vector<bool> target_resource_vec(num_target_resources, false);

    auto open_pop_start_time = std::chrono::high_resolution_clock::now();
    open_list.push(std::make_shared<TargetLabel>(num_targets, num_tw, nullptr, t0, 0., -rmp_dual_soln(num_targets), target_resource_vec, -rmp_dual_soln(num_targets)*VectorXd::Ones(1), -rmp_dual_soln(num_targets)*VectorXd::Ones(1), -rmp_dual_soln(num_targets)*VectorXd::Ones(1), 0.));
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
      TargetLabelPtr pop = open_list.top();
      open_list.pop();
      auto open_pop_stop_time = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(open_pop_stop_time - open_pop_start_time).count();
      open_pop_push_time += (double)nanos/1e9;

      if (pop->prune_upon_expansion) {
        continue;
      }

      /*
      TargetLabelPtr label = pop;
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

      double pop_earliest_arrival_time = pop->arrival_time_lb;
      Vector2d pop_pos_at_earliest_arrival_time = p0;
      if (pop->node_idx != num_targets) {
        pop_pos_at_earliest_arrival_time = tw_p0.row(pop->tw_idx_at_earliest_arrival_time).transpose() + tw_vels.row(pop->tw_idx_at_earliest_arrival_time).transpose()*pop_earliest_arrival_time;
      }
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

      std::vector<std::vector<TargetLabelPtr>> successor_labels_per_thread(num_threads);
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

        auto efat_start_time = std::chrono::high_resolution_clock::now();

        std::vector<bool> target_resource_vec(num_target_resources, false);

        int tw_idx_for_arrival_time_lb;
        double arrival_time_lb = std::numeric_limits<double>::infinity();
        double min_time_dist;
        std::vector<double> time_seq;
        std::vector<Vector2d> pos_seq;

        if (successor_node_idx == num_targets) {
          tw_idx_for_arrival_time_lb = num_tw;
          arrival_time_lb = mtvg->find_efat(time_seq, pos_seq, pop_earliest_arrival_time, pop->tw_idx_at_earliest_arrival_time, num_tw, true, false);
          min_time_dist = pop->min_time_dist + mtvg->get_efat_dist(pop_earliest_arrival_time, pop->tw_idx_at_earliest_arrival_time, num_tw);
        } else {
          for (int local_tw_idx = 0; local_tw_idx < target_to_tw_ptr[successor_node_idx].size(); ++local_tw_idx) {
            tw_idx_for_arrival_time_lb = target_to_tw_ptr[successor_node_idx](local_tw_idx);
            if (pop_earliest_arrival_time > mtvg->get_lfdt_mat()(pop->tw_idx_at_earliest_arrival_time, tw_idx_for_arrival_time_lb)) {
              continue;
            }
            arrival_time_lb = mtvg->find_efat(time_seq, pos_seq, pop_earliest_arrival_time, pop->tw_idx_at_earliest_arrival_time, tw_idx_for_arrival_time_lb, true, false);
            if (std::isinf(arrival_time_lb)) {
              throw std::runtime_error("std::isinf(arrival_time_lb) but pop_earliest_arrival_time <= mtvg->get_lfdt_mat()(pop->tw_idx_at_earliest_arrival_time, tw_idx_for_arrival_time_lb)");
            }
            min_time_dist = pop->min_time_dist + mtvg->get_efat_dist(pop_earliest_arrival_time, pop->tw_idx_at_earliest_arrival_time, tw_idx_for_arrival_time_lb);
            break;
          }
        }
        if (std::isinf(arrival_time_lb)) {
          throw std::runtime_error("arrival_time_lb should be finite because we prune via LFDT before attempting to compute arrival_time_lb");
        }
        auto efat_stop_time = std::chrono::high_resolution_clock::now();
        auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(efat_stop_time - efat_start_time).count();
        efat_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        double accumulated_dual_cost = pop->accumulated_dual_cost - (successor_node_idx == num_targets ? 0. : rmp_dual_soln(successor_node_idx));

        const std::vector<std::vector<int>> &target_to_segment_ptr = tw_segmentation->get_target_to_segment_ptr();
        const VectorXd &segment_end_times = tw_segmentation->get_segment_end_times();
        
        auto bellman_update_thread_start_time = std::chrono::high_resolution_clock::now();
        VectorXd reduced_cost_ub_per_segment_start = std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[successor_node_idx].size());
        VectorXd reduced_cost_lb_per_segment = std::numeric_limits<double>::infinity()*VectorXd::Ones(target_to_segment_ptr[successor_node_idx].size());

        for (int local_segment_idx = 0; local_segment_idx < reduced_cost_lb_per_segment.size(); ++local_segment_idx) {
          int global_segment_idx = target_to_segment_ptr[successor_node_idx][local_segment_idx];

          // We can't reach this segment
          if (segment_end_times(global_segment_idx) < arrival_time_lb) {
            continue;
          }

          // Uncomment to use EFAT-based strengthening
          if (successor_node_idx == num_targets) {
            reduced_cost_ub_per_segment_start(local_segment_idx) = min_time_dist + pop->accumulated_dual_cost;
          } else {
            if (tw_segmentation->get_segment_starts()(global_segment_idx, 0) >= arrival_time_lb) {
              double follow_dist = 0.;
              for (int local_segment_idx2 = 0; local_segment_idx2 < local_segment_idx; ++local_segment_idx2) {
                int global_segment_idx2 = target_to_segment_ptr[successor_node_idx][local_segment_idx2];
                double start_time2 = tw_segmentation->get_segment_starts()(global_segment_idx2, 0);
                double end_time2 = tw_segmentation->get_segment_end_times()(global_segment_idx2);
                if (end_time2 < arrival_time_lb) {
                  continue;
                }
                if (start_time2 <= arrival_time_lb && arrival_time_lb <= end_time2) {
                  follow_dist += (end_time2 - arrival_time_lb)/(end_time2 - start_time2)*tw_segmentation->get_segment_traversal_costs_per_target()[successor_node_idx](local_segment_idx2);
                } else {
                  follow_dist += tw_segmentation->get_segment_traversal_costs_per_target()[successor_node_idx](local_segment_idx2);
                }
              }
              reduced_cost_ub_per_segment_start(local_segment_idx) = min_time_dist + follow_dist + pop->accumulated_dual_cost;
            }
          }

          // std::cout << "global_segment_idx = " << global_segment_idx << std::endl;
          for (int pop_local_segment_idx = 0; pop_local_segment_idx < pop->reduced_cost_lb_per_segment.size(); ++pop_local_segment_idx) {
            int pop_global_segment_idx = target_to_segment_ptr[pop->node_idx][pop_local_segment_idx];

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
        if (successor_node_idx != num_targets) {
          reduced_cost_ub_per_segment_start.array() -= rmp_dual_soln(successor_node_idx);
          reduced_cost_lb_per_segment.array() -= rmp_dual_soln(successor_node_idx);
        }

        auto bellman_update_thread_stop_time = std::chrono::high_resolution_clock::now();
        nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(bellman_update_thread_stop_time - bellman_update_thread_start_time).count();
        bellman_update_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;

        const std::vector<VectorXd> &segment_traversal_costs_per_target = tw_segmentation->get_segment_traversal_costs_per_target();
        VectorXd reduced_cost_ub_per_segment = reduced_cost_ub_per_segment_start + segment_traversal_costs_per_target[successor_node_idx];

        VectorXd interception_time_seq(0);

        double reduced_cost_lb = reduced_cost_lb_per_segment.minCoeff();
        if (successor_node_idx == num_targets && reduced_cost_lb < -tol) {
          auto backpointer_traversal_thread_start_time = std::chrono::high_resolution_clock::now();
          // Backpointer traversal to get the node sequence
          TargetLabelPtr label = pop;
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
          double tour_cost_ub = std::numeric_limits<double>::infinity();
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
              tour_cost_ub = ptr->cost_ub;
              interception_time_seq = ptr->interception_time_seq;
            }
          }

          if (!already_computed_cost && evaluate_tours) {
            if (labels_per_node[num_targets].size()) {
              if (labels_per_node[num_targets].size() != 1) {
                throw std::runtime_error("labels_per_node[num_targets].size() != 1");
              }
              // Before evaluating tour, check if reduced_cost_lb of existing label at depot <= lower bound for this candidate successor label.
              // Note that we set reduced_cost_lb to the actual cost for labels at depot.
              // Also note that there is at most one label at the depot when we compute actual tour costs.
              if (labels_per_node[num_targets][0]->reduced_cost_lb <= reduced_cost_lb) {
                auto successor_generation_thread_stop_time = std::chrono::high_resolution_clock::now();
                nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(successor_generation_thread_stop_time - successor_generation_thread_start_time).count();
                successor_generation_time_per_thread(omp_get_thread_num()) += (double)nanos/1e9;
                continue;
              }
            }

            Matrix<bool, 1, 1> found_bounded_subopt_soln;
            std::vector<VectorXd> wp_seq;
            auto stop_time = std::chrono::high_resolution_clock::now();
            nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count();
            double tour_eval_time_limit = time_limit - ((double)nanos)/1e9;
            Vector2d ub_lb = min_dist_planner->solve_target_seq(wp_seq, Map<VectorXl>(target_seq.data(), target_seq.size()), tour_eval_time_limit, std::numeric_limits<double>::infinity(), found_bounded_subopt_soln);
            double tour_cost_ub = ub_lb(0);

            interception_time_seq.resize(wp_seq.size());
            for (int seq_idx = 0; seq_idx < wp_seq.size(); ++seq_idx) {
              interception_time_seq(seq_idx) = wp_seq[seq_idx](2);
            }

            add_tour_to_tour_cost_tree(Map<VectorXl>(target_seq.data(), target_seq.size()), tour_cost_ub, interception_time_seq);

            already_computed_cost = true;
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
            if (std::isfinite(reduced_cost_ub_per_segment_start(0))) {
              // Get the interception time sequence associated with the upper bound
              std::vector<double> interception_time_vec;
              auto backpointer_traversal_thread_start_time = std::chrono::high_resolution_clock::now();

              int cur_local_segment_idx = 0;
              int cur_global_segment_idx = target_to_segment_ptr[num_targets][0];
              int cur_node_idx = num_targets;
              VectorXd cur_reduced_cost_ub_per_segment_start = reduced_cost_ub_per_segment_start;

              bool use_efat_wps = false;

              // Backpointer traversal to get the interception time sequence
              TargetLabelPtr prev_label = pop;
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
                  for (int prev_local_segment_idx = 0; prev_local_segment_idx < target_to_segment_ptr[prev_label->node_idx].size(); ++prev_local_segment_idx) {
                    int prev_global_segment_idx = target_to_segment_ptr[prev_label->node_idx][prev_local_segment_idx];
                    double cand_ub = prev_label->reduced_cost_ub_per_segment_start(prev_local_segment_idx) + segment_start_cost_mat(prev_global_segment_idx, cur_global_segment_idx);
                    if (prev_label != pop) {
                      cand_ub -= rmp_dual_soln(cur_node_idx);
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
          if (successor_node_idx != num_targets && !use_dominance_not_at_depot) {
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
            for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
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

        TargetLabelPtr successor_label = std::make_shared<TargetLabel>(successor_node_idx, tw_idx_for_arrival_time_lb, pop, arrival_time_lb, depleted_capacity, accumulated_dual_cost, target_resource_vec, reduced_cost_ub_per_segment_start, reduced_cost_lb_per_segment, reduced_cost_ub_per_segment, min_time_dist);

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

          const TargetLabelPtr &label = labels_per_node[successor_node_idx][index_within_labels];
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
            for (int local_segment_idx = 0; local_segment_idx < target_to_segment_ptr[successor_node_idx].size(); ++local_segment_idx) {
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
          std::vector<TargetLabelPtr> reordered_labels(max_labels_per_node);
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
          TargetLabelPtr successor_label = successor_labels_per_thread[thread_idx][successor_label_idx];
          int successor_node_idx = successor_label->node_idx;
          if (successor_node_idx == num_targets &&
              (successor_label->reduced_cost_lb < -tol && !return_opt_soln)) {
            bool elementary = true;

            // Backpointer traversal to make sure label represents an elementary path
            TargetLabelPtr label = pop;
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
                cost_lb_per_target_seq.push_back(successor_label->reduced_cost_lb - successor_label->accumulated_dual_cost);
                cost_ub_per_target_seq.push_back(successor_label->reduced_cost_ub_per_segment_start(0) - successor_label->accumulated_dual_cost);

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
      // No solution with negative reduced cost
      if (target_seqs.size() != 0) {
        throw std::runtime_error("target_seqs.size() != 0 even though we do not have any labels with negative reduced cost");
      }

      if (cost_lb_per_target_seq.size() != 0) {
        throw std::runtime_error("cost_lb_per_target_seq.size() != 0 even though we do not have any labels with negative reduced cost");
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
    TargetLabelPtr label = labels_per_node[num_targets][min_idx_within_labels_at_depot]->backpointer;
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
        // We didn't push anything to tw_seqs before, so do so now
        if (target_seqs.size() != 0) {
          throw std::runtime_error("target_seqs.size() != 0");
        }
        if (cost_lb_per_target_seq.size() != 0) {
          throw std::runtime_error("cost_lb_per_target_seq.size() != 0");
        }
        std::reverse(target_seq.begin(), target_seq.end());
        target_seqs.push_back(Map<VectorXl>(target_seq.data(), target_seq.size()));
        cost_lb_per_target_seq.push_back(labels_per_node[num_targets][min_idx_within_labels_at_depot]->reduced_cost_lb - labels_per_node[num_targets][min_idx_within_labels_at_depot]->accumulated_dual_cost);
        cost_ub_per_target_seq.push_back(labels_per_node[num_targets][min_idx_within_labels_at_depot]->reduced_cost_ub_per_segment_start(0) - labels_per_node[num_targets][min_idx_within_labels_at_depot]->accumulated_dual_cost);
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

    // std::cout << "cheapest tour has node " << highest_multiplicity_target_idx << " repeated" << std::endl;

    resource_idx_per_target[highest_multiplicity_target_idx] = num_target_resources;
    ++num_target_resources;
  }
  // std::cout << "num_target_resources = " << num_target_resources << std::endl;

  throw std::runtime_error("Should not reach this return statement");
  return;
}

double PricingSolverTargetLabels::get_successor_generation_time() {
  return successor_generation_time;
}

double PricingSolverTargetLabels::get_sum_of_slowest_thread_successor_generation_times() {
  return sum_of_slowest_thread_successor_generation_times;
}

double PricingSolverTargetLabels::get_dominance_check_before_push_time() {
  return dominance_check_before_push_time;
}

double PricingSolverTargetLabels::get_dominance_filter_time() {
  return dominance_filter_time;
}

double PricingSolverTargetLabels::get_efat_time() {
  return efat_time;
}

double PricingSolverTargetLabels::get_backpointer_traversal_time() {
  return backpointer_traversal_time;
}

double PricingSolverTargetLabels::get_resource_vec_population_time() {
  return resource_vec_population_time;
}

double PricingSolverTargetLabels::get_label_creation_time() {
  return label_creation_time;
}

double PricingSolverTargetLabels::get_labels_per_node_update_time() {
  return labels_per_node_update_time;
}

double PricingSolverTargetLabels::get_bellman_update_time() {
  return bellman_update_time;
}

double PricingSolverTargetLabels::get_open_pop_push_time() {
  return open_pop_push_time;
}

double PricingSolverTargetLabels::get_pricing_time() {
  return pricing_time;
}

int PricingSolverTargetLabels::get_max_recorded_labels_per_node() {
  return max_recorded_labels_per_node;
}

int PricingSolverTargetLabels::get_num_expansions() {
  return num_expansions;
}

int PricingSolverTargetLabels::get_num_labels_pruned_before_accept_via_dominance() {
  return num_labels_pruned_before_accept_via_dominance;
}

int PricingSolverTargetLabels::get_num_labels_filtered_via_dominance() {
  return num_labels_filtered_via_dominance;
}

double PricingSolverTargetLabels::get_initial_cand_successor_pruning_time() {
  return initial_cand_successor_pruning_time;
}

void PricingSolverTargetLabels::set_memory_limit(long max_KiB) {
  memory_limit = max_KiB;
  using_memory_limit = true;
}

void PricingSolverTargetLabels::unset_memory_limit() {
  using_memory_limit = false;
}

bool PricingSolverTargetLabels::get_reached_memory_limit() {
  return reached_memory_limit;
}

long PricingSolverTargetLabels::get_max_memory_used() {
  return max_memory_used;
}

void PricingSolverTargetLabels::add_tour_to_tour_cost_tree(const Ref<const VectorXl> &target_seq, double cost_ub, const Ref<const VectorXd> &interception_time_seq) {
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
      double successor_cost_ub = seq_idx == target_seq.size() - 1 ? cost_ub : std::numeric_limits<double>::quiet_NaN();
      ptr->successors.push_back(std::make_shared<TourCostTreeNode>(target_seq[seq_idx], successor_cost_ub));
      ptr = ptr->successors.back();
    }
  }

  ptr->interception_time_seq = interception_time_seq;
}

