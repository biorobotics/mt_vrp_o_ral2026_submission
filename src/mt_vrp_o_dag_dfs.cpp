#include "mt_vrp_o/mt_vrp_o_dag_dfs.h"

double sft_linear(Ref<Vector2d> next_pos, const Ref<const Vector2d> &pos, double t, double tw_start, double tw_end, double vmax, const Ref<const Vector2d> &target_p0, const Ref<const Vector2d> &target_vel) {
  // Feasibility check
  Vector2d pos_at_end = target_p0 + target_vel*tw_end;
  double travel_time = (pos_at_end - pos).norm()/vmax;
  double time_reach_end = t + travel_time;
  if (time_reach_end > tw_end) {
    // Infeasible
    return std::numeric_limits<double>::infinity();
  }

  // Special case check
  Vector2d pos_at_start = target_p0 + target_vel*tw_start;
  travel_time = (pos_at_start - pos).norm()/vmax;
  double time_reach_start = t + travel_time;
  if (time_reach_start <= tw_start) {
    // Min-time is at the beginning of the segment
    next_pos = pos_at_start;
    return tw_start - t;
  }

  // Quadratic formula from C*
  double Bp = vmax*vmax;
  Vector2d Cip = target_p0 - pos;
  double Cp = Cip.dot(target_vel);
  double Ap = -vmax*vmax;
  double Dp = 0.;
  double Ep = Cip.squaredNorm();

  double A = target_vel.squaredNorm() - vmax*vmax;
  double B = 2*Bp*t + 2*Cp;
  double C = Ap*t*t - Dp*t + Ep;
  double tnext;
  if (A == 0) {
    // Special case where target moves at agent's max speed
    tnext = -C/B;
  } else {
    double discrim = sqrt(B*B - 4*A*C);
    tnext = (-B + discrim)/(2*A);
    if (tnext < t) {
      tnext = (-B - discrim)/(2*A);
    }
  }

  next_pos = target_p0 + target_vel*tnext;
  return tnext - t;
}

// num_tw in tw_seq indicates the end of one agent's tour, and we make tw_seq[0] = num_tw. So there should be 1 + num_targets + num_agents elements. Same deal with time_seq
VectorXd mt_vrp_o_dag_dfs(Ref<VectorXl> tw_seq, Ref<VectorXd> time_seq, const Ref<const RowMatrixXd> &tws, double vmax, const Ref<const RowMatrixXd> &start_positions, double t0, int num_threads, bool do_prune, bool do_sort, double time_limit, const Ref<const RowMatrixXd> &tw_p0, const Ref<const RowMatrixXd> &tw_vels, const Ref<const VectorXl> &tw_to_target_ptr, const std::vector<py::array_t<long>> &target_to_tw_ptr, RowMatrixXbRef_const allowed_edge_mat, const Ref<const VectorXd> &demand_per_target, double capacity_per_agent, std::shared_ptr<MTVG> mtvg) {
  auto timer_start = std::chrono::high_resolution_clock::now();
  VectorXd profiling_data = VectorXd::Zero(4);
  int num_targets = demand_per_target.size();
  int num_tw = tws.rows();
  int num_agents = start_positions.rows();

  std::mt19937 rng;

  const MatrixXd &lfdt_mat = mtvg->get_lfdt_mat();
  MatrixXd lfdt_mat_to_targets(1, 1);
  MatrixXd lfdt_mat_agents_to_tw(1, 1);

  MatrixXb backwards_cumulative_visitable_targets_per_agent(1, 1);

  if (do_prune) {
    for (int agent_idx = 1; agent_idx < num_agents; ++agent_idx) {
      int dim_q = start_positions.cols();
      for (int q_idx = 0; q_idx < dim_q; ++q_idx) {
        if (start_positions(0, q_idx) != start_positions(agent_idx, q_idx)) {
          throw std::runtime_error("LFDT-based pruning is only implemented for the case where all agents start at the same depot");
        }
      }
    }

    // Compute LFDT matrix
    lfdt_mat_to_targets = -std::numeric_limits<double>::infinity()*MatrixXd::Ones(num_tw, num_targets);
    lfdt_mat_agents_to_tw = MatrixXd::Ones(num_agents, num_tw);
    #pragma omp parallel for
    for (int tw_idx1 = 0; tw_idx1 < num_tw; ++tw_idx1) {
      for (int tw_idx2 = 0; tw_idx2 < num_tw; ++tw_idx2) {
        lfdt_mat_to_targets(tw_idx1, tw_to_target_ptr(tw_idx2)) = std::max(lfdt_mat(tw_idx1, tw_idx2), lfdt_mat_to_targets(tw_idx1, tw_to_target_ptr(tw_idx2)));
      }

      for (int agent_idx = 0; agent_idx < num_agents; ++agent_idx) {
        lfdt_mat_agents_to_tw(agent_idx, tw_idx1) = lfdt_mat(num_tw, tw_idx1);
      }
    }

    // By default, assume all agents can visit all targets
    backwards_cumulative_visitable_targets_per_agent = MatrixXb::Ones(num_agents, num_targets);
    for (int agent_idx = num_agents - 1; agent_idx >= 0; --agent_idx) {
      for (int target_idx = 0; target_idx < num_targets; ++target_idx) {
        bool can_visit = false;
        auto ptr = target_to_tw_ptr[target_idx].unchecked<1>();
        for (int ptr_idx = 0; ptr_idx < ptr.size(); ++ptr_idx) {
          int tw_idx = ptr(ptr_idx);
          if (std::isfinite(lfdt_mat_agents_to_tw(agent_idx, tw_idx))) {
            can_visit = true;
            break;
          }
        }

        if (can_visit) {
          // If agent_idx can visit target_idx, we're done
          continue;
        }

        int next_agent_idx = agent_idx + 1;
        if (next_agent_idx != num_agents && backwards_cumulative_visitable_targets_per_agent(next_agent_idx, target_idx)) {
          // If some other agent with larger index can visit target_idx, we're done
          continue;
        }

        backwards_cumulative_visitable_targets_per_agent(agent_idx, target_idx) = false;
      }
    }
  }

  std::unordered_map<VectorXi, std::vector<MTVRPODFSNodePtr>, key_hash> nondominated_nodes_per_key;
  std::vector<MTVRPODFSNodePtr> stack;
  int agent_idx = 0;
  stack.push_back(std::make_shared<MTVRPODFSNode>(nullptr, t0, start_positions.row(agent_idx).transpose(), num_tw, agent_idx, capacity_per_agent, tw_to_target_ptr, num_targets));

  omp_set_num_threads(num_threads);

  int num_expanded = 0;
  while (stack.size()) {
    auto timer_stop = std::chrono::high_resolution_clock::now();
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(timer_stop - timer_start).count();
    if (((double)nanos)/1e9 > time_limit) {
      break;
    }

    MTVRPODFSNodePtr pop = stack.back();
    stack.pop_back();
    // ++num_expanded;
    // std::cout << "popped " << num_expanded << " DAG nodes" << std::endl;

    bool dominated = false;
    auto it = nondominated_nodes_per_key.find(pop->key);
    if (it != nondominated_nodes_per_key.end()) {
      for (auto node : it->second) {
        if (node == pop) {
          continue;
        }
        if (node->final_time <= pop->final_time && node->remaining_capacity >= pop->remaining_capacity) {
          dominated = true;
          break;
        }
      }
    }
    if (dominated) {
      continue;
    }

    int num_visited_targets = pop->visited_targets.cast<int>().sum();

    std::vector<std::vector<MTVRPODFSNodePtr>> neighbors_per_thread(num_threads);
    std::vector<std::vector<double>> neighbor_sort_vals_per_thread(num_threads);
    if (num_visited_targets == num_targets) {
      std::vector<double> time_seq_vec;
      std::vector<long> tw_seq_vec;
      int last_visited_depot = pop->final_agent_idx;
      for (int agent_idx = num_agents - 1; agent_idx >= last_visited_depot; --agent_idx) {
        time_seq_vec.push_back(t0);
        tw_seq_vec.push_back(num_tw);
      }
      time_seq_vec.push_back(pop->final_time);
      tw_seq_vec.push_back(pop->final_tw_idx);
      MTVRPODFSNodePtr node = pop->parent;
      // std::cout << "continuous-time DAG-DFS found solution" << std::endl;
      while (true) {
        if (node->final_tw_idx == num_tw) {
          // Back to depot
          if (node->final_time != t0) {
            throw std::runtime_error("node->final_time != t0");
          }
          time_seq_vec.push_back(t0);
          tw_seq_vec.push_back(num_tw);

          if (node->final_agent_idx == 0) {
            if (node->parent != nullptr) {
              throw std::runtime_error("Node parent should be nullptr here");
            }
            break;
          }
        } else {
          time_seq_vec.push_back(node->final_time);
          tw_seq_vec.push_back(node->final_tw_idx);
        }
        node = node->parent;
        if (node == nullptr) {
          throw std::runtime_error("node should not be nullptr");
        }
      }
      if (time_seq_vec.size() != 1 + num_targets + num_agents) {
        throw std::runtime_error("time_seq_vec not the correct size");
      }
      if (tw_seq_vec.size() != 1 + num_targets + num_agents) {
        throw std::runtime_error("tw_seq_vec not the correct size");
      }
      std::reverse(time_seq_vec.begin(), time_seq_vec.end());
      std::reverse(tw_seq_vec.begin(), tw_seq_vec.end());
      if (time_seq.size() != 1 + num_targets + num_agents) {
        throw std::runtime_error("time_seq not the correct size");
      }
      if (tw_seq.size() != 1 + num_targets + num_agents) {
        throw std::runtime_error("tw_seq not the correct size");
      }
      time_seq = Map<VectorXd>(time_seq_vec.data(), time_seq_vec.size());
      tw_seq = Map<VectorXl>(tw_seq_vec.data(), tw_seq_vec.size());
      auto timer_stop = std::chrono::high_resolution_clock::now();
      auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(timer_stop - timer_start).count();
      std::cout << "DAG-DFS is returning a tour after " << ((double)nanos)/1e9 << " s. Time limit was " << time_limit << std::endl;
      return profiling_data;
    } else {
      // Add successors associated with unvisited targets
      #pragma omp parallel for
      for (int tw_idx = 0; tw_idx < num_tw; ++tw_idx) {
        int target_idx = tw_to_target_ptr(tw_idx);
        if (pop->visited_targets(target_idx)) {
          continue;
        }

        if (!allowed_edge_mat(pop->final_tw_idx, tw_idx)) {
          continue;
        }

        if (pop->remaining_capacity < demand_per_target(target_idx)) {
          continue;
        }

        if (do_prune && 
            ((pop->final_tw_idx != num_tw &&
              pop->final_time > lfdt_mat(pop->final_tw_idx, tw_idx)) ||
             (pop->final_tw_idx == num_tw &&
              pop->final_time > lfdt_mat_agents_to_tw(pop->final_agent_idx, tw_idx)))) {
          continue;
        }

        std::vector<double> dummy_time_seq;
        std::vector<Vector2d> dummy_pos_seq;
        double next_t = mtvg->find_efat(dummy_time_seq, dummy_pos_seq, pop->final_time, pop->final_tw_idx, tw_idx, true, false);
        Vector2d next_pos = tw_p0.row(tw_idx).transpose() + tw_vels.row(tw_idx).transpose()*next_t;

        if (std::isinf(next_t)) {
          throw std::runtime_error("EFAT says travel is infeasible but we verified feasibility using LFDT");
        }

        if (next_t < tws(tw_idx, 0) - 1e-8 || next_t > tws(tw_idx, 1) + 1e-8) {
          throw std::runtime_error("Time outside window");
        }

        if (do_prune) {
          int next_agent_idx = pop->final_agent_idx + 1;

          // tmp_timer_start = std::chrono::high_resolution_clock::now();
          bool prune = false;
          for (int target_idx2 = 0; target_idx2 < num_targets; ++target_idx2) {
            if (target_idx2 != target_idx && next_t > lfdt_mat_to_targets(tw_idx, target_idx2) && !pop->visited_targets(target_idx2) && (next_agent_idx == num_agents || !backwards_cumulative_visitable_targets_per_agent(next_agent_idx, target_idx2))) {
              prune = true;
              break;
            }
          }

          // tmp_timer_stop = std::chrono::high_resolution_clock::now();
          // tmp_nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(tmp_timer_stop - tmp_timer_start).count();
          // profiling_data(2) += ((double)tmp_nanos)/1e9; // prune time

          if (prune) {
            continue;
          }
        }

        // tmp_timer_start = std::chrono::high_resolution_clock::now();

        MTVRPODFSNodePtr neighbor_node = std::make_shared<MTVRPODFSNode>(pop, next_t, next_pos, tw_idx, pop->final_agent_idx, pop->remaining_capacity - demand_per_target(target_idx), tw_to_target_ptr);

        // tmp_timer_stop = std::chrono::high_resolution_clock::now();
        // tmp_nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(tmp_timer_stop - tmp_timer_start).count();
        // profiling_data(3) += ((double)tmp_nanos)/1e9; // node gen time

        bool dominated = false;
        auto it = nondominated_nodes_per_key.find(neighbor_node->key);
        if (it != nondominated_nodes_per_key.end()) {
          for (auto node : it->second) {
            if (node->final_time <= neighbor_node->final_time && node->remaining_capacity >= neighbor_node->remaining_capacity) {
              dominated = true;
              break;
            }
          }
        }
        if (dominated) {
          continue;
        }
        neighbors_per_thread[omp_get_thread_num()].push_back(neighbor_node);
        neighbor_sort_vals_per_thread[omp_get_thread_num()].push_back(next_t);
      }
    }

    int num_neighbors = 0;
    for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      num_neighbors += neighbors_per_thread[thread_idx].size();
    }
    std::vector<double> neighbor_sort_vals(num_neighbors);
    std::vector<MTVRPODFSNodePtr> neighbors(num_neighbors);

    int i = 0;
    for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      if (neighbor_sort_vals_per_thread[thread_idx].size() != neighbors_per_thread[thread_idx].size()) {
        throw std::runtime_error("Size error");
      }
      for (int neighbor_idx = 0; neighbor_idx < neighbor_sort_vals_per_thread[thread_idx].size(); ++neighbor_idx) {
        if (i >= num_neighbors) {
          throw std::runtime_error("Index error");
        }
        neighbor_sort_vals[i] = neighbor_sort_vals_per_thread[thread_idx][neighbor_idx];
        neighbors[i] = neighbors_per_thread[thread_idx][neighbor_idx];
        ++i;
      }
    }

    std::vector<size_t> sort_idx;
    if (do_sort) {
      // tmp_timer_start = std::chrono::high_resolution_clock::now();
      sort_idx = sort_indexes(neighbor_sort_vals);
      // tmp_timer_stop = std::chrono::high_resolution_clock::now();
      // tmp_nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(tmp_timer_stop - tmp_timer_start).count();
      // profiling_data(1) += ((double)tmp_nanos)/1e9; // sort time
      std::reverse(sort_idx.begin(), sort_idx.end());
    } else {
      sort_idx.resize(neighbor_sort_vals.size());
      for (int node_idx = 0; node_idx < neighbor_sort_vals.size(); ++node_idx) {
        sort_idx[node_idx] = node_idx;
      }
      std::shuffle(sort_idx.begin(), sort_idx.end(), rng);
      // throw std::runtime_error("Random successor ordering not implemented");
    }

    // Prioritize going to next depot last
    if (pop->final_agent_idx != num_agents - 1) {
      MTVRPODFSNodePtr neighbor_node = std::make_shared<MTVRPODFSNode>(pop, t0, start_positions.row(pop->final_agent_idx + 1).transpose(), num_tw, pop->final_agent_idx + 1, capacity_per_agent, tw_to_target_ptr);
      stack.push_back(neighbor_node);
    }

    for (int neighbor_idx : sort_idx) {
      stack.push_back(neighbors[neighbor_idx]);
      nondominated_nodes_per_key[neighbors[neighbor_idx]->key].push_back(neighbors[neighbor_idx]);
    }
  }
  time_seq(0) = std::numeric_limits<double>::infinity();
  tw_seq(0) = -1;
  return profiling_data;
}
