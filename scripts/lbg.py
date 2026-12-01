import numpy as np
import gurobipy as gp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import coo_matrix
import sys
sys.path.append('../build/')
from mosek_wrapper import mosek_solve_socp
from itertools import combinations

def construct_lbg(nodes, adj_mat, dim_q, set_lb, set_ub, vmax_agent, min_time=False, return_triplet_costs=False):
  set_dim = len(set_lb)

  # Set up common terms in SOCP
  num_decision_vars = set_dim + dim_q + 1
  soln = np.zeros(num_decision_vars)
  timing_info = np.zeros(2)
  soln_lb = np.concatenate((set_lb, -np.inf*np.ones(dim_q), [0.]))
  soln_ub = np.concatenate((set_ub, np.inf*np.ones(dim_q + 1)))

  z_idx = 0
  l_idx = set_dim

  displacement_cons_cols = np.concatenate([[l_idx + q_idx, \
                                            z_idx + dim_q + 1 + q_idx, \
                                            z_idx + q_idx] for q_idx in range(dim_q)])
  displacement_cons_vals = np.concatenate([[1., -1., 1.] for q_idx in range(dim_q)])
  num_displacement_cons_rows = dim_q
  displacement_cons_nnz_per_row = 3
  displacement_cons_rows = np.repeat(np.arange(num_displacement_cons_rows), displacement_cons_nnz_per_row)
  displacement_cons_lb = np.zeros(num_displacement_cons_rows)
  displacement_cons_ub = np.zeros(num_displacement_cons_rows)

  dist_cons_cols = [l_idx + dim_q, \
                    z_idx + dim_q + 1 + dim_q, \
                    z_idx + dim_q]
  dist_cons_vals = [1., -vmax_agent, vmax_agent]
  num_dist_cons_rows = 1
  dist_cons_nnz_per_row = 3
  dist_cons_rows = num_displacement_cons_rows + np.repeat(np.arange(num_dist_cons_rows), dist_cons_nnz_per_row)
  dist_cons_lb = -np.inf*np.ones(num_dist_cons_rows)
  dist_cons_ub = np.zeros(num_dist_cons_rows)

  common_linear_constraint_rows = np.concatenate((displacement_cons_rows, dist_cons_rows))
  common_linear_constraint_cols = np.concatenate((displacement_cons_cols, dist_cons_cols))
  common_linear_constraint_vals = np.concatenate((displacement_cons_vals, dist_cons_vals))
  common_linear_constraint_lb = np.concatenate((displacement_cons_lb, dist_cons_lb))
  common_linear_constraint_ub = np.concatenate((displacement_cons_ub, dist_cons_ub))
  num_common_linear_constraints = len(common_linear_constraint_lb)

  disp_dist_cons_cols = np.concatenate(([l_idx + dim_q], np.arange(l_idx, l_idx + dim_q)))
  disp_dist_cons_vals = np.ones(disp_dist_cons_cols.shape)
  num_disp_dist_cons_rows = dim_q + 1
  disp_dist_cons_nnz_per_row = 1
  disp_dist_cons_rows = np.repeat(np.arange(num_disp_dist_cons_rows), disp_dist_cons_nnz_per_row)
  disp_dist_cons_bias = np.zeros(num_disp_dist_cons_rows)

  common_soc_rows = disp_dist_cons_rows
  common_soc_cols = disp_dist_cons_cols
  common_soc_vals = disp_dist_cons_vals
  common_soc_bias = disp_dist_cons_bias
  common_soc_size = dim_q + 1

  # No quadratic costs
  hessian_rows = np.array([-1], dtype=np.int32)
  hessian_cols = np.array([-1], dtype=np.int32)
  hessian_vals = np.array([-1.])

  gradient = np.zeros(num_decision_vars)
  if min_time:
    gradient[z_idx + dim_q] = -1.
    gradient[z_idx + dim_q + 1 + dim_q] = 1.
  else:
    # Minimize distance travelled
    gradient[l_idx + dim_q] = 1.

  num_nodes = len(nodes)
  incoming_lbg_nodes_per_gcs_node = [[] for node_idx in range(len(nodes))]
  outgoing_lbg_nodes_per_gcs_node = [[] for node_idx in range(len(nodes))]
  lbg_nodes = []
  lbg_edges = []

  if return_triplet_costs:
    triplet_costs = np.inf*np.ones((num_nodes, num_nodes, num_nodes))

  for node_idx in range(num_nodes):
    valid_nodes_in = np.where([adj_mat_row[node_idx] for adj_mat_row in adj_mat])[0]
    valid_nodes_out = np.where([adj_mat_elem for adj_mat_elem in adj_mat[node_idx]])[0]
    for in_node_idx in valid_nodes_in:
      for out_node_idx in valid_nodes_out:
        if out_node_idx == in_node_idx:
          if return_triplet_costs:
            triplet_costs[in_node_idx][node_idx][out_node_idx] = 0.
          continue

        linear_constraint_rows = []
        linear_constraint_cols = []
        linear_constraint_vals = []
        linear_constraint_lb = []
        linear_constraint_ub = []
        num_linear_constraints = 0

        soc_rows = []
        soc_cols = []
        soc_vals = []
        soc_bias = []
        cone_sizes = []
        num_soc = 0

        linear_constraint_rows.append(num_linear_constraints + common_linear_constraint_rows)
        linear_constraint_cols.append(common_linear_constraint_cols)
        linear_constraint_vals.append(common_linear_constraint_vals)
        linear_constraint_lb.append(common_linear_constraint_lb)
        linear_constraint_ub.append(common_linear_constraint_ub)
        num_linear_constraints += num_common_linear_constraints

        soc_rows.append(num_soc + common_soc_rows)
        soc_cols.append(common_soc_cols)
        soc_vals.append(common_soc_vals)
        soc_bias.append(common_soc_bias)
        cone_sizes.append(common_soc_size)
        num_soc += common_soc_size

        # z lies in node
        node = nodes[node_idx]
        if node.A_eq is not None:
          linear_constraint_rows.append(num_linear_constraints + \
                                        np.repeat(np.arange(node.A_eq.shape[0]), \
                                                  node.A_eq.shape[1]))
          linear_constraint_cols.append(np.tile(np.arange(node.A_eq.shape[1]), \
                                                node.A_eq.shape[0]))
          linear_constraint_vals.append(node.A_eq.flatten())
          linear_constraint_lb.append(-node.b_eq)
          linear_constraint_ub.append(-node.b_eq)
          num_linear_constraints += node.b_eq.shape[0]
        if node.A_ineq is not None:
          linear_constraint_rows.append(num_linear_constraints + \
                                        np.repeat(np.arange(node.A_ineq.shape[0]), \
                                                  node.A_ineq.shape[1]))
          linear_constraint_cols.append(np.tile(np.arange(node.A_ineq.shape[1]), \
                                                node.A_ineq.shape[0]))
          linear_constraint_vals.append(node.A_ineq.flatten())
          linear_constraint_lb.append(-np.inf*np.ones(node.b_ineq.shape[0]))
          linear_constraint_ub.append(-node.b_ineq)
          num_linear_constraints += node.b_ineq.shape[0]

        # Beginning of z lies in in_node
        in_node = nodes[in_node_idx]
        if in_node.A_eq_pt is not None:
          linear_constraint_rows.append(num_linear_constraints + \
                                        np.repeat(np.arange(in_node.A_eq_pt.shape[0]), \
                                                  in_node.A_eq_pt.shape[1]))
          linear_constraint_cols.append(np.tile(np.arange(in_node.A_eq_pt.shape[1]), \
                                                in_node.A_eq_pt.shape[0]))
          linear_constraint_vals.append(in_node.A_eq_pt.flatten())
          linear_constraint_lb.append(-in_node.b_eq_pt)
          linear_constraint_ub.append(-in_node.b_eq_pt)
          num_linear_constraints += in_node.b_eq_pt.shape[0]
        if in_node.A_ineq_pt is not None:
          linear_constraint_rows.append(num_linear_constraints + \
                                        np.repeat(np.arange(in_node.A_ineq_pt.shape[0]), \
                                                  in_node.A_ineq_pt.shape[1]))
          linear_constraint_cols.append(np.tile(np.arange(in_node.A_ineq_pt.shape[1]), \
                                                in_node.A_ineq_pt.shape[0]))
          linear_constraint_vals.append(in_node.A_ineq_pt.flatten())
          linear_constraint_lb.append(-np.inf*np.ones(in_node.b_ineq_pt.shape[0]))
          linear_constraint_ub.append(-in_node.b_ineq_pt)
          num_linear_constraints += in_node.b_ineq_pt.shape[0]

        # End of z lies in out_node
        out_node = nodes[out_node_idx]
        if out_node.A_eq_pt is not None:
          linear_constraint_rows.append(num_linear_constraints + \
                                        np.repeat(np.arange(out_node.A_eq_pt.shape[0]), \
                                                  out_node.A_eq_pt.shape[1]))
          linear_constraint_cols.append(np.tile(dim_q + 1 + np.arange(out_node.A_eq_pt.shape[1]), \
                                                out_node.A_eq_pt.shape[0]))
          linear_constraint_vals.append(out_node.A_eq_pt.flatten())
          linear_constraint_lb.append(-out_node.b_eq_pt)
          linear_constraint_ub.append(-out_node.b_eq_pt)
          num_linear_constraints += out_node.b_eq_pt.shape[0]
        if out_node.A_ineq_pt is not None:
          linear_constraint_rows.append(num_linear_constraints + \
                                        np.repeat(np.arange(out_node.A_ineq_pt.shape[0]), \
                                                  out_node.A_ineq_pt.shape[1]))
          linear_constraint_cols.append(np.tile(dim_q + 1 + np.arange(out_node.A_ineq_pt.shape[1]), \
                                                out_node.A_ineq_pt.shape[0]))
          linear_constraint_vals.append(out_node.A_ineq_pt.flatten())
          linear_constraint_lb.append(-np.inf*np.ones(out_node.b_ineq_pt.shape[0]))
          linear_constraint_ub.append(-out_node.b_ineq_pt)
          num_linear_constraints += out_node.b_ineq_pt.shape[0]

        cost = mosek_solve_socp(soln, \
                                timing_info, \
                                soln_lb, \
                                soln_ub, \
                                hessian_rows, \
                                hessian_cols, \
                                hessian_vals, \
                                gradient, \
                                np.concatenate(linear_constraint_rows), \
                                np.concatenate(linear_constraint_cols), \
                                np.concatenate(linear_constraint_vals), \
                                np.concatenate(linear_constraint_lb), \
                                np.concatenate(linear_constraint_ub), \
                                np.concatenate(soc_rows), \
                                np.concatenate(soc_cols), \
                                np.concatenate(soc_vals), \
                                np.concatenate(soc_bias), \
                                np.array(cone_sizes), \
                                False, 300.)

        if not np.isinf(cost):
          outgoing_lbg_nodes_per_gcs_node[in_node_idx].append(len(lbg_nodes))
          outgoing_lbg_nodes_per_gcs_node[node_idx].append(len(lbg_nodes))
          lbg_nodes.append((np.copy(soln[:dim_q + 1]), node_idx))

          incoming_lbg_nodes_per_gcs_node[out_node_idx].append(len(lbg_nodes))
          incoming_lbg_nodes_per_gcs_node[node_idx].append(len(lbg_nodes))
          lbg_nodes.append((np.copy(soln[dim_q + 1:set_dim]), node_idx))

          if cost < 0:
            # This case can happen if we're minimizing time, due to numerical tolerances.
            # We make the cost zero to avoid warnings from dijkstra
            assert(cost > -1e-4)
            cost = 0.
          lbg_edges.append((len(lbg_nodes) - 2, len(lbg_nodes) - 1, cost))

          if return_triplet_costs:
            triplet_costs[in_node_idx][node_idx][out_node_idx] = cost

  contained_lbg_nodes_per_gcs_node = [set([lbg_node_idx for lbg_node_idx, lbg_node in enumerate(lbg_nodes) if node.contains_pt(lbg_node[0])]) for node in nodes]

  for node_idx1, adj_mat_row in enumerate(adj_mat):
    for node_idx2, adj_mat_elem in enumerate(adj_mat_row):
      if not adj_mat_elem:
        continue

      intersection = contained_lbg_nodes_per_gcs_node[node_idx1].intersection(contained_lbg_nodes_per_gcs_node[node_idx2])
      for (lbg_node_idx1, lbg_node_idx2) in combinations(intersection, 2):
        lbg_edges.append((lbg_node_idx1, lbg_node_idx2, 0.))
        lbg_edges.append((lbg_node_idx2, lbg_node_idx1, 0.))

  data = [lbg_edge[2] for lbg_edge in lbg_edges]
  i = [lbg_edge[0] for lbg_edge in lbg_edges]
  j = [lbg_edge[1] for lbg_edge in lbg_edges]
  lbg_cost_mat = coo_matrix((data, (i, j)), (len(lbg_nodes), len(lbg_nodes))).tocsr()
  if return_triplet_costs:
    return lbg_nodes, lbg_cost_mat, outgoing_lbg_nodes_per_gcs_node, incoming_lbg_nodes_per_gcs_node, triplet_costs
  else:
    return lbg_nodes, lbg_cost_mat, outgoing_lbg_nodes_per_gcs_node, incoming_lbg_nodes_per_gcs_node

# Returns a num_goals x num_nodes matrix saying cost to reach each goal from each node
def get_lb_cost_from_nodes_to_goals(lbg_nodes, lbg_cost_mat, outgoing_lbg_nodes_per_gcs_node, incoming_lbg_nodes_per_gcs_node, goal_indices):
  num_gcs_nodes = len(outgoing_lbg_nodes_per_gcs_node)
  num_lbg_nodes = len(lbg_nodes)
  costs_to_reach_req_nodes = np.inf*np.ones((len(goal_indices), num_gcs_nodes))
  lbg_costs_to_reach_req_nodes = np.inf*np.ones((len(goal_indices), num_lbg_nodes))
  dijkstra_goal_indices = np.concatenate([incoming_lbg_nodes_per_gcs_node[goal_idx] for goal_idx in goal_indices])
  lbg_dist_mat = dijkstra(lbg_cost_mat.transpose(), indices=dijkstra_goal_indices)
  lbg_dist_mat_start_row = 0
  for goal_idx_idx, goal_idx in enumerate(goal_indices):
    num_lbg_nodes_for_this_goal = len(incoming_lbg_nodes_per_gcs_node[goal_idx])
    if num_lbg_nodes_for_this_goal == 0:
      continue
    lbg_dist_mat_end_row = lbg_dist_mat_start_row + num_lbg_nodes_for_this_goal
    lbg_dist_mat_block = lbg_dist_mat[lbg_dist_mat_start_row:lbg_dist_mat_end_row]
    min_row = lbg_dist_mat_block[0]
    for row in lbg_dist_mat_block[1:]:
      min_row = np.minimum(min_row, row)
    lbg_costs_to_reach_req_nodes[goal_idx_idx] = min_row
    for node_idx in range(num_gcs_nodes):
      if len(outgoing_lbg_nodes_per_gcs_node[node_idx]) == 0:
        continue
      costs_to_reach_req_nodes[goal_idx_idx, node_idx] = np.amin(min_row[outgoing_lbg_nodes_per_gcs_node[node_idx]])
    lbg_dist_mat_start_row = lbg_dist_mat_end_row
  return lbg_costs_to_reach_req_nodes, costs_to_reach_req_nodes
