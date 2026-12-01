import numpy as np
import gurobipy as gp
from gurobipy import GRB
import time
import os
from scipy.sparse import coo_matrix
from itertools import product
from png_to_boxes import im_to_rects, rects_to_polytopes, get_shared_rect_boundaries, get_connected_rect_component, get_rect_adj_mat
import sys
sys.path.append('../build/')
from min_dist_mt_seq_planner_bindings import VectorOfVectorXds, MinDistMTSeqPlannerBoxGCS, VectorOfDoubleArrays, VectorOfLongArrays, TargetWindowSegmentation, MinDistMTSeqPlannerNoObstacles
from fast_targets_pricing_solver_bindings import VectorOfVectorXls, VectorOfDoubles, VectorOfVectorXds, FastTargetsPricingSolver
import traceback
from multiprocessing import Process, Queue
import heapq
from dag_dfs_bindings import VectorOfLongArrays
from polyanya_wrapper import PolyanyaWrapper
from get_obstacle_vertices import get_obstacle_vertices
from itertools import chain
import pickle
from construct_mtvg import construct_mtvg
from dag_dfs_bindings import mt_vrp_o_dag_dfs, VectorOfLongArrays
from construct_vg import construct_vg

np.set_printoptions(linewidth=np.inf)

class Tour(object):
  def __init__(self, target_seq, num_targets, cost_ub, cost_lb, interception_time_seq):
    self.target_seq = target_seq
    self.visited_target_mask = np.zeros(num_targets, dtype=int)
    self.visited_target_mask[target_seq] = 1
    self.cost_lb = cost_lb
    self.cost_ub = cost_ub
    self.edges = np.concatenate(([[num_targets, target_seq[0]]], \
                                 list(zip(target_seq[:-1], target_seq[1:])) if len(target_seq) > 1 else np.zeros((0, 2), dtype=int), \
                                 [[target_seq[-1], num_targets]]))
    self.interception_time_seq = interception_time_seq

class BBNode(object):
  # cost_lb is a lower bound on optimal cost at this node or descendants, assuming all tour cost bounds have been set equal to optimal tour costs using IxG*
  def __init__(self, allowed_edge_mat, cost_lb, depth):
    self.allowed_edge_mat = allowed_edge_mat
    self.cost_lb = cost_lb
    self.depth = depth

  def __lt__(self, other):
    return self.cost_lb < other.cost_lb

  def __le__(self, other):
    return self.cost_lb <= other.cost_lb

  def __gt__(self, other):
    return self.cost_lb > other.cost_lb

  def __ge__(self, other):
    return self.cost_lb >= other.cost_lb

class Incumbent(object):
  def __init__(self, tours, cost):
    self.tours = tours
    self.cost = cost

def update_traversing_tours_per_edge(new_tours, new_tour_indices, traversing_tours_per_edge):
  assert(len(new_tours) == len(new_tour_indices))
  num_nodes = len(traversing_tours_per_edge)
  for local_new_tour_idx in range(len(new_tours)):
    for (node_idx1, node_idx2) in new_tours[local_new_tour_idx].edges:
      traversing_tours_per_edge[node_idx1][node_idx2] = np.append(traversing_tours_per_edge[node_idx1][node_idx2], new_tour_indices[local_new_tour_idx])

def get_tours_from_dag_dfs(num_agents, tws, vmax, p0, t0, num_threads, time_limit, tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, allowed_edge_mat, demand_per_target, capacity_per_agent, pricing_solver, mtvg, min_dist_planner, only_compute_tour_costs_for_mp_solns):
  overall_timer_start = time.perf_counter()
  num_targets = len(demand_per_target)
  num_tw = len(tws)

  tw_seq = np.zeros(1 + num_targets + num_agents, dtype=int)
  time_seq = np.zeros(1 + num_targets + num_agents)
  start_qs_agents = np.tile(p0.reshape(1, -1), (num_agents, 1))
  bt = time.perf_counter()
  allowed_tw_edge_mat = np.zeros((num_tw + 1, num_tw + 1))
  for target_idx1, target_idx2 in product(range(num_targets + 1), range(num_targets + 1)):
    if target_idx1 == target_idx2:
      continue
    if target_idx1 == num_targets:
      allowed_tw_edge_mat[num_tw, target_to_tw_ptr_cpp[target_idx2]] = allowed_edge_mat[target_idx1, target_idx2]
    elif target_idx2 == num_targets:
      allowed_tw_edge_mat[target_to_tw_ptr_cpp[target_idx1], num_tw] = allowed_edge_mat[target_idx1, target_idx2]
    else:
      for tw_idx2 in target_to_tw_ptr_cpp[target_idx2]:
        allowed_tw_edge_mat[target_to_tw_ptr_cpp[target_idx1], tw_idx2] = allowed_edge_mat[target_idx1, target_idx2]
  mt_vrp_o_dag_dfs(tw_seq, time_seq, tws, vmax, start_qs_agents, t0, num_threads, True, True, time_limit - (time.perf_counter() - overall_timer_start), tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, allowed_tw_edge_mat, demand_per_target, capacity_per_agent, mtvg)
  at = time.perf_counter()
  this_dag_dfs_time = at - bt
  if tw_seq[0] == -1:
    # Infeasible or out of time
    return []

  split_indices = np.where(tw_seq == num_tw)[0]
  tw_seq_per_agent = [tw_seq[split_idx + 1:next_split_idx] for split_idx, next_split_idx in zip(split_indices[:-1], split_indices[1:])]
  target_seq_per_agent = [tw_to_target_ptr[tw_seq] for tw_seq in tw_seq_per_agent]
  time_seq_per_agent = [time_seq[split_idx:next_split_idx] for split_idx, next_split_idx in zip(split_indices[:-1], split_indices[1:])]

  tours = []
  for target_seq, time_seq in zip(target_seq_per_agent, time_seq_per_agent):
    assert(time_seq[0] == t0)
    if len(time_seq) == 1:
      continue
    if only_compute_tour_costs_for_mp_solns:
      cost_lb = min_dist_planner.get_target_seq_cost_lb(np.concatenate(([num_targets], target_seq, [num_targets])))
      wp_seq = VectorOfVectorXds()
      cost_ub = min_dist_planner.get_target_seq_cost_ub(wp_seq, np.concatenate(([num_targets], target_seq, [num_targets])), True)
      assert(cost_ub >= cost_lb - 1e-4) # I am not sure if I need the 1e-4 assertion here but I'll leave it just to be safe
    else:
      wp_seq = VectorOfVectorXds()
      found_optimum_for_this_tour = np.zeros(1, dtype=bool)
      ub_lb = min_dist_planner.solve_target_seq(wp_seq, np.concatenate(([num_targets], target_seq, [num_targets])), time_limit - (time.perf_counter() - overall_timer_start), np.inf, found_optimum_for_this_tour)
      cost_ub = ub_lb[0]
      if not found_optimum_for_this_tour:
        assert(time.perf_counter() - overall_timer_start > time_limit)
        return []
      cost_lb = cost_ub # See the definition of cost_lb within Tour above
    assert(np.sum(demand_per_target[target_seq]) <= capacity_per_agent)
    interception_time_seq = np.array([wp[2] for wp in wp_seq])
    tours.append(Tour(target_seq, num_targets, cost_ub, cost_lb, interception_time_seq))

  return tours

def select_branching_edge_if_dist_from_half_is_more_than_half(dist_from_half, allowed_edge_mat):
  num_nodes = allowed_edge_mat.shape[0]
  sorted_flattened_indices = np.argsort(dist_from_half)
  for flattened_idx in sorted_flattened_indices:
    cand_edge = (flattened_idx//num_nodes, flattened_idx%num_nodes)

    # If edge is disallowed, try next one
    if not allowed_edge_mat[cand_edge[0], cand_edge[1]]:
      continue

    # If edge isn't mandated, we can branch on it
    if np.any(allowed_edge_mat[cand_edge[0], :cand_edge[1]]):
      return cand_edge

    if np.any(allowed_edge_mat[cand_edge[0], cand_edge[1] + 1:]):
      return cand_edge

    if np.any(allowed_edge_mat[:cand_edge[0], cand_edge[1]]):
      return cand_edge

    if np.any(allowed_edge_mat[cand_edge[0] + 1:, cand_edge[1]]):
      return cand_edge
      
    # print('got to end of loop')

  assert(False)

def mt_vrp_o_branch_and_price_proc_fn(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info, result_queue):
  try:
    num_targets = len(target_to_tw_ptr)
    target_to_tw_ptr_cpp = VectorOfLongArrays()
    for target_idx, ptr in enumerate(target_to_tw_ptr):
      target_to_tw_ptr_cpp.append(np.array(ptr))

    (occupancy, map_lb, map_ub) = obstacles_info
    num_cells_x = occupancy.shape[0]
    num_cells_y = occupancy.shape[1]

    cell_size_x = (map_ub[0] - map_lb[0])/num_cells_x
    cell_size_y = (map_ub[1] - map_lb[1])/num_cells_y

    planner_random_seed = 319929794527176038403653493598663843656
    rng = np.random.default_rng(planner_random_seed)

    overall_timer_start = time.perf_counter()

    pricing_time = 0.
    rmp_setup_time = 0.
    rmp_solve_time = 0.
    lb_check_time = 0.
    integer_feas_check_time = 0.
    flow_matrix_comp_time = 0.
    branching_edge_selection_time = 0.
    bb_succ_gen_time = 0.
    bb_open_push_time = 0.
    bb_open_pop_time = 0.
    possible_tours_restriction_time = 0.
    capacity_and_allowed_edge_assertion_time = 0.
    extend_possible_tours_and_restricted_possible_tours_time = 0.
    num_complete_pricing_calls = 0
    complete_pricing_time = 0.
    complete_pricing_dominance_check_before_push_time = 0.
    complete_pricing_dominance_filter_time = 0.
    visited_targets_among_restricted_tours_comp_time = 0.
    tour_cost_comp_time = 0.
    fractional_solution_with_all_integral_flows = False

    num_column_gen_iters_per_expansion = []
    num_returned_tours_per_pricing_call = []

    time_per_pricing_invocation = []
    expanded_bb_node_per_pricing_invocation = []
    num_pruned_bb_nodes = 0
    depth_per_pruned_bb_node = []

    time_per_bb_expansion = []
    depth_per_bb_expansion = []

    dual_vars_per_column_gen_iter = []

    refinement_time_per_tour = []
    num_lazily_refined_tours = 0

    num_tw = len(tws)
    num_nodes = num_targets + 1

    num_segments_per_target = params_dict['num_segments_per_target']
    use_dominance_not_at_depot = params_dict['use_dominance_not_at_depot']
    use_dominance_at_depot = params_dict['use_dominance_at_depot']
    use_partial_dominance = params_dict['use_partial_dominance']
    use_refined_segmentation_in_pricing = params_dict['use_refined_segmentation_in_pricing']
    use_lb_heuristic_pricing = params_dict['use_lb_heuristic_pricing']
    use_ub_heuristic_pricing = params_dict['use_ub_heuristic_pricing']
    use_mtvg_for_gcs = params_dict['use_mtvg_for_gcs']
    use_mtvg_for_pricing = params_dict['use_mtvg_for_pricing']
    use_mtvg_for_pricing_filter = params_dict['use_mtvg_for_pricing_filter']
    assert not use_mtvg_for_pricing_filter, 'use_mtvg_for_pricing_filter is currently unsupported when using target-labels'
    use_dfs_initialization = params_dict['use_dfs_initialization']
    use_mtvg = use_mtvg_for_gcs or use_mtvg_for_pricing or use_mtvg_for_pricing_filter or use_dfs_initialization
    use_vgraph_for_lb = params_dict['use_vgraph_for_lb']
    use_vgraph_for_ub = params_dict['use_vgraph_for_ub']
    use_vgraph = use_vgraph_for_lb or use_vgraph_for_ub

    if use_mtvg:
      if use_vgraph:
        mtvg, vgraph_indptr, vgraph_indices, vgraph_data, vertex_locs, depot_vertex_idx, vgraph_vertices_per_tw, visibility_wrapper, vpoly_time, tw_endpoint_vpoly_time, vgraph_time, target_visibility_time = construct_mtvg(p0, tws, tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr, vmax, obstacles_info, time_limit - time.perf_counter() - overall_timer_start, num_threads, return_standard_vgraph=True)
      else:
        mtvg, vpoly_time, tw_endpoint_vpoly_time, vgraph_time, target_visibility_time = construct_mtvg(p0, tws, tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr, vmax, obstacles_info, time_limit - time.perf_counter() - overall_timer_start, num_threads)

    bt = time.perf_counter()

    target_to_tw_ptr_cpp = VectorOfLongArrays()
    for target_idx, ptr in enumerate(target_to_tw_ptr):
      target_to_tw_ptr_cpp.append(np.array(ptr))
    home = os.path.expanduser("~")
    repo_path = '../'
    tw_segmentation = TargetWindowSegmentation(tw_p0, tw_vels, tws, np.append(tw_to_target_ptr, num_targets), target_to_tw_ptr_cpp, p0, 0., num_segments_per_target, occupancy, home + '/polyanya/anyangle/polyanya/', repo_path + '/data/tmp/', num_threads, map_lb, cell_size_x, cell_size_y, vmax, use_vgraph_for_lb, use_vgraph_for_ub)
    print('Divided target-windows into segments')

    num_target_seqs_to_return = params_dict['num_target_seqs_to_return']
    max_labels_per_node = params_dict['max_labels_per_node']
    only_compute_tour_costs_for_int_feas_solns = params_dict['only_compute_tour_costs_for_int_feas_solns']
    only_compute_tour_costs_for_mp_solns = params_dict['only_compute_tour_costs_for_mp_solns']
    subopt_factor = params_dict['subopt_factor']
    assert(subopt_factor >= 1)
    refine_bounds = params_dict['refine_bounds']

    if use_vgraph:
      if not use_mtvg:
        # We didn't construct standard vgraph earlier because we didn't construct MTVG. Construct standard vgraph now
        vgraph_indptr, vgraph_indices, vgraph_data, vertex_locs, depot_vertex_idx, vgraph_vertices_per_tw, visibility_wrapper, vpoly_time, vgraph_time, target_visibility_time = construct_vg(p0, tws, tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr, obstacles_info, time_limit, num_threads)
        tw_endpoint_vpoly_time = 0.
      visible_vertices_per_tw = [[] for tw_idx in range(num_tw)]
      visible_intervals_per_tw = [[] for tw_idx in range(num_tw)]
      for tw_idx in range(num_tw):
        for vertex_for_tw in vgraph_vertices_per_tw[tw_idx]:
          vertex_idx = vertex_for_tw.vertex_idx
          intervals = vertex_for_tw.time_windows
          for interval in intervals:
            visible_vertices_per_tw[tw_idx].append(vertex_idx)
            visible_intervals_per_tw[tw_idx].append((interval[0], interval[1]))
        assert(len(visible_vertices_per_tw[tw_idx]) != 0)
        visible_vertices_per_tw[tw_idx] = np.array(visible_vertices_per_tw[tw_idx])
        visible_intervals_per_tw[tw_idx] = np.array(visible_intervals_per_tw[tw_idx])

      visible_vertices_per_tw_cpp = VectorOfLongArrays()
      for visible_vertices in visible_vertices_per_tw:
        visible_vertices_per_tw_cpp.append(visible_vertices)

      visible_intervals_per_tw_cpp = VectorOfDoubleArrays()
      for visible_intervals in visible_intervals_per_tw:
        visible_intervals_per_tw_cpp.append(visible_intervals)

      tw_segmentation.initialize_vgraph(vgraph_indptr, \
                                        vgraph_indices, \
                                        vgraph_data, \
                                        np.asfortranarray(vertex_locs), \
                                        depot_vertex_idx, \
                                        visible_vertices_per_tw_cpp, \
                                        visible_intervals_per_tw_cpp, \
                                        visibility_wrapper)

    if use_vgraph_for_lb:
      tw_segmentation.compute_segment_cost_lb_mat()
    else:
      vertex_locs = get_obstacle_vertices(obstacles_info, time_limit)
      tw_segmentation.initialize_vertex_locs(np.asfortranarray(vertex_locs))

      tw_segmentation.compute_critical_times()
      tw_segmentation.compute_critical_point_segment_start_dist_mat(False, np.zeros(0, dtype=int), np.zeros((0, 0)), np.zeros((0, 0)))
      tw_segmentation.compute_segment_cost_lb_mat_polyanya()

    tw_segmentation.compute_segment_start_dist_and_cost_mat()

    if refine_bounds:
      bt1 = time.perf_counter()
      refined_tw_segmentation = TargetWindowSegmentation(tw_segmentation)
      at1 = time.perf_counter()
      refined_tw_segmentation_construction_time = at1 - bt1
    else:
      refined_tw_segmentation = tw_segmentation
      refined_tw_segmentation_construction_time = 0.

    print('Done getting pairwise segment costs')

    num_cells_x = occupancy.shape[0]
    num_cells_y = occupancy.shape[1]

    cell_size_x = (map_ub[0] - map_lb[0])/num_cells_x
    cell_size_y = (map_ub[1] - map_lb[1])/num_cells_y
    cell_size_arr = np.array([cell_size_x, cell_size_y])

    free_space_boxes_int = im_to_rects(255 - occupancy.reshape((num_cells_x, num_cells_y, 1)))
    box_adj_mat = get_rect_adj_mat(free_space_boxes_int)
    free_space_boxes = [np.stack((box[0]*cell_size_arr + map_lb, box[1]*cell_size_arr + map_lb), 0) for box in free_space_boxes_int]

    boxes_cpp = VectorOfDoubleArrays()
    for box in free_space_boxes:
      boxes_cpp.append(box)

    box_adj_list_cpp = VectorOfLongArrays()
    for row in box_adj_mat:
      box_adj_list_cpp.append(np.where(row)[0])

    if use_mtvg_for_gcs:
      min_dist_planner = MinDistMTSeqPlannerBoxGCS(num_threads, \
                                                   vmax, \
                                                   p0, \
                                                   np.asfortranarray(tws), \
                                                   np.asfortranarray(tw_p0), \
                                                   np.asfortranarray(tw_vels), \
                                                   tw_to_target_ptr, \
                                                   boxes_cpp, \
                                                   box_adj_list_cpp, \
                                                   mtvg, \
                                                   False, \
                                                   params_dict['use_affine_h_val'], \
                                                   params_dict['use_affine_ub'], \
                                                   subopt_factor, \
                                                   tw_segmentation, \
                                                   refined_tw_segmentation, \
                                                   refine_bounds)
    else:
      min_dist_planner = MinDistMTSeqPlannerBoxGCS(num_threads, \
                                                   vmax, \
                                                   p0, \
                                                   np.asfortranarray(tws), \
                                                   np.asfortranarray(tw_p0), \
                                                   np.asfortranarray(tw_vels), \
                                                   tw_to_target_ptr, \
                                                   boxes_cpp, \
                                                   box_adj_list_cpp, \
                                                   False, \
                                                   params_dict['use_affine_h_val'], \
                                                   params_dict['use_affine_ub'], \
                                                   subopt_factor, \
                                                   tw_segmentation, \
                                                   refined_tw_segmentation, \
                                                   refine_bounds)

    
    '''
    log_dict = dict()
    log_dict['num_gcs_nodes'] = min_dist_planner.get_num_gcs_nodes()
    log_dict['num_gcs_edges'] = min_dist_planner.get_num_gcs_edges()

    with open(save_path + '/log_dict.pkl', 'wb') as f:
      pickle.dump(log_dict, f)

    result_queue.put((1, 1, 1, 1, 1, 1))
    return
    '''

    if use_refined_segmentation_in_pricing:
      if use_mtvg_for_pricing:
        pricing_solver = FastTargetsPricingSolver(tw_p0, tw_vels, tws, np.append(tw_to_target_ptr, num_targets), target_to_tw_ptr_cpp, vmax, p0, t0, num_threads, demand_per_target, capacity_per_agent, min_dist_planner, refined_tw_segmentation, not only_compute_tour_costs_for_mp_solns, mtvg)
      else:
        pricing_solver = FastTargetsPricingSolver(tw_p0, tw_vels, tws, np.append(tw_to_target_ptr, num_targets), target_to_tw_ptr_cpp, vmax, p0, t0, num_threads, demand_per_target, capacity_per_agent, min_dist_planner, refined_tw_segmentation, not only_compute_tour_costs_for_mp_solns)
    else:
      if use_mtvg_for_pricing:
        pricing_solver = FastTargetsPricingSolver(tw_p0, tw_vels, tws, np.append(tw_to_target_ptr, num_targets), target_to_tw_ptr_cpp, vmax, p0, t0, num_threads, demand_per_target, capacity_per_agent, min_dist_planner, tw_segmentation, not only_compute_tour_costs_for_mp_solns, mtvg)
      else:
        pricing_solver = FastTargetsPricingSolver(tw_p0, tw_vels, tws, np.append(tw_to_target_ptr, num_targets), target_to_tw_ptr_cpp, vmax, p0, t0, num_threads, demand_per_target, capacity_per_agent, min_dist_planner, tw_segmentation, not only_compute_tour_costs_for_mp_solns)

    reached_memory_limit = False
    pricing_solver.set_simplify_ub_computation_because_targets_are_slow(params_dict['simplify_ub_computation_because_targets_are_slow'])

    at = time.perf_counter()
    pricing_solver_construction_time = at - bt
    print('Constructed pricing solver')

    cost_vs_time = []

    possible_tours = []
    initial_cost = np.inf
    if use_dfs_initialization:
      bt = time.perf_counter()
      possible_tours = get_tours_from_dag_dfs(num_agents, tws, vmax, p0, t0, num_threads, time_limit - (time.perf_counter() - overall_timer_start), tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, np.ones((num_nodes, num_nodes), dtype=bool), demand_per_target, capacity_per_agent, pricing_solver, mtvg, min_dist_planner, only_compute_tour_costs_for_mp_solns)
      at = time.perf_counter()
      dag_dfs_time = at - bt
      if len(possible_tours) == 0:
        assert(time.perf_counter() - overall_timer_start > time_limit)
        initial_cost = np.inf
      else:
        print('Got initial tours')

        initial_cost = np.sum([tour.cost_ub for tour in possible_tours])
        print('Initial cost: %f' %(initial_cost))

    cost_vs_time.append((time.perf_counter() - overall_timer_start, initial_cost))

    incumbent = Incumbent([tour for tour in possible_tours], initial_cost)

    flow_matrix = np.zeros((num_nodes, num_nodes))

    cost_lb_vs_time = []
    cost_lb_vs_time.append((time.perf_counter() - overall_timer_start, 0.))

    search_order = 'depth_first'
    # search_order = 'best_first'

    open_list = []
    root_node = BBNode(np.ones((num_nodes, num_nodes), dtype=bool), 0., 0)
    bt = time.perf_counter()
    if search_order == 'best_first':
      heapq.heappush(open_list, root_node)
    elif search_order == 'depth_first':
      open_list.append(root_node)
    else:
      assert False, 'Search order ' + search_order + ' not recognized'

    at = time.perf_counter()
    bb_open_push_time += at - bt

    expanded_bb_node_count = 0
    generated_bb_node_count = 1 # The root node

    traversing_tours_per_edge = [[np.zeros(0, dtype=int) for node_idx in range(num_nodes)] for node_idx in range(num_nodes)]
    update_traversing_tours_per_edge(possible_tours, np.arange(len(possible_tours)), traversing_tours_per_edge)

    broke_mid_expansion = False
    while len(open_list) and time.perf_counter() - overall_timer_start < time_limit:
      bt = time.perf_counter()
      if search_order == 'best_first':
        bb_node = heapq.heappop(open_list) # Best-first
      elif search_order == 'depth_first':
        bb_node = open_list.pop() # Depth-first
      else:
        assert False, 'Search order ' + search_order + ' not recognized'

      num_column_gen_iters_per_expansion.append(0)

      at = time.perf_counter()
      bb_open_pop_time += at - bt

      expanded_bb_node_count += 1

      bt_expansion = time.perf_counter()

      bt = time.perf_counter()
      if search_order == 'best_first':
        cost_lb = bb_node.cost_lb
      else:
        cost_lb = np.amin([bb_node.cost_lb] + [other_bb_node.cost_lb for other_bb_node in open_list])
      if cost_lb > cost_lb_vs_time[-1][1]:
        cost_lb_vs_time.append((time.perf_counter() - overall_timer_start, cost_lb))
      at = time.perf_counter()
      lb_check_time += at - bt

      bt = time.perf_counter()

      # Filter out tours taking any disallowed edges or not taking any mandatory edges
      valid_tour_mask = np.ones(len(possible_tours), dtype=bool)
      for (node_idx1, node_idx2) in zip(*np.where(np.logical_not(bb_node.allowed_edge_mat))):
        valid_tour_mask[traversing_tours_per_edge[node_idx1][node_idx2]] = False
      restricted_possible_tour_indices_within_possible_tours = np.where(valid_tour_mask)[0]
      restricted_possible_tours = [possible_tours[tour_idx] for tour_idx in restricted_possible_tour_indices_within_possible_tours]

      at = time.perf_counter()
      possible_tours_restriction_time += at - bt

      if use_dfs_initialization:
        bt = time.perf_counter()
        visited_targets_among_restricted_tours = set(chain.from_iterable([tour.target_seq for tour in restricted_possible_tours]))
        at = time.perf_counter()
        visited_targets_among_restricted_tours_comp_time += at - bt

        if len(visited_targets_among_restricted_tours) < num_targets:
          print('restricted_possible_tours doesnt contain feasible solution. Running DAG-DFS again')
          bt = time.perf_counter()
          feasible_tours = get_tours_from_dag_dfs(num_agents, tws, vmax, p0, t0, num_threads, time_limit - (time.perf_counter() - overall_timer_start), tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, bb_node.allowed_edge_mat, demand_per_target, capacity_per_agent, pricing_solver, mtvg, min_dist_planner, only_compute_tour_costs_for_mp_solns)
          at = time.perf_counter()
          dag_dfs_time += at - bt
          if len(feasible_tours) == 0:
            at_expansion = time.perf_counter()
            time_per_bb_expansion.append(at_expansion - bt_expansion)

            if time.perf_counter() - overall_timer_start >= time_limit:
              broke_mid_expansion = True
            continue

          bt = time.perf_counter()
          restricted_possible_tours.extend(feasible_tours)
          possible_tours.extend(feasible_tours)
          update_traversing_tours_per_edge(feasible_tours, np.arange(len(possible_tours) - len(feasible_tours), len(possible_tours)), traversing_tours_per_edge)
          at = time.perf_counter()
          extend_possible_tours_and_restricted_possible_tours_time += at - bt
        else:
          print('restricted_possible_tours already contains feasible solution. No need to run DAG-DFS again')

      add_all_target_resources_from_the_beginning = True
      if add_all_target_resources_from_the_beginning:
        pricing_solver.add_all_target_resources()
      else:
        pricing_solver.remove_target_resources()
      num_loops = 0
      while True:
        # if num_loops == 1:
        #   break
        # assert num_loops == 0, 'Intentional error'
        print('Column gen loop %d, elapsed time = %f' %(num_loops, time.perf_counter() - overall_timer_start))
        # Set up restricted master problem

        num_column_gen_iters_per_expansion[-1] += 1

        bt = time.perf_counter()
        gp_model = gp.Model('restricted_master_problem')
        num_decision_vars = len(restricted_possible_tours)
        soln_lb = np.zeros(num_decision_vars)
        soln_ub = np.inf*np.ones(num_decision_vars)
        theta = gp_model.addMVar(num_decision_vars, name='theta', lb=soln_lb, ub=soln_ub, vtype=GRB.CONTINUOUS)
        gp_model.update()

        linear_constraint_rows = []
        linear_constraint_cols = []
        linear_constraint_vals = []
        linear_constraint_lb = []
        num_linear_constraints = 0
        for target_idx in range(num_targets):
          linear_constraint_cols.append(np.array([tour_idx for tour_idx, tour in enumerate(restricted_possible_tours) if tour.visited_target_mask[target_idx]]))
          linear_constraint_rows.append(num_linear_constraints*np.ones(len(linear_constraint_cols[-1]), dtype=int))
          linear_constraint_vals.append(np.ones(len(linear_constraint_cols[-1])))
          linear_constraint_lb.append([1.])
          num_linear_constraints += 1

        linear_constraint_rows = np.concatenate(linear_constraint_rows)
        linear_constraint_cols = np.concatenate(linear_constraint_cols)
        linear_constraint_vals = np.concatenate(linear_constraint_vals)
        linear_constraint_lb = np.concatenate(linear_constraint_lb)

        A = coo_matrix((linear_constraint_vals, (linear_constraint_rows, linear_constraint_cols)), (num_linear_constraints, num_decision_vars))

        if len(restricted_possible_tours):
          Atheta = A@theta
        else:
          Atheta = np.zeros((linear_constraint_lb.shape[0], 0))@theta

        covering_constraints = gp_model.addConstr(linear_constraint_lb <= Atheta)
        num_agents_constraint = gp_model.addConstr(gp.quicksum(theta) <= num_agents)

        gradient = np.array([tour.cost_lb for tour in restricted_possible_tours])

        if len(restricted_possible_tours):
          gp_model.setObjective(gradient@theta)
        else:
          gp_model.setObjective(0.)

        gp_model.setParam('OutputFlag', 0)
        gp_model.setParam('InfUnbdInfo', 1) # So we can get Farkas duals
        at = time.perf_counter()
        rmp_setup_time += at - bt

        bt = time.perf_counter()
        gp_model.optimize()
        at = time.perf_counter()
        rmp_solve_time += at - bt

        if gp_model.status == GRB.INFEASIBLE:
          if use_dfs_initialization:
            assert(only_compute_tour_costs_for_mp_solns or num_loops == 0)
            print('restricted_possible_tours doesnt contain feasible solution. Running DAG-DFS again')
            bt = time.perf_counter()
            feasible_tours = get_tours_from_dag_dfs(num_agents, tws, vmax, p0, t0, num_threads, time_limit - (time.perf_counter() - overall_timer_start), tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, bb_node.allowed_edge_mat, demand_per_target, capacity_per_agent, pricing_solver, mtvg, min_dist_planner, only_compute_tour_costs_for_mp_solns)
            at = time.perf_counter()
            dag_dfs_time += at - bt
            if len(feasible_tours) == 0:
              if time.perf_counter() - overall_timer_start >= time_limit:
                broke_mid_expansion = True
              break

            bt = time.perf_counter()
            restricted_possible_tours.extend(feasible_tours)
            possible_tours.extend(feasible_tours)
            update_traversing_tours_per_edge(feasible_tours, np.arange(len(possible_tours) - len(feasible_tours), len(possible_tours)), traversing_tours_per_edge)
            at = time.perf_counter()
            extend_possible_tours_and_restricted_possible_tours_time += at - bt
            continue

          print('RMP infeasible. Running Farkas pricing')
          farkas_pricing = True
          integer_feasible = False

          cost_lb = np.inf
          wcost_lb_better_than_incumbent = False

          if time.perf_counter() - overall_timer_start >= time_limit:
            broke_mid_expansion = True
            break

          # Gurobi's Farkas duals follow the opposite sign convention of their regular duals, i.e.
          # they have nonnegative Farkas duals for constraints with < sense and nonpositive Farkas duals
          # for constraints with > sense
          dual_soln = -np.concatenate((covering_constraints.FarkasDual, [num_agents_constraint.FarkasDual]))
          assert(np.all(-covering_constraints.FarkasDual > -1e-4) and -num_agents_constraint.FarkasDual < 1e-4)
          assert(covering_constraints.FarkasDual@linear_constraint_lb + num_agents_constraint.FarkasDual*num_agents < 1e-4)
        else:
          farkas_pricing = False
          tol = 1e-4
          bt = time.perf_counter()
          integer_feasible = np.all(np.logical_or(theta.x < tol, theta.x > 1 - tol))
          at = time.perf_counter()
          integer_feas_check_time += at - bt

          if integer_feasible:
            primal_soln = theta.x > 0.5
            selected_tours = [restricted_possible_tours[tour_idx] for tour_idx in range(len(restricted_possible_tours)) if primal_soln[tour_idx]]
            cost_ub = np.sum([tour.cost_ub for tour in selected_tours])
            if cost_ub < incumbent.cost:
              incumbent = Incumbent(selected_tours, cost_ub)
              print('Integer solution. New incumbent with cost %f' %(cost_ub))
              cost_vs_time.append((time.perf_counter() - overall_timer_start, cost_ub))

            # Compute the lower bound differently for integer solutions to avoid a numerical issue. Specifically, cost_lb, as computed by gurobi, is gradient@theta.x.
            # But I observed a case where this was slightly smaller than the sum of selected tour cost lower bounds, as defined below (it was 5.684341886080802e-14 smaller).
            # So in this case, the gurobi cost lower bound was better than the incumbent, but the sum of selected tour lower bounds wasn't, and thus the sum of upper bounds wasn't better than the incumbent.
            # In fact, the selected tour set was the same as the incumbent's.
            # Thus, we didn't update the incumbent. Furthermore, all the tours were well-bounded.
            # So we got to the later tour bound refinement code and didn't refine any tour bounds, and then assert(refined_some_tour_bounds) failed
            cost_lb = np.sum([tour.cost_lb for tour in selected_tours])
            wcost_lb_better_than_incumbent = subopt_factor*cost_lb < incumbent.cost
          else:
            cost_lb = gp_model.getObjective().getValue()
            wcost_lb_better_than_incumbent = subopt_factor*cost_lb < incumbent.cost

          if time.perf_counter() - overall_timer_start >= time_limit:
            broke_mid_expansion = True
            break

          # Get optimal dual solution
          dual_soln = np.concatenate((covering_constraints.Pi, [num_agents_constraint.Pi]))
          assert(np.all(covering_constraints.Pi > -1e-4) and num_agents_constraint.Pi < 1e-4)
          # print('RMP primal solution:', primal_soln)
          # print('RMP dual solution:', dual_soln)
          # print()

          dual_vars_per_column_gen_iter.append(dual_soln)

        # Solve pricing problem to find a tour such that if we added it to the restricted master problem, the dual solution above would be dual infeasible
        new_target_seqs = VectorOfVectorXls()
        interception_time_seq_per_new_target_seq = VectorOfVectorXds()
        cost_lb_per_new_target_seq = VectorOfDoubles()
        cost_ub_per_new_target_seq = VectorOfDoubles()
        bt = time.perf_counter()

        pricing_solver.solve(new_target_seqs, interception_time_seq_per_new_target_seq, cost_lb_per_new_target_seq, cost_ub_per_new_target_seq, dual_soln, False, bb_node.allowed_edge_mat, num_target_seqs_to_return, max_labels_per_node, time_limit - (time.perf_counter() - overall_timer_start), farkas_pricing, False, False, use_dominance_not_at_depot, use_dominance_at_depot, use_partial_dominance)
        print('done pricing invocation')
        reached_memory_limit = pricing_solver.get_reached_memory_limit()
        pricing_was_incomplete = max_labels_per_node != -1

        if len(new_target_seqs) == 0 and pricing_was_incomplete and not reached_memory_limit and (use_lb_heuristic_pricing or use_ub_heuristic_pricing):
          if use_lb_heuristic_pricing and use_ub_heuristic_pricing:
            print('LB-or-UB-heuristic pricing')
          elif use_lb_heuristic_pricing:
            print('LB-heuristic pricing')
          elif use_ub_heuristic_pricing:
            print('UB-heuristic pricing')

          new_target_seqs = VectorOfVectorXls()
          interception_time_seq_per_new_target_seq = VectorOfVectorXds()
          cost_lb_per_new_target_seq = VectorOfDoubles()
          cost_ub_per_new_target_seq = VectorOfDoubles()

          pricing_solver.solve(new_target_seqs, interception_time_seq_per_new_target_seq, cost_lb_per_new_target_seq, cost_ub_per_new_target_seq, dual_soln, False, bb_node.allowed_edge_mat, num_target_seqs_to_return, -1, time_limit - (time.perf_counter() - overall_timer_start), farkas_pricing, use_lb_heuristic_pricing, use_ub_heuristic_pricing, True, True, use_partial_dominance)

          reached_memory_limit = pricing_solver.get_reached_memory_limit()
          pricing_was_incomplete = True

        if len(new_target_seqs) == 0 and pricing_was_incomplete and not reached_memory_limit:
          new_target_seqs = VectorOfVectorXls()
          interception_time_seq_per_new_target_seq = VectorOfVectorXds()
          cost_lb_per_new_target_seq = VectorOfDoubles()
          cost_ub_per_new_target_seq = VectorOfDoubles()
          if max_labels_per_node != -1:
            print('Removing the limit on the number of labels per node')
          dominance_check_before_push_time_before = pricing_solver.get_dominance_check_before_push_time()
          dominance_filter_time_before = pricing_solver.get_dominance_filter_time()
          bt1 = time.perf_counter()
          pricing_solver.solve(new_target_seqs, interception_time_seq_per_new_target_seq, cost_lb_per_new_target_seq, cost_ub_per_new_target_seq, dual_soln, False, bb_node.allowed_edge_mat, num_target_seqs_to_return, -1, time_limit - (time.perf_counter() - overall_timer_start), farkas_pricing, False, False, use_dominance_not_at_depot, use_dominance_at_depot, use_partial_dominance)
          at1 = time.perf_counter()
          complete_pricing_time += at1 - bt1
          num_complete_pricing_calls += 1

          dominance_check_before_push_time_after = pricing_solver.get_dominance_check_before_push_time()
          dominance_filter_time_after = pricing_solver.get_dominance_filter_time()
          complete_pricing_dominance_check_before_push_time += dominance_check_before_push_time_after - dominance_check_before_push_time_before
          complete_pricing_dominance_filter_time += dominance_filter_time_after - dominance_filter_time_before
          reached_memory_limit = pricing_solver.get_reached_memory_limit()

        at = time.perf_counter()
        time_per_pricing_invocation.append(at - bt)
        pricing_time += at - bt
        expanded_bb_node_per_pricing_invocation.append(expanded_bb_node_count)

        assert(np.all(np.array(cost_lb_per_new_target_seq) >= 0))
        assert(np.all(np.array(cost_ub_per_new_target_seq) >= np.array(cost_lb_per_new_target_seq) - 1e-3)) # The 1e-3 tolerance was needed in mt_vrp_o_branch_and_price_fast_tw.py. See the corresponding comment there

        '''
        print('target sequences returned by continuous pricing')
        for target_seq in new_target_seqs:
          print(repr(target_seq))
        '''

        num_returned_tours_per_pricing_call.append(len(new_target_seqs))

        if time.perf_counter() - overall_timer_start >= time_limit or reached_memory_limit:
          broke_mid_expansion = True
          break

        if len(new_target_seqs) == 0:
          print('No tours with negative reduced cost')

          if not wcost_lb_better_than_incumbent:
            print('w times node lower bound >= upper bound. Pruning')
            num_pruned_bb_nodes += 1
            depth_per_pruned_bb_node.append(bb_node.depth)
            break

          if only_compute_tour_costs_for_mp_solns and (integer_feasible or not only_compute_tour_costs_for_int_feas_solns):
            if integer_feasible:
              print('Found possible new incumbent with lower bound = %f. Computing bounded-suboptimal cost' %(cost_lb))
            else:
              print('MP solution with lower bound = %f. Computing bounded-suboptimal cost' %(cost_lb))
            primal_soln = theta.x > tol
            selected_tour_indices = np.where(primal_soln)[0]
            selected_tours = [restricted_possible_tours[tour_idx] for tour_idx in selected_tour_indices]
            refined_some_tour_bounds = False
            tour_indices_to_delete = []
            for tour_idx, tour in zip(selected_tour_indices, selected_tours):
              if tour.cost_ub > subopt_factor*tour.cost_lb:
                # Tour bounds have not been refined
                wp_seq = VectorOfVectorXds()
                print('Refining bounds for the following tour')
                print(np.concatenate(([num_targets], tour.target_seq, [num_targets])))
                refinement_succeeded = np.zeros(1, dtype=bool)
                prev_tour_cost_lb = tour.cost_lb
                prev_tour_cost_ub = tour.cost_ub
                bt1 = time.perf_counter()
                augmented_target_seq = np.concatenate(([num_targets], tour.target_seq, [num_targets]))
                ub_lb = min_dist_planner.solve_target_seq(wp_seq, augmented_target_seq, time_limit - (time.perf_counter() - overall_timer_start), np.inf, refinement_succeeded)
                at1 = time.perf_counter()
                this_tour_refinement_time = at1 - bt1
                if refinement_succeeded:
                  tour.cost_ub = ub_lb[0]
                  tour.cost_lb = ub_lb[1]
                  tour.interception_time_seq = np.array([wp[2] for wp in wp_seq])
                  
                  if subopt_factor > 1. and not refine_bounds:
                    # It is possible that we run solve_target_seq using wIxG* and the lower bound from wIxG* is worse than the lower bound from segmentation.
                    # Same deal with upper bound
                    if tour.cost_lb < prev_tour_cost_lb:
                      tour.cost_lb = prev_tour_cost_lb
                    if tour.cost_ub > prev_tour_cost_ub:
                      tour.cost_ub = prev_tour_cost_ub
                else:
                  assert(time.perf_counter() - overall_timer_start > time_limit)
                pricing_solver.add_tour_to_tour_cost_tree(augmented_target_seq, tour.cost_lb, tour.cost_ub, np.array([wp[2] for wp in wp_seq]))
                if time.perf_counter() - overall_timer_start < time_limit:
                  refinement_time_per_tour.append(this_tour_refinement_time)
                  num_lazily_refined_tours += 1
                refined_some_tour_bounds = True

                if np.isinf(tour.cost_lb):
                  tour_indices_to_delete.append(tour_idx)

            if time.perf_counter() - overall_timer_start >= time_limit:
              broke_mid_expansion = True
              break

            tour_indices_to_delete = np.array(tour_indices_to_delete)
            for idx_within_tour_indices_to_delete in range(len(tour_indices_to_delete)):
              tour_idx = tour_indices_to_delete[idx_within_tour_indices_to_delete]
              restricted_possible_tours = restricted_possible_tours[:tour_idx] + restricted_possible_tours[tour_idx + 1:]
              delete_idx_in_possible_tours = restricted_possible_tour_indices_within_possible_tours[tour_idx]
              possible_tours = possible_tours[:delete_idx_in_possible_tours] + possible_tours[delete_idx_in_possible_tours + 1:]
              restricted_possible_tour_indices_within_possible_tours = np.concatenate((restricted_possible_tour_indices_within_possible_tours[:tour_idx], restricted_possible_tour_indices_within_possible_tours[tour_idx + 1:] - 1))
              for node_idx1, node_idx2 in product(range(num_nodes), range(num_nodes)):
                if node_idx1 == node_idx2:
                  continue

                mask = traversing_tours_per_edge[node_idx1][node_idx2] != delete_idx_in_possible_tours
                traversing_tours_per_edge[node_idx1][node_idx2] = traversing_tours_per_edge[node_idx1][node_idx2][mask]
                mask = traversing_tours_per_edge[node_idx1][node_idx2] > delete_idx_in_possible_tours
                traversing_tours_per_edge[node_idx1][node_idx2][mask] -= 1

              mask = tour_indices_to_delete > tour_idx
              tour_indices_to_delete[mask] -= 1

            if integer_feasible:
              if not refined_some_tour_bounds:
                # On data/02_27_2026/mt_vrp_o_instances_map_size_30/targ18_win50_random_seed17_occprob0.2_vmaxa4.0_2win_3agents/ with GCS search with w = 1.01 and
                # 16 segments per target, we run into an issue where w*cost_lb < incumbent.cost, but the sum of upper bounds equals the incumbent cost.
                # Each individual tour in the solution is well-bounded, and in the GCS search we set the lower bounds = upper bound/w. This makes it so that
                # multiplying the sum of lower bounds by w gets us something approximately 6e-14 less than the sum of upper bounds. This causes us not to
                # refine bounds
                assert(subopt_factor*np.sum([tour.cost_lb for tour in selected_tours]) > np.sum([tour.cost_ub for tour in selected_tours]) - 1e-4)

            cost = np.sum([tour.cost_ub for tour in selected_tours])

            if integer_feasible:
              if cost < incumbent.cost:
                incumbent = Incumbent(selected_tours, cost)
                print('Integer solution. New incumbent with cost %f' %(cost))
                cost_vs_time.append((time.perf_counter() - overall_timer_start, cost))
              else:
                print('Integer solution has cost = %f (not better than incumbent)' %(cost))

            if refined_some_tour_bounds:
              # We need to solve the RMP again, since now the cost coefficients for some tours increased
              continue

          if integer_feasible:
            # No need to branch
            break

          # Find edge with flow closest to 0.5
          bt = time.perf_counter()
          flow_matrix[:] = 0.
          for tour_theta, tour in zip(theta.x, restricted_possible_tours):
            if len(tour.target_seq) == 0:
              continue
            for (target_idx1, target_idx2) in zip(tour.target_seq[:-1], tour.target_seq[1:]):
              flow_matrix[target_idx1, target_idx2] += tour_theta

              assert(bb_node.allowed_edge_mat[target_idx1, target_idx2])

            flow_matrix[num_targets, tour.target_seq[0]] += tour_theta

            assert(bb_node.allowed_edge_mat[num_targets, tour.target_seq[0]])

            flow_matrix[tour.target_seq[-1], num_targets] += tour_theta

            assert(bb_node.allowed_edge_mat[tour.target_seq[-1], num_targets])
          at = time.perf_counter()
          flow_matrix_comp_time += at - bt

          bt = time.perf_counter()

          dist_from_half = np.abs(flow_matrix - 0.5)
          # Don't branch on edges incident to depot
          dist_from_half[:, num_targets] = np.inf
          dist_from_half[num_targets] = np.inf
          min_flattened_idx = np.argmin(dist_from_half)
          branching_edge = (min_flattened_idx//num_nodes, min_flattened_idx%num_nodes)
          # Make sure that by not branching on an edge incident to the depot, we are branching on an edge with integer flow
          # assert dist_from_half[branching_edge[0], branching_edge[1]] < 0.5 - tol, dist_from_half[branching_edge[0], branching_edge[1]]
          if dist_from_half[branching_edge[0], branching_edge[1]] >= 0.5 - tol:
            # If edge with most fractional flow has integer flow, we need a tie-breaking procedure (there is no experiment in the ICAPS or IROS or RA-L submissions
            # where this was needed)
            branching_edge = select_branching_edge_if_dist_from_half_is_more_than_half(dist_from_half, allowed_edge_mat)
            fractional_solution_with_all_integral_flows = True

          at = time.perf_counter()
          branching_edge_selection_time += at - bt

          bt = time.perf_counter()

          # print(bb_node.allowed_edge_mat[branching_edge[0], branching_edge[1]])
          print('Fractional solution. Branching on edge', branching_edge, 'with flow', flow_matrix[branching_edge[0], branching_edge[1]])
          allowed_edge_mat = np.copy(bb_node.allowed_edge_mat)
          allowed_edge_mat[branching_edge[0], branching_edge[1]] = False
          successor1 = BBNode(allowed_edge_mat, cost_lb, bb_node.depth + 1)

          allowed_edge_mat = np.copy(bb_node.allowed_edge_mat)
          allowed_edge_mat[branching_edge[0]] = False
          allowed_edge_mat[:, branching_edge[1]] = False
          allowed_edge_mat[branching_edge[0], branching_edge[1]] = True

          successor2 = BBNode(allowed_edge_mat, cost_lb, bb_node.depth + 1)

          at = time.perf_counter()
          bb_succ_gen_time += at - bt

          bt = time.perf_counter()

          if search_order == 'best_first':
            heapq.heappush(open_list, successor1)
            heapq.heappush(open_list, successor2)
          elif search_order == 'depth_first':
            open_list.append(successor1)
            open_list.append(successor2)
          else:
            assert False, 'Search order ' + search_order + ' not recognized'

          at = time.perf_counter()
          bb_open_push_time += at - bt

          generated_bb_node_count += 2

          break

        new_tours = [Tour(new_target_seq, num_targets, cost_ub, cost_lb, interception_time_seq) for new_target_seq, cost_lb, cost_ub, interception_time_seq in zip(new_target_seqs, cost_lb_per_new_target_seq, cost_ub_per_new_target_seq, interception_time_seq_per_new_target_seq)]
        if not only_compute_tour_costs_for_mp_solns:
          for cost_lb, ub in zip(cost_lb_per_new_target_seq, cost_ub_per_new_target_seq):
            assert(ub <= subopt_factor*cost_lb)

        bt = time.perf_counter()
        for new_target_seq in new_target_seqs:
          assert(np.sum(demand_per_target[new_target_seq]) <= capacity_per_agent)

        for new_tour in new_tours:
          for (target_idx1, target_idx2) in zip(new_tour.target_seq[:-1], new_tour.target_seq[1:]):
            assert(bb_node.allowed_edge_mat[target_idx1, target_idx2])

          assert(bb_node.allowed_edge_mat[num_targets, new_tour.target_seq[0]])
          assert(bb_node.allowed_edge_mat[new_tour.target_seq[-1], num_targets])

        at = time.perf_counter()
        capacity_and_allowed_edge_assertion_time += at - bt

        bt = time.perf_counter()

        restricted_possible_tours.extend(new_tours)
        restricted_possible_tour_indices_within_possible_tours = np.concatenate((restricted_possible_tour_indices_within_possible_tours, len(possible_tours) + np.arange(len(new_tours))))
        possible_tours.extend(new_tours)
        update_traversing_tours_per_edge(new_tours, np.arange(len(possible_tours) - len(new_tours), len(possible_tours)), traversing_tours_per_edge)

        at = time.perf_counter()
        extend_possible_tours_and_restricted_possible_tours_time += at - bt

        num_loops += 1
        
      at_expansion = time.perf_counter()
      time_per_bb_expansion.append(at_expansion - bt_expansion)
      depth_per_bb_expansion.append(bb_node.depth)

    print('Done planning')
    print('Selected tours')
    for tour in incumbent.tours:
      print(repr(tour.target_seq))

    got_bounded_suboptimal_soln_or_proved_infeasible = len(open_list) == 0 and not broke_mid_expansion
    if got_bounded_suboptimal_soln_or_proved_infeasible:
      cost_lb_vs_time.append((time.perf_counter() - overall_timer_start, incumbent.cost/subopt_factor))
      print('Found and proved bounded-suboptimal solution or proved instance infeasible')
    else:
      print('Did not find and prove bounded-suboptimal solution')

    planning_time = time.perf_counter() - overall_timer_start
    cost_lb = cost_lb_vs_time[-1][1]
    cost = np.sum([tour.cost_ub for tour in incumbent.tours]) if np.isfinite(incumbent.cost) else np.inf
    print(incumbent)
    print('Planning time = %f, cost = %f, cost_lb = %f' %(planning_time, cost, cost_lb))

    tour_cost_comp_time = min_dist_planner.get_total_solve_time()

    dim_q = tw_p0.shape[1]

    # Populate target_interception_times, time_seq_per_agent, and pos_seq_per_agent
    home = os.path.expanduser("~")
    polyanya_wrapper = PolyanyaWrapper(occupancy.astype(bool).transpose(), \
                                       home + '/polyanya/anyangle/polyanya/', \
                                       repo_path + '/data/tmp/')

    target_interception_times = np.inf*np.ones(num_targets)
    time_seq_per_agent = []
    pos_seq_per_agent = []
    for agent_idx, tour in enumerate(incumbent.tours):
      wp_seq = np.zeros((tour.interception_time_seq.shape[0], dim_q + 1))
      tmp_target_seq = np.concatenate(([num_targets], tour.target_seq, [num_targets]))
      for seq_idx, (target_idx, t) in enumerate(zip(tmp_target_seq, tour.interception_time_seq)):
        if target_idx == num_targets:
          wp_seq[seq_idx, :2] = p0
        else:
          found = False
          for tw_idx in target_to_tw_ptr[target_idx]:
            if tws[tw_idx, 0] <= t <= tws[tw_idx, 1]:
              wp_seq[seq_idx, :2] = tw_p0[tw_idx] + tw_vels[tw_idx]*t
              found = True
              break

          if not found:
            # We can run into this case when using IxG* or wIxG* because of solver tolerances.
            # We can run into this case when using segmentation refinement because the segment
            # end times are computed as segment start time + delta t, where delta t is the duration
            # of the segment. This can cause the last segment to end after the time window ends, due
            # to floating point arithmetic. And while the upper bound trajectories are computed using
            # segment start points, subdividing the final segment repeatedly makes the start point
            # approach the end point, and thus it may go past the time window end
            found = False
            for tw_idx in target_to_tw_ptr[target_idx]:
              if tws[tw_idx, 0] - 1e-4 <= t <= tws[tw_idx, 1] + 1e-4:
                wp_seq[seq_idx, :2] = tw_p0[tw_idx] + tw_vels[tw_idx]*t
                found = True
                break

            assert(found)

        wp_seq[seq_idx, 2] = t

      for target_idx, wp in zip(tmp_target_seq, wp_seq):
        if target_idx == num_targets:
          continue
        target_interception_times[target_idx] = wp[2]

      pos_seq = [p0]
      time_seq = [t0]
      cost_check = 0.
      target_idx1 = num_targets
      for seq_idx1, (wp1, wp2, target_idx2) in enumerate(zip(wp_seq[:-1], wp_seq[1:], tmp_target_seq[1:])):
        seq_idx2 = seq_idx1 + 1

        start = np.zeros(2)
        start[0] = (wp1[0] - map_lb[0])/cell_size_x
        start[1] = (wp1[1] - map_lb[1])/cell_size_y

        goal = np.zeros(2)
        goal[0] = (wp2[0] - map_lb[0])/cell_size_x
        goal[1] = (wp2[1] - map_lb[1])/cell_size_y

        path = polyanya_wrapper.shortest_path(start, goal)
        assert(len(path))
        path[:, 0] = path[:, 0]*cell_size_x + map_lb[0]
        path[:, 1] = path[:, 1]*cell_size_y + map_lb[1]

        path_dist = 0.
        for pos in path:
          dist = np.linalg.norm(pos - pos_seq[-1])
          path_dist += dist
          delta_t = dist/vmax
          time_seq.append(time_seq[-1] + delta_t)
          pos_seq.append(pos)

        assert path_dist <= vmax*(wp2[2] - wp1[2]) + 1e-2, (path_dist, vmax*(wp2[2] - wp1[2]))
        cost_check += path_dist

        if target_idx2 == num_targets:
          assert(np.all(np.abs(wp2[:2] - p0) < 1e-2))
        else:
          # Handle waiting for target
          pos_seq.append(pos_seq[-1])
          time_seq.append(wp2[2])

      pos_seq_per_agent.append(np.array(pos_seq))
      time_seq_per_agent.append(np.array(time_seq))
      if subopt_factor == 1:
        # If subopt_factor > 1, polyanya may find a shorter path between interception points than wIxG* found, so this assertion won't hold in general.
        # In particular, it fails for data/02_27_2026/mt_vrp_o_instances_map_size_30//targ15_win50_random_seed4_occprob0.2_vmaxa4.0_2win_3agents/
        assert abs(tour.cost_ub - cost_check) < 1e-2, (tour.cost_ub, cost_check)

    assert(np.isinf(incumbent.cost) or np.all(np.isfinite(target_interception_times)))

    for agent_idx in range(len(incumbent.tours), num_agents):
      time_seq_per_agent.append(t0*np.ones(1))
      pos_seq_per_agent.append(np.array([p0]))

    target_seq_per_agent = [tour.target_seq for tour in incumbent.tours] + \
                       [np.zeros(0, dtype=int) for agent_idx in range(len(incumbent.tours), num_agents)]

    print('rmp setup time = %f' %(rmp_setup_time))
    print('rmp solve time = %f' %(rmp_solve_time))
    print('pricing time = %f' %(pricing_time))

    initial_cand_successor_pruning_time = pricing_solver.get_initial_cand_successor_pruning_time()
    successor_generation_time = pricing_solver.get_successor_generation_time()
    sum_of_slowest_thread_successor_generation_times = pricing_solver.get_sum_of_slowest_thread_successor_generation_times()
    dominance_check_before_push_time = pricing_solver.get_dominance_check_before_push_time()
    dominance_filter_time = pricing_solver.get_dominance_filter_time()
    backpointer_traversal_time = pricing_solver.get_backpointer_traversal_time()
    resource_vec_population_time = pricing_solver.get_resource_vec_population_time()
    label_creation_time = pricing_solver.get_label_creation_time()
    labels_per_node_update_time = pricing_solver.get_labels_per_node_update_time()
    bellman_update_time = pricing_solver.get_bellman_update_time()
    open_pop_push_time = pricing_solver.get_open_pop_push_time()
    pricing_time_measured_by_pricing_solver = pricing_solver.get_pricing_time()

    augment_vgraph_time = refined_tw_segmentation.get_augment_vgraph_time()
    segment_pairs_for_cost_lb_time = refined_tw_segmentation.get_segment_pairs_for_cost_lb_time()
    segment_cost_lb_mat_time = refined_tw_segmentation.get_segment_cost_lb_mat_time()
    remove_vgraph_nodes_time = refined_tw_segmentation.get_remove_vgraph_nodes_time()

    num_labels_pruned_before_accept_via_dominance = pricing_solver.get_num_labels_pruned_before_accept_via_dominance()
    num_labels_filtered_via_dominance = pricing_solver.get_num_labels_filtered_via_dominance()

    print('initial_cand_successor_pruning_time = %d' %(initial_cand_successor_pruning_time))
    print('Pricing successor generation time (part of the pricing time) = %f' %(successor_generation_time))
    print('Pricing, sum of slowest thread successor generation times (part of the pricing time) = %f' %(sum_of_slowest_thread_successor_generation_times))
    print('Dominance check before push time (part of the pricing time) = %f' %(dominance_check_before_push_time))
    print('Dominance filter time (part of the pricing time) = %f' %(dominance_filter_time))
    print('Backpointer traversal time (part of the pricing time) = %f' %(backpointer_traversal_time))
    print('Resource vector population time (part of the pricing time) = %f' %(resource_vec_population_time))
    print('Label creation time (part of the pricing time) = %f' %(label_creation_time))
    print('Labels per node update time (part of the pricing time) = %f' %(labels_per_node_update_time))
    print('Bellman update time (part of the pricing time) = %f' %(bellman_update_time))
    print('Lower bound check time = %f' %(lb_check_time))
    print('Integer feasibility check time = %f' %(integer_feas_check_time))
    print('flow_matrix_comp_time = %f' %(flow_matrix_comp_time))
    print('branching_edge_selection_time = %f' %(branching_edge_selection_time))
    print('bb_succ_gen_time = %f' %(bb_succ_gen_time))
    print('bb_open_push_time = %f' %(bb_open_push_time))
    print('bb_open_pop_time = %f' %(bb_open_pop_time))
    print('possible_tours_restriction_time = %f' %(possible_tours_restriction_time))
    print('open_pop_push_time = %f' %(open_pop_push_time))
    print('pricing_time_measured_by_pricing_solver = %f' %(pricing_time_measured_by_pricing_solver))
    print('Complete pricing time = %f' %(complete_pricing_time))
    print('num_complete_pricing_calls = %d' %(num_complete_pricing_calls))
    print('complete_pricing_dominance_check_before_push_time = %f' %(complete_pricing_dominance_check_before_push_time))
    print('complete_pricing_dominance_filter_time = %f' %(complete_pricing_dominance_filter_time))
    print('pricing_solver_construction_time = %f' %(pricing_solver_construction_time))
    print('visited_targets_among_restricted_tours_comp_time = %f' %(visited_targets_among_restricted_tours_comp_time))
    print('number of tours generated = %d' %(len(possible_tours)))
    print('num_labels_pruned_before_accept_via_dominance = %d' %(num_labels_pruned_before_accept_via_dominance))
    print('num_labels_filtered_via_dominance = %d' %(num_labels_filtered_via_dominance))
    print('total number of labels pruned via dominance = %d' %(num_labels_pruned_before_accept_via_dominance + num_labels_filtered_via_dominance))
    print('num_pricing_expansions = %d' %(pricing_solver.get_num_expansions()))
    print('tour_cost_comp_time = %f' %(tour_cost_comp_time))
    print('augment_vgraph_time = %f' %(augment_vgraph_time))
    print('segment_pairs_for_cost_lb_time = %f' %(segment_pairs_for_cost_lb_time))
    print('segment_cost_lb_mat_time = %f' %(segment_cost_lb_mat_time))
    print('remove_vgraph_nodes_time = %f' %(remove_vgraph_nodes_time))
    print('segment_start_dist_mat_time = %f' %(refined_tw_segmentation.get_segment_start_dist_mat_time()))
    print('segment_start_cost_mat_time = %f' %(refined_tw_segmentation.get_segment_start_cost_mat_time()))
    print('critical_point_dist_mat_time = %f' %(refined_tw_segmentation.get_critical_point_dist_mat_time()))
    print('critical_point_segment_start_dist_mat_time = %f' %(refined_tw_segmentation.get_critical_point_segment_start_dist_mat_time()))
    print('refinement_time_besides_matrix_recomputation = %f' %(refined_tw_segmentation.get_refinement_time_besides_matrix_recomputation()))
    print('cost_lb_mat_alloc_time = %f' %(refined_tw_segmentation.get_cost_lb_mat_alloc_time()))
    print('lb_ub_search_time = %f' %(min_dist_planner.get_lb_ub_search_time()))
    print('max_polyanya_query_time = %f' %(refined_tw_segmentation.get_max_polyanya_query_time()))
    print('Number of expanded bb nodes = %d' %(expanded_bb_node_count))
    print('Number of generated bb nodes = %d' %(generated_bb_node_count))
    print('Number of pruned bb nodes = %d' %(num_pruned_bb_nodes))

    '''
    for target_seq in [np.array([6, 4, 0, 9]), np.array([ 8,  3,  7, 11]), np.array([ 2,  5,  1, 10])]:
      print('Seeing if we found target_seq =', target_seq)
      for tour in possible_tours:
        if len(target_seq) == len(tour.target_seq) and np.all(target_seq == tour.target_seq):
          print('Found')
    '''

    if do_save:
      log_dict = dict()
      log_dict['target_interception_times'] = target_interception_times
      log_dict['target_seq_per_agent'] = target_seq_per_agent
      log_dict['time_seq_per_agent'] = time_seq_per_agent
      log_dict['pos_seq_per_agent'] = pos_seq_per_agent
      log_dict['cost'] = cost
      log_dict['cost_lb'] = cost_lb
      log_dict['planning_time'] = planning_time
      log_dict['search_order'] = search_order
      log_dict['time_limit'] = time_limit
      log_dict['got_bounded_suboptimal_soln_or_proved_infeasible'] = got_bounded_suboptimal_soln_or_proved_infeasible
      log_dict['rmp_setup_time'] = rmp_setup_time
      log_dict['rmp_solve_time'] = rmp_solve_time
      log_dict['pricing_time'] = pricing_time
      log_dict['time_per_pricing_invocation'] = np.array(time_per_pricing_invocation)
      if use_dfs_initialization:
        log_dict['dag_dfs_time'] = dag_dfs_time
      log_dict['demand_per_target'] = demand_per_target
      log_dict['capacity_per_agent'] = capacity_per_agent
      log_dict['cost_vs_time'] = np.array(cost_vs_time)
      log_dict['cost_lb_vs_time'] = np.array(cost_lb_vs_time)
      log_dict['num_tours_generated'] = len(possible_tours)

      log_dict['initial_cand_successor_pruning_time'] = initial_cand_successor_pruning_time
      log_dict['successor_generation_time'] = successor_generation_time
      log_dict['sum_of_slowest_thread_successor_generation_times'] = sum_of_slowest_thread_successor_generation_times
      log_dict['dominance_check_before_push_time'] = dominance_check_before_push_time
      log_dict['dominance_filter_time'] = dominance_filter_time
      log_dict['backpointer_traversal_time'] = backpointer_traversal_time
      log_dict['resource_vec_population_time'] = resource_vec_population_time
      log_dict['label_creation_time'] = label_creation_time
      log_dict['labels_per_node_update_time'] = labels_per_node_update_time
      log_dict['bellman_update_time'] = bellman_update_time
      log_dict['open_pop_push_time'] = open_pop_push_time
      log_dict['pricing_time_measured_by_pricing_solver'] = pricing_time_measured_by_pricing_solver

      log_dict['lb_check_time'] = lb_check_time
      log_dict['integer_feas_check_time'] = integer_feas_check_time
      log_dict['flow_matrix_comp_time'] = flow_matrix_comp_time
      log_dict['branching_edge_selection_time'] = branching_edge_selection_time
      log_dict['bb_succ_gen_time'] = bb_succ_gen_time
      log_dict['bb_open_push_time'] = bb_open_push_time
      log_dict['bb_open_pop_time'] = bb_open_pop_time
      log_dict['possible_tours_restriction_time'] = possible_tours_restriction_time
      log_dict['segment_cost_lb_mat_time'] = segment_cost_lb_mat_time
      log_dict['refined_tw_segmentation_construction_time'] = refined_tw_segmentation_construction_time
      log_dict['capacity_and_allowed_edge_assertion_time'] = capacity_and_allowed_edge_assertion_time
      log_dict['extend_possible_tours_and_restricted_possible_tours_time'] = extend_possible_tours_and_restricted_possible_tours_time
      log_dict['num_complete_pricing_calls'] = num_complete_pricing_calls
      log_dict['complete_pricing_time'] = complete_pricing_time
      log_dict['complete_pricing_dominance_check_before_push_time'] = complete_pricing_dominance_check_before_push_time
      log_dict['complete_pricing_dominance_filter_time'] = complete_pricing_dominance_filter_time
      log_dict['pricing_solver_construction_time'] = pricing_solver_construction_time
      log_dict['visited_targets_among_restricted_tours_comp_time'] = visited_targets_among_restricted_tours_comp_time

      log_dict['num_labels_pruned_before_accept_via_dominance'] = num_labels_pruned_before_accept_via_dominance
      log_dict['num_labels_filtered_via_dominance'] = num_labels_filtered_via_dominance

      log_dict.update(params_dict)

      log_dict['expanded_bb_node_count'] = expanded_bb_node_count
      log_dict['generated_bb_node_count'] = generated_bb_node_count
      log_dict['num_pruned_bb_nodes'] = num_pruned_bb_nodes
      log_dict['depth_per_pruned_bb_node'] = np.array(depth_per_pruned_bb_node)

      log_dict['num_column_gen_iters_per_expansion'] = np.array(num_column_gen_iters_per_expansion)
      log_dict['max_recorded_labels_per_node'] = np.array(pricing_solver.get_max_recorded_labels_per_node())

      log_dict['num_returned_tours_per_pricing_call'] = np.array(num_returned_tours_per_pricing_call)
      log_dict['num_pricing_expansions'] = pricing_solver.get_num_expansions()
      log_dict['tour_cost_comp_time'] = tour_cost_comp_time
      log_dict['fractional_solution_with_all_integral_flows'] = fractional_solution_with_all_integral_flows
      log_dict['num_f_vals_computed_per_gcs_search'] = min_dist_planner.get_num_f_vals_computed_per_call()
      log_dict['num_expansions_per_gcs_search'] = min_dist_planner.get_num_expansions_per_call()
      log_dict['heuristic_fitting_time'] = min_dist_planner.get_heuristic_fitting_time()

      log_dict['expanded_bb_node_per_pricing_invocation'] = np.array(expanded_bb_node_per_pricing_invocation)

      log_dict['time_per_bb_expansion'] = np.array(time_per_bb_expansion)
      log_dict['depth_per_bb_expansion'] = np.array(depth_per_bb_expansion)

      log_dict['reached_memory_limit'] = reached_memory_limit

      log_dict['max_memory_used'] = pricing_solver.get_max_memory_used()

      log_dict['dual_vars_per_column_gen_iter'] = np.array(dual_vars_per_column_gen_iter)

      log_dict['segment_start_dist_mat_time'] = refined_tw_segmentation.get_segment_start_dist_mat_time()
      log_dict['segment_start_cost_mat_time'] = refined_tw_segmentation.get_segment_start_cost_mat_time()

      if hasattr(pricing_solver, 'get_segment_graph_construction_time'):
        log_dict['segment_graph_construction_time'] = segment_graph_construction_time

      if hasattr(pricing_solver, 'get_segment_start_graph_construction_time'):
        log_dict['segment_start_graph_construction_time'] = segment_start_graph_construction_time

      log_dict['refinement_time_per_tour'] = np.array(refinement_time_per_tour)
      log_dict['num_lazily_refined_tours'] =  num_lazily_refined_tours

      log_dict['augment_vgraph_time'] = augment_vgraph_time
      log_dict['segment_pairs_for_cost_lb_time'] = segment_pairs_for_cost_lb_time
      log_dict['segment_cost_lb_mat_time'] = segment_cost_lb_mat_time
      log_dict['remove_vgraph_nodes_time'] = remove_vgraph_nodes_time

      log_dict['critical_point_dist_mat_time'] = refined_tw_segmentation.get_critical_point_dist_mat_time()
      log_dict['critical_point_segment_start_dist_mat_time'] = refined_tw_segmentation.get_critical_point_segment_start_dist_mat_time()
      log_dict['refinement_time_besides_matrix_recomputation'] = refined_tw_segmentation.get_refinement_time_besides_matrix_recomputation()
      log_dict['cost_lb_mat_alloc_time'] = refined_tw_segmentation.get_cost_lb_mat_alloc_time()
      log_dict['lb_ub_search_time'] = min_dist_planner.get_lb_ub_search_time()

      log_dict['max_polyanya_query_time'] = refined_tw_segmentation.get_max_polyanya_query_time()

      log_dict['target_labels'] = True

      if use_mtvg:
        log_dict['vpoly_time'] = vpoly_time
        log_dict['tw_endpoint_vpoly_time'] = tw_endpoint_vpoly_time
        log_dict['vgraph_time'] = vgraph_time
        log_dict['target_visibility_time'] = target_visibility_time

      if min_dist_planner is not None:
        log_dict['num_gcs_nodes'] = min_dist_planner.get_num_gcs_nodes()
        log_dict['num_gcs_edges'] = min_dist_planner.get_num_gcs_edges()

      with open(save_path + '/log_dict.pkl', 'wb') as f:
        pickle.dump(log_dict, f)

    result_queue.put((time_seq_per_agent, pos_seq_per_agent, target_interception_times, target_seq_per_agent, cost, planning_time))
  except:
    traceback.print_exc()
    result_queue.put(None)

def mt_vrp_o_branch_and_price_planner(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info):
  result_queue = Queue()
  proc = Process(target=mt_vrp_o_branch_and_price_proc_fn, args=(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info, result_queue))
  proc.start()
  ret = result_queue.get()
  proc.join()
  if ret is None:
    assert False, 'Process threw error'
  return ret
