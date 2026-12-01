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
from min_dist_mt_seq_planner_bindings import VectorOfVectorXds, VectorOfMatrixXds, MinDistMTSeqPlannerBoxGCS, VectorOfDoubleArrays, VectorOfLongArrays, TargetWindowSegmentation, MinDistMTSeqPlannerNoObstacles
from fast_tw_pricing_solver_bindings import VectorOfVectorXls, VectorOfDoubles, VectorOfVectorXds, FastTWPricingSolver
import traceback
from multiprocessing import Process, Queue
import heapq
from dag_dfs_bindings import VectorOfLongArrays
from polyanya_wrapper import PolyanyaWrapper
from get_obstacle_vertices import get_obstacle_vertices
from itertools import chain
import pickle
from construct_mtvg import construct_mtvg
from construct_vg import construct_vg
from dag_dfs_bindings import mt_vrp_o_dag_dfs, VectorOfLongArrays
from visibility_bindings import PointToPointVgraphPlanner, VectorOfVector2ds
from lbg import construct_lbg, get_lb_cost_from_nodes_to_goals

np.set_printoptions(linewidth=np.inf)

def check_feasible(num_agents, tws, vmax, p0, t0, num_threads, time_limit, tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, allowed_edge_mat, demand_per_target, capacity_per_agent, mtvg):
  overall_timer_start = time.perf_counter()
  num_targets = len(demand_per_target)
  num_tw = len(tws)

  tw_seq = np.zeros(1 + num_targets + num_agents, dtype=int)
  time_seq = np.zeros(1 + num_targets + num_agents)
  start_qs_agents = np.tile(p0.reshape(1, -1), (num_agents, 1))
  bt = time.perf_counter()
  mt_vrp_o_dag_dfs(tw_seq, time_seq, tws, vmax, start_qs_agents, t0, num_threads, True, True, time_limit - (time.perf_counter() - overall_timer_start), tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, allowed_edge_mat, demand_per_target, capacity_per_agent, mtvg)
  at = time.perf_counter()
  this_dag_dfs_time = at - bt
  if tw_seq[0] == -1:
    return False

  split_indices = np.where(tw_seq == num_tw)[0]
  tw_seq_per_agent = [tw_seq[split_idx + 1:next_split_idx] for split_idx, next_split_idx in zip(split_indices[:-1], split_indices[1:])]
  print(tw_seq_per_agent)
  return True

def mt_vrp_o_check_feasible_proc_fn(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info, result_queue):
  try:
    num_targets = len(target_to_tw_ptr)
    target_to_tw_ptr_cpp = VectorOfLongArrays()
    for target_idx, ptr in enumerate(target_to_tw_ptr):
      target_to_tw_ptr_cpp.append(np.array(ptr))

    (occupancy, map_lb, map_ub) = obstacles_info

    overall_timer_start = time.perf_counter()

    num_tw = len(tws)
    num_nodes = num_tw + 1

    mtvg, vpoly_time, tw_endpoint_vpoly_time, vgraph_time, target_visibility_time = construct_mtvg(p0, tws, tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr, vmax, obstacles_info, time_limit - time.perf_counter() - overall_timer_start, num_threads)

    feasible = check_feasible(num_agents, tws, vmax, p0, t0, num_threads, time_limit - (time.perf_counter() - overall_timer_start), tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr_cpp, np.ones((num_nodes, num_nodes), dtype=bool), demand_per_target, capacity_per_agent, mtvg)
    print('Feasible =', feasible)

    if do_save:
      np.save(save_path + '/feasible.npy', feasible)

    result_queue.put(feasible)
  except:
    traceback.print_exc()
    result_queue.put(None)

def mt_vrp_o_check_feasible(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info):
  result_queue = Queue()
  proc = Process(target=mt_vrp_o_check_feasible_proc_fn, args=(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax, p0, t0, num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info, result_queue))
  proc.start()
  ret = result_queue.get()
  proc.join()
  if ret is None:
    assert False, 'Process threw error'
  return ret
