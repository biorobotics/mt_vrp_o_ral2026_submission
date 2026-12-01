import numpy as np
import time
import cv2
from png_to_boxes import im_to_rects, rects_to_polytopes, get_shared_rect_boundaries, get_connected_rect_component, merge_rects_into_polygons
from geometry_utils import *
from os.path import expanduser
import pickle
import shapely
import os

from scipy.interpolate import make_interp_spline

import sys
sys.path.append("../build/")
from polyanya_wrapper import PolyanyaWrapper
from raycast import raycast
import shutil

import prtpy
from prtpy.packing.first_fit import decreasing as first_fit_decreasing

num_necessary_argv = 20

np.set_printoptions(linewidth=np.inf)

repo_path = '../'

make_splines = False

load_saved = False
dont_move_agent = False
if load_saved:
  # load_path = repo_path + '/data/06_09_24/problem_instances_pwl_dense_tw_anti_tw/targ20_win26_random_seed4_occprob0.2_vmaxa4.0_2win/'
  # load_path = repo_path + '/data/06_10_24/problem_instances_pwl_dense_tw_anti_tw/targ20_win26_random_seed4_occprob0.2_vmaxa4.0_2win/'

  # load_path = repo_path + '/data/06_10_24/problem_instances_pwl_dense_tw_anti_tw/targ30_win26_random_seed1_occprob0.2_vmaxa4.0_2win/'
  load_path = repo_path + '/data/06_10_24/problem_instances_pwl_dense_tw_anti_tw/targ30_win26_random_seed1_occprob0.2_vmaxa4.0_2win/'

  #### DEFINE PROBLEM DIMENSIONS/PARAMETERS ####
  dim_q = 2 # Dimension of agent and target cspaces
  # Map dimensions
  map_lb = np.load(load_path + '/map_lb.npy')
  map_ub = np.load(load_path + '/map_ub.npy')
  T = np.load(load_path + '/T.npy') # Time limit
  vmax_agent = np.load(load_path + '/vmax_agent.npy')

  with open(load_path + '/time_seqs.pkl', 'rb') as f:
    time_seqs = pickle.load(f)
  with open(load_path + '/pos_seqs.pkl', 'rb') as f:
    pos_seqs = pickle.load(f)
  target_interception_times = np.load(load_path + '/target_interception_times.npy')
  tws = np.load(load_path + '/tws.npy')
  tws[:, 0] = np.maximum(tws[:, 0], 0.)
  tws[:, 1] = np.minimum(tws[:, 1], T)
  tw_to_target_ptr = np.load(load_path + '/tw_to_target_ptr.npy')
  tw_p0 = np.load(load_path + '/tw_p0.npy')
  tw_vels = np.load(load_path + '/tw_vels.npy')
  start_positions = np.load(load_path + '/start_positions.npy')
  occupancy = np.load(load_path + '/occupancy.npy')
  tw_to_target_ptr = np.load(load_path + '/tw_to_target_ptr.npy')
  with open(load_path + '/target_to_tw_ptr.pkl', 'rb') as f:
    target_to_tw_ptr = pickle.load(f)

  if os.path.isfile(load_path + '/anti_tws.npy'):
    anti_tws = np.load(load_path + '/anti_tws.npy')
    anti_tw_p0 = np.load(load_path + '/anti_tw_p0.npy')
    anti_tw_vels = np.load(load_path + '/anti_tw_vels.npy')
    anti_tw_to_target_ptr = np.load(load_path + '/anti_tw_to_target_ptr.npy')
    with open(load_path + '/target_to_anti_tw_ptr.pkl', 'rb') as f:
      target_to_anti_tw_ptr = pickle.load(f)
  else:
    anti_tws = []
    anti_tw_p0 = []
    anti_tw_vels = []
    anti_tw_to_target_ptr = []
    anti_target_to_tw_ptr = [[] for target_idx in range(num_targets)]

  num_targets = len(target_to_tw_ptr)

  num_cells_x = occupancy.shape[0]
  num_cells_y = occupancy.shape[1]

  cell_size_x = (map_ub[0] - map_lb[0])/num_cells_x
  cell_size_y = (map_ub[1] - map_lb[1])/num_cells_y

  obstacle_rects = im_to_rects(np.copy(occupancy.reshape(num_cells_x, num_cells_y, 1)))
  obstacle_rects = [((rect[0][0]*cell_size_x + map_lb[0], rect[0][1]*cell_size_y + map_lb[1]), (rect[1][0]*cell_size_x + map_lb[0], rect[1][1]*cell_size_y + map_lb[1])) for rect in obstacle_rects] # Account for spatial extent of cells

  if dont_move_agent:
    pos_seqs = [np.array([start_position]) for start_position in start_positions]
    time_seqs = [np.zeros(1) for start_position in start_positions]
    target_interception_times = np.inf*np.ones(num_targets)
else:
  if len(sys.argv) == num_necessary_argv:
    random_seed = int(sys.argv[1])
  else:
    random_seed = 1
  rng = np.random.default_rng(np.random.SeedSequence(12345).spawn(random_seed + 1)[-1])
  demands_rng = rng.spawn(1)[0]

  #### DEFINE PROBLEM DIMENSIONS/PARAMETERS ####
  dim_q = 2 # Dimension of agent and target cspaces
  # Map dimensions
  map_lb = np.array([-50, -50])
  map_ub = np.array([50, 50])

  map_width = map_ub[0] - map_lb[0]
  map_height = map_ub[1] - map_lb[1]
  min_dim = min(map_width, map_height)

  # Target parameters
  if len(sys.argv) == num_necessary_argv:
    num_targets = int(sys.argv[4])
  else:
    num_targets = 12 # 5, 10, 15, 20

  if len(sys.argv) == num_necessary_argv:
    min_sum_of_tws = int(sys.argv[5])
    max_sum_of_tws = int(sys.argv[6])
  else:
    min_sum_of_tws = 49
    max_sum_of_tws = 51

  if len(sys.argv) == num_necessary_argv:
    occupancy_prob = float(sys.argv[7])
  else:
    occupancy_prob = 0.2

  if len(sys.argv) == num_necessary_argv:
    vmax_agent = float(sys.argv[8])
  else:
    vmax_agent = 4. # 6, 8

  if len(sys.argv) == num_necessary_argv:
    min_num_tw = int(sys.argv[9])
    max_num_tw = int(sys.argv[10])
  else:
    min_num_tw = 1
    max_num_tw = 2

  fixed_sum_of_tw_lens = True

  if len(sys.argv) == num_necessary_argv:
    num_agents = int(sys.argv[11])
  else:
    num_agents = 3

  if len(sys.argv) == num_necessary_argv:
    num_cells = int(sys.argv[12])
  else:
    num_cells = 30

  if len(sys.argv) == num_necessary_argv:
    map_file = sys.argv[13]
  else:
    map_file = ''

  if len(sys.argv) == num_necessary_argv:
    single_depot = sys.argv[14] == 'True'
  else:
    single_depot = True

  if len(sys.argv) == num_necessary_argv:
    target_vmin = float(sys.argv[15])
    target_vmax = float(sys.argv[16])
  else:
    target_vmin = 0.5
    target_vmax = 1.0

  if len(sys.argv) == num_necessary_argv:
    capacity_factor = float(sys.argv[17])
  else:
    capacity_factor = 1.

  if len(sys.argv) == num_necessary_argv:
    min_demand = int(sys.argv[18])
    max_demand = int(sys.argv[19])
  else:
    min_demand = 1
    max_demand = 10

  do_save = True
  if len(sys.argv) == num_necessary_argv:
    save_path = sys.argv[2]
  else:
    if len(map_file):
      save_path = repo_path + '/data/11_06_2026/mt_vrp_o_instances_nonuniform/targ' + str(num_targets) + '_win' + str(min_sum_of_tws) + '_' + str(max_sum_of_tws) + '_random_seed' + str(random_seed) + '_vmaxa' + str(vmax_agent) + '_num_tw' + str(min_num_tw) + '_' + str(max_num_tw) + '_' + str(num_agents) + 'agents_capfactor' + str(capacity_factor) + '_vmint' + str(target_vmin) + '_vmaxt' + str(target_vmax) + '_demand' + str(min_demand) + '_' + str(max_demand) + '/'
    else:
      save_path = repo_path + '/data/11_10_2026/mt_vrp_o_instances_nonuniform/targ' + str(num_targets) + '_win' + str(min_sum_of_tws) + '_' + str(max_sum_of_tws) + '_random_seed' + str(random_seed) + '_occprob' + str(occupancy_prob) + '_vmaxa' + str(vmax_agent) + '_num_tw' + str(min_num_tw) + '_' + str(max_num_tw) + '_' + str(num_agents) + 'agents_capfactor' + str(capacity_factor) + '_vmint' + str(target_vmin) + '_vmaxt' + str(target_vmax) + '_demand' + str(min_demand) + '_' + str(max_demand) + '_' + str(num_cells) + 'cells/'

  import os
  if do_save and not os.path.exists(save_path):
    os.makedirs(save_path)

  while True:
    demand_per_target = demands_rng.choice(np.arange(min_demand, max_demand + 1), size=num_targets).astype(float)
    capacity_per_agent = capacity_factor*np.ceil(np.sum(demand_per_target)/num_agents)
    if np.any(demand_per_target > capacity_per_agent):
      continue
    demand_dict = {target_idx: demand_per_target[target_idx] for target_idx in range(num_targets)}
    targets_per_agent = prtpy.pack(algorithm=first_fit_decreasing, binsize=capacity_per_agent, items=demand_dict)
    if len(targets_per_agent) > num_agents:
      continue

    agent_idx_per_target = np.zeros(num_targets, dtype=int)
    for agent_idx, targets in enumerate(targets_per_agent):
      agent_idx_per_target[targets] = agent_idx
    break

  #### DEFINE OCCUPIED REGIONS AND BREAK OBSTACLES INTO RECTANGLES ####
  if len(map_file):
    # If I am using the .png files
    '''
    map_im = cv2.imread(map_file)
    max_val = np.amax(map_im) # Pixel value of free space
    map_im[map_im != max_val] = 0
    map_im = np.amin(map_im, axis=2) # Aggregate obstacles across image channels
    occupancy = np.logical_not(map_im.astype(bool)).astype(float)*255
    '''
    # If I am using the .map files
    with open(map_file, 'r') as f:
      lines = f.readlines()
    line1_split = lines[1].split(' ')
    line2_split = lines[2].split(' ')
    num_cells_y = int(line1_split[1])
    num_cells_x = int(line2_split[1])
    assert(len(lines[4:]) == num_cells_y)
    occupancy = np.zeros((num_cells_x, num_cells_y))
    for ycell, line in enumerate(lines[4:]):
      for xcell, c in enumerate(line[:num_cells_x]):
        if c == '@':
          occupancy[xcell, ycell] = 255.
        else:
          if c != '.':
            assert False, 'Unrecognized character in map file'

    num_cells_x = occupancy.shape[0]
    num_cells_y = occupancy.shape[1]
    cell_size_x = (map_ub[0] - map_lb[0])/num_cells_x
    cell_size_y = (map_ub[1] - map_lb[1])/num_cells_y
    do_obstacles = np.any(occupancy)

    if do_obstacles:
      obstacle_rects_int = im_to_rects(np.copy(occupancy.reshape(num_cells_x, num_cells_y, 1)))
      obstacle_rects = [((rect[0][0]*cell_size_x + map_lb[0], rect[0][1]*cell_size_y + map_lb[1]), (rect[1][0]*cell_size_x + map_lb[0], rect[1][1]*cell_size_y + map_lb[1])) for rect in obstacle_rects_int] # Account for spatial extent of cells
      # Inflate rects to avoid squeezing
      # eps = 1e-5
      # obstacle_rects = [((rect[0][0] - eps, rect[0][1] - eps), (rect[1][0] + eps, rect[1][1] + eps)) for rect in obstacle_rects]
      # obs_polys = merge_rects_into_polygons(obstacle_rects, use_adj_list=False, verbose=False)
    else:
      obstacle_rects = []
      # obs_polys = []
  else:
    num_cells_x = num_cells
    num_cells_y = num_cells
    cell_size_x = (map_ub[0] - map_lb[0])/num_cells_x
    cell_size_y = (map_ub[1] - map_lb[1])/num_cells_y
    # Cell (0, 0) represents map position (0.5, 0.5), cell (0, 1) represents map position (0.5, 1.5), and so forth
    occupancy = np.zeros((num_cells_x, num_cells_y))

    do_obstacles = occupancy_prob != 0.
    if do_obstacles:

      flip_coin = False
      if flip_coin:
        occupancy = rng.choice(a=[0, 255], size=(num_cells_x, num_cells_y), p=[1 - occupancy_prob, occupancy_prob])
      else:
        available_cell_indices = np.where(np.logical_not(occupancy))
        indices_idx = rng.choice(len(available_cell_indices[0]), size=int(occupancy_prob*len(available_cell_indices[0])), replace=False)
        occupied_cell_indices = (available_cell_indices[0][indices_idx], available_cell_indices[1][indices_idx])
        for cell_x, cell_y in zip(*occupied_cell_indices):
          occupancy[cell_x, cell_y] = 255

      obstacle_rects_int = im_to_rects(np.copy(occupancy.reshape(num_cells_x, num_cells_y, 1)))
      obstacle_rects = [((rect[0][0]*cell_size_x + map_lb[0], rect[0][1]*cell_size_y + map_lb[1]), (rect[1][0]*cell_size_x + map_lb[0], rect[1][1]*cell_size_y + map_lb[1])) for rect in obstacle_rects_int] # Account for spatial extent of cells
      # Inflate rects to avoid squeezing
      # eps = 1e-5
      # obstacle_rects = [((rect[0][0] - eps, rect[0][1] - eps), (rect[1][0] + eps, rect[1][1] + eps)) for rect in obstacle_rects]
      # obs_polys = merge_rects_into_polygons(obstacle_rects, use_adj_list=False, verbose=False)
    else:
      obstacle_rects = []
      # obs_polys = []

  occupancy_bool = occupancy.astype(bool)

  home = expanduser("~")
  polyanya_wrapper = PolyanyaWrapper(occupancy.astype(bool).transpose(), \
                                     home + '/polyanya/anyangle/polyanya/', \
                                     repo_path + '/data/tmp/')

  #### DEFINE DEPOT POSITION ####
  available_cell_indices = np.where(np.logical_not(occupancy))
  max_depot_sample_iter = 100
  for depot_sample_iter in range(max_depot_sample_iter):
    print('Generating depot')
    if single_depot:
      start_cell = rng.choice(len(available_cell_indices[0]))
      offset = rng.uniform([-cell_size_x/2, -cell_size_y/2], [cell_size_x/2, cell_size_y/2])
      start_position = np.array([(available_cell_indices[0][start_cell] + 0.5)*cell_size_x + map_lb[0], (available_cell_indices[1][start_cell] + 0.5)*cell_size_y + map_lb[1]]) + offset
      start_positions = np.tile(start_position.reshape(1, -1), (num_agents, 1))
    else:
      start_cells = rng.choice(len(available_cell_indices[0]), num_agents, replace=False)
      offsets = []
      for start_cell in start_cells:
        offsets.append(rng.uniform([-cell_size_x/2, -cell_size_y/2], [cell_size_x/2, cell_size_y/2]))
      start_positions = [np.array([(available_cell_indices[0][start_cell] + 0.5)*cell_size_x + map_lb[0], (available_cell_indices[1][start_cell] + 0.5)*cell_size_y + map_lb[1]]) + offset for (start_cell, offset) in zip(start_cells, offsets)]

    # TODO: Get connected component of start cells, and only sample interception positions from those

    #### CREATE TRAJECTORIES FOR TARGETS ####
    # Sample cell at which we'll intercept each target
    sampleable_available_cells = set(range(len(available_cell_indices[0])))
    interception_cells = [-1 for target_idx in range(num_targets)]
    target_interception_times = np.zeros(num_targets)
    tws = []
    tw_p0 = []
    tw_vels = []
    tw_to_target_ptr = []
    target_to_tw_ptr = [[] for target_idx in range(num_targets)]
    pos_seqs = [[np.copy(start_position)] for start_position in start_positions]
    time_seqs = [[0.] for agent_idx in range(num_agents)]
    target_seqs = [[] for start_position in start_positions]
    large_dist = 2*np.linalg.norm(map_ub - map_lb)

    intercept_pos_per_target = []

    failure_for_some_target = False
    for target_idx in range(num_targets):
      print('Spawning target %d' %(target_idx))
      max_path_sample_iter = 1000
      success_for_target = False
      agent_idx = agent_idx_per_target[target_idx]
      target_seqs[agent_idx].append(target_idx)
      for path_sample_iter in range(max_path_sample_iter):
        intercept_cell = rng.choice(list(sampleable_available_cells))
        intercept_cell_center = np.array([(available_cell_indices[0][intercept_cell] + 0.5)*cell_size_x + map_lb[0], (available_cell_indices[1][intercept_cell] + 0.5)*cell_size_y + map_lb[1]])
        # Position at which we're going to intercept next target
        intercept_pos = intercept_cell_center + rng.uniform([-cell_size_x/2, -cell_size_y/2], [cell_size_x/2, cell_size_y/2])

        # Plan path to interception position
        prev_q = pos_seqs[agent_idx][-1]
        q = intercept_pos

        v_agent = 0.99*vmax_agent
        if do_obstacles:
          start = np.zeros(2)
          start[0] = (pos_seqs[agent_idx][-1][0] - map_lb[0])/cell_size_x
          start[1] = (pos_seqs[agent_idx][-1][1] - map_lb[1])/cell_size_y

          goal = np.zeros(2)
          goal[0] = (intercept_pos[0] - map_lb[0])/cell_size_x
          goal[1] = (intercept_pos[1] - map_lb[1])/cell_size_y

          path = polyanya_wrapper.shortest_path(start, goal)
          if len(path) == 0:
            # No obstacle-free path exists from prev_q to q
            continue
          path[:, 0] = path[:, 0]*cell_size_x + map_lb[0]
          path[:, 1] = path[:, 1]*cell_size_y + map_lb[1]

          for pos in path:
            dist = np.linalg.norm(pos - pos_seqs[agent_idx][-1])
            delta_t = dist/v_agent
            time_seqs[agent_idx].append(time_seqs[agent_idx][-1] + delta_t)
            pos_seqs[agent_idx].append(pos)

          path_length = len(path)
        else:
          pos_seqs[agent_idx].append(intercept_pos)
          time_seqs[agent_idx].append(time_seqs[agent_idx][-1] + np.linalg.norm(q - prev_q)/v_agent)

          path_length = 1

        target_interception_times[target_idx] = time_seqs[agent_idx][-1]

        total_length = 0.
        min_time = target_interception_times[target_idx]
        max_time = target_interception_times[target_idx]
        sum_of_tws = rng.uniform(min_sum_of_tws, max_sum_of_tws)
        num_tw = rng.choice(np.arange(min_num_tw, max_num_tw + 1))
        for tw_idx in range(num_tw):
          pos = intercept_pos
          t = target_interception_times[target_idx]

          # Define time window such that target stays in map and obstacle-free during time window
          success_for_tw = False
          max_sample_iter = 100
          for sample_iter in range(max_sample_iter):
            if tw_idx > 0:
              move_forward = rng.choice(2)
              if move_forward:
                prev_tw_idx = target_to_tw_ptr[target_idx][np.argmax([tws[prev_tw_idx][1] for prev_tw_idx in target_to_tw_ptr[target_idx]])]
                t = tws[prev_tw_idx][1]
                pos = tw_p0[prev_tw_idx] + tw_vels[prev_tw_idx]*t
              else:
                prev_tw_idx = target_to_tw_ptr[target_idx][np.argmin([tws[prev_tw_idx][0] for prev_tw_idx in target_to_tw_ptr[target_idx]])]
                t = tws[prev_tw_idx][0]
                pos = tw_p0[prev_tw_idx] + tw_vels[prev_tw_idx]*t

            theta = rng.uniform(0, 2*np.pi)
            speed = rng.uniform(target_vmin, target_vmax)
            direction = np.array([np.cos(theta), np.sin(theta)])
            tw_vel = speed*direction
            p0 = pos - tw_vel*t

            # Define a ray starting at interception position, pointing in direction of target's velocity
            ray_pos1 = pos
            ray_pos2 = pos + direction*large_dist

            # Find where the ray intersects the map boundary
            forward_intersect, forward_percent = lineSegmentsIntersectPercent(map_lb[0], map_lb[1], map_lb[0], map_ub[1], *ray_pos1, *ray_pos2, False)
            if not forward_intersect:
              forward_intersect, forward_percent = lineSegmentsIntersectPercent(map_lb[0], map_ub[1], map_ub[0], map_ub[1], *ray_pos1, *ray_pos2, False)
            if not forward_intersect:
              forward_intersect, forward_percent = lineSegmentsIntersectPercent(map_ub[0], map_ub[1], map_ub[0], map_lb[1], *ray_pos1, *ray_pos2, False)
            if not forward_intersect:
              forward_intersect, forward_percent = lineSegmentsIntersectPercent(map_ub[0], map_lb[1], map_lb[0], map_lb[1], *ray_pos1, *ray_pos2, False)

            assert(forward_intersect)
            eps = 1e-5
            T = t + forward_percent*large_dist/np.linalg.norm(tw_vel) - eps

            p1 = p0 + tw_vel*T

            # Note that if we "Inflate the rects to avoid squeezing" above, the intersection times calculated via raycasting won't be correct
            forward_intersect_pos = np.zeros(2)
            T = t + raycast(occupancy_bool, pos, p1, map_lb, cell_size_x, cell_size_y, forward_intersect_pos)*(T - t)
            backward_intersect_pos = np.zeros(2)
            backward_intersect_time = (1 - raycast(occupancy_bool, pos, p0, map_lb, cell_size_x, cell_size_y, backward_intersect_pos))*t

            '''
            # Define a line segment starting at interception position, pointing in opposite direction of target's velocity, ending at
            # target's position at t = 0. Find where it intersects the map boundary, if at all
            backward_intersect, backward_percent = lineSegmentsIntersectPercent(map_lb[0], map_lb[1], map_lb[0], map_ub[1], *ray_pos1, *p0, False)
            if not backward_intersect:
              backward_intersect, backward_percent = lineSegmentsIntersectPercent(map_lb[0], map_ub[1], map_ub[0], map_ub[1], *ray_pos1, *p0, False)
            if not backward_intersect:
              backward_intersect, backward_percent = lineSegmentsIntersectPercent(map_ub[0], map_ub[1], map_ub[0], map_lb[1], *ray_pos1, *p0, False)
            if not backward_intersect:
              backward_intersect, backward_percent = lineSegmentsIntersectPercent(map_ub[0], map_lb[1], map_lb[0], map_lb[1], *ray_pos1, *p0, False)
            if backward_intersect:
              backward_intersect_time = t - backward_percent*t
            else:
              backward_intersect_time = 0.
            '''

            obs_intersection_times = [backward_intersect_time, T]
            intersecting_obs_indices = [-1, -1]
            '''
            for obs_idx, obs_poly in enumerate(obs_polys):
              coords = np.array([coord for coord in obs_poly.exterior.coords])
              for (coord1, coord2) in zip(coords[:-1], coords[1:]):
                intersect, percent = lineSegmentsIntersectPercent(*p0, *p1, *coord1, *coord2, True)
                if intersect:
                  obs_intersection_times.append(percent*T)
                  intersecting_obs_indices.append(obs_idx)

            sort_idx = np.argsort(obs_intersection_times)
            obs_intersection_times = np.array(obs_intersection_times)[sort_idx]
            intersecting_obs_indices = np.array(intersecting_obs_indices)[sort_idx]
            '''
            '''
            for obs_idx, rect in enumerate(obstacle_rects):
              coords = np.array([[rect[0][0], rect[0][1]], \
                                 [rect[0][0], rect[1][1]], \
                                 [rect[1][0], rect[1][1]], \
                                 [rect[1][0], rect[0][1]], \
                                 [rect[0][0], rect[0][1]]])
              for (coord1, coord2) in zip(coords[:-1], coords[1:]):
                intersect, percent = lineSegmentsIntersectPercent(*p0, *p1, *coord1, *coord2, True)
                if intersect:
                  obs_intersection_times.append(percent*T)
                  intersecting_obs_indices.append(obs_idx)

            sort_idx = np.argsort(obs_intersection_times)
            obs_intersection_times = np.array(obs_intersection_times)[sort_idx]
            intersecting_obs_indices = np.array(intersecting_obs_indices)[sort_idx]
            '''

            time_range = (np.inf, -np.inf)
            if len(obs_intersection_times) == 2:
              time_range = (backward_intersect_time, T)
            else:
              # Not entire trajectory from backward_intersect_time to T is obstacle-free
              eps = 1e-5
              prev_in_poly = False
              for t1, t2, obs_idx1, obs_idx2 in zip(obs_intersection_times[:-1], obs_intersection_times[1:], intersecting_obs_indices[:-1], intersecting_obs_indices[1:]):
                if t1 < backward_intersect_time or t2 < backward_intersect_time:
                  continue

                if not (t1 <= t <= t2):
                  continue

                t1_shrink = min(t1 + eps, t)
                t2_shrink = max(t2 - eps, t)

                '''
                if (not abs(t1 - time_range_tmp[0]) < 1e-4) or not abs(t2 - time_range_tmp[1]) < 1e-4:
                  print(t1, t2, time_range_tmp)
                  print(abs(t1 - time_range_tmp[0]))
                  print(abs(t2 - time_range_tmp[1]))
                  import matplotlib.pyplot as plt
                  import matplotlib
                  import matplotlib.patches as patches
                  import matplotlib.animation as animation
                  from matplotlib.colors import to_rgb
                  matplotlib.use('TkAgg')

                  obstacle_color = 'chocolate'

                  fig = plt.figure(figsize=(20, 15))
                  ax = plt.gca()
                  plt.xlim(map_lb[0], map_ub[0])
                  plt.ylim(map_lb[1], map_ub[1])
                  plt.subplots_adjust(bottom=0.25, top=0.9, right=0.7)

                  plt.tick_params(
                    axis='x',          # changes apply to the x-axis
                    which='both',      # both major and minor ticks are affected
                    bottom=False,      # ticks along the bottom edge are off
                    top=False,         # ticks along the top edge are off
                    labelbottom=False)

                  plt.tick_params(
                    axis='y',          # changes apply to the x-axis
                    which='both',      # both major and minor ticks are affected
                    left=False,      # ticks along the bottom edge are off
                    right=False,         # ticks along the top edge are off
                    labelleft=False)

                  ax.set_aspect('equal')

                  obstacle_rect_handles = []
                  for rect_idx in range(len(obstacle_rects)):
                    rect = obstacle_rects[rect_idx]
                    xy = (rect[0][0], rect[0][1])
                    width = rect[1][0] - xy[0]
                    height = rect[1][1] - xy[1]
                    obstacle_rect_handles.append(ax.add_patch(patches.Rectangle(xy, width, height, facecolor=obstacle_color)))

                  seg_start = p0 + tw_vel*time_range_tmp[0]
                  seg_end = p0 + tw_vel*time_range_tmp[1]
                  length_x = seg_end[0] - seg_start[0]
                  length_y = seg_end[1] - seg_start[1]
                  length = np.sqrt(length_x**2 + length_y**2)
                  ax.arrow(seg_start[0], seg_start[1], length_x, length_y, color='blue', head_width=length/20, length_includes_head=True)

                  seg_start = p0 + tw_vel*t1
                  seg_end = p0 + tw_vel*t2
                  length_x = seg_end[0] - seg_start[0]
                  length_y = seg_end[1] - seg_start[1]
                  length = np.sqrt(length_x**2 + length_y**2)
                  ax.arrow(seg_start[0], seg_start[1], length_x, length_y, color='fuchsia', head_width=length/20, length_includes_head=True)
                  plt.show()

                assert(abs(t1 - time_range_tmp[0]) < 1e-4)
                assert(abs(t2 - time_range_tmp[1]) < 1e-4)
                '''

                time_range = (t1_shrink, t2_shrink)
                break

            assert(not np.isinf(time_range[0]))

            tw_min_start = time_range[0]
            tw_max_end = time_range[1]
            if tw_idx > 0:
              if move_forward:
                tw_min_start = max(tw_min_start, np.amax([tws[prev_tw_idx][1] for prev_tw_idx in target_to_tw_ptr[target_idx]]))
              else:
                tw_max_end = min(tw_max_end, np.amin([tws[prev_tw_idx][0] for prev_tw_idx in target_to_tw_ptr[target_idx]]))

            # if fixed_sum_of_tw_lens and tw_idx == num_tw - 1 and tw_max_end - tw_min_start < sum_of_tws - total_length:
            if fixed_sum_of_tw_lens and tw_idx == num_tw - 1:
              if tw_idx == 0 and tw_idx == num_tw - 1 and tw_max_end - tw_min_start < sum_of_tws - total_length:
                continue
              if tw_idx != 0 and ((move_forward and tw_max_end - t < sum_of_tws - total_length) or (not move_forward and t - tw_min_start < sum_of_tws - total_length)):
                continue

            assert tw_min_start - 1e-4 <= t <= tw_max_end + 1e-4
            if not tw_min_start <= t <= tw_max_end:
              continue

            if tw_idx == 0:
              if fixed_sum_of_tw_lens:
                if tw_idx == num_tw - 1:
                  tw_start = rng.uniform(max(tw_min_start, target_interception_times[target_idx] - (sum_of_tws - total_length)), min(target_interception_times[target_idx], tw_max_end - (sum_of_tws - total_length)))
                  tw_end = tw_start + (sum_of_tws - total_length)
                else:
                  tw_start = rng.uniform(max(tw_min_start, target_interception_times[target_idx] - (sum_of_tws - total_length)), target_interception_times[target_idx])
                  # Make sure sum of remaining lengths divided by number of remaining time windows isn't larger than the map width or height
                  max_remaining_length = min_dim*(num_tw - tw_idx - 1)
                  min_tw_end = max(tw_start + sum_of_tws - total_length - max_remaining_length, target_interception_times[target_idx])
                  tw_max_end = min(tw_max_end, tw_start + (sum_of_tws - total_length))
                  if min_tw_end > tw_max_end:
                    continue
                  tw_end = rng.uniform(min_tw_end, tw_max_end)
                  # tw_end = rng.uniform(target_interception_times[target_idx], min(tw_max_end, tw_start + (sum_of_tws - total_length)))
              else:
                tw_start = rng.uniform(tw_min_start, target_interception_times[target_idx])
                tw_end = rng.uniform(target_interception_times[target_idx], tw_max_end)
            else:
              if fixed_sum_of_tw_lens:
                if tw_idx == num_tw - 1:
                  # tw_start = rng.uniform(tw_min_start, tw_max_end - (sum_of_tws - total_length))
                  if move_forward:
                    tw_start = t
                    tw_end = tw_start + (sum_of_tws - total_length)
                  else:
                    tw_end = t
                    tw_start = tw_end - (sum_of_tws - total_length)
                else:
                  # tw_start = rng.uniform(tw_min_start, tw_max_end)
                  if move_forward:
                    tw_start = t

                    # Make sure sum of remaining lengths divided by number of remaining time windows isn't larger than the map width or height
                    max_remaining_length = min_dim*(num_tw - tw_idx - 1)
                    min_tw_end = max(tw_start + sum_of_tws - total_length - max_remaining_length, tw_start)

                    tw_max_end = min(tw_max_end, tw_start + (sum_of_tws - total_length))

                    if min_tw_end > tw_max_end:
                      continue

                    tw_end = rng.uniform(min_tw_end, tw_max_end)
                    # tw_end = rng.uniform(tw_start, min(tw_max_end, tw_start + (sum_of_tws - total_length)))
                  else:
                    tw_end = t

                    # Make sure sum of remaining lengths divided by number of remaining time windows isn't larger than the map width or height
                    max_remaining_length = min_dim*(num_tw - tw_idx - 1)
                    max_tw_start = min(tw_end - (sum_of_tws - total_length - max_remaining_length), tw_end)

                    tw_min_start = max(tw_min_start, tw_end - (sum_of_tws - total_length))

                    if tw_min_start > max_tw_start:
                      continue

                    tw_start = rng.uniform(tw_min_start, max_tw_start)
                    # tw_start = rng.uniform(max(tw_min_start, tw_end - (sum_of_tws - total_length)), tw_end)
              else:
                # tw_start = rng.uniform(tw_min_start, tw_max_end)
                if move_forward:
                  tw_start = t
                  tw_end = rng.uniform(tw_start, tw_max_end)
                else:
                  tw_end = t
                  tw_start = rng.uniform(tw_min_start, tw_end)

            assert(tw_start <= t <= tw_end)
            initial_pos = p0 + tw_start*tw_vel
            final_pos = p0 + tw_end*tw_vel
            assert(initial_pos[0] >= map_lb[0] and initial_pos[0] <= map_ub[0] and initial_pos[1] >= map_lb[1] and initial_pos[1] <= map_ub[1])
            assert(final_pos[0] >= map_lb[0] and final_pos[0] <= map_ub[0] and final_pos[1] >= map_lb[1] and final_pos[1] <= map_ub[1])
            tws.append((tw_start, tw_end))
            tw_p0.append(p0)
            if tw_idx == 0:
              intercept_pos_per_target.append(intercept_pos)
            tw_vels.append(tw_vel)
            target_to_tw_ptr[target_idx].append(len(tw_to_target_ptr))
            tw_to_target_ptr.append(target_idx)

            total_length += tw_end - tw_start

            success_for_tw = True
            # Succeeded in generating time window at tw_idx for this target
            break

          if not success_for_tw:
            # Failed to generate time window at tw_idx for this target
            break

        success_for_target = success_for_tw
        if success_for_target:
          sort_idx = np.argsort([tws[tw_idx][0] for tw_idx in target_to_tw_ptr[target_idx]])
          tw_p0[target_to_tw_ptr[target_idx][0]:] = [tw_p0[target_to_tw_ptr[target_idx][idx]] for idx in sort_idx]
          tw_vels[target_to_tw_ptr[target_idx][0]:] = [tw_vels[target_to_tw_ptr[target_idx][idx]] for idx in sort_idx]
          tws[target_to_tw_ptr[target_idx][0]:] = [tws[target_to_tw_ptr[target_idx][idx]] for idx in sort_idx]
          tw_to_target_ptr[target_to_tw_ptr[target_idx][0]:] = [tw_to_target_ptr[target_to_tw_ptr[target_idx][idx]] for idx in sort_idx]
          break
        else:
          if len(target_to_tw_ptr[target_idx]):
            tw_p0 = tw_p0[:target_to_tw_ptr[target_idx][0]]
            tw_vels = tw_vels[:target_to_tw_ptr[target_idx][0]]
            tws = tws[:target_to_tw_ptr[target_idx][0]]
            tw_to_target_ptr = tw_to_target_ptr[:target_to_tw_ptr[target_idx][0]]
            target_to_tw_ptr[target_idx] = []

          time_seqs[agent_idx] = time_seqs[agent_idx][:-path_length]
          pos_seqs[agent_idx] = pos_seqs[agent_idx][:-path_length]
          intercept_pos_per_target = intercept_pos_per_target[:target_idx]

      if not success_for_target:
        failure_for_some_target = True
        break

    if not failure_for_some_target:
      # We generated the instance successfully and don't need to resample the depot position
      break

    if depot_sample_iter == max_depot_sample_iter:
      print('Failed to generate instance')
      shutil.rmtree(save_path)
      quit()

  # Plan path back to depot for each agent
  for agent_idx in range(num_agents):
    prev_q = pos_seqs[agent_idx][-1]
    q = start_positions[agent_idx]

    v_agent = 0.99*vmax_agent
    if do_obstacles:
      start = np.zeros(2)
      start[0] = (pos_seqs[agent_idx][-1][0] - map_lb[0])/cell_size_x
      start[1] = (pos_seqs[agent_idx][-1][1] - map_lb[1])/cell_size_y

      goal = np.zeros(2)
      goal[0] = (q[0] - map_lb[0])/cell_size_x
      goal[1] = (q[1] - map_lb[1])/cell_size_y

      path = polyanya_wrapper.shortest_path(start, goal)
      path[:, 0] = path[:, 0]*cell_size_x + map_lb[0]
      path[:, 1] = path[:, 1]*cell_size_y + map_lb[1]

      for pos in path:
        dist = np.linalg.norm(pos - pos_seqs[agent_idx][-1])
        delta_t = dist/v_agent
        time_seqs[agent_idx].append(time_seqs[agent_idx][-1] + delta_t)
        pos_seqs[agent_idx].append(pos)
    else:
      pos_seqs[agent_idx].append(start_positions[agent_idx])
      time_seqs[agent_idx].append(time_seqs[agent_idx][-1] + np.linalg.norm(q - prev_q)/v_agent)

  tws = np.array(tws)
  T = np.amax(tws[:, 1])*2

  target_dim_q = dim_q
  if make_splines:
    pos_trj_per_target = [] # Each target will be associated with a scipy interpolator object
    tws = np.array(tws)
    tw_p0 = np.array(tw_p0)
    tw_vels = np.array(tw_vels)
    for target_idx in range(num_targets):
      this_tws = tws[target_to_tw_ptr[target_idx]]
      times = np.concatenate(([this_tws[0, 0]], this_tws[:, 1]))
      first_tw_start_position = tw_p0[target_to_tw_ptr[target_idx][0]] + tw_vels[target_to_tw_ptr[target_idx][0]]*tws[target_to_tw_ptr[target_idx][0], 0]
      tw_end_positions = tw_p0[target_to_tw_ptr[target_idx]] + tw_vels[target_to_tw_ptr[target_idx]]*np.tile(tws[target_to_tw_ptr[target_idx], 1:], (1, target_dim_q))
      positions = np.concatenate((first_tw_start_position.reshape(1, -1), tw_end_positions)) # Positions at all waypoints of the pwl trj

      for this_tw_idx, tw in enumerate(this_tws):
        if tw[0] <= target_interception_times[target_idx] <= tw[1]:
          times = np.concatenate((times[:this_tw_idx + 1], \
                                  [target_interception_times[target_idx]], \
                                  times[this_tw_idx + 1:]))
          alpha = (target_interception_times[target_idx] - tw[0])/(tw[1] - tw[0])
          pos = (1 - alpha)*positions[this_tw_idx] + alpha*positions[this_tw_idx + 1]
          positions = np.concatenate((positions[:this_tw_idx + 1], pos.reshape(1, -1), positions[this_tw_idx + 1:]))
          break

      vel1 = tw_vels[target_to_tw_ptr[target_idx][0]]
      vel2 = tw_vels[target_to_tw_ptr[target_idx][-1]]
      collision_free = False
      while not collision_free:
        spline = make_interp_spline(times, positions, bc_type=([(1, vel1)], [(1, vel2)]))
        collision_free = True
        for t in np.linspace(times[0], times[-1], 50):
          pos = spline(t)[:target_dim_q]
          cell = ((pos - map_lb)/np.array([cell_size_x, cell_size_y])).astype(int)
          if 0 <= cell[0] < occupancy.shape[0] and 0 <= cell[1] < occupancy.shape[1] and occupancy[cell[0], cell[1]]:
          # if np.any([point_in_rect(*pos, *np.array(rect).flatten()) for rect in obstacle_rects]):
            print('collision')
            collision_free = False
            time_idx = np.where(times > t)[0][0]
            times = np.concatenate((times[:time_idx], [0.5*times[time_idx - 1] + 0.5*times[time_idx]], times[time_idx:]))
            positions = np.concatenate((positions[:time_idx], [0.5*positions[time_idx - 1] + 0.5*positions[time_idx]], positions[time_idx:]))
            break

      n = np.linalg.norm(spline(target_interception_times[target_idx]) - intercept_pos_per_target[target_idx])
      assert(n < 1e-4)
      pos_trj_per_target.append(spline)

  pos_seqs = [np.array(pos_seq) for pos_seq in pos_seqs]
  time_seqs = [np.array(time_seq) for time_seq in time_seqs]
  target_seqs = [np.array(target_seq) for target_seq in target_seqs]
 
  if do_save:
    np.save(save_path + '/random_seed.npy', random_seed)
    np.save(save_path + '/min_sum_of_tws.npy', min_sum_of_tws)
    np.save(save_path + '/max_sum_of_tws.npy', max_sum_of_tws)
    np.save(save_path + '/occupancy_prob.npy', occupancy_prob)
    np.save(save_path + '/vmax_agent.npy', vmax_agent)
    np.save(save_path + '/min_num_tw.npy', min_num_tw)
    np.save(save_path + '/max_num_tw.npy', max_num_tw)
    np.save(save_path + '/map_file.npy', map_file)
    np.save(save_path + '/target_vmin.npy', target_vmin)
    np.save(save_path + '/target_vmax.npy', target_vmax)
    np.save(save_path + '/capacity_factor.npy', capacity_factor)
    np.save(save_path + '/min_demand.npy', min_demand)
    np.save(save_path + '/max_demand.npy', max_demand)

    np.save(save_path + '/demand_per_target.npy', demand_per_target)
    np.save(save_path + '/capacity_per_agent.npy', capacity_per_agent)

    with open(save_path + '/time_seqs.pkl', 'wb') as f:
      pickle.dump(time_seqs, f)
    with open(save_path + '/pos_seqs.pkl', 'wb') as f:
      pickle.dump(pos_seqs, f)
    with open(save_path + '/target_seqs.pkl', 'wb') as f:
      pickle.dump(target_seqs, f)
    np.save(save_path + '/target_interception_times.npy', target_interception_times)
    np.save(save_path + '/tws.npy', tws)
    np.save(save_path + '/tw_p0.npy', tw_p0)
    np.save(save_path + '/tw_vels.npy', tw_vels)
    np.save(save_path + '/tw_to_target_ptr.npy', tw_to_target_ptr)
    np.save(save_path + '/start_positions.npy', start_positions)
    np.save(save_path + '/occupancy.npy', occupancy)
    np.save(save_path + '/map_lb.npy', map_lb)
    np.save(save_path + '/map_ub.npy', map_ub)
    np.save(save_path + '/T.npy', T)
    with open(save_path + '/target_to_tw_ptr.pkl', 'wb') as f:
      pickle.dump(target_to_tw_ptr, f)

    if make_splines:
      with open(save_path + '/pos_trj_per_target.pkl', 'wb') as f:
        pickle.dump(pos_trj_per_target, f)

  anti_tws = []
  anti_tw_p0 = []
  anti_tw_vels = []
  anti_tw_to_target_ptr = []
  target_to_anti_tw_ptr = [[] for target_idx in range(num_targets)]
  for target_idx in range(num_targets):
    # Move toward map boundary after time window 
    last_tw_idx = target_to_tw_ptr[target_idx][-1]

    if do_obstacles:
      speed = np.linalg.norm(tw_vels[last_tw_idx])
      t = tws[last_tw_idx][1]
      pos = tw_p0[last_tw_idx] + tw_vels[last_tw_idx]*t

      # Find closest free cell on map boundary
      min_dist = np.inf
      min_dist_cell = (-1, -1)
      min_dist_cell_center = np.inf*np.ones(2)
      in_amount = 0
      while np.all(occupancy[:, in_amount]) and \
            np.all(occupancy[:, -1 - in_amount]) and \
            np.all(occupancy[in_amount]) and \
            np.all(occupancy[-1 - in_amount]):
        in_amount += 1

      mask = np.logical_or(available_cell_indices[0] == in_amount, available_cell_indices[0] == num_cells_x - 1 - in_amount)
      mask = np.logical_or(mask, available_cell_indices[1] == in_amount)
      mask = np.logical_or(mask, available_cell_indices[1] == num_cells_y - 1 - in_amount)
      x_cells = available_cell_indices[0][mask]
      y_cells = available_cell_indices[1][mask]
      cell_centers = np.stack(((x_cells + 0.5)*cell_size_x + map_lb[0], (y_cells + 0.5)*cell_size_y + map_lb[1]), axis=1)
      dists = np.linalg.norm(cell_centers - pos, axis=1)
      argmin = np.argmin(dists)
      min_dist = dists[argmin]
      min_dist_cell = (x_cells[argmin], y_cells[argmin])
      min_dist_cell_center = cell_centers[argmin]

      # Plan path to map border
      start = np.zeros(2)
      start[0] = (pos[0] - map_lb[0])/cell_size_x
      start[1] = (pos[1] - map_lb[1])/cell_size_y

      goal = np.zeros(2)
      goal[0] = (min_dist_cell_center[0] - map_lb[0])/cell_size_x
      goal[1] = (min_dist_cell_center[1] - map_lb[1])/cell_size_y

      path = polyanya_wrapper.shortest_path(start, goal)
      path[:, 0] = path[:, 0]*cell_size_x + map_lb[0]
      path[:, 1] = path[:, 1]*cell_size_y + map_lb[1]

      t1 = t
      for path_pos1, path_pos2 in zip(path[:-1], path[1:]):
        disp = path_pos2 - path_pos1
        dist = np.linalg.norm(disp)
        vel = disp/dist*speed
        delta_t = dist/speed
        t2 = t1 + delta_t
        anti_tws.append((t1, t2))
        anti_tw_p0.append(path_pos1 - vel*t1)
        anti_tw_vels.append(vel)
        target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
        anti_tw_to_target_ptr.append(target_idx)
        t1 = t2
        pos = path_pos2
        
        if t2 >= T:
          break

      t = t1

      if t < T:
        # Move out of map
        if min_dist_cell[0] == 0:
          # Move in -x direction
          tw_vel = np.array([-speed, 0.])
        elif min_dist_cell[0] == num_cells_x - 1:
          # Move in +x direction
          tw_vel = np.array([speed, 0.])
        elif min_dist_cell[1] == 0:
          # Move in -y direction
          tw_vel = np.array([0., -speed])
        elif min_dist_cell[1] == num_cells_y - 1:
          # Move in +y direction
          tw_vel = np.array([0., speed])
        else:
          tw_vel = np.zeros(2)

        anti_tws.append((t, T))
        anti_tw_p0.append(pos - t*tw_vel)
        anti_tw_vels.append(tw_vel)
        target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
        anti_tw_to_target_ptr.append(target_idx)
    else:
      anti_tws.append((tws[last_tw_idx][1], max(T, tws[last_tw_idx][1])))
      anti_tw_p0.append(tw_p0[last_tw_idx])
      anti_tw_vels.append(tw_vels[last_tw_idx])
      target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
      anti_tw_to_target_ptr.append(target_idx)

    # Move toward map boundary before time window as time moves backwards
    first_tw_idx = target_to_tw_ptr[target_idx][0]
    if do_obstacles:
      speed = np.linalg.norm(tw_vels[first_tw_idx])
      t = tws[first_tw_idx][0]
      pos = tw_p0[first_tw_idx] + tw_vels[first_tw_idx]*t

      # Find closest free cell on map boundary
      min_dist = np.inf
      min_dist_cell = (-1, -1)
      min_dist_cell_center = np.inf*np.ones(2)
      in_amount = 0
      while np.all(occupancy[:, in_amount]) and \
            np.all(occupancy[:, -1 - in_amount]) and \
            np.all(occupancy[in_amount]) and \
            np.all(occupancy[-1 - in_amount]):
        in_amount += 1

      mask = np.logical_or(available_cell_indices[0] == in_amount, available_cell_indices[0] == num_cells_x - 1 - in_amount)
      mask = np.logical_or(mask, available_cell_indices[1] == in_amount)
      mask = np.logical_or(mask, available_cell_indices[1] == num_cells_y - 1 - in_amount)
      x_cells = available_cell_indices[0][mask]
      y_cells = available_cell_indices[1][mask]
      cell_centers = np.stack(((x_cells + 0.5)*cell_size_x + map_lb[0], (y_cells + 0.5)*cell_size_y + map_lb[1]), axis=1)
      dists = np.linalg.norm(cell_centers - pos, axis=1)
      argmin = np.argmin(dists)
      min_dist = dists[argmin]
      min_dist_cell = (x_cells[argmin], y_cells[argmin])
      min_dist_cell_center = cell_centers[argmin]
          
      # Plan path to map border
      start = np.zeros(2)
      start[0] = (pos[0] - map_lb[0])/cell_size_x
      start[1] = (pos[1] - map_lb[1])/cell_size_y

      goal = np.zeros(2)
      goal[0] = (min_dist_cell_center[0] - map_lb[0])/cell_size_x
      goal[1] = (min_dist_cell_center[1] - map_lb[1])/cell_size_y

      path = polyanya_wrapper.shortest_path(start, goal)
      path[:, 0] = path[:, 0]*cell_size_x + map_lb[0]
      path[:, 1] = path[:, 1]*cell_size_y + map_lb[1]

      t1 = t
      for path_pos1, path_pos2 in zip(path[:-1], path[1:]):
        disp = path_pos2 - path_pos1
        dist = np.linalg.norm(disp)
        vel = -disp/dist*speed
        delta_t = dist/speed
        t2 = t1 - delta_t
        anti_tws.append((t2, t1))
        anti_tw_p0.append(path_pos1 - vel*t1)
        anti_tw_vels.append(vel)
        target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
        anti_tw_to_target_ptr.append(target_idx)
        t1 = t2
        pos = path_pos2
        
        if t2 <= 0:
          break

      t = t1

      if t > 0:
        # Move out of map
        if min_dist_cell[0] == 0:
          # Move in -x direction
          tw_vel = np.array([speed, 0.])
        elif min_dist_cell[0] == num_cells_x - 1:
          # Move in +x direction
          tw_vel = np.array([-speed, 0.])
        elif min_dist_cell[1] == 0:
          # Move in -y direction
          tw_vel = np.array([0., speed])
        elif min_dist_cell[1] == num_cells_y - 1:
          # Move in +y direction
          tw_vel = np.array([0., -speed])
        else:
          tw_vel = np.zeros(2)

        anti_tws.append((0., t))
        anti_tw_p0.append(pos - t*tw_vel)
        anti_tw_vels.append(tw_vel)
        target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
        anti_tw_to_target_ptr.append(target_idx)
    else:
      anti_tws.append((0., tws[first_tw_idx][0]))
      anti_tw_p0.append(tw_p0[first_tw_idx])
      anti_tw_vels.append(tw_vels[first_tw_idx])
      target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
      anti_tw_to_target_ptr.append(target_idx)

    sort_idx = np.argsort([anti_tws[anti_tw_idx][0] for anti_tw_idx in target_to_anti_tw_ptr[target_idx]])
    anti_tw_p0[target_to_anti_tw_ptr[target_idx][0]:] = [anti_tw_p0[target_to_anti_tw_ptr[target_idx][idx]] for idx in sort_idx]
    anti_tw_vels[target_to_anti_tw_ptr[target_idx][0]:] = [anti_tw_vels[target_to_anti_tw_ptr[target_idx][idx]] for idx in sort_idx]
    anti_tws[target_to_anti_tw_ptr[target_idx][0]:] = [anti_tws[target_to_anti_tw_ptr[target_idx][idx]] for idx in sort_idx]
    anti_tw_to_target_ptr[target_to_anti_tw_ptr[target_idx][0]:] = [anti_tw_to_target_ptr[target_to_anti_tw_ptr[target_idx][idx]] for idx in sort_idx]

  anti_tws = np.array(anti_tws)
  anti_tw_p0 = np.array(anti_tw_p0)
  anti_tw_vels = np.array(anti_tw_vels)
  if do_save:
    np.save(save_path + '/anti_tws.npy', anti_tws)
    np.save(save_path + '/anti_tw_p0.npy', anti_tw_p0)
    np.save(save_path + '/anti_tw_vels.npy', anti_tw_vels)
    np.save(save_path + '/anti_tw_to_target_ptr.npy', anti_tw_to_target_ptr)
    with open(save_path + '/target_to_anti_tw_ptr.pkl', 'wb') as f:
      pickle.dump(target_to_anti_tw_ptr, f)

  if make_splines:
    anti_tws = np.array(anti_tws)
    anti_tw_p0 = np.array(anti_tw_p0)
    anti_tw_vels = np.array(anti_tw_vels)

    initial_anti_tw_pos_trj_per_target = []
    final_anti_tw_pos_trj_per_target = []
    for target_idx in range(num_targets):
      ptr = [anti_tw_idx for anti_tw_idx in target_to_anti_tw_ptr[target_idx] if anti_tws[anti_tw_idx, 0] < tws[target_to_tw_ptr[target_idx][0], 0]]
      if len(ptr) == 0:
        initial_anti_tw_pos_trj_per_target.append(None)
        continue
        
      this_anti_tws = anti_tws[ptr]
      times = np.concatenate(([this_anti_tws[0, 0]], this_anti_tws[:, 1]))
      first_anti_tw_start_position = anti_tw_p0[ptr[0]] + anti_tw_vels[ptr[0]]*anti_tws[ptr[0], 0]
      anti_tw_end_positions = anti_tw_p0[ptr] + anti_tw_vels[ptr]*np.tile(anti_tws[ptr, 1:], (1, target_dim_q))
      positions = np.concatenate((first_anti_tw_start_position.reshape(1, -1), anti_tw_end_positions)) # Positions at all waypoints of the pwl trj

      vel1 = anti_tw_vels[ptr[0]]
      vel2 = tw_vels[target_to_tw_ptr[target_idx][0]]
      collision_free = False
      while not collision_free:
        spline = make_interp_spline(times, positions, bc_type=([(1, vel1)], [(1, vel2)]))
        collision_free = True
        break # TODO: maybe take out, but if I just say while False the spline is never created
        for t in np.linspace(times[0], times[-1], 50):
          pos = spline(t)
          cell = ((pos - map_lb)/np.array([cell_size_x, cell_size_y])).astype(int)
          if 0 <= cell[0] < occupancy.shape[0] and 0 <= cell[1] < occupancy.shape[1] and occupancy[cell[0], cell[1]]:
          # if np.any([point_in_rect(*pos, *np.array(rect).flatten()) for rect in obstacle_rects]):
            print('collision')
            collision_free = False
            time_idx = np.where(times > t)[0][0]
            times = np.concatenate((times[:time_idx], [0.5*times[time_idx - 1] + 0.5*times[time_idx]], times[time_idx:]))
            positions = np.concatenate((positions[:time_idx], [0.5*positions[time_idx - 1] + 0.5*positions[time_idx]], positions[time_idx:]))
            break
      initial_anti_tw_pos_trj_per_target.append(spline)

    for target_idx in range(num_targets):
      ptr = [anti_tw_idx for anti_tw_idx in target_to_anti_tw_ptr[target_idx] if anti_tws[anti_tw_idx, 1] > tws[target_to_tw_ptr[target_idx][-1], 1]]
      if len(ptr) == 0:
        final_anti_tw_pos_trj_per_target.append(None)
        continue
      this_anti_tws = anti_tws[ptr]
      times = np.concatenate(([this_anti_tws[0, 0]], this_anti_tws[:, 1]))
      first_anti_tw_start_position = anti_tw_p0[ptr[0]] + anti_tw_vels[ptr[0]]*anti_tws[ptr[0], 0]
      anti_tw_end_positions = anti_tw_p0[ptr] + anti_tw_vels[ptr]*np.tile(anti_tws[ptr, 1:], (1, target_dim_q))
      positions = np.concatenate((first_anti_tw_start_position.reshape(1, -1), anti_tw_end_positions)) # Positions at all waypoints of the pwl trj

      vel1 = tw_vels[target_to_tw_ptr[target_idx][-1]]
      vel2 = anti_tw_vels[ptr[-1]]
      collision_free = False
      while not collision_free:
        spline = make_interp_spline(times, positions, bc_type=([(1, vel1)], [(1, vel2)]))
        collision_free = True
        break # TODO: maybe take out, but if I just say while False the spline is never created
        for t in np.linspace(times[0], times[-1], 50):
          pos = spline(t)
          cell = ((pos - map_lb)/np.array([cell_size_x, cell_size_y])).astype(int)
          if 0 <= cell[0] < occupancy.shape[0] and 0 <= cell[1] < occupancy.shape[1] and occupancy[cell[0], cell[1]]:
          # if np.any([point_in_rect(*pos, *np.array(rect).flatten()) for rect in obstacle_rects]):
            print('collision')
            collision_free = False
            time_idx = np.where(times > t)[0][0]
            times = np.concatenate((times[:time_idx], [0.5*times[time_idx - 1] + 0.5*times[time_idx]], times[time_idx:]))
            positions = np.concatenate((positions[:time_idx], [0.5*positions[time_idx - 1] + 0.5*positions[time_idx]], positions[time_idx:]))
            break
      final_anti_tw_pos_trj_per_target.append(spline)

    if do_save:
      with open(save_path + '/initial_anti_tw_pos_trj_per_target.pkl', 'wb') as f:
        pickle.dump(initial_anti_tw_pos_trj_per_target, f)
      with open(save_path + '/final_anti_tw_pos_trj_per_target.pkl', 'wb') as f:
        pickle.dump(final_anti_tw_pos_trj_per_target, f)

if len(sys.argv) == num_necessary_argv:
  do_visualize = sys.argv[3] == 'True'
else:
  do_visualize = True

if not do_visualize:
  quit()

from visualize_mdmt_tsp_o import visualize

if make_splines:
  visualize(time_seqs, \
            pos_seqs, \
            [], \
            target_interception_times, \
            tws, \
            tw_p0, \
            tw_vels, \
            target_to_tw_ptr, \
            tw_to_target_ptr, \
            start_positions, \
            [], \
            occupancy, \
            map_lb, \
            map_ub, \
            T, \
            obstacle_rects, anti_tws, anti_tw_p0, anti_tw_vels, anti_tw_to_target_ptr, target_to_anti_tw_ptr, pos_trj_per_target=pos_trj_per_target, initial_anti_tw_pos_trj_per_target=pos_trj_per_target, final_anti_tw_pos_trj_per_target=pos_trj_per_target)
else:
  visualize(time_seqs, \
            pos_seqs, \
            [], \
            target_interception_times, \
            tws, \
            tw_p0, \
            tw_vels, \
            target_to_tw_ptr, \
            tw_to_target_ptr, \
            start_positions, \
            [], \
            occupancy, \
            map_lb, \
            map_ub, \
            T, \
            obstacle_rects, anti_tws, anti_tw_p0, anti_tw_vels, anti_tw_to_target_ptr, target_to_anti_tw_ptr)
