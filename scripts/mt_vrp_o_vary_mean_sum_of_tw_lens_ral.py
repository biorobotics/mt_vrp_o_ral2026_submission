import numpy as np
import time
from png_to_boxes import im_to_rects, rects_to_polytopes, get_shared_rect_boundaries, get_connected_rect_component
from fixed_sequence_planner_fast_targets import fixed_sequence_planner_fast_targets
from mt_vrp_o_branch_and_price_fast_targets import mt_vrp_o_branch_and_price_planner
from mt_vrp_o_branch_and_price_fast_tw import mt_vrp_o_branch_and_price_planner as mt_vrp_o_branch_and_price_planner_tw_labels
from mt_vrp_o_sequence_ignoring_motion import mt_vrp_o_sequence_ignoring_motion

import sys
sys.path.append('../build/')
import os
import pickle
import subprocess
import psutil
import multiprocessing

if __name__ == '__main__':
  multiprocessing.set_start_method('forkserver')

  do_save = True
  repo_path = '../'
  experiment_path = repo_path + '/data/' + time.strftime("%m_%d_%Y") + '/'
  experiment_timestr = time.strftime("%Y%m%d-%H%M%S")

  num_necessary_argv = 2

  gen_instances = False

  if gen_instances:
    input('This script will generate instances where they do not exist. Press enter if this is fine')
    pass

  run_branch_and_price = True
  run_ignore_motion_heuristic = False

  run_no_planners = False

  time_limit = 600.

  # map_file = '../maps/maze512-1-0.png'
  # prespecify_num_segments_in_instance_gen = False

  map_file = ''

  # Random seed is for instance generation
  for random_seed in range(10):
    for num_targets in [12]:
      occupancy_prob = 0.2
      min_num_tw = 1
      max_num_tw = 2
      target_vmin = 0.5
      target_vmax = 1.
      capacity_factor = 2.
      min_demand = 1
      max_demand = 10
      vmax_agent = 1.0
      for num_agents in [3]:
        for num_cells in [30]:
          for mean_sum_of_tws in [30, 50, 70, 90]:
            min_sum_of_tws = mean_sum_of_tws - 1
            max_sum_of_tws = mean_sum_of_tws + 1
            instance_prefix = repo_path + '/data/11_16_2026/mt_vrp_o_instances_vary_mean_sum_of_tws_start_with_90/'
            if len(map_file):
              instance_path = instance_prefix + '/targ' + str(num_targets) + '_win' + str(min_sum_of_tws) + '_' + str(max_sum_of_tws) + '_random_seed' + str(random_seed) + '_vmaxa' + str(vmax_agent) + '_num_tw' + str(min_num_tw) + '_' + str(max_num_tw) + '_' + str(num_agents) + 'agents_capfactor' + str(capacity_factor) + '_vmint' + str(target_vmin) + '_vmaxt' + str(target_vmax) + '_demand' + str(min_demand) + '_' + str(max_demand) + '/'
            else:
              instance_path = instance_prefix + '/targ' + str(num_targets) + '_win' + str(min_sum_of_tws) + '_' + str(max_sum_of_tws) + '_random_seed' + str(random_seed) + '_occprob' + str(occupancy_prob) + '_vmaxa' + str(vmax_agent) + '_num_tw' + str(min_num_tw) + '_' + str(max_num_tw) + '_' + str(num_agents) + 'agents_capfactor' + str(capacity_factor) + '_vmint' + str(target_vmin) + '_vmaxt' + str(target_vmax) + '_demand' + str(min_demand) + '_' + str(max_demand) + '_' + str(num_cells) + 'cells/'

            print(instance_path)

            # Instance generation
            if gen_instances and not os.path.exists(instance_path):
              print('Generating instance')
              single_depot = True
              python_proc = subprocess.Popen(['python3', 'generate_mt_vrp_o_instance_nonuniform_demands.py', str(random_seed), instance_path, 'False', str(num_targets), str(min_sum_of_tws), str(max_sum_of_tws), str(occupancy_prob), str(vmax_agent), str(min_num_tw), str(max_num_tw), str(num_agents), str(num_cells), map_file, str(single_depot), str(target_vmin), str(target_vmax), str(capacity_factor), str(min_demand), str(max_demand)], shell=False)
              while python_proc.poll() is None:
                time.sleep(1)

            target_rads = None

            tw_p0 = np.load(instance_path + '/tw_p0.npy')
            tw_vels = np.load(instance_path + '/tw_vels.npy')
            tws = np.load(instance_path + '/tws.npy')
            tw_to_target_ptr = np.load(instance_path + '/tw_to_target_ptr.npy')
            with open(instance_path + '/target_to_tw_ptr.pkl', 'rb') as f:
              target_to_tw_ptr = pickle.load(f)
            start_positions = np.load(instance_path + '/start_positions.npy')
            assert(np.all([start_positions[0] == start_pos for start_pos in start_positions[1:]]))
            map_lb = np.load(instance_path + '/map_lb.npy')
            map_ub = np.load(instance_path + '/map_ub.npy')
            occupancy = np.load(instance_path + '/occupancy.npy')
            T = np.load(instance_path + '/T.npy')
            num_cells_x = occupancy.shape[0]
            num_cells_y = occupancy.shape[1]

            demand_per_target = np.load(instance_path + '/demand_per_target.npy')
            capacity_per_agent = np.load(instance_path + '/capacity_per_agent.npy').item()

            cell_size_x = (map_ub[0] - map_lb[0])/num_cells_x
            cell_size_y = (map_ub[1] - map_lb[1])/num_cells_y
            obstacle_rects = im_to_rects(np.copy(occupancy.reshape(num_cells_x, num_cells_y, 1)))
            obstacle_rects = [((rect[0][0]*cell_size_x + map_lb[0], rect[0][1]*cell_size_y + map_lb[1]), (rect[1][0]*cell_size_x + map_lb[0], rect[1][1]*cell_size_y + map_lb[1])) for rect in obstacle_rects] # Account for spatial extent of cells

            if os.path.isfile(instance_path + '/anti_tws.npy'):
              anti_tws = np.load(instance_path + '/anti_tws.npy')
              anti_tw_p0 = np.load(instance_path + '/anti_tw_p0.npy')
              anti_tw_vels = np.load(instance_path + '/anti_tw_vels.npy')
              anti_tw_to_target_ptr = np.load(instance_path + '/anti_tw_to_target_ptr.npy')
              with open(instance_path + '/target_to_anti_tw_ptr.pkl', 'rb') as f:
                target_to_anti_tw_ptr = pickle.load(f)
            else:
              anti_tws = []
              anti_tw_p0 = []
              anti_tw_vels = []
              anti_tw_to_target_ptr = []
              target_to_anti_tw_ptr = []

            target_rads = None

            pos_trj_per_target = None
            initial_anti_tw_pos_trj_per_target = None
            final_anti_tw_pos_trj_per_target = None

            # Planning
            obstacles_info = (occupancy, map_lb, map_ub)

            with open(instance_path + '/time_seqs.pkl', 'rb') as f:
              time_seq_per_agent = pickle.load(f)

            with open(instance_path + '/pos_seqs.pkl', 'rb') as f:
              pos_seq_per_agent = pickle.load(f)

            cost = np.sum([np.sum(np.linalg.norm(np.diff(pos_seq, axis=0), axis=1)) for pos_seq in pos_seq_per_agent])
            with open(instance_path + '/target_seqs.pkl', 'rb') as f:
              target_seq_per_agent = pickle.load(f)

            known_feas_target_seq_per_agent = target_seq_per_agent
            known_feas_cost = cost

            target_interception_times = np.load(instance_path + '/target_interception_times.npy')

            selected_pts_per_target = np.inf*np.ones((num_targets, 3))
            selected_pts_per_target[:, 0] = target_interception_times
            for target_idx in range(num_targets):
              for tw_idx in target_to_tw_ptr[target_idx]:
                if tws[tw_idx, 0] <= target_interception_times[target_idx] <= tws[tw_idx, 1]:
                  selected_pts_per_target[target_idx, 1:] = tw_p0[tw_idx] + tw_vels[tw_idx]*target_interception_times[target_idx]
                  break

            if run_no_planners:
              '''
              cost = 0.
              target_seq_per_agent = [[] for agent_idx in range(num_agents)]
              selected_pts_per_target = []
              time_seq_per_agent = []
              pos_seq_per_agent = []
              target_interception_times = np.inf*np.ones(num_targets)
              '''
              continue

            if run_branch_and_price:
              if len(sys.argv) == num_necessary_argv:
                planner_name = sys.argv[1]
                if sys.argv[1] == 'presented':
                  only_compute_tour_costs_for_int_feas_solns = True
                  only_compute_tour_costs_for_mp_solns = True
                  use_affine_h_val = True
                  use_lbg = False
                  use_path_unfolding = False
                  num_segments_per_target = np.load('best_num_segments_per_target_presented.npy').item()
                elif sys.argv[1] == 'no_affine_heuristic':
                  only_compute_tour_costs_for_int_feas_solns = True
                  only_compute_tour_costs_for_mp_solns = True
                  use_affine_h_val = False
                  use_lbg = False
                  use_path_unfolding = False
                  num_segments_per_target = np.load('best_num_segments_per_target_no_affine_heuristic.npy').item()
                elif sys.argv[1] == 'nonlazy':
                  only_compute_tour_costs_for_int_feas_solns = False
                  only_compute_tour_costs_for_mp_solns = False
                  use_affine_h_val = True
                  use_lbg = False
                  use_path_unfolding = False
                  num_segments_per_target = np.load('best_num_segments_per_target_nonlazy.npy').item()
                elif sys.argv[1] == 'lbg':
                  only_compute_tour_costs_for_int_feas_solns = True
                  only_compute_tour_costs_for_mp_solns = True
                  use_affine_h_val = False
                  use_lbg = True
                  use_path_unfolding = False
                  num_segments_per_target = np.load('best_num_segments_per_target_lbg.npy').item()
                elif sys.argv[1] == 'path_unfolding':
                  only_compute_tour_costs_for_int_feas_solns = True
                  only_compute_tour_costs_for_mp_solns = True
                  use_affine_h_val = False
                  use_lbg = True
                  use_path_unfolding = True
                  num_segments_per_target = np.load('best_num_segments_per_target_path_unfolding.npy').item()
                else:
                  assert False, 'Unrecognized planner'

                print('Running %s method' %(sys.argv[1]))
                print('num_segments_per_target = %d' %(num_segments_per_target))
              else:
                planner_name = 'presented'
                only_compute_tour_costs_for_int_feas_solns = True
                only_compute_tour_costs_for_mp_solns = True
                use_affine_h_val = True
                use_lbg = False
                use_path_unfolding = False
                num_segments_per_target = np.load('best_num_segments_per_target_presented.npy').item()

              use_target_labels = False
              subopt_factor = 1.0
              use_dominance = True
              use_lb_heuristic_pricing = False
              refine_bounds = False
              use_partial_dominance = False
              for use_target_labels in [False]:
                print('refine_bounds =', refine_bounds)
                print('use_dominance =', use_dominance)
                max_labels_per_node = 1
                print('Running branch and price')
                trial_timestr = time.strftime("%Y%m%d-%H%M%S")
                save_path = experiment_path + '/branch_and_price_mt_vrp_o_' + experiment_timestr + '/' + trial_timestr + '/'
                i = 0
                while os.path.exists(save_path):
                  save_path = experiment_path + '/branch_and_price_mt_vrp_o_' + experiment_timestr + '/' + trial_timestr + '_' + str(i) + '/'
                  i += 1
                if do_save:
                  assert(not os.path.exists(save_path))
                  os.makedirs(save_path)
                  np.save(save_path + '/instance_path.npy', instance_path)

                params_dict = dict()
                params_dict['num_segments_per_target'] = num_segments_per_target
                params_dict['num_target_seqs_to_return'] = -1
                params_dict['max_labels_per_node'] = max_labels_per_node
                params_dict['use_dummy_column'] = False
                params_dict['only_compute_tour_costs_for_int_feas_solns'] = only_compute_tour_costs_for_int_feas_solns
                params_dict['use_affine_h_val'] = use_affine_h_val
                params_dict['use_affine_ub'] = False
                params_dict['subopt_factor'] = subopt_factor
                params_dict['refine_bounds'] = refine_bounds
                params_dict['use_dominance_not_at_depot'] = use_dominance
                params_dict['use_dominance_at_depot'] = use_dominance
                params_dict['use_partial_dominance'] = use_partial_dominance
                params_dict['use_refined_segmentation_in_pricing'] = False
                params_dict['only_compute_tour_costs_for_mp_solns'] = only_compute_tour_costs_for_mp_solns
                params_dict['use_lb_heuristic_pricing'] = use_lb_heuristic_pricing
                params_dict['use_ub_heuristic_pricing'] = False
                params_dict['use_mtvg_for_gcs'] = True
                params_dict['use_mtvg_for_pricing'] = True
                params_dict['use_mtvg_for_pricing_filter'] = False
                params_dict['use_dfs_initialization'] = True
                params_dict['use_vgraph_for_ub'] = True
                params_dict['use_vgraph_for_lb'] = True
                params_dict['simplify_ub_computation_because_targets_are_slow'] = True
                params_dict['use_lbg'] = use_lbg
                params_dict['use_path_unfolding'] = use_path_unfolding

                num_threads = psutil.cpu_count(logical=False) - 1 # Leave one core free for OS tasks
                if use_target_labels:
                  ret = mt_vrp_o_branch_and_price_planner(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax_agent, start_positions[0], 0., num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info)
                else:
                  ret = mt_vrp_o_branch_and_price_planner_tw_labels(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax_agent, start_positions[0], 0., num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info)
                
                time_seq_per_agent, pos_seq_per_agent, target_interception_times, target_seq_per_agent, cost, planning_time = ret

                with open('pause.txt', 'r') as f:
                  lines = f.readlines()
                if len(lines) and lines[0] == 'True\n':
                  input('Paused. Press enter to continue')

            if run_ignore_motion_heuristic:
              for (use_cvrp, use_vrptw) in [(True, False)]:
                print('Running ignore_motion_heuristic')
                trial_timestr = time.strftime("%Y%m%d-%H%M%S")
                save_path = experiment_path + '/ignore_motion_heuristic_mt_vrp_o_' + experiment_timestr + '/' + trial_timestr + '/'
                i = 0
                while os.path.exists(save_path):
                  save_path = experiment_path + '/ignore_motion_heuristic_mt_vrp_o_' + experiment_timestr + '/' + trial_timestr + '_' + str(i) + '/'
                  i += 1
                if do_save:
                  assert(not os.path.exists(save_path))
                  os.makedirs(save_path)
                  np.save(save_path + '/instance_path.npy', instance_path)

                params_dict = dict()
                params_dict['use_cvrp'] = use_cvrp
                params_dict['use_vrptw'] = use_vrptw

                num_threads = psutil.cpu_count(logical=False) - 1 # Leave one core free for OS tasks
                ret = mt_vrp_o_sequence_ignoring_motion(tw_p0, tw_vels, tws, tw_to_target_ptr, target_to_tw_ptr, vmax_agent, start_positions[0], 0., num_threads, num_agents, time_limit, do_save, save_path, params_dict, demand_per_target, capacity_per_agent, obstacles_info)
                
                time_seq_per_agent, pos_seq_per_agent, target_interception_times, target_seq_per_agent, cost, planning_time = ret

                with open('pause.txt', 'r') as f:
                  lines = f.readlines()
                if len(lines) and lines[0] == 'True\n':
                  input('Paused. Press enter to continue')

  do_visualize = False
  if do_visualize and np.isfinite(cost):
    from visualize_mdmt_tsp_o import visualize
    visualize(time_seq_per_agent, \
              pos_seq_per_agent, \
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
              obstacle_rects, anti_tws, anti_tw_p0, anti_tw_vels, anti_tw_to_target_ptr, target_to_anti_tw_ptr, pos_trj_per_target=pos_trj_per_target, initial_anti_tw_pos_trj_per_target=initial_anti_tw_pos_trj_per_target, final_anti_tw_pos_trj_per_target=final_anti_tw_pos_trj_per_target, target_rads=target_rads, progress_time=False, show_anti_tw=True)
