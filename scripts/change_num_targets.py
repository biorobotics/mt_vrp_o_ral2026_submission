import numpy as np
import time
from geometry_utils import *
import sys
from os.path import expanduser
import os
import pickle
import shutil

np.set_printoptions(linewidth=np.inf)

repo_path = '../'

instance_superdirs = [repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_maze/']
save_superdir = instance_prefix = repo_path + '/data/11_15_2026/mt_vrp_o_instances_more_capacity_reduce_num_targets_from_15_maze/'

do_save = True

initial_num_targets = 15
agent_num_options = [3]
capacity_factor_options = [2.0]
min_sum_of_tws_options = [49]
max_sum_of_tws_options = [51]
vmax_options = [1.0]

for instance_superdir in instance_superdirs:
  for instance_folder in sorted(os.listdir(instance_superdir)):
    instance_path = instance_superdir + '/' + instance_folder + '/'
    if not os.path.isdir(instance_path):
      continue

    if np.load(instance_path + '/start_positions.npy').shape[0] not in agent_num_options:
      continue

    if np.load(instance_path + '/capacity_factor.npy') not in capacity_factor_options:
      continue

    with open(instance_path + '/target_to_tw_ptr.pkl', 'rb') as f:
      target_to_tw_ptr = pickle.load(f)

    if len(target_to_tw_ptr) != initial_num_targets:
      continue

    if np.load(instance_path + '/min_sum_of_tws.npy') not in min_sum_of_tws_options:
      continue

    if np.load(instance_path + '/max_sum_of_tws.npy') not in max_sum_of_tws_options:
      continue

    if np.load(instance_path + '/vmax_agent.npy') not in vmax_options:
      continue

    with open(instance_path + '/time_seqs.pkl', 'rb') as f:
      time_seqs = pickle.load(f)
    with open(instance_path + '/pos_seqs.pkl', 'rb') as f:
      pos_seqs = pickle.load(f)
    with open(instance_path + '/target_seqs.pkl', 'rb') as f:
      target_seqs = pickle.load(f)

    target_interception_times = np.load(instance_path + '/target_interception_times.npy')
    tws = np.load(instance_path + '/tws.npy')
    tw_p0 = np.load(instance_path + '/tw_p0.npy')
    tw_vels = np.load(instance_path + '/tw_vels.npy')
    tw_to_target_ptr = np.load(instance_path + '/tw_to_target_ptr.npy')

    anti_tws = np.load(instance_path + '/anti_tws.npy')
    anti_tw_p0 = np.load(instance_path + '/anti_tw_p0.npy')
    anti_tw_vels = np.load(instance_path + '/anti_tw_vels.npy')
    anti_tw_to_target_ptr = np.load(instance_path + '/anti_tw_to_target_ptr.npy')
    with open(instance_path + '/target_to_anti_tw_ptr.pkl', 'rb') as f:
      target_to_anti_tw_ptr = pickle.load(f)

    demand_per_target = np.load(instance_path + '/demand_per_target.npy')

    if os.path.isfile(instance_path + '/pos_trj_per_target.pkl'):
      with open(instance_path + '/pos_trj_per_target.pkl', 'rb') as f:
        pos_trj_per_target = pickle.load(f)

    random_seed = np.load(instance_path + '/random_seed.npy')
    rng = np.random.default_rng(np.random.SeedSequence(12345).spawn(random_seed + 1)[-1])
    demands_rng = rng.spawn(1)[0]

    for num_targets in [12, 9, 6]:
      if do_save:
        new_instance_folder = instance_folder.replace('targ' + str(initial_num_targets), 'targ' + str(num_targets))
        save_path = save_superdir + '/' + new_instance_folder + '/'

        print(save_path)
        if do_save and not os.path.exists(save_path):
          os.makedirs(save_path)

        for filename in os.listdir(instance_path):
          src_file_path = instance_path + '/' + filename
          if not os.path.isfile(src_file_path):
            continue
          dst_file_path = save_path + '/' + filename
          shutil.copyfile(src_file_path, dst_file_path) 

        num_agents = np.load(instance_path + '/start_positions.npy').shape[0]

        keep_idx = np.arange(num_targets)
        for agent_idx in range(num_agents):
          keep_idx_for_agent = np.where([target_idx in keep_idx for target_idx in target_seqs[agent_idx]])[0]
          target_seqs[agent_idx] = target_seqs[agent_idx][keep_idx_for_agent]

        tws = np.concatenate([tws[target_to_tw_ptr[idx]] for idx in keep_idx])
        tw_p0 = np.concatenate([tw_p0[target_to_tw_ptr[idx]] for idx in keep_idx])
        tw_vels = np.concatenate([tw_vels[target_to_tw_ptr[idx]] for idx in keep_idx])
        tw_to_target_ptr = np.concatenate([len(target_to_tw_ptr[idx])*[i] for i, idx in enumerate(keep_idx)])
        target_to_tw_ptr = [np.where(tw_to_target_ptr == target_idx)[0] for target_idx in range(num_targets)]

        anti_tws = np.concatenate([anti_tws[target_to_anti_tw_ptr[idx]] for idx in keep_idx])
        anti_tw_p0 = np.concatenate([anti_tw_p0[target_to_anti_tw_ptr[idx]] for idx in keep_idx])
        anti_tw_vels = np.concatenate([anti_tw_vels[target_to_anti_tw_ptr[idx]] for idx in keep_idx])
        anti_tw_to_target_ptr = np.concatenate([len(target_to_anti_tw_ptr[idx])*[i] for i, idx in enumerate(keep_idx)])
        target_to_anti_tw_ptr = [np.where(anti_tw_to_target_ptr == target_idx)[0] for target_idx in range(num_targets)]

        target_interception_times = target_interception_times[keep_idx]

        demand_per_target = demand_per_target[keep_idx]

        if os.path.isfile(instance_path + '/pos_trj_per_target.pkl'):
          pos_trj_per_target = [pos_trj_per_target[target_idx] for target_idx in keep_idx]

        # Modify capacity
        capacity_factor = np.load(instance_path + '/capacity_factor.npy').item()
        capacity_per_agent = capacity_factor*np.ceil(np.sum(demand_per_target)/num_agents)
        min_demand = np.load(instance_path + '/min_demand.npy')
        max_demand = np.load(instance_path + '/max_demand.npy')

        while True:
          capacity_violation = False
          for agent_idx in range(num_agents):
            if len(target_seqs[agent_idx]) == 0:
              continue
            if np.sum(demand_per_target[target_seqs[agent_idx]]) > capacity_per_agent:
              capacity_violation = True
              break

          if not capacity_violation:
            break

          # Resample demands
          print('After removing targets and adjusting capacity, capacity is violated. Resampling demands')
          demand_per_target = demands_rng.choice(np.arange(min_demand, max_demand + 1), size=num_targets).astype(float)

        np.save(save_path + '/capacity_per_agent.npy', capacity_per_agent)
        np.save(save_path + '/demand_per_target.npy', demand_per_target)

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
        with open(save_path + '/target_to_tw_ptr.pkl', 'wb') as f:
          pickle.dump(target_to_tw_ptr, f)

        np.save(save_path + '/anti_tws.npy', anti_tws)
        np.save(save_path + '/anti_tw_p0.npy', anti_tw_p0)
        np.save(save_path + '/anti_tw_vels.npy', anti_tw_vels)
        np.save(save_path + '/anti_tw_to_target_ptr.npy', anti_tw_to_target_ptr)
        with open(save_path + '/target_to_anti_tw_ptr.pkl', 'wb') as f:
          pickle.dump(target_to_anti_tw_ptr, f)

        if os.path.isfile(instance_path + '/pos_trj_per_target.pkl'):
          with open(save_path + '/pos_trj_per_target.pkl', 'wb') as f:
            pickle.dump(pos_trj_per_target, f)
