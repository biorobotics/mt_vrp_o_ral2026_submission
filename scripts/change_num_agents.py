import numpy as np
import time
from geometry_utils import *
import sys
from os.path import expanduser
import os
import pickle
import shutil
import prtpy
from prtpy.packing.first_fit import decreasing as first_fit_decreasing

np.set_printoptions(linewidth=np.inf)

repo_path = '../'

instance_superdirs = [repo_path + '/data/11_17_2026/mt_vrp_o_instances_vary_num_agents/']
save_superdir = repo_path + '/data/11_17_2026/mt_vrp_o_instances_vary_num_agents/'

do_save = True

initial_num_agents = 3
target_num_options = [12]
capacity_factor_options = [2.0]
min_sum_of_tws_options = [49]
max_sum_of_tws_options = [51]
vmax_options = [1.0]

for instance_superdir in instance_superdirs:
  for instance_folder in sorted(os.listdir(instance_superdir)):
    instance_path = instance_superdir + '/' + instance_folder + '/'
    if not os.path.isdir(instance_path):
      continue

    if np.load(instance_path + '/start_positions.npy').shape[0] != initial_num_agents:
      continue

    if np.load(instance_path + '/capacity_factor.npy') not in capacity_factor_options:
      continue

    with open(instance_path + '/target_to_tw_ptr.pkl', 'rb') as f:
      target_to_tw_ptr = pickle.load(f)

    if len(target_to_tw_ptr) not in target_num_options:
      continue

    if np.load(instance_path + '/min_sum_of_tws.npy') not in min_sum_of_tws_options:
      continue

    if np.load(instance_path + '/max_sum_of_tws.npy') not in max_sum_of_tws_options:
      continue

    if np.load(instance_path + '/vmax_agent.npy') not in vmax_options:
      continue

    num_targets = len(target_to_tw_ptr)

    with open(instance_path + '/target_seqs.pkl', 'rb') as f:
      target_seqs = pickle.load(f)

    capacity_factor = np.load(instance_path + '/capacity_factor.npy').item()
    min_demand = np.load(instance_path + '/min_demand.npy')
    max_demand = np.load(instance_path + '/max_demand.npy')

    demand_per_target = np.load(instance_path + '/demand_per_target.npy')

    random_seed = np.load(instance_path + '/random_seed.npy')
    rng = np.random.default_rng(np.random.SeedSequence(12345).spawn(random_seed + 1)[-1])
    demands_rng = rng.spawn(1)[0]

    for num_agents in [4, 5, 6]:
      if do_save:
        new_instance_folder = instance_folder.replace(str(initial_num_agents) + 'agents', str(num_agents) + 'agents')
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

        start_positions = np.load(instance_path + '/start_positions.npy')
        if initial_num_agents != 1:
          assert(np.all(start_positions[1:, 0] == start_positions[0, 0]))
          assert(np.all(start_positions[1:, 1] == start_positions[0, 1]))
        start_positions = np.tile(start_positions[:1], (num_agents, 1))

        while True:
          capacity_per_agent = capacity_factor*np.ceil(np.sum(demand_per_target)/num_agents)
          if np.any(demand_per_target > capacity_per_agent):
            demand_per_target = demands_rng.choice(np.arange(min_demand, max_demand + 1), size=num_targets).astype(float)
            continue
          demand_dict = {target_idx: demand_per_target[target_idx] for target_idx in range(num_targets)}
          targets_per_agent = prtpy.pack(algorithm=first_fit_decreasing, binsize=capacity_per_agent, items=demand_dict)
          if len(targets_per_agent) > num_agents:
            demand_per_target = demands_rng.choice(np.arange(min_demand, max_demand + 1), size=num_targets).astype(float)
            continue

          break

        np.save(save_path + '/start_positions.npy', start_positions)
        np.save(save_path + '/capacity_per_agent.npy', capacity_per_agent)
        np.save(save_path + '/demand_per_target.npy', demand_per_target)
