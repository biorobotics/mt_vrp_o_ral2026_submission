import numpy as np
import time
import rospkg
from geometry_utils import *
import sys
from os.path import expanduser
import os
import pickle
from spawn_child_rngs import spawn_child_rngs

np.set_printoptions(linewidth=np.inf)

repo_path = '../'

instance_superdirs = [repo_path + '/data/06_24_2026/mt_vrp_o_instances_vary_num_tw/']
save_superdir = repo_path + '/data/06_24_2026/mt_vrp_o_instances_vary_num_tw/'

do_save = True

sum_of_tws = 50
initial_num_tw = 2
target_num_options = [18]
random_seed_options = set(range(10))
  
for instance_superdir in instance_superdirs:
  for instance_folder in os.listdir(instance_superdir):
    instance_path = instance_superdir + '/' + instance_folder + '/'
    if not os.path.isdir(instance_path):
      continue

    obstacle_density = np.load(instance_path + '/occupancy_prob.npy')
    if obstacle_density != 0.2:
      continue

    with open(instance_path + '/target_to_tw_ptr.pkl', 'rb') as f:
      target_to_tw_ptr = pickle.load(f)

    if len(target_to_tw_ptr) not in target_num_options:
      continue

    if len(target_to_tw_ptr[0]) != initial_num_tw:
      continue

    num_targets = len(target_to_tw_ptr)

    random_seed = np.load(instance_path + '/random_seed.npy').item()

    if random_seed not in random_seed_options:
      continue

    with open(instance_path + '/time_seqs.pkl', 'rb') as f:
      time_seqs = pickle.load(f)
    with open(instance_path + '/pos_seqs.pkl', 'rb') as f:
      pos_seqs = pickle.load(f)
    with open(instance_path + '/target_seqs.pkl', 'rb') as f:
      target_seqs = pickle.load(f)
    target_interception_times = np.load(instance_path + '/target_interception_times.npy')
    tws = np.load(instance_path + '/tws.npy')
    if np.abs(np.sum(np.diff(tws[target_to_tw_ptr[0]], axis=1)) - sum_of_tws) >= 1e-10:
      continue
    tw_p0 = np.load(instance_path + '/tw_p0.npy')
    tw_vels = np.load(instance_path + '/tw_vels.npy')
    tw_to_target_ptr = np.load(instance_path + '/tw_to_target_ptr.npy')
    start_positions = np.load(instance_path + '/start_positions.npy')
    num_agents = len(start_positions)
    occupancy = np.load(instance_path + '/occupancy.npy')
    map_lb = np.load(instance_path + '/map_lb.npy')
    map_ub = np.load(instance_path + '/map_ub.npy')
    vmax_agent = np.load(instance_path + '/vmax_agent.npy')
    T = np.load(instance_path + '/T.npy')
    random_seed = np.load(instance_path + '/random_seed.npy')
    occupancy_prob = np.load(instance_path + '/occupancy_prob.npy')
    map_file = np.load(instance_path + '/map_file.npy')

    anti_tws = np.load(instance_path + '/anti_tws.npy')
    anti_tw_p0 = np.load(instance_path + '/anti_tw_p0.npy')
    anti_tw_vels = np.load(instance_path + '/anti_tw_vels.npy')
    anti_tw_to_target_ptr = np.load(instance_path + '/anti_tw_to_target_ptr.npy')
    with open(instance_path + '/target_to_anti_tw_ptr.pkl', 'rb') as f:
      target_to_anti_tw_ptr = pickle.load(f)

    rng = np.random.default_rng(np.random.SeedSequence(12345).spawn(random_seed + 1)[-1])
    rngs_per_target = spawn_child_rngs(rng, num_targets)
    num_tws_to_save = [4, 6, 8]
    max_num_tw = max(num_tws_to_save)
    for num_tw in range(initial_num_tw + 1, max_num_tw + 1):
      new_tws = []
      new_tw_p0 = []
      new_tw_vels = []
      new_tw_to_target_ptr = []
      new_target_to_tw_ptr = [[] for target_idx in range(num_targets)]
      tw_lens = tws[:, 1] - tws[:, 0]
      for target_idx in range(num_targets):
        assert(len(target_to_tw_ptr[target_idx]) == num_tw - 1)
        ptr = target_to_tw_ptr[target_idx]
        tw_selection_probs = tw_lens[ptr]/np.sum(tw_lens[ptr])
        idx_to_split = rngs_per_target[target_idx].choice(ptr, p=tw_selection_probs)
        for tw_idx in target_to_tw_ptr[target_idx]:
          if tw_idx == idx_to_split:
            split_t = rngs_per_target[target_idx].uniform(*tws[tw_idx])
            new_tws.append((tws[tw_idx][0], split_t))
            new_tws.append((split_t, tws[tw_idx][1]))
            new_tw_p0.append(tw_p0[tw_idx])
            new_tw_p0.append(tw_p0[tw_idx])
            new_tw_vels.append(tw_vels[tw_idx])
            new_tw_vels.append(tw_vels[tw_idx])
            new_target_to_tw_ptr[target_idx].append(len(new_tw_to_target_ptr))
            new_tw_to_target_ptr.append(target_idx)
            new_target_to_tw_ptr[target_idx].append(len(new_tw_to_target_ptr))
            new_tw_to_target_ptr.append(target_idx)
          else:
            new_tws.append(tws[tw_idx])
            new_tw_p0.append(tw_p0[tw_idx])
            new_tw_vels.append(tw_vels[tw_idx])
            new_target_to_tw_ptr[target_idx].append(len(new_tw_to_target_ptr))
            new_tw_to_target_ptr.append(target_idx)

      tws = np.array(new_tws)
      tw_p0 = np.array(new_tw_p0)
      tw_vels = np.array(new_tw_vels)
      tw_to_target_ptr = np.array(new_tw_to_target_ptr)
      target_to_tw_ptr = new_target_to_tw_ptr
      for target_idx in range(num_targets):
        assert(len(target_to_tw_ptr[target_idx]) == num_tw)
      if do_save and (num_tw in num_tws_to_save):
        save_path = save_superdir + '/targ' + str(num_targets) + '_win' + str(sum_of_tws) + '_random_seed' + str(random_seed) + '_occprob' + str(occupancy_prob) + '_vmaxa' + str(vmax_agent) + '_' + str(num_tw) + 'win_' + str(num_agents) + 'agents/'
        print('Saving to %s' %(save_path))
        if do_save and not os.path.exists(save_path):
          os.makedirs(save_path)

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
        np.save(save_path + '/vmax_agent.npy', vmax_agent)
        np.save(save_path + '/T.npy', T)
        np.save(save_path + '/random_seed.npy', random_seed)
        np.save(save_path + '/occupancy_prob.npy', occupancy_prob)
        np.save(save_path + '/map_file.npy', map_file)
        with open(save_path + '/target_to_tw_ptr.pkl', 'wb') as f:
          pickle.dump(target_to_tw_ptr, f)

        np.save(save_path + '/anti_tws.npy', anti_tws)
        np.save(save_path + '/anti_tw_p0.npy', anti_tw_p0)
        np.save(save_path + '/anti_tw_vels.npy', anti_tw_vels)
        np.save(save_path + '/anti_tw_to_target_ptr.npy', anti_tw_to_target_ptr)
        with open(save_path + '/target_to_anti_tw_ptr.pkl', 'wb') as f:
          pickle.dump(target_to_anti_tw_ptr, f)
