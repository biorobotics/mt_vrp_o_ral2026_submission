import numpy as np
import time
import rospkg
from geometry_utils import *
import sys
from os.path import expanduser
import os
import pickle
from piecewise_trj import PiecewiseTrj
import shutil

np.set_printoptions(linewidth=np.inf)

repo_path = '../'

instance_superdirs = [repo_path + '/data/11_16_2026/mt_vrp_o_instances_vary_mean_sum_of_tws_start_with_90/']
save_superdir = repo_path + '/data/11_16_2026/mt_vrp_o_instances_vary_mean_sum_of_tws_start_with_90/'

do_save = True

initial_min_sum_of_tws = 89
initial_max_sum_of_tws = 91
target_num_options = [12]

for instance_superdir in instance_superdirs:
  for instance_folder in sorted(os.listdir(instance_superdir)):
    instance_path = instance_superdir + '/' + instance_folder + '/'
    if not os.path.isdir(instance_path):
      continue

    if np.load(instance_path + '/min_sum_of_tws.npy') != initial_min_sum_of_tws:
      continue

    if np.load(instance_path + '/max_sum_of_tws.npy') != initial_max_sum_of_tws:
      continue

    with open(instance_path + '/target_to_tw_ptr.pkl', 'rb') as f:
      target_to_tw_ptr = pickle.load(f)

    num_targets = len(target_to_tw_ptr)

    if num_targets not in target_num_options:
      continue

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

    random_seed = np.load(instance_path + '/random_seed.npy')
    rng = np.random.default_rng(np.random.SeedSequence(12345).spawn(random_seed + 1)[-1])

    eps = 1e-5
    for mean_sum_of_tws in [70, 50, 30]:
      min_sum_of_tws = mean_sum_of_tws - 1
      max_sum_of_tws = mean_sum_of_tws + 1

      for target_idx in range(num_targets):
        new_sum_of_tws = rng.uniform(min_sum_of_tws, max_sum_of_tws)
        tw_lens = tws[target_to_tw_ptr[target_idx]][:, 1] - tws[target_to_tw_ptr[target_idx]][:, 0]
        amount_to_reduce = np.sum(tw_lens) - new_sum_of_tws
        assert(amount_to_reduce > 0)
        shrink_amounts = np.inf*np.ones(len(tw_lens))
        while np.any(shrink_amounts > tw_lens):
          sample = rng.uniform(size=len(tw_lens))
          shrink_amounts = sample/np.sum(sample)*amount_to_reduce
        for i, tw_idx in enumerate(target_to_tw_ptr[target_idx]):
          new_len = tw_lens[i] - shrink_amounts[i]

          if tws[tw_idx][0] <= target_interception_times[target_idx] <= tws[tw_idx][1]:
            tw_start_min = max(target_interception_times[target_idx] + eps - new_len, tws[tw_idx][0])
            tw_start_max = min(target_interception_times[target_idx] - eps, tws[tw_idx][1] - new_len)
          else:
            tw_start_min = tws[tw_idx][0]
            tw_start_max = tws[tw_idx][1] - new_len

          tw_start = rng.uniform(tw_start_min, tw_start_max)
          tw_end = tw_start + new_len

          if tws[tw_idx][0] <= target_interception_times[target_idx] <= tws[tw_idx][1]:
            assert(tw_start <= target_interception_times[target_idx] <= tw_end)

          if tw_start > tws[tw_idx][0]:
            connected_to_existing = False
            for anti_tw_idx in target_to_anti_tw_ptr[target_idx]:
              if anti_tws[anti_tw_idx][1] == tws[tw_idx][0] and np.all(anti_tw_p0[anti_tw_idx] == tw_p0[tw_idx]) and np.all(anti_tw_vels[anti_tw_idx] == tw_vels[tw_idx]):
                anti_tws[anti_tw_idx][1] = tw_start
                connected_to_existing = True
                break
            if not connected_to_existing:
              assert(min_sum_of_tws != initial_min_sum_of_tws)
              assert(max_sum_of_tws != initial_max_sum_of_tws)
              anti_tws = np.concatenate((anti_tws, [[tws[tw_idx][0], tw_start]]), axis=0)
              anti_tw_p0 = np.concatenate((anti_tw_p0, [tw_p0[tw_idx]]), axis=0)
              anti_tw_vels = np.concatenate((anti_tw_vels, [tw_vels[tw_idx]]), axis=0)
              target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
              anti_tw_to_target_ptr = np.concatenate((anti_tw_to_target_ptr, [target_idx]))

          if tw_end < tws[tw_idx][1]:
            connected_to_existing = False
            for anti_tw_idx in target_to_anti_tw_ptr[target_idx]:
              if anti_tws[anti_tw_idx][0] == tws[tw_idx][1] and np.all(anti_tw_p0[anti_tw_idx] == tw_p0[tw_idx]) and np.all(anti_tw_vels[anti_tw_idx] == tw_vels[tw_idx]):
                anti_tws[anti_tw_idx][0] = tw_end
                connected_to_existing = True
                break
            if not connected_to_existing:
              assert(min_sum_of_tws != initial_min_sum_of_tws)
              assert(max_sum_of_tws != initial_max_sum_of_tws)
              anti_tws = np.concatenate((anti_tws, [[tw_end, tws[tw_idx][1]]]), axis=0)
              anti_tw_p0 = np.concatenate((anti_tw_p0, [tw_p0[tw_idx]]), axis=0)
              anti_tw_vels = np.concatenate((anti_tw_vels, [tw_vels[tw_idx]]), axis=0)
              target_to_anti_tw_ptr[target_idx].append(len(anti_tw_to_target_ptr))
              anti_tw_to_target_ptr = np.concatenate((anti_tw_to_target_ptr, [target_idx]))

          tws[tw_idx][0] = tw_start
          tws[tw_idx][1] = tw_end

      if do_save:
        new_instance_folder = instance_folder.replace('win' + str(initial_min_sum_of_tws) + '_' + str(initial_max_sum_of_tws), 'win' + str(min_sum_of_tws) + '_' + str(max_sum_of_tws))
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

        np.save(save_path + '/tws.npy', tws)
        np.save(save_path + '/min_sum_of_tws.npy', min_sum_of_tws)
        np.save(save_path + '/max_sum_of_tws.npy', max_sum_of_tws)

        np.save(save_path + '/anti_tws.npy', anti_tws)
        np.save(save_path + '/anti_tw_p0.npy', anti_tw_p0)
        np.save(save_path + '/anti_tw_vels.npy', anti_tw_vels)
        np.save(save_path + '/anti_tw_to_target_ptr.npy', anti_tw_to_target_ptr)
        with open(save_path + '/target_to_anti_tw_ptr.pkl', 'wb') as f:
          pickle.dump(target_to_anti_tw_ptr, f)
