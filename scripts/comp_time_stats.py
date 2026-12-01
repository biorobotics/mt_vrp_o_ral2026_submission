import numpy as np
import os
import pickle
import rospkg
import shutil

repo_path = '../'

experiment_paths = [repo_path + '/data/11_13_2026/branch_and_price_mt_vrp_o_20261113-092542/']


comp_times = []
for experiment_path in experiment_paths:
  for trial_folder in sorted(os.listdir(experiment_path)):
    load_path = experiment_path + '/' + trial_folder + '/'
    if not os.path.isdir(load_path):
      continue

    instance_path = np.load(load_path + '/instance_path.npy').item()

    if not os.path.isfile(load_path + '/log_dict.pkl'):
      print('Not done', instance_path, load_path)
      continue

    with open(instance_path + '/target_to_tw_ptr.pkl', 'rb') as f:
      target_to_tw_ptr = pickle.load(f)

    with open(load_path + '/log_dict.pkl', 'rb') as f:
      log_dict = pickle.load(f)

    comp_times.append(min(log_dict['planning_time'], log_dict['time_limit']))

print('min/median/max comp time (s)')
print(np.amin(comp_times), np.median(comp_times), np.amax(comp_times))
