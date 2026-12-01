import numpy as np
import os
import pickle
import shutil

repo_path = '../'

experiment_paths = [repo_path + '/data/11_06_2026/ignore_motion_heuristic_mt_vrp_o_20261106-160540/']


costs = []
for experiment_path in experiment_paths:
  for trial_folder in sorted(os.listdir(experiment_path)):
    load_path = experiment_path + '/' + trial_folder + '/'
    if not os.path.isdir(load_path):
      continue

    instance_path = np.load(load_path + '/instance_path.npy').item()

    if not os.path.isfile(load_path + '/log_dict.pkl'):
      print('Not done', instance_path, load_path)
      continue

    with open(load_path + '/log_dict.pkl', 'rb') as f:
      log_dict = pickle.load(f)

    costs.append(log_dict['cost'])

print('min/median/max cost')
print(np.amin(costs), np.median(costs), np.amax(costs))
