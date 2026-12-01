import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
import pickle

repo_path = '../'

matplotlib.rcParams.update({'font.size': 60})

instance_path = repo_path + '/data/04_20_2026/mt_vrp_o_instances_fast_targets/targ18_win50_random_seed0_occprob0.2_vmaxa0.7_2win_3agents_vmint0.7_vmaxt1.0/'
# instance_path = repo_path + '/data/02_27_2026/mt_vrp_o_instances_map_size_30/targ18_win50_random_seed0_occprob0.2_vmaxa4.0_2win_3agents/'

tws = np.load(instance_path + '/tws.npy')
with open(instance_path + '/target_to_tw_ptr.pkl', 'rb') as f:
  target_to_tw_ptr = pickle.load(f)

num_targets = len(target_to_tw_ptr)

prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']

fig = plt.figure(figsize=(15, 15))
ax = plt.gca()

plot_dict = dict()

linewidth = 8

'''
tw_start_per_target = np.array([np.amin(tws[ptr, 0]) for ptr in target_to_tw_ptr])
sort_idx = np.argsort(tw_start_per_target)
for start_idx in range(len(sort_idx)):
  for tw_idx in target_to_tw_ptr[sort_idx[start_idx]]:
    ax.plot(tws[tw_idx], [start_idx, start_idx], linewidth=linewidth, color=colors[start_idx%len(colors)])
'''
for target_idx, ptr in enumerate(target_to_tw_ptr):
  for tw_idx in ptr:
    ax.plot(tws[tw_idx], [target_idx, target_idx], linewidth=linewidth, color=colors[target_idx%len(colors)])

time_window_length = np.sum(np.diff(tws[target_to_tw_ptr[0]], axis=1))
print('time window density = %f' %(time_window_length/np.amax(tws)))

ax.set_xlabel('Time (s)', labelpad=50, x=0.45)
ax.set_ylabel('Target Number', labelpad=75)
ax.xaxis.set_tick_params(pad=50)
ax.yaxis.set_tick_params(pad=25)
print(ax.get_xlim())
print(ax.get_ylim())
# ax.set_xlim(-2.006232262592956, np.amax(tws) + 2)
# ax.set_ylim(-1.4500000000000002, num_targets + 2)
print(np.amax(tws))

plt.subplots_adjust(left=0.35, bottom=0.25, top=0.9, right=0.9)
plt.savefig(repo_path + '/plots/tws.png')
plt.show()
plt.close()
