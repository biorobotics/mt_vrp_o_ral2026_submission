import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patches as patches
import matplotlib.animation as animation
import bisect
from matplotlib.colors import to_rgb
import numpy as np
from angle_mod import *
import time
matplotlib.use('TkAgg')

def visualize(time_seqs_per_agent, \
              pos_seqs_per_agent, \
              heading_seqs_per_agent, \
              target_interception_times, \
              tws, \
              tw_p0, \
              tw_vels, \
              target_to_tw_ptr, \
              tw_to_target_ptr, \
              start_positions, \
              start_headings, \
              occupancy, \
              map_lb, \
              map_ub, \
              T, \
              obstacle_rects, anti_tws=[], anti_tw_p0=[], anti_tw_vels=[], anti_tw_to_target_ptr=[], target_to_anti_tw_ptr=[], usable_intervals=dict(), free_space_rects=[], target_rads=None, pos_trj_per_target=None, initial_anti_tw_pos_trj_per_target=None, final_anti_tw_pos_trj_per_target=None, progress_time=True, show_agents=True, show_depots=True, show_targets=True, show_path=True, show_anti_tw=True, segment_start_times=[], segment_to_tw_ptr=[], show_tw=True, show_demands=False, demands=None):
  matplotlib.rcParams.update({'font.size': 45})

  if show_anti_tw:
    anti_tw_alpha = 0.25
  else:
    anti_tw_alpha = 0.0

  obstacle_color = 'chocolate'
  # obstacle_color = (0, 0, 0, 0)
  # usable_intervals = dict()

  translucent_targets_outside_tw = False
  no_fill_targets_outside_tw = False
  draw_free_space_sets = False

  num_targets = len(target_to_tw_ptr)
  num_agents = len(start_positions)

  # Visualization
  scatter_size = 1000

  draw_full_path_at_first = False
  # draw_full_path_at_first = True

  prop_cycle = plt.rcParams['axes.prop_cycle']
  target_colors = prop_cycle.by_key()['color']
  # target_colors[0] = 'fuchsia'
  # target_colors = target_colors[-5:-1] + ['#D75656', '#8E977D'] + target_colors[1:-5] + ['xkcd:pale purple', 'xkcd:blue green']
  target_colors = target_colors[-5:-1] + [target_colors[2], '#ACBFA4', target_colors[1], '#D75656'] + target_colors[3:-5] + ['xkcd:pale purple', 'xkcd:blue green']
  '''
  target_colors = ['royalblue']
  '''
  # target_colors = target_colors[3:] + target_colors[:3]
  # target_colors = target_colors[:3] + target_colors[4:]

  num_target_colors = len(target_colors)

  # agent_color = 'black'
  agent_color = 'blue'
  # agent_color = (0, 0, 0, 0)
  # target_interception_times[:] = np.inf
  depot_color = 'red'
  if not show_depots:
    depot_color = (0, 0, 0, 0)

  fig = plt.figure(figsize=(20, 15))

  ax = plt.gca()
  # ax.set_xlabel('x', labelpad=50)
  # ax.set_ylabel('y', labelpad=50, rotation=0)
  ax.xaxis.set_tick_params(pad=50)
  ax.yaxis.set_tick_params(pad=50)
  plt.xlim(map_lb[0], map_ub[0])
  # plt.xlim(map_lb[0] - 5, map_ub[0] + 5)
  # plt.xlim(map_lb[0] - 17, map_ub[0] + 17)
  plt.xticks([map_lb[0], 0, map_ub[0]])
  plt.ylim(map_lb[1], map_ub[1])
  # plt.ylim(map_lb[1] - 5, map_ub[1] + 5)
  # plt.ylim(map_lb[1] - 24, map_ub[1] + 10)
  plt.yticks([map_lb[1], 0, map_ub[1]])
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

  free_space_rect_handles = []
  if draw_free_space_sets:
    for rect_idx in range(len(free_space_rects)):
      rect = free_space_rects[rect_idx]
      xy = (rect[0][0], rect[0][1])
      width = rect[1][0] - xy[0]
      height = rect[1][1] - xy[1]
      free_space_rect_handles.append(ax.add_patch(patches.Rectangle(xy, width, height, linewidth=2, facecolor=(0, 0, 0, 0), edgecolor='fuchsia')))

  '''
  assert(len(occupancy.shape) == 2)
  occupancy = np.tile(255 - np.rot90(occupancy.astype(int)).reshape(*occupancy.shape, 1), (1, 1, 3))
  obstacle_rgb = to_rgb(obstacle_color)
  for i in range(3):
    occupancy[occupancy[:, :, i] == 0, i] = obstacle_rgb[i]*255
  plt.imshow(occupancy, extent=(map_lb[0], map_ub[0], map_lb[1], map_ub[1]))
  '''

  obstacle_rect_handles = []
  for rect_idx in range(len(obstacle_rects)):
    rect = obstacle_rects[rect_idx]
    xy = (rect[0][0], rect[0][1])
    width = rect[1][0] - xy[0]
    height = rect[1][1] - xy[1]
    obstacle_rect_handles.append(ax.add_patch(patches.Rectangle(xy, width, height, facecolor=obstacle_color)))

  # agent_scatter_handles = [ax.scatter([start_position[0]], [start_position[1]], s=scatter_size*0.6, edgecolors=agent_color if show_agents else (0, 0, 0, 0), facecolor=(0, 0, 0, 0), linewidths=8, label='Agent') for start_position in start_positions]
  # agent_scatter_handles = [ax.scatter([start_position[0]], [start_position[1]], s=scatter_size*0.8, edgecolors=agent_color if show_agents else (0, 0, 0, 0), facecolor=(0, 0, 0, 0), linewidths=4, label='Agent') for start_position in start_positions]
  agent_scatter_handles = [ax.scatter([start_position[0]], [start_position[1]], s=scatter_size, edgecolors=agent_color if show_agents else (0, 0, 0, 0), facecolor=(0, 0, 0, 0), linewidths=8, label='Agent') for start_position in start_positions]
  show_numbers = False
  if show_numbers:
    agent_number_handles = [ax.scatter([start_position[0]], [start_position[1]], s=scatter_size/2*0.6, edgecolors='black', facecolor='black', linewidths=1, label='Agent', marker='$' + str(agent_idx) + '$') for agent_idx, start_position in enumerate(start_positions)]
  else:
    agent_number_handles = []
  # depot_scatter_handles = [ax.scatter([start_position[0]], [start_position[1]], s=scatter_size/2, color=depot_color, linewidths=8, label='Depot') for start_position in start_positions]
  depot_scatter_handles = [ax.scatter([start_position[0]], [start_position[1]], s=scatter_size/4, color=depot_color, linewidths=8, label='Depot') for start_position in start_positions]
  heading_arrow_length = np.linalg.norm(map_ub - map_lb)/20
  heading_arrow_headwidth = heading_arrow_length/5
  agent_arrow_handles = [ax.arrow(start_position[0], start_position[1], heading_arrow_length*np.cos(start_heading), heading_arrow_length*np.sin(start_heading), color=agent_color, linewidth=8, head_width=heading_arrow_headwidth) for start_position, start_heading in zip(start_positions, start_headings)]
  for agent_arrow_handle in agent_arrow_handles: 
    agent_arrow_handle.set_zorder(max([_.zorder for _ in ax.get_children()]) + 1)
  if draw_full_path_at_first:
    # agent_path_handles = [ax.plot(pos_seq[:, 0], pos_seq[:, 1], color=agent_color if show_path else (0, 0, 0, 0), label='Trajectory\nof agent', linewidth=8)[0] for pos_seq in pos_seqs_per_agent]
    agent_path_handles = [ax.plot(pos_seq[:, 0], pos_seq[:, 1], color=agent_color if show_path else (0, 0, 0, 0), label='Trajectory\nof agent', linewidth=8)[0] for pos_seq in pos_seqs_per_agent]
  else:
    agent_path_handles = [ax.plot([], [], color=agent_color if show_path else (0, 0, 0, 0), label='Trajectory\nof agent', linewidth=8)[0] for agent_idx in range(num_agents)]
    # agent_path_handles = [ax.plot([], [], color=agent_color if show_path else (0, 0, 0, 0), label='Trajectory\nof agent', linewidth=8, linestyle='dashed')[0] for agent_idx in range(num_agents)]
    # agent_path_handles = [ax.plot([], [], color=agent_color if show_path else (0, 0, 0, 0), label='Trajectory\nof agent', linewidth=4)[0] for agent_idx in range(num_agents)]
    # agent_path_handles = [ax.plot([], [], color=agent_color if show_path else (0, 0, 0, 0), label='Trajectory\nof agent', linewidth=4, linestyle='dashed')[0] for agent_idx in range(num_agents)]
    # agent_path_handle = ax.plot([], [], color=agent_color, label='Trajectory\nof agent', linewidth=8)[0]
  for depot_scatter_handle, agent_scatter_handle in zip(depot_scatter_handles, agent_scatter_handles):
    depot_scatter_handle.set_zorder(max([_.zorder for _ in ax.get_children()]) + 1)
    agent_scatter_handle.set_zorder(max([_.zorder for _ in ax.get_children()]) + 1)
  target_scatter_handles = []
  target_line_handles = []
  target_circle_handles = []
  for tw_idx, tw in enumerate(tws):
    target_idx = tw_to_target_ptr[tw_idx]
    if pos_trj_per_target is None:
      p0 = tw_p0[tw_idx] + tw_vels[tw_idx]*tw[0]
      pf = tw_p0[tw_idx] + tw_vels[tw_idx]*tw[1]
      if show_tw:
        target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=target_colors[target_idx%num_target_colors], linewidth=8, solid_capstyle='butt')[0])
        # target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=(0, 0, 0, 0), linewidth=8, solid_capstyle='butt')[0])
        # target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color='red', linewidth=8, solid_capstyle='butt')[0])
        # target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (0.25,), linewidth=2, solid_capstyle='butt', linestyle='dashed')[0])
      else:
        target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (0.25,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
    else:
      positions = []
      tw = tws[tw_idx]
      for t in np.linspace(tws[tw_idx][0], tws[tw_idx][1], 500):
        positions.append(pos_trj_per_target[target_idx](t))

      positions = np.array(positions)
      target_line_handles.append(ax.plot(positions[:, 0], positions[:, 1], color=target_colors[target_idx%num_target_colors], linewidth=8, solid_capstyle='butt')[0])
      # target_line_handles.append(ax.plot(positions[:, 0], positions[:, 1], color=to_rgb('black') + (0.25,), linewidth=2, linestyle='dashed', solid_capstyle='butt')[0])

  for target_idx in range(num_targets):
    target_scatter_handles.append(ax.scatter([], [], s=scatter_size, facecolors=target_colors[target_idx%num_target_colors] if show_targets else (0, 0, 0, 0), linewidths=8, marker='*'))
    target_scatter_handles[-1].set_zorder(max([_.zorder for _ in ax.get_children()]) + 1)

    if target_rads is not None and show_targets:
      circle = plt.Circle((0, 0), target_rads[target_idx], color=to_rgb(target_colors[target_idx%num_target_colors]) + (0.25,))
      target_circle_handles.append(ax.add_patch(circle))

  '''
  if draw_full_path_at_first:
    for target_idx in range(num_targets):
      if target_rads is not None:
        circle = plt.Circle(pos_trj_per_target[target_idx](target_interception_times[target_idx]), target_rads[target_idx], facecolor=(0, 0, 0, 0), edgecolor=target_colors[target_idx%num_target_colors], linestyle='dashed', linewidth=4)
        target_circle_handles.append(ax.add_patch(circle))
  '''

  thin_black_anti_tw = True
  if len(anti_tws):
    for target_idx in range(num_targets):
      if initial_anti_tw_pos_trj_per_target is None:
        for anti_tw_idx in target_to_anti_tw_ptr[target_idx]:
          p0 = anti_tw_p0[anti_tw_idx] + anti_tw_vels[anti_tw_idx]*anti_tws[anti_tw_idx][0]
          pf = anti_tw_p0[anti_tw_idx] + anti_tw_vels[anti_tw_idx]*anti_tws[anti_tw_idx][1]
          if thin_black_anti_tw:
            target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (anti_tw_alpha,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
          else:
            target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb(target_colors[target_idx%num_target_colors]) + (anti_tw_alpha,), linewidth=5, solid_capstyle='butt', linestyle='dashed')[0])

          # This was specifically for the video
          '''
          if target_idx != 10 and target_idx != 4:
            if anti_tw_idx == target_to_anti_tw_ptr[target_idx][0]:
              disp = p0 - pf
              pf = np.copy(p0)
              while np.all(map_lb <= p0) and np.all(p0 <= map_ub):
                p0 += disp
              if thin_black_anti_tw:
                target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (anti_tw_alpha,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
              else:
                target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb(target_colors[target_idx%num_target_colors]) + (anti_tw_alpha,), linewidth=5, solid_capstyle='butt', linestyle='dashed')[0])
            elif anti_tw_idx == target_to_anti_tw_ptr[target_idx][-1]:
              disp = pf - p0
              p0 = np.copy(pf)
              while np.all(map_lb <= pf) and np.all(pf <= map_ub):
                pf += disp
              if thin_black_anti_tw:
                target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (anti_tw_alpha,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
              else:
                target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb(target_colors[target_idx%num_target_colors]) + (anti_tw_alpha,), linewidth=5, solid_capstyle='butt', linestyle='dashed')[0])
          '''
      else:
        # min_t = max(np.amin(tws[target_to_tw_ptr[target_idx], 0]) - 1, 0.)
        # max_t = np.amax(tws[target_to_tw_ptr[target_idx], 1]) + 1
        min_t = 0.
        max_t = np.amax(anti_tws[:, 1]) + 10
        for anti_tw_idx in target_to_anti_tw_ptr[target_idx]:
          positions = []
          # for t in np.linspace(max(anti_tws[anti_tw_idx][0], min_t), min(anti_tws[anti_tw_idx][1], max_t), 500):
          for t in np.linspace(anti_tws[anti_tw_idx][0], anti_tws[anti_tw_idx][1], 500):
            if np.all(anti_tws[anti_tw_idx][0] <= tws[target_to_tw_ptr[target_idx], 0]):
              p = initial_anti_tw_pos_trj_per_target[target_idx](t)
            elif np.all(anti_tws[anti_tw_idx][1] >= tws[target_to_tw_ptr[target_idx], 1]):
              p = final_anti_tw_pos_trj_per_target[target_idx](t)
            else:
              assert(False)
            positions.append(p)

          positions = np.array(positions)
          if thin_black_anti_tw:
            target_line_handles.append(ax.plot(positions[:, 0], positions[:, 1], color=to_rgb('black') + (anti_tw_alpha,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
          else:
            target_line_handles.append(ax.plot(positions[:, 0], positions[:, 1], color=to_rgb(target_colors[target_idx%num_target_colors]) + (anti_tw_alpha,), linewidth=5, solid_capstyle='butt', linestyle='dashed')[0])
  else:
    if initial_anti_tw_pos_trj_per_target is not None:
      assert(False, 'Did not modify this block of code to account for spline visualization')
    for target_idx in range(num_targets):
      tw_idx = target_to_tw_ptr[target_idx][0]
      p0 = tw_p0[tw_idx]
      pf = tw_p0[tw_idx] + tw_vels[tw_idx]*tws[tw_idx][0]
      if thin_black_anti_tw:
        target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (anti_tw_alpha,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
      else:
        target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb(target_colors[target_idx%num_target_colors]) + (anti_tw_alpha,), linewidth=5, solid_capstyle='butt', linestyle='dashed')[0])
        pass
      for (tw_idx, next_tw_idx) in zip(target_to_tw_ptr[target_idx][:-1], target_to_tw_ptr[target_idx][1:]):
        p0 = tw_p0[tw_idx] + tw_vels[tw_idx]*tws[tw_idx][1]
        pf = tw_p0[next_tw_idx] + tw_vels[next_tw_idx]*tws[next_tw_idx][0]
        if thin_black_anti_tw:
          target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (anti_tw_alpha,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
        else:
          target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb(target_colors[target_idx%num_target_colors]) + (anti_tw_alpha,), linewidth=5, solid_capstyle='butt', linestyle='dashed')[0])
          pass

      # Don't show anti-tw after last tw
      '''
      tw_idx = target_to_tw_ptr[target_idx][-1]
      p0 = tw_p0[tw_idx] + tw_vels[tw_idx]*tws[tw_idx][1]
      pf = tw_p0[tw_idx] + tw_vels[tw_idx]*T
      if thin_black_anti_tw:
        target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb('black') + (anti_tw_alpha,), linewidth=2, solid_capstyle='butt', linestyle='solid')[0])
      else:
        target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color=to_rgb(target_colors[target_idx%num_target_colors]) + (anti_tw_alpha,), linewidth=5, solid_capstyle='butt', linestyle='dashed')[0])
        pass
      '''

  draw_arrows = False
  if draw_arrows:
    for tw_idx, tw in enumerate(tws):
      target_idx = tw_to_target_ptr[tw_idx]
      p0 = tw_p0[tw_idx] + tw_vels[tw_idx]*tw[0]
      pf = tw_p0[tw_idx] + tw_vels[tw_idx]*tw[1]
      # pmid = 0.55*p0 + 0.45*pf
      pmid = pf
      vel = tw_vels[tw_idx]
      # target_line_handles.append(ax.arrow(pmid[0], pmid[1], 1e-5*vel[0], 1e-5*vel[1], color=target_colors[target_idx%num_target_colors], linewidth=8, head_width=3))
      target_line_handles.append(ax.arrow(pmid[0], pmid[1], 1e-5*vel[0], 1e-5*vel[1], color=target_colors[target_idx%num_target_colors], linewidth=8, head_width=1))

  '''
  if draw_full_path_at_first:
    for step, (p0, pf) in enumerate(zip(pos_seq[:-1], pos_seq[1:])):
      disp = pf - p0
      if np.linalg.norm(disp) < 1e-5:
        continue
      # pmid = 0.55*p0 + 0.45*pf
      pmid = 0.35*p0 + 0.65*pf
      target_line_handles.append(ax.arrow(pmid[0], pmid[1], 1e-5*disp[0], 1e-5*disp[1], color=agent_color, linewidth=8, head_width=3))
      break
  '''

  for tw_idx, interval in usable_intervals.items():
    p0 = tw_p0[tw_idx] + tw_vels[tw_idx]*interval[0]
    pf = tw_p0[tw_idx] + tw_vels[tw_idx]*interval[1]
    target_line_handles.append(ax.plot([p0[0], pf[0]], [p0[1], pf[1]], color='aqua', linewidth=8)[0])

  for segment_start_time, tw_idx in zip(segment_start_times, segment_to_tw_ptr):
    if tw_idx == len(tws):
      continue

    start_pos = tw_p0[tw_idx] + tw_vels[tw_idx]*segment_start_time
    perp_dir = np.array([-tw_vels[tw_idx, 1], tw_vels[tw_idx, 0]])
    perp_dir /= np.linalg.norm(perp_dir)
    divider_halflength = 1
    divider_start = start_pos - perp_dir*divider_halflength
    divider_end = start_pos + perp_dir*divider_halflength
    target_line_handles.append(ax.plot([divider_start[0], divider_end[0]], [divider_start[1], divider_end[1]], linewidth=1, color='black')[0])

  # This puts axes centered at (10, 0) for some slides
  show_axes = False
  if show_axes:
    target_line_handles.append(ax.plot([10, 10], [map_lb[1], map_ub[1]], color='black', linewidth=1)[0])
    target_line_handles.append(ax.plot([map_lb[0], map_ub[0]], [0, 0], color='black', linewidth=1)[0])

    target_line_handles[-2].set_zorder(min([_.zorder for _ in ax.get_children()]))
    target_line_handles[-1].set_zorder(min([_.zorder for _ in ax.get_children()]))

  for agent_scatter_handle in agent_scatter_handles:
    agent_scatter_handle.set_zorder(max([_.zorder for _ in ax.get_children()]) + 1)

  for agent_number_handle in agent_number_handles:
    agent_number_handle.set_zorder(max([_.zorder for _ in ax.get_children()]) + 1)

  if show_demands and demands is not None:
    demand_handles = []
    for target_idx in range(num_targets):
      longest_local_tw_idx = np.argmax(tws[target_to_tw_ptr[target_idx], 1] - tws[target_to_tw_ptr[target_idx], 0])
      tw_idx = target_to_tw_ptr[target_idx][longest_local_tw_idx]
      start_point = tw_p0[tw_idx] + tw_vels[tw_idx]*tws[tw_idx, 0]
      end_point = tw_p0[tw_idx] + tw_vels[tw_idx]*tws[tw_idx, 1]
      alpha = 0.5
      if target_idx in [1, 10]:
        alpha = 0.25
      mid_point = alpha*start_point + (1 - alpha)*end_point
      demand_handles.append(ax.scatter([mid_point[0]], [mid_point[1]], s=scatter_size/2*1.75, edgecolors='black', facecolor='white', linewidths=1, marker='o'))
      demand_handles.append(ax.scatter([mid_point[0]], [mid_point[1]], s=scatter_size/2*1, edgecolors='black', facecolor='black', linewidths=1, marker='$' + str(int(demands[target_idx])) + '$'))
    for handle in demand_handles:
      handle.set_zorder(max([_.zorder for _ in ax.get_children()]) + 1)

  ax.set_aspect('equal')

  plt.draw()

  x_seq_during_animation_per_agent = [[] for agent_idx in range(num_agents)]
  y_seq_during_animation_per_agent = [[] for agent_idx in range(num_agents)]

  # scale_fact = 4
  # scale_fact = 8
  scale_fact = 1
  num_initial_frames = 40
  num_frames = int(num_initial_frames + scale_fact*(T + 1))
  max_interception_time = np.amax(target_interception_times)
  def update_animation(frame_idx):
    frame_idx = frame_idx - num_initial_frames
    # if True:
    if frame_idx < 0 or not progress_time:
      frame_idx = 0
      # frame_idx = 9

    t = frame_idx/scale_fact

    # if t > max_interception_time:
    #   t = max_interception_time + 1e-5

    for agent_idx, (time_seq, pos_seq, x_seq_during_animation, y_seq_during_animation, agent_scatter_handle, agent_path_handle) in enumerate(zip(time_seqs_per_agent, pos_seqs_per_agent, x_seq_during_animation_per_agent, y_seq_during_animation_per_agent, agent_scatter_handles, agent_path_handles)):
      if len(heading_seqs_per_agent):
        heading_seq = heading_seqs_per_agent[agent_idx]
      else:
        heading_seq = []
      if len(time_seq) == 0:
        pos = start_positions[agent_idx]
      else:
        seq_idx = bisect.bisect_right(time_seq, t) - 1
        if seq_idx == len(time_seq) - 1:
          pos = pos_seq[seq_idx]
          if len(heading_seq):
            heading = heading_seq[seq_idx]
        elif seq_idx == -1:
          pos = pos_seq[0]
          if len(heading_seq):
            heading = heading_seq[0]
        else:
          t0 = time_seq[seq_idx]
          tf = time_seq[seq_idx + 1]
          alpha = (t - t0)/(tf - t0)
          pos = alpha*pos_seq[seq_idx + 1] + (1 - alpha)*pos_seq[seq_idx]
          if len(heading_seq):
            heading = heading_seq[seq_idx] + alpha*angdiff(heading_seq[seq_idx], heading_seq[seq_idx + 1])

      x_seq_during_animation.append(pos[0])
      y_seq_during_animation.append(pos[1])

      agent_scatter_handle.set_offsets(pos.reshape(1, 2))
      if len(agent_arrow_handles):
        agent_arrow_handles[agent_idx].set_data(x=pos[0], y=pos[1], dx=heading_arrow_length*np.cos(heading), dy=heading_arrow_length*np.sin(heading))
      # agent_scatter_handle.set_offsets((500, 500))
      if not draw_full_path_at_first:
        agent_path_handle.set_data(x_seq_during_animation, y_seq_during_animation)

    for target_idx in range(num_targets):
      in_tw = False
      if len(anti_tws):
        min_anti_tw_idx = np.argmin(anti_tws[target_to_anti_tw_ptr[target_idx], 0])
        max_anti_tw_idx = np.argmax(anti_tws[target_to_anti_tw_ptr[target_idx], 1])
        if t < anti_tws[target_to_anti_tw_ptr[target_idx]][min_anti_tw_idx][0]:
          anti_tw_idx = target_to_anti_tw_ptr[target_idx][min_anti_tw_idx]
          if pos_trj_per_target is None:
            p0 = anti_tw_p0[anti_tw_idx] + anti_tw_vels[anti_tw_idx]*anti_tws[target_to_anti_tw_ptr[target_idx][0]][0]
            vel = np.zeros(2)
        elif t > anti_tws[target_to_anti_tw_ptr[target_idx]][max_anti_tw_idx][1]:
          anti_tw_idx = target_to_anti_tw_ptr[target_idx][max_anti_tw_idx]
          if pos_trj_per_target is None:
            p0 = anti_tw_p0[anti_tw_idx] + anti_tw_vels[anti_tw_idx]*anti_tws[target_to_anti_tw_ptr[target_idx][-1]][1]
            vel = np.zeros(2)
        else:
          found_target = False
          for tw_idx in target_to_tw_ptr[target_idx]:
            if tws[tw_idx][0] <= t <= tws[tw_idx][1]:
              if pos_trj_per_target is None:
                p0 = tw_p0[tw_idx]
                vel = tw_vels[tw_idx]
              in_tw = True
              found_target = True
              break
          for anti_tw_idx in target_to_anti_tw_ptr[target_idx]:
            if anti_tws[anti_tw_idx][0] <= t <= anti_tws[anti_tw_idx][1]:
              if pos_trj_per_target is None:
                p0 = anti_tw_p0[anti_tw_idx]
                vel = anti_tw_vels[anti_tw_idx]
              in_tw = False
              found_target = True
              break
          assert(found_target)
      else:
        if t < tws[target_to_tw_ptr[target_idx][0]][0]:
          tw_idx = target_to_tw_ptr[target_idx][0]
          if pos_trj_per_target is None:
            p0 = tw_p0[tw_idx]
            vel = tw_vels[tw_idx]
        elif t > tws[target_to_tw_ptr[target_idx][-1]][1]:
          tw_idx = target_to_tw_ptr[target_idx][-1]
          if pos_trj_per_target is None:
            p0 = tw_p0[tw_idx]
            vel = tw_vels[tw_idx]
        elif len(target_to_tw_ptr[target_idx]) == 1:
          tw_idx = target_to_tw_ptr[target_idx][0]
          if pos_trj_per_target is None:
            p0 = tw_p0[tw_idx]
            vel = tw_vels[tw_idx]
          in_tw = tws[target_to_tw_ptr[target_idx][0]][0] <= t <= tws[target_to_tw_ptr[target_idx][0]][1]
        else:
          for tw_idx1, tw_idx2 in zip(target_to_tw_ptr[target_idx][:-1], target_to_tw_ptr[target_idx][1:]):
            if tws[tw_idx1][0] <= t <= tws[tw_idx1][1]:
              tw_idx = tw_idx1
              if pos_trj_per_target is None:
                p0 = tw_p0[tw_idx]
                vel = tw_vels[tw_idx]
              in_tw = True
              break
            if tws[tw_idx2][0] <= t <= tws[tw_idx2][1]:
              tw_idx = tw_idx2
              if pos_trj_per_target is None:
                p0 = tw_p0[tw_idx]
                vel = tw_vels[tw_idx]
              in_tw = True
              break
            if tws[tw_idx1][1] <= t <= tws[tw_idx2][0]:
              tw2_start_pos = tw_p0[tw_idx2] + tw_vels[tw_idx2]*tws[tw_idx2][0]
              tw1_end_pos = tw_p0[tw_idx1] + tw_vels[tw_idx1]*tws[tw_idx1][1]
              disp = tw2_start_pos - tw1_end_pos
              if pos_trj_per_target is None:
                vel = disp/(tws[tw_idx2][0] - tws[tw_idx1][1])
                p0 = tw1_end_pos - vel*tws[tw_idx1][1]
              break

      if pos_trj_per_target is None:
        p = p0 + vel*t
      else:
        if t < np.amin(tws[target_to_tw_ptr[target_idx], 0]) and initial_anti_tw_pos_trj_per_target is not None:
          p = initial_anti_tw_pos_trj_per_target[target_idx](t)
        elif t > np.amax(tws[target_to_tw_ptr[target_idx], 1]) and final_anti_tw_pos_trj_per_target is not None:
          p = final_anti_tw_pos_trj_per_target[target_idx](t)
        else:
          p = pos_trj_per_target[target_idx](t)

      target_scatter_handles[target_idx].set_offsets(p)
      if target_rads is not None and show_targets:
        target_circle_handles[target_idx].set(center=p)
      if translucent_targets_outside_tw and not in_tw and show_targets:
        target_scatter_handles[target_idx].set_color(to_rgb(target_colors[target_idx%num_target_colors]) + (0.25,))
      elif no_fill_targets_outside_tw and not in_tw and show_targets:
        target_scatter_handles[target_idx].set_facecolor((0, 0, 0, 0))
        target_scatter_handles[target_idx].set_edgecolor(target_colors[target_idx%num_target_colors])
        target_scatter_handles[target_idx].set_linewidths(1)
      elif show_targets:
        target_scatter_handles[target_idx].set_color(to_rgb(target_colors[target_idx%num_target_colors]))
        if no_fill_targets_outside_tw:
          target_scatter_handles[target_idx].set_linewidths(8)
      if t > target_interception_times[target_idx]:
        if no_fill_targets_outside_tw and not in_tw:
          target_scatter_handles[target_idx].set_facecolor((0, 0, 0, 0))
          target_scatter_handles[target_idx].set_edgecolor(to_rgb(target_colors[target_idx%num_target_colors]) + (0.25,))
        else:
          target_scatter_handles[target_idx].set_color(to_rgb(target_colors[target_idx%num_target_colors]) + (0.25,))
        for tw_idx in target_to_tw_ptr[target_idx]:
          target_line_handles[tw_idx].set_color(to_rgb(target_colors[target_idx%num_target_colors]) + (0.25,))

        if target_rads is not None and show_targets:
          target_circle_handles[target_idx].set(color=(0, 0, 0, 0))

    return *obstacle_rect_handles, *agent_scatter_handles, *agent_arrow_handles, *depot_scatter_handles, *target_scatter_handles, *target_line_handles, *agent_path_handles, *free_space_rect_handles, *agent_number_handles, *target_circle_handles, *demand_handles

  anim = animation.FuncAnimation(fig, update_animation, frames=num_frames, interval=25, blit=True, repeat=False)
  if progress_time:
    # anim = animation.FuncAnimation(fig, update_animation, frames=num_frames, interval=25, blit=True, repeat=False)
    '''
    writervideo = animation.FFMpegWriter(fps=60)
    print('saving animation')
    bt = time.perf_counter()
    anim.save('mt_vrp_o_video.mp4', writer=writervideo)
    at = time.perf_counter()
    print('Saving animation took %f s' %(at - bt))
    '''
  plt.show()
  plt.close()
