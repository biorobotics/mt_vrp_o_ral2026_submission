import numpy as np
import time

import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patches as patches
import matplotlib.animation as animation
import bisect

from png_to_boxes import im_to_rects, rects_to_polytopes, get_shared_rect_boundaries, get_connected_rect_component, merge_rects_into_polygons

from geometry_utils import *

import sys

# For visibility, mtvg_problem, and polyanya_wrapper
sys.path.append('../build/')

import pickle

from os.path import expanduser

from scipy.spatial import ConvexHull

from matplotlib.colors import to_rgb

import os

from multiprocessing import Process, Queue, Pool

import shapely

np.set_printoptions(linewidth=np.inf)

repo_path = '../'

use_multiprocessing = True

def get_obstacle_vertices(obstacles_info, time_limit):
  overall_timer_start = time.perf_counter()

  occupancy, map_lb, map_ub = obstacles_info

  bt = time.perf_counter()
  num_cells_x = occupancy.shape[0]
  num_cells_y = occupancy.shape[1]
  cell_size_x = (map_ub[0] - map_lb[0])/num_cells_x
  cell_size_y = (map_ub[1] - map_lb[1])/num_cells_y
  obstacle_rects_int = im_to_rects(np.copy(occupancy.reshape(num_cells_x, num_cells_y, 1)))
  obstacle_rects = [((rect[0][0]*cell_size_x + map_lb[0], rect[0][1]*cell_size_y + map_lb[1]), (rect[1][0]*cell_size_x + map_lb[0], rect[1][1]*cell_size_y + map_lb[1])) for rect in obstacle_rects_int] # Account for spatial extent of cells
  # Inflate rects to avoid squeezing
  eps = 1e-7
  obstacle_rects = [((rect[0][0] - eps, rect[0][1] - eps), (rect[1][0] + eps, rect[1][1] + eps)) for rect in obstacle_rects]

  # Obstacles can't intersect boundary or CGAL throws an error
  boundary_vertices = np.array([[map_lb[0] - cell_size_x, map_lb[1] - cell_size_y], \
                                [map_ub[0] + cell_size_x, map_lb[1] - cell_size_y], \
                                [map_ub[0] + cell_size_x, map_ub[1] + cell_size_y], \
                                [map_lb[0] - cell_size_x, map_ub[1] + cell_size_y], \
                                [map_lb[0] - cell_size_x, map_lb[1] - cell_size_y]]).astype(np.float64)
  obs_polys = merge_rects_into_polygons(obstacle_rects)
  obstacle_vertices = []
  obstacle_start_indices = []
  is_concave = []
  start_idx = 0
  for poly in obs_polys:
    obstacle_start_indices.append(start_idx)
    coords = np.array([coord for coord in poly.exterior.coords])
    obstacle_vertices.append(coords)
    start_idx += coords.shape[0]
    coord1 = coords[-2]
    coord2 = coords[-1]
    coord3 = coords[1]
    start_coord_is_concave = np.cross(coord2 - coord1, coord3 - coord2) > 0
    is_concave.append(start_coord_is_concave)
    for coord1, coord2, coord3 in zip(coords[:-2], coords[1:-1], coords[2:]):
      is_concave.append(np.cross(coord2 - coord1, coord3 - coord2) > 0)
    is_concave.append(start_coord_is_concave)
      
  obstacle_start_indices = np.array(obstacle_start_indices, dtype=int)
  if len(obstacle_vertices):
    obstacle_vertices = np.concatenate(obstacle_vertices, axis=0)
  else:
    obstacle_vertices = np.zeros((0, 2))

  vertex_to_obstacle_ptr = []
  for i in range(len(obstacle_start_indices)):
    start_idx = obstacle_start_indices[i]
    if i == len(obstacle_start_indices) - 1:
      end_idx = len(obstacle_vertices)
    else:
      end_idx = obstacle_start_indices[i + 1]

    for j in range(start_idx, end_idx - 1):
      vertex_to_obstacle_ptr.append(i)
    vertex_to_obstacle_ptr.append(i)

  vertex_locs = []
  for obstacle_vertex_idx in range(len(obstacle_vertices)):
    if obstacle_vertex_idx in obstacle_start_indices:
      continue
    if obstacle_vertices[obstacle_vertex_idx][0] <= map_lb[0] or obstacle_vertices[obstacle_vertex_idx][0] >= map_ub[0] or obstacle_vertices[obstacle_vertex_idx][1] <= map_lb[1] or obstacle_vertices[obstacle_vertex_idx][1] >= map_ub[1]:
      continue
    if is_concave[obstacle_vertex_idx]:
      continue
    vertex_locs.append(obstacle_vertices[obstacle_vertex_idx])

  vertex_locs = np.array(vertex_locs)

  return vertex_locs
