import numpy as np
import time

import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patches as patches
import matplotlib.animation as animation
import bisect

from png_to_boxes import im_to_rects, rects_to_polytopes, get_shared_rect_boundaries, get_connected_rect_component, merge_rects_into_polygons

from geometry_utils import *
import psutil

import sys

# For visibility, mtvg_problem, and polyanya_wrapper
sys.path.append('../build/')

import pickle

from os.path import expanduser

from scipy.spatial import ConvexHull

from matplotlib.colors import to_rgb

import os

from multiprocessing import Process, Queue, Pool

from visibility_bindings import VisibilityWrapper
import shapely

import networkx as nx
from scipy.sparse import coo_matrix

from mtvg_bindings import MTVG, VectorOfDoubleArrays, VectorOfLongArrays
import heapq

np.set_printoptions(linewidth=np.inf)

matplotlib.rcParams.update({'font.size': 45})

repo_path = '../'

use_multiprocessing = True

class VertexForWindow(object):
  def __init__(self, vertex_idx, time_windows):
    self.vertex_idx = vertex_idx
    self.time_windows = time_windows

def vgraph_proc_fn(arg): 
  row_poly_shapely, row_poly, row, vertex_locs, depot_vertex_idx = arg
  vgraph_rows = []
  vgraph_cols = []
  vgraph_data = [] # Edge costs
  coords = np.concatenate((row_poly[0:1, :2], row_poly[:, 2:]), axis=0)
  added_depot_or_tw_endpoints = set()
  for col in range(row + 1, len(vertex_locs)):
    # Prevent squeezing
    if np.all(vertex_locs[row] == vertex_locs[col]):
      continue

    if not np.any(np.logical_and(coords[:, 0] == vertex_locs[col, 0], coords[:, 1] == vertex_locs[col, 1])):
      continue

    vgraph_rows.append(row)
    vgraph_cols.append(col)
    vgraph_data.append(np.linalg.norm(vertex_locs[row] - vertex_locs[col]))

    vgraph_rows.append(col)
    vgraph_cols.append(row)
    vgraph_data.append(vgraph_data[-1])

    if col >= depot_vertex_idx:
      added_depot_or_tw_endpoints.add(col)

  # Depot and tw endpoints won't be a vertex of the visibility polygon, in general
  for col in range(max(depot_vertex_idx, row + 1), len(vertex_locs)):
    if col in added_depot_or_tw_endpoints:
      continue
    col_pt = shapely.geometry.Point(*vertex_locs[col])
    if not row_poly_shapely.contains(col_pt):
      continue

    vgraph_rows.append(row)
    vgraph_cols.append(col)
    vgraph_data.append(np.linalg.norm(vertex_locs[row] - vertex_locs[col]))

    vgraph_rows.append(col)
    vgraph_cols.append(row)
    vgraph_data.append(vgraph_data[-1])

  return vgraph_rows, vgraph_cols, vgraph_data

def target_visibility_proc_fn(arg):
  vertex_locs, vpolys, vpolys_shapely, tw_p0, tws, tw_vels, tw_idx = arg
  t0, t1 = tws[tw_idx]
  p0 = tw_p0[tw_idx] + tw_vels[tw_idx]*t0
  p1 = tw_p0[tw_idx] + tw_vels[tw_idx]*t1

  vgraph_vertices_per_tw = []
  for vertex_idx, (loc, poly, poly_shapely) in enumerate(zip(vertex_locs, \
                                                             vpolys, \
                                                             vpolys_shapely)):
    # Find polygon crossings
    ts = []
    pt = shapely.geometry.Point(*p0)
    if poly_shapely.contains(pt):
      ts.append(tws[tw_idx, 0])
    pt = shapely.geometry.Point(*p1)
    if poly_shapely.contains(pt):
      ts.append(tws[tw_idx, 1])
    for edge in poly:
      intersect, percent = lineSegmentsIntersectPercent(*p0, *p1, *edge, True)
      if intersect:
        ts.append(t0 + percent*(t1 - t0))

    ts = np.sort(ts)
    if len(ts) == 0:
      continue
    vgraph_vertices_per_tw.append(VertexForWindow(vertex_idx, [(start, end) for start, end in zip(ts[:-1][::2], ts[1:][::2])]))
    
  return vgraph_vertices_per_tw

def construct_mtvg(depot_pos, tws, tw_p0, tw_vels, tw_to_target_ptr, target_to_tw_ptr, vmax_agent, obstacles_info, time_limit, num_proc, return_standard_vgraph_and_nondepot_vgraph=False, compute_lfdt_mat=True):
  overall_timer_start = time.perf_counter()

  occupancy, map_lb, map_ub = obstacles_info

  num_tw = len(tws)

  # Compute visibility polygons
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

  visibility_wrapper = VisibilityWrapper(boundary_vertices, obstacle_vertices, obstacle_start_indices)
  vertex_locs = []
  vpolys = []
  vpolys_shapely = []
  for obstacle_vertex_idx in range(len(obstacle_vertices)):
    # Compute a single visibility polygon
    if obstacle_vertex_idx in obstacle_start_indices:
      continue
    if obstacle_vertices[obstacle_vertex_idx][0] <= map_lb[0] or obstacle_vertices[obstacle_vertex_idx][0] >= map_ub[0] or obstacle_vertices[obstacle_vertex_idx][1] <= map_lb[1] or obstacle_vertices[obstacle_vertex_idx][1] >= map_ub[1]:
      continue
    if is_concave[obstacle_vertex_idx]:
      continue
    vpoly = visibility_wrapper.visibility_polygon(obstacle_vertex_idx)
    vertex_locs.append(obstacle_vertices[obstacle_vertex_idx])
    vpolys.append(vpoly)
    coords = np.concatenate((vpoly[0:1, :2], vpoly[:, 2:]), axis=0)
    vpolys_shapely.append(shapely.geometry.Polygon(coords))
  # Depot
  vpoly = visibility_wrapper.visibility_polygon_interior(depot_pos)
  depot_vertex_idx = len(vertex_locs)
  vertex_locs.append(depot_pos)
  vpolys.append(vpoly)
  coords = np.concatenate((vpoly[0:1, :2], vpoly[:, 2:]), axis=0)
  vpolys_shapely.append(shapely.geometry.Polygon(coords))
  at = time.perf_counter()
  print('Time to compute all vpolys', at - bt)
  vpoly_time = at - bt

  for tw in tws:
    # print(time_window)
    assert(tw[0] <= tw[1])

  num_standard_vgraph_nodes = len(vertex_locs)

  # Compute endpoint visibility polygons for time windows
  bt = time.perf_counter()
  tw_endpoint_vpolys_shapely = []
  tw_endpoint_vpolys = []
  tw_endpoint_vertex_locs_idx = []
  for tw_idx in range(num_tw):
    t0, t1 = tws[tw_idx]
    p0 = tw_p0[tw_idx] + tw_vels[tw_idx]*t0

    # p0_pt = shapely.geometry.Point(*p0)
    # assert(not np.any([poly.contains(p0_pt) for poly in obs_polys]))

    vpoly0 = visibility_wrapper.visibility_polygon_interior(p0)
    coords = np.concatenate((vpoly0[0:1, :2], vpoly0[:, 2:]), axis=0)
    vpoly0_shapely = shapely.geometry.Polygon(coords)

    vertex_locs.append(p0)
    vpolys.append(vpoly0)
    vpolys_shapely.append(vpoly0_shapely)

    p1 = tw_p0[tw_idx] + tw_vels[tw_idx]*t1

    # p1_pt = shapely.geometry.Point(*p1)
    # assert(not np.any([poly.contains(p1_pt) for poly in obs_polys]))

    vpoly1 = visibility_wrapper.visibility_polygon_interior(p1)
    coords = np.concatenate((vpoly1[0:1, :2], vpoly1[:, 2:]), axis=0)
    vpoly1_shapely = shapely.geometry.Polygon(coords)

    vertex_locs.append(p1)
    vpolys.append(vpoly1)
    vpolys_shapely.append(vpoly1_shapely)

    tw_endpoint_vpolys_shapely.append((vpolys_shapely[-2], vpolys_shapely[-1]))
    tw_endpoint_vpolys.append((vpoly0, vpoly1))
    tw_endpoint_vertex_locs_idx.append((len(vertex_locs) - 2, len(vertex_locs) - 1))

  vertex_locs = np.array(vertex_locs)

  at = time.perf_counter()
  tw_endpoint_vpoly_time = at - bt
  print('%f s for tw endpoint vpolys' %(tw_endpoint_vpoly_time))

  # Build visibility graph. Nodes are obstacle vertices, depot, and tw endpoints
  bt = time.perf_counter()
  vgraph_rows = []
  vgraph_cols = []
  vgraph_data = [] # Edge costs
  num_vgraph_nodes = len(vertex_locs)
  if use_multiprocessing:
    with Pool(processes=num_proc) as pool:
      vgraphs_per_proc = pool.map(vgraph_proc_fn, [(vpolys_shapely[row], vpolys[row], row, vertex_locs, depot_vertex_idx) for row in range(len(vertex_locs))])

    vgraph_rows = np.concatenate([vgraph[0] for vgraph in vgraphs_per_proc if len(vgraph[0]) != 0])
    vgraph_cols = np.concatenate([vgraph[1] for vgraph in vgraphs_per_proc if len(vgraph[0]) != 0])
    vgraph_data = np.concatenate([vgraph[2] for vgraph in vgraphs_per_proc if len(vgraph[0]) != 0])
  else:
    print('Non multi-processed version of vgraph construction not implemented')
    quit()

  vgraph_data_coo = vgraph_data # Later vgraph_data gets put into CSR order
  vgraph_scipy = coo_matrix((vgraph_data, (vgraph_rows, vgraph_cols)), (num_vgraph_nodes, num_vgraph_nodes)).tocsr()
  vgraph_indptr = [i for i in vgraph_scipy.indptr]
  vgraph_indices = [i for i in vgraph_scipy.indices]
  vgraph_data = [d for d in vgraph_scipy.data]

  if return_standard_vgraph_and_nondepot_vgraph:
    vgraph_rows = np.array(vgraph_rows)
    vgraph_cols = np.array(vgraph_cols)
    vgraph_data_coo = np.array(vgraph_data_coo)
    keep_idx = np.logical_and(vgraph_rows < num_standard_vgraph_nodes, vgraph_cols < num_standard_vgraph_nodes)
    standard_vgraph_rows = vgraph_rows[keep_idx]
    standard_vgraph_cols = vgraph_cols[keep_idx]
    standard_vgraph_data = vgraph_data_coo[keep_idx]
    standard_vgraph_scipy = coo_matrix((standard_vgraph_data, (standard_vgraph_rows, standard_vgraph_cols)), (num_standard_vgraph_nodes, num_standard_vgraph_nodes)).tocsr()
    standard_vgraph_indptr = [i for i in standard_vgraph_scipy.indptr]
    standard_vgraph_indices = [i for i in standard_vgraph_scipy.indices]
    standard_vgraph_data = [d for d in standard_vgraph_scipy.data]
    '''
    standard_vgraph_indptr = vgraph_indptr
    standard_vgraph_indices = vgraph_indices
    standard_vgraph_data = vgraph_data
    '''

    num_nondepot_vgraph_nodes = num_standard_vgraph_nodes - 1
    nondepot_vertex_locs = vertex_locs[:num_nondepot_vgraph_nodes]
    keep_idx = np.logical_and(vgraph_rows < num_nondepot_vgraph_nodes, vgraph_cols < num_nondepot_vgraph_nodes)
    nondepot_vgraph_rows = vgraph_rows[keep_idx]
    nondepot_vgraph_cols = vgraph_cols[keep_idx]
    nondepot_vgraph_data = vgraph_data_coo[keep_idx]
    nondepot_vgraph_scipy = coo_matrix((nondepot_vgraph_data, (nondepot_vgraph_rows, nondepot_vgraph_cols)), (num_nondepot_vgraph_nodes, num_nondepot_vgraph_nodes)).tocsr()
    nondepot_vgraph_indptr = [i for i in nondepot_vgraph_scipy.indptr]
    nondepot_vgraph_indices = [i for i in nondepot_vgraph_scipy.indices]
    nondepot_vgraph_data = [d for d in nondepot_vgraph_scipy.data]

  at = time.perf_counter()
  vgraph_time = at - bt
  print('Time for vgraph: %f' %(vgraph_time))

  # Find which time windows of trajectories of targets are visible from which vgraph vertices, and in which subtime windows
  bt = time.perf_counter()
  if use_multiprocessing:
    with Pool(processes=num_proc) as pool:
      vgraph_vertices_per_tw = pool.map(target_visibility_proc_fn, [(vertex_locs, vpolys, vpolys_shapely, tw_p0, tws, tw_vels, tw_idx) for tw_idx in range(num_tw)])
  else:
    print('Non-multiprocessed target visibility computation not implemented')
    quit()

  at = time.perf_counter()
  target_visibility_time = at - bt
  print('%f s for target visibility computation' %(target_visibility_time))

  visible_vertices_per_tw = [[] for tw_idx in range(num_tw)]
  visible_intervals_per_tw = [[] for tw_idx in range(num_tw)]
  for tw_idx in range(num_tw):
    t0, t1 = tws[tw_idx]
    for vertex_for_tw in vgraph_vertices_per_tw[tw_idx]:
      vertex_idx = vertex_for_tw.vertex_idx
      intervals = vertex_for_tw.time_windows
      for interval in intervals:
        visible_vertices_per_tw[tw_idx].append(vertex_idx)
        visible_intervals_per_tw[tw_idx].append((interval[0], interval[1]))
    assert(len(visible_vertices_per_tw[tw_idx]) != 0)
    visible_vertices_per_tw[tw_idx] = np.array(visible_vertices_per_tw[tw_idx])
    visible_intervals_per_tw[tw_idx] = np.array(visible_intervals_per_tw[tw_idx])

  vpolys_cpp = VectorOfDoubleArrays()
  for vpoly in vpolys:
    assert(vpoly.flags.f_contiguous)
    vpolys_cpp.append(vpoly)

  visible_vertices_per_tw_cpp = VectorOfLongArrays()
  for visible_vertices in visible_vertices_per_tw:
    visible_vertices_per_tw_cpp.append(visible_vertices)

  visible_intervals_per_tw_cpp = VectorOfDoubleArrays()
  for visible_intervals in visible_intervals_per_tw:
    visible_intervals_per_tw_cpp.append(visible_intervals)

  mtvg = MTVG(psutil.cpu_count(logical=False), \
              vmax_agent, \
              depot_vertex_idx, \
              np.asfortranarray(tws), \
              np.asfortranarray(tw_p0), \
              np.asfortranarray(tw_vels), \
              tw_to_target_ptr, \
              np.array(vgraph_indptr), \
              np.array(vgraph_indices), \
              np.array([d/vmax_agent for d in vgraph_data]), \
              np.asfortranarray(vertex_locs), \
              vpolys_cpp, \
              visible_vertices_per_tw_cpp, \
              visible_intervals_per_tw_cpp, \
              visibility_wrapper, \
              np.array(tw_endpoint_vertex_locs_idx, order='F'), \
              compute_lfdt_mat)

  print('constructed mtvg')

  if return_standard_vgraph_and_nondepot_vgraph:
    standard_vgraph_vertices_per_tw = [[vertex_for_tw for vertex_for_tw in vgraph_vertices_per_tw[tw_idx] if vertex_for_tw.vertex_idx < num_standard_vgraph_nodes] for tw_idx in range(num_tw)]
    # standard_vgraph_vertices_per_tw = vgraph_vertices_per_tw

    standard_vertex_locs = vertex_locs[:num_standard_vgraph_nodes]
    # standard_vertex_locs = vertex_locs
    return mtvg, standard_vgraph_indptr, standard_vgraph_indices, standard_vgraph_data, standard_vertex_locs, depot_vertex_idx, standard_vgraph_vertices_per_tw, nondepot_vgraph_indptr, nondepot_vgraph_indices, nondepot_vgraph_data, nondepot_vertex_locs, visibility_wrapper, vpoly_time, tw_endpoint_vpoly_time, vgraph_time, target_visibility_time
  else:
    return mtvg, vpoly_time, tw_endpoint_vpoly_time, vgraph_time, target_visibility_time
