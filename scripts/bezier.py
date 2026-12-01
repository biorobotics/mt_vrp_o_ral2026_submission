import numpy as np
import time
from scipy.special import factorial
from scipy.optimize import root_scalar

np.set_printoptions(linewidth=np.inf)
np.set_printoptions(suppress=True)

def nCr(n, r):
  return factorial(n)/(factorial(r)*factorial(n - r))

class BezierEvaluator(object):
  def __init__(self, ctrl_pts):
    self.ctrl_pts = np.copy(ctrl_pts)
    self.num_ctrl_pts = len(ctrl_pts)
    self.bezier_deg = self.num_ctrl_pts - 1
    self.ks = np.arange(self.num_ctrl_pts)
    self.combs = nCr(self.bezier_deg, self.ks)
    self.bezier_deg_minus_ks = self.bezier_deg - self.ks

  def __call__(self, s):
    beta = self.combs*s**self.ks*(1 - s)**self.bezier_deg_minus_ks
    return beta@self.ctrl_pts

class SpaceTimeBezierEvaluator(object):
  # Assumes spatial and time ctrl pts are the same length
  def __init__(self, spatial_ctrl_pts, time_ctrl_pts):
    self.spatial_evaluator = BezierEvaluator(spatial_ctrl_pts)
    self.bezier_deg = self.spatial_evaluator.bezier_deg
    self.spatial_deriv_evaluator = BezierEvaluator(self.bezier_deg*np.diff(spatial_ctrl_pts, axis=0))
    self.time_evaluator = BezierEvaluator(time_ctrl_pts)
    self.time_deriv_evaluator = BezierEvaluator(self.time_evaluator.bezier_deg*np.diff(time_ctrl_pts, axis=0))
    self.domain_start = time_ctrl_pts[0]
    self.domain_end = time_ctrl_pts[-1]
    self.trj_type = 'bezier'

  def __call__(self, t):
    f = lambda s: self.time_evaluator(s) - t
    df = lambda s: self.time_deriv_evaluator(s)
    sol = root_scalar(f=f, bracket=[0., 1.], fprime=df)
    if not sol.converged:
      print('Did not find s value corresponding to t value')
      quit()
    s = sol.root

    # hdot = self.time_deriv_evaluator(s)
    # return np.concatenate((self.spatial_evaluator(s), self.spatial_deriv_evaluator(s)/hdot))
    return self.spatial_evaluator(s)

class SpaceTimeBezierEvaluatorWithAcc(object):
  # Assumes spatial and time ctrl pts are the same length
  def __init__(self, spatial_ctrl_pts, time_ctrl_pts):
    self.spatial_evaluator = BezierEvaluator(spatial_ctrl_pts)
    self.bezier_deg = self.spatial_evaluator.bezier_deg
    vel_ctrl_pts = self.bezier_deg*np.diff(spatial_ctrl_pts, axis=0)
    acc_ctrl_pts = (self.bezier_deg - 1)*np.diff(vel_ctrl_pts, axis=0)
    self.spatial_vel_evaluator = BezierEvaluator(vel_ctrl_pts)
    if len(acc_ctrl_pts) == 0:
      self.spatial_acc_evaluator = None
    else:
      self.spatial_acc_evaluator = BezierEvaluator(acc_ctrl_pts)

    time_deriv_ctrl_pts = self.bezier_deg*np.diff(time_ctrl_pts, axis=0)
    time_deriv2_ctrl_pts = (self.bezier_deg - 1)*np.diff(time_deriv_ctrl_pts, axis=0)

    self.time_evaluator = BezierEvaluator(time_ctrl_pts)
    self.time_deriv_evaluator = BezierEvaluator(time_deriv_ctrl_pts)
    if len(acc_ctrl_pts) == 0:
      self.time_deriv2_evaluator = None
    else:
      self.time_deriv2_evaluator = BezierEvaluator(time_deriv2_ctrl_pts)

  def __call__(self, t):
    f = lambda s: self.time_evaluator(s) - t
    df = lambda s: self.time_deriv_evaluator(s)
    sol = root_scalar(f=f, bracket=[0., 1.], fprime=df)
    if not sol.converged:
      print('Did not find s value corresponding to t value')
      quit()
    s = sol.root

    h = self.time_evaluator(s)
    hdot = self.time_deriv_evaluator(s)
    if self.time_deriv2_evaluator is None:
      hddot = 0.
    else:
      hddot = self.time_deriv2_evaluator(s)
    q = self.spatial_evaluator(s)
    v = self.spatial_vel_evaluator(s)/hdot
    if self.time_deriv2_evaluator is None:
      a = np.zeros_like(v)
    else:
      a = (self.spatial_acc_evaluator(s) - v*hddot)/hdot**2
    return np.concatenate((q, v, a))

def sample_curves(curve_seq, dim_q):
  evaluator_seq = [SpaceTimeBezierEvaluator(curve.reshape(-1, dim_q + 1)[:, :dim_q], curve[dim_q::dim_q + 1]) for curve in curve_seq]
  npoints = 100
  q_seq = []
  v_seq = []
  t_seq = []
  for curve, evaluator in zip(curve_seq, evaluator_seq):
    for t in np.linspace(curve[dim_q], curve[-1], npoints):
      qv = evaluator(t)
      q_seq.append(qv[:dim_q])
      v_seq.append(qv[dim_q:])
      t_seq.append(t)

  return np.array(q_seq), np.array(v_seq), np.array(t_seq)

def sample_curves_acc(curve_seq, dim_q):
  evaluator_seq = [SpaceTimeBezierEvaluatorWithAcc(curve.reshape(-1, dim_q + 1)[:, :dim_q], curve[dim_q::dim_q + 1]) for curve in curve_seq]
  npoints = 100
  q_seq = []
  v_seq = []
  a_seq = []
  t_seq = []
  for curve, evaluator in zip(curve_seq, evaluator_seq):
    for t in np.linspace(curve[dim_q], curve[-1], npoints):
      qva = evaluator(t)
      q_seq.append(qva[:dim_q])
      v_seq.append(qva[dim_q:2*dim_q])
      a_seq.append(qva[2*dim_q:])
      t_seq.append(t)

  return np.array(q_seq), np.array(v_seq), np.array(a_seq), np.array(t_seq)
