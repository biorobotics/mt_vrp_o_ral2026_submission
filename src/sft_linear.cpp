#include "mt_vrp_o/sft_linear.h"

double sft_linear(Ref<Vector2d> next_pos, const Ref<const Vector2d> &pos, double t, double tw_start, double tw_end, double vmax, const Ref<const Vector2d> &target_p0, const Ref<const Vector2d> &target_vel) {
  // Feasibility check
  Vector2d pos_at_end = target_p0 + target_vel*tw_end;
  double travel_time = (pos_at_end - pos).norm()/vmax;
  double time_reach_end = t + travel_time;
  if (time_reach_end > tw_end) {
    // Infeasible
    return std::numeric_limits<double>::infinity();
  }

  // Special case check
  Vector2d pos_at_start = target_p0 + target_vel*tw_start;
  travel_time = (pos_at_start - pos).norm()/vmax;
  double time_reach_start = t + travel_time;
  if (time_reach_start <= tw_start) {
    // Min-time is at the beginning of the segment
    next_pos = pos_at_start;
    return tw_start - t;
  }

  // Quadratic formula from C*
  double Bp = vmax*vmax;
  Vector2d Cip = target_p0 - pos;
  double Cp = Cip.dot(target_vel);
  double Ap = -vmax*vmax;
  double Dp = 0.;
  double Ep = Cip.squaredNorm();

  double A = target_vel.squaredNorm() - vmax*vmax;
  double B = 2*Bp*t + 2*Cp;
  double C = Ap*t*t - Dp*t + Ep;
  double tnext;
  if (A == 0) {
    // Special case where target moves at agent's max speed
    tnext = -C/B;
  } else {
    double discrim = sqrt(B*B - 4*A*C);
    tnext = (-B + discrim)/(2*A);
    if (tnext < t) {
      tnext = (-B - discrim)/(2*A);
    }
  }

  next_pos = target_p0 + target_vel*tnext;
  return tnext - t;
}
