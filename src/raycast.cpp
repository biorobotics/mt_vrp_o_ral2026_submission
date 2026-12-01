#include "mt_vrp_o/raycast.h"

// From "A Fast Voxel Traversal Algorithm for Ray Tracing," by John Amanatides and Andrew Woo
double raycast(const Ref<const RowMatrixXb> &occupancy, const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &end_pos, const Ref<const Vector2d> &map_lb, double cell_size_x, double cell_size_y, Ref<Vector2d> intersect_pos) { 
  // The vector we move along
  Vector2d u = end_pos - start_pos;

  int stepX = u(0) > 0 ? 1 : -1;
  int stepY = u(1) > 0 ? 1 : -1;

  // How far can we move along vector u before hitting a cell boundary perpendicular to the x axis?
  double tMaxX;

  // How far we need to move along vector u to travel 1 cell length in the x direction
  double tDeltaX;

  double f = fmod(start_pos(0) - map_lb(0), cell_size_x);
  double a0 = abs(u(0));
  if (a0 == 0) {
    tMaxX = std::numeric_limits<double>::infinity();
    tDeltaX = std::numeric_limits<double>::infinity();
  } else {
    tMaxX = (u(0) > 0 ? (cell_size_x - f) : f)/a0;
    tDeltaX = cell_size_x/a0;
  }

  // How far can we move along vector u before hitting a cell boundary perpendicular to the y axis?
  double tMaxY;

  // How far we need to move along vector u to travel 1 cell length in the y direction
  double tDeltaY;

  f = fmod(start_pos(1) - map_lb(1), cell_size_y);
  double a1 = abs(u(1));
  if (a1 == 0) {
    tMaxY = std::numeric_limits<double>::infinity();
    tDeltaY = std::numeric_limits<double>::infinity();
  } else {
    tMaxY = (u(1) > 0 ? (cell_size_y - f) : f)/a1;
    tDeltaY = cell_size_y/a1;
  }

  int X = (start_pos(0) - map_lb(0))/cell_size_x;
  int Y = (start_pos(1) - map_lb(1))/cell_size_y;

  if (X < 0 || Y < 0 || X >= occupancy.rows() || Y >= occupancy.cols() || occupancy(X, Y)) {
    return 0.;
  }

  while (true) {
    if (tMaxX < tMaxY) {
      // The next cell boundary we hit is perpendicular to the x axis

      if (tMaxX >= 1) {
        // The next cell boundary is past the end of u
        intersect_pos = end_pos;
        return 1.;
      }

      X += stepX;
      if (X >= occupancy.rows() || X < 0 || occupancy(X, Y)) {
        // Reached bound or obstacle
        intersect_pos = start_pos + tMaxX*u;
        return tMaxX;
      }
      tMaxX += tDeltaX;
    } else {
      // The next cell boundary we hit is perpendicular to the y axis

      if (tMaxY >= 1) {
        // The next cell boundary is past the end of u
        intersect_pos = end_pos;
        return 1.;
      }

      Y += stepY;
      if (Y >= occupancy.cols() || Y < 0 || occupancy(X, Y)) {
        // Reached bound or obstacle
        intersect_pos = start_pos + tMaxY*u;
        return tMaxY;
      }
      tMaxY += tDeltaY;
    }
  }
}
