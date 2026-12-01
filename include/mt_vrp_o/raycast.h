#pragma once
#include <Eigen/Dense>

using namespace Eigen;

typedef Matrix<bool, Dynamic, Dynamic, RowMajor> RowMatrixXb;

double raycast(const Ref<const RowMatrixXb> &occupancy, const Ref<const Vector2d> &start_pos, const Ref<const Vector2d> &end_pos, const Ref<const Vector2d> &map_lb, double cell_size_x, double cell_size_y, Ref<Vector2d> intersect_pos);
