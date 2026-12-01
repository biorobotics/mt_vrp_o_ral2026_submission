#pragma once
#include <Eigen/Dense>

using namespace Eigen;

double sft_linear(Ref<Vector2d> next_pos, const Ref<const Vector2d> &pos, double t, double tw_start, double tw_end, double vmax, const Ref<const Vector2d> &target_p0, const Ref<const Vector2d> &target_vel);
