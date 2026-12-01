#pragma once

#include <vector>
#include <Eigen/Dense>

using namespace Eigen;
using namespace std;

typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<double, 1, 1> Vector1d;

// Returns cost and populates primal solution into soln
double mosek_solve_misocp(Ref<VectorXd> soln, 
                          Ref<Vector2d> timing_info,
                          const Ref<const VectorXd>& soln_lb,
                          const Ref<const VectorXd>& soln_ub,
                          const Ref<const VectorXi>& hessian_rows,
                          const Ref<const VectorXi>& hessian_cols,
                          const Ref<const VectorXd>& hessian_vals,
                          const Ref<const VectorXd>& gradient,
                          const Ref<const VectorXi>& linear_constraint_rows,
                          const Ref<const VectorXi>& linear_constraint_cols,
                          const Ref<const VectorXd>& linear_constraint_vals,
                          const Ref<const VectorXd>& linear_constraint_lb,
                          const Ref<const VectorXd>& linear_constraint_ub,
                          const Ref<const VectorXl>& soc_rows,
                          const Ref<const VectorXi>& soc_cols,
                          const Ref<const VectorXd>& soc_vals,
                          const Ref<const VectorXd>& soc_bias,
                          const Ref<const VectorXl>& cone_sizes,
                          bool verbose,
                          const Ref<const VectorXl>& int_idx, double time_limit, Ref<Vector1d> cost_lb);

// Returns cost and populates primal solution into soln
double mosek_solve_socp(Ref<VectorXd> soln, 
                        Ref<Vector2d> timing_info,
                        const Ref<const VectorXd>& soln_lb,
                        const Ref<const VectorXd>& soln_ub,
                        const Ref<const VectorXi>& hessian_rows,
                        const Ref<const VectorXi>& hessian_cols,
                        const Ref<const VectorXd>& hessian_vals,
                        const Ref<const VectorXd>& gradient,
                        const Ref<const VectorXi>& linear_constraint_rows,
                        const Ref<const VectorXi>& linear_constraint_cols,
                        const Ref<const VectorXd>& linear_constraint_vals,
                        const Ref<const VectorXd>& linear_constraint_lb,
                        const Ref<const VectorXd>& linear_constraint_ub,
                        const Ref<const VectorXl>& soc_rows,
                        const Ref<const VectorXi>& soc_cols,
                        const Ref<const VectorXd>& soc_vals,
                        const Ref<const VectorXd>& soc_bias,
                        const Ref<const VectorXl>& cone_sizes,
                        bool verbose, double time_limit);
