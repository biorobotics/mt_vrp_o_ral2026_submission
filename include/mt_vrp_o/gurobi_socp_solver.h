#pragma once

#include <Eigen/Dense>
#include <string>
#include "gurobi_c.h"

using namespace Eigen;

typedef Ref<Matrix<long, Dynamic, 1>> VectorXlRef;
typedef Ref<Matrix<double, Dynamic, 1>> VectorXdRef;
typedef const Ref<const Matrix<long, Dynamic, 1>> VectorXlRef_const;
typedef const Ref<const Matrix<double, Dynamic, 1>> VectorXdRef_const;

class GurobiSOCPSolver {
  public:
    GurobiSOCPSolver(bool verbose);
    ~GurobiSOCPSolver();

    // Delete copy constructor
    GurobiSOCPSolver(const GurobiSOCPSolver&) = delete;
    
    // Delete assignment operator
    GurobiSOCPSolver& operator=(const GurobiSOCPSolver&) = delete;
    
    VectorXd solve_socp(VectorXdRef soln, Ref<VectorXd> soln_lb, Ref<VectorXd> soln_ub, VectorXlRef_const A_csr_indptr, VectorXlRef_const A_csr_indices, VectorXdRef_const A_csr_data, VectorXdRef_const b, VectorXlRef_const Prows, VectorXlRef_const Pcols, VectorXdRef_const Pvals, Ref<VectorXd> gradient, int num_zero_cone, int num_linear_cone, const std::vector<int> &soc_steps, int l_dim, int l_idx, int dim_q, int vars_per_step, int steps, int num_decision_vars, double time_limit);

    VectorXd solve_socp(VectorXdRef soln, Ref<VectorXd> soln_lb, Ref<VectorXd> soln_ub, VectorXlRef_const A_csr_indptr, VectorXlRef_const A_csr_indices, VectorXdRef_const A_csr_data, VectorXdRef_const b, VectorXlRef_const Prows, VectorXlRef_const Pcols, VectorXdRef_const Pvals, Ref<VectorXd> gradient, int num_zero_cone, int num_linear_cone, const std::vector<int> &soc_steps, int l_dim, int l_idx, int dim_q, int vars_per_step, int steps, int num_decision_vars, double time_limit, bool verbose);

    double get_start_env_time();

  private:
    GRBenv   *env;
    double start_env_time;
};
