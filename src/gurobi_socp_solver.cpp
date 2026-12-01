#include "mt_vrp_o/gurobi_socp_solver.h"
#include "stdlib.h"
#include "stdio.h"
#include <chrono>
#include <iostream>

using namespace std::chrono;

void quit(GRBenv *env, GRBmodel* model) {
  printf("ERROR: %s\n", GRBgeterrormsg(env));

  /* Free model */

  GRBfreemodel(model);

  /* Free environment */

  GRBfreeenv(env);

  exit(1);
}

void quit_env(GRBenv *env) {
  printf("ERROR: %s\n", GRBgeterrormsg(env));

  /* Free environment */

  GRBfreeenv(env);

  exit(1);
}

void quit_no_error(GRBenv *env, GRBmodel* model) {
  /* Free model */

  GRBfreemodel(model);

  /* Free environment */

  GRBfreeenv(env);
}

GurobiSOCPSolver::GurobiSOCPSolver(bool verbose) {
  // auto start_time_tmp = std::chrono::high_resolution_clock::now();

  env   = NULL;

  int error = 0;
  error = GRBemptyenv(&env);
  if (error) quit_env(env);

  if (verbose) {
    error = GRBsetintparam(env, "OutputFlag", 1);
  } else {
    error = GRBsetintparam(env, "OutputFlag", 0);
  }
  if (error) quit_env(env);

  error = GRBsetintparam(env, "Presolve", 0);
  if (error) quit_env(env);

  error = GRBstartenv(env);
  if (error) quit_env(env);

  // auto stop_time_tmp = std::chrono::high_resolution_clock::now();
  // start_env_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time_tmp - start_time_tmp).count())/1e9;
  start_env_time = std::numeric_limits<double>::infinity();
}

GurobiSOCPSolver::~GurobiSOCPSolver() {
  GRBfreeenv(env);
}

VectorXd GurobiSOCPSolver::solve_socp(VectorXdRef soln, Ref<VectorXd> soln_lb, Ref<VectorXd> soln_ub, VectorXlRef_const A_csr_indptr, VectorXlRef_const A_csr_indices, VectorXdRef_const A_csr_data, VectorXdRef_const b, VectorXlRef_const Prows, VectorXlRef_const Pcols, VectorXdRef_const Pvals, Ref<VectorXd> gradient, int num_zero_cone, int num_linear_cone, const std::vector<int> &soc_steps, int l_dim, int l_idx, int dim_q, int vars_per_step, int steps, int num_decision_vars, double time_limit) {
  return solve_socp(soln, soln_lb, soln_ub, A_csr_indptr, A_csr_indices, A_csr_data, b, Prows, Pcols, Pvals, gradient, num_zero_cone, num_linear_cone, soc_steps, l_dim, l_idx, dim_q, vars_per_step, steps, num_decision_vars, time_limit, false);
}

VectorXd GurobiSOCPSolver::solve_socp(VectorXdRef soln, Ref<VectorXd> soln_lb, Ref<VectorXd> soln_ub, VectorXlRef_const A_csr_indptr, VectorXlRef_const A_csr_indices, VectorXdRef_const A_csr_data, VectorXdRef_const b, VectorXlRef_const Prows, VectorXlRef_const Pcols, VectorXdRef_const Pvals, Ref<VectorXd> gradient, int num_zero_cone, int num_linear_cone, const std::vector<int> &soc_steps, int l_dim, int l_idx, int dim_q, int vars_per_step, int steps, int num_decision_vars, double time_limit, bool verbose) {
  auto start_time = std::chrono::high_resolution_clock::now();

  GRBmodel *model = NULL;

  int error = 0;
  error = GRBsetdblparam(env, "TimeLimit", time_limit);
  if (error) quit_env(env);

  if (verbose) {
    error = GRBsetintparam(env, "OutputFlag", 1);
  } else {
    error = GRBsetintparam(env, "OutputFlag", 0);
  }
  if (error) quit_env(env);

  // Note that once we create a model, the model has its own copy of the env. So if we want to set params later,
  // we need to use GRBgetenv (see https://www.gurobi.com/documentation/current/refman/c_setdblparam.html)

  // auto start_time_tmp = std::chrono::high_resolution_clock::now();
  error = GRBnewmodel(env, &model, "socp", num_decision_vars, gradient.data(), soln_lb.data(), soln_ub.data(), NULL, NULL);
  if (error) quit(env, model);

  // auto stop_time_tmp = std::chrono::high_resolution_clock::now();
  // double model_init_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time_tmp - start_time_tmp).count())/1e9;
  double var_add_time = 0.;

  /*
  // auto start_time_tmp = std::chrono::high_resolution_clock::now();
  error = GRBnewmodel(env, &model, "socp", 0, NULL, NULL, NULL, NULL, NULL);
  if (error) quit(env, model);

  // auto stop_time_tmp = std::chrono::high_resolution_clock::now();
  // double model_init_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time_tmp - start_time_tmp).count())/1e9;

  // start_time_tmp = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < num_decision_vars; ++i) {
    double lb = std::isinf(soln_lb(i)) ? -GRB_INFINITY : soln_lb(i);
    double ub = std::isinf(soln_ub(i)) ? GRB_INFINITY : soln_ub(i);
    error = GRBaddvar(model, 0, NULL, NULL, gradient(i), lb, ub, GRB_CONTINUOUS, ("x" + std::to_string(i)).c_str());
    if (error) quit(env, model);
  }

  // stop_time_tmp = std::chrono::high_resolution_clock::now();
  // double var_add_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time_tmp - start_time_tmp).count())/1e9;
  */

  if (Prows.size()) {
    std::vector<int> Prows_vec(Prows.size());
    std::vector<int> Pcols_vec(Prows.size());
    std::vector<double> Pvals_vec(Prows.size());
    VectorXi::Map(Prows_vec.data(), Prows.size()) = Prows.cast<int>();
    VectorXi::Map(Pcols_vec.data(), Prows.size()) = Pcols.cast<int>();
    VectorXd::Map(Pvals_vec.data(), Prows.size()) = 0.5*Pvals;
    GRBaddqpterms(model, Prows.size(), Prows_vec.data(), Pcols_vec.data(), Pvals_vec.data());
  }

  // start_time_tmp = std::chrono::high_resolution_clock::now();

  int nnz = A_csr_indptr(A_csr_indptr.size() - 1) + soc_steps.size()*l_dim;
  std::vector<int> ind(nnz);
  std::vector<double> val(nnz);

  // stop_time_tmp = std::chrono::high_resolution_clock::now();
  // double ind_val_alloc_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time_tmp - start_time_tmp).count())/1e9;

  // start_time_tmp = std::chrono::high_resolution_clock::now();

  int nnz_idx = 0;
  for (int row = 0; row < num_zero_cone; ++row) { 
    int constr_start_idx = nnz_idx;
    for (int col_idx = A_csr_indptr(row); col_idx < A_csr_indptr(row + 1); ++col_idx) {
      ind[nnz_idx] = A_csr_indices(col_idx);
      val[nnz_idx] = A_csr_data(col_idx);
      ++nnz_idx;
    }
    int num_constr = A_csr_indptr(row + 1) - A_csr_indptr(row);
    error = GRBaddconstr(model, num_constr, &ind[constr_start_idx], &val[constr_start_idx], GRB_EQUAL, b(row), ("cons" + std::to_string(row)).c_str());
    if (error) quit(env, model);
  }

  for (int row = num_zero_cone; row < num_zero_cone + num_linear_cone; ++row) { 
    int constr_start_idx = nnz_idx;
    for (int col_idx = A_csr_indptr(row); col_idx < A_csr_indptr(row + 1); ++col_idx) {
      ind[nnz_idx] = A_csr_indices(col_idx);
      val[nnz_idx] = A_csr_data(col_idx);
      ++nnz_idx;
    }
    int num_constr = A_csr_indptr(row + 1) - A_csr_indptr(row);
    error = GRBaddconstr(model, num_constr, &ind[constr_start_idx], &val[constr_start_idx], GRB_LESS_EQUAL, b(row), ("cons" + std::to_string(row)).c_str());
    if (error) quit(env, model);
  }

  // stop_time_tmp = std::chrono::high_resolution_clock::now();
  // double add_linear_constraint_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time_tmp - start_time_tmp).count())/1e9;

  // start_time_tmp = std::chrono::high_resolution_clock::now();

  for (int step : soc_steps) {
    int constr_start_idx = nnz_idx;
    for (int i = vars_per_step*step + l_idx; i < vars_per_step*step + l_idx + l_dim - 1; ++i) {
      ind[nnz_idx] = i;
      val[nnz_idx] = 1.;
      ++nnz_idx;
    }

    ind[nnz_idx] = vars_per_step*step + l_idx + l_dim - 1;
    val[nnz_idx] = -1.;
    ++nnz_idx;

    error = GRBaddqconstr(model, 0, NULL, NULL, l_dim, &ind[constr_start_idx], &ind[constr_start_idx], &val[constr_start_idx], GRB_LESS_EQUAL, 0., ("soc" + std::to_string(step)).c_str());
    if (error) quit(env, model);
  }

  // stop_time_tmp = std::chrono::high_resolution_clock::now();
  // double add_soc_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time_tmp - start_time_tmp).count())/1e9;

  auto stop_time = std::chrono::high_resolution_clock::now();
  auto setup_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count())/1e9;
  start_time = std::chrono::high_resolution_clock::now();
  error = GRBoptimize(model);
  if (error) quit(env, model);
  stop_time = std::chrono::high_resolution_clock::now();
  auto solve_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count())/1e9;

  VectorXd ret_vec = std::numeric_limits<double>::infinity()*VectorXd::Ones(8);
  ret_vec(1) = setup_time;
  ret_vec(2) = solve_time;
  /*
  ret_vec(3) = model_init_time;
  ret_vec(4) = var_add_time;
  ret_vec(5) = ind_val_alloc_time;
  ret_vec(6) = add_linear_constraint_time;
  ret_vec(7) = add_soc_time;
  */
  
  /*
  start_time = std::chrono::high_resolution_clock::now();
  GRBwrite(model, "model.mps");
  stop_time = std::chrono::high_resolution_clock::now();
  auto write_time = (double)(std::chrono::duration_cast<std::chrono::nanoseconds>(stop_time - start_time).count())/1e9;
  std::cout << "Write time: " << write_time << std::endl;
  */

  int solcount = 0;
  error = GRBgetintattr(model, GRB_INT_ATTR_SOLCOUNT, &solcount);
  if (error) quit(env, model);
  if (solcount == 0) {
    GRBfreemodel(model);
    return ret_vec;
  }

  error = GRBgetdblattr(model, GRB_DBL_ATTR_OBJVAL, &ret_vec(0));
  if (error) quit(env, model);

  assert(soln.size() == num_decision_vars);
  for (int i = 0; i < num_decision_vars; ++i) {
    error = GRBgetdblattrelement(model, GRB_DBL_ATTR_X, i, &soln(i));
    if (error) quit(env, model);
  }

  GRBfreemodel(model);
  return ret_vec;
}

double GurobiSOCPSolver::get_start_env_time() {
  return start_env_time;
}
