#include "mt_vrp_o/fixed_sequence_nlp.h"

FixedSequenceNLPInfo::FixedSequenceNLPInfo(std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner,
                     double t0,
                     const Ref<const Vector2d> &depot_pos,
                     const Ref<const MatrixXd> &tws,
                     const Ref<const MatrixXd> &tw_p0,
                     const Ref<const MatrixXd> &tw_vels,
                     const std::vector<VectorXi> &target_to_tw_ptr,
                     const Ref<const VectorXl> &target_seq,
                     double vmax) : point_to_point_planner(point_to_point_planner),
                                    t0(t0),
                                    depot_pos(depot_pos),
                                    tws(tws),
                                    tw_p0(tw_p0),
                                    tw_vels(tw_vels),
                                    target_to_tw_ptr(target_to_tw_ptr),
                                    target_seq(target_seq),
                                    vmax(vmax) {
}

FixedSequenceNLP::FixedSequenceNLP(std::shared_ptr<FixedSequenceNLPInfo> info) : info(info) {
  restoration_invoked = false;
  vars_per_step = 1; // t
  num_steps = info->target_seq.size() - 2; // Determine interception times at non-depot tws. First and last tws are depot
  num_decision_vars = vars_per_step*num_steps;
  warm_start = VectorXd::Zero(0);
  int constraints_per_step = 1;
  J_nnz = 1 + 2*(num_steps - 1); // 1 is for step 0 and 2 is for subsequent steps
  num_constraints = constraints_per_step*num_steps;
  // J_nnz = num_constraints*num_decision_vars; // Dense

  H_nnz = vars_per_step*(vars_per_step + 1)/2 + (vars_per_step*(vars_per_step + 1)/2 + vars_per_step*vars_per_step)*(num_steps - 1); // vars_per_step*(vars_per_step + 1)/2 is for step 0 and (vars_per_step*(vars_per_step + 1)/2 + vars_per_step*vars_per_step) is for subsequent steps
  // H_nnz = num_decision_vars*num_decision_vars; // Dense

  // Populate Jacobian sparsity
  Jrows = VectorXIndex(J_nnz);
  Jcols = VectorXIndex(J_nnz);
  
  int nnz_idx = 0;
  Jrows(nnz_idx) = 0;
  Jcols(nnz_idx) = 0;
  ++nnz_idx;
  for (int seq_idx = 1; seq_idx < num_steps; ++seq_idx) {
    // Dependence on arrival time at target_seq[seq_idx + 1]
    Jrows(nnz_idx) = seq_idx;
    Jcols(nnz_idx) = seq_idx;
    ++nnz_idx;
    // Dependence on arrival time at target_seq[seq_idx]
    Jrows(nnz_idx) = seq_idx;
    Jcols(nnz_idx) = seq_idx - 1;
    ++nnz_idx;
  }

  if (nnz_idx != J_nnz) {
    throw std::runtime_error("Number of added nonzeros not equal to J_nnz");
  }

  // Dense
  /*
  int nnz_idx = 0;
  for (int row = 0; row < num_constraints; ++row) {
    for (int col = 0; col < num_decision_vars; ++col) {
      Jrows(row*num_decision_vars + col) = row;
      Jcols(row*num_decision_vars + col) = col;
    }
  }
  */

  // Populate Hessian sparsity
  Hrows = VectorXIndex(H_nnz);
  Hcols = VectorXIndex(H_nnz);

  nnz_idx = 0;
  for (int seq_idx = 0; seq_idx < num_steps; ++seq_idx) {
    // seq_idx indicates the transition from target_seq[seq_idx] to target_seq[seq_idx + 1]
    for (int i = 0; i < vars_per_step; ++i) {
      for (int j = 0; j <= i; ++j) { // Only filling lower triangle
        Hrows(nnz_idx) = seq_idx*vars_per_step + i;
        Hcols(nnz_idx) = seq_idx*vars_per_step + j;
        ++nnz_idx;
      }
    }

    if (seq_idx == 0) {
      continue;
    }

    for (int i = 0; i < vars_per_step; ++i) {
      for (int j = 0; j < vars_per_step; ++j) {
        Hrows(nnz_idx) = seq_idx*vars_per_step + i;
        Hcols(nnz_idx) = (seq_idx - 1)*vars_per_step + j;
        ++nnz_idx;
      }
    }
  }
  if (nnz_idx != H_nnz) {
    throw std::runtime_error("Number of added nonzeros not equal to H_nnz");
  }

  // Dense
  /*
  for (int row = 0; row < num_decision_vars; ++row) {
    for (int col = 0; col < num_decision_vars; ++col) {
      Hrows(row*num_decision_vars + col) = row;
      Hcols(row*num_decision_vars + col) = col;
    }
  }
  */

  x_l = VectorXd::Zero(num_decision_vars);
  x_u = VectorXd::Zero(num_decision_vars);

  g_l = VectorXd::Zero(num_constraints);
  g_u = VectorXd::Zero(num_constraints);

  for (int seq_idx = 0; seq_idx < num_steps; ++seq_idx) {
    int target_idx = info->target_seq[seq_idx + 1];
    int last_local_tw_idx = info->target_to_tw_ptr[target_idx].size() - 1;
    // Time window. Assume all of a target's time windows are contiguous and sorted
    for (int local_tw_idx = 0; local_tw_idx < last_local_tw_idx; ++local_tw_idx) {
      int tw_idx = info->target_to_tw_ptr[target_idx][local_tw_idx];
      int next_tw_idx = info->target_to_tw_ptr[target_idx][local_tw_idx + 1];
      if (info->tws(tw_idx, 1) != info->tws(next_tw_idx, 0)) {
        throw std::runtime_error("info->tws(tw_idx, 1) != info->tws(next_tw_idx, 0)");
      }
    }
    x_l(vars_per_step*seq_idx) = info->tws(info->target_to_tw_ptr[target_idx][0], 0);
    x_u(vars_per_step*seq_idx) = info->tws(info->target_to_tw_ptr[target_idx][last_local_tw_idx], 1);

    // Speed constraint: dist - vmax*delta_t <= 0
    g_l[seq_idx] = -inf_val;
    g_u[seq_idx] = 0.;
  }
}

/**@name Overloaded from TNLP */
//@{
/** Method to return some info about the NLP */
bool FixedSequenceNLP::get_nlp_info(
   Ipopt::Index&          n,
   Ipopt::Index&          m,
   Ipopt::Index&          nnz_jac_g,
   Ipopt::Index&          nnz_h_lag,
   Ipopt::TNLP::IndexStyleEnum& index_style
) {
  n = num_decision_vars;
  m = num_constraints;
  nnz_jac_g = J_nnz;
  nnz_h_lag = H_nnz;
  index_style = TNLP::C_STYLE;
  return true;
}

/** Method to return the bounds for my problem */
bool FixedSequenceNLP::get_bounds_info(
   Ipopt::Index   n,
   Ipopt::Number* x_l,
   Ipopt::Number* x_u,
   Ipopt::Index   m,
   Ipopt::Number* g_l,
   Ipopt::Number* g_u
) {
  Map<VectorXd>(x_l, num_decision_vars) = this->x_l;
  Map<VectorXd>(x_u, num_decision_vars) = this->x_u;

  Map<VectorXd>(g_l, num_constraints) = this->g_l;
  Map<VectorXd>(g_u, num_constraints) = this->g_u;
  return true;
}

/** Method to return the starting point for the algorithm */
bool FixedSequenceNLP::get_starting_point(
   Ipopt::Index   n,
   bool    init_x,
   Ipopt::Number* x,
   bool    init_z,
   Ipopt::Number* z_L,
   Ipopt::Number* z_U,
   Ipopt::Index   m,
   bool    init_lambda,
   Ipopt::Number* lambda
) {
  if (init_x) {
    if (warm_start.size() == num_decision_vars) {
      Map<VectorXd>(x, num_decision_vars) = warm_start;
    } else {
      std::cout << "warm_start.size() != num_decision_vars" << std::endl;
      throw std::runtime_error("warm_start.size() != num_decision_vars");
    }
  }
  if (init_z) {
    std::cout << "init_z should not be true" << std::endl;
    throw std::runtime_error("init_z should not be true");
    Map<VectorXd>(z_L, n).setZero();
    Map<VectorXd>(z_U, n).setZero();
  }
  if (init_lambda) {
    std::cout << "init_lambda should not be true" << std::endl;
    throw std::runtime_error("init_lambda should not be true");
    Map<VectorXd>(lambda, m).setZero();
  }
  return true;
}

/** Method to return the objective value */
bool FixedSequenceNLP::eval_f(
   Ipopt::Index         n,
   const Ipopt::Number* x,
   bool          new_x,
   Ipopt::Number&       obj_value
) {
  obj_value = 0.;
  Vector2d prev_q = info->depot_pos;
  Vector2d q;
  for (int seq_idx = 0; seq_idx < num_steps; ++seq_idx) {
    int target_idx = info->target_seq[seq_idx + 1];
    double t = x[seq_idx];
    bool found = false;
    int last_local_tw_idx = info->target_to_tw_ptr[target_idx].size() - 1;
    if (t < info->tws(info->target_to_tw_ptr[target_idx][0], 0)) {
      int tw_idx = info->target_to_tw_ptr[target_idx][0];
      q = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*t;
      found = true;
    } else if (t > info->tws(info->target_to_tw_ptr[target_idx][last_local_tw_idx], 1)) {
      int tw_idx = info->target_to_tw_ptr[target_idx][last_local_tw_idx];
      q = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*t;
      found = true;
    } else {
      for (int local_tw_idx = 0; local_tw_idx <= last_local_tw_idx; ++local_tw_idx) {
        int tw_idx = info->target_to_tw_ptr[target_idx][local_tw_idx];
        if (info->tws(tw_idx, 0) <= t && t <= info->tws(tw_idx, 1)) {
          q = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*t;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      std::cout << "!found" << std::endl;
      throw std::runtime_error("!found");
    }
    double dist = info->point_to_point_planner->plan(prev_q, q);
    if (std::isinf(dist)) {
      std::cout << "std::isinf(dist)" << std::endl;
      throw std::runtime_error("std::isinf(dist)");
    }
    obj_value += dist;
    prev_q = q;
  }
  double dist = info->point_to_point_planner->plan(prev_q, info->depot_pos);
  if (std::isinf(dist)) {
    std::cout << "std::isinf(dist)" << std::endl;
    throw std::runtime_error("std::isinf(dist)");
  }
  obj_value += dist;
  return true;
}

/** Method to return the gradient of the objective */
bool FixedSequenceNLP::eval_grad_f(
   Ipopt::Index         n,
   const Ipopt::Number* x,
   bool          new_x,
   Ipopt::Number*       grad_f
) {
  double eps = 1e-4;
  double o;
  eval_f(n, x, new_x, o);
  VectorXd xplus(Map<const VectorXd>(x, num_decision_vars));
  for (int i = 0; i < num_decision_vars; ++i) {
    xplus(i) += eps;
    double oplus;
    eval_f(n, xplus.data(), new_x, oplus);
    xplus(i) = x[i];
    grad_f[i] = (oplus - o)/eps;
  }
  return true;
}

/** Method to return the constraint residuals */
bool FixedSequenceNLP::eval_g(
   Ipopt::Index         n,
   const Ipopt::Number* x,
   bool          new_x,
   Ipopt::Index         m,
   Ipopt::Number*       g
) {
  Vector2d prev_q = info->depot_pos;
  double prev_t = info->t0;
  Vector2d q;
  for (int seq_idx = 0; seq_idx < num_steps; ++seq_idx) {
    int target_idx = info->target_seq[seq_idx + 1];
    double t = x[seq_idx];
    bool found = false;
    int last_local_tw_idx = info->target_to_tw_ptr[target_idx].size() - 1;
    if (t < info->tws(info->target_to_tw_ptr[target_idx][0], 0)) {
      int tw_idx = info->target_to_tw_ptr[target_idx][0];
      q = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*t;
      found = true;
    } else if (t > info->tws(info->target_to_tw_ptr[target_idx][last_local_tw_idx], 1)) {
      int tw_idx = info->target_to_tw_ptr[target_idx][last_local_tw_idx];
      q = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*t;
      found = true;
    } else {
      for (int local_tw_idx = 0; local_tw_idx <= last_local_tw_idx; ++local_tw_idx) {
        int tw_idx = info->target_to_tw_ptr[target_idx][local_tw_idx];
        if (info->tws(tw_idx, 0) <= t && t <= info->tws(tw_idx, 1)) {
          q = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*t;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      std::cout << "!found" << std::endl;
      throw std::runtime_error("!found");
    }

    double dist = info->point_to_point_planner->plan(prev_q, q);
    if (std::isinf(dist)) {
      std::cout << "std::isinf(dist)" << std::endl;
      throw std::runtime_error("std::isinf(dist)");
    }
    g[seq_idx] = dist - info->vmax*(t - prev_t);
    prev_q = q;
    prev_t = t;
  }
  return true;
}

/** Method to return:
 *   1) The structure of the jacobian (if "values" is NULL)
 *   2) The values of the jacobian (if "values" is not NULL)
 */
bool FixedSequenceNLP::eval_jac_g(
   Ipopt::Index         n,
   const Ipopt::Number* x,
   bool          new_x,
   Ipopt::Index         m,
   Ipopt::Index         nele_jac,
   Ipopt::Index*        iRow,
   Ipopt::Index*        jCol,
   Ipopt::Number*       values
) {
  if (values == NULL) {
    Map<VectorXIndex>(iRow, nele_jac) = Jrows;
    Map<VectorXIndex>(jCol, nele_jac) = Jcols;
  } else {
    std::cout << "Did not implement exact constraint Jacobian" << std::endl;
    throw std::runtime_error("Did not implement exact constraint Jacobian");
  }
  return true;
}

/** Method to return:
 *   1) The structure of the hessian of the lagrangian (if "values" is NULL)
 *   2) The values of the hessian of the lagrangian (if "values" is not NULL)
 */
bool FixedSequenceNLP::eval_h(
   Ipopt::Index         n,
   const Ipopt::Number* x,
   bool          new_x,
   Ipopt::Number        obj_factor,
   Ipopt::Index         m,
   const Ipopt::Number* lambda,
   bool          new_lambda,
   Ipopt::Index         nele_hess,
   Ipopt::Index*        iRow,
   Ipopt::Index*        jCol,
   Ipopt::Number*       values
) {
  if (values == NULL) {
    Map<VectorXIndex>(iRow, nele_hess) = Hrows;
    Map<VectorXIndex>(jCol, nele_hess) = Hcols;
  } else {
    std::cout << "Did not implement exact constraint Hessian" << std::endl;
    throw std::runtime_error("Did not implement exact constraint Hessian");
  }
  return true;
}

/** This method is called when the algorithm is complete so the TNLP can store/write the solution */
void FixedSequenceNLP::finalize_solution(
   Ipopt::SolverReturn               status,
   Ipopt::Index                      n,
   const Ipopt::Number*              x,
   const Ipopt::Number*              z_L,
   const Ipopt::Number*              z_U,
   Ipopt::Index                      m,
   const Ipopt::Number*              g,
   const Ipopt::Number*              lambda,
   Ipopt::Number                     obj_value,
   const Ipopt::IpoptData*           ip_data,
   Ipopt::IpoptCalculatedQuantities* ip_cq
) {
  soln = Map<const VectorXd>(x, n);
  cost = obj_value;
}

bool FixedSequenceNLP::intermediate_callback(
   Ipopt::AlgorithmMode              mode,
   Ipopt::Index                      iter,
   Ipopt::Number                     obj_value,
   Ipopt::Number                     inf_pr,
   Ipopt::Number                     inf_du,
   Ipopt::Number                     mu,
   Ipopt::Number                     d_norm,
   Ipopt::Number                     regularization_size,
   Ipopt::Number                     alpha_du,
   Ipopt::Number                     alpha_pr,
   Ipopt::Index                      ls_trials,
   const Ipopt::IpoptData*           ip_data,
   Ipopt::IpoptCalculatedQuantities* ip_cq
) {
  if (mode == Ipopt::AlgorithmMode::RestorationPhaseMode) {
    // throw std::runtime_error("In restoration mode");
    restoration_invoked = true;
  }
  return true;
}

const VectorXd &FixedSequenceNLP::get_soln() {
  return soln;
}

double FixedSequenceNLP::get_cost() {
  return cost;
}

const VectorXIndex &FixedSequenceNLP::get_Jrows() {
  return Jrows;
}

const VectorXIndex &FixedSequenceNLP::get_Jcols() {
  return Jcols;
}

const VectorXIndex &FixedSequenceNLP::get_Hrows() {
  return Hrows;
}

const VectorXIndex &FixedSequenceNLP::get_Hcols() {
  return Hcols;
}

int FixedSequenceNLP::get_num_constraints() {
  return num_constraints;
}

int FixedSequenceNLP::get_num_decision_vars() {
  return num_decision_vars;
}

bool FixedSequenceNLP::get_restoration_invoked() {
  return restoration_invoked;
}

void FixedSequenceNLP::set_warm_start(const Ref<const VectorXd> &warm_start) {
  this->warm_start = warm_start;
  // this->x_l = warm_start;
  // this->x_u = warm_start;
}

void FixedSequenceNLPSolver::initialize(std::shared_ptr<FixedSequenceNLPInfo> info, int print_level) {
  nlp = new FixedSequenceNLP(info);

  // Create a new instance of IpoptApplication
  //  (use a SmartPtr, not raw)
  // We are using the factory, since this allows us to compile this
  // example with an Ipopt Windows DLL
  app = new Ipopt::IpoptApplication();
  
  // Change some options
  app->Options()->SetNumericValue("tol", 1.0);
  /*
  app->Options()->SetNumericValue("tol", 1.0);
  app->Options()->SetNumericValue("compl_inf_tol", 1e-2);
  */
  /*
  app->Options()->SetNumericValue("constr_vio_tol", 1e-4);
  */
  // app->Options()->SetIntegerValue("max_iter", max_iter);
  app->Options()->SetStringValue("jacobian_approximation", "finite-difference-values");
  // app->Options()->SetStringValue("gradient_approximation", "finite-difference-values");
  app->Options()->SetStringValue("hessian_approximation", "limited-memory");

  app->Options()->SetIntegerValue("print_level", print_level);

  // Initialize the IpoptApplication and process the options
  Ipopt::ApplicationReturnStatus status;
  status = app->Initialize();
  if( status != Ipopt::Solve_Succeeded )
  {
     std::cout << std::endl << std::endl << "*** Error during initialization!" << std::endl;
     std::cout << "Status " << (int) status << std::endl;
     throw std::runtime_error("Ipopt initialization error");
  }
}

FixedSequenceNLPSolver::FixedSequenceNLPSolver(std::shared_ptr<FixedSequenceNLPInfo> info, int print_level) {
  initialize(info, print_level);
}

FixedSequenceNLPSolver::FixedSequenceNLPSolver(std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner,
                       double t0,
                       const Ref<const Vector2d> &depot_pos,
                       const Ref<const MatrixXd> &tws,
                       const Ref<const MatrixXd> &tw_p0,
                       const Ref<const MatrixXd> &tw_vels,
                       const std::vector<VectorXi> &target_to_tw_ptr,
                       const Ref<const VectorXl> &target_seq,
                       double vmax,
                       int print_level) {
  info = std::make_shared<FixedSequenceNLPInfo>(point_to_point_planner, t0, depot_pos, tws, tw_p0, tw_vels, target_to_tw_ptr, target_seq, vmax);
  initialize(info, print_level);
}

VectorXIndex FixedSequenceNLPSolver::get_Jrows() {
  return nlp->get_Jrows();
}

VectorXIndex FixedSequenceNLPSolver::get_Jcols() {
  return nlp->get_Jcols();
}

VectorXIndex FixedSequenceNLPSolver::get_Hrows() {
  return nlp->get_Hrows();
}

VectorXIndex FixedSequenceNLPSolver::get_Hcols() {
  return nlp->get_Hcols();
}

int FixedSequenceNLPSolver::get_num_constraints() {
  return nlp->get_num_constraints();
}

int FixedSequenceNLPSolver::get_num_decision_vars() {
  return nlp->get_num_decision_vars();
}

void FixedSequenceNLPSolver::set_warm_start(const Ref<const VectorXd> &warm_start) {
  nlp->set_warm_start(warm_start);
}

MatrixXd FixedSequenceNLPSolver::get_dense_jacobian(const Ref<const VectorXd> &x) {
  MatrixXd J(nlp->get_num_constraints(), nlp->get_num_decision_vars());
  VectorXd g(nlp->get_num_constraints());
  VectorXd gplus(nlp->get_num_constraints());
  VectorXd xplus(x);
  nlp->eval_g(nlp->get_num_decision_vars(), xplus.data(), true, nlp->get_num_constraints(), g.data());
  double eps = 1e-4;
  for (int i = 0; i < nlp->get_num_decision_vars(); ++i) {
    xplus(i) += eps;
    nlp->eval_g(nlp->get_num_decision_vars(), xplus.data(), true, nlp->get_num_constraints(), gplus.data());
    xplus(i) = x(i);

    J.col(i) = (gplus - g)/eps;
  }
  return J;
}

VectorXd FixedSequenceNLPSolver::get_gradient(const Ref<const VectorXd> &x) {
  VectorXd grad(x.size());
  nlp->eval_grad_f(nlp->get_num_decision_vars(), x.data(), true, grad.data());
  return grad;
}

VectorXd FixedSequenceNLPSolver::get_hessian(const Ref<const VectorXd> &x) {
  VectorXd ret(nlp->get_Hrows().size());
  nlp->eval_h(
     nlp->get_num_decision_vars(),
     x.data(),
     true,
     1.,
     nlp->get_num_constraints(),
     NULL,
     true,
     nlp->get_Hrows().size(),
     NULL,
     NULL,
     ret.data()
  );
  return ret;
}

double FixedSequenceNLPSolver::solve(Ref<VectorXd> time_seq, bool &restoration_invoked, bool &restoration_failed) {
  // Ask Ipopt to solve the problem
  Ipopt::ApplicationReturnStatus status;
  status = app->OptimizeTNLP(nlp);

  restoration_invoked = nlp->get_restoration_invoked();
  restoration_failed = status == Ipopt::Restoration_Failed;
  
  if (time_seq.size() != info->target_seq.size()) {
    throw std::runtime_error("time_seq.size() != info->target_seq.size()");
  }

  if (status == Ipopt::Solve_Succeeded)
  {
    time_seq[0] = info->t0;
    time_seq.segment(1, time_seq.size() - 2) = nlp->get_soln();
    double final_nondepot_interception_time = time_seq[time_seq.size() - 2];
    int final_nondepot_target_idx = info->target_seq(info->target_seq.size() - 2);
    Vector2d final_nondepot_pos;
    bool found = false;
    int last_local_tw_idx = info->target_to_tw_ptr[final_nondepot_target_idx].size() - 1;
    if (final_nondepot_interception_time < info->tws(info->target_to_tw_ptr[final_nondepot_target_idx][0], 0) && final_nondepot_interception_time >= info->tws(info->target_to_tw_ptr[final_nondepot_target_idx][0], 0) - 1e-4) {
      int tw_idx = info->target_to_tw_ptr[final_nondepot_target_idx][0];
      final_nondepot_pos = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*final_nondepot_interception_time;
      found = true;
    } else if (final_nondepot_interception_time > info->tws(info->target_to_tw_ptr[final_nondepot_target_idx][last_local_tw_idx], 1) && final_nondepot_interception_time <= info->tws(info->target_to_tw_ptr[final_nondepot_target_idx][last_local_tw_idx], 1) + 1e-4) {
      int tw_idx = info->target_to_tw_ptr[final_nondepot_target_idx][last_local_tw_idx];
      final_nondepot_pos = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*final_nondepot_interception_time;
      found = true;
    } else {
      for (int local_tw_idx = 0; local_tw_idx <= last_local_tw_idx; ++local_tw_idx) {
        int tw_idx = info->target_to_tw_ptr[final_nondepot_target_idx][local_tw_idx];
        if (info->tws(tw_idx, 0) <= final_nondepot_interception_time && final_nondepot_interception_time <= info->tws(tw_idx, 1)) {
          final_nondepot_pos = info->tw_p0.row(tw_idx).transpose() + info->tw_vels.row(tw_idx).transpose()*final_nondepot_interception_time;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      throw std::runtime_error("!found");
    }

    time_seq[time_seq.size() - 1] = final_nondepot_interception_time + info->point_to_point_planner->plan(final_nondepot_pos, info->depot_pos)/info->vmax;
    return nlp->get_cost();
  }
  else
  {
     // throw std::runtime_error("Ipopt failed");
     return std::numeric_limits<double>::infinity();
  }
  
  // As the SmartPtrs go out of scope, the reference count
  // will be decremented and the objects will automatically
  // be deleted.
}
