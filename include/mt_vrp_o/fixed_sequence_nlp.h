#pragma once

#include <Eigen/Dense>

#define HAVE_CSTDDEF
#include <IpTNLP.hpp>
#undef HAVE_CSTDDEF
#define HAVE_STDDEF
#include <IpTNLP.hpp>
#undef HAVE_STDDEF
#include "IpIpoptApplication.hpp"
#include "IpIpoptCalculatedQuantities.hpp"

#include "mt_vrp_o/point_to_point_vgraph_planner.h"

#include <chrono>

using namespace std::chrono;

using namespace Eigen;

typedef Matrix<Ipopt::Index, Dynamic, 1> VectorXIndex;
typedef Matrix<long, Dynamic, 1> VectorXl;
typedef Matrix<double, Dynamic, Dynamic, RowMajor> RowMatrixXd;

const double inf_val = 2e19;

struct FixedSequenceNLPInfo {
  FixedSequenceNLPInfo(std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner,
                       double t0,
                       const Ref<const Vector2d> &depot_pos,
                       const Ref<const MatrixXd> &tws,
                       const Ref<const MatrixXd> &tw_p0,
                       const Ref<const MatrixXd> &tw_vels,
                       const std::vector<VectorXi> &target_to_tw_ptr,
                       const Ref<const VectorXl> &target_seq,
                       double vmax);

  std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner;
  double t0;
  Vector2d depot_pos;
  MatrixXd tws;
  MatrixXd tw_p0;
  MatrixXd tw_vels;
  std::vector<VectorXi> target_to_tw_ptr;
  VectorXl target_seq;
  double vmax;
};

class FixedSequenceNLP : public Ipopt::TNLP {
  public:
    /** Constructor */
    FixedSequenceNLP(std::shared_ptr<FixedSequenceNLPInfo> info);

    /**@name Overloaded from TNLP */
    //@{
    /** Method to return some info about the NLP */
    virtual bool get_nlp_info(
       Ipopt::Index&          n,
       Ipopt::Index&          m,
       Ipopt::Index&          nnz_jac_g,
       Ipopt::Index&          nnz_h_lag,
       Ipopt::TNLP::IndexStyleEnum& index_style
    );

    /** Method to return the bounds for my problem */
    virtual bool get_bounds_info(
       Ipopt::Index   n,
       Ipopt::Number* x_l,
       Ipopt::Number* x_u,
       Ipopt::Index   m,
       Ipopt::Number* g_l,
       Ipopt::Number* g_u
    );

    /** Method to return the starting point for the algorithm */
    virtual bool get_starting_point(
       Ipopt::Index   n,
       bool    init_x,
       Ipopt::Number* x,
       bool    init_z,
       Ipopt::Number* z_L,
       Ipopt::Number* z_U,
       Ipopt::Index   m,
       bool    init_lambda,
       Ipopt::Number* lambda
    );

    /** Method to return the objective value */
    virtual bool eval_f(
       Ipopt::Index         n,
       const Ipopt::Number* x,
       bool          new_x,
       Ipopt::Number&       obj_value
    );

    /** Method to return the gradient of the objective */
    virtual bool eval_grad_f(
       Ipopt::Index         n,
       const Ipopt::Number* x,
       bool          new_x,
       Ipopt::Number*       grad_f
    );

    /** Method to return the constraint residuals */
    virtual bool eval_g(
       Ipopt::Index         n,
       const Ipopt::Number* x,
       bool          new_x,
       Ipopt::Index         m,
       Ipopt::Number*       g
    );

    /** Method to return:
     *   1) The structure of the jacobian (if "values" is NULL)
     *   2) The values of the jacobian (if "values" is not NULL)
     */
    virtual bool eval_jac_g(
       Ipopt::Index         n,
       const Ipopt::Number* x,
       bool          new_x,
       Ipopt::Index         m,
       Ipopt::Index         nele_jac,
       Ipopt::Index*        iRow,
       Ipopt::Index*        jCol,
       Ipopt::Number*       values
    );

    /** Method to return:
     *   1) The structure of the hessian of the lagrangian (if "values" is NULL)
     *   2) The values of the hessian of the lagrangian (if "values" is not NULL)
     */
    virtual bool eval_h(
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
    );

    /** This method is called when the algorithm is complete so the TNLP can store/write the solution */
    virtual void finalize_solution(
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
    );

    bool intermediate_callback(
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
    );

    const VectorXd &get_soln();

    double get_cost();

    const VectorXIndex &get_Jrows();

    const VectorXIndex &get_Jcols();

    const VectorXIndex &get_Hrows();

    const VectorXIndex &get_Hcols();
    
    int get_num_constraints();

    int get_num_decision_vars();

    bool get_restoration_invoked();

    void set_warm_start(const Ref<const VectorXd> &warm_start);

  private:
    std::shared_ptr<FixedSequenceNLPInfo> info;

    int vars_per_step;
    int num_steps;
    int num_decision_vars;
    int J_nnz;
    int H_nnz;
    int num_constraints;

    VectorXIndex Jrows;
    VectorXIndex Jcols;

    VectorXIndex Hrows;
    VectorXIndex Hcols;

    VectorXd x_l;
    VectorXd x_u;

    VectorXd g_l;
    VectorXd g_u;

    VectorXd soln;

    double cost;

    VectorXd warm_start;

    bool restoration_invoked;
};

class FixedSequenceNLPSolver {
  public:
    void initialize(std::shared_ptr<FixedSequenceNLPInfo> info, int print_level);

    FixedSequenceNLPSolver(std::shared_ptr<FixedSequenceNLPInfo> info, int print_level);

    FixedSequenceNLPSolver(std::shared_ptr<PointToPointVgraphPlanner> point_to_point_planner,
                           double t0,
                           const Ref<const Vector2d> &depot_pos,
                           const Ref<const MatrixXd> &tws,
                           const Ref<const MatrixXd> &tw_p0,
                           const Ref<const MatrixXd> &tw_vels,
                           const std::vector<VectorXi> &target_to_tw_ptr,
                           const Ref<const VectorXl> &target_seq,
                           double vmax,
                           int print_level);

    VectorXIndex get_Jrows();

    VectorXIndex get_Jcols();

    VectorXIndex get_Hrows();

    VectorXIndex get_Hcols();

    int get_num_constraints();

    int get_num_decision_vars();

    void set_warm_start(const Ref<const VectorXd> &warm_start);

    MatrixXd get_dense_jacobian(const Ref<const VectorXd> &x);

    VectorXd get_gradient(const Ref<const VectorXd> &x);

    VectorXd get_hessian(const Ref<const VectorXd> &x);

    double solve(Ref<VectorXd> time_seq, bool &restoration_invoked, bool &restoration_failed);
  private:
    std::shared_ptr<FixedSequenceNLPInfo> info;
    Ipopt::SmartPtr<FixedSequenceNLP> nlp;
    Ipopt::SmartPtr<Ipopt::IpoptApplication> app;
};
