#pragma once
#include <Eigen/Dense>

using namespace Eigen;

typedef Matrix<long, Dynamic, 1> VectorXl;

// For now, we'll just make all our convex sets polytopes.
// A_eq*x == b_eq
// A_ineq*x <= b_ineq
class ConvexSet {
  public:
    ConvexSet(const Ref<const VectorXd> &lb, const Ref<const VectorXd> &ub);

    ConvexSet(const Ref<const VectorXd> &lb, const Ref<const VectorXd> &ub,
              const Ref<const VectorXl> &A_eq_rows,
              const Ref<const VectorXl> &A_eq_cols,
              const Ref<const VectorXd> &A_eq_vals,
              const Ref<const VectorXd> &b_eq,
              const Ref<const VectorXl> &A_ineq_rows,
              const Ref<const VectorXl> &A_ineq_cols,
              const Ref<const VectorXd> &A_ineq_vals,
              const Ref<const VectorXd> &b_ineq);

    VectorXd lb;
    VectorXd ub;

    VectorXl A_eq_rows;
    VectorXl A_eq_cols;
    VectorXd A_eq_vals;
    VectorXd b_eq;

    VectorXl A_ineq_rows;
    VectorXl A_ineq_cols;
    VectorXd A_ineq_vals;
    VectorXd b_ineq;
};
