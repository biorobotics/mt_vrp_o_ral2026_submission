#include "mt_vrp_o/convex_set.h"

ConvexSet::ConvexSet(const Ref<const VectorXd> &lb, const Ref<const VectorXd> &ub) : lb(lb), ub(ub), A_eq_rows(0), A_eq_cols(0), A_eq_vals(0), b_eq(0), A_ineq_rows(0), A_ineq_cols(0), A_ineq_vals(0), b_ineq(0) {
}

ConvexSet::ConvexSet(const Ref<const VectorXd> &lb, const Ref<const VectorXd> &ub,
                     const Ref<const VectorXl> &A_eq_rows,
                     const Ref<const VectorXl> &A_eq_cols,
                     const Ref<const VectorXd> &A_eq_vals,
                     const Ref<const VectorXd> &b_eq,
                     const Ref<const VectorXl> &A_ineq_rows,
                     const Ref<const VectorXl> &A_ineq_cols,
                     const Ref<const VectorXd> &A_ineq_vals,
                     const Ref<const VectorXd> &b_ineq) : lb(lb), ub(ub),
                                                          A_eq_rows(A_eq_rows),
                                                          A_eq_cols(A_eq_cols),
                                                          A_eq_vals(A_eq_vals),
                                                          b_eq(b_eq),
                                                          A_ineq_rows(A_ineq_rows),
                                                          A_ineq_cols(A_ineq_cols),
                                                          A_ineq_vals(A_ineq_vals),
                                                          b_ineq(b_ineq) {
}
