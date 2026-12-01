#include "mt_vrp_o/mosek_wrapper.h"
#include <chrono>
#include "mosek.h"
#include <iostream>

static void MSKAPI printstr(void *handle,
                            const char str[])
{
  printf("%s", str);
} /* printstr */

// Analyzes and prints infeasibility contributing elements
// n - length of arrays
// sl - dual values for lower bounds
// su - dual values for upper bounds
// eps - tolerance for when a nunzero dual value is significant
static void analyzeCertificate(MSKint32t n, MSKrealt *sl, MSKrealt *su, double eps) {
  MSKint32t i;
  for(i = 0; i < n; i++) {
    if (fabs(sl[i]) > eps)
      printf("#%d, lower,  dual = %e\n", i, sl[i]);
    if (fabs(su[i]) > eps)
      printf("#%d, upper,  dual = %e\n", i, su[i]);
  }
}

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
                          const Ref<const VectorXl>& int_idx, double time_limit, Ref<Vector1d> cost_lb) {
  auto start_time = std::chrono::high_resolution_clock::now();

  bool use_hessian = hessian_rows[0] != -1;
  bool use_linear_constraints = linear_constraint_rows[0] != -1;
  bool use_soc = soc_rows[0] != -1;
  bool mip = int_idx(0) != -1;

  int num_decision_vars = soln.size();
  int num_linear_constraints = use_linear_constraints ? linear_constraint_lb.size() : 0;
  int num_afe = use_soc ? soc_bias.size() : 0;
  int num_acc = use_soc ? cone_sizes.size() : 0;

  double soln_cost = std::numeric_limits<double>::infinity();

  MSKenv_t      env = NULL;
  MSKtask_t     task = NULL;
  MSKrescodee   r;

  MSKint32t     i, j;

  /* Create the mosek environment. */
  r = MSK_makeenv(&env, NULL);

  if (r == MSK_RES_OK)
  {
    /* Create the optimization task. */
    r = MSK_maketask(env, num_linear_constraints + num_afe, num_decision_vars, &task);

    if (r == MSK_RES_OK)
    {
      if (verbose) {
        r = MSK_linkfunctotaskstream(task, MSK_STREAM_LOG, NULL, printstr);
      }

      /* Append 'NUMCON' empty constraints.
       The constraints will initially have no bounds. */
      if (r == MSK_RES_OK) {
        r = MSK_appendcons(task, num_linear_constraints);
      }

      /* Append 'NUMVAR' variables.
       The variables will initially be fixed at zero (x=0). */
      if (r == MSK_RES_OK) {
        r = MSK_appendvars(task, num_decision_vars);
      }

      if (mip) {
        for (int i = 0; i < int_idx.size(); ++i) {
          if (r == MSK_RES_OK) {
            r = MSK_putvartype(task, int_idx(i), MSK_VAR_TYPE_INT);
          }
        }
      }

      for (j = 0; j < num_decision_vars && r == MSK_RES_OK; ++j)
      {
        /* Set the linear term c_j in the objective.*/
        if (r == MSK_RES_OK) {
          r = MSK_putcj(task, j, gradient[j]);
        }

        /* Set the bounds on variable j.
         blx[j] <= x_j <= bux[j] */
        if (r == MSK_RES_OK) {
          r = MSK_putvarbound(task,
                              j,           /* Index of variable.*/
                              MSK_BK_FR,      /* Bound key.*/
                              -MSK_INFINITY,      /* Numerical value of lower bound.*/
                              +MSK_INFINITY);     /* Numerical value of upper bound.*/
        }

        if (!(std::isinf(soln_lb(j)) && std::isinf(soln_ub(j)))) {
          if (std::isinf(soln_lb(j))) {
            r = MSK_putvarbound(task,
                                j,           /* Index of constraint.*/
                                MSK_BK_UP,      /* Bound key.*/
                                -MSK_INFINITY,      /* Numerical value of lower bound.*/
                                soln_ub(j));     /* Numerical value of upper bound.*/
          } else if (std::isinf(soln_ub(j))) {
            r = MSK_putvarbound(task,
                                j,           /* Index of constraint.*/
                                MSK_BK_LO,      /* Bound key.*/
                                soln_lb(j),      /* Numerical value of lower bound.*/
                                +MSK_INFINITY);     /* Numerical value of upper bound.*/
          } else if (soln_lb(j) == soln_ub(j)) {
            r = MSK_putvarbound(task,
                                j,           /* Index of constraint.*/
                                MSK_BK_FX,      /* Bound key.*/
                                soln_lb(j),      /* Numerical value of lower bound.*/
                                soln_ub(j));     /* Numerical value of upper bound.*/
          } else {
            r = MSK_putvarbound(task,
                                j,           /* Index of constraint.*/
                                MSK_BK_RA,      /* Bound key.*/
                                soln_lb(j),      /* Numerical value of lower bound.*/
                                soln_ub(j));     /* Numerical value of upper bound.*/
          }
        } else {
          r = MSK_putvarbound(task,
                              j,           /* Index of constraint.*/
                              MSK_BK_FR,      /* Bound key.*/
                              -MSK_INFINITY,      /* Numerical value of lower bound.*/
                              +MSK_INFINITY);     /* Numerical value of upper bound.*/
        }
      }

      if (use_linear_constraints) {
        if (r == MSK_RES_OK) {
          r = MSK_putaijlist(task, linear_constraint_rows.size(), linear_constraint_rows.data(), linear_constraint_cols.data(), linear_constraint_vals.data());
        }

        /* Set the bounds on constraints.
           for i=1, ...,NUMCON : blc[i] <= constraint i <= buc[i] */
        for (i = 0; i < num_linear_constraints && r == MSK_RES_OK; ++i) {
          if (!(std::isinf(linear_constraint_lb(i)) && std::isinf(linear_constraint_ub(i)))) {
            if (std::isinf(linear_constraint_lb(i))) {
              r = MSK_putconbound(task,
                                  i,           /* Index of constraint.*/
                                  MSK_BK_UP,      /* Bound key.*/
                                  -MSK_INFINITY,      /* Numerical value of lower bound.*/
                                  linear_constraint_ub(i));     /* Numerical value of upper bound.*/
            } else if (std::isinf(linear_constraint_ub(i))) {
              r = MSK_putconbound(task,
                                  i,           /* Index of constraint.*/
                                  MSK_BK_LO,      /* Bound key.*/
                                  linear_constraint_lb(i),      /* Numerical value of lower bound.*/
                                  +MSK_INFINITY);     /* Numerical value of upper bound.*/
            } else if (linear_constraint_lb(i) == linear_constraint_ub(i)) {
              r = MSK_putconbound(task,
                                  i,           /* Index of constraint.*/
                                  MSK_BK_FX,      /* Bound key.*/
                                  linear_constraint_lb(i),      /* Numerical value of lower bound.*/
                                  linear_constraint_ub(i));     /* Numerical value of upper bound.*/
            } else {
              r = MSK_putconbound(task,
                                  i,           /* Index of constraint.*/
                                  MSK_BK_RA,      /* Bound key.*/
                                  linear_constraint_lb(i),      /* Numerical value of lower bound.*/
                                  linear_constraint_ub(i));     /* Numerical value of upper bound.*/
            }
          } else {
            r = MSK_putconbound(task,
                                i,           /* Index of constraint.*/
                                MSK_BK_FR,      /* Bound key.*/
                                -MSK_INFINITY,      /* Numerical value of lower bound.*/
                                +MSK_INFINITY);     /* Numerical value of upper bound.*/
          }
        }
      }

      if (r == MSK_RES_OK && use_hessian)
      {
        /* Input the Q for the objective. */
        r = MSK_putqobj(task, hessian_vals.size(), hessian_rows.data(), hessian_cols.data(), hessian_vals.data());
      }

      // Add conic constraints
      if (r == MSK_RES_OK && use_soc) {
        r = MSK_appendafes(task, num_afe);

        MSK_putafefentrylist(task, soc_vals.size(), soc_rows.data(), soc_cols.data(), soc_vals.data());
        MSK_putafegslice(task, 0, soc_bias.size(), soc_bias.data());
        std::vector<long> cone_start_idx(cone_sizes.size());
        for (i = 0; i < cone_sizes.size(); ++i) {
          if (r == MSK_RES_OK) {
            r = MSK_appendquadraticconedomain(task, cone_sizes[i], &cone_start_idx[i]);
          }
        }
        if (r == MSK_RES_OK) {
          r = MSK_appendaccsseq(task, num_acc, cone_start_idx.data(), num_afe, 0, NULL);
        }
      }

      r = MSK_putdouparam(task, MSK_DPAR_OPTIMIZER_MAX_TIME, time_limit);
      r = MSK_putintparam(task, MSK_IPAR_INTPNT_SOLVE_FORM, MSK_SOLVE_PRIMAL);

      if (r == MSK_RES_OK)
      {
        MSKrescodee trmcode;

        auto stop_time = std::chrono::high_resolution_clock::now();
        timing_info[0] = std::chrono::duration_cast<std::chrono::microseconds>(stop_time - start_time).count()*1.0e-6; // Setup time
        start_time = std::chrono::high_resolution_clock::now();

        /* Run optimizer */
        r = MSK_optimizetrm(task, &trmcode);

        stop_time = std::chrono::high_resolution_clock::now();
        timing_info[1] = std::chrono::duration_cast<std::chrono::microseconds>(stop_time - start_time).count()*1.0e-6; // Solve time

        /* Print a summary containing information
           about the solution for debugging purposes*/
        if (verbose) {
          MSK_solutionsummary(task, MSK_STREAM_MSG);
        }

        MSKprostae prosta;
        if (r == MSK_RES_OK) {
          if (mip) {
            r = MSK_getprosta(task, MSK_SOL_ITG, &prosta);
          } else {
            r = MSK_getprosta(task, MSK_SOL_ITR, &prosta);
          }
        }

        // Only print infeasibility certificates for continuous problems for now because I don't know
        // how to do it for integer problems
        if (r == MSK_RES_OK && prosta == MSK_PRO_STA_PRIM_INFEAS && verbose) {
          if (mip) {
            printf("Primal infeasible\n");
          } else {
            // Set the tolerance at which we consider a dual value as essential
            double eps = 1e-7;

            printf("Variable bounds important for infeasibility: \n");
            if (r == MSK_RES_OK) {
              MSKint32t m;
              r = MSK_getnumvar(task, &m);
              if (r == MSK_RES_OK) {
                MSKrealt *slx = NULL, *sux = NULL;
                slx = (MSKrealt*) calloc(m, sizeof(MSKrealt));
                sux = (MSKrealt*) calloc(m, sizeof(MSKrealt));

                if (r == MSK_RES_OK) r = MSK_getslx(task, MSK_SOL_ITR, slx);
                if (r == MSK_RES_OK) r = MSK_getsux(task, MSK_SOL_ITR, sux);

                if (r == MSK_RES_OK)
                  analyzeCertificate(m, slx, sux, eps);

                free(sux);
                free(slx);
              }
            }

            printf("Constraint bounds important for infeasibility: \n");
            if (r == MSK_RES_OK) {
              MSKint32t n;
              r = MSK_getnumcon(task, &n);
              if (r == MSK_RES_OK) {
                MSKrealt *slc = NULL, *suc = NULL;
                slc = (MSKrealt*) calloc(n, sizeof(MSKrealt));
                suc = (MSKrealt*) calloc(n, sizeof(MSKrealt));

                if (r == MSK_RES_OK) r = MSK_getslc(task, MSK_SOL_ITR, slc);
                if (r == MSK_RES_OK) r = MSK_getsuc(task, MSK_SOL_ITR, suc);

                if (r == MSK_RES_OK)
                  analyzeCertificate(n, slc, suc, eps);

                free(suc);
                free(slc);
              }
            }
          }
        }

        if (r == MSK_RES_OK)
        {
          
          if (mip) {
            MSKsolstae solsta;
            int j;

            MSK_getsolsta(task, MSK_SOL_ITG, &solsta);

            switch (solsta)
            {
              case MSK_SOL_STA_INTEGER_OPTIMAL:
                MSK_getxx(task,
                          MSK_SOL_ITG,    /* Request the solution. */
                          soln.data());
                MSK_getprimalobj(task, MSK_SOL_ITG, &soln_cost);
                r = MSK_getdouinf(task, MSK_DINF_MIO_OBJ_BOUND, &cost_lb(0));
                break;

              case MSK_SOL_STA_PRIM_FEAS:
                if (verbose) {
                  printf("Found feasible solution. Termination code: %d.\n", trmcode);
                }
                MSK_getxx(task,
                          MSK_SOL_ITG,    /* Request the solution. */
                          soln.data());
                MSK_getprimalobj(task, MSK_SOL_ITG, &soln_cost);
                r = MSK_getdouinf(task, MSK_DINF_MIO_OBJ_BOUND, &cost_lb(0));
                break;

              case MSK_SOL_STA_UNKNOWN:
                if (verbose) {
                  printf("The status of the solution could not be determined. Termination code: %d.\n", trmcode);
                }
                break;

              default:
                if (verbose) {
                  printf("Other solution status.");
                }
                break;
            }
          } else{
            MSKsolstae solsta;
            int j;

            MSK_getsolsta(task, MSK_SOL_ITR, &solsta);

            switch (solsta)
            {
              case MSK_SOL_STA_OPTIMAL:
                MSK_getxx(task,
                          MSK_SOL_ITR,    /* Request the interior solution. */
                          soln.data());
                MSK_getprimalobj(task, MSK_SOL_ITR, &soln_cost);
                break;

              case MSK_SOL_STA_DUAL_INFEAS_CER:
              case MSK_SOL_STA_PRIM_INFEAS_CER:
                if (verbose) {
                  printf("Primal or dual infeasibility certificate found.\n");
                }
                break;

              case MSK_SOL_STA_UNKNOWN:
                if (verbose) {
                  printf("The status of the solution could not be determined. Termination code: %d.\n", trmcode);
                }
                break;

              default:
                if (verbose) {
                  printf("Other solution status.");
                }
                break;
            }
          }
        }
        else
        {
          printf("Error while optimizing.\n");
        }
      }

      if (r != MSK_RES_OK)
      {
        /* In case of an error print error code and description. */
        char symname[MSK_MAX_STR_LEN];
        char desc[MSK_MAX_STR_LEN];

        printf("An error occurred while optimizing.\n");
        MSK_getcodedesc(r,
                        symname,
                        desc);
        printf("Error %s - '%s'\n", symname, desc);
      }
    }

    if (!std::isinf(soln_cost)) {
      double prstatus;
      r = MSK_getdouinf(task, MSK_DINF_INTPNT_OPT_STATUS, &prstatus);
      if (r == MSK_RES_OK && prstatus < -0.9) {
        std::cout << "Mosek prstatus " << prstatus << std::endl;
        soln_cost = std::numeric_limits<double>::infinity();
      }
    }

    MSK_deletetask(&task);
  }
  MSK_deleteenv(&env);

  return soln_cost;
}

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
                        bool verbose, double time_limit) {
  // Dummy variables, not populated when solving continuous problems
  VectorXl int_idx = -VectorXl::Ones(1);
  Vector1d cost_lb;
  return mosek_solve_misocp(soln, 
                            timing_info,
                            soln_lb,
                            soln_ub,
                            hessian_rows,
                            hessian_cols,
                            hessian_vals,
                            gradient,
                            linear_constraint_rows,
                            linear_constraint_cols,
                            linear_constraint_vals,
                            linear_constraint_lb,
                            linear_constraint_ub,
                            soc_rows,
                            soc_cols,
                            soc_vals,
                            soc_bias,
                            cone_sizes,
                            verbose, 
                            int_idx, \
                            time_limit, cost_lb);
}
