#ifndef DECOMPOSE_EDA_FROM_MASTER_H
#define DECOMPOSE_EDA_FROM_MASTER_H
#include <stdint.h>
#include "signal_EDA_shift.h"

/* Fixed-point storage type for the matrix A and its LU factors.
   64-bit because the diagonal entries reach ~6*lambda^2*ONE_Q and the solve
   products reach ~lambda^2 * 2^(2*Q_SCALE) (see decomposeEdaFromMaster.c). */
typedef int64_t fxp_t;

/* Q-format multiply / divide (operate on fxp_t in Q_SCALE format). */
fxp_t shift_mul5(fxp_t A_Q, fxp_t B_Q);
fxp_t shift_div5(fxp_t num, fxp_t den);

void EDA_build_A_and_factorize(int lambda_val);
void forward_elimination_v5(int N, fxp_t b[], fxp_t l1[], fxp_t l2[]);
void back_substitution_v5(int N, fxp_t b[], fxp_t x[], fxp_t u0[], fxp_t u1[], fxp_t u2[]);
void EDA_AdjustMasterMatrix(int n_target, const fxp_t mU0[], const fxp_t mU1[], const fxp_t mU2[], const fxp_t mL1[], const fxp_t mL2[]);
void solve_v5(int N, int Xeda[], int Xtonica[], int Xfasica[], fxp_t u0[], fxp_t u1[], fxp_t u2[], fxp_t l1[], fxp_t l2[]);

#endif
