/* ---------------------------------------------------------------------------
 * test_adjust.c — verification harness for EDA_AdjustMasterMatrix
 * ---------------------------------------------------------------------------
 * Proves that adjusting the N=signal_length master factorisation down to a
 * shorter window n_target yields EXACTLY the same banded-LU factors (and the
 * same solve) as factorising the n_target matrix directly.
 *
 * Build (host):
 *   gcc -O2 -I. test_adjust.c decomposeEdaFromMaster.c signal_EDA_shift.c \
 *       -o test_adjust.exe -lm
 * ------------------------------------------------------------------------- */
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include "signal_EDA_shift.h"
#include "decomposeEdaFromMaster.h"

/* master factors (filled by EDA_build_A_and_factorize) */
extern fxp_t EDA_U_diag0[];
extern fxp_t EDA_U_diag1[];
extern fxp_t EDA_U_diag2[];
extern fxp_t EDA_L_mult_1[];
extern fxp_t EDA_L_mult_2[];

/* the adjusted (streaming) factors */
extern fxp_t tmp_U0[];
extern fxp_t tmp_U1[];
extern fxp_t tmp_U2[];
extern fxp_t tmp_L1[];
extern fxp_t tmp_L2[];

/* Direct banded LU of A' = I + lambda^2 D2^T D2 for an n-sample window.
 * This mirrors EDA_build_A_and_factorize exactly, but parameterised by n,
 * so it is an independent reference for the n_target problem.            */
static void direct_factorize(int n, fxp_t lambda_sq,
                             fxp_t u0[], fxp_t u1[], fxp_t u2[],
                             fxp_t l1[], fxp_t l2[]) {
    fxp_t diag_1[signal_length];
    fxp_t diag_2[signal_length];

    for (int i = 0; i < n; i++) {
        fxp_t d;
        if (i == 0 || i == n - 1)      d = 1;
        else if (i == 1 || i == n - 2) d = 5;
        else                           d = 6;
        u0[i] = ONE_Q + shift_mul5(lambda_sq, d * ONE_Q);
    }
    for (int i = 0; i < n - 1; i++) {
        fxp_t d = (i == 0 || i == n - 2) ? -2 : -4;
        u1[i] = shift_mul5(lambda_sq, d * ONE_Q);
        diag_1[i + 1] = u1[i];
    }
    for (int i = 0; i < n - 2; i++) {
        u2[i] = shift_mul5(lambda_sq, 1 * ONE_Q);
        diag_2[i + 2] = u2[i];
    }
    for (int i = 0; i < n - 2; i++) {
        fxp_t piv = u0[i];
        l1[i] = shift_div5(diag_1[i + 1], piv);
        u0[i + 1] -= shift_mul5(l1[i], u1[i]);
        u1[i + 1] -= shift_mul5(l1[i], u2[i]);
        l2[i] = shift_div5(diag_2[i + 2], piv);
        diag_1[i + 2] -= shift_mul5(l2[i], u1[i]);
        u0[i + 2] -= shift_mul5(l2[i], u2[i]);
    }
    {
        int i = n - 2;
        fxp_t piv = u0[i];
        l1[i] = shift_div5(diag_1[i + 1], piv);
        u0[i + 1] -= shift_mul5(l1[i], u1[i]);
    }
}

static fxp_t cmp_arr(const char *name, const fxp_t a[], const fxp_t b[], int len) {
    fxp_t worst = 0; int idx = -1;
    for (int i = 0; i < len; i++) {
        fxp_t d = a[i] - b[i];
        if (d < 0) d = -d;
        if (d > worst) { worst = d; idx = i; }
    }
    printf("    %-6s len=%-4d  max|diff|=%-8" PRId64 " %s\n",
           name, len, worst, worst == 0 ? "OK" : "MISMATCH");
    if (worst != 0)
        printf("           first/worst at i=%d : adjust=%" PRId64 "  direct=%" PRId64 "\n",
               idx, a[idx], b[idx]);
    return worst;
}

int main(void) {
    const int lambdas[]   = {1, 4, 16, 64, 105, 419, 1024};
    const int n_targets[] = {50, 100, 150, 200, 279, signal_length};
    int n_lam = sizeof(lambdas) / sizeof(lambdas[0]);
    int n_nt  = sizeof(n_targets) / sizeof(n_targets[0]);

    fxp_t du0[signal_length], du1[signal_length], du2[signal_length];
    fxp_t dl1[signal_length], dl2[signal_length];

    fxp_t total_fail = 0;

    for (int li = 0; li < n_lam; li++) {
        int lam = lambdas[li];
        fxp_t lambda_sq = shift_mul5((fxp_t)lam * ONE_Q, (fxp_t)lam * ONE_Q);

        printf("lambda=%d  (lambda_sq=%" PRId64 ")\n", lam, lambda_sq);

        for (int ni = 0; ni < n_nt; ni++) {
            int n = n_targets[ni];

            EDA_build_A_and_factorize(lam);   // master at N=signal_length
            EDA_AdjustMasterMatrix(n, EDA_U_diag0, EDA_U_diag1, EDA_U_diag2,
                                      EDA_L_mult_1, EDA_L_mult_2);

            direct_factorize(n, lambda_sq, du0, du1, du2, dl1, dl2);

            printf("  n_target=%d\n", n);
            fxp_t f = 0;
            f += cmp_arr("U0", tmp_U0, du0, n);
            f += cmp_arr("U1", tmp_U1, du1, n - 1);
            f += cmp_arr("U2", tmp_U2, du2, n - 2);
            f += cmp_arr("L1", tmp_L1, dl1, n - 1);
            f += cmp_arr("L2", tmp_L2, dl2, n - 2);

            /* end-to-end solve check: solve A' x = b (b = first n samples)
               using adjusted factors vs direct factors.  Same b scaling on
               both sides, so the comparison validates factor equivalence. */
            fxp_t ba[signal_length], bd[signal_length];
            fxp_t xa[signal_length], xd[signal_length];
            scale_signal();
            for (int i = 0; i < n; i++) { ba[i] = signal[i]; bd[i] = signal[i]; }

            forward_elimination_v5(n, ba, tmp_L1, tmp_L2);
            back_substitution_v5(n, ba, xa, tmp_U0, tmp_U1, tmp_U2);

            forward_elimination_v5(n, bd, dl1, dl2);
            back_substitution_v5(n, bd, xd, du0, du1, du2);

            fxp_t worst = 0; int idx = -1;
            for (int i = 0; i < n; i++) {
                fxp_t d = xa[i] - xd[i]; if (d < 0) d = -d;
                if (d > worst) { worst = d; idx = i; }
            }
            printf("    solve  len=%-4d  max|diff|=%-8" PRId64 " %s\n",
                   n, worst, worst == 0 ? "OK" : "MISMATCH");
            if (worst != 0)
                printf("           worst at i=%d : adjust=%" PRId64 "  direct=%" PRId64 "\n",
                       idx, xa[idx], xd[idx]);
            f += worst;

            total_fail += f;
        }
        printf("\n");
    }

    printf("==================================================\n");
    printf("RESULT: %s\n", total_fail == 0 ? "ALL PASS" : "FAILURES PRESENT");
    return total_fail == 0 ? 0 : 1;
}
