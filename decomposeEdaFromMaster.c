#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "decomposeEdaFromMaster.h"

/* ===========================================================================
 * Fixed-point precision notes
 * ===========================================================================
 * The matrix A = I + lambda^2 D2^T D2 is symmetric positive definite but
 * ill-conditioned: kappa(A) grows like lambda^2.  Two precision knobs are
 * needed to keep the integer solve accurate as lambda grows (verified against
 * a float64 reference in _fxp_study.py):
 *
 *   Q_SCALE  (signal_EDA_shift.h, =20) : fractional bits of the matrix / LU
 *            factors.  Stored as 64-bit fxp_t to avoid overflow.
 *   B_FRAC   (below, =8)               : EXTRA fractional bits carried on the
 *            right-hand side b and the solution x inside the solve.  Without
 *            this, b/x keep only the input's scale-256 resolution and the
 *            solve flattens at moderate lambda even if Q_SCALE is huge.
 *
 * With Q_SCALE=20 + B_FRAC=8 (int64) the solve is accurate (max err < 0.1 uS)
 * up to lambda ~ 1024 (= LAMBDA_MAX), i.e. fc=0.05 Hz to Fs~12.5 Hz, or the
 * lambda=Fs^2 (fc=0.128 Hz) law to Fs=32 Hz.  Above ~1183 the factorisation
 * products overflow int64 — hence the LAMBDA_MAX clamp.
 *
 * On RV32 (no FPU) int64 mul/div are software-emulated, but the factorisation
 * is one-time and the solve is O(N); cost is negligible at EDA sample rates.
 * ========================================================================= */
#define B_FRAC 8                 /* extra fractional bits on b / x in the solve */

/* lambda_sq is set once by EDA_build_A_and_factorize() and reused by
   EDA_AdjustMasterMatrix() so both functions stay in sync at runtime. */
static fxp_t g_lambda_sq = ONE_Q; /* default: lambda=1 (1.0 * 1.0 = 1.0) */

fxp_t shift_mul5(fxp_t A_Q, fxp_t B_Q) {
    /* Q-format multiply: (A * B) >> Q_SCALE, with 64-bit operands.
       Arithmetic right shift (floor) matches the reference emulation. */
    return (A_Q * B_Q) >> Q_SCALE;
}

fxp_t shift_div5(fxp_t num, fxp_t den) {
    /* A is symmetric positive definite, so every pivot (den) is strictly > 0;
       a zero divisor would mean a logic/memory bug upstream.  We return 0
       defensively to keep the bare-metal solve from trapping, rather than
       silently masking a real fault — callers in a debug build may prefer to
       assert(den != 0) here. */
    if (den == 0) return 0;
    /* Exact Q-format divide: (num << Q_SCALE) / den, truncating toward zero
       (C integer division).  Used in the one-time factorisation and the solve.
       num << Q_SCALE must fit int64 — guaranteed for lambda <= LAMBDA_MAX. */
    return (num << Q_SCALE) / den;
}

// Matriz Triangular Superior U
fxp_t EDA_U_diag0[signal_length];
fxp_t EDA_U_diag1[signal_length - 1];
fxp_t EDA_U_diag2[signal_length - 2];

// Multiplicadores de la Matriz Inferior L
fxp_t EDA_L_mult_1[signal_length - 1]; // Diagonal -1
fxp_t EDA_L_mult_2[signal_length - 2]; // Diagonal -2

fxp_t tmp_U0[signal_length];
fxp_t tmp_U1[signal_length - 1];
fxp_t tmp_U2[signal_length - 2];
fxp_t tmp_L1[signal_length - 1];
fxp_t tmp_L2[signal_length - 2];


// esto se hace una vez y ya se queda almacenado mientras el sistema esté en uso
void EDA_build_A_and_factorize(int lambda_val) {
    fxp_t lambda_Q  = (fxp_t)lambda_val * ONE_Q;
    fxp_t lambda_sq = shift_mul5(lambda_Q, lambda_Q);
    g_lambda_sq = lambda_sq;
    int N = signal_length;

    fxp_t diag_1[signal_length];
    fxp_t diag_2[signal_length];

    for (int i = 0; i < N; i++) {
        fxp_t D2tD2_0;
        if (i == 0 || i == N - 1) D2tD2_0 = 1 * ONE_Q;
        else if (i == 1 || i == N - 2) D2tD2_0 = 5 * ONE_Q;
        else D2tD2_0 = 6 * ONE_Q;
        EDA_U_diag0[i] = ONE_Q + shift_mul5(lambda_sq, D2tD2_0);
    }

    for (int i = 0; i < N - 1; i++) {
        fxp_t D2tD2_1;
        if (i == 0 || i == N - 2) D2tD2_1 = -2 * ONE_Q;
        else D2tD2_1 = -4 * ONE_Q;
        EDA_U_diag1[i] = shift_mul5(lambda_sq, D2tD2_1);
        diag_1[i + 1] = EDA_U_diag1[i];
    }

    for (int i = 0; i < N - 2; i++) {
        fxp_t D2tD2_2 = 1 * ONE_Q;
        EDA_U_diag2[i] = shift_mul5(lambda_sq, D2tD2_2);
        diag_2[i + 2] = EDA_U_diag2[i];
    }

    for (int i = 0; i < N - 2; i++) {
        fxp_t pivote = EDA_U_diag0[i];

        fxp_t factor1 = diag_1[i + 1];
        EDA_L_mult_1[i] = shift_div5(factor1, pivote);
        EDA_U_diag0[i + 1] -= shift_mul5(EDA_L_mult_1[i], EDA_U_diag1[i]);
        EDA_U_diag1[i + 1] -= shift_mul5(EDA_L_mult_1[i], EDA_U_diag2[i]);

        fxp_t factor2 = diag_2[i + 2];
        EDA_L_mult_2[i] = shift_div5(factor2, pivote);
        diag_1[i + 2] -= shift_mul5(EDA_L_mult_2[i], EDA_U_diag1[i]);
        EDA_U_diag0[i + 2] -= shift_mul5(EDA_L_mult_2[i], EDA_U_diag2[i]);
    }

    {
        int i = N - 2;
        fxp_t pivote = EDA_U_diag0[i];
        fxp_t factor = diag_1[i + 1];
        EDA_L_mult_1[i] = shift_div5(factor, pivote);
        EDA_U_diag0[i + 1] -= shift_mul5(EDA_L_mult_1[i], EDA_U_diag1[i]);
    }
}
/* -----------------------------------------------------------------------------
 * EDA_AdjustMasterMatrix
 * -----------------------------------------------------------------------------
 * Reuse the precomputed N=signal_length LU factorisation (the "master matrix")
 * for a SHORTER streaming window of length n_target, without re-factorising the
 * whole matrix.
 *
 * Why this is valid (and cheap):
 *   The banded LU without pivoting is *causal* — pivot[i] and the column-i
 *   multipliers L1[i], L2[i] depend only on the leading submatrix A[0..i,0..i].
 *   The shorter problem's matrix A' equals the master A on every entry with both
 *   indices <= n_target-3, so:
 *       rows 0 .. n_target-3   ->  factorisation IDENTICAL to the master (copy).
 *   A' differs from A only in the last two rows (the second-difference boundary):
 *       A'[p2,p2] = 1 + 5*lambda^2     (master interior: 1 + 6*lambda^2)
 *       A'[p2,p1] =    -2*lambda^2     (master interior:    -4*lambda^2)
 *       A'[p1,p1] = 1 + 1*lambda^2     (master interior: 1 + 6*lambda^2)
 *       A'[p2,p3] =    -4*lambda^2     (interior, unchanged)
 *       A'[p1,p3] =     1*lambda^2     (outer band, unchanged)
 *   so only rows p2=n_target-2 and p1=n_target-1 are recomputed below, applying
 *   the SAME elimination updates that the master build applies.  An earlier
 *   version of this function omitted two of those updates (the column-p3 update
 *   into the boundary super-diagonal U1[p2], and into the sub-diagonal feeding
 *   L1[p2]); both are included here.  Verified bit-exact against a direct
 *   factorisation by test_adjust.c.
 * -------------------------------------------------------------------------- */
void EDA_AdjustMasterMatrix(int n_target, const fxp_t mU0[], const fxp_t mU1[], const fxp_t mU2[], const fxp_t mL1[], const fxp_t mL2[]) {
    /* Guard: the boundary recompute below indexes p2-2 = n_target-4, so a
       window shorter than 4 samples would read out of bounds; and a window
       longer than the master is meaningless.  Do nothing on invalid input. */
    if (n_target < 4 || n_target > signal_length) return;

    // Copy the master factorisation; valid as-is for rows 0 .. n_target-3.
    for (int i = 0; i < n_target; i++) {
        tmp_U0[i] = mU0[i];
        if (i < n_target - 1) { tmp_U1[i] = mU1[i]; tmp_L1[i] = mL1[i]; }
        if (i < n_target - 2) { tmp_U2[i] = mU2[i]; tmp_L2[i] = mL2[i]; }
    }

    fxp_t lambda_sq = g_lambda_sq;
    int p3 = n_target - 3;
    int p2 = n_target - 2;
    int p1 = n_target - 1;

    // U2[p3] = A'[p3,p1] = lambda^2 (outer band, never fills in) — already copied.
    tmp_U2[p3] = lambda_sq;

    // Row p2 super-diagonal: A'[p2,p1] = -2*lambda^2, minus the column-p3 update
    //   U1[p2] -= L1[p3] * U2[p3]
    tmp_U1[p2] = -shift_mul5(lambda_sq, 2 * ONE_Q)
                 - shift_mul5(tmp_L1[p3], tmp_U2[p3]);

    // Pivot p2: A'[p2,p2] = 1 + 5*lambda^2, minus column-p3 and column-(p2-2) updates
    fxp_t A_p2_p2 = ONE_Q + shift_mul5(lambda_sq, 5 * ONE_Q);
    tmp_U0[p2] = A_p2_p2
                 - shift_mul5(tmp_L1[p3],     tmp_U1[p3])
                 - shift_mul5(tmp_L2[p2 - 2], tmp_U2[p2 - 2]);

    // Multiplier below pivot p2: numerator A'[p1,p2] = -2*lambda^2, minus the
    //   column-p3 update  diag1[p1] -= L2[p3] * U1[p3]
    fxp_t A_p1_p2 = -shift_mul5(lambda_sq, 2 * ONE_Q)
                    - shift_mul5(tmp_L2[p3], tmp_U1[p3]);
    tmp_L1[p2] = shift_div5(A_p1_p2, tmp_U0[p2]);

    // Pivot p1: A'[p1,p1] = 1 + lambda^2, minus column-p3 and column-p2 updates
    fxp_t A_p1_p1 = ONE_Q + lambda_sq;
    tmp_U0[p1] = A_p1_p1
                 - shift_mul5(tmp_L1[p2], tmp_U1[p2])
                 - shift_mul5(tmp_L2[p3], tmp_U2[p3]);
}

/* Forward / back substitution operate on b and x carried with B_FRAC extra
   fractional bits (caller's responsibility to pre-scale b and post-shift x;
   solve_v5() does this).  The L/U factors remain in plain Q_SCALE format. */
void forward_elimination_v5(int N, fxp_t b[], fxp_t l1[], fxp_t l2[]) {
    for (int i = 0; i < N - 2; i++) {
        b[i + 1] -= shift_mul5(l1[i], b[i]);
        b[i + 2] -= shift_mul5(l2[i], b[i]);
    }
    {
        int i = N - 2;
        b[i + 1] -= shift_mul5(l1[i], b[i]);
    }
}


void back_substitution_v5(int N, fxp_t b[], fxp_t x[], fxp_t u0[], fxp_t u1[], fxp_t u2[]) {

    x[N - 1] = shift_div5(b[N - 1], u0[N - 1]);

    fxp_t term      = shift_mul5(u1[N - 2], x[N - 1]);
    fxp_t numerador = b[N - 2] - term;
    x[N - 2] = shift_div5(numerador, u0[N - 2]);

    for (int i = N - 3; i >= 0; i--) {
        fxp_t sum = 0;
        sum += shift_mul5(u1[i], x[i + 1]);
        sum += shift_mul5(u2[i], x[i + 2]);
        numerador = b[i] - sum;
        x[i] = shift_div5(numerador, u0[i]);
    }
}


/* solve_v5: public entry.  Xeda / Xtonica / Xfasica are plain integers in the
   input scale (scale = 256, i.e. microsiemens * 256).  Internally the solve
   carries B_FRAC extra fractional bits so the ill-conditioned system stays
   accurate; the result is rounded back to the input scale on output. */
void solve_v5(int N, int Xeda[], int Xtonica[], int Xfasica[], fxp_t u0[], fxp_t u1[], fxp_t u2[], fxp_t l1[], fxp_t l2[]) {
    fxp_t b_temp[signal_length];
    fxp_t x_temp[signal_length];
    fxp_t half = (fxp_t)1 << (B_FRAC - 1);   /* round-to-nearest on output */

    for (int i = 0; i < N; i++) {
        b_temp[i] = (fxp_t)Xeda[i] << B_FRAC;
    }

    forward_elimination_v5(N, b_temp, l1, l2);
    back_substitution_v5(N, b_temp, x_temp, u0, u1, u2);

    for (int i = 0; i < N; i++) {
        Xtonica[i] = (int)((x_temp[i] + half) >> B_FRAC);
        Xfasica[i] = Xeda[i] - Xtonica[i];
    }
}
