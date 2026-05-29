#include <stdio.h>
#include "signal_EDA_shift.h"
#include "decomposeEdaFromMaster.h"

static int tonica[signal_length];
static int fasica[signal_length];

extern fxp_t EDA_U_diag0[];
extern fxp_t EDA_U_diag1[];
extern fxp_t EDA_U_diag2[];
extern fxp_t EDA_L_mult_1[];
extern fxp_t EDA_L_mult_2[];

extern fxp_t tmp_U0[];
extern fxp_t tmp_U1[];
extern fxp_t tmp_U2[];
extern fxp_t tmp_L1[];
extern fxp_t tmp_L2[];

/* ===========================================================================
 * Compile-time configuration  (X-HEEP / RISC-V bare-metal friendly: no argv)
 * ===========================================================================
 *   LAMBDA_REF : desired smoothing strength at the reference rate Fs = frecuency.
 *                The effective lambda is derived at startup from the current Fs:
 *                    lambda_eff = LAMBDA_REF * (FS_CURRENT / frecuency)^2
 *                (2nd-order differences => the penalty scales as Fs^2).
 *                Two useful presets, via  fc ~= 0.128 * Fs / sqrt(lambda):
 *                    LAMBDA_REF = 105  -> fc ~= 0.05  Hz  (conventional EDA split)
 *                    LAMBDA_REF =  16  -> fc ~= 0.128 Hz, and makes
 *                                         lambda_eff = Fs^2 exactly (constant fc).
 *
 *   FS_CURRENT : actual sensor sampling rate [Hz].  Defaults to the reference
 *                rate `frecuency` (defined in signal_EDA_shift.h).
 *
 *   Range:  the solve uses 64-bit Q20 fixed point with extra fractional bits on
 *           b/x; EDA_lambda_for_fs() clamps lambda_eff to [1, LAMBDA_MAX=1024].
 *           Accurate (max err < 0.1 uS) up to the clamp, i.e.
 *               fc = 0.05  Hz -> Fs up to ~12.5 Hz
 *               fc = 0.128 Hz -> Fs up to  32   Hz   (lambda = Fs^2)
 *           Above the clamp the cutoff drifts upward (solve stays stable).
 *
 *   Both macros are overridable from the build system / compiler command line,
 *   so the host simulation can sweep parameters WITHOUT changing the source:
 *       gcc -DLAMBDA_REF=4 -DFS_CURRENT=8  ...
 *   On X-HEEP they are fixed at build time; argv is never used.
 *
 *   Output (stdout): CSV, one line per sample:  signal_raw,tonic,phasic
 *       all integers; divide by `scale` (256) to obtain microsiemens.
 *   Diagnostics (stderr): the resolved configuration and lambda_eff.
 *
 *   Streaming on X-HEEP:  EDA_build_A_and_factorize() is called once; then for
 *   each window of length n <= signal_length call EDA_AdjustMasterMatrix(n, ...)
 *   followed by forward_elimination_v5 / back_substitution_v5 on the tmp_*
 *   factors.  This demo instead performs a single full solve over all
 *   signal_length samples (equivalent to AdjustMasterMatrix with n = N), which
 *   is all the bundled test signal needs.
 * ========================================================================= */
#ifndef LAMBDA_REF
#define LAMBDA_REF 105
#endif

#ifndef FS_CURRENT
#define FS_CURRENT frecuency
#endif

int main(void) {
    int lambda_eff = EDA_lambda_for_fs(LAMBDA_REF, FS_CURRENT);

    fprintf(stderr, "# lambda_ref=%d  Fs=%d Hz  Fs_ref=%d Hz  lambda_eff=%d\n",
            LAMBDA_REF, FS_CURRENT, frecuency, lambda_eff);

    scale_signal();
    EDA_build_A_and_factorize(lambda_eff);

    solve_v5(signal_length, signal, tonica, fasica,
             EDA_U_diag0, EDA_U_diag1, EDA_U_diag2,
             EDA_L_mult_1, EDA_L_mult_2);

    /* Emit CSV so the Python simulation script can consume the results. */
    for (int i = 0; i < signal_length; i++) {
        printf("%d,%d,%d\n", signal[i], tonica[i], fasica[i]);
    }
    return 0;
}
