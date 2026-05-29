#ifndef SIGNAL_H
#define SIGNAL_H
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#define signal_length 280
#define process_length 280
#define frecuency 4      /* reference sampling frequency [Hz] */
#define scale 256

/* ---------------------------------------------------------------------------
 * Fixed-point format
 * ---------------------------------------------------------------------------
 * The matrix A = I + lambda^2 * D2^T D2 and its LU factors are stored in
 * Q_SCALE fixed-point (value * 2^Q_SCALE), as 64-bit integers (see fxp_t in
 * decomposeEdaFromMaster).  Q_SCALE = 20 gives ~6 decimal digits of fractional
 * precision, enough to keep the (ill-conditioned, kappa ~ lambda^2) solve
 * accurate for lambda up to LAMBDA_MAX.  The solve additionally carries the
 * right-hand side / solution with extra fractional bits (see B_FRAC); both are
 * required — raising Q_SCALE alone is not sufficient.
 * ------------------------------------------------------------------------- */
#define Q_SCALE 20
/* int64 literal: on RV32 `long` is 32-bit, so (1L << 20) would be a 32-bit
   value and any expression that multiplies it (e.g. 6*ONE_Q feeding the
   factorisation) could truncate.  Force 64-bit. */
#define ONE_Q   ((int64_t)1 << Q_SCALE)

/* ---------------------------------------------------------------------------
 * Lambda upper bound (LAMBDA_MAX)
 * ---------------------------------------------------------------------------
 * Hard ceiling set by int64 overflow during factorisation: the largest product
 * is 6 * lambda^2 * 2^(2*Q_SCALE) (the lambda_sq * 6*ONE_Q term), which must
 * stay below 2^63.  For Q_SCALE = 20 that gives lambda < 1183; we clamp to a
 * safe round value.  In physical terms (fc ~= 0.128 * Fs / sqrt(lambda)):
 *     fc = 0.05  Hz  -> exact up to Fs ~= 12.5 Hz   (lambda 1024)
 *     fc = 0.128 Hz  -> exact up to Fs ~= 32   Hz   (lambda = Fs^2 = 1024)
 * Above the clamp the cutoff drifts upward (the solve stays stable, just less
 * smoothing than requested).
 * ------------------------------------------------------------------------- */
#define LAMBDA_MAX 1024

/* ---------------------------------------------------------------------------
 * Runtime lambda computation
 * ---------------------------------------------------------------------------
 * The Whittaker-Eilers smoother uses 2nd-order differences, so the discrete
 * penalty scales as (Fs_current / Fs_ref)^2 relative to the reference rate.
 * To keep the same *physical* tonic/phasic separation at any Fs, call this
 * before EDA_build_A_and_factorize():
 *
 *   int lam = EDA_lambda_for_fs(lambda_ref, current_Fs);
 *   EDA_build_A_and_factorize(lam);
 *
 * lambda_ref: desired smoothing strength at Fs = frecuency (4 Hz).
 *             105 -> fc ~= 0.05  Hz (conventional EDA tonic/phasic split);
 *              16 -> fc ~= 0.128 Hz and makes lambda_eff = Fs^2 exactly.
 * Fs_current: actual sensor sampling rate [Hz].
 * Returns:    integer lambda, clamped to [1, LAMBDA_MAX].
 * ------------------------------------------------------------------------- */
static inline int EDA_lambda_for_fs(int lambda_ref, int Fs_current) {
    /* lambda_eff = lambda_ref * (Fs_current / frecuency)^2                 */
    /* int64_t intermediate (NOT long: long is 32-bit on RV32) so a high Fs */
    /* cannot overflow the lambda_ref*Fs*Fs product; division last.         */
    int64_t lam = (int64_t)lambda_ref * Fs_current * Fs_current
                  / ((int64_t)frecuency * frecuency);
    if (lam < 1)          lam = 1;
    if (lam > LAMBDA_MAX) lam = LAMBDA_MAX;
    return (int)lam;
}
extern double signal_decimal[signal_length];
extern int signal[signal_length];
void scale_signal();
#endif

