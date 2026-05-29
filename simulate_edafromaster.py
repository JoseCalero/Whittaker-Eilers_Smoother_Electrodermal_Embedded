#!/usr/bin/env python3
"""
EDAFROMASTER Simulation Script
================================
Demonstrates runtime lambda computation from Fs for the Whittaker-Eilers
EDA tonic/phasic decomposition used in EDAFROMASTER.

Signal: 280-sample EDA segment at Fs_ref = 4 Hz  (signal_EDA_shift.c)
Algorithm: Whittaker-Eilers smoother, 2nd-order penalised differences

Core idea
---------
The physical smoothing bandwidth of the Whittaker-Eilers penalty depends on
BOTH lambda and the sampling rate Fs.  To keep the same tonic/phasic
separation quality when Fs changes (adaptive sensing, different hardware
configurations), lambda must be adjusted automatically:

    lambda_eff = lambda_ref * (Fs / Fs_ref)^2

This is implemented as EDA_lambda_for_fs() in signal_EDA_shift.h.
The C binary (main.c) accepts (lambda_ref, Fs) and calls this function
at startup — lambda is never hard-coded.

Demos
-----
  1  Lambda sweep            Python float64 reference.  Fs = 4 Hz fixed.
                             Shows the effect of different lambda values on
                             tonic (SCL) and phasic (SCR) separation.

  2  Runtime lambda from Fs  Python float64 reference.  lambda_ref = 105 (app default).
                             For Fs in {1, 2, 4, 8, 16} Hz the signal is
                             resampled and lambda_eff is computed automatically.
                             All plots share the same physical time axis so you
                             can see that the decomposition quality is equivalent
                             across sampling rates.

  3  C fixed-point           Recompiles the C app per Fs (the app takes no argv;
                             LAMBDA_REF / FS_CURRENT are compile-time #defines,
                             overridden via -D).  The C code computes lambda_eff
                             = EDA_lambda_for_fs(LAMBDA_REF, FS_CURRENT), prints
                             it to stderr, then runs the Q20 fixed-point solve.
                             Overlays C Q20 result against Python float64.

  4  Frequency response      Analytical |H_SCL(f)| = 1/(1 + 16·λ²·sin⁴(π·f/fs)),
                             the implied -3 dB cutoff fc ≈ 0.128·fs/√λ, and the
                             int64/Q20 ceiling (λ ≤ 1024): fc = 0.05 Hz holds to
                             Fs ≈ 12.5 Hz, the λ=fs² law to Fs = 32 Hz.

Usage
-----
    python simulate_edafromaster.py                     # all demos
    python simulate_edafromaster.py --save              # save PNGs
    python simulate_edafromaster.py --lambda-sweep      # Demo 1 only
    python simulate_edafromaster.py --freq-sweep        # Demo 2 only
    python simulate_edafromaster.py --c-compare         # Demo 3 only (needs gcc)
    python simulate_edafromaster.py --freq-response     # Demo 4 only
    python simulate_edafromaster.py --lambda-ref 4 --fs 8   # single Python run

C application (X-HEEP / bare-metal):  no argv.  Build defaults are
    LAMBDA_REF = 105  (fc ≈ 0.05 Hz at Fs = 4 Hz),  FS_CURRENT = frecuency.
Override at build time:  gcc -DLAMBDA_REF=4 -DFS_CURRENT=8 ...

Notes on the Q20 / int64 arithmetic (C backend)
------------------------------------------------
The matrix, its LU factors and the solve all use 64-bit Q20 fixed point, and
the solve carries the b/x vectors with 8 extra fractional bits (B_FRAC).  Both
are required: A is ill-conditioned (kappa ~ lambda^2), and raising Q_SCALE
alone is not enough — the integer b/x resolution is the co-bottleneck.
The hard limit is int64 overflow in the factorisation:
    largest product ~ 6*lambda^2 * 2^(2*Q_SCALE) < 2^63  =>  lambda < 1183.
EDA_lambda_for_fs() clamps the result to [1, 1024].  Verified vs float64:
max err < 0.1 uS up to the clamp -> fc = 0.05 Hz to Fs ~= 12.5 Hz, and the
lambda = fs^2 (fc = 0.128 Hz) law to Fs = 32 Hz.

EDA_AdjustMasterMatrix (streaming): reuses the master factorisation for a
shorter window; verified bit-exact against a direct factorisation by
test_adjust.c (build: gcc -O2 -I. test_adjust.c decomposeEdaFromMaster.c
signal_EDA_shift.c -o test_adjust.exe -lm).

Requirements
------------
    pip install numpy scipy matplotlib
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# On Windows the default console encoding is cp1252 which cannot represent
# Greek letters used in plot labels (λ).  Reconfigure stdout/stderr to UTF-8
# once so the rest of the script can use Unicode freely.
for _stream_name in ("stdout", "stderr"):
    _s = getattr(sys, _stream_name)
    if hasattr(_s, "buffer") and getattr(_s, "encoding", "utf-8").lower() not in ("utf-8", "utf8"):
        setattr(sys, _stream_name,
                io.TextIOWrapper(_s.buffer, encoding="utf-8", errors="replace", line_buffering=True))

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Signal data  (signal_EDA_shift.c :: signal_decimal[], 280 samples @ 4 Hz)
# ---------------------------------------------------------------------------
SIGNAL_DECIMAL: np.ndarray = np.array([
    1.1383, 1.1254, 1.0114, 1.0332, 0.93581, 0.93571, 0.96262, 0.93443,
    0.96774, 1.0946,  1.1753,  1.2279,  1.265,   1.2855,  1.2983,  1.3047,
    1.2919,  1.2689,  1.2535,  1.2317,  1.2086,  1.1907,  1.1766,  1.1689,
    1.1548,  1.1433,  1.1343,  1.1253,  1.1215,  1.1215,  1.1202,  1.1177,
    1.1164,  1.11,    1.1048,  1.0997,  1.0946,  1.092,   1.0946,  1.0895,
    1.0869,  1.0831,  1.0779,  1.0741,  1.0677,  1.0638,  1.0677,  1.0408,
    1.0177,  0.99209, 0.99209, 1.0062,  1.0357,  1.0562,  1.0843,  1.11,
    1.1394,  1.1676,  1.1958,  1.2112,  1.2125,  1.2227,  1.2291,  1.233,
    1.2496,  1.2612,  1.2676,  1.2701,  1.2753,  1.2778,  1.2829,  1.2842,
    1.2881,  1.2919,  1.2945,  1.2945,  1.2958,  1.3022,  1.3047,  1.306,
    1.306,   1.306,   1.306,   1.3047,  1.3047,  1.3034,  1.3034,  1.3034,
    1.3022,  1.3022,  1.3034,  1.3034,  1.3022,  1.3034,  1.3022,  1.3009,
    1.2996,  1.3009,  1.3009,  1.2983,  1.2996,  1.3009,  1.3022,  1.3034,
    1.3034,  1.3022,  1.3034,  1.3047,  1.306,   1.3086,  1.3111,  1.3111,
    1.3099,  1.3099,  1.3086,  1.3073,  1.306,   1.3034,  1.2996,  1.2996,
    1.297,   1.2958,  1.2932,  1.2932,  1.2906,  1.2906,  1.2894,  1.2881,
    1.2894,  1.2894,  1.2881,  1.2881,  1.2868,  1.2894,  1.2906,  1.2894,
    1.2906,  1.2894,  1.2881,  1.2868,  1.2855,  1.2919,  1.2894,  1.2906,
    1.2945,  1.2894,  1.2945,  1.2996,  1.306,   1.3111,  1.3099,  1.3163,
    1.3137,  1.315,   1.3111,  1.3086,  1.3034,  1.3009,  1.2983,  1.2996,
    1.3047,  1.2894,  1.2842,  1.2817,  1.2791,  1.2868,  1.2855,  1.2778,
    1.2612,  1.2573,  1.2586,  1.2612,  1.2599,  1.2586,  1.2573,  1.2586,
    1.2496,  1.2458,  1.3073,  1.3022,  1.6161,  1.5483,  1.31,    1.2856,
    1.3061,  1.3061,  1.2971,  1.2843,  1.2792,  1.2728,  1.2677,  1.2638,
    1.2574,  1.2587,  1.2613,  1.2613,  1.2561,  1.2549,  1.2497,  1.2472,
    1.2792,  1.2984,  1.3189,  1.2971,  1.2856,  1.2741,  1.2638,  1.2203,
    1.1793,  1.1729,  1.1498,  1.1421,  1.1511,  1.1652,  1.1895,  1.1959,
    1.2139,  1.2267,  1.2625,  1.2766,  1.2792,  1.3228,  1.2946,  1.292,
    1.2933,  1.2971,  1.2587,  1.2318,  1.1998,  1.1575,  1.1101,  1.0973,
    1.0729,  1.078,   1.0768,  1.0729,  1.0524,  1.0293,  1.0319,  1.0319,
    1.0268,  1.0255,  1.0229,  1.014,   1.0076,  1.0024,  0.9909,  0.98706,
    0.99218, 0.99731, 0.9845,  0.97168, 0.95759, 0.95503, 0.93837, 0.95877,
    0.96262, 0.95877, 0.94724, 0.9434,  0.93699, 0.93058, 0.93443, 0.94596,
    0.95621, 0.96646, 0.97415, 0.98055, 1.0177,  1.0869,  1.1574,  1.1638,
    1.1587,  1.1587,  1.1587,  1.1266,  1.1535,  1.1446,  1.1394,  1.1318,
], dtype=np.float64)

# Matches signal_EDA_shift.h: #define frecuency 4
FS_REF: int = 4
# Matches signal_EDA_shift.h: #define scale 256
C_SCALE: int = 256


# ---------------------------------------------------------------------------
# Core algorithm  (float64 reference — mirrors the Q20/int64 C implementation)
# ---------------------------------------------------------------------------

def whittaker_eilers(y: np.ndarray, lam: float,
                     order: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Whittaker-Eilers smoother.  Returns (tonic, phasic)."""
    n = len(y)
    D = np.diff(np.eye(n), n=order, axis=0)
    tonic = np.linalg.solve(np.eye(n) + lam ** 2 * (D.T @ D), y)
    return tonic, y - tonic


def lambda_for_fs(lambda_ref: float, fs_ref: float,
                  fs: float, order: int = 2) -> float:
    """Python equivalent of EDA_lambda_for_fs() in signal_EDA_shift.h.

    lambda_eff = lambda_ref * (fs / fs_ref)^order
    For 2nd-order differences (order=2): doubling Fs multiplies lambda by 4.
    """
    return lambda_ref * (fs / fs_ref) ** order


def lambda_for_fs_int(lambda_ref: int, fs_ref: int,
                      fs: int) -> int:
    """Integer version — matches the C implementation exactly.

    C code: lam = lambda_ref * Fs * Fs / (frecuency * frecuency)
            if (lam < 1) lam = 1;  if (lam > LAMBDA_MAX) lam = LAMBDA_MAX;
    LAMBDA_MAX = 1024 (int64 Q20 overflow ceiling; see signal_EDA_shift.h).
    """
    lam = lambda_ref * fs * fs // (fs_ref * fs_ref)
    return max(1, min(1024, lam))


# ---------------------------------------------------------------------------
# Demo 1 — Lambda sweep at fixed Fs
# ---------------------------------------------------------------------------

def demo_lambda_sweep(signal: np.ndarray, fs: float,
                      lambdas: List[float],
                      save_path: Optional[str] = None) -> None:
    t = np.arange(len(signal)) / fs
    n = len(lambdas)
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.8 * n), sharex=True)
    fig.suptitle(
        f"EDAFROMASTER – Demo 1: Lambda sweep  "
        f"(Fs = {fs} Hz, N = {len(signal)} samples)",
        fontsize=12, weight="bold")

    for row, lam in enumerate(lambdas):
        tonic, phasic = whittaker_eilers(signal, lam)
        ax_t, ax_p = axes[row, 0], axes[row, 1]

        ax_t.plot(t, signal, color="#bbbbbb", lw=0.8, label="EDA raw")
        ax_t.plot(t, tonic,  color="#1f77b4", lw=1.8, label=f"Tonic  (λ={lam})")
        ax_t.set_ylabel("µS")
        ax_t.legend(fontsize=8, loc="upper right")
        ax_t.set_title(f"λ = {lam}  →  Tonic (SCL)", fontsize=9)

        ax_p.plot(t, phasic, color="#d62728", lw=1.0, label=f"Phasic (λ={lam})")
        ax_p.axhline(0, color="k", lw=0.6, ls="--")
        ax_p.set_ylabel("µS")
        ax_p.legend(fontsize=8, loc="upper right")
        ax_p.set_title(f"λ = {lam}  →  Phasic (SCRs)", fontsize=9)

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150); print(f"  Saved: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Demo 2 — Runtime lambda from Fs  (Python float64 reference)
# ---------------------------------------------------------------------------

def demo_runtime_lambda(signal_ref: np.ndarray, fs_ref: float,
                        lambda_ref: float, target_fs_list: List[float],
                        save_path: Optional[str] = None) -> None:
    """For each Fs, resample the signal and compute lambda_eff automatically.

    This is the Python float64 reference for EDA_lambda_for_fs().
    All results are plotted on the same physical time axis so that the
    decomposition quality can be directly compared across sampling rates.
    """
    t_ref = np.arange(len(signal_ref)) / fs_ref
    t_end = t_ref[-1]
    n = len(target_fs_list)
    colors = plt.cm.tab10(np.linspace(0, 1, n))

    fig, axes = plt.subplots(n, 2, figsize=(14, 2.8 * n), sharex=True)
    fig.suptitle(
        f"EDAFROMASTER – Demo 2: Runtime lambda from Fs\n"
        f"(λ_ref = {lambda_ref} @ Fs_ref = {fs_ref} Hz  "
        f"→  λ_eff = λ_ref × (Fs / Fs_ref)²)",
        fontsize=11, weight="bold")

    for row, fs in enumerate(target_fs_list):
        n_s   = int(round(t_end * fs)) + 1
        t_new = np.linspace(0, t_end, n_s)
        sig   = np.interp(t_new, t_ref, signal_ref)

        lam_f = lambda_for_fs(lambda_ref, fs_ref, fs)          # float
        lam_i = lambda_for_fs_int(int(lambda_ref), int(fs_ref), int(fs))  # int (C)

        tonic, phasic = whittaker_eilers(sig, lam_f)
        c = colors[row]
        ax_t, ax_p = axes[row, 0], axes[row, 1]

        ax_t.plot(t_new, sig,   color="#cccccc", lw=0.7, label="EDA")
        ax_t.plot(t_new, tonic, color=c, lw=1.8,
                  label=f"Tonic  Fs={fs} Hz, λ_eff={lam_f:.3g} (C int: {lam_i})")
        ax_t.set_ylabel("µS")
        ax_t.legend(fontsize=8, loc="upper right")
        ax_t.set_title(
            f"Fs = {int(fs)} Hz,  N = {n_s},  "
            f"λ_eff = {lam_f:.3g}  [C uses {lam_i}]", fontsize=9)

        ax_p.plot(t_new, phasic, color=c, lw=1.0,
                  label=f"Phasic  Fs={fs} Hz")
        ax_p.axhline(0, color="k", lw=0.6, ls="--")
        ax_p.set_ylabel("µS")
        ax_p.legend(fontsize=8, loc="upper right")
        ax_p.set_title("Phasic (SCRs)", fontsize=9)

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150); print(f"  Saved: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Demo 3 — C Q20 fixed-point: EDA_lambda_for_fs() in action
# ---------------------------------------------------------------------------

def _find_gcc() -> Optional[str]:
    """Try common locations for gcc, including MSYS2 ucrt64."""
    candidates = ["gcc",
                  r"C:\msys64\ucrt64\bin\gcc.exe",
                  r"C:\msys64\mingw64\bin\gcc.exe",
                  r"C:\msys2\ucrt64\bin\gcc.exe"]
    for gcc in candidates:
        try:
            r = subprocess.run([gcc, "--version"], capture_output=True)
            if r.returncode == 0:
                return gcc
        except FileNotFoundError:
            pass
    return None


def _env_with_ucrt() -> dict:
    """Return an env dict with the MSYS2 ucrt64 bin dir on PATH (for gcc DLLs)."""
    import os
    env = os.environ.copy()
    ucrt = r"C:\msys64\ucrt64\bin"
    if ucrt not in env.get("PATH", ""):
        env["PATH"] = ucrt + ";" + env.get("PATH", "")
    return env


def _compile_c(src_dir: Path, binary: Path, gcc: str,
               lambda_ref: Optional[int] = None,
               fs: Optional[int] = None) -> bool:
    """Compile the EDAFROMASTER app.

    The app takes NO command-line arguments (X-HEEP / bare-metal friendly):
    LAMBDA_REF and FS_CURRENT are compile-time #defines.  To sweep parameters
    from the host we recompile, overriding the defines via -D flags.  When
    lambda_ref / fs are None the source defaults (LAMBDA_REF=105, FS=frecuency)
    are used.
    """
    sources = [str(src_dir / f)
               for f in ("main.c", "decomposeEdaFromMaster.c", "signal_EDA_shift.c")]
    defines = []
    if lambda_ref is not None:
        defines.append(f"-DLAMBDA_REF={lambda_ref}")
    if fs is not None:
        defines.append(f"-DFS_CURRENT={fs}")
    cmd = ([gcc, "-O2", f"-I{src_dir}"] + defines
           + ["-o", str(binary)] + sources + ["-lm"])
    r = subprocess.run(cmd, capture_output=True, text=True, env=_env_with_ucrt())
    if r.returncode != 0:
        print(f"  gcc error:\n{r.stderr.strip()}")
        return False
    return True


def _run_c(binary: Path) -> Tuple[Optional[np.ndarray], int]:
    """Run the (already compiled) C binary; return (data_µS, lambda_eff_used).

    data_µS: float array shape (N, 3) — columns: [eda, tonic, phasic] in µS.
    lambda_eff_used: the integer lambda the C code actually used (from stderr).
    The binary takes no arguments — its lambda_ref / Fs were baked in at compile
    time via -DLAMBDA_REF / -DFS_CURRENT.
    """
    r = subprocess.run([str(binary)], capture_output=True, text=True,
                       env=_env_with_ucrt())
    if r.returncode != 0:
        print(f"  C binary error: {r.stderr.strip()}")
        return None, -1

    # Parse lambda_eff from stderr: "# lambda_ref=4  Fs=8 Hz  ...  lambda_eff=16"
    lam_eff = -1
    for line in r.stderr.splitlines():
        if "lambda_eff=" in line:
            try:
                lam_eff = int(line.split("lambda_eff=")[-1].strip())
            except ValueError:
                pass

    rows = []
    for line in r.stdout.strip().splitlines():
        parts = line.split(",")
        if len(parts) == 3:
            rows.append([int(p) for p in parts])
    if not rows:
        return None, lam_eff

    arr = np.array(rows, dtype=np.float64) / C_SCALE   # convert to µS
    return arr, lam_eff


def demo_c_runtime_lambda(signal: np.ndarray, fs_ref: float,
                          lambda_ref: int, target_fs_list: List[int],
                          src_dir: Path,
                          save_path: Optional[str] = None) -> None:
    """Recompile the C app for each Fs (same lambda_ref) and overlay results.

    The app takes no arguments: lambda_ref and Fs are compile-time #defines, so
    each Fs requires a recompile with -DLAMBDA_REF / -DFS_CURRENT.  The C code
    computes lambda_eff = EDA_lambda_for_fs(LAMBDA_REF, FS_CURRENT) at startup
    and prints it to stderr.  This demo overlays the C Q20 result against the
    Python float64 reference using the same lambda_eff for each Fs.
    """
    gcc = _find_gcc()
    if gcc is None:
        print("  gcc not found — skipping Demo 3.")
        return

    binary = src_dir / ("edafromaster_sim.exe" if sys.platform == "win32"
                        else "edafromaster_sim")
    print(f"  Compiling with: {gcc}  (one build per Fs, via -D defines)")

    n = len(target_fs_list)
    colors = plt.cm.tab10(np.linspace(0, 1, n))
    t_ref = np.arange(len(signal)) / fs_ref
    t_end = t_ref[-1]

    fig, axes = plt.subplots(n, 2, figsize=(14, 3.0 * n), sharex=False)
    if n == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(
        f"EDAFROMASTER – Demo 3: C Q20 fixed-point NUMERICAL validation across λ_eff\n"
        f"(λ_ref = {lambda_ref}; C computes λ_eff = λ_ref × (Fs/Fs_ref)² then solves the SAME "
        f"280-sample signal — this checks arithmetic vs float64, not variable-Fs streaming; see Demo 2 for resampling)",
        fontsize=10, weight="bold")

    for row, fs in enumerate(target_fs_list):
        if not _compile_c(src_dir, binary, gcc, lambda_ref=lambda_ref, fs=fs):
            print(f"  Skipping Fs={fs} (compile failed).")
            continue
        c_arr, lam_eff_c = _run_c(binary)
        lam_eff_f = lambda_for_fs(lambda_ref, fs_ref, fs)   # float reference

        # Python reference on the original 280-sample signal, using the same
        # integer lambda_eff the C code computed
        tonic_py, phasic_py = whittaker_eilers(signal, lam_eff_c
                                               if lam_eff_c > 0 else lam_eff_f)
        t_py = t_ref

        c = colors[row]
        ax_t, ax_p = axes[row, 0], axes[row, 1]

        ax_t.plot(t_py, signal,   color="#cccccc", lw=0.8, label="EDA raw")
        ax_t.plot(t_py, tonic_py, color="#1f77b4", lw=2.0,
                  label=f"Python float  λ_eff={lam_eff_c}")
        if c_arr is not None:
            n_c = len(c_arr)
            t_c = np.arange(n_c) / fs_ref       # C signal is always at Fs_ref
            err = float(np.abs(c_arr[:, 1] - tonic_py[:n_c]).mean())
            ax_t.plot(t_c, c_arr[:, 1], color=c, lw=1.4, ls="--",
                      label=f"C Q20  λ_eff={lam_eff_c}  (mean_err={err:.4f} µS)")
        ax_t.set_ylabel("µS")
        ax_t.legend(fontsize=8)
        ax_t.set_title(
            f"Fs = {fs} Hz  →  λ_eff = {lam_eff_c}  "
            f"[float: {lam_eff_f:.2f}]", fontsize=9)

        ax_p.plot(t_py, phasic_py, color="#1f77b4", lw=1.0,
                  label=f"Python  λ_eff={lam_eff_c}")
        if c_arr is not None:
            ax_p.plot(t_c, c_arr[:, 2], color=c, lw=1.2, ls="--",
                      label=f"C Q20  λ_eff={lam_eff_c}")
        ax_p.axhline(0, color="k", lw=0.6, ls="--")
        ax_p.set_ylabel("µS")
        ax_p.set_xlabel("Time (s)")
        ax_p.legend(fontsize=8)
        ax_p.set_title("Phasic (SCRs)", fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150); print(f"  Saved: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Demo 4 — Frequency-response analysis and the lambda ceiling
# ---------------------------------------------------------------------------
# The Whittaker-Eilers SCL smoother is shift-invariant with transfer function:
#
#   H_SCL(f) = 1 / (1 + 16 * lambda^2 * sin^4(pi*f/fs))
#
# The -3 dB cutoff obeys  fc ~= 0.128 * fs / sqrt(lambda).
# To keep fc fixed as fs changes:  lambda = (0.128 * fs / fc)^2  (scales as fs^2).
#
# The C solve uses 64-bit Q20 fixed point and clamps lambda to [1, 1024]
# (int64 factorisation-overflow ceiling).  For fc = 0.05 Hz this stays accurate
# up to fs ~= 12.5 Hz; the lambda=fs^2 (fc=0.128 Hz) law reaches fs = 32 Hz.
# ---------------------------------------------------------------------------

LAMBDA_MAX = 1024      # int64 Q20 factorisation-overflow ceiling (6*lambda^2*2^40 < 2^63)
K_CUTOFF   = 0.128     # empirical constant: fc = K * fs / sqrt(lambda)


def lambda_from_fc(fs: float, fc: float) -> float:
    """Lambda needed to achieve cutoff fc [Hz] at sampling rate fs [Hz]."""
    return (K_CUTOFF * fs / fc) ** 2


def fc_from_lambda(fs: float, lam: float) -> float:
    """Cutoff [Hz] implied by lambda at sampling rate fs [Hz]."""
    return K_CUTOFF * fs / (lam ** 0.5)


def h_scl(f: np.ndarray, fs: float, lam: float) -> np.ndarray:
    """Analytical SCL filter magnitude |H_SCL(f)|."""
    return 1.0 / (1.0 + 16.0 * lam**2 * np.sin(np.pi * f / fs)**4)


def demo_freq_response(fs_ref: float,
                       save_path: Optional[str] = None) -> None:
    """Three-panel frequency-response analysis.

    Panel (a): H_SCL(f) for lambda_ref = 4 (loose example) and lambda_ref = 105
               (app default, physiologically correct fc ≈ 0.05 Hz) at Fs_ref = 4 Hz.
    Panel (b): For each Fs in {1,2,4,8,16} Hz, show the fc that results when
               lambda_eff is computed by EDA_lambda_for_fs(lambda_ref=105, Fs) —
               including clamping at LAMBDA_MAX = 1024.
    Panel (c): Achievable fc vs Fs for lambda_ref in {4, 16, 64, 105}, showing
               the int64/Q20 floor where the clamp engages.
    """
    import math

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "EDAFROMASTER – Demo 4: Frequency-response analysis and lambda ceiling\n"
        f"H_SCL(f) = 1 / (1 + 16·λ²·sin⁴(π·f/fs))    "
        f"f_c ≈ {K_CUTOFF:.3f}·fs/√λ    λ_max = {LAMBDA_MAX} (int64 Q20)",
        fontsize=10, weight="bold")

    # --- Panel (a): filter shape at Fs_ref ---------------------------------
    ax = axes[0]
    fs = fs_ref
    f = np.logspace(np.log10(1e-3), np.log10(fs / 2 * 0.99), 2000)
    DB3 = 1.0 / math.sqrt(2)

    configs = [
        (4,   "#1f77b4", "λ_ref=4  (loose example, fc≈0.256 Hz)"),
        (105, "#d62728", "λ_ref=105  (app default, fc≈0.05 Hz)"),
    ]
    for lam, col, label in configs:
        H = h_scl(f, fs, lam)
        fc = fc_from_lambda(fs, lam)
        ax.semilogx(f, 20 * np.log10(H), color=col, lw=2,
                    label=f"{label}\nfc = {fc:.3f} Hz")
    ax.axhline(20 * np.log10(DB3), color="k", ls="--", lw=1, label="-3 dB")
    ax.axvline(0.05, color="gray", ls=":", lw=1.2, label="target 0.05 Hz")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|H_SCL| (dB)")
    ax.set_title(f"Filter shape at Fs = {fs_ref} Hz", fontsize=9)
    ax.set_ylim(-80, 3)
    ax.legend(fontsize=7.5)
    ax.grid(True, which="both", ls=":", alpha=0.6)

    # --- Panel (b): lambda_eff and actual fc per Fs (lambda_ref=105) -------
    ax = axes[1]
    lambda_ref_phys = 105
    target_fs_list = [1, 2, 4, 8, 16, 32]
    colors_b = plt.cm.tab10(np.linspace(0, 1, len(target_fs_list)))
    f_wide = np.logspace(-3, 2, 3000)

    for i, fs_i in enumerate(target_fs_list):
        lam_eff_ideal = lambda_from_fc(fs_i, 0.05)
        lam_eff_used  = min(lam_eff_ideal, LAMBDA_MAX)
        fc_ideal = fc_from_lambda(fs_i, lam_eff_ideal)
        fc_used  = fc_from_lambda(fs_i, lam_eff_used)
        clamped  = lam_eff_used < lam_eff_ideal

        f_plot = f_wide[f_wide < fs_i / 2]
        H = h_scl(f_plot, fs_i, lam_eff_used)
        ls = "--" if clamped else "-"
        lbl = (f"Fs={fs_i} Hz  λ_eff={lam_eff_used:.0f}  fc={fc_used:.3f} Hz"
               + (" (CLAMPED)" if clamped else ""))
        ax.semilogx(f_plot, 20 * np.log10(np.maximum(H, 1e-12)),
                    color=colors_b[i], lw=1.8, ls=ls, label=lbl)

    ax.axhline(20 * np.log10(DB3), color="k", ls="--", lw=1)
    ax.axvline(0.05, color="gray", ls=":", lw=1.2, label="target 0.05 Hz")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|H_SCL| (dB)")
    ax.set_title(f"λ_ref={lambda_ref_phys}: actual fc when lambda is clamped at {LAMBDA_MAX}", fontsize=8)
    ax.set_ylim(-80, 3)
    ax.legend(fontsize=6.5)
    ax.grid(True, which="both", ls=":", alpha=0.6)

    # --- Panel (c): achievable fc vs Fs, showing the int64/Q20 clamp floor -
    ax = axes[2]
    fs_range = np.logspace(np.log10(0.5), np.log10(200), 400)
    lambda_refs = [4, 16, 64, 105]
    colors_c = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for lam_ref, col in zip(lambda_refs, colors_c):
        fc_ideal = [fc_from_lambda(fs_i, lambda_from_fc(fs_i, 0.05))
                    for fs_i in fs_range]   # always 0.05 — sanity check
        fc_clamped = []
        for fs_i in fs_range:
            lam_ideal = lam_ref * (fs_i / fs_ref) ** 2
            lam_used  = min(lam_ideal, LAMBDA_MAX)
            fc_clamped.append(fc_from_lambda(fs_i, lam_used))
        ax.loglog(fs_range, fc_clamped, color=col, lw=1.8,
                  label=f"λ_ref={lam_ref}")

    ax.axhline(0.05, color="gray", ls=":", lw=1.5, label="target 0.05 Hz")
    # Mark the Fs where clamping starts for lambda_ref=105
    fs_ceiling = 0.05 * math.sqrt(LAMBDA_MAX) / K_CUTOFF
    ax.axvline(fs_ceiling, color="#d62728", ls="--", lw=1.2,
               label=f"clamp ≈ {fs_ceiling:.1f} Hz\n(fc=0.05, λ_ref=105)")
    ax.set_xlabel("Fs (Hz)")
    ax.set_ylabel("actual fc (Hz)")
    ax.set_title("Achievable fc vs Fs: lambda-clamp effect", fontsize=9)
    ax.legend(fontsize=7.5)
    ax.grid(True, which="both", ls=":", alpha=0.6)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150); print(f"  Saved: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="EDAFROMASTER simulation: runtime lambda from Fs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--lambda-sweep", action="store_true",
                   help="Demo 1: lambda sweep at Fs_ref = 4 Hz")
    p.add_argument("--freq-sweep",   action="store_true",
                   help="Demo 2: runtime lambda from Fs (Python float64)")
    p.add_argument("--c-compare",    action="store_true",
                   help="Demo 3: C EDA_lambda_for_fs() vs Python (needs gcc)")
    p.add_argument("--freq-response", action="store_true",
                   help="Demo 4: frequency-response analysis and lambda ceiling")
    p.add_argument("--lambda-ref", type=int, dest="lambda_ref", default=None,
                   help="Single-run: lambda_ref to pass to C binary")
    p.add_argument("--fs",  type=int, default=FS_REF,
                   help=f"Fs for single-run or stats (default: {FS_REF} Hz)")
    p.add_argument("--save", action="store_true",
                   help="Save plots as PNG next to this script")
    return p


def main() -> None:
    args   = build_parser().parse_args()
    script_dir = Path(__file__).parent
    signal = SIGNAL_DECIMAL.copy()
    run_all = not any([args.lambda_sweep, args.freq_sweep, args.c_compare,
                       args.freq_response, args.lambda_ref is not None])

    # ── Single C run ──────────────────────────────────────────────────────
    if args.lambda_ref is not None:
        lam_i = lambda_for_fs_int(args.lambda_ref, FS_REF, args.fs)
        lam_f = lambda_for_fs(args.lambda_ref, FS_REF, args.fs)
        print(f"lambda_ref={args.lambda_ref}  Fs={args.fs} Hz  Fs_ref={FS_REF} Hz")
        print(f"  lambda_eff (float) = {lam_f:.4f}")
        print(f"  lambda_eff (C int) = {lam_i}   [EDA_lambda_for_fs()]")
        tonic, phasic = whittaker_eilers(signal, lam_i)
        print(f"  tonic  range : [{tonic.min():.4f}, {tonic.max():.4f}] µS")
        print(f"  phasic RMS   : {float(np.sqrt(np.mean(phasic**2))):.6f} µS")
        return

    # ── Demo 1 ────────────────────────────────────────────────────────────
    if run_all or args.lambda_sweep:
        lambdas = [1, 4, 16, 64, 256]
        print(f"=== Demo 1: Lambda sweep  Fs={FS_REF} Hz ===")
        print(f"  {'lambda':>6}  {'tonic_min':>10}  {'tonic_max':>10}  {'phasic_rms':>12}")
        for lam in lambdas:
            t, p = whittaker_eilers(signal, lam)
            print(f"  {lam:>6}  {t.min():>10.4f}  {t.max():>10.4f}  "
                  f"{float(np.sqrt(np.mean(p**2))):>12.6f}")
        save = str(script_dir / "demo1_lambda_sweep.png") if args.save else None
        demo_lambda_sweep(signal, float(FS_REF), lambdas, save_path=save)

    # ── Demo 2 ────────────────────────────────────────────────────────────
    if run_all or args.freq_sweep:
        lambda_ref = 105   # the app default (fc ~= 0.05 Hz); pure-float path, no clamp
        target_fs  = [1, 2, 4, 8, 16]
        print(f"\n=== Demo 2: Runtime lambda from Fs  (λ_ref={lambda_ref}) ===")
        print(f"  {'Fs':>5}  {'N':>6}  {'λ_eff (float)':>14}  "
              f"{'λ_eff (C int)':>14}  {'clamped?':>8}")
        print("  " + "-"*55)
        for fs in target_fs:
            lf = lambda_for_fs(lambda_ref, FS_REF, fs)
            li = lambda_for_fs_int(lambda_ref, FS_REF, fs)
            n_s = int(round((len(signal) - 1) / FS_REF * fs)) + 1
            clamped = "(clamped)" if li != int(lf) else ""
            print(f"  {fs:>5}  {n_s:>6}  {lf:>14.4f}  {li:>14}  {clamped}")
        save = str(script_dir / "demo2_runtime_lambda.png") if args.save else None
        demo_runtime_lambda(signal, float(FS_REF), float(lambda_ref),
                            [float(f) for f in target_fs], save_path=save)

    # ── Demo 3 ────────────────────────────────────────────────────────────
    if run_all or args.c_compare:
        lambda_ref = 105   # the app default (fc ~= 0.05 Hz)
        # lambda_eff = 105 * (Fs/4)^2, clamped to [1, 1024]:
        #   Fs=1 -> 7    Fs=2 -> 26    Fs=4 -> 105    Fs=8 -> 419
        #   Fs=16 -> 1680 -> clamped to 1024  (C and Python both use 1024, so
        #            they still match; this exercises the high-lambda precision)
        target_fs = [1, 2, 4, 8, 16]
        print(f"\n=== Demo 3: C EDA_lambda_for_fs()  (λ_ref={lambda_ref}) ===")
        print(f"  App takes no argv (X-HEEP friendly); recompiled per Fs via")
        print(f"     gcc -DLAMBDA_REF={lambda_ref} -DFS_CURRENT=<Fs> ...")
        print(f"  C computes:    lambda_eff = {lambda_ref} * Fs^2 / {FS_REF}^2")
        for fs in target_fs:
            li = lambda_for_fs_int(lambda_ref, FS_REF, fs)
            print(f"    Fs={fs:>2} Hz  ->  lambda_eff = {li}")
        save = str(script_dir / "demo3_c_runtime_lambda.png") if args.save else None
        demo_c_runtime_lambda(signal, float(FS_REF), lambda_ref,
                              target_fs, script_dir, save_path=save)

    # ── Demo 4 ────────────────────────────────────────────────────────────
    if run_all or args.freq_response:
        import math
        print(f"\n=== Demo 4: Frequency-response analysis ===")
        print(f"  H_SCL(f) = 1 / (1 + 16*lambda^2*sin^4(pi*f/fs))")
        print(f"  f_c ~= {K_CUTOFF:.3f} * fs / sqrt(lambda)")
        print()
        print(f"  {'lambda_ref':>10}  {'fc @ Fs=4':>10}  {'note'}")
        print("  " + "-"*45)
        for lam_r, note in [(4, "demo default"), (105, "fc~=0.05 Hz target")]:
            fc_r = fc_from_lambda(float(FS_REF), float(lam_r))
            print(f"  {lam_r:>10}  {fc_r:>10.4f}  {note}")
        print()
        print(f"  lambda ceiling: lambda_max = {LAMBDA_MAX}")
        print(f"  Max Fs for fc=0.05 Hz: {0.05 * math.sqrt(LAMBDA_MAX) / K_CUTOFF:.1f} Hz")
        print()
        print(f"  lambda_ref=105  fc=0.05 Hz  (per-Fs effective lambda and fc)")
        print(f"  {'Fs':>5}  {'lambda_ideal':>13}  {'lambda_used':>12}  {'fc_actual':>10}  {'status'}")
        print("  " + "-"*60)
        for fs in [1, 2, 4, 8, 16, 32]:
            lam_ideal = lambda_from_fc(float(fs), 0.05)
            lam_used  = min(lam_ideal, LAMBDA_MAX)
            fc_act    = fc_from_lambda(float(fs), lam_used)
            status    = "OK" if lam_used == lam_ideal else f"CLAMPED -> fc={fc_act:.3f} Hz"
            print(f"  {fs:>5}  {lam_ideal:>13.1f}  {lam_used:>12.0f}  {fc_act:>10.4f}  {status}")
        save = str(script_dir / "demo4_freq_response.png") if args.save else None
        demo_freq_response(float(FS_REF), save_path=save)


if __name__ == "__main__":
    main()
