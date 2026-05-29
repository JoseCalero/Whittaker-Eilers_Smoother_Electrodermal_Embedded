# EDA tonic/phasic decomposition and lambda-thingy

Real-time separation of an **EDA** (electrodermal activity / galvanic skin
response) signal into its two physiological components, using a fixed-point
Whittaker-Eilers smoother and a precomputed banded LU factorisation (the
"Master Matrix"). Designed to run bare-metal (embedded), with a Python
harness for host-side simulation and validation.

---

## 1. What problem does this solve?

An EDA signal `X` is the sum of two main components:

```
   X(t)   =   SCL(t)        +        SCR(t)
   ┌────────────────────────────────────────────────────────────┐
   │  raw EDA  =  slow tonic baseline  +  fast phasic responses │
   └────────────────────────────────────────────────────────────┘
```

- **SCL** (Skin Conductance Level) — the *tonic* part: a slow drifting
  baseline (seconds to minutes). Reflects general arousal / hydration.
- **SCR** (Skin Conductance Responses) — the *phasic* part: fast peaks
  (~1-5 s) triggered by stimuli, emotion, stress.

Splitting them is the first step in almost any affective-computing or stress
pipeline. This app computes both from the raw signal using embedded friendly techniques/algorithms.

---

## 2. The algorithm: Whittaker-Eilers smoother

For a more in-depth understanding of the algorithm, please see [this specific doc](Wittaker-Eilers_README.md).

The tonic `z = SCL` is found by minimising a cost that trades off **fidelity**
(stay close to the data) against **smoothness** (penalise curvature):

```
   minimize over z :   sum_i (x_i - z_i)^2     +     lambda^2 * sum_i (z''_i)^2
                       \_______________/             \____________________/
                          stay near X                  penalise 2nd derivative
```

- `lambda` is the smoothing strength:
 1) Small lambda -> tonic hugs the data (little smoothing). 
 2)  Large lambda -> tonic is very smooth (more goes to phasic).

Setting the derivative to zero gives a **linear system** (the normal equation):

```
   ( I  +  lambda^2 * D2^T D2 ) * z   =   x
   \___________________________/
            call this A
```

Then `SCL = z` and `SCR = x - z`.

### 2.1 What is D2?

`D2` is the **second-difference operator**. Applied to a vector it computes the
discrete second derivative using the 3-tap kernel `[1, -2, 1]`:

```
   (D2 x)_i  =  x_i  -  2*x_{i+1}  +  x_{i+2}
```

As a matrix (shown for N=7, so D2 is 5x7) it is just that kernel slid along:

```
        | 1 -2  1  0  0  0  0 |
        | 0  1 -2  1  0  0  0 |
   D2 = | 0  0  1 -2  1  0  0 |      <- every row is [1 -2 1], shifted by one
        | 0  0  0  1 -2  1  0 |
        | 0  0  0  0  1 -2  1 |
```

**D2 only ever contains the values {1, -2, 1, 0}.** No other numbers.

### 2.2 What is A = I + lambda^2 D2^T D2 ?

`D2^T D2` is the discrete *fourth*-difference operator. Its interior stencil is
the convolution of `[1,-2,1]` with itself:

```
   [1, -2, 1]  *  [1, -2, 1]   =   [1, -4, 6, -4, 1]
```

So `A` is a symmetric, **pentadiagonal** (5-diagonal) matrix. Schematically
(`d` = main diagonal, `e` = first off-diagonal, `f` = second off-diagonal):

```
        | d e f         |          d = 1 + lambda^2 * {1,5,6,6,...,6,5,1}
        | e d e f       |          e =     lambda^2 * {-2,-4,...,-4,-2}
   A =  | f e d e f     |          f =     lambda^2 * {1,1,...,1}
        |   f e d e f   |
        |     f e d e f |          (the 1/5/6 and -2/-4 values at the ends are
        |       f e d e |           the boundary rows of D2^T D2)
        |         f e d |
```

Because `A` is symmetric positive definite and banded, we solve it with a
**banded LU factorisation** (no pivoting needed), which is O(N). (Because A is symmetric positive definite and pentadiagonal, it can be solved efficiently with banded Cholesky or banded LU without pivoting in O(N).)

---

## 3. The "Master Matrix" idea (streaming)

`A` depends only on `lambda` and the length `N` — **not** on the signal. So we:

1. **Build + factorise once** at startup (`EDA_build_A_and_factorize`),
   producing the LU factors stored as 5 arrays:
   - `EDA_U_diag0/1/2` — the upper-triangular `U` (3 diagonals)
   - `EDA_L_mult_1/2`  — the lower-triangular `L` multipliers (2 diagonals)

2. For each incoming window, **solve** cheaply (`solve_v5` = forward + back
   substitution). No re-factorisation.

### 3.1 Variable-length windows: EDA_AdjustMasterMatrix

If a streaming window is *shorter* than the master length `N`, you would
normally re-factorise. Instead `EDA_AdjustMasterMatrix(n_target, ...)` reuses
the master factors. This is valid because the banded LU is **causal**:

```
   pivot[i] and L[i] depend only on the top-left block A[0..i, 0..i].
```

So for a shorter window of length `n`, **rows 0 .. n-3 are identical to the
master** (just copy them). Only the last two rows differ (the matrix boundary
moves), and those are recomputed. This is verified **bit-exact** against a
direct factorisation in `test_adjust.c` (all factors and the solve match with
zero difference, for lambda up to 1024 and many window sizes).

---

## 4. Fixed-point arithmetic (no FPU)

When there is no FPU, so everything is **integer**. Values are
stored in **Q20 fixed point**: a real value `v` is stored as the integer
`round(v * 2^20)`. Two helpers do the scaled math (64-bit to avoid overflow):

```
   shift_mul5(a, b)  =  (a * b) >> 20         // multiply two Q20 numbers
   shift_div5(n, d)  =  (n << 20) / d         // divide   two Q20 numbers
```

### 4.1 Why this is subtle: conditioning

`A` is **ill-conditioned**: its condition number grows like `lambda^2`. Solving
an ill-conditioned system in fixed point loses precision. Two knobs are needed
*together* (raising one alone is not enough — verified empirically):

| Knob | What it is | Why |
|------|-----------|-----|
| `Q_SCALE = 20` | fractional bits of the **matrix/LU factors** | resolves the small LU multipliers |
| `B_FRAC = 8`   | extra fractional bits carried on **b and x** in the solve | the solution vector itself needs headroom |

With **64-bit Q20 + 8 extra solve bits**, the integer result matches a float64
reference to **< 0.1 uS** for all `lambda` up to the ceiling.

> History: an earlier Q14 / int32 version silently collapsed the tonic to a
> flat line for `lambda >= ~100` (catastrophic precision loss), and overflowed
> above `lambda = 147`. Both are fixed.

### 4.2 The hard ceiling

The largest product in the factorisation is `6 * lambda^2 * 2^(2*Q_SCALE)`,
which must stay below `2^63`. For Q20 that means `lambda < 1183`; we clamp to
`LAMBDA_MAX = 1024`.

---

## 5. Choosing lambda from the sampling rate Fs

Here is the key insight for adaptive sensing. The smoother is a **low-pass
filter** on the tonic, with transfer function:

```
   |H_SCL(f)|  =  1 / ( 1  +  16 * lambda^2 * sin^4( pi * f / Fs ) )
```

Its -3 dB cutoff frequency is approximately:

```
   fc  ~=  0.128 * Fs / sqrt(lambda)            [Hz]
```

The cutoff `fc` is the **physical boundary** between "tonic" (below `fc`) and
"phasic" (above `fc`). To keep `fc` fixed when the sampling rate `Fs` changes,
rearrange:

```
   lambda  =  ( 0.128 * Fs / fc )^2     =>     lambda  is proportional to  Fs^2
```

This is implemented at startup by `EDA_lambda_for_fs()`:

```c
   lambda_eff = lambda_ref * (Fs_current / Fs_ref)^2      // Fs_ref = 4 Hz
```

`lambda_ref` is the smoothing you want at the reference rate (4 Hz); the code
scales it automatically to whatever `Fs` the sensor is actually running at.

### 5.1 Two useful presets

| `LAMBDA_REF` | cutoff `fc` | Meaning | `lambda_eff` law |
|--------------|-------------|---------|------------------|
| **105** | ~0.05 Hz | Conventional EDA tonic/phasic split (aggressive smoothing) | `105 * (Fs/4)^2` |
| **16**  | ~0.128 Hz | Looser split; makes `lambda_eff = Fs^2` *exactly* (clean, constant-free) | `Fs^2` |

The `LAMBDA_REF = 16` case is elegant: since `16 * (Fs/4)^2 = Fs^2`, the
effective lambda is simply the square of the sampling rate, holding `fc` at a
constant 0.128 Hz for any Fs.

### 5.2 Supported Fs range (accuracy ceiling)

| Target `fc` | `lambda` law | Accurate up to |
|-------------|--------------|----------------|
| 0.05 Hz  | `105*(Fs/4)^2` | **Fs ~= 12.5 Hz** (then clamps; fc drifts up) |
| 0.128 Hz | `Fs^2`         | **Fs = 32 Hz**   (lambda hits the 1024 clamp) |

Above the clamp the solve stays stable, but the cutoff rises (less smoothing
than requested). For typical EDA hardware (4-32 Hz) this is plenty.

---

## 6. Build and run

### 6.1 Bare-metal (no argv)

`LAMBDA_REF` and `FS_CURRENT` are **compile-time `#define`s** (no command-line
args). Defaults: `LAMBDA_REF = 105`, `FS_CURRENT = frecuency (4 Hz)`. Set them
in the build system or override on the compiler line. The call sequence is:

```c
   int lam = EDA_lambda_for_fs(LAMBDA_REF, FS_CURRENT);  // lambda from Fs
   EDA_build_A_and_factorize(lam);                       // once
   // per window:
   //   EDA_AdjustMasterMatrix(n, EDA_U_diag0, ...);      // if n < N
   //   forward_elimination_v5 + back_substitution_v5     // the solve
```

### 6.2 On the host (simulation / validation)

The three C files are portable ISO C; any gcc/clang builds them. Only the
output binary name differs by platform.

**Linux / macOS**

```bash
# toolchain (Debian/Ubuntu): sudo apt install build-essential python3-pip
# build the demo app (defaults: LAMBDA_REF=105, Fs=4)
gcc -O2 -I. main.c decomposeEdaFromMaster.c signal_EDA_shift.c -o edafromaster_sim -lm

# override parameters at compile time (the app never reads argv):
gcc -O2 -I. -DLAMBDA_REF=16 -DFS_CURRENT=32 \
    main.c decomposeEdaFromMaster.c signal_EDA_shift.c -o edafromaster_sim -lm

# run -> config to stderr, CSV "raw,tonic,phasic" to stdout (divide by 256 for uS)
./edafromaster_sim
./edafromaster_sim 2>/dev/null > out.csv     # keep only the CSV
```

(`clang` works as a drop-in: swap `gcc` for `clang`.)

**Windows (MSYS2)**

Requires MSYS2 `ucrt64` gcc on `PATH` (so its DLLs resolve):

```bat
set PATH=C:\msys64\ucrt64\bin;%PATH%
gcc -O2 -I. main.c decomposeEdaFromMaster.c signal_EDA_shift.c -o edafromaster_sim.exe -lm
edafromaster_sim.exe
```

### 6.3 Verification harness

```bash
# Linux / macOS
gcc -O2 -I. test_adjust.c decomposeEdaFromMaster.c signal_EDA_shift.c -o test_adjust -lm
./test_adjust          # prints "RESULT: ALL PASS"
```
```bat
:: Windows (MSYS2)
gcc -O2 -I. test_adjust.c decomposeEdaFromMaster.c signal_EDA_shift.c -o test_adjust.exe -lm
test_adjust.exe
```

Recommended strict build (catches the portability issues this project cares
about — type widths, implicit conversions):

```bash
gcc -O2 -Wall -Wextra -Wconversion -I. \
    test_adjust.c decomposeEdaFromMaster.c signal_EDA_shift.c -o test_adjust -lm
```

### 6.4 Python simulation and plots

```bash
pip install numpy scipy matplotlib
python simulate_edafromaster.py            # all 4 demos (interactive windows)
python simulate_edafromaster.py --save     # save PNGs instead of showing
```

The Python harness auto-discovers gcc (Linux: plain `gcc` on `PATH`; Windows:
also probes `C:\msys64\ucrt64\bin`) and, for Demo 3, recompiles the C app once
per Fs (via `-D` defines), overlaying the C fixed-point result against a float64
reference. On a headless Linux box use the non-interactive backend:

```bash
MPLBACKEND=Agg python simulate_edafromaster.py --save
```

---

## 7. The four demos (figures)

### Demo 1 — Lambda sweep (fixed Fs = 4 Hz)
Effect of `lambda` on the tonic/phasic split. Larger lambda = smoother tonic.

![Demo 1](demo1_lambda_sweep.png)

### Demo 2 — Runtime lambda from Fs
The signal is resampled to several Fs and `lambda_eff` is auto-computed so the
physical decomposition quality stays constant across sampling rates.

![Demo 2](demo2_runtime_lambda.png)

### Demo 3 — C fixed-point vs float64
The C Q20 result (dashed) overlaid on the Python float64 reference (solid), for
`lambda_eff` from 6 up to the 1024 clamp. Mean error stays ~0.001-0.003 uS and
reaches only ~0.028 uS at the extreme `lambda = 1024` — well under 0.1 uS.

![Demo 3](demo3_c_runtime_lambda.png)

### Demo 4 — Frequency response and the lambda ceiling
Left: the filter shape for two presets. Middle: actual `fc` per Fs including the
clamp. Right: achievable `fc` vs Fs, showing where the 1024 clamp engages.

![Demo 4](demo4_freq_response.png)

---

## 8. File overview

| File | Role |
|------|------|
| `signal_EDA_shift.h` | constants (`Q_SCALE=20`, `LAMBDA_MAX=1024`, `frecuency=4`, `scale=256`) and `EDA_lambda_for_fs()` |
| `signal_EDA_shift.c` | the bundled 280-sample test signal + `scale_signal()` |
| `decomposeEdaFromMaster.h/.c` | the core: `fxp_t` type, Q20 mul/div, build+factorise, AdjustMasterMatrix (streaming), forward/back substitution, `solve_v5` |
| `main.c` | bare-metal-friendly entry point (compile-time config, no argv); emits CSV |
| `test_adjust.c` | verification: adjusted factors == direct factorisation (bit-exact) |
| `simulate_edafromaster.py` | host-side simulation, 4 demos, C-vs-float validation, plots |

---

## 9. Possible improvements / known limitations

This is a working, validated core, but several things are intentionally out of
scope for now. In rough priority order:

### 9.1 Look-ahead / streaming edge effect (most important)

The Whittaker smoother is a **global (batch) operator**: because `A^-1` is dense,
every output sample depends on the *whole* window, including samples to its
right. That is fine offline. In a live stream, the **trailing edge** of the most
recent window has no future data, so the second-difference penalty has nothing
to "look ahead" to and the last few tonic samples are biased; they only settle
once more data arrives.

```
   window:  [ . . . . . . . . . . . . | now ]
            \____ stable interior ____/ \__ biased edge (no look-ahead) __/
```

The current app solves one full window and does **not** handle this. Options for
a real-time version:
- **Look-ahead buffer**: delay the emitted tonic by a few seconds so every output
  sample has future context. Trades latency for correctness.
- **Overlap-and-commit**: re-solve overlapping windows and only output the stable
  interior, discarding the biased tail each time.
- **Asymmetric boundary handling**: weight or extrapolate the edge.

### 9.2 Variable-Fs streaming is not end-to-end validated

Demo 2 resamples the signal across `Fs`, but Demo 3 (the C path) always processes
the same 280-sample vector and only varies `lambda_eff`. So the C side is
validated for *arithmetic accuracy across lambda*, not for genuinely different
sample counts arriving at different rates. A C-level test that feeds resampled,
variable-length streams would close this gap.

### 9.3 Re-factorisation on every Fs change

Changing `Fs` changes `lambda_eff`, which changes `A`, so
`EDA_build_A_and_factorize()` must run again (O(N), one-time). If a device hops
between a known set of rates (e.g. 4/8/16/32 Hz), caching one factorisation per
rate (~11 KB each as `int64`) and swapping pointers would make Fs switches free.

### 9.4 No weighting / missing-sample support

The implementation assumes all samples are equally trusted (`W = I`). The
weighted Whittaker form `(W + lambda^2 D^T D) z = W y` (see the math doc, sec. 9)
handles artefacts, dropouts and gap interpolation. Adding a per-sample weight
vector would make it robust to motion artefacts common in wearable EDA.

### 9.5 fc = 0.05 Hz is capped at Fs ~= 12.5 Hz

The int64/Q20 conditioning ceiling clamps `lambda` at 1024. For `fc = 0.05 Hz`
above ~12.5 Hz the cutoff drifts upward. Higher rates at the tight cutoff would
need either an optional floating-point solve (if an FPU is present) or a
better-conditioned / normalised formulation. For typical EDA (4-32 Hz) this is
not a practical limit, especially with the `lambda = Fs^2` (fc = 0.128 Hz) preset
which reaches Fs = 32 Hz exactly.

### 9.6 On-target signal path still uses float

`scale_signal()` multiplies the float test vector by `scale`. On the real target
you would receive integer-scaled ADC samples directly and skip the float step
(and the libm dependency) entirely. The bundled float vector is host scaffolding.

### 9.7 SCR output is a raw residual, not detected events

`phasic = raw - tonic` is the phasic *signal*, not a list of physiological SCR
events. Real SCR analysis adds peak detection with amplitude/latency/rise-time
criteria and artefact rejection on top of this residual.

### 9.8 Defensive error handling

`shift_div5()` returns 0 on a zero pivot (which cannot happen for an SPD matrix)
rather than trapping; `EDA_AdjustMasterMatrix()` silently ignores out-of-range
windows. A production build could surface these as assertions or error codes.

---

## 10. Quick glossary

- **EDA / GSR** — electrodermal activity / galvanic skin response (skin conductance, in microsiemens, uS).
- **SCL (tonic)** — slow baseline. **SCR (phasic)** — fast responses.
- **lambda** — smoothing strength. **fc** — tonic/phasic cutoff frequency.
- **Q20** — fixed-point format: integer = real * 2^20.
- **Master Matrix** — the precomputed LU factorisation reused for every window.
