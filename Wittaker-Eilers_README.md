# Whittaker Smoother: Essential Math Steps

This README summarizes the core mathematical steps behind the Whittaker smoother.

The goal is to estimate a smooth signal `z` from a noisy observed signal `y`.

> **Convention note.** This document uses the *standard* form with the smoothing
> parameter linear: `(I + λ DᵀD) z = y`. The EDAFROMASTER **code** and main
> README instead put it squared: `(I + λ² DᵀD) z = x`, so the code's `lambda`
> is the **square root** of this document's `λ` (i.e. `λ_code² = λ_here`). See
> [Section 11](#11-convention-used-in-edafromaster-lambda-vs-lambda2) for the
> full mapping. Keep this in mind whenever you compare the two documents.

---

## 1. Problem Setup

Given a measured signal:

```text
y = [y1, y2, ..., yN]
```

we want to find a smoother signal:

```text
z = [z1, z2, ..., zN]
```

The Whittaker smoother solves a penalized least-squares problem:

```math
\min_z \left\{ \sum_{i=1}^{N} (y_i - z_i)^2 + \lambda \sum_{i=1}^{N-d} (\Delta^d z_i)^2 \right\}
```

where:

* `y` is the original noisy signal.
* `z` is the smoothed signal to estimate.
* `d` is the finite-difference order.
* `λ` controls the amount of smoothing.

---

## 2. Data-Fitting Term

The first term forces the smoothed signal to stay close to the original data:

```math
\sum_{i=1}^{N} (y_i - z_i)^2
```

In matrix form:

```math
\sum_{i=1}^{N} (y_i - z_i)^2 = \|y-z\|^2 = (y-z)^T(y-z)
```

If this term were used alone, the solution would simply be:

```math
z = y
```

So no smoothing would happen.

---

## 3. Smoothness Term

The second term penalizes roughness in `z`.

For the common case `d = 2`, the second finite difference is:

```math
\Delta^2 z_i = z_i - 2z_{i+1} + z_{i+2}
```

This penalizes curvature.

If three consecutive points lie on a straight line, the second difference is zero.

Example:

```math
1 - 2(2) + 3 = 0
```

So straight trends are not penalized.

But a sharp bend gives a large value:

```math
1 - 2(5) + 3 = -6
```

and therefore increases the penalty.

---

## 4. Difference Matrix `D`

The finite-difference operation can be written as a matrix multiplication.

For `N = 5` and `d = 2`:

```math
D =
\begin{bmatrix}
1 & -2 & 1 & 0 & 0 \\
0 & 1 & -2 & 1 & 0 \\
0 & 0 & 1 & -2 & 1
\end{bmatrix}
```

If:

```math
z =
\begin{bmatrix}
z_1 \\
z_2 \\
z_3 \\
z_4 \\
z_5
\end{bmatrix}
```

then:

```math
Dz =
\begin{bmatrix}
z_1 - 2z_2 + z_3 \\
z_2 - 2z_3 + z_4 \\
z_3 - 2z_4 + z_5
\end{bmatrix}
```

So `Dz` contains all second differences of `z`.

Therefore:

```math
\sum_{i=1}^{N-2} (\Delta^2 z_i)^2 = \|Dz\|^2
```

---

## 5. From `||Dz||²` to `zᵀDᵀDz`

The squared norm of `Dz` is:

```math
\|Dz\|^2 = (Dz)^T(Dz)
```

Using the transpose rule:

```math
(Dz)^T = z^T D^T
```

we get:

```math
(Dz)^T(Dz) = z^T D^T D z
```

So the smoothness penalty becomes:

```math
\lambda \|Dz\|^2 = \lambda z^T D^T D z
```

---

## 6. Full Matrix Objective

The Whittaker smoother can now be written as:

```math
\min_z \left\{ (y-z)^T(y-z) + \lambda z^T D^T D z \right\}
```

This is a quadratic optimization problem in `z`.

---

## 7. Deriving the Solution

Define the objective:

```math
J(z) = (y-z)^T(y-z) + \lambda z^T D^T D z
```

Take the derivative with respect to `z`:

```math
\frac{\partial J}{\partial z} = 2(z-y) + 2\lambda D^T D z
```

Set the derivative equal to zero:

```math
2(z-y) + 2\lambda D^T D z = 0
```

Divide by 2:

```math
z-y + \lambda D^T D z = 0
```

Rearrange:

```math
z + \lambda D^T D z = y
```

Factor `z`:

```math
(I + \lambda D^T D)z = y
```

Therefore, the smoothed signal is obtained by solving:

```math
(I + \lambda D^T D)z = y
```

or formally:

```math
z = (I + \lambda D^T D)^{-1}y
```

In practice, do not compute the inverse explicitly. Solve the linear system instead.

---

## 8. Interpretation

The final system is:

```math
(I + \lambda D^T D)z = y
```

This contains two competing effects:

* `I` keeps the solution close to the data.
* `λDᵀD` penalizes roughness or curvature.

The parameter `λ` controls the balance.

|        λ value | Effect                       |
| -------------: | ---------------------------- |
|        `λ = 0` | No smoothing, `z = y`        |
|      small `λ` | Light smoothing              |
|      large `λ` | Strong smoothing             |
| very large `λ` | Nearly polynomial-like trend |

For `d = 2`, a very large `λ` pushes the solution toward a nearly straight line, because second differences are forced close to zero.

---

## 9. Weighted Version

A weighted Whittaker smoother is useful when some samples are unreliable or missing.

The objective becomes:

```math
\min_z \left\{ \sum_{i=1}^{N} w_i(y_i-z_i)^2 + \lambda \sum_{i=1}^{N-d}(\Delta^d z_i)^2 \right\}
```

In matrix form:

```math
(W + \lambda D^T D)z = Wy
```

where `W` is a diagonal matrix:

```math
W =
\begin{bmatrix}
w_1 & 0 & \dots \\
0 & w_2 & \dots \\
\vdots & \vdots & \ddots
\end{bmatrix}
```

If a sample has weight:

```math
w_i = 0
```

then that sample is ignored during fitting, but the smoothness constraint still helps interpolate a reasonable value.

---

## 10. Core Takeaway

The Whittaker smoother finds the signal `z` that solves:

```math
\text{fit the data} + \lambda \cdot \text{avoid roughness}
```

Mathematically:

```math
\min_z \left\{ (y-z)^T(y-z) + \lambda z^T D^T D z \right\}
```

which leads to the linear system:

```math
(I + \lambda D^T D)z = y
```

That is the essential math behind the Whittaker smoother.

---

## 11. Convention used in EDAFROMASTER (lambda vs lambda^2)

Everything above uses the **standard** convention, where the smoothing
parameter appears **linearly** in the matrix:

```math
(I + \lambda\, D^T D)\, z = y          \quad\text{(this document)}
```

The EDAFROMASTER C implementation (and the main `README.md`) instead put the
parameter **squared**:

```math
(I + \lambda^2\, D^T D)\, z = x        \quad\text{(the code)}
```

These are the *same* family of smoother; only the name of the knob differs.
The mapping is:

```math
\alpha_{\text{standard}} = \lambda_{\text{code}}^{2}
\qquad\Longleftrightarrow\qquad
\lambda_{\text{code}} = \sqrt{\alpha_{\text{standard}}}
```

So the code's `lambda` is the **square root** of this document's smoothing
parameter. Example: a code `lambda = 105` corresponds to a standard strength
`α = 105² = 11025`.

### Why square it?

Putting `lambda^2` in the matrix makes the **adaptive sampling-rate rule**
clean. To hold the physical tonic/phasic cutoff `fc` constant when the sampling
rate `Fs` changes, the code scales:

```math
\lambda_{\text{eff}} = \lambda_{\text{ref}} \left(\frac{F_s}{F_{s,\text{ref}}}\right)^{2}
\qquad\text{i.e.}\qquad \lambda \propto F_s^{2}
```

In the standard (linear) convention the same physical invariance would read
`α ∝ Fs⁴`, which is far less intuitive. The `λ²` placement is what turns the
runtime rule into the tidy `λ ∝ Fs²`.

### Cutoff formula in each convention

The tonic low-pass -3 dB cutoff is the same physical number written two ways:

```math
\text{code (this project)}:\quad f_c \approx 0.128\,\frac{F_s}{\sqrt{\lambda_{\text{code}}}}
```
```math
\text{standard}:\quad f_c \approx 0.128\,\frac{F_s}{\alpha_{\text{standard}}^{\,1/4}}
```

The main README and the C transfer function
`|H_SCL(f)| = 1 / (1 + 16·λ²·sin⁴(π f / Fs))` are all written in the **project
(λ²)** convention.

That is the essential math behind the Whittaker smoother.
