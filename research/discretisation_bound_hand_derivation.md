# The discretisation bound: the hand derivation

`research/discretisation_bound_hand_derivation.pdf` came first. It is a scan of the
notebook the derivation was worked in, and it is the original. Pages 1 to 12 are Part 1,
dated 18/09/2026 to 11/10/2026. Pages 13 to 43 are Part 2, dated 25/10/2026 to
16/12/2026. Pages 44 to 49 are Part 3, dated 28/12/2026. Pages 50 to 70 are Part 4,
dated 01/01/2027. This is a typed up version of that scan by AI, Part 1 by Claude Opus
and Parts 2 to 4 by Claude Fable: the same steps, in the same order, under the notes'
own numbering, so the two read side by side. Part 4 is typed closer to the page's own
words than Parts 1 to 3 are, so it keeps the page's `&` and its asides.

The steps transcribe the scan and stop where it stops. Anything dated at the foot of
this file is not in the scan. It is added after code has checked the steps, and says
what in the scan it corrects. Where a step and the scan disagree, the scan is what
happened and the step has the transcription error.

GATE-D4 compares a certified bound `δ_ref` on the reference engine's discretisation
error against the threshold `T`. D1 and D2 are tests only if `δ_ref ≤ T/k_min`. Section
4 of `research/gate_d4_registration.md` sets that up and its RESULT of 2026-09-11 gives
`T`. This file derives the bound. Part 1 sets up the cell and the engine, splits the error
into four sources, and runs Route B on the state axis for the likelihood integrand and
the four prior-side sums. Part 2 takes the last state-lattice sum through Route B (step
1.5). It bounds the state tails of all six sums, and with them the `ŝ²` that sum (d)
leans on (step 1.6). It bounds the readings outside the observation box (step 1.7). It
then starts on the observation axis, with the error formula and the lemma that `p*` has
no zero near the box (step 1.8, parts A to D). Part 3 finishes step 1.8. It derives the
sizes that formula needs (Part E) and leaves the numbers they give to Python (Part F).
Part 4 is the rest. Step 2 carries step 1's bounds through the divergence at one
reading, the average over readings and the readings outside the box, and writes the
total as a formula. Step 3 declares an allowance for float roundoff, and step 4 says
what kind of evidence each part rests on. The formula's number is not in this file.

Nothing in the steps is a measured result except what the notes quote from the
threshold RESULT. Part 2's tables are computed from its bounds. Their "true" columns are
quadrature, which the notes call uncertified.

Line citations in the notes are against `main` at `2836ec5`, which was still the tip of
`main` on 2026-09-18.

## Prelims

Based on `main` as of 2026-09-18.

### The cell `d4-family-v1`

```text
R(x) = R₀ + κx²           R₀ = 1, κ = 0.1         threshold.py:72, operating_point.py:45
μ*   = √(R₀/κ) = √10                               threshold.py:78
R̄    = R(μ*) = 2R₀ = 2
s_p² = σ² + R̄                                      threshold.py:169
π(x) = N(x; μ*, σ²)                                threshold.py:176
σ    ∈ geomspace(0.005, 0.7, 15)                   threshold.py:81
```

### The declared lattice

`threshold.py:121`.

```text
x_i = μ* − 12σ + i·h_x     i = 0 … 1600     h_x = 24σ/1600  = 0.015σ
y_k = μ* − 9s_p + k·h_y    k = 0 … 400      h_y = 18s_p/400 = 0.045s_p
```

Nodes come from `linspace`, with the endpoints exact (`quadrature.py:139`). The weights
are `w = h`, halved at both ends (`quadrature.py:76-79`).

```text
Σ_x f := Σ_i w_i f(x_i)          Σ_y g := Σ_k w_k g(y_k)
```

### Per observation node `y = y_k`

1. The prior on the grid, normalised. `gap.py:209`, `quadrature.py:335`.

   ```text
   π_i = π(x_i)      m_π = Σ_x π_i      π̃_i = π_i / m_π
   ```

2. Its moments, and the noise at its mean. `ladder.py:131`, `quadrature.py:391-394`,
   `ladder.py:132`.

   ```text
   μ̂ = Σ_x π̃_i x_i      ŝ² = Σ_x π̃_i (x_i − μ̂)²      R̂ = R(μ̂)
   ```

3. The joint, the grid predictive and the grid posterior. `gap.py:125`,
   `likelihood.py:38`, `quadrature.py:335`.

   ```text
   J_i(y) = π̃_i N(y; x_i, R(x_i))
   m_J(y) = Σ_x J_i(y) =: p*_grid(y)
   p̂_i    = J_i / m_J
   ```

4. The plug-in rung. `ladder.py:101-106`, `:140`, `quadrature.py:335`.

   ```text
   K   = ŝ² / (ŝ² + R̂)
   m_q = μ̂ + K(y − μ̂)      v_q = (1 − K)ŝ²
   q_i = N(x_i; m_q, v_q)   m_Q = Σ_x q_i      q̃_i = q_i / m_Q
   ```

5. The divergence at this node.

   ```text
   KL_grid(y) = Σ_x q̃_i (log q̃_i − log p̂_i)
              = (1/m_Q) Σ_x q_i (log q_i − log J_i − log m_Q + log m_J)
   ```

   The second line is exact algebra on the first, since `Σ_x q̃_i = 1`.

6. The reported value. `gap.py:242-250`, `quadrature.py:358`.

   ```text
   value = Σ_y m_J(y_k) KL_grid(y_k) / Σ_y m_J(y_k)
   ```

7. The edge ratio. `gap.py:127`.

   ```text
   edge = max_{i ∈ {0, 1600}} J_i(y) / max_i J_i(y)
   ```

Every mass goes through `logsumexp`. The direction is `KL(q̃ ‖ p̂)`.

### The exact quantity

```text
p*(y)  = ∫ π(x) N(y; x, R(x)) dx
q_y    = the Kalman Gaussian from (μ*, σ², R̄), not from the grid moments
KL(y)  = ∫ q_y (log q_y − log π − log N(y; ·, R)) dx + log p*(y)
E      = ∫ p*(y) KL(y) dy
```

All integrals are over `ℝ`.

### The target

```text
δ_ref ≥ |value − E|        at each of the 15 spreads
bar:    δ_ref ≤ T/k_min = 5.96e−5 nats,     T = 5.962e−4,  k_min = 10
```

### Measured

From the RESULT of 2026-09-11, declared lattice minus fine. Two lattices, neither exact.

- `1e−16` to `5e−16` nats below `σ ≈ 0.3`, with no sign pattern.
- `1.8e−12` nats at `σ = 0.7`, with a steady sign.
- Box mass at least `1 − 1.1e−11`. Edge ratio below `1e−16`.
- `ROUNDOFF_FLOOR = 100 · 2⁻⁵² ≈ 2.2e−14`, relative. `threshold.py:87`.

## Step 1: the split

For any integrand `f` on the state axis,

```text
Σ_x f − ∫_ℝ f  =  [ Σ_box f − ∫_box f ]  +  [ −∫_{|x−μ*| > 12σ} f ]
                          S1                          S3
```

and on the observation axis,

```text
Σ_y g − ∫_ℝ g  =  [ Σ_box g − ∫_box g ]  +  [ −∫_{|y−μ*| > 9s_p} g ]
                          S2                          S4
```

- **S1** acts on six sums: `m_π`, `μ̂`, `ŝ²`, `m_J(y)`, `m_Q`, and the cross sum in step 5.
- **S2** acts on two: the numerator and the denominator of step 6.
- **S3** is the same six integrands, their tails outside the state box, at fixed `y`.
- **S4** is `p*`'s tail outside the observation box. Step 6 then estimates
  `E[KL | y ∈ box]`.

### Decision 1: the route for S1 and S2

**Route A** is Euler–Maclaurin on the finite box. The error goes as
`h^{2m} · sup|f^{(2m)}|`. It needs `2m` bounded derivatives.

**Route B** is the exponentially convergent trapezoid rule for analytic integrands
(Trefethen and Weideman, SIAM Review 56(3), 2014). The error is at most
`2M/(e^{2πa/h} − 1)`. It needs analyticity in a strip of half-width `a`, and an
integral bound `M` inside it.

The state axis (S1) takes Route B. The observation axis (S2) is deferred to step 2, since
`log p*(y)` may have no strip.

Route B on `x` because `h_x/σ = 0.015`, so `e^{−2πa/h_x} = e^{−419a/σ}`. Route A at
order `2m` buys `(0.015)^{2m}` and needs the `2m`-th derivative of `J` by hand.

### Route B

Let `f` be analytic in the strip `S_a = {z : |Im z| < a}`, `a > 0`.

- **(H1)** `f` is analytic on `S_a` and `f(z) → 0` uniformly as `|Re z| → ∞` in `S_a`.
- **(H2)** `∫_ℝ |f(u + iv)| du ≤ M` for every `|v| < a`.

Then for every `h > 0` and every shift `x₀`,

```text
| h Σ_{j∈ℤ} f(x₀ + jh) − ∫_ℝ f |  ≤  2M / (e^{2πa/h} − 1)
```

What it bounds is the infinite trapezoid sum. The engine's sum is finite:

```text
Σ_x f = h Σ_{j∈ℤ} f(x₀ + jh) − h Σ_{nodes outside box} f(x_j) + (end-weight correction)
```

S3's tail argument bounds the middle term. The end-weight correction is
`h·f(x₀)/2 + h·f(x₁₆₀₀)/2`, each a value of `f` at the box edge, `12σ` out. So

```text
S1 = [theorem bound] + [outside nodes] + [two edge values]
```

### The likelihood integrand

At fixed `y`, as a function of `x`,

```text
f_y(x) = π(x) · N(y; x, R(x))
       = (2πσ²)^{−½} e^{−(x−μ*)²/2σ²} · (2πR(x))^{−½} e^{−(y−x)²/2R(x)}
```

`J_i = π̃_i N(·)` carries the constant `1/m_π`. I bound `f_y` and divide by `m_π` at the
end.

#### Check H1 on `f_y`

The Gaussian factor is entire. `R(z) = R₀ + κz²` vanishes at `z = ±i√(R₀/κ) = ±i√10`.
For `z = u + iv` on `S_a`:

```text
R(z)    = (R₀ + κu² − κv²) + i · 2κuv
Re R(z) = R₀ + κ(u² − v²) > 0        whenever v² < R₀/κ = 10
```

So on `S_a` with `a < √10`, `R(z)` lies in the right half-plane. The principal branch of
`R(z)^{−½}` is analytic there, and so is `1/R(z)`. The exponential of an analytic
function is analytic, so `f_y` is analytic on `S_a` for `a < √10`.

Decay: `|f_y(u + iv)|` is at most the H2 bound below, which goes to 0 as `|u| → ∞`.

#### Check H2 on `f_y`

Bound `|f_y(u + iv)|` factor by factor. Notation:

```text
z = u + iv,    |v| < a < √10,    d := y − u
R(z) = A + iB,    A = R₀ + κ(u² − v²),    B = 2κuv
A ≥ R₀ − κv² > 0 on S_a,    |R|² = A² + B²
```

**Factor 1, the prior.**

```text
|e^{−(z−μ*)²/2σ²}| = e^{−(u−μ*)²/2σ²} · e^{v²/2σ²}
```

since `(z − μ*)² = (u − μ*)² − v² + 2i(u − μ*)v` and only the real part survives the
modulus.

**Factor 2, the normaliser.** Using `|R| ≥ Re R = A`,

```text
|R(z)|^{−½} ≤ A^{−½} ≤ (R₀ − κv²)^{−½} ≤ (R₀ − κa²)^{−½}
```

**Factor 3, the likelihood exponent.** This needs a lower bound on
`Q := Re[(y − z)²/2R(z)]`.

```text
(y − z)² = (d − iv)² = (d² − v²) − 2i·dv =: p + iq,     p = d² − v²,  q = −2dv
(y − z)²/R = (p + iq)(A − iB) / |R|²
Re[(p + iq)(A − iB)] = pA + qB = (d² − v²)A − 2dvB = (d² − v²)A − 4κuv²d
```

So

```text
Q = [Ad² − 4κuv²d − v²A] / (2|R|²)
```

Complete the square in `d`:

```text
Ad² − 4κuv²d − v²A = A(d − 2κuv²/A)² − 4κ²u²v⁴/A − v²A
                   ≥ −(v²/A)(4κ²u²v² + A²)
                   = −(v²/A)(B² + A²)
                   = −(v²/A)|R|²
```

Hence `Q ≥ −v²/2A ≥ −v²/2(R₀ − κv²)`, uniformly in `u` and `y`. So

```text
|e^{−(y−z)²/2R(z)}| = e^{−Q} ≤ e^{v²/2(R₀ − κv²)} ≤ e^{a²/2(R₀ − κa²)}
```

#### Assemble

```text
C(a) := (2π(R₀ − κa²))^{−½} e^{a²/2(R₀ − κa²)}
```

Then for every `|v| < a`, every `u` and every `y`,

```text
|f_y(u + iv)| ≤ C(a) · e^{v²/2σ²} · (2πσ²)^{−½} e^{−(u−μ*)²/2σ²}
```

which also closes the decay left open in H1: Gaussian in `u`, uniformly in `v`.

```text
M(v) = ∫_ℝ |f_y(u + iv)| du ≤ C(a) · e^{v²/2σ²}
M    = sup_{|v|<a} M(v)     ≤ C(a) · e^{a²/2σ²}
```

The cap comes from `R₀ − κa² > 0`, so `a < √(R₀/κ) = √10`, and `C(a) → ∞` as
`a → √10`. The cost comes from `e^{a²/2σ²}`, the prior Gaussian growing off the real
axis.

#### Numbers at the cell (`R₀ = 1`, `κ = 0.1`)

```text
a = 1.58:                   R₀ − κa² = 0.750,   C(a) = 0.461 · e^{1.664} = 2.43
a = 10σ ≤ 1.58 (σ ≤ 0.158): C(a) ≤ 2.43,  e^{a²/2σ²} = e^{50},   M ≤ 1.3e22
a = 1.58, σ = 0.7:          e^{a²/2σ²} = e^{2.55} = 12.8,          M ≤ 31
```

The Route B bound on the infinite sum, `2M/(e^{2πa/h_x} − 1)`:

```text
σ ≤ 0.158:  2πa/h_x = 2π·10/0.015      = 4189,   bound ≤ 2.6e22 · e^{−4189}
σ = 0.7:    2πa/h_x = 2π·1.58/0.0105   = 945,    bound ≤ 62 · e^{−945}
```

#### Strip width, as a rule of `σ`

```text
a(σ) = min(10σ, a_cap),     a_cap = √10/2 = 1.58
```

The reason for the cap: any `a_cap < √10` keeps H1, and `√10/2` keeps
`R₀ − κa² = 3/4`, so `C(a)` stays `O(1)`. The reason for `c = 10`: it gains `e^{4189}`
per spread against a cost of `e^{50}`. The cap binds above `σ = 0.158`.

## Step 1.4: the trapezoid error on the four prior-side sums

The scan's page 8, where this step starts, is dated 11/10/2026.

The engine computes four sums over the state grid that depend only on the prior or on the
plug-in rung's Gaussian. Each sum stands in for an integral. This step shows that the
trapezoid rule's error on each is too small to matter. It uses the same theorem as the
likelihood section.

Route B is Trefethen and Weideman, SIAM Review 56(3), 2014, Theorem 5.1. Take a function
`f` of a real variable `x`. Extend it to complex inputs `z = u + iv`, where `u` is the
real part and `v` the imaginary. Fix a width `a > 0` and call the band `|v| < a` the
strip. The theorem needs two conditions.

1. **Smoothness.** `f` is analytic (complex differentiable) at every point of the strip,
   and `f(z) → 0` as `|u| → ∞` anywhere in it.
2. **Size.** Integrating `|f|` along any horizontal line inside the strip gives at most
   some number `M`.

If both hold, the trapezoid sum with spacing `h` over the whole real line differs from
`∫f` by at most `2M/(e^{2πa/h} − 1)`.

As I read it, a function that stays smooth a distance `a` off the real axis is
integrated almost exactly, with the error falling as `e^{2πa/h} − 1` grows. `M` measures
how much the function grows as you move off the axis. Widening the strip shrinks the
exponential factor and grows `M`. The strip `a = min(10σ, 1.58)` chosen earlier balances
the two. These are H1 and H2 for short.

Two choices:

1. **Unnormalised sums.** The engine divides by `m_π` to get `μ̂` and `ŝ²`. A ratio's
   error depends on both its numerator and its denominator, so all ratios are handled
   together in step 2. Each sum here is bounded on its own.
2. **Order.** The sums are bounded in the order (a), (b), (c), (d). Sum (d) needs a lower
   bound on `ŝ²`, which comes from (a) to (c), so the argument is not circular.

The fact underneath, stated plainly: how a Gaussian grows off the real axis.

```text
(z − μ*)² = (u − μ*)² − v² + 2i(u − μ*)v
|e^w| = e^{Re w}            for any complex w
⇒ |π(u + iv)| = π(u) · e^{v²/2σ²}
```

Moving a Gaussian of variance `σ²` a distance `v` off the axis multiplies its size by
`e^{v²/2σ²}`. This works for every Gaussian.

The condition for (a) to (d), made explicit. Each integrand is a Gaussian times a
polynomial. No division, square root, log or non-integer power appears, so each is
analytic at every complex `z`. The size bounds below are a Gaussian in `u` times a
polynomial, so each integrand tends to 0 as `|u| → ∞` throughout the strip.

### (a) The prior's total mass, `m_π = Σ_x π_i`

The integrand is `f(z) = π(z)`.

```text
∫ |π(u + iv)| du = e^{v²/2σ²} · ∫ π(u) du = e^{v²/2σ²}
M ≤ e^{a²/2σ²}                                   largest over |v| < a
```

### (b) The first-moment sum, `Σ_x x_i π_i`

The integrand is `f(z) = z π(z)`, the numerator of `μ̂`.

```text
|z| ≤ |u| + |v| < |u| + a                         triangle inequality
U ~ N(μ*, σ²):  ∫ |u| π(u) du = E|U| ≤ μ* + E|U − μ*| = μ* + σ√(2/π)
M ≤ (μ* + σ√(2/π) + a) · e^{a²/2σ²}
```

`E|U − μ*| = σ√(2/π)` is the mean absolute deviation of a Gaussian.

### (c) The second-moment sum, `Σ_x (x_i − μ̂)² π_i`

The integrand is `f(z) = (z − μ̂)² π(z)`, with `μ̂` held fixed as a real number. It is
the numerator of `ŝ²`.

```text
|(z − μ̂)²| = (u − μ̂)² + v² ≤ (u − μ̂)² + a²
∫ (u − μ̂)² π(u) du = σ² + (μ* − μ̂)²             variance plus squared offset
|μ* − μ̂| ≤ 12σ
M ≤ (145σ² + a²) · e^{a²/2σ²}
```

Why `12σ`. `μ̂` is a weighted average of the grid nodes. The weights `w_i π_i / m_π` are
non-negative and sum to 1, so `μ̂` lies inside the grid box, which runs from `μ* − 12σ`
to `μ* + 12σ`. The true offset is far smaller. Using it would mean assuming `μ̂ ≈ μ*`,
which is part of what has to be proved. The crude bound costs a factor of about 145 in
`M`, which changes nothing against `e^{−945}`.

### (d) The plug-in posterior's mass, `m_Q = Σ_x q_i`

The integrand is `f(z) = q(z)`, a Gaussian with real mean `m_q` and variance `v_q`. The
growth fact applies with `v_q` in place of `σ²`.

```text
M ≤ e^{a²/2v_q}
v_q = (1 − K)ŝ² = ŝ²R̂ / (ŝ² + R̂)
⇒ 1/v_q = 1/(ŝ² + 1/R̂)
R̂  ≥ R₀ = 1
ŝ² ≥ σ²/2                                        uses (a) to (c)
M ≤ e^{a²/σ²} · e^{a²/2R₀}
```

Why `R̂ ≥ R₀`: the noise `R(x) = R₀ + κx²` is at least `R₀` for every real `x`, `μ̂`
included. Why `ŝ² ≥ σ²/2`: once (a) to (c) and their tail terms are bounded (S3, the part
of each integral outside the state box), `ŝ²` differs from `σ²` by far less than `σ²/2`.
This is the only place a later bound leans on an earlier one.

## Step 1.5: the cross sum's trapezoid error

The scan's page 13, where Part 2 and this step start, is dated 25/10/2026. In Part 2
the notes call the Prelims "step 0" and its numbered list "rows" or "lines" (1) to (7).
Their "step 1.3" is the likelihood integrand above.

One state-grid sum is left to prove, the one inside the divergence formula.

It uses the same theorem as steps 1.3 and 1.4, Trefethen and Weideman's bound for
functions that stay smooth off the real axis. There is a problem here. The integrand
contains `log R(x)` and `1/R(x)`. Both fail where `R` is zero, so the strip has to stay
clear of those points.

### The sum

Line (5) of the engine contains

```text
Σ_x q_i (log q_i − log J_i)        with J_i = π_i · N(y; x_i, R(x_i)) / m_π
```

so `log J_i` carries a constant `−log m_π`.

```text
Σ_x q_i (log q_i − log J_i) = Σ_x q_i g(x_i) + m_Q · log m_π
g(x) = log q(x) − log π(x) − log N(y; x, R(x))
```

The second term is two sums already bounded in step 1.4, `m_π` in (a) and `m_Q` in (d).
This step shows the method for bounding the first term, with the integrand
`f(x) = q(x)·g(x)`.

### Symbols

```text
Symbol           Meaning                                              Defined in
y                one observation node                                 step 0, the lattice
s_p              predictive spread √(σ² + 2)                          step 0, the cell
q(x)             plug-in posterior, Gaussian, mean m_q, variance v_q  step 0, row (4)
π(x)             prior, Gaussian, mean μ* = √10, variance σ²          step 0, row (1)
N(y; x, R(x))    sensor likelihood: reading y from state x            step 0, row (3)
R(x)             noise variance, 1 + 0.1x²                            the cell
μ̂, ŝ², R̂, K      grid prior mean and variance, frozen noise,          step 0, rows (2) and (4)
                 Kalman gain
z = u + iv       a complex point, real part u, imaginary part v       step 1.3
a                strip half-width, min(10σ, 1.58)                     the strip-width rule
A₀               1 − 0.1a², the smallest real part of R in the strip  now
Log              principal complex logarithm
```

### Step 1: `g`

```text
Log q(z)          = −½ Log(2πv_q) − (z − m_q)²/2v_q
Log π(z)          = −½ Log(2πσ²)  − (z − μ*)²/2σ²
Log N(y; z, R(z)) = −½ Log(2π) − ½ Log R(z) − (y − z)²/2R(z)
```

Subtract and collect constants:

```text
g(z) =   ½ Log(2πσ²/v_q)        (G1)  constant
       − (z − m_q)²/2v_q        (G2)  posterior quadratic
       + (z − μ*)²/2σ²          (G3)  prior quadratic
       + ½ Log R(z)             (G4)  log of the noise
       + (y − z)²/2R(z)         (G5)  likelihood exponent
```

This formula is the definition of `g` off the axis. Importantly, the engine never takes
the log of `J`. It adds log-densities directly (`gap.py:125` and
`quadrature.py:430-432`). So only this formula is being extended, not the log of a
complex number `J(z)`, which pre-empts any branch-cut problem from the outer log.

The only complex log left is `Log R(z)` in (G4). On the real axis `R(x) > 0`, so
`Log R(x) = log R(x)`.

### Step 2: smoothness in the strip, again

Condition 1 needs `f` analytic (complex-differentiable) in the strip `|v| < a`, with
`f → 0` as `|u| → ∞`.

```text
R(u + iv) = (1 + 0.1(u² − v²)) + i · 0.2uv
Re(R) ≥ 1 − 0.1v² ≥ 1 − 0.1a² = A₀
a ≤ 1.58  ⇒  A₀ ≥ 0.75 > 0
```

- G1, G2 and G3 are polynomials in `z`, so they are analytic everywhere.
- G4: `Log(w)` is analytic wherever `w` avoids zero and the negative real axis.
  `Re(R) ≥ 0.75` keeps `R(z)` in the right half-plane, so `Log R(z)` is analytic and
  `|arg R(z)| < π/2`.
- G5: `1/R(z)` is analytic wherever `R ≠ 0`. `Re(R) ≥ 0.75` rules that out.
- `q(z)` is a Gaussian, so it is analytic everywhere.

So `f = q·g` is analytic in the strip. The decay condition follows from step 4.

### Step 3: three facts

```text
(F1)  |q(u + iv)| = q(u) · e^{v²/2v_q}
(F2)  |(z − c)²| = |z − c|² = (u − c)² + v²         for any real c
(F3)  ∫ q(u)(u − c)² du = v_q + (m_q − c)²          for any real c
```

- F1 is the growth fact from step 1.4, applied to `q`. To summarise: moving a Gaussian
  a distance `v` off the axis scales it by `e^{v²/(2·variance)}`.
- F2 holds because the modulus of a square is the square of the modulus.
- F3 is variance plus squared offset, with `q` integrating to 1 along the axis.

### Step 4: bounding each piece

Condition 2 needs `∫|f(u + iv)| du ≤ M` for every `|v| < a`. By F1 and the triangle
inequality,

```text
∫|f(u + iv)| du ≤ e^{v²/2v_q} · ∫ q(u) |g(u + iv)| du
               ≤ e^{a²/2v_q} · (B1 + B2 + B4 + B5)
```

where `B_k` bounds `∫ q(u) |G_k| du`.

**B1.** `σ²/v_q = σ²/ŝ² + σ²/R̂` lies between ½ and `2 + σ²`. So `2πσ²/v_q > 1`, the
log is positive, and

```text
B1 = ½ Log(2π(2 + σ²))
```

**B2, the posterior quadratic.** Using F2, then F3 with `c = m_q`:

```text
∫ q · ((u − m_q)² + a²)/2v_q = (v_q + a²)/2v_q = ½ + a²/2v_q
B2 = ½ + a²(2 + σ²)/2σ²
```

**B3, the prior quadratic.** Again F2 and F3, but with `c = μ*`:

```text
B3 = (2σ² + (12σ + K·9s_p)² + a²)/2σ²
```

The `12σ` from `μ̂` dominates here. It is a factor given away, the same as in step
1.4 (c).

**B4, the log of the noise.** The modulus of a complex log is at most its two parts
summed.

```text
|Log R| ≤ |log|R|| + |arg R| ≤ |log|R|| + π/2
```

`|R|` has bounds on both sides:

```text
|R| ≥ Re(R) ≥ A₀
|R| ≤ 1 + 0.1|z|² = 1 + 0.1(u² + v²)
```

Since `A₀ ≤ 1 ≤` the upper bound, `|log|R||` is at most
`−log A₀ + log(1 + 0.1(u² + a²))`. Then `log(1 + t) ≤ t`, and F3 with `c = 0`, give

```text
B4 = ½(−log A₀ + π/2 + 0.1(2σ² + (μ* + 12σ + K·9s_p)² + a²))
```

The step `log(1 + t) ≤ t` is a factor given away. It is cheap because `t` is always
small.

**B5, the likelihood exponent.** F2 on the top and `|R| ≥ A₀` on the bottom, then F3
with `c = y`:

```text
|(y − z)²/2R(z)| ≤ ((y − u)² + a²)/2A₀
B5 = (2σ² + (9s_p + 12σ)² + a²)/2A₀
```

From the table in step 3, `1/v_q ≤ (2 + σ²)/σ²`, so the growth factor is

```text
e^{a²/2v_q} ≤ e^{a²/σ² + a²/2}
```

### Step 5: put it all together

```text
M ≤ e^{a²/σ² + a²/2} · B,        B = B1 + B2 + B3 + B4 + B5
trapezoid error (whole real line) ≤ 2M/(e^{2πa/h_x} − 1)
```

| Piece | `σ ≤ 0.158` (worst) | `σ = 0.7` |
| --- | --- | --- |
| B1, constant | 1.27 | 1.38 |
| B2, posterior quadratic | 101.75 | 6.84 |
| B3, prior quadratic | 176.7 | 246.5 |
| B4, log of the noise | 2.66 | 18.4 |
| B5, likelihood exponent | 145.7 | 342.7 |
| B, total | 428 | 616 |
| growth, `a²/σ² + a²/2` | 101.25 | 6.34 |
| `2πa/h_x` | 4189 | 945.5 |
| error | `< e^{−4080} ≈ 10^{−1771}` | `< e^{−932} ≈ 10^{−404}` |

These columns cover all 15 spreads. For `σ ≤ 0.158` the strip is `a = 10σ`. Then
`2πa/h_x = 4189` is fixed and the growth sits between 100 and 101.25. `B` stays between
309 and 428 across this range. Above 0.158 the strip is capped at 1.58 and the log of
the error is about `−662/σ + 2.5/σ²`, which increases with `σ` once `σ > 0.005`. So
`σ = 0.7` is the worst case.

## Step 1.6: the state tails

Steps 1.3 to 1.5 bounded the gap between an infinite trapezoid sum and the integral
over the whole real line. The notes add that this came out about as well as it could
have.

The engine sums only the 1601 nodes in the box. To round off the work, the nodes past
the box and the half weights at its two ends have to be covered too. Added to the Route
B results, that gives the full state-grid error on each of the six sums.

Step 1 wrote the state-grid error as S1 (box sum minus box integral) plus S3 (the
integral outside the box). Route B never uses the box integral.

```text
Σ_box f − ∫_ℝ f = [ h Σ_{j∈ℤ} f(x_j) − ∫_ℝ f ]          Route B (steps 1.3 to 1.5)
                 − h Σ_{j<0 or j>1600} f(x_j)            nodes past the box
                 − (h/2)(f(x₀) + f(x₁₆₀₀))               half weights at the ends
```

Here `x_j = x₀ + jh` continues the lattice past both edges. `Σ_box f` is the engine's
trapezoid sum, and the other two lines are what I am calling "the tail".

### Symbols

```text
φ(t)          standard normal density e^{−t²/2}/√(2π)
t             position measured in prior widths, (x − μ*)/σ. Box edges at t = ±12
τ             position measured in posterior widths, (x − m_q)/√v_q
n             number of posterior widths the nearest box edge is from m_q
E             an envelope: a simple function lying above |f| on the tail
e₀, e₁, e₂    the grid errors on the three prior sums
p*(y)         the true density of readings, ∫π(x) N(y; x, R(x)) dx
ε_J           the relative error of m_J, −1
```

Two lemmas are stated now. Both gain an explicit check in Python, so any reviewer can
see they hold.

**Lemma 1. A decreasing envelope's node sum lies below its integral.** Suppose
`|f| ≤ E` past the right edge `x_N`, and `E` is decreasing there. Then

```text
h Σ_{j>N} |f(x_j)| ≤ ∫_{x_N}^∞ E(x) dx
```

The reason is that `E(x_j) ≤ E(x)` for every `x` in `[x_{j−1}, x_j]`, so
`h·E(x_j) ≤ ∫_{x_{j−1}}^{x_j} E`. Add over `j`. One side's tail is therefore at most
`∫_{x_N}^∞ E + (h/2)·E(x_N)`, and the left side is the mirror image.

**Lemma 2. Gaussian tail integrals.** For `n > 0`:

```text
(L2a)  ∫_n^∞ φ(t) dt     ≤ φ(n)/n
(L2b)  ∫_n^∞ t·φ(t) dt   = φ(n)
(L2c)  ∫_n^∞ t²·φ(t) dt  = n·φ(n) + ∫_n^∞ φ  ≤ (n + 1/n)·φ(n)
```

- (L2a): `t/n ≥ 1` on the range, so `∫φ ≤ ∫(t/n)φ = φ(n)/n`.
- (L2b): `φ′(t) = −tφ(t)`.
- (L2c): integrate `t·(tφ(t))` by parts, then use L2a.

**Units.** For the prior, `π(x) dx = φ(t) dt` and the spacing becomes `h/σ = 0.015`. So
one side's tail is at most `∫_12^∞ E dt + 0.0075·E(12)`.

### Part A: the four prior-side tails

Both edges sit at `|t| = 12`, and `φ(12) = 2.15 × 10^{−32}`.

```text
(a) m_π             E(t) = φ(t)                      for |t| ≥ 12
                    above |f|:    it is π, in t units
                    decreasing:   φ falls from t > 0
                    both tails:   2φ(12)(1/12 + 0.0075) = 3.9e−33

(b) Σxπ             E(t) = (μ* + σ|t|)·φ(t)
                    above |f|:    |x| ≤ μ* + |x − μ*|
                    decreasing:   the derivative is φ(t)(σ − tμ* − σt²), negative for t ≥ 12
                    both tails:   2φ(12)(μ*/12 + σ + 0.0075(μ* + 12σ)) = 4.5e−32

(c) Σ(x − μ̂)²π      E(t) = 4σ²t²·φ(t)
                    above |f|:    |x − μ̂| ≤ σ|t| + 12σ ≤ 2σ|t| when |t| ≥ 12
                    decreasing:   the derivative is 4σ²t·φ(t)·(2 − t²), negative for t > √2
                    both tails:   8σ²φ(12)(12 + 1/12 + 0.0075·144) = 1.1e−30

m_J numerator, Σf_y E(t) = φ(t)/√(2π)
                    above |f|:    N(y; x, R) ≤ (2πR)^{−½} ≤ (2π)^{−½}, since R ≥ 1
                    decreasing:   as (a)
                    both tails:   1.6e−33
```

The worst `σ` is 0.7 for (b) and (c), and the others do not depend on `σ`. The Route B
errors on these four sums are below `10^{−406}` (steps 1.3 and 1.4).

### Part B: pin the grid prior's mean and variance

This part turns the tails from Part A into bounds on how far `μ̂`, `ŝ²`, `R̂` and `K`
sit from their true values.

First write each prior sum as its true integral plus a grid error:

```text
m_π          = 1 + e₀
Σxπ          = μ* + e₁
Σ(x − μ̂)²π   = σ² + (μ̂ − μ*)² + e₂
```

The third integral is the prior's variance plus the squared offset, the same as F3 in
step 1.5. Now divide:

```text
μ̂ − μ*      = (e₁ − μ*·e₀)/(1 + e₀)                          ⇒  |μ̂ − μ*| ≤ 6e−32
ŝ²/σ² − 1   = ((μ̂ − μ*)²/σ² + e₂/σ² − e₀)/(1 + e₀)           ⇒  |ŝ²/σ² − 1| ≤ 3e−30
```

What can now be said:

- `σ²/2 ≤ ŝ² ≤ 2σ²` holds with 29 decades to spare. This closes the dependency marked
  in steps 1.4 (d) and 1.5.
- `|R̂ − R̄| ≤ 4e−32`. `R̂ − R̄ = 0.1(μ̂ − μ*)(μ̂ + μ*)` and `|μ̂ + μ*| ≤ 6.33`.
- `K` is within a relative `1e−29` of `K* = σ²/(σ² + 2) = σ²/s_p²`.

### Part C: where the plug-in posterior sits

The last two sums are centred on the posterior mean `m_q`, not on `μ*`. An extreme
reading pulls `m_q` towards the edge of the box. This part checks whether that is
something to worry about.

From step 0, row (4):

```text
m_q − μ*   = (1 − K)(μ̂ − μ*) + K(y − μ*)
|m_q − μ*| ≤ |μ̂ − μ*| + K·9s_p              every node has |y − μ*| ≤ 9s_p
```

With the true values `K* = σ²/s_p²` and `v_q* = (1 − K*)σ² = 2σ²/s_p²`:

```text
K*·9s_p = 9σ²/s_p
√v_q*   = σ√2/s_p
n*      = (12σ − 9σ²/s_p)/(σ√2/s_p) = (12s_p − 9σ)/√2
```

- `n*` is the gap from `m_q` to the nearer box edge at the most extreme reading, in
  posterior widths.
- Meaning: the posterior never gets closer to the box edge than `n` of its own widths.

The pinned values from Part B move `n` by less than `1e−27`.

| `σ` | 0.005 | 0.084 | 0.243 | 0.492 | 0.7 |
| --- | --- | --- | --- | --- | --- |
| `n` | 12.0 | 11.5 | 10.6 | 9.57 | 8.93 |

`n` falls as `σ` rises. The derivative of `12s_p − 9σ` is `12σ/s_p − 9`, which is
negative because `σ/s_p < 0.45`. So `σ = 0.7` is the worst case.

Note. Step 1.5's Route B bounds used the crude `|m_q − μ*| ≤ 12σ + K·9s_p`. That is
still valid. Only the tail work needs the sharp version.

### Part D: the two posterior-side tails

First change units to `τ`. Then `q(x) dx = φ(τ) dτ` and the spacing becomes
`h_τ = 0.015σ/√v_q = 0.015s_p/√2 ≤ 0.0168`. So the edge term is at most `0.0084·E(n)`.
Both box edges sit at `|τ| ≥ n`.

**(d) `m_Q`.** The envelope is `φ(τ)`. Both tails are at most `2φ(n)(1/n + 0.0084)`,
which is `4.4e−19` at `σ = 0.7`.

**The cross sum.** The integrand is `q(x)·g(x)` from step 1.5. On the real line, bound
`|g|` one piece at a time in terms of `τ`:

```text
Piece                    Bound on the real line    Reason
G1, constant             1.38                      step 1.5, B1
G2, (x − m_q)²/2v_q      τ²/2                      by definition
G3, (x − μ*)²/2σ²        τ² + 16                   (p + r)² ≤ 2p² + 2r² with p = √v_q·τ,
                                                   r = m_q − μ*. Then v_q < σ² and
                                                   |m_q − μ*| ≤ 9σ²/s_p ≤ 4σ
G4, ½ log R(x)           3.6 + 0.04τ²              0 ≤ ½ log(1 + 0.1x²) ≤ 0.05x², then
                                                   x² ≤ 2m_q² + 2v_qτ² with |m_q| ≤ 5.97
                                                   and v_q ≤ 0.4
G5, (y − x)²/2R(x)       162 + 0.4τ²               R ≥ 1, then (p + r)² ≤ 2p² + 2r².
                                                   |y − m_q| = (1 − K)|y − μ̂|
                                                   ≤ (2/s_p²)·9s_p = 18/s_p ≤ 12.73
```

Why `v_q < σ²`: `v_q = (1 − K)ŝ²`, and `K ≥ 1e−5` dwarfs the `3e−30` by which `ŝ²` can
exceed `σ²`.

Adding the rows gives `|g| ≤ 183 + 2τ²` at every `σ` and every node. The envelope is
`E(τ) = φ(τ)(183 + 2τ²)`. Its derivative is `τφ(τ)(4 − 183 − 2τ²)`, negative for
`τ > 0`. Lemma 2 (L2a and L2c) then gives

```text
both tails ≤ 2φ(n) · [183/n + 2(n + 1/n) + 0.0084·(183 + 2n²)]
```

That is `1.5e−16` at `σ = 0.7`, `1.4e−21` at `σ = 0.35` and `2.7e−30` at `σ = 0.005`.

Factor given away. These are worst-node bounds. Only readings near the observation
box's edge pull `m_q` near the state box's edge, and those readings carry almost no
weight in line (6). Weighting by `p*(y)` would cut this by many decades, so it can
comfortably be scrapped.

### Part E: the relative error in `m_J`, for when step 2 takes its log

Step 2 (to come) needs `|ε_J| ≤ ½` at every node, so that `log(1 + ε_J)` stays
controlled. Part A gave the absolute error. This part gives `p*(y)` a floor.

```text
p*(y) ≥ ∫_{|x − μ*| ≤ σ} π(x) · N(y; x, R(x)) dx
      ≥ 0.683 · (2πR_max)^{−½} · e^{−(9s_p + σ)²/2R_min}

R_min = 1 + 0.1(μ* − σ)²        R_max = 1 + 0.1(μ* + σ)²
```

- 0.683 is the prior mass within one `σ` of `μ*`.
- `R_min` and `R_max` are the range of `R` on that window. `R` is monotone there
  because `μ* − σ > 0`.
- `9s_p + σ` is the largest `|y − x|` with `y` in the observation box and `x` in the
  window.
- Meaning: a crude floor.

Then `m_J = (p* + δ_J)/(1 + e₀)` with `|δ_J| ≤ 1.6e−33` from Part A, so

```text
|ε_J| ≤ (1.6e−33/floor + |e₀|)/(1 − |e₀|)
```

At `σ = 0.7` the floor is `1.65e−31`, giving `|ε_J| ≤ 0.0094`. For `σ ≤ 0.35`,
`|ε_J| ≤ 7e−11`.

### Decision 2: carry the joint tail as an absolute error

Carrying the level of rigour I have built into cpomdp, and because the Python code that
tests this involves agent authoring, the correct decision here is to carry the joint
tail as an absolute error. The floor is far below the true `p*` at the box edge, so
`ε_J` is very loose. That does not matter. Line (6) multiplies each node's log error by
`m_J ≈ p*`, so what reaches `value` is about `p*·ε_J`, which is the absolute error
`1.6e−33`. The floor only has to keep `ε_J` under ½, which it does, comfortably.

The same bound lets `KL_grid` at the outermost node be off by about 0.01 nats at
`σ = 0.7`.

### Part F: the state grid totalled

At `σ = 0.7`:

| Sum | Route B (steps 1.3 to 1.5) | Tail (this step) | Total |
| --- | --- | --- | --- |
| `m_π` | `< 1e−404` | `3.9e−33` | `3.9e−33` |
| `Σxπ` | `< 1e−404` | `4.5e−32` | `4.5e−32` |
| `Σ(x − μ̂)²π` | `< 1e−404` | `1.1e−30` | `1.1e−30` |
| `Σf_y` (inside `m_J`) | `< 1e−404` | `1.6e−33` | `1.6e−33` |
| `m_Q` | `< 1e−404` | `4.4e−19` | `4.4e−19` |
| cross sum | `< 1e−404` | `1.5e−16` | `1.5e−16` |

Meaning: the state-grid error comes from the plug-in posterior's tails at the most
extreme readings. At worst it is `1.5e−16`, four decades under the measured `1.8e−12`
and eleven under the bar of `5.96e−5`.

## Step 1.7: readings outside the observation box

The scan's page 30, where this step starts, is dated 27/10/2026.

The engine only averages over readings inside `|y − μ*| ≤ 9s_p` and leaves the rest. So
two things have to be bounded: how likely those readings are, and their average squared
distance from `μ*`.

The reason for doing this now is that step 2 (to come) needs both. `KL` keeps growing
as readings get more extreme, so the missing contribution is `∫_out p*·KL`. Step 2
bounds `KL` by `a + b(y − μ*)²`, so that integral becomes `a` times the first quantity
plus `b` times the second.

I want to mark an entry here, made on a train. cpomdp demands a level of rigour because
of the nature of the work it is trying to achieve, and the `p*` programme is no
different. In a world where AI is writing more code, and in the `p*` programme's case a
lot of the SymPy work, these need to be checked by hand. The validated-numerics
community does these kinds of proofs in papers routinely. I am yet to see an example of
this in applied ML or neuroscience. That is not to say it does not exist, only that it
does not seem to be common practice. With the claims the `p*` programme is working
towards, this justifies the work to myself.

Anyone reviewing this work should take particular care over this part.
It will be harder than the state tails. The reasons are that `p*` is a mixture of
Gaussians, and states further from `μ*` have larger noise `R(x)`. So `p*` has a heavier
tail than any one Gaussian. At `σ = 0.7`, a single Gaussian with spread `s_p` puts
`2.3e−19` outside the box, but the true figure is `1.1e−11`, about `10⁸` times more.

The idea. Sort the states into thin shells by their distance from `μ*`. Within a shell
both the state's offset and its noise have caps. A reading lands outside the box only
if the noise draw covers the remaining gap. Add up the shells, each weighted by its
prior mass.

### New symbols

```text
X, Z, Y    true state from the prior, an independent standard normal draw, and the
           reading Y = X + √R(X)·Z
W          the reading's distance from the prior mean, |Y − μ*|
w₀         the observation box's half-width, 9s_p
P_out      the probability a reading falls outside the box, P(W > w₀)
M₂         the tail second moment, E[W²·1{W > w₀}]
1{·}       1 when the condition holds, 0 otherwise
Δ          shell width in prior widths, 0.25
ℓ_j        outer edge of shell j, j·Δ. Shell j holds the states with
           ℓ_{j−1} ≤ |x − μ*|/σ < ℓ_j
J          number of shells
π_j        the prior mass of shell j
R_j        the largest noise variance in shell j
g_j        the gap the noise has to cover from shell j, in noise widths
Φ̄(t)       P(Z > t) = ½·erfc(t/√2)
φ(t)       standard normal density (step 1.6)
```

### Part A: both quantities as integrals over states

```text
P_out = ∫ π(x) · P(|x − μ* + √R(x)·Z| > w₀) dx
M₂    = ∫ π(x) · E[(x − μ* + √R(x)·Z)² · 1{|x − μ* + √R(x)·Z| > w₀}] dx
```

Given `X = x`, the reading is `x + √R(x)·Z`, with `Z` independent of `X`. Each quantity
is an integral over the joint density of state and reading, and integrating over the
reading first is Tonelli's theorem. The swap is allowed because every integrand is
non-negative.

### Part B: the bound for a single state in shell `j`

Take a state `x` in shell `j`, so `|x − μ*| < ℓ_jσ`. Use only shells with
`ℓ_jσ < w₀`.

The noise cap:

```text
R(x) ≤ R_j := 1 + 0.1(μ* + ℓ_jσ)²
```

The event inclusion. A reading outside the box forces a large noise draw:

```text
|x − μ* + √R(x)·Z| > w₀
  ⇒ √R(x)·|Z| > w₀ − |x − μ*|                 triangle inequality
  ⇒ √R(x)·|Z| > w₀ − ℓ_jσ                     |x − μ*| < ℓ_jσ
  ⇒ |Z| > (w₀ − ℓ_jσ)/√R_j =: g_j             R(x) ≤ R_j and w₀ − ℓ_jσ > 0
```

The squared distance on the same event:

```text
(x − μ* + √R(x)·Z)² ≤ (|x − μ*| + √R(x)·|Z|)² ≤ (ℓ_jσ + √R_j·|Z|)²
```

The per-state bounds, taking the expectation over `Z`:

```text
P(|x − μ* + √R(x)·Z| > w₀) ≤ P(|Z| > g_j) = 2Φ̄(g_j) =: p_j
E[(·)² · 1{·}] ≤ E[(ℓ_jσ + √R_j·|Z|)² · 1{|Z| > g_j}] =: m_j
m_j = 2[(ℓ_jσ)²·Φ̄(g_j) + 2ℓ_jσ√R_j·φ(g_j) + R_j·(g_jφ(g_j) + Φ̄(g_j))]
```

The `m_j` line comes from expanding the square and using three Gaussian tail moments:

- `E[1{Z > g}] = Φ̄(g)`
- `E[Z·1{Z > g}] = φ(g)` (step 1.6, L2b)
- `E[Z²·1{Z > g}] = gφ(g) + Φ̄(g)` (step 1.6, L2b, the equality part)

Each is doubled for the two signs of `Z`.

A margin note says the indicator is written two ways on the page, and that both mean
the same.

### Part C: add up the shells

The prior mass of shell `j` is `π_j = 2(Φ̄(ℓ_{j−1}) − Φ̄(ℓ_j))`. With the last shell edge
`ℓ_J`:

```text
P_out ≤ Σ_{j=1}^{J} π_j·p_j + 2Φ̄(ℓ_J)
M₂    ≤ Σ_{j=1}^{J} π_j·m_j + 2[3Φ̄(ℓ_J) + 1.2σ²·(ℓ_Jφ(ℓ_J) + Φ̄(ℓ_J))]
```

The final term covers states beyond `ℓ_J`.

- For `P_out`, bound the conditional probability by 1, which leaves the prior's own
  tail.
- For `M₂`, bound the full conditional second moment,
  `E[(Y − μ*)² | x] = (x − μ*)² + R(x)`. In prior widths `t`,
  `R(x) = 1 + 0.1(μ* + σt)² ≤ 1 + 0.2μ*² + 0.2σ²t² = 3 + 0.2σ²t²`. This uses
  `(p + r)² ≤ 2p² + 2r²` and `0.2μ*² = 2`. So `(x − μ*)² + R(x) ≤ 3 + 1.2σ²t²`, which
  then integrates with Lemma 2.

Shell choices. `Δ = 0.25`. `ℓ_J` is the largest multiple of `Δ` that is at most 40 and
keeps `ℓ_Jσ < w₀`. At `σ = 0.7` that is `ℓ_J = 20.25`, with 81 shells. Below `σ = 0.35`
it is `ℓ_J = 40`, with 160 shells. Any width and any cut-off give a valid bound, so this
is purely a choice. A smaller `Δ` is tighter.

Factor given away. Each shell is charged its worst state for both the offset and the
noise.

A single split at `Lσ` (essentially the one-shell case) comes out at 4500 times the
true value at `σ = 0.7`. Shells of width 0.25 come out at 7 times, so the extra effort
is worth it.

### Part D: the numbers

"True" means adaptive quadrature in Python. It is not certified in the warrantlib sense
and serves purely as a sanity check here.

| `σ` | `P_out` bound | `P_out` true | `M₂` bound | `M₂` true |
| --- | --- | --- | --- | --- |
| 0.005 | `2.47e−19` | `2.26e−19` | `4.10e−17` | `3.75e−17` |
| 0.042 | `5.21e−19` | `2.62e−19` | `8.65e−17` | `4.35e−17` |
| 0.120 | `4.74e−18` | `1.03e−18` | `7.93e−16` | `1.72e−16` |
| 0.243 | `4.81e−16` | `7.74e−17` | `8.28e−14` | `1.33e−14` |
| 0.492 | `1.31e−12` | `1.88e−13` | `2.49e−10` | `3.58e−11` |
| 0.7 | `7.59e−11` | `1.07e−11` | `1.62e−8` | `2.29e−9` |

- The bound holds at all 15 spreads, at 1.1 to 7.1 times the truth.
- `P_out ≥ 1.1e−11` at `σ = 0.7`, the measured box deficit.
- At small `σ` the tail is nearly Gaussian. `R(x)` barely varies across the prior, and
  the bound sits within 10% of the truth.

The true `∫_out p*·KL` at `σ = 0.7` comes to about `2e−12`, which matches the measured
field of `1.8e−12`. So the measured error at `σ = 0.7` is almost entirely readings
dropped at the observation box's edge.

The scan's page 36 is dated 30/11/2026.

At `σ = 0.7` the largest shells sit about 4 prior widths out, where the noise variance
has more than doubled (`R ≈ 4.8` against `R̄ = 2`). Ordinary noise from states a little
way out matters more than extreme noise from typical states, where typical means the
states holding most of the prior mass, within about 2 prior widths of `μ*`.

Check:

```text
Φ̄(4.00) = 3.167e−5        Φ̄(4.25) = 1.069e−5        Φ̄(5.142) = 1.36e−7

π₁₇      = 2(Φ̄(4.00) − Φ̄(4.25))              = 4.20e−5
R₁₇      = 1 + 0.1(3.1623 + 0.7·4.25)²         = 4.767
g₁₇      = (14.202 − 2.975)/√4.767             = 5.142
p₁₇      = 2Φ̄(5.142)                           = 2.72e−7
π₁₇·p₁₇                                        = 1.14e−11
```

One shell alone contributes nearly the whole measured deficit, `1.1e−11`.

## Step 1.8: the trapezoid error on the observation grid

The engine averages over 401 reading nodes with the trapezoid rule. The plan here is to
bound that rule's error on both sums in line (6) of step 0: the total predictive mass
and the predictive-weighted divergence. The divergence contains `log p*(y)`, which stops
being smooth wherever `p*` has a complex zero. So the key result is Lemma 3: `p*` has no
zeros near the box.

### Decision 4: Euler–Maclaurin on the observation axis

Made now, after researching: Euler–Maclaurin on the observation axis, replacing Route B.
Route B, the strip theorem used on the state axis, would need `p*` to be zero-free along
the whole real line, and no finite computation can certify that. Euler–Maclaurin only
needs a bounded rectangle around the box, and it bounds the engine's finite sum
directly.

### Symbols

```text
a, b               box edges, μ* ± 9s_p
h                  reading-grid spacing, 0.045s_p
T_h(f)             trapezoid sum of f over [a, b]
y = u + iη         a complex reading
t                  |μ − μ*|
r                  disc radius, 0.4
Ω                  closed rectangle a − r ≤ u ≤ b + r, |η| ≤ r
K, v               exact plug-in gain and variance: K = σ²/s_p², v = 2σ²/s_p²
q_y                exact plug-in posterior, mean m_y = μ* + K(y − μ*), variance v
p(x|u), E_{x|u}    exact posterior for a real reading u, and an average under it
ψ(x)               the reading's pull on state x, (u − x)/R(x)
ψ̄(u), V(u)         mean and variance of ψ under p(x|u)
B_k, B_k(t)        Bernoulli numbers and polynomials
L(y)               the analytic logarithm of p* on Ω
```

### Part A: the two integrands

This names the exact functions that line (6) of step 0 sums, in exact form.

```text
f_D(y) = p*(y)                     denominator of line (6)
f_N(y) = p*(y) · KL(y)             numerator of line (6)
KL(y)  = P(y) + log p*(y)
P(y)   = E_τ[G(τ, y)],             τ standard normal,  x = m_y + √v·τ
G      = ½ log(πs_p²) − τ²/2 + (x − μ*)²/2σ² + ½ log R(x) + (y − x)²/2R(x)
```

- The engine sums the grid versions of these. The difference is step 2.
- Measuring `x` in posterior widths turns `q_y(x) dx` into `φ(τ) dτ`, which gives the
  split.
- At complex `y` this formula defines `P`. It is analytic wherever `Re R(x) > 0`, which
  a later step covers.

### Part B: the error formula

State the trapezoid error exactly and turn derivatives into sizes.

Euler–Maclaurin (DLMF 2.10.1, spacing `h`, any `m ≥ 1`):

```text
T_h(f) − ∫_a^b f = Σ_{s=1}^{m−1} B_{2s} h^{2s}/(2s)! · (f^{(2s−1)}(b) − f^{(2s−1)}(a)) + R_m
|R_m| ≤ (b − a) · h^{2m} · |B_{2m}|/(2m)! · max|f^{(2m)}|
```

- In English: the error is a set of end-point corrections plus a remainder.
- On each unit interval, `B_{2m} − B_{2m}(t)` keeps one sign and integrates to
  `B_{2m}`. This is the remainder bound.

Cauchy's estimate. If `f` is analytic on a closed disc of radius `r` and `|f| ≤ M` on
its circle, then

```text
|f^{(k)}(u)| ≤ k! · M/r^k
```

A side note on why Cauchy's, dated 16 December 2026. Euler–Maclaurin needs derivatives
of `f` up to the 38th, and I am not doing that by hand for `p* log p*`. The notes add
that an AI could perhaps do it in a review. Cauchy's estimate bounds any derivative at a
point using only the size of `f` on a small circle around that point. So two things are needed: `f` analytic on every circle used, and a
bound on `|f|` there.

Justification. Cauchy's integral formula gives

```text
f^{(k)}(u) = k!/(2πi) ∮ f(z)/(z − u)^{k+1} dz
```

around the circle `|z − u| = r`. On that circle `|f| ≤ M` and `|z − u| = r`, and the
circle is `2πr` long. So

```text
f^{(k)}(u) ≤ k! · M/r^k
```

- Which circles. The end-point terms need derivatives at `a` and `b` only. They use the
  end discs, which gives `M_edge`. Any remainder needs a derivative at every `u` in
  `[a, b]`. It uses every disc along the box. All discs sit inside `Ω`, so `M_Ω` covers
  them.
- `f` is analytic on `Ω`. `p*` is entire (analytic on the whole complex plane) because
  it is an average of Gaussians in `y`. `log p*` only fails where `p* = 0`, and Lemma 3
  rules that out on `Ω`. `P(y)` only fails where `Re R(x) ≤ 0`. It will be shown that
  `Re R ≥ A_η > 0` on `Ω`.

Back to the main work. Every disc of radius `r` centred in `[a, b]` lies inside `Ω`, so

```text
ε ≤ 2r · M_edge · Σ_{s=1}^{m−1} (|B_{2s}|/2s) · (h/r)^{2s}
    + (b − a) · |B_{2m}| · (h/r)^{2m} · M_Ω
```

- `M_Ω` is the largest `|f|` on `Ω`. `M_edge` is the largest `|f|` on the two discs
  centred at `a` and `b`.
- `h/r` lies between 0.159 and 0.178, so each order gains `(h/r)² ≤ 0.032`.
- Lemma 3's constant `1 − 5r² − (e^{r²/2} − 1)` must stay positive, which needs
  `r < 0.4255`.
- Cauchy's estimate needs analyticity on a neighbourhood of `Ω`. `p*` has no zeros on
  the compact set `Ω` and its zero set is closed, so a slightly larger open rectangle is
  also zero-free.

### Part C: `p*` off the real axis

Write `p*` at a complex reading as a posterior average.

```text
p*(u + iη)/p*(u) = E_{x|u}[e^{η²/2R(x)} · e^{−iηψ(x)}]
```

- This comes from expanding `(u + iη − x)²` inside `N`.
- `|p*(u + iη)| ≤ e^{η²/2} · p*(u)`, since `R ≥ 1`.
- `ψ̄(u) = −(log p*)′(u)`.
- If `ψ` is spread widely (large `V`), the phases can cancel and `p*` can vanish. If
  `V` is small, they line up.

### Part D: Lemma 3, `p*` has no zeros near the box

It proves that `p*` stays away from zero on `Ω`. This is a computer-assisted proof by
exhaustion: certified values at finitely many points, with hand bounds covering the
gaps between them. The scan leaves a gap here for where the code is, to be filled in
once it is written.

Statement. At each of the 15 spreads, for `|u − μ*| ≤ 9s_p + 0.4` and `|η| ≤ 0.4`:

```text
|p*(u + iη)| ≥ 0.1167 · p*(u) > 0
```

**D1.** Write the ratio as `e^{−iηψ̄} · ρ̃`, with

```text
ρ̃ = E_{x|u}[e^{η²/2R} · e^{−iη(ψ − ψ̄)}]
```

Then `|p*(u + iη)| = |ρ̃| · p*(u)`.

**D2.**

```text
Re ρ̃ ≥ E[cos(η(ψ − ψ̄))] − (e^{η²/2} − 1)
     ≥ 1 − η²V/2 − (e^{η²/2} − 1)
```

- Write `e^{η²/2R} = 1 + δ` with `0 ≤ δ ≤ e^{η²/2} − 1`.
- `cos t ≥ 1 − t²/2`.

**D3.** If `V ≤ 10`: `Re ρ̃ ≥ 1 − 0.8 − (e^{0.08} − 1) = 0.1167`.

**D4.** `V ≤ 8.13` on the whole range.

1. Certified grid values. Ball arithmetic (Arb) evaluates `V` at points 0.04 apart,
   with one extra point past each end. That is 10,047 points across 15 spreads, and the
   largest upper end is 0.309.
2. How fast `V` can change.

   ```text
   V′ = 2Cov(ψ, 1/R) − E[(ψ − ψ̄)³]
   |V′| ≤ √V + 2SV,        S = |u| + 1/(2√κ) = |u| + 1.5812
   ```

   - The first line uses `d/du E[h] = E[∂_u h] − Cov(h, ψ)`.
   - `Var(1/R) ≤ ¼` (Popoviciu's inequality), and `|ψ − ψ̄| < 2 max|ψ|`.
3. Filling the gaps. On the range `|u| ≤ 17.79`, so `S ≤ 19.38`, and `|V′| ≤ 391` while
   `V ≤ 10`. Take the first point where `V` would reach 10. Before it,
   `V ≤ 0.309 + 391 × 0.02 = 8.13`, which is a contradiction.

**D5. The analytic log.**

```text
L(u + iη) = log p*(u) − iηψ̄(u) + Log ρ̃(u, η)
|L| ≤ |log p*(u)| + |η|·S + 2.15 + π/2
```

- Both sides are continuous logs of `p*(u + iη)` and agree at `η = 0`, so they agree on
  the whole segment.
- `|log|ρ̃|| ≤ log(1/0.1167) ≤ 2.15`.
- `Re ρ̃ > 0` gives `|arg ρ̃| < π/2`.

The scan's page 44 is the sheet of page 43 scanned again, with Part E started under
`D5`. Part E is dated 28/12/2026.

### Part E: prediction of how large each integrand could get

Part B's error formula needs two sizes for each integrand: its largest value on the
rectangle `Ω`, and its largest value on the two end discs.

Symbols:

```text
A_η                   a floor on Re R(x) off the real axis, 1 − 0.1K²η²
P̄(t, η)               the bound on |P(u + iη)|, with t = |u − μ*|
d_j                   the least distance from a reading to shell j, t − ℓ_jσ
n_j                   the largest the likelihood can be for a state in shell j
p̂(t)                  the bound on p*(u) for readings at least t from μ*
p̂_e                   p̂ at the inner edge of the end discs, p̂(9s_p − 0.4)
S_max                 the largest S on Ω, μ* + 9s_p + 0.4 + 1.5812
M_Ω(D), M_Ω(N)        bounds on |f_D| and |f_N| over Ω
M_edge(D), M_edge(N)  bounds on |f_D| and |f_N| over the two end discs
```

**E1. Locating where the state sits off the real axis.** Take `y = u + iη` in `Ω`. The
state inside `P` is `x = m_y + √v·τ`, so

```text
Re x      = μ* + K(u − μ*) + √v·τ         Im x      = Kη
Re(y − x) = (1 − K)(u − μ*) − √v·τ        Im(y − x) = (1 − K)η
Re R(x)   = 1 + 0.1[(Re x)² − (Im x)²] ≥ 1 − 0.1K²η² =: A_η
```

- `K ≤ 0.1968` and `|η| ≤ 0.4` give `A_η ≥ 0.9993`, so `Re R(x) > 0` for every `τ`.
- So `Log R(x)` and `1/R(x)` are analytic, and `|R(x)| ≥ A_η`.
- `G` is analytic in `y` for each `τ` and grows no faster than `τ²` against a Gaussian
  weight. So `P` is analytic on `Ω`.

**E2. `P̄` as the bound on `|P|`.** Bound each piece of `G` in modulus, then average
over `τ`.

```text
Piece of G         Bound after averaging                    Reason
½ log(πs_p²)       itself                                   a constant
τ²/2               ½                                        E[τ²] = 1
(x − μ*)²/2σ²      [K²t² + v + K²η²]/2σ²                    expand |x − μ*|², the cross
                                                            term averages to zero
½ Log R(x)         ½[−log A_η + log(1 + 0.1((μ* + Kt)²      see below
                   + v + K²η²)) + π/2]
(y − x)²/2R(x)     [(1 − K)²t² + v + (1 − K)²η²]/2A_η       expand |y − x|² with
                                                            |R| ≥ A_η
```

The `Log R` row step by step:

1. `|Log R| ≤ |log|R|| + |arg R|`, and `Re R > 0` gives `|arg R| < π/2`.
2. If `|R| ≥ 1`: `|log|R|| = log|R| ≤ log(1 + 0.1|x|²)`.
3. If `|R| < 1`: `|log|R|| = −log|R| ≤ −log A_η`.

- Both right-hand sides are non-negative, so their sum covers either case.
- Jensen's inequality moves the average inside the log:
  `E[log(1 + 0.1|x|²)] ≤ log(1 + 0.1·E|x|²)`.
- `E|x|² = (μ* + K(u − μ*))² + v + K²η² ≤ (μ* + Kt)² + v + K²η²`.

```text
|P(u + iη)| ≤ P̄(t, η) := the sum of the five rows
```

`P̄` grows with `t` and with `|η|`. So on `Ω` it is at most `P̄(9s_p + 0.4, 0.4)`.

**E3. `p̂`.** These are the step 1.7 shells. Shell `j` holds the states with
`ℓ_{j−1} ≤ |x − μ*|/σ < ℓ_j`, with `ℓ_j = 0.25j`, prior mass `π_j` and noise cap
`R_j = 1 + 0.1(μ* + ℓ_jσ)²`. Here all 160 shells are used, out to `ℓ = 40`, at every
spread.

Take a real reading `u` with `|u − μ*| ≥ t`, and a state `x` in shell `j`. Then
`|u − x| ≥ t − ℓ_jσ =: d_j` and `1 ≤ R(x) ≤ R_j`.

The likelihood is `(2πR)^{−1/2}e^{−(u − x)²/2R}`. As a function of `R`,
`R^{−1/2}e^{−d²/2R}` rises up to `R = d²` and falls after it, because the slope of its
log is `(d² − R)/2R²`. So the largest value over `1 ≤ R ≤ R_j` is

```text
n_j = (2πR_j)^{−1/2} · e^{−d_j²/2R_j}      if d_j ≥ √R_j         (largest at R = R_j)
    = (2π)^{−1/2}/(d_j√e)                  if 1 ≤ d_j < √R_j     (largest at R = d_j²)
    = (2π)^{−1/2}                          if d_j < 1            (the crude cap)

p*(u) ≤ p̂(t) = Σ_{j=1}^{160} π_j·n_j + 2Φ̄(40)·(2π)^{−1/2}
```

- The last term is the states beyond `40σ`, where the likelihood is at most
  `(2π)^{−1/2}`.
- Each `n_j` falls or stays level as `d_j` grows, so `p̂` never rises with `t`. That is
  why the bound holds for every reading at least `t` away.

**E4. Denominator.**

```text
M_Ω(D)    = e^{0.08} · (2π)^{−1/2} ≤ 0.4322
M_edge(D) = e^{0.08} · p̂_e,           p̂_e = p̂(9s_p − 0.4)
```

- Part C gives `|p*(u + iη)| ≤ e^{η²/2}·p*(u)`, and `η²/2 ≤ 0.08`.
- `p*(u) ≤ (2π)^{−1/2}` because `R ≥ 1`.
- Every point of the two end discs has `|u − μ*| ≥ 9s_p − 0.4`.

**E5. Numerator.** On `Ω`, `f_N = p*·(P + L)`, with `L` the analytic log from `D5`.
Using `D5`'s bound on `|L|`:

```text
|f_N(u + iη)| ≤ e^{0.08} · [p*(u)·|log p*(u)| + p*(u)·(P̄ + 0.4·S + 2.15 + π/2)]
```

- `S = |u| + 1.5812` from `D4`. On `Ω`, `|u| ≤ μ* + 9s_p + 0.4`, so `S ≤ S_max`.
- `q|log q| ≤ 1/e` for `0 < q ≤ 1`, and it rises with `q` on `(0, 1/e)`.

```text
M_Ω(N)    = e^{0.08} · [1/e + (2π)^{−1/2} · (P̄(9s_p + 0.4, 0.4) + 0.4·S_max · 2.15 + π/2)]
M_edge(N) = e^{0.08} · [p̂_e·|log p̂_e| + p̂_e · (the same bracket)]
```

- `M_edge(N)` needs `p̂_e ≤ 1/e`. It is at most `2.5e−10` at every spread.

Factor given away. `M_Ω(N)` takes the worst corner for every factor at once. That gives
about 44, against about 3 if `p*` and `P̄` were bounded at the same point. Meaning it
only matters at small `σ`.

The page then has one line for a worked example at `σ = 0.7`, which it leaves to
Python.

### Part F: the numbers

The page gives this part one line, which says the numbers are shown in Python to save
my wrist. The scan has no figure for Part F, and the script is not part of it.

The scan's page 50 is the sheet of page 49 scanned again, with step 2 started under
Part F.

## Step 2: `δ_ref`

Step 1 was for bounding every sum the engine needs to predict & control the error
margins. Step 2 carries those bounds through formulas the engine will use.

- The first is the divergence at one reading (step 0, row 5).
- The second is the weighted average over readings that the engine reports (step 0,
  row 6). The result is `δ_ref`, the bound on `|value − E|`.

Jobs:

1. One reading, the plug-in side of the divergence
2. The average over readings, together with the log of the grid predictive.
3. The readings outside the box
4. The total at the 15 spreads, scored against the prediction

### Part A: the plug-in reading

At one reading `y`, the engine's divergence splits into a piece built from the plug-in
posterior `q`, plus the log of the grid predictive and here we bound the error on the
first part. Then I'll look at the second half.

Symbols

```text
K, m_q, v_q    the engine's gain, posterior mean, variance. step 0, row 4
K*, m_y, v*    the exact: K* = σ²/s_p², m_y = μ* + K*(y − μ*), v* = 2σ²/s_p²
               (v_q & v* come from step 1.6, K & v from step 1.8)
p_h(y)         the grid's joint sum, Σ_x π_i · N(y; x_i, R(x_i)). Step 1.6 called it
               Σf_y
C(y)           the cross sum Σ_x q_i · g(x_i) of step 1.5
P_g(y)         the integral ∫q·g·dx, with the engine's q
P(y)           the same integral with the exact q_y (step 1.8 part A)
ε_Q, ε_C       the grid errors on m_Q and on C. A bar marks step 1.6's bound on each
δ_J            the grid error on p_h, from step 1.6 Part E
e_q(y)         the error on the plug-in side at one reading. ē_q is its bound.
Γ(m, v)        the plug-in side as a function of a Gaussian's mean m and variance v
G45(x)         ½ log R(x) + (y − x)²/2R(x), the pieces G4 + G5 of step 1.5
Ḡ(m, v)        the average G45 under the Gaussian N(m, v)
Δm, ε_v        how far a Gaussian sits from the exact one: m − m_y & v/v* − 1.
```

**A1. The one reading divergence.** Step 1.5 wrote the sum inside the engine's
divergence (step 0, row 5) as

```text
Σ_x q_i(log q_i − log J_i) = C + m_Q log m_π.
```

The grid predictive (step 0, row 3) is `m_J = p_h/m_π`. Put both into the divergence,
using `Σ_x q_i = m_Q`:

```text
KL_grid(y) = (C + m_Q·log m_π)/m_Q − log m_Q + log(p_h/m_π)
           = C/m_Q − log m_Q + log p_h
```

- `log m_π` cancels. The prior's grid mass now enters only via `μ̂` and `ŝ²`.
- The value the engine reports (step 0, row 6) is a ratio with `1/m_π` in every term.
  `∴ value = Σ_y p_h · KL_grid / Σ_y p_h`.

**A2. Using step 1.6.**

```text
m_Q = 1 + ε_Q          |ε_Q| ≤ ε̄_Q
C   = P_g + ε_C        |ε_C| ≤ ε̄_C
p_h = p* + δ_J         |δ_J| ≤ 1.6e−33
|μ̂ − μ*| ≤ 6e−32      |ŝ²/σ² − 1| ≤ 3e−30      |R̂ − R̄| ≤ 4e−32
|g| ≤ 183 + 2τ², so |P_g| ≤ 185
```

Each bar is a total from step 1.6 Part F: the Route B error plus the tails. At
`σ = 0.7`, `ε̄_Q ≤ 4.5e−19` & `ε̄_C ≤ 1.6e−16`

**A3. The split.**

```text
KL(y)      = P(y) + log p*(y)                    the exact quantity
KL_grid(y) = P(y) + e_q(y) + log p_h(y)
e_q(y)     = (C/m_Q − P_g) − log m_Q + (P_g − P)
```

- `e_q` has three pieces: the error from the two sums, the log of the mass, and the
  engine's Gaussian against the exact one.
- `log p_h − log p*` is the predictive side. Its bound is about 0.01 at the outermost
  reading when `σ = 0.7` (step 1.6 part E). So it isn't bounded alone, it gets
  multiplied by `p_h` first, when the readings are averaged.

**A4. The first two pieces.**

```text
C/m_Q − P_g = (P_g + ε_C)/(1 + ε_Q) − P_g = (ε_C − ε_Q P_g)/(1 + ε_Q)

|C/m_Q − P_g| ≤ (ε̄_C + 185·ε̄_Q)/1 − ε̄_Q
|log m_Q|     ≤ ε̄_Q/(1 − ε̄_Q)
```

The second bound uses `|log(1 + ε)| ≤ |ε|/(1 − |ε|)` for `|ε| < 1`:

- If `ε ≥ 0`: `log(1 + ε) ≤ ε`
- If `ε < 0`: `−log(1 − |ε|) = log(1 + |ε|/(1 − |ε|)) ≤ |ε|/(1 − |ε|)`

**A5. Lemma 4: moving a Gaussian slightly moves the plug-in side slightly.** `P_g` and
`P` are one formula at two Gaussians: `P_g = Γ(m_q, v_q)` and `P = Γ(m_y, v*)`

```text
Γ(m, v) = ∫N(x; m, v)·[log N(x; m, v) − log π(x) − log N(y; x, R(x))]·dx
        = ½ log(σ²/v) − ½ + ((m − μ*)² + v)/2σ² + ½ log 2π + Ḡ(m, v)

Ḡ(m, v) = E_τ[G45(m + √v·τ)],    τ standard normal
```

- The average of `log N(x; m, v)` is `−½ log(2πv) − ½`
- The average of `−log π` is `½ log(2πσ²) + ((m − μ*)² + v)/2σ²`, by fact F3 of step
  1.5
- The likelihood gives the constant `½ log 2π` and the two pieces in `G45`

**Lemma 4.** Take a real reading `y` in the box, and a Gaussian `N(m, v)` with
`|Δm| ≤ 0.01` and `|ε_v| ≤ 0.01`. Then

```text
|Γ(m, v) − Γ(m_y, v*)| ≤ |Δm|·(47.8 + |Δm|/2σ²) + 22.8·|ε_v|
```

Proof. (i) the closed terms

```text
½|log(1 + ε_v)| ≤ ½|ε_v|/(1 − |ε_v|) ≤ 0.506|ε_v|
|(m − μ*)² − (m_y − μ*)²|/2σ² = |Δm|·|2(m_y − μ*) + Δm|/2σ²
                              ≤ |Δm|·(9/s_p + |Δm|/2σ²)
|v − v*|/2σ² = v*|ε_v|/2σ² = |ε_v|/s_p² ≤ ½|ε_v|
```

The middle bound uses `|m_y − μ*| = K*|y − μ*| ≤ 9σ²/s_p`. And `9/s_p ≤ 6.37`

(ii) The slope of `G45`

```text
G45′(x) = R′/2R − (y − x)/R − (y − x)²·R′/2R²

|R′/R| = 0.2|x|/(1 + 0.1x²) ≤ √0.1           since 1 + 0.1x² − 2√0.1|x|
                                              = (1 − √0.1·|x|)² ≥ 0
|G45′(x)| ≤ 0.159 + |y − x| + 0.159(y − x)²   using R ≥ 1 & √0.1/2 ≤ 0.159
```

(iii) Couple the two Gaussians. Use the same `τ` for both: `x = m_y + √v*·τ` &
`x′ = m + √v·τ`

```text
|x′ − x| ≤ |Δm| + 0.63|ε_v|·|τ|               … |√(1 + ε_v) − 1| ≤ |ε_v|, & √v* ≤ 0.63

|y − x| and |y − x′| ≤ 12.74 + 0.64|τ|        … |y − m_y| = (1 − K*)|y − μ*| ≤ 18/s_p ≤ 12.73
```

Every point between `x` and `x′` is then within `W = 12.74 + 0.64|τ|` of `y`. By the
mean value theorem:

```text
|G45(x′) − G45(x)| ≤ [0.159 + W + 0.159W²]·|x′ − x|
                   ≤ [38.71 + 3.24|τ| + 0.066τ²]·(|Δm| + 0.63|ε_v|·|τ|)
```

(iv) Average over `τ`. Use `E|τ| = √(2/π) ≤ 0.8`, `E[τ²] = 1` and
`E|τ|³ = 2√(2/π) ≤ 1.6`

```text
|Ḡ(m, v) − Ḡ(m_y, v*)| ≤ |Δm|·(38.71 + 3.24·0.8 + 0.066)
                         + 0.63|ε_v|·(38.71·0.8 + 3.24 + 0.066·1.6)
                       ≤ 41.4|Δm| + 21.7|ε_v|
```

Add (i) & (iv): `6.37 + 41.4 ≤ 47.8` & `0.506 + 0.5 + 21.7 ≤ 22.8`.

- Why 0.01. The lemma is wide on purpose. Float roundoff moves the Gaussian further
  than this bit does, and the lemma is wide enough to be used again when roundoff is
  bounded.
- Factor given away. Every reading is charged as the outermost one. Because the moves
  are about `1e−29` so it costs nothing here.

**A6. How far the engine's Gaussian sits from the exact one.** Write
`ŝ² = σ²(1 + ε_s)` and `R̂ = 2(1 + ε_R)`. Step 1.6 part B gives `|ε_s| ≤ 3e−30` and
`|ε_R| ≤ 2e−32`. This is so both are at most `ε = 3e−30`.

```text
(ŝ² + R̂)/(σ² + 2) = 1 + K*ε_s + (1 − K*)ε_R      a weighted average, so within ε of 1

v_q/v* = (1 + ε_s)(1 + ε_R)/(1 + K*ε_s + (1 − K*)ε_R)
         ⇒ |ε_v| ≤ (3ε + ε²)/(1 − ε) ≤ 4ε = 1.2e−29
K/K*   = (1 + ε_s)/(1 + K*ε_s + (1 − K*)ε_R)
         ⇒ |K/K* − 1| ≤ 2ε/(1 − ε) ≤ 3ε ≤ 1e−29

m_q − m_y   = (1 − K)(μ̂ − μ*) + (K − K*)(y − μ*)
|m_q − m_y| ≤ 6e−32 + 1e−29·K*·9s_p ≤ 6e−32 + 1e−29·2.8 ≤ 2.9e−29
```

- `K*·9s_p = 9σ²/s_p ≤ 2.8`
- Both moves are far inside Lemma 4's 0.01. So…

```text
|P_g − P| ≤ 2.9e−29·47.8 + 22.8·1.2e−29 ≤ 2e−27
```

The `|Δm|²/2σ²` term is under `1e−52`

**A7. The result.**

```text
|e_q(y)| ≤ ē_q := (ε̄_C + 186·ε̄_Q)/(1 − ε̄_Q) + 2e−27      at every reading in the box
```

[Table produced in python]

- Up to `σ = 0.084`, Lemma 4's `2e−27` is most of its bound. Above that, the
  posterior's tails at the extreme readings take over.

Result. This means: on the plug-in side, the engine's divergence at any reading is
within `2.5e−16` nats of exact.

### Part B: the average over readings

The value the engine reports is a ratio of two sums over the 401 readings (step 0, row
6). Here, we're comparing each sum with the exact integral over the observation box,
then we carry both errors through the division. The result bounds `|value − E_box|`,
where `E_box` is the exact average over the box alone. All of it is in exact
arithmetic. Float roundoff isn't covered here, I'm saving that for its own part or
section. Same with readings outside that box

New Symbols we need

```text
T_h(f)          the trapezoid sum of f over the 401 readings
f_D, f_N        Step 1.8 Part A's exact integrands, p* & p*·KL
N_g, D_g        the engine's two sums over readings, each times m_π, which cancels in
                the ratio (A1): Σ_y p_h·KL_grid & Σ_y p_h
N_box, D_box    the exact integrals of f_N and f_D over the box [a, b]
E_box           N_box/D_box, the exact average of KL over the box
P_out           the chance of reading outside the box (step 1.7), so D_box = 1 − P_out
ε_h(y)          the relative error of p_h at one reading, δ_J/p*
η_N, η_D        this part's bounds on |N_g − N_box| & |D_g − D_box|
t               the reading's distance from the prior mean, |y − μ*|
a_0, a_2        the constants in a ceiling on KL(y) of the form a_0 + a_2t²
Ē               a ceiling on the exact gap E, and on E_box up to the factor 1/(1 − P_out)
δ_box           this part's bound on |value − E_box|
```

**B1 One weighted reading.** from A3, with `p_h = p* + δ_J`:

```text
p_h KL_grid − p*·KL = δ_J·P + p_h·e_q + (p_h·log p_h − p*·log p*)
```

**B2**

```text
|δ_J·P|   ≤ 186|δ_J|              |P| ≤ |P_g| + 2e−27 ≤ 186, from Part A's |P_g| ≤ 185 and A6
|p_h·e_q| ≤ (p* + |δ_J|)·ē_q      A7
```

then writing the third piece as:

```text
p_h log p_h − p* log p* = δ_J·log p* + p_h·log(1 + ε_h)
```

- Step 1.6 Part E gives `p*(y)` a floor at every reading in the box with the floor
  being smallest at `σ = 0.7`, where it is at least `1.64e−31`. So
  `|ε_h| ≤ 1.6e−33/1.64e−31 ≤ 0.01`
- `p* ≤ (2π)^{−½} < 1`, because `R ≥ 1`. So `|log p*| ≤ log(1/1.64e−31) ≤ 71`
- `p_h|ε_h| = |δ_J|·(1 + ε_h)`. So A4's log inequality gives
  `|p_h·log(1 + ε_h)| ≤ |δ_J|·(1 + ε_h)/(1 − |ε_h|) ≤ 1.03|δ_J|`

```text
|p_h·log p_h − p* log p*| ≤ (71 + 1.03)·|δ_J| ≤ 72.1·|δ_J|
```

Confirming what Decision 2 said would reach the value. The relative error `ε_h` is
loose, but it only appears multiplied by `p_h` and the combined product is the absolute
error `δ_J`. Step 1.6 part E's floor is used once to keep `|ε_h|` under 0.01. Part E's
relative error was of `m_J`. This one is `p_h`. The two differ by the factor `m_π`,
which cancels (A1).

Add the three pieces, using `|δ_J| ≤ 1.6e−33` & `186 + 72.1 + ē_q ≤ 259`

```text
|p_h·KL_grid − p*·KL| ≤ p*(y)·ē_q + (259·1.6e33)      at every reading in the box
```

**B3. Sum over the readings.** The trapezoid weights are positive and add up to
`b − a = 18s_p ≤ 28.41`

```text
|N_g − T_h(f_N)| ≤ ē_q·T_h(p*) + (259·1.6e−33·28.41)
                 ≤ ē_q·(1 + ε_D) + 1.2e−29

|D_g − T_h(f_D)| ≤ 1.6e−33·28.41 ≤ 4.6e−32
```

The first bound uses `T_h(p*) = T_h(f_D) ≤ D_box + ε_D ≤ 1 + ε_D`

Step 1.8 bounds each trapezoid sum against its box integral, by `ε_N` & `ε_D` so…

```text
|N_g − N_box| ≤ η_N := ε_N + ē_q·(1 + ε_D) + 1.2e−29
|D_g − D_box| ≤ η_D := ε_D + 4.6e−32
```

The state grid adds at most `2.6e−16` to `ε_N` (its largest, at `σ = 0.7`) and
`4.6e−32` to `ε_D`

The Table's `η_N` and `η_D` are worked out from the unrounded `ε_N` and `ε_D`, then
rounded up:

```text
At σ = 0.7:    7.7542e−11 + 2.4e−16 ≤ 7.8e−11
At σ = 0.492:  3.9952e12 + 6.2e−19 ≤ 4.0e−12
```

**B4 The division.**

```text
value = N_g/D_g                E_box = N_box/D_box
value − E_box   = [(N_g − N_box) − E_box(D_g − D_box)]/D_g
|value − E_box| ≤ (η_N + E_box·η_D)/(D_box − η_D)
```

- `D_g ≥ D_box − η_D > 0`, by B3 and step 1.7.
- `E_box ≥ 0` because `KL(y) ≥ 0`, which I'll show next in B5.
- Step 1.7 gives `P_out ≤ 7.6e−11` at every spread. So `D_box − η_D ≥ 1 − 7.7e−11`,
  with the division costing a factor under `1 + 1e−10`.

**B5 Ceiling on `E_box`.** `E_box` multiplies `η_D`, so it needs a number. We can take
a real reading `y` at distance `t` from `μ*`.

- `KL(y) ≥ 0`. A divergence between two densities, `q_y` and the exact posterior.
- `KL(y) = P(y) + log p*(y) ≤ P(y)`, since `p* < 1`

`P(y)` is the average over `τ` of step 1.8 Part A's `G`. If we average it one piece at
a time:

```text
Piece of G        Its average                          Reason
½ log(πs_p²)      itself                               a constant
−τ²/2             −½                                   E[τ²] = 1
(x − μ*)²/2σ²     [K*²t² + v*]/2σ²                     exact
½ log R(x)        ≤ ½ log(1 + 0.1(m_y² + v*))          Jensen's inequality,
                  ≤ 1 + 0.1K*²t² + 0.05v*              log(1 + u) ≤ u and
                                                       … m_y² ≤ 20 + 2K*²t²
(y − x)²/2R(x)    ≤ [(1 − K*)²t² + v*]/2               R ≥ 1
```

The fourth row uses `m_y² ≤ (μ* + K*t)² ≤ 2μ*² + 2K*²t²` and `μ*² = 10`.

Add the rows, with `v*/2σ² = 1/s_p²`, `K*²/2σ² = σ²/2s_p⁴` and `(1 − K*)²/2 = 2/s_p⁴`:

```text
0 ≤ KL(y) ≤ a_0 + a_2t²
a_0 = ½ log(πs_p²) + ½ + 1/s_p² + 0.55v*
a_2 = (σ² + 4)/2s_p⁴ + 0.1K*²
```

The reading's second moment about `μ*` follows from step 1.7 Part C's
`E[(Y − μ*)²|x] = (x − μ*)² + R(x)`:

```text
∫p*(y)·(y − μ*)²·dy = σ² + 1 + 0.1(10 + σ²) = 2 + 1.1σ²

∴

E     = ∫p*·KL·dy ≤ Ē := a_0 + a_2·(2 + 1.1σ²)
E_box = N_box/D_box ≤ Ē/(1 − 7.6e−11)
```

- `N_box ≤ E` because the integrand is never negative.
- `Ē` grows with `σ`, `w = σ²`:

```text
dĒ/dw = (11w³ + 116w² + 300w + 280)/(100(w + 2)³) > 0
```

- `Ē ≤ 3.08`, its value at `σ = 0.7`, covers every spread, so `E_box ≤ 3.1`.
- Factor given away. At `σ = 0.7` the true gap is about 0.0073, so `Ē` is about 420
  times too large. It only multiplies `η_D`, so it costs about 3% of the bound.

**B6. The Result.**

```text
|value − E_box| ≤ δ_box := (η_N + 3.1η_D)·(1 + 1e−10)
```

See python for results table

These results mean, in exact arithmetic, the value defined by step 0's rows is within
`8.1e−11` nats of the exact box average. Nearly all of that is step 1.8's reading-grid
bound: about 97% from `ε_N` & 3% from `ε_D`. The state grid's share is under `2.6e−16`.

### Part C: readings outside the box

Part B compared the engine's value with `E_box`, the exact average over the observation
box. cpomdp's target is `E`, the exact gap over every reading on the real line.
Therefore, we need to bound `|E − E_box|`. We use the ceiling on `KL` from B5 and the
two bounds from step 1.7. It is now, by far too many pages of algebra, in exact
arithmetic.

New Symbols

```text
out            the readings outside the box, |y − μ*| > 9s_p
N_out          the exact integral of p*·KL over those readings
P̄_out, M̄_2     step 1.7's shell bounds on P_out and M_2
δ_out          this part's bound on |E − E_box|
```

**C1. Split the exact gap.**

```text
E     = N_box + N_out
E_box = N_box/(1 − P_out)        so N_box = E_box·(1 − P_out)

E − E_box = N_out − E_box P_out
```

Two opposing drives here. It drops `N_out` from the top & also divides by the box's
mass. That lifts the average by `E_box P_out`.

**C2. Each piece is non-negative.** `N_out ≥ 0` and `E_box ≥ 0`, because `KL(y) ≥ 0`
at every reading (B5). So:

```text
−E_box·P_out ≤ E − E_box ≤ N_out

|E − E_box| ≤ the larger of N_out & E_box·P_out
```

**C3. 1st piece.** B5's ceiling holds at every real reading, so it also holds outside
the box:

```text
N_out ≤ ∫_out p*(y)·(a_0 + a_2t²)·dy
      = a_0P_out + a_2M_2 ≤ a_0P̄_out + a_2M̄_2
```

- `∫_out p*·dy = P_out` and `∫_out p*t²·dy = M_2` are step 1.7's definitions
- This is the use step 1.7's opening said: a & b become `a_0` and `a_2`.

**C4 2nd piece.**

```text
E_box·P_out ≤ 3.1 P̄_out          E_box ≤ 3.1 from B5
```

**C5 1st one is larger.** Outside the box `t²` is at least `81s_p² ≥ 162` so the
second-moment term dominates. At each of the 15 spreads, `a_2M̄_2` alone is more than
20 times `3.1·P̄_out`. So

```text
|E − E_box| ≤ δ_out := a_0·P̄_out + a_2·M̄_2
```

**C6 Results in python.** In exact arithmetic the exact box average is within `6.2e−9`
nats of the exact gap over every reading. ~97% is the second-moment term `a_2·M̄_2`.

### Part D: the total as a formula

Part B & C each bounded one distance. This bit adds them and the result bounds how far
the lattice value sits from the exact gap, in exact arithmetic. I want to have the
formula first to present, recorded in the git history of cpomdp before the number is
produced.

`D1` is dated 01/01/2027 in the margin.

**D1 The triangle inequality.**

```text
value − E = (value − E_box) + (E_box − E)

|value − E| ≤ δ_box(σ) + δ_out(σ) =: δ_lat(σ)
```

**D2 Written out, we have**

```text
δ_box = (η_N + 3.1η_D)·(1 + 1e−10)          B6
η_N   = ε_N + ē_q·(1 + ε_D) + 1.2e−29       B3
η_D   = ε_D + 4.6e−32
δ_out = a_0P̄_out + a_2·M̄_2
```

And the trace of error sources are:

```text
Input                   From                    Error Source
ε_N, ε_D                step 1.8 part F         S2, the reading grid's spacing
ē_q, 1.2e−29, 4.6e32    Steps 1.4–1.6, Part A   S1 & S3, the state grids' spacing and
                                                tails
P̄_out, M̄_2              Step 1.7                S4, readings outside the box
a_0, a_2, 3.1           B5                      the ceiling on KL
```

- Closed form: every input is a formula in `σ` and the lattice constants, or a
  certified constant. So `δ_lat` is something the check suite can evaluate at the 15
  spreads

## Step 3: rounding off

So far everything is in exact arithmetic and the engine runs in 64-bit floats so we
need to decide how to account for that.

Symbols

```text
value_fl    what the engine returns in 64-bit floats, at one spread, on one machine.
ρ(σ)        the roundoff error, |value_fl − value|
ρ̄           the allowance this step declares for ρ
u           the unit roundoff of 64-bit floats, 2^−53
γ_n         n·u/(1 − n·u), the standard error factor for a sum of n floats
δ_ref(σ)    the bound on |value_fl − E|, the actual quantity Gate D4 needs & what all
            this is for
```

**3.1 My decision.**

```text
ρ̄ := 2e−13 nats, at every spread

|value_fl − E| ≤ |value_fl − value| + |value − E| ≤ ρ(σ) + δ_lat(σ)
δ_ref(σ) := δ_box(σ) + δ_out(σ) + ρ̄           where ρ(σ) ≤ ρ̄
```

**3.2 declarations and what they mean.** `ρ̄` is declared here (01/01/27), not derived
so to confirm a check must cover:

- At each of the 15 spreads, on the same machine that runs the gate:

1. run the engine in floats, gives `value_fl`
2. rebuild step 0's rows on the exact lattice in ball arithmetic, where each number
   carries a certified error radius → this gives 'value', enclosed to radius `r`.
3. assert `|value_fl − midpoint| + r ≤ ρ̄`

**3.3 Why this value size.**

- The longest sum the engine forms has `n = 1601` terms, and `γ_1601 ≤ 1.78e−13`
- The standard analysis bounds a float sum's error by at most `γ_n` times the sum of
  its terms' absolute values. So `2e−13` is what that gives for one sum whose absolute
  terms add up to about 1.
- This sizes the allowance without proving it.

## Step 4: why we did all this, what this licenses

The reason I did this by hand is that the engine runs in JAX, which has no interval
type, meaning it can't enclose its own error. The bound we've produced is a closed
form derived on paper, with each step checked by code.

4 Kinds of evidence

```text
Symbolic          an identity that SymPy reduces to zero
High precision    a figure worked at sixty digits and rounded a safe way.
certified         a figure held in an Arb ball. The ball contains the true value
float             a comparison in 64-bit floats. A last sanity check.
```

Which bits rest on what:

```text
Each identity in step 1 to 3             by hand, then symbolic
Each constant & table entry              by hand / manual in python, then high precision
Lemma 3, p* has no zeros near the box    a certified grid, plus a hand bound between
                                         grid points
The roundoff allowance ρ̄ (step 3)        a certified rebuild against the float engine,
                                         per run
δ_ref evaluated at the 15 spreads        high precision, each figure rounded up
Arguments a test can't touch             by hand only, tests can only really look for
                                         counter examples
```

The scan stops here, at its page 70.

## AMENDMENT 2026-10-11: the strip cap is `√10/2` exactly

Page 7 declares `a_cap = √10/2` and gives the reason, `R₀ − κa² = 3/4`. Its numbers, and
the table drafted from them, used `1.58` as a decimal, which gives `R₀ − κa² = 0.75036`.
Either is an admissible strip, since any `a_cap < √10` keeps H1. I take `√10/2` exactly,
so the stated reason holds and the constants come out in closed form.

The crossover moves from `0.158` to `σ_c = √10/20 ≈ 0.15811`. No declared spread sits on
it. Ten of the fifteen are below it, the largest of them `0.1198`.

Below the crossover nothing moves, since `2πa/h_x = 4000π/3` there whatever the cap. At
`σ = 0.7`:

| | as written, `a = 1.58` | `a_cap = √10/2` |
| --- | --- | --- |
| `C(a_cap)` | 2.43 | 2.439, which is `(3π/2)^{−½} e^{5/3}` |
| `M` for `f_y` | ≤ 31 | 31.27 |
| `2πa/h_x` | 945 | 946.15, which is `2000√10π/21` |
| `M` for (b) | 67.7 | 67.97 |
| `M` for (c) | 939 | 942.9 |
| `M` for (d) | 569 | 573.7 |

## RESULT 2026-10-11: Part 1 checked

`research/src/research/discretisation_bound/`, run with

```text
uv run --no-sync python -m research.discretisation_bound.prelims
uv run --no-sync python -m research.discretisation_bound.likelihood_strip
uv run --no-sync python -m research.discretisation_bound.prior_sums
```

and asserted from `tests/test_discretisation_bound_{prelims,likelihood_strip,prior_sums}.py`.
Each module asserts every claim it prints. Nothing reports a warrant.

**Every identity in the steps holds in SymPy**, with `R₀` and `κ` left symbolic where the
notes are general. The inequalities are checked as identities with a remainder that is
non-negative by inspection. `Q + v²/2A` is a square over `2|R|²`. (d)'s exponent gap is
a sum of two terms that are non-negative once `ŝ² ≥ σ²/2` and `R̂ ≥ R₀`. Two of the
integrals are computed rather than restated: `∫π = 1` and `E|U − μ*| = σ√(2/π)`.

**`C(a)` is attained.** At `u = y = 0` and `v = a` both
inequalities in factors 2 and 3 are equalities, so `N(0; ia, R(ia)) = C(a)`. On a dense
grid over the strip the largest `|N(y; z, R(z))|/C(a)` is 1 to fifteen digits.

**Every log-error grows with `σ`**, on both sides of the crossover. Below it only `ln M`
moves. Above it, `ln M − 2πa/h_x` has derivative at least `(a/σ²)(400π/3 − 10k)` with
`k = 1` or `2`. So `σ = 0.7` bounds all fifteen spreads, and the declared spreads agree.

**(d)'s hypothesis is only corroborated.** The engine's `ŝ²/σ²` is 1 to within
`1e−10` at all fifteen spreads. S3 still has to prove `ŝ² ≥ σ²/2`.

**Against exact errors.** For a Gaussian, Route B at its best strip `a = 2πs/h` gives
Poisson's exponent `−2π²s/h²` exactly, so the theorem's constants are the sharp ones. On
the declared lattice the bounds on (a) and (d) sit above the Poisson error by at least
34293 nats. At steps of `σ` to `1.5σ` at `σ = 0.7`, where the error is measurable, every
bound sits above the measured error, `f_y` and (a) to (d) alike. The float lattice sum
those measurements use agrees with the Poisson series to better than `1e−14`.

**The engine's lattice.** Weights are `h`, halved at both ends, exactly. Endpoints are
exact. Interior nodes sit within `1e−9` of `h` of `x₀ + ih` at every spread.

**The table**, with `a_cap = √10/2`. The `σ ≤ σ_c` column is the supremum over that
regime, attained at `σ_c`.

| Sum | `M`, `σ ≤ σ_c` | `M`, `σ = 0.7` | ln error, `σ ≤ σ_c` | ln error, `σ = 0.7` |
| --- | --- | --- | --- | --- |
| (a) `m_π` | `e^50` | 12.82 | −4138.097 | −942.907 |
| (b) first moment | `4.870 · e^50` | 67.97 | −4136.514 | −941.239 |
| (c) second moment | `6.125 · e^50` | 942.9 | −4136.285 | −938.609 |
| (d) `m_Q` | `e^101.25` | 573.7 | −4086.847 | −939.106 |
| `2πa/h_x` | 4188.79 | 946.15 | | |

The Route B error on each sum is `2M/(e^{2πa/h_x} − 1)`. Below the crossover the
largest is (d), under `e^{−4086}`, about `10^{−1775}`. Over the ten declared spreads
there it is under `e^{−4087.38}`. At `σ = 0.7` the largest is (c), under `e^{−938}`,
about `10^{−407.6}`, and that is the worst over all fifteen spreads. For `f_y` the log
bound is `−4137.205` below the crossover and `−942.016` at `σ = 0.7`.

None of this is `δ_ref`. It bounds one piece of S1, the trapezoid error on the infinite
lattice. The nodes outside the box, the two edge values, S2 to S4, and the propagation
through the normalisations and the log are still to come.

## CLARIFICATION 2026-10-11: what the run corrects in the scan

1. **"Below `e^{−4087}`" fails at the crossover.** The table drafted from the scan said
   the largest error for `σ ≤ 0.158` is below `e^{−4087}`. (d) gives
   `ln 2 + 101.25 − 4000π/3 = −4086.85`. The figure came from rounding
   `2πa/h_x = 4188.79` up to 4189, and it fails under either cap. Page 7's
   `bound ≤ 2.6e22 · e^{−4189}` for `f_y` fails the same way: the bound is
   `2.5e22 · e^{−4188.79}`, which is `3.1e22 · e^{−4189}`. At `σ = 0.7` both statements
   hold.
2. **Page 7 rounds down twice.** `C(a) ≤ 2.43` for `σ ≤ 0.158` fails, since
   `C(1.58) = 2.4306`. `M ≤ 31` at `σ = 0.7` fails too: it is 31.05 at `a = 1.58` and
   31.27 at `√10/2`. `M ≤ 1.3e22` and `bound ≤ 62 · e^{−945}` hold.
3. **"The exponents do not change with `σ`" below 0.158.** True of `2πa/h_x` and
   `a²/2σ²`. False of (d)'s `a²/2R₀ = 50σ²`, and the prefactors of (b) and (c) grow too.
   That column is a supremum attained at `σ_c`, which is not a declared spread. That two
   columns cover all fifteen spreads rests on monotonicity instead. Every log-error is
   nondecreasing in `σ` on `(0, 0.7]`, so `σ = 0.7` alone bounds them.
4. **Where the drafted `σ = 0.7` column came from.** (b) 67.7, (c) 939 and
   `2πa/h_x = 945` reproduce at `a = 1.58` (67.71, 939.4, and 945.47 truncated). (d) 569
   matches neither cap: it is 568.4 at `1.58` and 573.7 at `√10/2`.
5. **Step 1.4 (d).** `1/v_q = 1/(ŝ² + 1/R̂)` should read `1/v_q = 1/ŝ² + 1/R̂`. The
   bound on the next lines uses the right form.
6. **Step 1.4 (c), the cost of the crude offset.** 145 is the coefficient on `σ²`. The
   factor on `M` is smaller. Against the offset-free `σ² + a²`, the bound inflates `M` by
   `(145σ² + a²)/(σ² + a²)`. That is 2.4 where `a = 10σ` and 24.6 at `σ = 0.7`. Nothing
   downstream changes.
7. **Step 5, "since `Σ_x q̃_i = 1`".** The second line is the first with `q̃ = q/m_Q`
   and `p̂ = J/m_J` substituted, and needs nothing else. `Σ q̃ = 1` is what would let
   the constants come outside the sum, which the second line does not do.
8. **Step 1, the sign of the end-weight correction.** The weights are `h`, halved at both
   ends, so

   ```text
   Σ_x f = h Σ_{j∈ℤ} f(x₀ + jh) − h Σ_{outside} f(x_j) − (h/2)(f(x₀) + f(x₁₆₀₀))
   ```

   The scan writes the correction with a plus and defines it as the positive
   `h·f(x₀)/2 + h·f(x₁₆₀₀)/2`, so the identity as written is off by
   `h(f(x₀) + f(x₁₆₀₀))`. The split of S1 into the theorem bound, the outside nodes and
   the two edge values stands as a bound on magnitudes. Later parts carry the signed
   split, so the sign matters there.
9. **Two line citations miss at `2836ec5`.**
   - `threshold.py:72` holds `R₀` only. `R(x)` is at `:131-134` and `κ` at `:75`.
   - `likelihood.py:38` is the constant `_LOG_TWO_PI`. The `N(y; x_i, R(x_i))` that
     step 3 builds `J_i` from is `StateDependentNoiseLikelihood.log_likelihood`, at
     `:328-345`.
10. **The nodes are not `x₀ + ih` bit for bit.** `linspace` computes
    `x₀(1 − t) + x_N t`. The endpoints are exact, as the notes say. Route B assumes
    exact spacing, so the departure belongs with the roundoff disclosure.
11. **Not an error.** The (a) to (d) integrands are entire, so `a_cap` is inherited from
    `f_y` there. Nothing forces it. For (a) the best strip would give the Poisson exponent,
    about `e^{−87730}`, against the inherited strip's `e^{−4138}`. Neither matters.

## RESULT 2026-12-16: the lattice sums rebuilt at sixty digits

Part 1's checks were SymPy and float quadrature. Part 2's tails sit near `1e−30`, below
float roundoff, so the checks of steps 1.5 to 1.8 need the engine's sums at a higher
precision. This entry covers the three modules those checks share: `lattice_sums`,
`predictive`, and `symbolic`, which holds the standard normal's density and tail in
SymPy. An entry for each step follows it.

`research/src/research/discretisation_bound/`, run with

```text
uv run --no-sync python -m research.discretisation_bound.lattice_sums
```

and asserted from `tests/test_discretisation_bound_lattice_sums.py`. Nothing reports a
warrant.

**Two kinds of number, and what each licenses.**

- *Sixty digits.* `lattice_sums` rebuilds steps 1 to 5 of the prelims in `mpmath` on
  the declared lattice, with exact spacing and the engine's weights. It reads an error
  of `1e−33` to about twenty-five figures. The integrals it compares with are adaptive
  quadrature at the same precision, so they are accurate and not certified.
- *Floats.* `predictive` evaluates `p*`, the exact posterior and `KL(y)` by quadrature
  on a fixed grid. That corroborates an inequality on the points tried and proves
  nothing between them.

**The rebuild is tied to the engine.** At the spreads `0.005`, `0.0592` and `0.7` the
float engine's `μ̂` and `ŝ²` agree with the rebuild to better than `1e−12` relative. Its
divergence at five readings across the observation box agrees to better than `1e−12`
nats.

**The floats are tied to the rebuild.** At `σ = 0.7`, `predictive`'s `p*` agrees with
the sixty-digit quadrature to `1e−10` relative at `μ*` and 14 either side of it, and
its `KL(y)` agrees to `1e−9` relative at three readings.

**The prior sums on the lattice.** In prior widths the three prior sums are the same
lattice sum at every spread. `m_π − 1` is `−3.56262e−33`, the second-moment sum's error
over `σ²` is `−5.20056e−31`, and `ŝ²/σ² − 1` is `−5.16493e−31`. The first-moment sum's
error at `σ = 0.7` is `−1.1266e−32`. The lattice is symmetric about `μ*`, and
`|μ̂ − μ*|` is under `1e−50` on it.

## RESULT 2026-12-16: step 1.5 checked

`research/src/research/discretisation_bound/cross_sum.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.cross_sum
```

and asserted from `tests/test_discretisation_bound_cross_sum.py`. The module asserts
every claim it prints. Nothing reports a warrant.

**Every identity in the step holds in SymPy.** That covers the split of the divergence
sum, `G1` to `G5`, and `F3`. `F1` and `F2` are Part 1's, and the module asserts them
again. Two inequalities are checked as identities with a remainder that is non-negative
by inspection: `K ≤ 2σ²/(1 + 2σ²)` and `1/v_q ≤ (2 + σ²)/σ²`, given `ŝ²` and `R̂` in
their ranges.

**Step 1.5's table reproduces at `a = 1.58`**, which is the strip the page computes
with. Both error lines hold. Here it is beside the same table at the declared cap
`√10/2` of the amendment of 2026-10-11:

| | `σ = 0.158`, `a = 1.58` | `σ = 0.7`, `a = 1.58` | `σ = σ_c`, `a = √10/2` | `σ = 0.7`, `a = √10/2` |
| --- | --- | --- | --- | --- |
| B1 | 1.2717 | 1.3751 | 1.2717 | 1.3751 |
| B2 | 101.7482 | 6.8429 | 101.75 | 6.8520 |
| B3 | 176.684 | 246.464 | 176.724 | 246.468 |
| B4 | 2.6622 | 18.385 | 2.6639 | 18.385 |
| B5 | 145.749 | 342.713 | 145.85 | 342.880 |
| B | 428.115 | 615.78 | 428.26 | 615.96 |
| growth | 101.2482 | 6.3429 | 101.25 | 6.3520 |
| `2πa/h_x` | 4188.79 | 945.47 | 4188.79 | 946.15 |
| ln error | −4080.789 | −932.011 | −4080.787 | −932.683 |

So Route B's error on the cross sum is below `e^{−932}`, about `10^{−404.8}`, at the
worst spread under either cap. The page's `e^{−932}` holds by 0.011 nats at `a = 1.58`.

**What `B1` to `B5` lean on holds on the engine.** Step 1.5 bounds the engine's `μ̂`,
`ŝ²`, `R̂`, `K`, `v_q` and `m_q` eight ways before it uses them. `R̂ ≥ 1` holds by the
form of `R`. The other seven hold on the engine's own grid moments at all 401
observation nodes and all fifteen spreads. Along lines in the strip, the largest
`∫q|G_k|` over `B_k` is 0.75, 0.54, 0.40, 0.27 and 0.50 for `k = 1` to 5, and the
largest `∫|f|` over `e^{a²/σ² + a²/2}·B` is 0.006.

**`σ = 0.7` is the worst spread for the cross sum.** The log-error is nondecreasing in
`σ` on a grid of 4001 points either side of the crossover, and over the fifteen declared
spreads. That is corroborated on the grid. Part 1 proved the same for its sums from a
bound on the slope, and this does not.

**Against a measured error.** At steps of `σ`, `1.25σ` and `1.5σ` at `σ = 0.7`, where
the trapezoid error on `q·g` is large enough to measure, Route B's bound sits above it.

None of this is `δ_ref`. It bounds the trapezoid error of one more sum on the infinite
lattice. The tails of all six state sums are step 1.6's.

## CLARIFICATION 2026-12-16: what the run corrects in step 1.5

1. **The strip is `1.58` again.** Part 2 computes with `a = min(10σ, 1.58)`, and the
   amendment of 2026-10-11 took `√10/2`. Either is admissible, and the table above
   gives both. Under `√10/2`, `A₀` is `3/4` exactly. At `σ = 0.7` B2 becomes 6.852 and
   the growth 6.352.
2. **Step 4's first display drops B3.** Page 17 writes `(B1 + B2 + B4 + B5)`. B3 is
   defined below it and step 5's `B` has all five, as the table does.
3. **"The table in step 3" is not in the scan.** Step 3 on the page is the three facts.
   What B1 to B5 use is `|μ̂ − μ*| ≤ 12σ`, `σ²/2 ≤ ŝ² ≤ 2σ²`, `R̂ ≥ 1`,
   `K ≤ 2σ²/(1 + 2σ²)`, `v_q ≤ 2σ²`, `1/v_q ≤ (2 + σ²)/σ²`, `|y − m_q| ≤ 9s_p + 12σ`
   and `|m_q − μ*| ≤ 12σ + K·9s_p`. `cross_sum` states and checks them.
4. **Nine figures in step 5's table round the unsafe way.** A bound has to round up and
   a decay rate down. For `σ ≤ 0.158`: B1 1.27 is 1.2717, B4 2.66 is 2.6622, B5 145.7
   is 145.749, B 428 is 428.11 and `2πa/h_x` 4189 is 4188.79. For `σ = 0.7`: B2 6.84 is
   6.8429, B5 342.7 is 342.713, the growth 6.34 is 6.3429 and `2πa/h_x` 945.5 is
   945.47. Neither error line moves.
5. **"`B` stays between 309 and 428."** From the smallest spread to 0.158, `B` grows
   from 309.40 to 428.11. The top is over 428 by 0.11. Only the upper end is used.
6. **"Increases with `σ` once `σ > 0.005`."** `−662/σ + 2.5/σ²` turns upward at
   `σ = 0.0075`. That form only applies above 0.158, so nothing changes.
7. **"`t` is always small."** In B4, `t = 0.1(u² + a²)` is about 1.25 where `q` has its
   mass. The step is cheap for another reason: B4 is 18.4 of a total of 616, and most
   of it comes from the crude `12σ` offset.

## RESULT 2026-12-16: step 1.6 checked, parts A to C

`research/src/research/discretisation_bound/prior_tails.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.prior_tails
```

and asserted from `tests/test_discretisation_bound_prior_tails.py`. The module asserts
every claim it prints. Nothing reports a warrant.

**Every identity in these parts holds in SymPy.** That covers the regrouping, `L2b`
and `L2c`, the three prior-side envelope slopes, the four rearrangements of Part B and
the closed forms of Part C. Two inequalities are checked as identities with a remainder
that is non-negative by inspection:

- Row (c)'s envelope, through `4t² − (t + 12)² = (t − 12)(3t + 12)`.
- `L2a`, because `φ(n)/n − Φ̄(n)` has slope `−φ(n)/n²` and tends to zero.

Each envelope's slope is negative from the box edge outward, and Lemma 1 holds on all
three at sixty digits, at every spread.

**Every bound of parts A and B sits above the sixty-digit error it bounds**, at all
fifteen spreads. At `σ = 0.7`:

| Sum | Lattice error | Bound |
| --- | --- | --- |
| `m_π` | `−3.56262e−33` | `3.89926e−33` |
| `Σxπ` | `−1.1266e−32` | `4.50844e−32` |
| `Σ(x − μ̂)²π`, over `σ²` | `−5.20056e−31` | `2.26029e−30` |

The tightest is `m_π`'s, which the bound clears by 8.6% at every spread. Part A's
fourth bound, on `Σf_y`, is `1.55558e−33`. That sum depends on the reading, so it is
not compared with the lattice here.

The lattice is symmetric about `μ*`, so it puts no error into `μ̂` or `R̂`. Their pins
are valid, and nothing on the lattice comes near them. Only the engine's roundoff moves
`μ̂`, and that is the roundoff disclosure's subject and not this step's.

**(d)'s hypothesis is discharged.** The RESULT of 2026-10-11 left `ŝ² ≥ σ²/2`
corroborated. Part B gives `|ŝ²/σ² − 1| ≤ 2.265e−30` at every spread, from tails that
do not use (d). The lattice has `ŝ²/σ² − 1 = −5.165e−31`.

**Part C.** `n*` falls as `σ` rises, from 11.968 at the smallest spread to 8.934 at
`σ = 0.7`. Part B's pins move the edge distance by less than `1e−27`.

## CLARIFICATION 2026-12-16: what the run corrects in step 1.6, parts A to C

1. **Rows (b) and (c) of Part A round down.** `4.5e−32` is `4.50844e−32` and
   `1.1e−30` is `1.10754e−30`. The safe figures are `4.6e−32` and `1.2e−30`. The
   table in Part F of the notes repeats `4.5e−32` and `1.1e−30`.
2. **Part C's table rounds `n` up twice.** 12.0 is 11.968 and 11.5 is 11.485. `n` is
   used as a lower bound, so the safe figures are 11.96 and 11.48.

## RESULT 2026-12-16: step 1.6 checked, parts D to F

`research/src/research/discretisation_bound/posterior_tails.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.posterior_tails
```

and asserted from `tests/test_discretisation_bound_posterior_tails.py`. The module
asserts every claim it prints. Nothing reports a warrant.

**Part D.** The cross envelope's slope is as the notes write it, in SymPy, and Lemma 1
holds on it at sixty digits, at every spread's own edge and step. Every row of the `G`
table holds on a float grid over `τ ∈ [−40, 40]` and the observation box, at all
fifteen spreads. The rows total `182.98 + 1.94τ²`, under the envelope's `183 + 2τ²`.

**The three sums that depend on the reading sit under their bounds at sixty digits.**
They are compared at the spreads `0.005`, `0.0592`, `0.3455` and `0.7`, at readings on
both box edges and at the centre. At `σ = 0.7`:

| Sum | Lattice error | Bound |
| --- | --- | --- |
| `Σf_y`, low box edge | `−4.80e−36` | `1.55558e−33` |
| `m_Q`, low box edge | `−2.044e−19` | `4.43992e−19` |
| cross sum, low box edge | `−7.83e−18` | `1.52965e−16` |

The nearest box edge sits `3.7e−30` posterior widths further from `m_q` than `n*`, so
`n*` is a lower bound on the lattice. The grid's `v_q` is under `σ²` at each of those
spreads.

**Part E.** The floor lies under `p*(y)` at five readings across the box at every
spread. `|ε_J|` is at most 0.0095, at `σ = 0.7`, which is under the half the notes
ask of it before step 2 takes a logarithm.

**The state grid totalled, recomputed.** At `σ = 0.7`, with each tail rounded up:

| Sum | Route B | Tail | Total |
| --- | --- | --- | --- |
| `m_π` | `< 10^{−409}` | `3.9e−33` | `3.9e−33` |
| `Σxπ` | `< 10^{−408}` | `4.6e−32` | `4.6e−32` |
| `Σ(x − μ̂)²π` | `< 10^{−407}` | `1.2e−30` | `1.2e−30` |
| `Σf_y` | `< 10^{−409}` | `1.6e−33` | `1.6e−33` |
| `m_Q` | `< 10^{−407}` | `4.5e−19` | `4.5e−19` |
| cross sum | `< 10^{−404}` | `1.6e−16` | `1.6e−16` |

The headline is `1.6e−16`, which is 4.1 decades under the measured `1.8e−12` and 11.6
under the bar.

None of this is `δ_ref`. It closes the state grid. The observation grid is steps 1.7
and 1.8.

## CLARIFICATION 2026-12-16: what the run corrects in step 1.6, parts D to F

1. **Part D, row G5.** `18/s_p ≤ 12.73` holds, and `12.73² = 162.05`. The 162 is right
   through `(18/s_p)² = 324/s_p² ≤ 162`.
2. **Part D's three tail figures round down.** `4.4e−19` is `4.43992e−19`, `1.5e−16`
   is `1.52965e−16` and `2.7e−30` is `2.72159e−30`. So the step's headline is
   `1.6e−16`. Four decades and eleven both stand.
3. **"`σ = 0.35`" is the thirteenth spread, `0.3455`.** The cross tails' `1.4e−21` and
   `|ε_J| ≤ 7e−11` hold there. At `0.35` itself they are `1.66e−21` and `8.03e−11`.
4. **Part E rounds a floor up.** The prior mass within one `σ` is `0.682689`, so
   `0.6826` is the safe figure for 0.683. The floor is `1.64845e−31`, so `1.64e−31`
   is the safe figure for `1.65e−31`. `|ε_J| ≤ 0.0094` is `0.00944`, safe at `0.0095`.
5. **The symbol table's `ε_J`** reads "the relative error of `m_J`, −1". Part E uses
   it as `m_J/p* − 1`.

## RESULT 2026-12-16: step 1.7 checked

`research/src/research/discretisation_bound/outside_readings.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.outside_readings
```

and asserted from `tests/test_discretisation_bound_outside_readings.py`. The module
asserts every claim it prints. Nothing reports a warrant.

**Every identity in the step holds in SymPy.** That covers the `m_j` expansion, the
conditional second moment and the integral past the last shell. The tail moments Part B
uses are step 1.6's `L2b` and `L2c`. One inequality is checked as an identity with a
remainder that is non-negative by inspection: `R(x) ≤ 3 + 0.2σ²t²`, with remainder
`0.1(μ* − σt)²`. Part B's three claims about one state, which are the noise cap, the
event inclusion and the squared distance, hold on 16,000 seeded samples at four
spreads.

**The shell bound sits above the quadrature at all fifteen spreads**, by a factor of
1.093 at `σ = 0.005` rising to 7.092 at `σ = 0.7`. `P_out` integrated over states first
and over readings first agrees to nine figures, `1.070824e−11` at `σ = 0.7`. The page's
"true" column reproduces to the figures shown. The bounds, each rounded up:

| `σ` | `P_out ≤` | `M₂ ≤` |
| --- | --- | --- |
| 0.005 | `2.48e−19` | `4.11e−17` |
| 0.042 | `5.21e−19` | `8.65e−17` |
| 0.120 | `4.74e−18` | `7.94e−16` |
| 0.243 | `4.81e−16` | `8.29e−14` |
| 0.492 | `1.32e−12` | `2.50e−10` |
| 0.7 | `7.59e−11` | `1.63e−8` |

Shell 17 is the largest term at `σ = 0.7`, and its five figures on page 36 reproduce.

**The dropped integral is the measured field.** `∫_out p*·KL` at `σ = 0.7` is
`1.910e−12`, against the `1.8e−12` measured. All but `1e−17` of it is above the box,
where `KL` at the edge is 0.18 nats.

None of this is `δ_ref`. `P_out` and `M₂` bound what the box drops. How they enter the
gap is for step 2, which the notes have not reached.

## CLARIFICATION 2026-12-16: what the run corrects in step 1.7

1. **Part B cites L2b twice.** The second moment is the equality in L2c.
2. **"Below `σ = 0.35` it is `ℓ_J = 40` with 160 shells"** needs `σ < 0.3266`. The
   thirteenth spread, `0.3455`, which the page writes as 0.35, has 151 shells and
   `ℓ_J = 37.75`. The table follows the rule.
3. **Seven of Part D's twelve bound figures round down.** They are `2.47e−19`,
   `4.10e−17`, `7.93e−16`, `8.28e−14`, `1.31e−12`, `2.49e−10` and `1.62e−8`. The table
   in the RESULT above has them rounded up.
4. **"`P_out ≥ 1.1e−11`" holds of the bound.** The quadrature gives
   `P_out = 1.0708e−11`, a little under `1.1e−11`, which is the measured deficit
   rounded. The line holds of the bound, `7.59e−11`. In the same way shell 17's
   `1.14e−11` is its term in the bound. Its own share of `P_out` is `1.60e−12`.
5. **"About `10⁸` times more."** The ratio of `P_out` to one Gaussian's tail is
   `4.7 × 10⁷`.
6. **The single split's "4500 times".** One shell of Part C's formula, with the worst
   offset and the worst noise for every inside state, is `3.6 × 10⁵` times the
   quadrature at its best split, `L = 4.8`. Capping only the noise and keeping the
   offset's own Gaussian spread is 4178 times at its best, `L = 5.685`, and 4500.0
   times at `L = 5.8`. So the page's figure is the second construction at `L = 5.8`,
   and "essentially the one-shell case" undersells the first by two decades. Either
   way the shells are worth it.
7. **"At small `σ` … the bound sits within 10% of the truth."** That holds at the
   smallest spread only, where the bound is 1.093 times the quadrature. It is 1.134
   times at `σ = 0.0071` and 1.99 times at `σ = 0.042`, the second row of the page's
   own table. This item was found in review of the pull request, on 2026-12-18.

## RESULT 2026-12-16: step 1.8 checked, parts A to D, apart from the certified values

`research/src/research/discretisation_bound/observation_grid.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.observation_grid
```

and asserted from `tests/test_discretisation_bound_observation_grid.py`. The module
asserts every claim it prints. Nothing reports a warrant. Lemma 3 also rests on
certified values of `V`, which this module does not compute.

**Every identity in these parts holds in SymPy.** That covers step 1.8's `G` and its
constant, both Cauchy substitutions, the likelihood's ratio at a complex reading, and
`V′ = 2Cov(ψ, 1/R) − E[(ψ − ψ̄)³]`. Two inequalities are checked exactly:

- `|x|/R(x) ≤ 1/(2√κ)`, with remainder `(1 − √κx)²/(2√κR)`.
- `B_{2m} − B_{2m}(t)` keeps one sign on the unit interval and integrates to `B_{2m}`,
  decided by Sturm's theorem for `m ≤ 25`.

**The error formula.** Euler–Maclaurin's remainder bound is attained by `(x − a)^{2m}`
on the box's 400 intervals: in exact rational arithmetic the remainder is
`400·B_{2m}·h^{2m+1}`, which is the bound, for every `m` up to 19. So no factor of that
bound is slack. It also holds on `Re e^{(½ + i)x}` for `m = 1` to 8. The whole error
formula sits above that function's trapezoid error on the observation lattice, with a
wide margin, since Cauchy's estimate is loose there. `h/r` runs from 0.15910 to
0.17752.

**`D4`'s arithmetic.** Each figure of the gap-filling chain covers what it has to,
computed from the page's figures before it: `17.784 ≤ 17.79`, `1.5811 ≤ 1.5812`,
`19.3712 ≤ 19.38`, `390.76 ≤ 391` and `8.129 ≤ 8.13`, which is under the 10 that `D3`
assumes. The chain starts from the notes' `V ≤ 0.309` on the certified readings.

**Parts C and D on a grid over `Ω`.** At every spread, in floats, `D2`, the slope
identity, the cap on `|V′|`, the cap on `|L|` and the lemma itself all hold. The
smallest `|p*(u + iη)|/p*(u)` found is 1.0000, at `η = 0`, so the lemma's 0.1167 has a
great deal of room on the points tried.

**The side note's 38th derivative.** The remainder term `|B_{2m}|(h/r)^{2m}` is
smallest at `2m = 38` at the smallest spread and at `2m = 34` at the largest. Part F,
which the scan does not reach, is where `m` is fixed.

## CLARIFICATION 2026-12-16: what the run corrects in step 1.8

1. **`r < 0.4255`.** Lemma 3's constant reaches zero at `r = 0.42549994`, and at
   `0.4255` it is `−2.6e−7`. The notes use `r = 0.4`.
2. **The last line of the justification of Cauchy's estimate** drops the modulus
   bars. The statement above it has them.
3. **The scan has Decisions 1, 2 and 4.** There is no Decision 3 in it.
4. **Step 1.8's symbol table gives `t` as `|μ − μ*|`.** That is presumably
   `|u − μ*|`, the reading's distance from the prior mean. Parts A to D do not use it.

## RESULT 2026-12-16: Lemma 3's grid values certified

`research/src/research/discretisation_bound/pull_variance.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.pull_variance
```

and asserted from `tests/test_discretisation_bound_pull_variance.py`. The module asserts
every claim it prints. Nothing reports a warrant. The run over all fifteen spreads is
marked slow. The largest spread, which holds the largest value, and the smallest run
with the fast tests.

**A third kind of number.** The entries above used sixty-digit sums and floats.
`pull_variance` encloses `V` in balls, with Arb's rigorous integrator through
python-flint, and bounds the part of each integral it does not integrate by hand. A
ball contains the true value. That is the one certified computation in the package.

**Lemma 3's certified half reproduces.** 10,047 readings, `0.04` apart with one past
each end of the range. Every ball for `V` lies below 0.309. The largest upper end is
`0.308863`, at `σ = 0.7` and `u = −5.60`, and no ball's radius is over `4e−7`. By spread
the largest values run from `1.7e−4` at `σ = 0.005` up to that. A float quadrature that
shares only the formula lands inside the ball at each point tried.

**What no test here establishes.** Five arguments in steps 1.6 to 1.8 are the notes'
alone, and a test can only watch for a counterexample: that Part B of step 1.6 does not
lean on itself, that Decision 2 fits step 2's formulas, the compactness step under
Cauchy's estimate, the first-point argument that fills the gaps in `V`, and the two
continuous logarithms of `D5`. The proof of Lemma 3 is the certified grid plus the hand
bound on `|V′|`.

None of this is `δ_ref`. Step 1.8 still needs the sizes `M_Ω` and `M_edge`, and step 2,
the propagation into the gap and the roundoff question are all still to come.

## CLARIFICATION 2026-12-16: what the run corrects in step 1.8, Part D

1. **The certified grid reaches past 17.79.** The extra point above the range at
   `σ = 0.7` is at `u = 17.84`. The gap-filling argument only walks from a reading in
   the range to a grid point within 0.02 of it, where `|u| ≤ 17.784`, so `S ≤ 19.38`
   covers every step it takes.
2. **Where the code is.** Part D leaves a gap for it. The certified values are
   `research.discretisation_bound.pull_variance` and the rest of the lemma is
   `research.discretisation_bound.observation_grid`.

## INDEX 2026-12-18: where each claim of steps 1.5 to 1.8 is checked

This table is for a reader who stops at a line of steps 1.5 to 1.8 and asks how I know
it is true. Each row gives the function that checks the line and the kind of evidence
that function is. The functions live in `research/src/research/discretisation_bound/`
and are written `module.function`. Each module's `main` runs its checks in the order of
the notes, and `uv run --no-sync python -m research.discretisation_bound.<module>`
runs it.

The kinds of evidence, strongest first:

- **exact**: a SymPy identity, or arithmetic on rationals. No digit is evaluated, and
  it proves the line as written.
- **certified**: ball arithmetic. The interval it returns contains the true value.
- **high-precision**: a number evaluated to many more digits than the line states and
  then compared with the line's figure. SymPy holds a closed form exactly until that
  last step. A lattice sum is summed at sixty digits and a root is found at thirty.
  Accurate, and not certified.
- **quadrature**: adaptive numerical integration. Accurate, and not certified.
- **float**: float arithmetic on a grid or at chosen points. It supports the line where
  it was tried and proves nothing between.
- **sampled**: seeded random samples. They would show a counterexample and prove
  nothing.
- **none**: no code. The line rests on the hand argument, or on a theorem the notes
  cite.

Steps 1.1 to 1.4 have no table yet. Their checks are `prelims`, `likelihood_strip`,
`prior_sums` and `route_b`.

### Step 1.5, the cross sum

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| The sum | The divergence sum splits into the cross sum and `m_Q·log m_π` | `cross_sum.split_residual` | exact |
| Step 1 | `g = G1 + G2 + G3 + G4 + G5` | `cross_sum.pieces_residual` | exact |
| Step 2 | `R(u + iv)` has the real and imaginary parts written, and `Re R ≥ 1 − 0.1v²` | `likelihood_strip.noise_parts_residuals`, `likelihood_strip.real_part_floor_residual` | exact |
| Step 2 | `A₀ ≥ 0.75` for `a ≤ 1.58` | `cross_sum.noise_floor` | exact |
| Step 2 | `f = q·g` is analytic in the strip | | none |
| Step 3 | F1, the growth of a Gaussian off the axis | `route_b.gaussian_growth_residual` | exact |
| Step 3 | F2, the modulus of a square | `prior_sums.squared_modulus_residual` | exact |
| Step 3 | F3, variance plus squared offset | `cross_sum.offset_second_moment_residual` | exact |
| Step 4 | The two identities for `y − m_q` and `m_q − μ*` | `cross_sum.mean_identity_residuals` | exact |
| Step 4 | `K ≤ 2σ²/(1 + 2σ²)` and `1/v_q ≤ (2 + σ²)/σ²`, given `ŝ²` and `R̂` in range | `cross_sum.gain_cap_residual`, `cross_sum.precision_cap_residual` | exact |
| Step 4 | The ranges of `μ̂`, `ŝ²`, `K`, `v_q` and `m_q` hold on the engine | `cross_sum.engine_row_slacks` | float |
| Step 4 | B1 to B5 as formulas | `cross_sum.piece_bounds` | high-precision |
| Step 4 | Each `B_k` bounds its line integral on every line in the strip | `cross_sum.piece_integral_ratios` | float |
| Step 4 | The growth factor is at most `e^{a²/σ² + a²/2}` | `cross_sum.growth_exponent` | exact |
| Step 5 | `M` and the Route B bound built from it | `cross_sum.line_integral_bound`, `cross_sum.log_error_bound` | high-precision |
| Step 5 | Trefethen and Weideman's theorem itself | | none |
| Step 5 | Every figure in the table, and which round the unsafe way | `cross_sum.table_column`, `cross_sum.unsafe_page_figures` | high-precision |
| Step 5 | The two columns cover all 15 spreads, and `σ = 0.7` is the worst | `cross_sum.covering_scan` | float |
| Step 5 | The turning point of `−662/σ + 2.5/σ²` | `cross_sum.approximate_turning_point` | high-precision |
| Step 5 | The bound sits above a trapezoid error large enough to measure | `cross_sum.visible_trapezoid_error` | float |

### Step 1.6, the state tails

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| Opening | The box sum is the full lattice sum less the outside nodes less half the ends | `prior_tails.regrouping_residual` | exact |
| Lemma 1 | A falling envelope's node sum lies below its integral, on each envelope used | `prior_tails.lemma_one_margin` | high-precision |
| Lemma 1 | The lemma for a general falling envelope | | none |
| Lemma 2 | L2a | `prior_tails.mills_ratio_residuals` | exact |
| Lemma 2 | L2b, and the equality in L2c | `prior_tails.tail_moment_residuals` | exact |
| Part A | Each envelope's derivative is as written, and negative past the edge | `prior_tails.envelope_slope_residuals`, `prior_tails.slope_brackets_past_edge` | exact |
| Part A | Row (c)'s envelope lies above its integrand past the edge | `prior_tails.envelope_domination_residual` | exact |
| Part A | Rows (a), (b) and the joint's envelopes lie above their integrands | | none |
| Part A | The four tail bounds | `prior_tails.tail_bounds` | high-precision |
| Part A | Each bound sits above the lattice's own error | `prior_tails.prior_margins` | high-precision |
| Part B | The rearrangements for `μ̂ − μ*` and `ŝ²/σ² − 1` | `prior_tails.mean_offset_residual`, `prior_tails.variance_ratio_residual` | exact |
| Part B | The identities for `R̂ − R̄` and `K/K*` | `prior_tails.frozen_noise_residual`, `prior_tails.gain_ratio_residual` | exact |
| Part B | The pins on `μ̂`, `ŝ²`, `R̂` and `K` | `prior_tails.pin_bounds` | high-precision |
| Part B | Part B does not lean on its own conclusion | | none |
| Part C | The closed forms for `K*·9s_p`, `√v_q*` and `n*`, and the slope of `12s_p − 9σ` | `prior_tails.edge_distance_residuals` | exact |
| Part C | The table of `n` | `prior_tails.edge_distance` | high-precision |
| Part C | The pins move `n` by less than `1e−27` | `prior_tails.edge_distance_move` | high-precision |
| Part D | `h_τ ≤ 0.0168` | `posterior_tails.posterior_step` | high-precision |
| Part D | Each row of the `G` table, and the bound `183 + 2τ²` on the size of `g` | `posterior_tails.log_ratio_rows` | float |
| Part D | `v_q < σ²` on the lattice | `posterior_tails.prior_variance_excess` | high-precision |
| Part D | The envelope's derivative | `posterior_tails.cross_envelope_slope_residual` | exact |
| Part D | The tail bounds on `m_Q` and on the cross sum | `posterior_tails.plug_in_mass_tails`, `posterior_tails.cross_tails` | high-precision |
| Part D | Each bound sits above the lattice's own error | `posterior_tails.node_margins` | high-precision |
| Part D | No box edge sits closer to `m_q` than `n*` | `posterior_tails.edge_excess` | high-precision |
| Part E | The floor's formula | `posterior_tails.predictive_floor` | high-precision |
| Part E | The floor lies under `p*` across the box | `posterior_tails.floor_margin` | float |
| Part E | The bound on the relative error of `m_J` | `posterior_tails.joint_relative_error` | high-precision |
| Decision 2 | Carrying the joint tail as an absolute error fits step 2 | | none |
| Part F | The totals, and that the cross sum's is the largest | `posterior_tails.state_grid_totals`, `posterior_tails.route_b_decades` | high-precision |

### Step 1.7, readings outside the box

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| Part A | `P_out` and `M₂` are the same integrals taken over states or over readings | `outside_readings.moments_over_states`, `outside_readings.moments_over_readings` | quadrature |
| Part B | The noise cap, the event inclusion and the squared distance for one state | `outside_readings.sampled_inclusions` | sampled |
| Part B | The same three, for every state in a shell | | none |
| Part B | The expansion of `m_j` | `outside_readings.shell_second_moment_residual` | exact |
| Part C | The shell sums for `P_out` and `M₂` | `outside_readings.shells`, `outside_readings.bounds` | high-precision |
| Part C | The conditional second moment is `(x − μ*)² + R(x)` | `outside_readings.conditional_second_moment_residual` | exact |
| Part C | `R(x) ≤ 3 + 0.2σ²t²` | `outside_readings.noise_cap_residual` | exact |
| Part C | The integral past the last shell | `outside_readings.beyond_last_shell_residual` | exact |
| Part C | Where every shell out to 40 fits in the box | `outside_readings.full_count_threshold` | high-precision |
| Part C | The single split's 4500 times | `outside_readings.single_split_ratios`, `outside_readings.single_split_ratio` | quadrature |
| Part D | The bound columns of the table, and which figures round down | `outside_readings.bounds`, `outside_readings.page_bounds_rounding_down` | high-precision |
| Part D | The "true" columns of the table | `outside_readings.moments_over_states` | quadrature |
| Part D | The dropped integral of `p*·KL` matches the measured error | `outside_readings.dropped_divergence` | quadrature |
| Part D | Shell 17 is the largest term, with the five figures of the check | `outside_readings.heaviest_shell` | high-precision |
| Part D | Shell 17's own share of `P_out` | `outside_readings.shell_share` | quadrature |

### Step 1.8, the observation grid, parts A to D

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| Decision 4 | Euler–Maclaurin replaces Route B on this axis | | none |
| Part A | `G` and its constant | `observation_grid.log_ratio_residuals` | exact |
| Part B | `B_2m − B_2m(t)` keeps one sign on the unit interval and integrates to `B_2m` | `observation_grid.bernoulli_failures` | exact |
| Part B | The remainder bound has no slack factor | `observation_grid.remainder_attained_residual` | exact |
| Part B | The remainder bound and the whole error formula hold on a test function | `observation_grid.remainder_margin`, `observation_grid.error_formula_margin` | high-precision |
| Part B | The three factors of Cauchy's estimate | `observation_grid.contour_factor_residual` | exact |
| Part B | Cauchy's estimate put into both halves of Euler–Maclaurin | `observation_grid.substitution_residuals` | exact |
| Part B | `h/r` lies between 0.159 and 0.178 | `observation_grid.step_over_radius` | high-precision |
| Part B | The side note's 38th derivative | `observation_grid.smallest_remainder_order` | high-precision |
| Part B | The lemma's constant is positive at `r = 0.4` and negative at `0.4255` | `observation_grid.lemma_constant`, `observation_grid.largest_radius` | high-precision |
| Part B | A slightly larger open rectangle is zero-free too | | none |
| Part C | The exponent of the likelihood's ratio at a complex reading | `observation_grid.off_axis_ratio_residual` | exact |
| Part C | The mean pull is minus the slope of `log p*` | `observation_grid.pull_is_log_slope_residual` | exact |
| Part C | The ratio as a posterior average, and its size bound | `observation_grid.rectangle_checks` | float |
| D1, D2 | The bound on `Re ρ̃` | `observation_grid.rectangle_checks` | float |
| D3 | `1 − 0.8 − (e^{0.08} − 1) ≥ 0.1167` | `observation_grid.lemma_constant` | high-precision |
| D4.1 | `V ≤ 0.309` at 10,047 readings | `pull_variance.certify` | certified |
| D4.1 | The readings are 0.04 apart with one past each end | `pull_variance.certified_readings` | certified |
| D4.2 | The identity for `V′` | `observation_grid.variance_slope_residual` | exact |
| D4.2 | The pull is at most `S` in size | `observation_grid.pull_cap_residual` | exact |
| D4.2 | The bound on the size of `V′`, and `Var(1/R) ≤ ¼` | `observation_grid.rectangle_checks` | float |
| D4.3 | The chain 17.79, 19.38, 391, 8.13 | `observation_grid.gap_filling_chain` | high-precision |
| D4.3 | The first-point argument that fills the gaps | | none |
| D5 | The bound on the size of `L` | `observation_grid.rectangle_checks` | float |
| D5 | The two continuous logarithms agree | | none |
| Lemma 3 | The statement, on a grid over `Ω` | `observation_grid.rectangle_checks` | float |

### What the three kinds of arithmetic rest on

These three are asserted in `tests/test_discretisation_bound_lattice_sums.py` and
`tests/test_discretisation_bound_pull_variance.py`, which compare the functions named.

| Claim | Check | Evidence |
| --- | --- | --- |
| The sixty-digit sums are the engine's sums | `lattice_sums.engine_departure` | float |
| The float `p*` and `KL` agree with the sixty-digit ones | `predictive.density`, `predictive.divergence` | high-precision |
| A ball for `V` contains an independent float value of it | `pull_variance.enclosure` | certified |

## CLARIFICATION 2026-12-18: one figure in the RESULT of 2026-10-11 rounds the unsafe way

The RESULT of 2026-10-11 says that over the ten declared spreads below the crossover the
largest Route B error is under `e^{−4087.38}`. The largest log-error there is
`−4087.379`. That is above `−4087.38` by about a thousandth of a nat, so the statement
as written fails, and "under `e^{−4087.37}`" is the one that holds.
`tests/test_discretisation_bound_prior_sums.py` asserts the figure as `−4087.379`.

No later step reads the figure. Step 1.6 Part F takes its four prior-side Route B bounds
from `prior_sums.log_error_bounds` at `σ = 0.7`.

## INDEX 2026-12-18: where each claim of the prelims and steps 1 to 1.4 is checked

The INDEX above left everything before step 1.5 without a table. This entry supplies
it, with the same columns and the same kinds of evidence. The functions are in
`prelims`, `likelihood_strip`, `prior_sums` and `route_b`, with a few from `cell`,
`lattice_sums` and `cross_sum`.

A row whose place is RESULT checks a claim that the RESULT or the CLARIFICATION of
2026-10-11 makes and the notes do not. A row that names a module's `main` checks a claim
asserted there that has no function of its own.

Two labels are applied as follows. A check whose outcome is an order or a sign that
SymPy decides between irrational numbers is `high-precision`, as is a closed form
compared with a figure. A universal claim tried on chosen lines or readings is `float`,
whatever integrates along those lines.

### Prelims, the cell and the engine's seven steps

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| The cell | `μ* = √10`, `R̄ = 2`, `h_x = 0.015σ` and `h_y = 0.045s_p`, as exact numbers | `prelims.cell_constants` | exact |
| The cell | The exact constants are the floats the engine declares | `cell.departure_from_declared` | float |
| The declared lattice | The weights are `h`, halved at both ends | `prelims.engine_weight_departure` | float |
| The declared lattice | The endpoints are exact, and the interior nodes sit within `1e−9` of `h` of `x₀ + ih` | `prelims.engine_node_departure` | float |
| Per node | Steps 1 to 5 give the engine's `μ̂`, `ŝ²` and `KL_grid`, at three spreads | `lattice_sums.engine_departure` | float |
| Per node | Steps 6 and 7, and the line citations | | none |
| Per node, step 4 | `m_q` and `v_q` are the posterior's mean and variance with the noise frozen at `R̂` | `prelims.plug_in_posterior_residual` | exact |
| Per node, step 5 | The second line of `KL_grid` is the first with `q̃` and `p̂` substituted | `prelims.kl_second_line_residual` | exact |
| The exact quantity | The integrand of `KL(y)` expands as written. `log p*` leaves the integral because `q_y` integrates to 1, by hand | `prelims.exact_kl_residual` | exact |
| The target | `T/k_min = 5.96e−5` nats | `prelims.main` | float |
| Measured | The four measured figures, taken from the RESULT of 2026-09-11 | | none |
| Measured | `ROUNDOFF_FLOOR = 100 · 2⁻⁵² ≈ 2.2e−14` | `prelims.main` | float |

### Step 1, the split and Route B

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| The split | Each sum's error splits into a box error and a tail | | none |
| Decision 1 | `e^{−2πa/h_x} = e^{−419a/σ}` | `prelims.state_rate` | high-precision |
| Route B | Trefethen and Weideman's theorem itself | | none |
| Route B | The end-weight correction is subtracted: the engine's box sum is the plain sum over its nodes less half the two edge values | `prelims.end_weight_residuals` | float |
| RESULT | At its best strip, Route B gives a Gaussian's Poisson exponent exactly | `prior_sums.route_b_optimum` | exact |

### Step 1, the likelihood integrand

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| H1 | `R(u + iv) = A + iB`, with the parts written | `likelihood_strip.noise_parts_residuals` | exact |
| H1 | `R` vanishes only at `±i√(R₀/κ)` | `likelihood_strip.pole_locations` | exact |
| H1 | `Re R > 0` wherever `v² < R₀/κ` | `likelihood_strip.real_part_floor_residual` | exact |
| H1 | `f_y` is analytic on the strip and decays along it | | none |
| H2, factor 1 | The prior's modulus off the axis is `π(u)·e^{v²/2σ²}` | `route_b.gaussian_growth_residual` | exact |
| H2, factor 2 | The squared modulus of `R` is `A² + B²`, so `R^{−½}` is at most `A^{−½}` in modulus | `likelihood_strip.modulus_residual` | exact |
| H2, factor 3 | `Q` is the quotient written | `likelihood_strip.exponent_residual` | exact |
| H2, factor 3 | The completed square, and `Q ≥ −v²/2A` | `likelihood_strip.completed_square_residual`, `likelihood_strip.exponent_floor_residual` | exact |
| H2, factor 3 | `v²/2(R₀ − κv²)` grows with `v`, so the edge of the strip is the worst line | `likelihood_strip.exponent_growth_residual` | exact |
| Assemble | `C(a)` grows with `a`, and is attained at `u = y = 0`, `v = a` | `likelihood_strip.envelope_growth_residual`, `likelihood_strip.envelope_attained_residual` | exact |
| Assemble | The modulus of `N(y; z, R(z))` is at most `C(a)` over the strip | `likelihood_strip.envelope_peak` | float |
| Assemble | `M(v) ≤ C(a)·e^{v²/2σ²}`, on three lines at three readings at each spread | `likelihood_strip.line_integral_ratio` | float |
| Numbers | `R₀ − κa² = 3/4` and `C = (3π/2)^{−½}e^{5/3}` at the cap `√10/2` | `likelihood_strip.envelope` | exact |
| Numbers | `2πa/h_x` is `4000π/3` below the crossover and `2000√10π/21` at `σ = 0.7` | `likelihood_strip.main` | exact |
| Numbers | Page 7's figures for `C(a)` and `M`, and which two round down | `likelihood_strip.envelope`, `likelihood_strip.line_integral_bound` | high-precision |
| Numbers | The Route B bound on `f_y`: which of page 7's two bounds holds, and the RESULT's `−4137.205` and `−942.016` in logs | `likelihood_strip.log_route_b_bound` | high-precision |
| Strip width | The cap binds above `σ_c = √10/20`, and ten of the declared spreads sit below it | `cell.strip_half_width`, `prior_sums.main` | high-precision |
| RESULT | At coarse steps the bound on `f_y` sits above the measured error | `likelihood_strip.visible_trapezoid_error` | float |

### Step 1.4, the four prior-side sums

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| Opening | Each integrand is entire and tends to 0 along the strip | | none |
| The growth fact | A Gaussian's modulus off the axis grows by `e^{v²/2σ²}` | `route_b.gaussian_growth_residual` | exact |
| (a) | `∫π = 1` | `prior_sums.mass_integral` | exact |
| (b) | The mean absolute deviation of a Gaussian is `σ√(2/π)` | `prior_sums.mean_absolute_deviation` | exact |
| (b) | The two uses of the triangle inequality | | none |
| (c) | The modulus of `(z − μ̂)²` is `(u − μ̂)² + v²` | `prior_sums.squared_modulus_residual` | exact |
| (c) | `∫(u − μ̂)²π = σ² + (μ* − μ̂)²` | `prior_sums.second_moment_residual` | exact |
| (c) | `μ̂` lies within `12σ` of `μ*` on the engine. The argument that it must is by hand | `cross_sum.engine_row_slacks` | float |
| (c) | What the crude offset costs in `M`: 2.4 and 24.6, not 145 | `prior_sums.offset_inflation` | high-precision |
| (d) | `v_q = ŝ²R̂/(ŝ² + R̂)` and `1/v_q = 1/ŝ² + 1/R̂` | `prelims.plug_in_variance_residuals` | exact |
| (d) | `M ≤ e^{a²/σ²}·e^{a²/2R₀}`, given `ŝ² ≥ σ²/2` and `R̂ ≥ R₀` | `prior_sums.plug_in_mass_exponent_residual` | exact |
| (d) | `R̂ ≥ R₀`, since `R(x) ≥ R₀` at every real `x` | | none |
| (d) | `ŝ² ≥ σ²/2` holds on the engine. Step 1.6 Part B settles it for the derivation | `prior_sums.engine_variance_ratios` | float |
| (a) to (d) | Each `M` bounds its line integral on lines inside the strip, at all fifteen spreads | `prior_sums.line_integral_ratios` | float |
| RESULT | The table's `M` for (a), (c) and (d) in closed form, in both columns, given `a = a_cap` at `σ = 0.7` | `prior_sums.line_integral_bounds` | exact |
| RESULT | The table's figures and log errors, and which sum is largest in each column | `prior_sums.line_integral_bounds`, `prior_sums.log_error_bounds` | high-precision |
| RESULT | Over the ten declared spreads below the crossover the largest log-error is `−4087.379`, as the CLARIFICATION above corrects it | `prior_sums.log_error_bounds` | high-precision |
| RESULT | The drafted `σ = 0.7` column reproduces at `a = 1.58`, except (d) | `prior_sums.column_at_largest` | high-precision |
| RESULT | Below the crossover each `ln M` is nondecreasing in `σ`. Above it the slope of `ln M − 2πa/h_x` is at least `(a/σ²)(400π/3 − 10k)`, which is positive, with `k` 1 or 2 | `prior_sums.regime_growth`, `prior_sums.main` | high-precision |
| RESULT | So `σ = 0.7` is the worst of the fifteen declared spreads | `prior_sums.log_error_bounds` | high-precision |
| RESULT | On the declared lattice the bounds on (a) and (d) sit above the exact error by at least 34293 nats | `prior_sums.poisson_margins` | high-precision |
| RESULT | At coarse steps the bounds on (a) to (d) sit above the measured errors | `prior_sums.visible_trapezoid_errors` | float |
| RESULT | The float lattice sum those measurements use agrees with the Poisson series to `1e−14` | `prior_sums.lattice_sum_departure` | float |

## RESULT 2026-12-28: step 1.8 checked, parts E and F

`research/src/research/discretisation_bound/integrand_sizes.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.integrand_sizes
```

and run from `tests/test_discretisation_bound_integrand_sizes.py`. The module asserts
every claim it prints. Nothing reports a warrant. The sixty-digit trapezoid error on
`p*` is over the suite's slow threshold, so it is asserted from the test file alone and
marked slow.

**Every identity in Part E holds in SymPy.** That covers the real and imaginary parts
of `x` and of `y − x`, the three averages `E|x − μ*|²`, `E|y − x|²` and `E|x|²` behind
the table, the slope `(d² − R)/2R²`, the first two cases of `n_j` meeting at
`d_j = √R_j`, and the slope and peak of `q|log q|`. The floor on `Re R(x)` is an
identity with a square left over, `Re R(x) − A_η = 0.1(Re x)²`. `K` rises with `σ` and
is `49/249` at `σ = 0.7`, which is under the page's 0.1968. That cap gives
`A_η ≥ 0.99938`. Both are rational arithmetic.

**Part E on grids, in floats.** On a grid over `Ω` at every spread, each row of the
table sits above the average of its piece's modulus, and `|P| ≤ P̄`. The first three
rows are attained. The `Log R` row's piece stays under half its bound, the last row's
under 0.96 of it, and `|P|` under 0.93 of `P̄`. `P̄` grows along `t` and along `|η|` on a
mesh at every spread. `n_j` is never under the likelihood on a grid of noises and
distances that runs past the cell's largest, and is attained there. `p̂(t)` sits above
`p*(μ* ± t)` at every distance tried and never rises. It is tightest at the smallest
spread, where `p*` is over 0.995 of it.

**The four sizes.** `M_Ω(D)` is 0.43217, rounded up, under the page's 0.4322. `p̂_e` is
largest at `σ = 0.7`, where it is `2.403e−10`, under the page's `2.5e−10`. On the grid
over `Ω`, `|f_D|` reaches 0.68 of `M_Ω(D)`. On the end discs it reaches 0.85 of
`M_edge(D)` at the smallest spread and 0.27 at the largest. E5's displayed bound takes
`p*`, `P̄` and `S` at the reading itself. `|f_N|` stays under it at every point of the
grid and reaches 0.22 of it. `|f_N|` stays under `M_Ω(N)` and `M_edge(N)` with a great
deal of room, which the factor below accounts for.

**The worked example at `σ = 0.7`,** which the notes leave to Python. Each figure is
rounded up.

```text
the five rows of P̄(9s_p + 0.4, 0.4)     1.0286   0.5   8.8331   1.5577   69.068
P̄(9s_p + 0.4, 0.4)                      80.988
S_max                                   19.346
P̄ + 0.4·S_max + 2.15 + π/2              92.45
M_Ω(N)                                  40.36
p̂_e                                     2.403e−10
M_edge(N)                               2.983e−8
M_edge(D)                               2.603e−10
```

**The factor given away.** `M_Ω(N)` is 43.69 at the smallest spread and 40.36 at the
largest. With `p*` and `P̄` taken at the same reading the same bound peaks at 3.06 and
2.82 on the grid. The integrand is far smaller again. `|f_N|` is at most `1.2e−3` on
the grid, because `P` and `log p*` nearly cancel and the bound adds their sizes.
`M_Ω(N)` enters the error formula through the remainder term alone. That term is over
94% of `ε_N` at the thirteen spreads up to 0.3455, 55% at 0.4918 and 19% at 0.7, where
the end-point terms carry the bound. So the factor costs the most where `ε_N` is
smallest, which is the notes' "it only matters at small `σ`".

**Part F.** The notes give no figure for this part, so these are the module's. The
error formula holds at every `m ≥ 1`, and `m` here is the order that makes it
smallest. Each figure is rounded up.

| `σ` | `p̂_e ≤` | `M_Ω(N) ≤` | `M_edge(N) ≤` | `m` | `ε_N ≤` | `ε_D ≤` |
| --- | --- | --- | --- | --- | --- | --- |
| 0.005 | `9.7e−18` | 43.69 | `1.5e−15` | 19 | `2.6e−13` | `2.5e−15` |
| 0.084 | `5.1e−17` | 43.63 | `7.6e−15` | 19 | `2.7e−13` | `2.7e−15` |
| 0.243 | `7.4e−15` | 43.20 | `1.1e−12` | 19 | `4.4e−13` | `4.4e−15` |
| 0.346 | `1.9e−13` | 42.72 | `2.6e−11` | 19 | `8.1e−13` | `8.1e−15` |
| 0.492 | `7.2e−12` | 41.85 | `9.5e−10` | 18 | `4.0e−12` | `3.8e−14` |
| 0.7 | `2.5e−10` | 40.36 | `3.0e−8` | 17 | `7.8e−11` | `7.1e−13` |

`m` is 19 at the thirteen spreads up to 0.3455, 18 at 0.4918 and 17 at 0.7, for both
integrands. Order 19 is the 38th derivative of Part B's side note. Both bounds grow
with `σ`. At `σ = 0.7` the end-point terms of `ε_N` are `6.29e−11` and its remainder
is `1.47e−11`. The bar `T/k_min = 5.96e−5` is over `7.6 × 10⁵` times `ε_N` there.

**The actual trapezoid error.** On `f_D`, at sixty digits, `T_h(p*) − ∫_a^b p*` is
`−3.12e−21` at `σ = 0.005`, `−1.67e−17` at `σ = 0.3455` and `−2.71e−14` at `σ = 0.7`.
`ε_D` is above those by factors of over `7 × 10⁵`, 400 and 26. On `f_N` floats cannot
resolve the error. `T_h(f_N) − ∫_a^b f_N` comes out under `1e−14` in size at the
smallest and the largest spread. That is roundoff's level, and it is under `ε_N` at
both.

None of this is `δ_ref`. `ε_N` and `ε_D` bound the trapezoid error on the two sums of
line (6) for the exact integrands. The notes' step 2, which takes the ratios the
engine forms from its sums and the propagation into the gap, and the roundoff question
are still to come.

## CLARIFICATION 2026-12-28: what the run finds in step 1.8, parts E and F

The run corrects one slip of the pen in Part E, which is item 2. The other items are
places a reader may stop.

1. **"It is at most `2.5e−10` at every spread" is `p̂_e`.** The largest is `2.403e−10`,
   at `σ = 0.7`. `M_edge(N)` there is `2.983e−8`.
2. **The page's line for `M_Ω(N)` has a dot where the plus before 2.15 belongs.** It
   reads `0.4·S_max · 2.15`, and the typed step keeps it. The displayed bound above it
   has `0.4·S + 2.15`, which is `D5`'s bound, so the size is
   `P̄(9s_p + 0.4, 0.4) + 0.4·S_max + 2.15 + π/2` inside the bracket.
   `integrand_sizes.sizes` uses the plus, and every figure in the RESULT above is for
   the plus.
3. **"About 44" is the small spreads.** `M_Ω(N)` is 43.69 at `σ = 0.005` and falls
   with the spread to 40.36 at `σ = 0.7`.
4. **`d_j` is negative for a shell further out than the reading.** The least distance
   is then zero and not `t − ℓ_jσ`. The third case covers it, because the crude cap
   uses no distance.
5. **The bound steps down at `d_j = 1`.** The second case there is `1/√e` of the
   third. A bound may do that, and `p̂` still never rises with `t`.
6. **The symbol `t`.** Part E's symbol list has `t = |u − μ*|`. That settles item 4 of
   the CLARIFICATION of 2026-12-16 on step 1.8, which found `|μ − μ*|` in the step's
   first symbol table.
7. **The six new pages add no Decision 3.** The scan still has Decisions 1, 2 and 4.
8. **The worked example and Part F are not in the scan.** Each is one line that
   points at Python. The figures for both are in the RESULT above, from
   `integrand_sizes`.

## INDEX 2026-12-28: where each claim of step 1.8, parts E and F is checked

The same columns and the same kinds of evidence as the two INDEX entries of
2026-12-18. The functions are in `integrand_sizes`, and the error formula they put the
sizes into is `observation_grid.error_formula`. A row whose place is RESULT checks a
claim the RESULT of 2026-12-28 makes and the notes do not. A row that names `main`
checks a claim asserted there that has no function of its own.

### Step 1.8, the observation grid, parts E and F

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| E1 | The real and imaginary parts of `x` and of `y − x` | `integrand_sizes.state_parts_residuals` | exact |
| E1 | `Re R(x) ≥ A_η`, with `0.1(Re x)²` left over, so the modulus of `R(x)` is at least `A_η` too | `integrand_sizes.state_parts_residuals` | exact |
| E1 | `K ≤ 0.1968`, because it rises with `σ` and is `49/249` at the largest spread | `integrand_sizes.gain`, `integrand_sizes.main` | exact |
| E1 | `A_η ≥ 0.9993` | `integrand_sizes.noise_floor` | exact |
| E1 | `Log R(x)` and `1/R(x)` are analytic, and so is `P` on `Ω` | | none |
| E2 | The three averaged squares the table's rows are built on | `integrand_sizes.averaged_square_residuals` | exact |
| E2 | The three steps of the `Log R` row, Jensen's inequality, and the step from `u − μ*` to `t` in the average of the squared modulus of `x` | | none |
| E2 | Each row bounds the average of its piece's modulus, on a grid over `Ω` | `integrand_sizes.rectangle_checks` | float |
| E2 | `P̄` as a formula, and that it bounds the modulus of `P` on a grid over `Ω` | `integrand_sizes.log_ratio_cap_rows`, `integrand_sizes.rectangle_checks` | float |
| E2 | `P̄` grows with `t` and with the size of `η`, so on `Ω` it is at most `P̄(9s_p + 0.4, 0.4)` | `integrand_sizes.log_ratio_cap_growth` | float |
| E3 | A state in shell `j` is at least `d_j` from the reading, with noise between 1 and `R_j` | | none |
| E3 | The slope in `R` of the likelihood's log | `integrand_sizes.likelihood_peak_residuals` | exact |
| E3 | The second case is the value at `R = d_j²`, the first two cases meet at `d_j = √R_j`, and the second is `1/√e` of the third at `d_j = 1`. With each case falling or level in `d_j`, that is `n_j` never rising | `integrand_sizes.likelihood_peak_residuals` | exact |
| E3 | `n_j` is the most the likelihood can be over the noises and distances a shell allows | `integrand_sizes.shell_cap`, `integrand_sizes.shell_cap_ratio` | float |
| E3 | `p̂(t)` over all 160 shells | `integrand_sizes.density_cap` | high-precision |
| E3 | `p̂` bounds `p*` at distance `t`, and never rises with `t` | `integrand_sizes.density_cap_checks` | float |
| E4 | `M_Ω(D) ≤ 0.4322` | `integrand_sizes.sizes` | high-precision |
| E4 | `p*(u) ≤ (2π)^{−1/2}` | `integrand_sizes.rectangle_checks` | float |
| E4 | Every point of the end discs is at least `9s_p − 0.4` from `μ*` | | none |
| E4 | `M_Ω(D)` bounds `f_D` on `Ω`, and `M_edge(D)` bounds it on the end discs | `integrand_sizes.rectangle_checks`, `integrand_sizes.disc_ratios` | float |
| E5 | The slope and the peak of `−q log q` | `integrand_sizes.entropy_term_residuals` | exact |
| E5 | The displayed bound on the modulus of `f_N`, with `p*`, `P̄` and `S` at the reading, on a grid over `Ω` | `integrand_sizes.rectangle_checks` | float |
| E5 | `S_max`, the largest `S` on `Ω`, as a formula | `integrand_sizes.sizes` | high-precision |
| E5 | `p̂_e ≤ 2.5e−10` at every spread, which is under `1/e` | `integrand_sizes.sizes` | high-precision |
| E5 | `M_Ω(N)` bounds `f_N` on `Ω`, and `M_edge(N)` bounds it on the end discs | `integrand_sizes.rectangle_checks`, `integrand_sizes.disc_ratios` | float |
| E5 | About 44, against about 3 with `p*` and `P̄` taken at the same reading | `integrand_sizes.sizes`, `integrand_sizes.rectangle_checks` | float |
| E5 | The factor only matters at small `σ` | `integrand_sizes.trapezoid_bound`, `integrand_sizes.main` | high-precision |
| RESULT | The worked example at `σ = 0.7` | `integrand_sizes.sizes`, `integrand_sizes.log_ratio_cap_rows` | high-precision |
| Part F | Part B's error formula with Part E's sizes, at the `m` that makes it smallest | `observation_grid.error_formula`, `integrand_sizes.trapezoid_bound` | high-precision |
| RESULT | The table of `ε_N` and `ε_D`, and that both grow with `σ` | `integrand_sizes.trapezoid_bound`, `integrand_sizes.main` | high-precision |
| RESULT | `ε_D` sits above the actual trapezoid error on `p*` | `integrand_sizes.denominator_trapezoid_error` | quadrature |
| RESULT | The trapezoid error on `f_N`, as far as floats measure it, is under `ε_N` | `integrand_sizes.numerator_trapezoid_error` | float |

## RESULT 2027-01-01: steps 2 and 3 checked, apart from the totals

`research/src/research/discretisation_bound/propagation.py`, run with

```text
uv run --no-sync python -m research.discretisation_bound.propagation
```

and run from `tests/test_discretisation_bound_propagation.py`. The module asserts every
claim it prints. Nothing reports a warrant.

**No total is evaluated.** Part D asks for the formula to be on record before the
number is produced, and the number is mine to run. So nothing in the module
evaluates `δ_box`, `δ_out`, `δ_lat` or `δ_ref`, and nothing compares any of them with
the bar. That leaves the notes' figures that need a total unchecked. They are
`8.1e−11` in B6 with its two shares, "about 3% of the bound" in B5, and `6.2e−9` in C6
with its share. Every input to the four formulas of D2 is checked below.

**Part A's identities hold in SymPy.** `KL_grid = C/m_Q − log m_Q + log p_h` follows
from row 5 with `m_J = p_h/m_π`. The split into `e_q` and the predictive side, the
first piece as `(ε_C − ε_Q·P_g)/(1 + ε_Q)`, and the negative case of the log inequality
hold too. The closed terms of `Γ(m, v)` are the page's. Lemma 4's proof leans on seven
identities: the difference of the two squared offsets, `v*/2σ² = 1/s_p²`, the slope of
`G45`, the square behind `|R′/R| ≤ √0.1`, `√(1 + ε) − 1 = ε/(√(1 + ε) + 1)`, and the
two absolute moments of `τ`. A6's four identities hold as well.

**Lemma 4's arithmetic.** Each figure of the proof is recomputed from the page's
figures for the links before it and compared with the page's figure for it. Every
link holds, from 0.506 through to 47.8 and 22.8.

**Lemma 4 on a grid, in floats.** `Γ` is moved by every pairing of `Δm` and `ε_v` from
0, ±0.001 and ±0.01, at the two ends of the box and at its centre, at every spread. The
move comes closest to the lemma's bound at `σ = 0.005`, where it is between 0.85 and
0.87 of it. At `σ = 0.7` it is under a tenth of it.

**A6 and A7.** Step 1.6's pins are under the page's `6e−32`, `3e−30` and `4e−32` at
every spread, and the bound on `δ_J` is under `1.6e−33` at every spread. From those the
page's chain to `|ε_v| ≤ 1.2e−29`, `|K/K* − 1| ≤ 1e−29`, `|m_q − m_y| ≤ 2.9e−29` and
`|P_g − P| ≤ 2e−27` holds link by link, and the squared term is under `1e−52` at the
smallest spread, where it is largest. At `σ = 0.7`, `ε̄_Q ≤ 4.5e−19` and
`ε̄_C ≤ 1.6e−16`, and those two figures put `ē_q` under `2.5e−16`. From the unrounded
bounds it is `2.36e−16`, rounded up. `ē_q` grows with the spread. Lemma 4's `2e−27` is
over half of it at each of the nine spreads up to 0.0842. At 0.0842 itself it is
between 64% and 65%, and at 0.1198 it is between 14% and 16%.

**Part B's identities hold in SymPy.** They are the weighted reading's three pieces,
the third piece as `δ_J·log p* + p_h·log(1 + ε_h)`, the division of B4, and C1's
`E − E_box = N_out − E_box·P_out`.

**Part B's figures.** The floor on `p*` is smallest at `σ = 0.7` and is over
`1.64e−31` there. The chain 0.01, 71, 1.03, 72.1, 259, 28.41, `1.2e−29` and `4.6e−32`
holds link by link. The largest `P̄_out` is under `7.6e−11`. With the largest `η_D`
added it is under `7.7e−11`, so the division costs a factor under `1 + 1e−10`. B3's two
worked lines come out as the page has them, with each figure rounded up. The state
grid's part of `η_N` is under `2.6e−16` at every spread.

The page leaves its table to Python. These are the module's figures, each rounded up.

| `σ` | `ē_q ≤` | `η_N ≤` | `η_D ≤` |
| --- | --- | --- | --- |
| 0.005 | `2.1e−27` | `2.6e−13` | `2.5e−15` |
| 0.084 | `3.1e−27` | `2.7e−13` | `2.7e−15` |
| 0.243 | `1.5e−23` | `4.4e−13` | `4.4e−15` |
| 0.346 | `2.1e−21` | `8.1e−13` | `8.1e−15` |
| 0.492 | `6.2e−19` | `4.0e−12` | `3.8e−14` |
| 0.7 | `2.4e−16` | `7.8e−11` | `7.1e−13` |

`η_N` and `η_D` grow with `σ`. To two figures they are the `ε_N` and `ε_D` of the
RESULT of 2026-12-28, because the state grid adds so little.

**B5.** The table's three exact averages hold in SymPy. So do the square that gives
`m_y² ≤ 2μ*² + 2K*²t²`, the rows' sum as `a_0 + a_2t²`, the second moment
`2 + 1.1σ²`, and `dĒ/dw`. `Ē` at `σ = 0.7` is under 3.08, and `Ē` grows over the
fifteen spreads. On a grid of readings out to `30s_p`, at every spread, `KL(y)` is
never negative in floats and stays under 0.66 of its ceiling. The engine's gap at
`σ = 0.7` is 0.0073 on the declared lattice, and `Ē` is 421 times it.

**Part C.** `a_2M̄_2` is between 25 and 27 times `3.1·P̄_out` at every spread, which is
over the notes' 20. At `σ = 0.7`, with `P_out`, `M_2` and `N_out` each by float
quadrature, `N_out` is under 0.003 of `a_0P_out + a_2M_2`.

**Step 3.** `γ_1601` is `1.77747e−13`, under the page's `1.78e−13`. The allowance
`ρ̄ = 2e−13` is a declaration, and step 3.2's check of it is not built here. That check
runs the float engine beside a ball-arithmetic rebuild on the machine that runs the
gate, so it belongs with the suite that evaluates `δ_ref`.

## CLARIFICATION 2027-01-01: what the run finds in steps 2 to 4

Items 1 and 2 are slips of the pen, which the typed steps keep. The other items are
places a reader may stop.

1. **A4's first bound has lost its brackets.** The page reads
   `(ε̄_C + 185·ε̄_Q)/1 − ε̄_Q`. The identity above it divides the whole bracket by
   `1 + ε_Q`, so the bound is `(ε̄_C + 185·ε̄_Q)/(1 − ε̄_Q)`. A7 adds the bound on
   `log m_Q` to it, which is why A7 has 186 where this line has 185.
2. **Three figures have lost the minus sign of their exponent.** B2's last line reads
   `259·1.6e33`, B3's second worked line reads `3.9952e12`, and D2's table reads
   `4.6e32`. They are `1.6e−33`, `3.9952e−12` and `4.6e−32`, as the same pages have
   them elsewhere.
3. **"At `σ = 0.492`" is the fourteenth spread,** 0.4918.
4. **`2.5e−16` and `2.6e−16` come from rounded figures.** A7's `2.5e−16` is `ē_q` from
   A2's two rounded figures at `σ = 0.7`. The unrounded bounds give `2.36e−16`. B3's
   `2.6e−16` is `2.5e−16·(1 + ε_D) + 1.2e−29`, rounded up. Each figure is an upper
   bound on the one before it.
5. **The "true gap" of B5's factor** is read in the module from the engine on the
   declared lattice. The claim needs two figures of it.
6. **C5 compares two bounds.** `a_2M̄_2` is part of the bound on `N_out`, and
   `3.1·P̄_out` bounds `E_box·P_out`. The larger of two quantities is at most the larger
   of their bounds, which is all C5 needs.
7. **B5's ceiling is used outside the box in C3.** Its argument takes any real reading
   and never uses the box. The float grid runs to `30s_p`, past the box's `9s_p`, and
   `KL` stays under 0.66 of its ceiling on it. That figure says nothing of readings
   further out, where float `p*` underflows and the ceiling rests on B5's argument
   alone.
8. **Job 4 scores the total against "the prediction".** The scan has no prediction of
   `δ_ref`, and this entry makes none.
9. **Step 4's four kinds of evidence against the INDEX's seven.** "Symbolic" is the
   INDEX's `exact`, and "High precision" is its `high-precision`. The INDEX also
   separates `quadrature` and `sampled` from `float`. Step 4 says each step is checked
   by code. The INDEX marks a line that rests on the hand argument alone as `none`,
   which is the last row of step 4's table.
10. **Step 4's row for `δ_ref`** describes a check that does not exist yet. So does its
    row for `ρ̄`.
11. **"The Route B error plus the tails" in A2.** `propagation.plug_in_error_bound`
    builds `ē_q` from the tail bounds alone. The RESULT of 2026-12-16 on step 1.6,
    parts D to F, has the Route B errors under `10^{−404}`, so they change no digit.
12. **Two lines are typed as I meant them.** Page 59 reads "Confirming Decision 2 said
    would reach the value", and the typed step has "Confirming what Decision 2 said".
    Page 65 reads "This is the use step 1.7's opening's a & b become are", with a
    word crossed out, and the typed step has "step 1.7's opening said: a & b become".

## INDEX 2027-01-01: where each claim of steps 2 and 3 is checked

The same columns and the same kinds of evidence as the two INDEX entries of
2026-12-18. The functions are in `propagation`. A row whose place is RESULT checks a
claim the RESULT of 2027-01-01 makes and the notes do not. A row that names `main`
checks a claim asserted there that has no function of its own. The rows marked "not
evaluated" are the figures that need a total, which the RESULT explains.

### Step 2, the propagation into the gap

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| A1 | `KL_grid = C/m_Q − log m_Q + log p_h`, with `log m_π` cancelling | `propagation.one_reading_residuals` | exact |
| A1 | `value = Σ_y p_h·KL_grid / Σ_y p_h`, because `1/m_π` is in every term of row 6 | | none |
| A2 | The pins on `μ̂`, `ŝ²` and `R̂` are under `6e−32`, `3e−30` and `4e−32` at every spread | `propagation.engine_gaussian_chain` | high-precision |
| A2 | The bound on `δ_J` is under `1.6e−33` at every spread. At `σ = 0.7`, `ε̄_Q ≤ 4.5e−19` and `ε̄_C ≤ 1.6e−16` | `propagation.main` | high-precision |
| A2 | `P_g` is at most 185 in size, by averaging step 1.6's cap `183 + 2τ²` on `g` with `E[τ²] = 1` | | none |
| A3 | `KL_grid − KL = e_q + log p_h − log p*` | `propagation.one_reading_residuals` | exact |
| A3 | The predictive side's bound is about 0.01 at the outermost reading at `σ = 0.7` | `posterior_tails.joint_relative_error` | high-precision |
| A4 | `C/m_Q − P_g = (ε_C − ε_Q·P_g)/(1 + ε_Q)` | `propagation.one_reading_residuals` | exact |
| A4 | The two bounds that follow from it, and `log(1 + ε) ≤ ε` | | none |
| A4 | `−log(1 − a) = log(1 + a/(1 − a))`, the negative case of the log inequality | `propagation.one_reading_residuals` | exact |
| A5 | The closed terms of `Γ(m, v)` | `propagation.plug_in_side_residual` | exact |
| Lemma 4 | (i): the difference of the two squared offsets, and `v*/2σ² = 1/s_p²` | `propagation.lemma_four_residuals` | exact |
| Lemma 4 | (ii): the slope of `G45`, and the square that caps `R′/R` at `√0.1` | `propagation.lemma_four_residuals` | exact |
| Lemma 4 | (iii): `√(1 + ε) − 1 = ε/(√(1 + ε) + 1)`, which caps the move of `√v` | `propagation.lemma_four_residuals` | exact |
| Lemma 4 | (i), (ii) and (iv): the inequalities themselves. They are A4's log inequality, the cap on the slope of `G45` from `R ≥ 1`, and the average taken term by term | | none |
| Lemma 4 | (iii): the coupling, the reach `W`, and the mean value theorem | | none |
| Lemma 4 | (iv): the first and third absolute moments of `τ` | `propagation.lemma_four_residuals` | exact |
| Lemma 4 | Every figure of the proof, from 0.506 to 47.8 and 22.8, each from the figures before it | `propagation.lemma_four_chain` | high-precision |
| Lemma 4 | The lemma itself, for moves up to 0.01 at the box's ends and centre, at every spread | `propagation.lemma_four_margin` | float |
| A6 | The weighted average, `v_q/v*`, `K/K*` and `m_q − m_y` | `propagation.engine_gaussian_residuals` | exact |
| A6 | The bounds on `ε_v` and on `K/K* − 1` in terms of `ε`, as inequalities | | none |
| A6 | `1.2e−29`, `1e−29`, 2.8, `2.9e−29`, `2e−27` and `1e−52`, each from the figures before it | `propagation.engine_gaussian_chain` | high-precision |
| A7 | `ē_q` as a formula, and that it grows with the spread | `propagation.plug_in_error_bound`, `propagation.main` | high-precision |
| A7 | `ē_q ≤ 2.5e−16` from A2's two figures at `σ = 0.7` | `propagation.engine_gaussian_chain` | high-precision |
| A7 | Lemma 4's `2e−27` is most of `ē_q` up to `σ = 0.084`, and not above it | `propagation.main` | high-precision |
| B1 | The three pieces of `p_h·KL_grid − p*·KL` | `propagation.reading_average_residuals` | exact |
| B2 | `p_h log p_h − p* log p* = δ_J·log p* + p_h·log(1 + ε_h)` | `propagation.reading_average_residuals` | exact |
| B2 | The floor on `p*` is smallest at `σ = 0.7` and is at least `1.64e−31` there | `posterior_tails.predictive_floor`, `propagation.main` | high-precision |
| B2 | 0.01, 71, 1.03, 72.1, 186 and 259, each from the figures before it | `propagation.reading_average_chain` | high-precision |
| B2 | `p* ≤ (2π)^{−1/2}`, and the three pieces' bounds as inequalities | | none |
| B3 | `18s_p ≤ 28.41`, `1.2e−29` and `4.6e−32` | `propagation.reading_average_chain` | high-precision |
| B3 | The trapezoid weights are positive and add up to `b − a`, and `T_h(p*) ≤ 1 + ε_D` | | none |
| B3 | `η_N` and `η_D` as formulas, and the two worked lines | `propagation.reading_sum_bounds`, `propagation.main` | high-precision |
| B3 | The state grid adds at most `2.6e−16` to `ε_N` | `propagation.reading_average_chain`, `propagation.main` | high-precision |
| RESULT | The table of `ē_q`, `η_N` and `η_D`, and that `η_N` and `η_D` grow with `σ` | `propagation.reading_sum_bounds`, `propagation.main` | high-precision |
| B4 | `value − E_box = [(N_g − N_box) − E_box(D_g − D_box)]/D_g` | `propagation.reading_average_residuals` | exact |
| B4 | The bound that follows, with `D_g ≥ D_box − η_D > 0` and `E_box ≥ 0` | | none |
| B4 | `P̄_out ≤ 7.6e−11` at every spread, `D_box − η_D ≥ 1 − 7.7e−11`, and the factor under `1 + 1e−10` | `outside_readings.bounds`, `propagation.reading_average_chain`, `propagation.main` | high-precision |
| B5 | `KL(y) ≥ 0`, and `KL(y) ≤ P(y)` because `p* < 1` | | none |
| B5 | The averages in the table's third and fifth rows, and the average of `x²` behind the fourth | `propagation.ceiling_residuals` | exact |
| B5 | Jensen's inequality and `log(1 + u) ≤ u` in the fourth row | | none |
| B5 | `2μ*² + 2K*²t² − (μ* + K*t)²` is a square | `propagation.ceiling_residuals` | exact |
| B5 | The rows add up to `a_0 + a_2t²` | `propagation.divergence_ceiling`, `propagation.ceiling_residuals` | exact |
| B5 | `0 ≤ KL(y) ≤ a_0 + a_2t²` on a grid of readings out to `30s_p`, at every spread | `propagation.ceiling_margin` | float |
| B5 | The reading's second moment about `μ*` is `2 + 1.1σ²` | `propagation.ceiling_residuals` | exact |
| B5 | `E ≤ Ē`, `N_box ≤ E` and `E_box ≤ Ē/(1 − 7.6e−11)` | | none |
| B5 | `dĒ/dw`, whose numerator and denominator are positive for `w > 0` | `propagation.gap_ceiling`, `propagation.ceiling_residuals` | exact |
| B5 | `Ē ≤ 3.08` at `σ = 0.7`, and `E_box ≤ 3.1` | `propagation.reading_average_chain` | high-precision |
| B5 | The gap at `σ = 0.7` is about 0.0073, and `Ē` is about 420 times it | `propagation.main` | float |
| B5 | `Ē` costs about 3% of the bound. Not evaluated | | none |
| B6 | `8.1e−11`, and the shares of 97% and 3%. Not evaluated | | none |
| C1 | `E − E_box = N_out − E_box·P_out` | `propagation.reading_average_residuals` | exact |
| C2 | The size of `E − E_box` is at most the larger of `N_out` and `E_box·P_out` | | none |
| C3 | `N_out ≤ a_0P_out + a_2M_2`, at `σ = 0.7` | `propagation.outside_ceiling_ratio` | quadrature |
| C3 | `P_out ≤ P̄_out` and `M_2 ≤ M̄_2`, from step 1.7 | `outside_readings.bounds` | high-precision |
| C4 | `E_box·P_out ≤ 3.1·P̄_out`, from B5's `E_box ≤ 3.1` and step 1.7's `P_out ≤ P̄_out` | | none |
| C5 | `81s_p² ≥ 162` | `propagation.reading_average_chain` | exact |
| C5 | `a_2M̄_2` is more than 20 times `3.1·P̄_out` at every spread | `propagation.outside_dominance` | high-precision |
| C5 | So the larger of the two bounds is the first, and `δ_out` bounds the size of `E − E_box` | | none |
| C6 | `6.2e−9`, and the share of 97%. Not evaluated | | none |
| D1 | The triangle inequality | | none |
| D2 | Every input is a formula in `σ` and the lattice constants, or a certified constant | | none |

### Step 3, rounding off

| Where | Claim | Check | Evidence |
| --- | --- | --- | --- |
| 3.1 | `ρ̄ = 2e−13` covers the roundoff `ρ(σ)`. A declaration, with its check described in 3.2 and not built | | none |
| 3.3 | The longest sum the engine forms is the one over the 1601 states | | none |
| 3.3 | `γ_1601 ≤ 1.78e−13` | `propagation.roundoff_factor`, `propagation.main` | exact |
| 3.3 | The standard analysis bounds a float sum's error by `γ_n` times the sum of its terms' absolute values | | none |
