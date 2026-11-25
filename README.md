# NativeBigInt.jl

Pure-Julia arbitrary-precision integer type (`NBig`) targeting GMP-competitive
performance from ~100 bits up. Requires a recent Julia (uses `Memory{UInt64}`).
Headline results (details and tables in Benchmarks below):

- `+`/`-`/`*`/`divrem`: faster than GMP through ~4k bits; `*` pulls ahead
  again from ~10k bits as the fp NTT takes over, growing to 2–4× from
  ~35k bits up.
- `gcd`/`gcdx`: within ~25% of GMP across the range, ahead from ~16k bits
  (subquadratic HGCD).
- `powermod`: parity around ~16k bits, ahead above (NTT-backed Barrett
  reduction).
- `isqrt`: within ~15% of GMP across the range, ahead below ~512 bits and
  above ~32k.

## Algorithms

Three layers, mirroring GMP's mpn/mpz split: raw limb kernels, sign-free
mpn-style algorithms over limb buffers, and the `NBig` value type on top.
Dispatch thresholds are benchmark-tuned (`bench/bench_kernels.jl`).

- **Kernels (`src/kernels/`):** sign-free limb-vector primitives —
  `add_n!`/`sub_n!`, `mul_1!`/`addmul_1!`/`submul_1!`, `mul_2!`/`addmul_2!`,
  `mul_basecase!`, `lshift!`/`rshift!`, `cmp_limbs`. Division uses a
  reciprocal-based `divrem_1!` (Möller–Granlund 2/1 normalized inverse, with
  a fused-shift path for unnormalized divisors), `div_3by2` for quotient
  estimation, and `divrem_bc!` — a radix-β² Knuth Algorithm D that produces
  two quotient limbs per pass via chained `div_3by2` estimates and a SIMD
  `submul_2!`, with a small-quotient subtraction fast path for near-equal
  bit lengths. Kernels are written so LLVM emits `adc`/`mulx` chains, with
  SIMD.jl fast paths and scalar cold paths for carry-chaining edge cases.

- **Multiplication (`src/mul.jl`):** subtractive Karatsuba (threshold ~29
  limbs) with a general unbalanced-operand path; `mul!`/`sqr!` hand off to
  the fp NTT at ~124 (mul) / 160 (sqr) balanced limbs. The NTT benchmarks
  better than Toom-3 at every size (and thus presumably better than the
  higher-degree Toom variants), so no Toom layer exists. There is no short-
  product (Mulders) layer either: `mullo!`/`sqrlo!` existed but every
  potential caller sits above the NTT crossover, where a truncated product
  saves nothing, so they were removed (see git history).

- **fp NTT multiplication (`src/fpntt.jl`):** the large-size engine that actually runs —
  number-theoretic transforms computed entirely in `Float64` in the style of
  FLINT's `fft_small`, with the convolution recombined by CRT over two
  just-under-2^50 primes (p₁ = 65205·2^34 + 1, p₂ = 2^50 − 2^38 + 1, both
  with 3²·5·7 | p−1; the ≈2^99.99 working modulus keeps the chunk width at
  ~46 bits at typical sizes, Garner recombination in the unpack). Products
  use the FMA error-free transform, reduction is a Barrett quotient via the
  magic-constant round, and twiddles are stored as Shoup-style `(w, w/p)`
  pairs — every operation is exactly correct by rounding-error analysis, not
  approximation, with lazy per-butterfly bounds keeping the hot loop pure
  mul/fma/add traffic (the analysis lives at the top of `src/fpntt.jl`).
  Radix-4 DIF forward; the inverse is the transposed forward network (same
  tables, reverse stage order — no inverse twiddles or 1/N pre-scale pass).
  Transform lengths are m·2^k for m | 315 (Winograd radix-3/5/7 passes,
  radix 3 up to twice) with bench-placed per-multiplier admission floors, so
  zero-padding waste is ≤ ~12.5% at small sizes and ≤ ~7% once transforms go
  DRAM-bound. Squaring runs one forward transform instead of two.

- **Multiplication below n log n (`src/belownlogn/`), log-RAM variant:** the
  construction of the OpenAI preprint *Integer multiplication below n log n*
  (September 23, 2026), re-parametrized for Fürer's log-RAM (unit cost on
  O(log n)-bit words), where SS-C is already O(n) and this construction gives
  **O(n / (log n)^κ) with κ = 326/10⁹ ≈ 2^−21.5**: everything that only
  moves address bits along a Turing tape is dropped, the compressed h = 28
  complex network of Colkitt's batched-23 patch is used alone with
  whole-residual children on its large-rank edges, the Gaussian maps are
  chirped correlations (batched-23, PR #5), ε = 9/20. Chinese-remainder
  axis layout, Gaussian resampling
  with both permutations retained in the transform, Bluestein chirp,
  coefficient twist, Nussbaumer synthetic transforms over Z[i][y]/(yʳ+1)
  with the simultaneous butterfly layers, signed Kronecker ring products
  through `mul!`, rounding and radix-2ᵇ carry recovery. Exact for every
  input length (p is re-derived from the paper's error chain at finite n).
  `mul!` dispatches to it where all its explicit size hypotheses hold,
  n ≥ 2^(2^50) bits (the binding one is α²θ ≥ 1 for the fast Gaussian maps),
  decided by exact integer arithmetic over any `Integer` size.
  See "Multiplication below n log n" below.

- **Multiplication with logarithmic exponent ½ (`src/sqrtlog/`), log-RAM:**
  the OpenAI preprints *The logarithmic exponent of integer multiplication
  on tapes* and *The logarithmic exponent of finite Fourier transforms*
  (November 24, 2026) on a RAM: prime-length axes through the CRT map,
  Bluestein short transforms made exact by amplitude amplification on
  borrowed coordinates, global (permutation, phase, selected-bit Walsh)
  layers, and the Walsh layers by the predict-and-repair template recursion.
  **O(n / (log n)^κ) with κ = 2747/10⁴** from n ≥ 2^(2^1042), where `mul!`
  dispatches to it (above the cutoff of the previous construction). Exact at
  every size. See "Multiplication with logarithmic exponent ½" below.

- **Division (`src/div.jl`):** multi-limb `divrem!` — Knuth Algorithm D over
  `divrem_bc!` below ~100 limbs, GMP-`dcpi1`-style divide-and-conquer
  division above (recursive 2n/n blocks over `mul!`, so it inherits
  Karatsuba and the NTT; 0.82–0.96× GMP's `mpn_tdiv_qr` from the crossover
  through at least 2048 limbs). The divisor and quotient sides are gated
  separately: `DC_DIV_THRESHOLD` on the divisor, the lower
  `DC_DIV_PARTIAL_THRESHOLD` on the quotient, since the leading partial
  block's cross-product arm beats schoolbook as soon as `mul!` is
  subquadratic. Sharing one threshold cost up to 2.1× on short quotients over
  large divisors. All four tier/mode combinations run through one
  quotient-peeling driver, `div_blocks!`, parametrized by engine (`DcEngine`
  here, Barrett `MuEngine` over `invert.jl`'s reciprocal) and by an
  exact-vs-approximate bottom block. The approximate mode (driven directly by
  `sqrt.jl`, the only consumer) is a one-sided quotient (never below the true
  one, within ~20 ulps dc / 6 mu) that skips all remainder work, via a
  triangle-truncated schoolbook mode (`divrem_bc!` with `approx`) and a dc
  recursion that peels the top quotient half exactly.

- **Barrett division (`src/invert.jl`):** `invertappr!` is a multi-limb
  approximate reciprocal — the Newton-doubling generalization of the
  `invert_limb`/`invert_pi1` kernels (GMP `mpn_invertappr`), one-sided and
  within 1 ulp, recursing above `INV_NEWTON_THRESHOLD = 72` and otherwise
  taking one direct 2n/n division. `mu_divrem!` (GMP `mpn_mu_div_qr`) builds
  blocked Barrett division on it: two multiplications per quotient block
  instead of dc division's recursive division per block, having paid for one
  reciprocal up front. That makes it O(M(n)) against dc's O(M(n)·log n),
  which is why `divrem!` dispatches to it once the reciprocal amortizes —
  measured D/M rises 4.3 → 6.1 → 7.8 at 512/2048/8192 limbs. The crossover
  moves with the *shape*, since the reciprocal is spread over
  `k = ⌈qn/m⌉` blocks: 0.91× dc for a balanced 2m/m at 1024 limbs, 0.90× for
  3m/m at 384, 0.87× for 5m/m at 256, improving to 0.40–0.68× by 4096.

- **gcd (`src/gcd.jl`):** Lehmer gcd/gcdext (Knuth Algorithm L) on 126-bit
  leading windows — two bracket-verified single-word phases per window,
  one fused matrix pass over the operands, and for gcdx a V-cofactor pair
  carried in lockstep. Above ~300 limbs (gcd; ~250 for gcdx) a subquadratic
  HGCD layer in the style of GMP's `mpn_hgcd` (Möller 2008) takes over:
  recursive half-gcd builds a 2×2 matrix of det-+1 mpn cofactors whose
  products route through `mul!`, for an O(M(n) log n) total — ahead of both
  the Lehmer loop and GMP's `mpn_gcd` from ~600 limbs (1.2× at 2000 limbs,
  widening).

- **Higher-level algorithms (`src/algorithms.jl`):**
  - *sqrt:* Karatsuba square root (Zimmermann), each level dividing the
    halved numerator by the top of the root buffer in place (no divisor
    construction or per-level renormalization). For `isqrt` above ~4k bits
    the top level is root-only: the divappr engines with one guard limb plus a
    mantissa-interval certificate settles the root without computing the
    remainder or the final square, reconstructing them only in the ambiguous
    band (~2⁻⁵⁷ of inputs, plus perfect squares).
  - *powermod:* sliding-window exponentiation reducing each product with
    Montgomery `redc!` (`src/montgomery.jl`, odd moduli) or `divrem!` (even)
    at small sizes, and above per-parity thresholds (~68 limbs odd, ~240
    even) a plain-domain Barrett reduction (HAC 14.42, `src/barrett.jl`)
    whose two per-product multiplies ride `mul!`.
  - *radix conversion* for `string`/`parse`: power-of-two bases pack/unpack
    bit windows directly (O(n)); other bases use per-limb `divrem_1!` /
    Horner below `STR_DC_THRESHOLD` (40 limbs) and a recursive
    split/combine around a `bb^(2^i)` power tree above, for O(M(n) log n)
    (the recursion lives in `src/nbig.jl`).

- **`NBig` (`src/nbig.jl`):** sign-magnitude value type
  (`signlen = sign * limb count`, little-endian normalized `Memory{UInt64}`),
  covering comparison, `+`/`-`/`*`, `divrem`/`div`/`rem`/`mod`/`fld`/`cld`,
  shifts, two's-complement bitwise ops, `^`, base 2–36 string conversion,
  and conversions to/from `Int64`/`UInt64`/`Int128`/`BigInt`/`Float64`.

## Multiplication below n log n

This branch analyzes the preprint's construction in Fürer's **log-RAM**
([*How fast can we multiply large integers on an actual computer?*](https://arxiv.org/abs/1402.1811)):
a RAM with unit-cost arithmetic (including `*`, `÷`) on O(log n)-bit words
and random access. There the n log n question moves down a level: SS-C
already runs in O(n) (Fürer, Theorem 1), the input is only n/log n words,
and Fürer conjectures an Ω(n) lower bound (his §5, open problem). The
OpenAI construction beats it for the same reason it beats n log n on a
Turing machine: its rank-saving butterfly layers do fewer than log T
additions per coefficient.

**What changes from the Turing-machine version.** Every coefficient has
Θ(p) = Θ(log n) bits, so it is O(1) words once the guard Δ is at most p, and
a record moves at O(1) per word. So everything the paper (and Colkitt's
[*A sharper exponent for integer multiplication*](https://github.com/CrocSwap/integer-mult-bounds)
and its community rounds) spends on moving address bits along a tape is
dropped, with the parameters it forced:

- the bit network and its interchange exponent τ (chunk swaps, projector
  batching, the controlled basis, compact controls and repair): a change of
  binary basis is a gather and the role split a strided copy, so a layer
  node costs O(1) words per coefficient and F(e) ≤ (s/W)·F(e/m) + O(1);
- the chunk width K = ⌊d^c⌋ and c, the prefix-slot moves and chunk-exchange
  rows, the CRT/axis layout row (axes are walked by stride);
- the row reservation q₀ = ⌈log₂W⌉⌈log_m 2d⌉: the role split takes its rows
  from any unselected address bits (polynomial index, other axes), so all D
  selected bits go to the network as one group.

**Cost rows** (word operations divided by n, as powers of p; T = Θ(n/p)):

| Row | Cost | Power of p |
|---|---|---|
| simultaneous butterfly rounds | T ℓ d^λ′ | −ε(1−λ′) |
| Gaussian line maps (chirped correlation, ≤ 30d Neumann terms) | T d² log p | −(1 − 2ε) |
| chirps, twists, CRT map | T d | −(1 − ε) |
| packed ring products (SS-C on log n-bit words) | n log(rp)/p | −ε |
| input, digits, carries, scaling | T | −1 |

with σ < λ < λ′ and σ + β(1−σ) < λ′. Side conditions: εC₁ < 1 (guard),
1 − 2ε > 0 (prime intervals, and α²θ ≥ 1 for the Gaussian maps).

**Parameters** (`LOGRAM_*` in `assembly.jl`, certified exactly in
`test_belownlogn.jl`):

- **Network: the compressed complex network at h = 28** (`sidecircuit.jl`).
  This is the complex side of Colkitt's batched-23 patch. It keeps the
  triple-based motif (data banks, h + 1 central wires, gather and scatter,
  labels in F₂^h) but replaces the v·z side wires of every invocation with
  a cancellation-free addition circuit:
  - **Disjoint sums** come from Zhihao Chen's paired weighted-triple
    producer (PR #7). There is one piece per target, split at injection
    until it leaves an outside point uncovered.
  - **Pair stars** are prefix/suffix sums (PR #3).
  - **Roles.** Every node is a reversible role, so an invocation has
    R = additions + pieces side roles running the transparent 12-step
    schedule.
  - **Bank sharing** (PR #4). Stage-1 and stage-3 auxiliary banks are
    shared, joined by an increasing edge of rank m − 2h.

  `sidecircuit.jl` ports the Python producers exactly (iteration orders
  included). It reproduces batched-23's 61,022 additions, 32,816 pieces and
  R = 93,838. The side map is checked exactly at h = 8, 10, 12, 28, and one
  invocation is simulated over Q with arbitrary scratch in both directions.
  The network enters as `CompressedCounts`:
  W = 2v²(v + R + h + 1) = 2,085,111,546,336,
  s = Wm − 2N + 2L = 45,772,350,635,112,192, η_c = 5/12,693,352, all as
  batched-23 prints them.
- **Whole-residual children** (batched-23's bulk children). After an
  edge's basis change, its a residual vectors occupy slots 1..a, a
  contiguous a·f bits, and ⊗(C^{ε_j})^{⊗f} = (−i)^{f|B|} Z_B C^{⊗af} Z_B. So
  the a children can be one child on a·f bits.
  - **Time.** A child of width a·f costs (a/m)^σ of its parent's volume
    instead of a·m^−σ.
  - **Depth.** The chain deepens: (af)^ρ > a·f^ρ. So only edges the guard can
    afford are batched: rank above q/2 (one per path) and path moment
    (q−a)/m^ρ + (a/m)^ρ ≤ θ̄ = 9999/10000 at ρ = 6/5. At h = 28 that is the
    interval (11060, 21928]. It holds both classes: the bank joins
    (m − 2h = 21896) and the stage-2 exits (m − h² = 21168), with
    v²(R + h + 1) copies each.
  - **Mixed widths.** Widths e = m·f + r run their r leftover bits as
    individual kernels, so the recursion takes any width.
- **Certificate.** The time moment certifies **σ = 1 − 728/10⁹**.
  batched-23 certified 1 − 7/10⁷ for the same network.
- **Choice of h.** Over even h (bank sharing pairs the points), σ peaks at
  h = 28 (a_c ≈ 7.293·10⁻⁷; 7.252·10⁻⁷ at h = 30). The side-wire motif
  peaks at h = 25 instead, with σ = 1 − 418/10¹² unbatched and
  1 − 135/10¹⁰ batched.
- **Stopping.** β = 1/1000 (leaves at e¹⁰⁰⁰ < d).
- **Fast Gaussian maps** (batched-23, eumemic's PR #5; `resampling.jl`).
  The preprint evaluates the expansion S′ and the correction E = N − I by
  direct windows, √p·α terms per output. Its row
  T·d·√p·α = n·p^(−(1/4 − 3ε/2)) capped ε below 1/6. Instead:
  - **Chirp identity.** With σ = t/s and θ = σ − 1,
    e^{−πλ(σa+y−b)²} = e^{πλθb²} e^{−πλσθ(a+y/σ)²} e^{−πλσ(a−b+y/σ)²}. So
    a block of outputs is one correlation of the decayed inputs with a
    Gaussian kernel, then a scale.
  - **Exact evaluation.** Every factor is rounded to P bits, with
    P ≥ p + Γ + B + log L_A + 11. The correlation is computed exactly by a
    packed integer product through `mul!`, then scaled and truncated once.
    The tests check S′ and E against BigFloat sums over the whole lattice.
  - **Neumann count.** The correction runs
    n_{α,θ} = min(⌈p/(α²θ)⌉, ⌈(p+1)/(4α²) + 1/θ⌉) ≤ 30d terms, under
    α ≥ 2 and α^−2 ≤ θ ≤ 1/4. That uses the power bound
    ‖E^n‖ ≤ e^{πα²(1/(4θ)+1/2)}(2.01e^{−πα²σ})^n.
  - **Parameters.** α = ⌊√(b/(8d))⌋, so γ = 2dα² ≤ b/4. α²θ ≥ 1 then
    needs b ≳ 32d², i.e. ε < 1/2. Where these hypotheses fail at small b,
    `Params` keeps the preprint's α.
- **Path-wise guard.** The paper's guard (and Colkitt's stopped-depth
  version) chains every gate and all s ≈ Wm child calls of a node:
  A(e) ≤ s·A(e/m) + 64(W+m+1)³, so C₀ ≈ 2³¹¹ and C₁ = 5 − 4β + ζ. One
  dependency chain only follows one path through the network, though:
  - **q, the child calls on one path.** Gates give all their wires one
    label, so a path's child calls are Σ|Δdim| = Δdim(endpoints) + 2·(its
    decreases), and only the central returns (loss h) decrease, at most once
    per stage. So q = m + 6h = 22,120 at h = 28.
  - **E, the local operations on one path.** Per stage, a path meets each
    of the 12 schedule steps at most once:
    - L and L⁻¹: a chain of at most depth + 1 = 24 addition nodes;
    - J: at most 12 injected pieces;
    - G: at most v = 3276 terms;
    - R: 4 terms;
    - V: 1 term.

    Adding 4 operations per child and 4 at the endpoints gives
    E = 110,018. The paper's E is 64(W+m+1)³ ≈ 2¹³².
  - **The bound.** With at most one bulk child per path, A(u) ≤ K·u^ρ by
    induction, where K = ⌈(E + 8m)/((1−θ̄)·m^ρ)⌉. That gives Δ ≤ C₀ d^{C₁}
    with C₀ = 17,632 and C₁ = 6/5. A dynamic program over the explicit
    side-wire networks (`path_dp`) checks q and E at h = 3, 4, and gives the
    exact depth bound the layer uses for explicit networks.
- **Exponent.** ε = 9/20, λ = 1 − 727/10⁹, λ′ = 1 − 726/10⁹. The
  butterflies bind at ε(1−λ′) = 3267/10¹⁰, and **κ = 326/10⁹ ≈ 2^−21.5**.
  ε trades κ (∝ ε) against the cutoff, which needs b^(1−2ε) ≳ 32. ε = 9/20
  puts it at b ≈ 2⁵⁰; ε = 2/5 would give 2²⁵ for 11% less κ.

  | log-RAM construction | κ |
  |---|---|
  | side-wire h = 25, ε = 10/61 | 68/10¹² |
  | + whole-residual children | 218/10¹¹ |
  | compressed h = 28 + whole-residual children | 119/10⁹ |
  | + fast Gaussian maps, ε = 9/20 | 326/10⁹ |

So the construction multiplies in O(n/(log n)^κ) word operations, o(n).
For comparison, the Turing-machine exponent of the same construction under
Colkitt's patch 78 is 2^−78.

**Cutoff.** `BelowNLogN.size_hypotheses_ok(b)` checks every explicit size
hypothesis exactly at b = ⌈log₂ n⌉, using worst cases over n:
- d ≥ 3, so every θ ≤ 1/4;
- the guard Δ ≤ p;
- the error chain at p = 6b;
- 2 ≤ α < √p and α² ≥ 4d, so α²θ ≥ 1;
- the prime intervals and prime counts;
- the role-split rows.

The fast Gaussian maps' α²θ ≥ 1 binds: b ≳ 32d². It holds for every
b ≥ 1,130,114,567,001,984 ≈ 2⁵⁰, i.e. n ≥ 2^(2^50) bits.

| Cutoff from | log₂ log₂ n |
|---|---|
| Turing-machine construction (patch 78, K ≥ 6) | 1.15·10¹³ |
| log-RAM, ε = 10/61: the paper's guard (C₀ ≈ 2³¹¹, C₁ ≈ 5) | ≈ 1721 |
| log-RAM, ε = 10/61: path-wise guard, the paper's γ ≤ b/4 | ≈ 28 |
| log-RAM, ε = 10/61: path-wise guard, exact error chain | ≈ 16 |
| log-RAM, ε = 9/20 with the fast Gaussian maps | ≈ 50 |

Satisfying the hypotheses is not the same as saving work. A layer's
recursion only engages once a group holds e ≥ m selected bits, which needs
d ≥ m = 21952, i.e. b ≥ 2³². That is below the cutoff now.

What is implemented:

- **The finite networks (`motifs.jl`).** Both constructions of Section 3 for
  any h: the three-stage, eight-row copy/gather/scatter/side-injection
  schedule over the three-element subsets of [h], the binary subspace labels
  of the complex network, and the closed-form counts. The constants printed
  by the preprint (h = 100), Colkitt's patch 78 (h = 46) and batched-23
  (complex h = 25) are reproduced. The scalar exchange lemma and the residual
  table (nesting, the I·c central returns of loss h, Σ|Δdim| = Wm − 2N + 2L)
  are checked at h = 3, 4.
- **The compressed network (`sidecircuit.jl`).** The side circuit and its
  roles are built for any even h ≥ 8. The bank-sharing network enters as
  closed-form counts, verified as described above. Neither the side-wire
  networks at h ≥ 22 nor the compressed one can be instantiated: their
  frames act on 2^m addresses per role.
- **The frame engine and simultaneous layer (`layers.jl`).** Role streams,
  frames C_U = H^⊗m diag(i^wt(P_U x)) H^⊗m, one child C^⊗f per orthonormal
  residual vector with inverse children as (−i)^f Z C Z, endpoint Z
  corrections, the guard-width recurrence, one truncation per layer. It is
  exercised for real on small networks and agrees with explicit frame
  matrices, including whole-residual children and leftover widths on a
  three-dimensional miniature. The h = 28 network cannot be instantiated,
  so its layers are individual kernels.
- **Transforms and recovery (`synthetic.jl`, `resampling.jl`,
  `assembly.jl`).** Verified against exact rational references
  (transforms, ring products, convolutions) and BigFloat DFTs (resampling
  identity R F_s = 2^γ B₀ Q F_t A, both signs), and end to end against
  `BigInt` from 1 bit to 2²⁰ bits with one, two and three axes.

The parameter formulas apply at every size. With ε = 9/20 they give
d = ⌊⌈log₂ n⌉^(9/20)⌋ = 2–6 axes at practical sizes, so the timing table
below, measured with d = 1 under the Turing-machine parametrization, is out
of date; its d = 2, 3 rows show the trend. With one axis, the construction
degenerates to: resample the digit vector to a power-of-two length, chirp
it, and perform the one remaining negacyclic convolution as four integer
products through the established multiplier. Concretely, an n-bit product
becomes twelve `mul!` calls on integers of about 150n bits, plus three
Gaussian resamplings:

| bits | d | p | T | setup | product | `mul!` | ratio |
|---|---|---|---|---|---|---|---|
| 16k | 1 | 117 | 8192 | 1.7 s | 0.27 s | 17 µs | 15,800 |
| 65k | 1 | 121 | 16384 | 1.5 s | 0.86 s | 48 µs | 17,900 |
| 262k | 1 | 136 | 65536 | 4.3 s | 3.8 s | 204 µs | 18,500 |
| 1M | 1 | 142 | 262144 | 19 s | 21 s | 1.1 ms | 18,900 |
| 65k | 2 | 244 | 16384 | 3.2 s | 4.5 s | 48 µs | 93,000 |
| 262k | 3 | 393 | 65536 | 3.7 s | 62 s | 203 µs | 304,000 |

The asymptotic log-RAM saving over SS-C is a factor (log₂ n)^κ; at
n = 2⁶⁴ that is 1 + 1.4·10⁻⁶.
`bench/bench_belownlogn.jl` reproduces the table.
`BelowNLogN.mul_belownlogn(x::NBig, y::NBig; d)` runs the algorithm directly.

## Multiplication with logarithmic exponent ½

The November 24, 2026 preprints show that one multitape machine multiplies
in n(log n)^(1/2+o(1)) steps, and that Ω(n√log n) is necessary under
variable-count Weak ETH; the companion proves N(log N)^(1/2+o(1)) linear
gates are necessary and sufficient for finite abelian Fourier transforms.
`src/sqrtlog/` implements the multiplication algorithm (tape paper,
Section 5) with its Walsh layers from the companion's Section 5, in the same
log-RAM model as above.

**The multiplier** (`params.jl`, `shortdft.jl`, `layers.jl`, `multiply.jl`):

- radix-2^b digits, b = ⌈log₂ n⌉, on N = 2^k positions; the cyclic
  convolution runs on pairwise coprime prime axes a_i (plus one power of two)
  through the CRT addresses y_i = μ_i t mod a_i, and
  A∗B = √S·U*((UA) ⊙ (UB)) with U = ⊗(U_{a_i} ⊕ I);
- each U_a (Lemma 5.2): a Bluestein chirp V whose compression to the fiber
  is sin ϕ·U_a, J rounds of amplitude amplification making it exact, and
  (D₁ ⊕ I)B*(D₂ ⊕ I)B(D₃ ⊕ I) = U_a ⊕ I restoring the 2r − a coordinates
  borrowed from the other seven of eight fiber batches;
- each pair layer is three Walsh rounds with per-pair phases after a routing
  permutation, so a block's circuit is a sequence of (permutation, phase,
  Walsh round on bit 0) steps; all blocks advance together and every global
  Walsh round is H on one bit per block;
- precision from an explicit error chain (all exact layers are unitary).

**The Walsh layers** (`cyclotomic.jl`, `labels.jl`, `predictor.jl`,
`walsh.jl`, `walsh_layer.jl`): a selected-bit layer of s bits splits into
pieces of 2A^j bits, each run W arrays at a time through one template of
A = 2(m + D − 1) slots whose σ calls recurse, so T(a) = O(a^θ) once
σ/W < A^θ. The template computes F = ∏_{j≤m} Q_j, which is the Walsh
transform up to signs and exchanging halves:

- predictor P_β on shifted batches, exact for counts in [µ − B, µ + B];
  each term C(y − u, h) is kept as a product of h affine factors (D + 1
  terms; the paper's monomial expansion has Σ_h C(m, h));
- L^b = P_β·I (Lemma 4.3) as b pencil stages A₀ ⊗ I + Σ_j B_j ⊗ Q_j;
- Hermite repair (Lemma 4.4) with Vandermonde checks on powers of η in
  Z[1/2][η], the rows packed into K[Y]/(Y^d + 1);
- every pencil stage routed through labels [q]^L: charged rectangles apply
  K per query, free rectangles (⟨d_v, d_w⟩ = 0) share the source and
  destination partial transforms across all m queries.

All of it is exact: tests check the Lemma 5.2 circuits (including J = 64),
the global transform, products against `BigInt`, the rectangle
decomposition, L^b = P_β·I, the repaired program, routed against direct
pencil stages, the template against the direct Walsh transform, and the
recursion (a miniature that engages) against butterflies, also inside a
fixed-point layer.

**Exponent** (`certificate.jl`). Per row of a template batch,
σ/W ≤ 4b[2Dm·N_ch/q^L + 4(D−1)Σ_{u odd} C(L,u)(log₂ q)^u] + 8(s/R)d.
The tests check this against the calls an instantiated template makes, and
certify at m = 2^1024 + 1, q = 2^92, L = 19:

| m | θ (σ/W < (2m)^θ) |
|---|---|
| 2^256 + 1 | 0.907 |
| 2^512 + 1 | 0.805 |
| 2^1024 + 1 | **0.7252** (certified) |
| 2^2048 + 1 | 0.667 |

A transform has O(log k) global layers, each O(N) for permutations and phases
(two half-address tables per layer) and O(N·D^θ) for its Walsh round on
D ≈ k/(100 log k) bits, so the multiplication takes
O(n/(log n)^κ) word operations with **κ = 2747/10⁴** (< 1 − θ), against
`LOGRAM_KAPPA` = 6924/10⁷ for the construction above. The exponent approaches ½ only as m → ∞.

**Cutoff.** The template engages once a Walsh round has 2A bits, i.e.
⌊⌊k/l⌋/4⌋ ≥ 2A with the paper's l = 20⌈log₂ k⌉: log₂ b ≥ 1042,
n ≥ 2^(2^1042) bits. The paper's own axis layout needs ⌊k/l⌋ ≥ 4
(k ≥ 1040); below it, `Params` uses smaller prime fields and blocks, and
the Walsh layers are butterflies. Without the template the pipeline is an
exact Θ(n) multiplier, and it runs at practical sizes, very slowly: J = 64
gives 258 Bluestein passes per axis, batch and transform.
`SqrtLog.mul_sqrtlog(x, y; l, blocksize, J)` runs it directly.

## Benchmarks

`bench/bench_highlevel.jl` compares `NBig` against `Base.BigInt` end-to-end
(construction not included) across the target bit-size regime. Ratio is
NBig time / BigInt time — lower is better; ≤1.0 means NBig is faster.
Shapes: `divrem` is 2n/n; `gcd`/`gcdx` operands share a planted n/2-bit
factor; `powermod` uses an n-bit modulus and a 512-bit-capped exponent.

| op | 128 | 256 | 512 | 1k | 2k | 4k | 8k | 16k | 32k |
|---|---|---|---|---|---|---|---|---|---|
| `+` | 0.51 | 0.55 | 0.92 | 0.60 | 0.88 | 0.75 | 1.02 | 1.48 | 1.21 |
| `-` | 0.53 | 0.50 | 0.89 | 0.60 | 0.83 | 0.88 | 1.17 | 1.82 | 1.55 |
| `*` | 0.50 | 0.61 | 0.87 | 0.87 | 1.12 | 1.19 | 1.12 | 0.84 | 0.65 |
| `divrem` | 0.41 | 0.37 | 0.66 | 0.86 | 1.05 | 0.82 | 0.88 | 1.04 | 1.10 |
| `gcd` | 1.04 | 1.11 | 1.09 | 1.08 | 1.16 | 1.09 | 1.06 | 0.99 | 0.81 |
| `gcdx` | 1.01 | 0.99 | 1.25 | 1.25 | 1.25 | 1.22 | 1.12 | 0.97 | 0.79 |
| `isqrt` | 0.81 | 0.96 | 1.14 | 1.09 | 1.12 | 1.14 | 1.07 | 1.05 | 0.94 |
| `powermod` (odd) | 2.00 | 1.14 | 1.95 | 1.67 | 1.36 | 1.33 | 1.48 | 1.07 | 0.76 |
| `powermod` (even) | 2.05 | 2.31 | 1.98 | 1.82 | 1.15 | 1.11 | 1.36 | 1.06 | 0.77 |

The broad shape: the core ring ops (`+`/`-`/`*`/`divrem`) beat GMP through
~4k bits and `*` pulls ahead again from ~10k as the fp NTT takes over
(`+`/`-` drift behind at 8k+, where both sides are memory-bound and GMP's
in-place reallocation wins). `gcd`/`gcdx` sit within ~25% throughout and
lead from ~16k. `powermod` pays GMP's assembly-Montgomery tax at small
sizes, reaches parity around 16k bits, and leads by ~25% at 32k where
Barrett reduction rides the NTT. `isqrt` sits within ~15% of GMP across the
range (per-input variance ±15%): the root-only divappr top level plus the
normalized-divisor level step and pool-sized allocations closed the former
~40% mid-range gap. Decimal `string`/`parse` are supported and benchmarked
in `bench_highlevel.jl` but slower than GMP's.

At the kernel level, Karatsuba carries ~2k–8k bits at rough GMP parity
(0.95–1.09× against `__gmpn_mul`, trading blows with GMP's hand-tuned Toom
assembly), and the two-prime fp NTT takes over at ~8k bits already ahead
(`bench/bench_kernels.jl mul`, AVX-512 machine; ratio is `mul!` /
`__gmpn_mul` on two equal operands):

| bits | 10k  | 16k  | 33k  | 49k  | 66k  | 98k  | 131k | 262k | 524k | 2.1M | 16.8M | 268M |
|------|------|------|------|------|------|------|------|------|------|------|-------|------|
| `*`  | 0.90 | 0.69 | 0.50 | 0.46 | 0.37 | 0.34 | 0.29 | 0.29 | 0.24 | 0.27 | 0.27  | 0.43 |

The lead reaches 2–4× from ~35k bits up, including the range where GMP has
switched to its own Schönhage–Strassen FFT. Squaring crosses over at the
same point with a similar lead. The fixed-prime chunk width shrinks slowly
as operands grow (the ratio drifting up in the 268M-bit column), but the
two-prime working modulus keeps the engine ahead through the largest sizes
that fit in memory.

Kernel- and threshold-level benchmarks against GMP's `__gmpn_*` functions
live in `bench/bench_kernels.jl`, a family-selecting driver (`micro`,
`mul`, `sqr`, `div`, `kar`, `dc`, `gcd`, `barrett`, `sqrt`); run
it with no args for the family list.
