# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

NativeBigInt.jl is a pure-Julia arbitrary-precision integer type (`NBig`) aiming
for GMP-competitive performance in the ~100–4000 bit regime. It reimplements the
mpn/mpz split of GMP in Julia and depends only on SIMD.jl (plus an optional
Random extension). Requires a recent Julia — it uses `Memory{UInt64}`.

## Commands

```bash
# Run a single test file — load the package, then include the file.
# (test/runtests.jl just includes the per-area files under one @testset.)
julia --project -e 'using NativeBigInt, Test, Random; include("test/test_kernels.jl")'

# Benchmarks (not part of CI; run under the bench env, which pins the deps)
julia --project=bench bench/bench_highlevel.jl [op...]        # NBig vs Base.BigInt, end-to-end
julia --project=bench bench/bench_kernels.jl <family> [sizes] # kernel/threshold selection vs GMP
```

`bench/bench_kernels.jl` takes a family (`micro`, `mul`, `sqr`, `div`, `kar`,
`dc`, `gcd`, `barrett`, `sqrt`) plus optional sizes; run it with no
args for the family list. `bench/bench_highlevel.jl` takes optional op filters.

There is no build/lint step — it's a plain Julia package.

## Architecture

**The layer structure (kernels → algorithms → NBig, mirroring GMP's mpn/mpz
split) and the per-layer algorithm inventory are documented in `README.md` —
read its Algorithms section for orientation, and update it there (not here)
when algorithms change.** The module include order in `src/NativeBigInt.jl`
reflects the dependency direction. Agent-relevant notes the README doesn't
cover:

- **Kernels (`src/kernels/*.jl`)** are sign-free primitives over raw
  `Memory{Limb}` (`Limb == UInt64`) with explicit offsets and lengths, written
  so LLVM emits `adc`/`mulx` chains, with SIMD.jl fast paths (`V8` =
  `SIMD.Vec{8,Limb}`, the shared width) and scalar cold paths for
  carry-chaining edge cases. Performance here is the whole point — check
  changes against `bench/` and, where relevant, the generated asm
  (`bench/asm_dump.jl`).
- **Dispatch thresholds live at the mpn layer** (`src/mul.jl`,
  `src/div.jl`, `src/gcd.jl`), never at the NBig level, and are
  benchmark-tuned: the constants live in those files (Karatsuba, fp NTT,
  divide-and-conquer division, subquadratic HGCD gcd) — retune them with
  `bench_kernels.jl kar` / `dc` / `gcd`.
- **Deleted algorithms:** Toom-3, the integer Goldilocks NTT (`src/ntt.jl`),
  and the single-prime fp pipeline were removed once the two-prime fp NTT
  beat them everywhere — git history has them; don't reintroduce variants
  without benchmark cause.
- **`src/belownlogn/`** is the preprint algorithm "Integer multiplication
  below n log n" (OpenAI, 2026-09-23), on this branch re-parametrized for
  Fürer's log-RAM (unit cost on O(log n)-bit words; arXiv 1402.1811), where
  it gives O(n/(log n)^κ) and the paper's tape-only machinery is dropped.
  Where the current state is documented (don't copy numbers from there
  into this file):
  - the log-RAM cost rows, side conditions and exponent certificate
    (`LOGRAM_*`, checked exactly in tests) and the size cutoff
    (`size_hypotheses_ok`): the header comments of `assembly.jl`;
  - which complex network the layer uses (`PAPER_NETWORK`), the
    whole-residual child rule and the dependency-depth guard: `layers.jl`;
    the network constructions themselves: `sidecircuit.jl` / `motifs.jl`;
  - the Gaussian expansion and compression maps: `resampling.jl` /
    `phasecell.jl`.

  It is exact at every size; `mul!` dispatches to it only where
  `size_hypotheses_ok` holds, which no representable input reaches, and it
  is orders of magnitude slower than the fp NTT. It is the one engine here
  that exists for correctness and faithfulness, not benchmarks; do not
  "tune" it into something else, and keep its tests (`test_belownlogn.jl`)
  exact against rational/BigFloat references. Include order in
  `src/belownlogn/belownlogn.jl` is the dependency order.
  `bench/bench_belownlogn.jl` times it.
- **`src/sqrtlog/`** is the November 2026 OpenAI pair "The logarithmic
  exponent of integer multiplication on tapes" (Section 5) and "… of finite
  Fourier transforms" (Sections 4–5), on the same log-RAM; `mul!` now
  dispatches to it (`above_sqrtlog_cutoff`) instead of `src/belownlogn/`.
  Where the current state is documented:
  - the call bound, the certified template and exponent (`SQRTLOG_*`) and
    the cutoff (`size_hypotheses_ok`): `certificate.jl`;
  - the multiplier and Lemma 5.2's short transforms: `multiply.jl`,
    `shortdft.jl`, `layers.jl`; the Walsh template and its recursion:
    `predictor.jl`, `walsh.jl`, `walsh_layer.jl` (labels in `labels.jl`).

  Same rules as `src/belownlogn/`: exact at every size, tests exact against
  rational/BigFloat references, not tuned for speed. Below the paper's
  sizes `Params` falls back to smaller axes (`paper_choice = false`), and
  `Recursion` miniatures exercise the template recursion in tests.
- `ext/NativeBigIntRandomExt.jl` is a weak-dependency extension (loaded when
  `Random` is available) providing `rand` over `NBig` ranges.

## Conventions and invariants

- `signlen` encodes both sign and length; `0` is the unique zero (`limbs` is
  `EMPTY_LIMBS`). Magnitude length is `nlimbs(x) = abs(x.signlen)`.
- Limb buffers are little-endian and **top-limb-normalized** (no leading zero
  limbs) at the NBig boundary; use `normlen`/`nbig_from_limbs` when constructing.
  Kernel buffers may be over-allocated — always pass explicit lengths/offsets.
- Kernels take `(buffer, offset, ..., n)` and are `@inbounds`; the caller owns
  bounds and aliasing correctness.

## Testing structure

Tests are split by layer and by strategy. `test_kernels.jl`, `test_algorithms.jl`,
`test_nbig.jl` are per-layer unit tests. `test_differential.jl` and
`test_mixed.jl` cross-check results against `Base.BigInt` over randomized inputs —
this is the primary correctness net, so new operations should be added to the
differential comparison against `BigInt`.
