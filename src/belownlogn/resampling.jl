# Gaussian resampling with the permutations left in the transform, the
# chirp, and the complex convolution by a coefficient twist (paper,
# Sections 8 and 9.4–9.5).
#
# For coprime s < t (s an odd prime, t a power of two) with θ = t/s - 1,
# the Harvey–van der Hoeven resampling identity reads, in the paper's form
# with both coordinate permutations retained,
#
#     P_s F_s = 2^(2α²) B_0 P_t F_t A,     (P_s u)_j = u_{t j},  (P_t v)_k = v_{-s k},
#
# with contractions A = S/2 (Gaussian expansion to length t) and
# B_0 = D' J' C (selection of the nearest coordinates, the Neumann inverse of
# N = C T D, and a diagonal scale).  Tensored over the d axes this gives
# R F_s = 2^γ B_0 Q F_t A with γ = 2 d α², and Q F_t is Bluestein's chirp:
# Q F_t u = ā · (a * (ā · u)) / T.  The cyclic convolution on the power-of-two
# box is the synthetic ring convolution of synthetic.jl after twisting the
# last coordinate by ζ^k, ζ = e^(π i / r).
#
# The Gaussian maps S' and E = N - I are evaluated block-wise by chirped
# correlation (below), each block one exact packed product through the
# established multiplier; their factors, and the chirp phases and roots,
# are computed once per axis with MPFR.  The Neumann inverse of N runs
# n_{α,θ} terms (neumann_terms).

# --- grid constants ------------------------------------------------------------------

const TABLE_GUARD = 32

# truncate x·2^F toward zero
grid_trunc(::Type{FW{L}}, x::BigFloat, F::Int) where {L} = FW{L}(trunc(BigInt, x * big(2)^F))

# e^(2πi num/den) on the p-bit disk grid
function grid_root(::Type{GC{L}}, num::Integer, den::Integer, p::Int) where {L}
    setprecision(BigFloat, p + TABLE_GUARD) do
        θ = 2 * BigFloat(pi) * BigFloat(mod(num, den)) / BigFloat(den)
        GC{L}(grid_trunc(FW{L}, cos(θ), p), grid_trunc(FW{L}, sin(θ), p))
    end
end

# --- one axis -------------------------------------------------------------------------

# --- chirped correlation blocks ---------------------------------------------------------
#
# The Gaussian maps by chirped correlation (Colkitt's batched-23 patch,
# eumemic's PR #5, "Gaussian maps by chirped correlation").  With σ = t/s,
# θ = σ - 1 and rational y,
#   e^{-πλ(σa + y - b)²} = e^{πλθb²} e^{-πλσθ(a + y/σ)²} e^{-πλσ(a - b + y/σ)²},
# so a block of sums F_b = Σ_a e^{-πλ(σa + y - b)²} f_a, 0 ≤ b < L_B, is one
# correlation c_b = Σ_a g_a K_{a-b} of the decayed inputs g_a with the kernel
# K_r, scaled by e^{πλθb²}.  Here every factor is rounded to P bits (an
# input factor bounded by 2^B is scaled by 2^-B first), the correlation of the
# integer roundings is computed exactly by packed products through the
# established multiplier, and the result is scaled by a P-bit
# 2^-Γ e^{πλθb²} and truncated once to the 2^-p grid.  With
# e^{πλθb²} ≤ 2^Γ over the block and P ≥ p + Γ + B + ⌈log2 L_A⌉ + 11 every
# output is within a few units 2^-p of the exact block sum (the lemma's
# P ≥ p + Γ + ⌈log2(F L_A)⌉ + 11).  The factors depend only on the axis, so
# every block is tabulated once.

struct ChirpBlock
    j0::Int                     # inputs j0, …, j0 + LA - 1 (indices periodic mod s)
    LA::Int
    LB::Int                     # correlation outputs b = 0, …, LB - 1
    sel::Vector{Int}            # correlation output b of each block output
    gfac::Vector{BigInt}        # round(2^(P-B) × input factor), per input
    krev::BigInt                # packed kernel: slot i holds round(2^P K_{LA-1-i})
    ksum::Vector{BigInt}        # Σ_a round(2^P K_{a-b}), per block output
    phi::Vector{BigInt}         # round(2^P 2^-Γ e^{πλθb²}), per block output
end

# The block tables for F_b = Σ_a e^{-πλ(σ(j0+a) - c - b)²} f_{j0+a} with the
# input factor f_j = e^{μ_j} (μ_j ≤ B log 2) times the data: a + y/σ =
# j0 + a - c/σ.  λ, σ, θ, c and μ are exact rationals.
function chirp_block(j0::Int, LA::Int, sel::Vector{Int}, λ::Rational{BigInt}, σ::Rational{BigInt},
                     c::Rational{BigInt}, μ, P::Int, Γ::Int, B::Int, slot::Int)
    θ = σ - 1
    LB = maximum(sel) + 1
    setprecision(BigFloat, P + B + Γ + 64) do
        π_ = BigFloat(pi)
        E(x) = exp(π_ * BigFloat(x))
        r2P = big(2)^P
        gfac = [round(BigInt, E(-λ * σ * θ * (j0 + a - c / σ)^2 + μ(j0 + a)) * r2P / big(2)^B) for a in 0:LA-1]
        kern(r) = round(BigInt, E(-λ * σ * (r + j0 - c / σ)^2) * r2P)
        K = Dict(r => kern(r) for r in -(LB - 1):(LA-1))
        krev = big(0)
        for i in 0:LA+LB-2
            krev |= K[LA-1-i] << (slot * i)
        end
        ksum = [sum(K[a-b] for a in 0:LA-1) for b in sel]
        phi = [round(BigInt, E(λ * θ * b^2) * r2P / big(2)^Γ) for b in sel]
        ChirpBlock(j0, LA, LB, sel, gfac, krev, ksum, phi)
    end
end

# The correlation for one block and one component: U holds the integer
# numerators (scale 2^p) of the inputs u_{j0+a}; returns Σ_a G_a K_{a-b} for
# the selected b, G_a = gfac_a U_a, by one packed product (G biased to be
# nonnegative, the bias removed through the kernel sums).
function block_correlation(bl::ChirpBlock, U::Vector{BigInt}, bias::BigInt, slot::Int)
    X = big(0)
    for a in bl.LA-1:-1:0
        X = (X << slot) | (bl.gfac[a+1] * U[a+1] + bias)
    end
    Z = BigInt(NBig(X) * NBig(bl.krev))
    mask = (big(1) << slot) - 1
    return [((Z >> (slot * (bl.LA - 1 + b))) & mask) - bias * bl.ksum[i] for (i, b) in enumerate(bl.sel)]
end

struct AxisMaps{L}
    s::Int
    t::Int
    p::Int
    α::Int
    K::Int                      # Neumann terms
    Dp::Vector{FW{L}}           # 2^-(2α²-2) exp(π α² v_j²/s²) at p bits, j = 0..s-1
    q::Vector{Int}              # q_j = ⌊t j/s + 1/2⌋
    v::Vector{Int}              # v_j = t j - s q_j ∈ (-s/2, s/2]
    # expansion S' = (2α)^-1 Σ_j e^{-πλ(σj - k)²} u_j, λ = (σα)^-2, blocks of
    # mS outputs from 3 mS + 3 inputs (mS = ⌈√p⌉α, the window of HvdH's Lemma 4.9)
    sblocks::Vector{ChirpBlock}
    sP::Int; sΓ::Int; sslot::Int
    # the correction E = N - I: (Nu)_ℓ = Σ_j e^{-πα²(σj - q_ℓ)²} e^{πα²β_j²} u_j,
    # blocks of mE indices from 3 mE + 1 inputs (mE = ⌈√p/(2α)⌉ + 1)
    eblocks::Vector{ChirpBlock}
    eP::Int; eΓ::Int; eB::Int; eslot::Int
end

# Neumann terms: n = ⌈p/(α²θ)⌉, or, under α ≥ 2 and α^-2 ≤ θ ≤ 1/4, the
# smaller of that and ⌈(p+1)/(4α²) + 1/θ⌉ (batched-23, Corollary
# "neumann-count": ‖E^n‖ ≤ 2^-p for the power bound
# ‖E^n‖ ≤ e^{πα²(1/(4θ)+1/2)} (2.01 e^{-πα²σ})^n).
function neumann_terms(α::Int, θ::Rational{BigInt}, p::Int)
    base = Int(cld(numerator(p // (α^2 * θ)), denominator(p // (α^2 * θ))))
    (α >= 2 && α^2 * θ >= 1 && θ <= 1 // 4) || return base
    fast = (p + 1) // (4α^2) + 1 / θ
    return min(base, Int(cld(numerator(fast), denominator(fast))))
end

function AxisMaps{L}(s::Int, t::Int, p::Int, α::Int) where {L}
    isodd(s) && s >= 3 && ispow2(t) && s < t || throw(ArgumentError("need an odd prime s < t = 2^k"))
    σ = big(t) // s; θ = σ - 1
    K = neumann_terms(α, θ, p)
    q = [fld(t * j, s) + ((2 * mod(t * j, s) >= s) ? 1 : 0) for j in 0:s-1]
    v = [t * j - s * q[j+1] for j in 0:s-1]
    Dp = Vector{FW{L}}(undef, s)
    setprecision(BigFloat, p + TABLE_GUARD) do
        π_ = BigFloat(pi)
        a2 = BigFloat(α)^2
        for j in 0:s-1
            x = π_ * a2 * BigFloat(v[j+1])^2 / BigFloat(s)^2
            Dp[j+1] = grid_trunc(FW{L}, exp(x) / big(2)^(2α^2 - 2), p)
        end
    end
    log2e(x) = setprecision(BigFloat, 128) do
        ceil(Int, BigFloat(pi) * BigFloat(x) / log(BigFloat(2))) + 1
    end
    # expansion blocks
    mS = ceil(Int, sqrt(p)) * α
    λS = 1 // (σ * α)^2
    sΓ = log2e(λS * θ * (mS - 1)^2)
    sP = p + sΓ + Base.top_set_bit(3mS + 3) + 12
    sslot = 2sP + p + 6 + Base.top_set_bit(3mS + 3)
    sblocks = ChirpBlock[]
    for k0 in 0:mS:t-1
        nout = min(mS, t - k0)
        j0 = fld(k0 * s, t) - mS
        push!(sblocks, chirp_block(j0, 3mS + 3, collect(0:nout-1), λS, σ, big(k0) // 1,
                                   j -> 0, sP, sΓ, 0, sslot))
    end
    # correction blocks; the input factor e^{πα²β_j²} ≤ 2^B, β_j = v_j/s periodic
    mE = ceil(Int, sqrt(p) / (2α)) + 1
    λE = big(α)^2 // 1
    eB = ceil(Int, 1.14 * α^2) + 1
    β(j) = big(v[mod(j, s)+1]) // s
    sels = [[q[ℓ+1] - q[ℓ0+1] for ℓ in ℓ0:min(ℓ0 + mE, s)-1] for ℓ0 in 0:mE:s-1]
    eΓ = log2e(λE * θ * maximum(maximum, sels)^2)
    eP = p + eΓ + eB + Base.top_set_bit(3mE + 1) + 12
    eslot = 2eP + p + 6 + Base.top_set_bit(3mE + 1)
    eblocks = ChirpBlock[]
    for (i, ℓ0) in enumerate(0:mE:s-1)
        push!(eblocks, chirp_block(ℓ0 - mE, 3mE + 1, sels[i], λE, σ, big(q[ℓ0+1]) // 1,
                                   j -> λE * β(j)^2, eP, eΓ, eB, eslot))
    end
    AxisMaps{L}(s, t, p, α, K, Dp, q, v, sblocks, sP, sΓ, sslot, eblocks, eP, eΓ, eB, eslot)
end

# Expansion Ã = S̃': the s values at `src` to t values at `dst`.  A block's
# outputs are (2α)^-1 Φ_b c_b 2^(Γ - 3P) in units of 2^-p, truncated toward
# zero once.
function expand_line!(dst::AbstractVector{GC{L}}, src::AbstractVector{GC{L}}, ax::AxisMaps{L}) where {L}
    s, p = ax.s, ax.p
    bias = big(1) << (ax.sP + p + 2)
    den = big(2ax.α) << (3ax.sP - ax.sΓ)
    k = 0
    for bl in ax.sblocks
        ins = [src[mod(bl.j0 + a, s)+1] for a in 0:bl.LA-1]
        cre = block_correlation(bl, [BigInt(z.re) for z in ins], bias, ax.sslot)
        cim = block_correlation(bl, [BigInt(z.im) for z in ins], bias, ax.sslot)
        for i in eachindex(bl.sel)
            dst[k+1] = GC{L}(FW{L}(div(bl.phi[i] * cre[i], den)), FW{L}(div(bl.phi[i] * cim[i], den)))
            k += 1
        end
    end
    return dst
end

# Ẽ z for z ∈ D_p^s, truncated to the grid: (N z)_ℓ by chirped blocks, whose
# j = ℓ term is exactly z_ℓ, minus z_ℓ.
function neumann_step!(out::Vector{GC{L}}, z::Vector{GC{L}}, ax::AxisMaps{L}) where {L}
    s, p = ax.s, ax.p
    bias = big(1) << (ax.eP + p + 2)
    sh = 3ax.eP - ax.eΓ - ax.eB
    ℓ = 0
    for bl in ax.eblocks
        ins = [z[mod(bl.j0 + a, s)+1] for a in 0:bl.LA-1]
        cre = block_correlation(bl, [BigInt(w.re) for w in ins], bias, ax.eslot)
        cim = block_correlation(bl, [BigInt(w.im) for w in ins], bias, ax.eslot)
        for i in eachindex(bl.sel)
            zl = z[ℓ+1]
            re = div(bl.phi[i] * cre[i] - (BigInt(zl.re) << sh), big(1) << sh)
            im = div(bl.phi[i] * cim[i] - (BigInt(zl.im) << sh), big(1) << sh)
            out[ℓ+1] = GC{L}(FW{L}(re), FW{L}(im))
            ℓ += 1
        end
    end
    return out
end

# Compression B̃_0 = D̃' J̃' C: the t values at `src` to s values at `dst`.
function compress_line!(dst::AbstractVector{GC{L}}, src::AbstractVector{GC{L}}, ax::AxisMaps{L},
                        bufs::NTuple{3,Vector{GC{L}}}) where {L}
    s, p = ax.s, ax.p
    cur, nxt, acc = bufs
    # C then the first Neumann term u/2
    @inbounds for j in 0:s-1
        cur[j+1] = trunc_shr(src[ax.q[j+1]+1], 1)
        acc[j+1] = cur[j+1]
    end
    sign = -1
    for _ in 2:ax.K
        neumann_step!(nxt, cur, ax)
        @inbounds for j in 1:s
            acc[j] = sign == 1 ? acc[j] + nxt[j] : acc[j] - nxt[j]
        end
        cur, nxt = nxt, cur
        sign = -sign
    end
    L2 = GC{2L + 1}
    @inbounds for j in 0:s-1
        dst[j+1] = mul_trunc(acc[j+1], ax.Dp[j+1], p, L2)
    end
    return dst
end

# --- the tensor interface on the padded box ----------------------------------------------

# A padded box ∏[0, t_i) stored lexicographically, axis 1 most significant.
struct Box
    t::Vector{Int}
    s::Vector{Int}
    strides::Vector{Int}
    size::Int
end
function Box(t::Vector{Int}, s::Vector{Int})
    d = length(t)
    strides = [prod(t[i+1:end]; init=1) for i in 1:d]
    Box(t, s, strides, prod(t))
end

# Apply the one-dimensional map along axis i to every line whose other
# coordinates are below the given limits (validity), reading `nin` values
# and writing `nout`; lines invalid elsewhere are already zero.
function along_axis!(box::Box, A::Vector{GC{L}}, i::Int, limits::Vector{Int}, nin::Int, nout::Int, f!) where {L}
    d = length(box.t)
    st = box.strides[i]
    linein = Vector{GC{L}}(undef, nin)
    lineout = Vector{GC{L}}(undef, nout)
    # enumerate the other coordinates
    others = [k for k in 1:d if k != i]
    nlines = prod(box.t[k] for k in others; init=1)
    for ℓ in 0:nlines-1
        base = 0
        valid = true
        rem = ℓ
        for k in reverse(others)
            c = rem % box.t[k]
            rem ÷= box.t[k]
            c < limits[k] || (valid = false)
            base += c * box.strides[k]
        end
        valid || continue
        @inbounds for j in 0:nin-1
            linein[j+1] = A[base+j*st+1]
        end
        f!(lineout, linein)
        @inbounds for j in 0:nout-1
            A[base+j*st+1] = lineout[j+1]
        end
        @inbounds for j in nout:box.t[i]-1
            A[base+j*st+1] = zero(GC{L})
        end
    end
    return A
end

# Ã on the box: expand the axes one at a time, source coordinates valid below
# s_i until expanded, then below t_i.
function expand_box!(A::Vector{GC{L}}, box::Box, axes::Vector{AxisMaps{L}}) where {L}
    limits = copy(box.s)
    for i in eachindex(box.t)
        along_axis!(box, A, i, limits, box.s[i], box.t[i], (o, l) -> expand_line!(o, l, axes[i]))
        limits[i] = box.t[i]
    end
    return A
end

# B̃_0 on the box: compress the axes one at a time.
function compress_box!(A::Vector{GC{L}}, box::Box, axes::Vector{AxisMaps{L}}) where {L}
    limits = copy(box.t)
    for i in eachindex(box.t)
        s = box.s[i]
        bufs = (Vector{GC{L}}(undef, s), Vector{GC{L}}(undef, s), Vector{GC{L}}(undef, s))
        along_axis!(box, A, i, limits, box.t[i], s, (o, l) -> compress_line!(o, l, axes[i], bufs))
        limits[i] = s
    end
    return A
end

# --- chirp, twist and complex convolution ----------------------------------------------------

struct ChirpData{L}
    box::Box
    p::Int
    r::Int
    zeta::Vector{GC{L}}          # ζ^k, k = 0..2r-1, ζ = e^(πi/r)
    chirp_exp::Vector{Int}       # exponent of ζ in a_j = ζ^(-Σ s_i j_i² r/t_i mod 2r)
    kernel_t::Vector{GC{L}}      # synthetic forward transform of ι(θ⁺·ã)
    pl::SynthPlan
end

function ChirpData{L}(box::Box, pl::SynthPlan, p::Int) where {L}
    d = length(box.t)
    r = box.t[d]
    r == pl.r || throw(ArgumentError("last axis must have length r"))
    zeta = [grid_root(GC{L}, k, 2r, p) for k in 0:2r-1]
    ce = Vector{Int}(undef, box.size)
    for idx in 0:box.size-1
        E = 0
        rem = idx
        for i in d:-1:1
            ji = rem % box.t[i]
            rem ÷= box.t[i]
            E -= box.s[i] * ji * ji * (r ÷ box.t[i])
        end
        ce[idx+1] = mod(E, 2r)
    end
    kern = [zeta[ce[idx+1]+1] for idx in 0:box.size-1]
    twist!(kern, r, zeta, +1, p)
    synth_forward!(kern, pl)
    ChirpData{L}(box, p, r, zeta, ce, kern, pl)
end

# multiply the coefficient at last-axis index k by ζ^(±k), truncating
function twist!(A::Vector{GC{L}}, r::Int, zeta::Vector{GC{L}}, dir::Int, p::Int) where {L}
    L2 = GC{2L + 1}
    @inbounds for idx in 0:length(A)-1
        k = idx % r
        k == 0 && continue
        θ = dir == 1 ? zeta[k+1] : zeta[2r-k+1]
        A[idx+1] = mul_trunc(A[idx+1], θ, p, L2)
    end
    return A
end

# x ↦ Q_p(ā · x) with the chirp phases
function chirp_phase!(A::Vector{GC{L}}, cd::ChirpData{L}) where {L}
    L2 = GC{2L + 1}
    @inbounds for idx in eachindex(A)
        A[idx] = mul_trunc(A[idx], conj(cd.zeta[cd.chirp_exp[idx]+1]), cd.p, L2)
    end
    return A
end

# The computed chirp transform C̃(x) = Q_p(ā · M̃_C(ã, Q_p(ā · x))), whose exact
# counterpart is Q F_t; M̃_C is the twisted synthetic convolution with the
# kernel's transform cached.
function chirp_transform!(x::Vector{GC{L}}, cd::ChirpData{L}) where {L}
    chirp_phase!(x, cd)
    twist!(x, cd.r, cd.zeta, +1, cd.p)
    synth_convolution!(x, cd.kernel_t, cd.pl; g_transformed=true)
    twist!(x, cd.r, cd.zeta, -1, cd.p)
    chirp_phase!(x, cd)
    return x
end

# The source transform F̃ = 2^γ B̃_0 C̃ Ã, exact counterpart R F_s.
function source_transform!(x::Vector{GC{L}}, box::Box, axes::Vector{AxisMaps{L}}, cd::ChirpData{L}, γ::Int) where {L}
    expand_box!(x, box, axes)
    chirp_transform!(x, cd)
    compress_box!(x, box, axes)
    @inbounds for i in eachindex(x)
        x[i] = x[i] << γ
    end
    return x
end
# The opposite-sign transform F̃⁺(z) = conj(F̃(conj z)), exact counterpart R F_s^+.
function source_transform_plus!(x::Vector{GC{L}}, box::Box, axes::Vector{AxisMaps{L}}, cd::ChirpData{L}, γ::Int) where {L}
    @inbounds for i in eachindex(x); x[i] = conj(x[i]); end
    source_transform!(x, box, axes, cd, γ)
    @inbounds for i in eachindex(x); x[i] = conj(x[i]); end
    return x
end
