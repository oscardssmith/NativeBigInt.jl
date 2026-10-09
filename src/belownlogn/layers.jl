# Fast simultaneous synthetic butterfly layers (paper, Section 5), in
# Fürer's log-RAM (unit cost on O(log n)-bit words, random access).
#
# A layer applies H_0 = ½ [1 1; 1 -1] on D selected address bits of an array
# of Gaussian dyadics at once.  Writing C = H S H = aI + bX with a = (1+i)/2,
# b = (1-i)/2, the identity H_0^{⊗D} = b^D S_D C^{⊗D} S_D turns the layer into
# a C layer plus diagonal phases, and C^{⊗e} on a group of e = m f selected
# bits is computed by running the finite complex network of motifs.jl on
# W role streams whose frames are tensor powers of the phase frames
# C_U = H^{⊗m} diag(i^{wt(P_U x)}) H^{⊗m}.  Every edge between nested labels
# costs one child call C^{⊗f} on the f bits of one slot per vector of an
# orthonormal basis of its residual, so a node with e selected bits makes s
# child calls on streams of volume V/W, and s < Wm is the saving.  Edges of
# large rank instead make one whole-residual child on a f bits (batched-23's
# bulk children; see "whole-residual children" below), and widths e = m f + r
# process their r leftover bits individually, so children have mixed widths.
#
# The recurrence, the gates, the frames and the guard are linear algebra and
# are implemented as written.  Everything the paper spends on moving address
# bits along a tape is dropped:
#   * a change of binary basis P_M is a gather through a permutation table
#     and the role split is a strided copy (no packed selected-bit additions,
#     chunk swaps, compact controls or repair), so a node costs O(1) word
#     operations per coefficient;
#   * the rows of the role split come from any unselected address bits (the
#     polynomial index and the other axes), so there is no reservation of
#     q_0 = ⌈log_2 W⌉⌈log_m 2d⌉ selected axes as a row prefix and no chunk
#     width K: all D selected bits go to the network as one group.
#
# The recursion engages once a group holds e ≥ m selected bits.  The paper
# network (paired cubes, m = 66, W ≈ 2^2159) exists only as closed-form
# counts, which no representable input reaches; the recursive path is
# exercised by the tests with small networks.

# Network constants visible to the layer: either an explicit LinearNetwork
# (small, runnable) or the closed-form counts of the paper's network.
struct LayerCtx
    net::Union{Nothing,LinearNetwork}
    W::BigInt
    m::BigInt
    s::BigInt
    q::BigInt                 # child calls on any one dependency path through a node
    E::BigInt                 # local elementary operations on any one such path
    bulk_lo::Int              # edges of residual rank in [bulk_lo, bulk_hi] make one
    bulk_hi::Int              #   whole-residual child (empty when bulk_lo > bulk_hi)
    d::Int                    # the family parameter d of the layer
    leaf::Int                 # stop the recursion below this many bits (⌈d^β⌉, β = STOP_BETA)
    p::Int                    # grid precision of the arrays this context acts on
    onb_cache::Dict{Tuple{Int,Int},Tuple{Vector{F2Vec},Vector{Int}}}
end

# Stopping exponent β: leaves are groups of e < d^β selected bits.  Without
# tape overhead per node, a small β only shrinks the leaf exponent
# σ + β(1-σ) toward σ; the path-wise guard below does not depend on it.
const STOP_BETA = 1 // 1000
# smallest e with e ≥ d^β, by the exact comparison e^den ≥ d^num
function stop_width(d::Integer)
    e = 1
    while big(e)^denominator(STOP_BETA) < big(d)^numerator(STOP_BETA)
        e += 1
    end
    return e
end

# --- the path-wise dependency bounds ------------------------------------------
#
# The guard counts elementary coefficient operations (additions, sign
# changes, multiplications by i, halvings) on one dependency chain from an
# input coefficient to a result.  Such a chain, projected onto the network,
# is a directed path: it stays on one role stream through an edge (whose r
# residual vectors are r child calls in sequence, plus their inverse-child
# wrappers), and at a gate it either stays on its wire or moves from a source
# wire to a target wire.  The paper (and Colkitt's stopped-depth guard)
# instead concatenates every gate and all s child calls of a node, giving
# A(e) ≤ s A(e/m) + 64(W+m+1)^3; following one path gives
# A(e) ≤ q A(e/m) + E with
#   q: the largest number of child calls on one path,
#   E: the largest number of local operations on one path: at a gate an
#      update with n terms costs at most n + 2 (one coefficient sign and one
#      halving, then the remaining sequential additions), an edge costs 4
#      per child (sign passes and phase of an inverse child), and the
#      endpoint corrections cost 4 (pre sign, post sign, post phase, the
#      route sign).

# The largest total weight of a dependency path through an explicit network,
# by dynamic programming in gate order: `edgecost(r)` for an edge of residual
# rank r, `gatecost(n)` for passing an update with n terms, `pre`/`post` at
# the endpoints.
function path_dp(net::LinearNetwork, edgecost, gatecost, pre, post)
    W = net.W
    cur = copy(net.src_label)
    val = [isempty(net.pre_z[w]) ? zero(pre) : pre for w in 1:W]
    rank(from, to) = from == to ? 0 : abs(first(edge_residual(net, from, to)))
    for g in net.gates
        touched = Int[]
        for u in g.updates
            push!(touched, u.target)
            append!(touched, first.(u.terms))
        end
        unique!(touched)
        for w in touched
            val[w] += edgecost(rank(cur[w], g.label))
            cur[w] = g.label
        end
        v0 = copy(val)                              # gates read their saved inputs
        for u in g.updates
            srcs = first.(u.terms)
            isempty(srcs) && continue
            u.target in srcs && throw(ArgumentError("a gate reads its own target"))
            val[u.target] = max(v0[u.target], maximum(v0[srcs])) + gatecost(length(srcs))
        end
    end
    for w in 1:W
        val[w] += edgecost(rank(cur[w], net.snk_label[w])) + post
    end
    return maximum(val)
end

path_bounds(net::LinearNetwork) =
    (big(path_dp(net, r -> r, n -> 0, 0, 0)), big(path_dp(net, r -> 4r, n -> n + 2, 1, 3)))

# The closed form for the complex motif of any h, used for the paper's
# network.  Every gate gives one common label to all its wires, so along a
# path Σ r = dim(end) - dim(start) + 2 Σ(decreases) ≤ m + 2 Σ(decreases).
# The only decreasing edges are the central returns, each of loss h
# (checked in the residual table), and within one stage invocation every
# central return lies between the same two schedule rows, while a path never
# re-enters an earlier row; invocations of one stage share no wires.  So a
# path meets at most one return per stage: q = m + 6h.  In each stage
# invocation a path meets at most one gate per schedule row (the gates of a
# row touch disjoint wires), so at most 24 gates, each with at most
# T = max(v, z, C(h-1, 2), 4) terms: E = 24(T + 2) + 4q + 4.
function path_bounds(c::MotifCounts)
    c.kind === :complex || throw(ArgumentError("the layer uses the complex network"))
    q = big(c.m) + 6c.h
    T = max(c.v, c.z, binomial(big(c.h) - 1, 2), big(4))
    return q, 24 * (T + 2) + 4q + 4
end

# --- whole-residual children ----------------------------------------------------
#
# After the basis change of an edge, its a residual vectors occupy slots 1..a,
# i.e. the contiguous a f selected bits; with B the slots of inverse kernels,
#   ⊗_j (C^{ε_j})^{⊗f} = (-i)^{f|B|} Z_B C^{⊗af} Z_B,
# so the a children on f bits can be one child on a f bits (for a < m, a
# strict contraction).  That lowers the time moment, since a child of width
# a f costs (a/m)^σ < a m^-σ of its parent's volume, but deepens the
# dependency chain: (a f)^ρ > a f^ρ.  So only edges the guard can afford are
# batched: those with 2a > q, of which one path meets at most one (its child
# ranks sum to at most q), and with the path moment
#   (q - a)/m^ρ + (a/m)^ρ ≤ θ̄ < 1,   ρ = GUARD_RHO, θ̄ = GUARD_THETA,
# decided exactly via m^ρ ≥ M = ⌊m^(6/5)⌋ and, with t = 1 - a/m,
# (1 - t)^(6/5) ≤ 1 - (6/5) t + (3/25) t²/(1 - t).  The bound increases with
# a, so the batched ranks form an interval (q/2, a_max].
const GUARD_RHO = 6 // 5
const GUARD_THETA = 9999 // 10000
# ⌊m^ρ⌋, exactly
function mpow_rho_floor(m::Integer)
    num, den = numerator(GUARD_RHO), denominator(GUARD_RHO)
    target = big(m)^num
    M = big(m)^cld(num, den)                        # ≥ m^ρ
    lo, hi = big(0), M + 1                          # lo^den ≤ target < hi^den
    while hi - lo > 1
        mid = (lo + hi) >> 1
        mid^den <= target ? (lo = mid) : (hi = mid)
    end
    return lo
end
function bulk_path_moment_ok(a::Integer, q::Integer, m::Integer, M::Integer)
    t = (m - a) // big(m)
    U = (q - a) // M + 1 - GUARD_RHO * t + (3 // 25) * t^2 / (1 - t)
    return U <= GUARD_THETA
end
function bulk_range(q::Integer, m::Integer)
    M = mpow_rho_floor(m)
    lo = Int(fld(q, 2)) + 1
    hi = Int(m) - 1
    while hi >= lo && !bulk_path_moment_ok(hi, q, m, M)
        hi -= 1
    end
    return lo, hi
end

function LayerCtx(net::LinearNetwork, d::Int, p::Int; leaf::Int=stop_width(d),
                  bulk::Tuple{Int,Int}=bulk_range(first(path_bounds(net)), net.m))
    q, E = path_bounds(net)
    LayerCtx(net, big(net.W), big(net.m), big(residual_rank_sum(net)), q, E, bulk..., d, leaf, p,
             Dict{Tuple{Int,Int},Tuple{Vector{F2Vec},Vector{Int}}}())
end
function LayerCtx(counts::Union{MotifCounts,CompressedCounts}, d::Int, p::Int; leaf::Int=stop_width(d))
    q, E = path_bounds(counts)
    LayerCtx(nothing, counts.W, big(counts.m), counts.s, q, E, bulk_range(q, counts.m)..., d, leaf, p,
             Dict{Tuple{Int,Int},Tuple{Vector{F2Vec},Vector{Int}}}())
end
# closed form only: the layer runs individual kernels, so no path bounds
LayerCtx(c::PairedCubeCounts, d::Int, p::Int; leaf::Int=stop_width(d)) =
    LayerCtx(nothing, c.W, big(c.m), c.G * rank_mass(c), big(0), big(0), 1, 0, d, leaf, p,
             Dict{Tuple{Int,Int},Tuple{Vector{F2Vec},Vector{Int}}}())
isbulk(ctx::LayerCtx, a::Integer) = ctx.bulk_lo <= a <= ctx.bulk_hi
# The layer's network: the paired-cube network (sidecircuit.jl, m = 66,
# σ = 1 - 5137/10^7 with every residual one child).  The compressed h = 28
# network above (σ = 1 - 728/10^9) and the side-wire motifs remain as
# runnable or checkable instances.
const PAPER_NETWORK = PairedCubeCounts()
paper_layer_ctx(d::Int, p::Int) = LayerCtx(PAPER_NETWORK, d, p)

# The path-wise guard with whole-residual children.  A node on e = m f + r
# bits applies its r leftover kernels individually (8r) and runs the network
# on m f bits; a path meets singleton children of width f, at most one bulk
# child of width a f, and E local operations.  Claim A(u) ≤ K u^ρ: a leaf
# has A(u) ≤ 8u ≤ 8u^ρ, and an internal node (e ≥ m) has
#   A(e) ≤ K e^ρ max(q/m^ρ, (q - a)/m^ρ + (a/m)^ρ) + E + 8m ≤ θ̄ K e^ρ + E + 8m,
# at most K e^ρ once K ≥ (E + 8m)/((1 - θ̄) M).  The layer runs the network
# once on all D ≤ d selected bits, and the outer phases and b^D add
# D/2 + 9 ≤ 10 d^ρ, so every layer has dependency depth Δ ≤ C_0 d^{C_1},
# C_0 = K + 10, C_1 = ρ = 6/5, and the component width p + 2Δ + 3 is
# O(log n) once Δ ≤ p.  For the h = 28 compressed network: q = 22120,
# E = 110018, bulk ranks (11060, 21928], C_0 = 17632.  (The paper's
# concatenated guard had C_0 ≈ 2^311, C_1 ≈ 5.)
#
# The paired-cube network makes every residual one child, so a path meets
# many wide children and this guard does not apply; the layer's constants
# are that construction's semantic guard (completed children have bounded
# exact coefficients), C_1 = 1 and C_0 < 2^39206 (PR #152's certificate
# value, 39206 bits; C_0 = 32 m B^2 increases with R, W, s and the
# literal and readout charges, all of which birth-cut reuse only lowers).
# They only place the cutoff.
const GUARD_C1 = 1 // 1
const GUARD_C0 = big(2)^39206
function guard_c0(c::Union{MotifCounts,CompressedCounts})
    q, E = path_bounds(c)
    M = mpow_rho_floor(c.m)
    q // M <= GUARD_THETA || throw(ArgumentError("the path-wise guard needs q ≤ θ̄ m^ρ"))
    v = (E + 8c.m) // ((1 - GUARD_THETA) * M)
    return max(big(8), cld(numerator(v), denominator(v))) + 10
end

# Dependency-depth bound of the C layer on e bits for an explicit network,
# the path maximum taken exactly: singleton edges cost r (A(f) + 4), bulk
# edges A(a f) + 4, gates and endpoints as in path_bounds, plus 8r for the
# leftover kernels.
function depth_bound(ctx::LayerCtx, e::Int, memo::Dict{Int,BigInt}=Dict{Int,BigInt}())
    get!(memo, e) do
        m = Int(ctx.m)
        if ctx.net === nothing || e < m || e < ctx.leaf
            return big(8e)
        end
        f, r = divrem(e, m)
        Af = depth_bound(ctx, f, memo)
        edgecost(a) = isbulk(ctx, a) ? depth_bound(ctx, a * f, memo) + 4 : a * (Af + 4)
        return 8r + path_dp(ctx.net, edgecost, n -> n + 2, big(1), 3)
    end
end

# Guard bits for a layer on D selected bits: depth of the C layer on all of
# them, and the final b^D scale.
function guard_bits(ctx::LayerCtx, D::Int)
    A = depth_bound(ctx, D) + D ÷ 2 + 9
    A > 1 << 20 && throw(ArgumentError("guard bound $A too large to instantiate"))
    return Int(A)
end

# --- elementary kernels -------------------------------------------------------

# One C kernel on bit `bit` of the flat index (0-based), over the whole array:
# (u, v) ↦ ((u+v) + i(u-v), (u+v) - i(u-v)) / 2, the halving deferred to an
# exact arithmetic shift on the guarded numerators.
function c_kernel!(A::Vector{GC{L}}, bit::Int) where {L}
    n = length(A)
    step = 1 << bit
    @inbounds for base in 0:2step:n-1
        for i in base+1:base+step
            u = A[i]; v = A[i+step]
            s = u + v
            dI = mul_i(u - v)
            A[i] = (s + dI) >> 1
            A[i+step] = (s - dI) >> 1
        end
    end
    return A
end
c_kernels!(A::Vector{GC{L}}, bits) where {L} = (for b in bits; c_kernel!(A, b); end; A)

# Diagonal sign (−1)^{popcount(idx & mask)} on every entry.
function sign_mask!(A::Vector{GC{L}}, mask::Int) where {L}
    mask == 0 && return A
    @inbounds for idx in 0:length(A)-1
        isodd(count_ones(idx & mask)) && (A[idx+1] = -A[idx+1])
    end
    return A
end
# Phase i^{popcount(idx & mask)} (the paper's S_D) on every entry.
function phase_mask!(A::Vector{GC{L}}, mask::Int) where {L}
    mask == 0 && return A
    @inbounds for idx in 0:length(A)-1
        A[idx+1] = mul_ipow(A[idx+1], count_ones(idx & mask))
    end
    return A
end
function scale_ipow!(A::Vector{GC{L}}, k::Int) where {L}
    k & 3 == 0 && return A
    @inbounds for i in eachindex(A)
        A[i] = mul_ipow(A[i], k)
    end
    return A
end

# --- the recursive C layer on a stream -----------------------------------------
#
# A stream holds R rows of 2^e entries: S[g 2^e + x + 1], where the e active
# bits of x are laid out slot-major: bit (h-1) f + j is x_{h,j}, the selected
# bit of chunk j in slot h (1 ≤ h ≤ m, 0 ≤ j < f).

# Apply C^{⊗e} to every row of the stream.  For e = m f + r the top r bits
# are processed individually and then join the row index, so the network
# runs on m f bits (children have mixed widths f and a f).
function c_group!(S::Vector{GC{L}}, R::Int, e::Int, ctx::LayerCtx) where {L}
    e == 0 && return S
    m = ctx.m
    if ctx.net === nothing || e < m || e < ctx.leaf
        return c_kernels!(S, 0:e-1)
    end
    r = e % Int(m)
    if r > 0
        c_kernels!(S, e-r:e-1)
        return c_group!(S, R << r, e - r, ctx)
    end
    net = ctx.net
    W = net.W
    f = e ÷ Int(m)
    mint = Int(m)
    blk = 1 << e
    # pad the rows to a multiple of W with zero rows
    Rp = W * cld(R, W)
    if Rp > R
        resize!(S, Rp * blk)
        fill!(view(S, R*blk+1:Rp*blk), zero(GC{L}))
    end
    Rw = Rp ÷ W
    roles = [Vector{GC{L}}(undef, Rw * blk) for _ in 1:W]
    @inbounds for g in 0:Rp-1
        w = g % W + 1
        gw = g ÷ W
        copyto!(roles[w], gw * blk + 1, S, g * blk + 1, blk)
    end
    slotmask(h) = ((1 << f) - 1) << ((h - 1) * f)
    coordmask(coords) = isempty(coords) ? 0 : reduce(|, slotmask(h) for h in coords)
    # endpoint corrections before the network
    for w in 1:W
        sign_mask!(roles[w], coordmask(net.pre_z[w]))
    end
    cur = copy(net.src_label)
    touched = Int[]
    for g in net.gates
        empty!(touched)
        for u in g.updates
            push!(touched, u.target)
            for (r, _) in u.terms
                push!(touched, r)
            end
        end
        unique!(touched)
        for w in touched
            frame_change!(roles[w], Rw, e, f, cur[w], g.label, ctx)
            cur[w] = g.label
        end
        apply_gate!(roles, g)
    end
    for w in 1:W
        frame_change!(roles[w], Rw, e, f, cur[w], net.snk_label[w], ctx)
    end
    # endpoint corrections after the network, undo the signed exchange
    for w in 1:W
        sign_mask!(roles[w], coordmask(net.post_z[w]))
        scale_ipow!(roles[w], net.post_ipow[w] * f)
    end
    @inbounds for w in 1:W
        src = roles[net.rho[w]]
        sgn = net.route_sign[w]
        for g in 0:Rw-1
            gg = g * W + (w - 1)
            if sgn == 1
                copyto!(S, gg * blk + 1, src, g * blk + 1, blk)
            else
                for x in 1:blk
                    S[gg*blk+x] = -src[g*blk+x]
                end
            end
        end
    end
    if Rp > R
        @inbounds for i in R*blk+1:Rp*blk
            iszero(S[i]) || error("padded row not restored")
        end
        resize!(S, R * blk)
    end
    return S
end

# target += Σ coef·source pointwise over the role streams
function apply_gate!(roles::Vector{Vector{GC{L}}}, g::Gate) where {L}
    for u in g.updates
        tgt = roles[u.target]
        for (r, c) in u.terms
            src = roles[r]
            @inbounds for i in eachindex(tgt)
                tgt[i] = tgt[i] + apply_coef(c, src[i])
            end
        end
    end
    return roles
end
@inline function apply_coef(c::Coef, z::GC{L}) where {L}
    w = c.re == 1 ? z : c.re == -1 ? -z : c.re == 0 ? zero(GC{L}) : z * Int64(c.re)
    if c.im != 0
        w = w + (c.im == 1 ? mul_i(z) : c.im == -1 ? mul_negi(z) : mul_i(z) * Int64(c.im))
    end
    return c.sh == 0 ? w : w >> Int(c.sh)
end

# Orthonormal residual basis and kernel exponents of an edge, cached.
function edge_kernels(ctx::LayerCtx, from::Int, to::Int)
    get!(ctx.onb_cache, (from, to)) do
        net = ctx.net
        d, E = edge_residual(net, from, to)
        onb = f2orthonormal_basis(E)
        # i^{wt(v)[v·x]} with wt(v) odd: C_v for wt ≡ 1 (mod 4), C_v^{-1} for wt ≡ 3
        eps = [f2weight(v) % 4 == 1 ? 1 : -1 for v in onb]
        d < 0 && (eps .*= -1)      # a decreasing edge inverts the frame change
        (onb, eps)
    end
end

# Apply C_V C_U^{-1} (tensored over the f columns) to a role stream.
function frame_change!(S::Vector{GC{L}}, R::Int, e::Int, f::Int, from::Int, to::Int, ctx::LayerCtx) where {L}
    from == to && return S
    onb, eps = edge_kernels(ctx, from, to)
    isempty(onb) && return S
    m = Int(ctx.m)
    ρ = length(onb)
    cols = f2complete_basis(m, onb)            # M, columns v_1..v_ρ first
    icols = f2invert(cols)
    perm_M = column_perm(cols, m, f)           # x ↦ M x per column
    perm_Mi = column_perm(icols, m, f)
    blk = 1 << e
    tmp = similar(S)
    # g = P_M^{-1} S : g[x] = S[M x]
    @inbounds for g in 0:R-1, x in 0:blk-1
        tmp[g*blk+x+1] = S[g*blk+perm_M[x+1]+1]
    end
    if isbulk(ctx, ρ)
        # one child on slots 1..ρ: (-i)^{f|B|} Z_B C^{⊗ρf} Z_B
        neg = [h for h in 1:ρ if eps[h] == -1]
        zmask = isempty(neg) ? 0 : reduce(|, ((1 << f) - 1) << ((h - 1) * f) for h in neg)
        sign_mask!(tmp, zmask)
        child_bits!(tmp, R, e, 0, ρ * f, ctx)
        sign_mask!(tmp, zmask)
        scale_ipow!(tmp, -f * length(neg))
    else
        for h in 1:ρ
            child_slot!(tmp, R, e, f, h, eps[h], ctx)
        end
    end
    # S = P_M g : S[x] = g[M^{-1} x]
    @inbounds for g in 0:R-1, x in 0:blk-1
        S[g*blk+x+1] = tmp[g*blk+perm_Mi[x+1]+1]
    end
    return S
end

# Permutation table of x ∈ [2^(m f)] under a column-wise linear map given by
# its columns over F_2^m.
function column_perm(cols::Vector{F2Vec}, m::Int, f::Int)
    e = m * f
    perm = Vector{Int}(undef, 1 << e)
    # image of each single bit x_{h,j}: column h of the matrix, placed in column j
    img = zeros(Int, e)
    for h in 1:m, j in 0:f-1
        y = 0
        for h2 in 1:m
            cols[h][h2] && (y |= 1 << ((h2 - 1) * f + j))
        end
        img[(h-1)*f+j+1] = y
    end
    @inbounds for x in 0:(1<<e)-1
        y = 0
        xx = x
        while xx != 0
            b = trailing_zeros(xx)
            y ⊻= img[b+1]
            xx &= xx - 1
        end
        perm[x+1] = y
    end
    return perm
end

# One child: (C^{±1})^{⊗f} on the f bits of slot h of every row.  A negative
# kernel is one forward child wrapped in Z^{⊗f} on both sides and the phase
# (-i)^f: (C^{-1})^{⊗f} = (-i)^f Z^{⊗f} C^{⊗f} Z^{⊗f}.
function child_slot!(S::Vector{GC{L}}, R::Int, e::Int, f::Int, h::Int, eps::Int, ctx::LayerCtx) where {L}
    blk = 1 << e
    off = (h - 1) * f
    smask = ((1 << f) - 1) << off
    if eps == -1
        @inbounds for g in 0:R-1, x in 0:blk-1
            isodd(count_ones(x & smask)) && (S[g*blk+x+1] = -S[g*blk+x+1])
        end
    end
    child_bits!(S, R, e, off, f, ctx)
    if eps == -1
        @inbounds for g in 0:R-1, x in 0:blk-1
            isodd(count_ones(x & smask)) && (S[g*blk+x+1] = -S[g*blk+x+1])
        end
        scale_ipow!(S, -f)
    end
    return S
end

# C^{⊗w} on the w consecutive bits [off, off + w) of every row: gather them as
# the active bits of a child stream whose rows are (g, the other e - w bits).
function child_bits!(S::Vector{GC{L}}, R::Int, e::Int, off::Int, w::Int, ctx::LayerCtx) where {L}
    blk = 1 << e
    other = e - w
    lomask = (1 << off) - 1
    child = Vector{GC{L}}(undef, R * blk)
    cblk = 1 << w
    @inbounds for g in 0:R-1, y in 0:(1<<other)-1
        ylo = y & lomask
        yhi = y >> off
        base = (yhi << (off + w)) | ylo
        row = g * (1 << other) + y
        for z in 0:cblk-1
            child[row*cblk+z+1] = S[g*blk+(base|(z<<off))+1]
        end
    end
    c_group!(child, R * (1 << other), w, ctx)
    @inbounds for g in 0:R-1, y in 0:(1<<other)-1
        ylo = y & lomask
        yhi = y >> off
        base = (yhi << (off + w)) | ylo
        row = g * (1 << other) + y
        for z in 0:cblk-1
            S[g*blk+(base|(z<<off))+1] = child[row*cblk+z+1]
        end
    end
    return S
end

# --- the layer -----------------------------------------------------------------

# C^{⊗D} on the selected bit positions of a flat array (length a power of
# two): all D selected bits as one group through the network (its mixed-width
# recursion handles any D), the rows being the unselected bits.  The
# closed-form networks cannot be instantiated, so their layers are
# individual kernels.
function c_layer!(A::Vector{GC{L}}, selbits::Vector{Int}, ctx::LayerCtx) where {L}
    ctx.net === nothing && return c_kernels!(A, selbits)
    return group_through_stream!(A, selbits, ctx)
end

# Gather the entries of A into a stream whose active bits are `piece`, run
# the C group, and scatter back.
function group_through_stream!(A::Vector{GC{L}}, piece::Vector{Int}, ctx::LayerCtx) where {L}
    nb = trailing_zeros(length(A))
    e = length(piece)
    others = setdiff(0:nb-1, piece)
    R = 1 << length(others)
    blk = 1 << e
    S = Vector{GC{L}}(undef, R * blk)
    idx_of = (g, x) -> begin
        idx = 0
        for (k, b) in enumerate(others)
            (g >> (k - 1)) & 1 == 1 && (idx |= 1 << b)
        end
        for (k, b) in enumerate(piece)
            (x >> (k - 1)) & 1 == 1 && (idx |= 1 << b)
        end
        idx
    end
    @inbounds for g in 0:R-1, x in 0:blk-1
        S[g*blk+x+1] = A[idx_of(g, x)+1]
    end
    c_group!(S, R, e, ctx)
    @inbounds for g in 0:R-1, x in 0:blk-1
        A[idx_of(g, x)+1] = S[g*blk+x+1]
    end
    return A
end

# The simultaneous normalized butterfly layer: returns Q_p(H_0^{⊗D} A) on the
# selected bits, computed exactly on guarded numerators and truncated once
# toward zero (paper, Proposition on the simultaneous layer).
function butterfly_layer!(A::Vector{GC{L}}, selbits::Vector{Int}, ctx::LayerCtx) where {L}
    D = length(selbits)
    D == 0 && return A
    ispow2(length(A)) || throw(ArgumentError("array length must be a power of two"))
    G = guard_bits(ctx, D)
    Lw = cld(ctx.p + 2G + 4, 64)
    return _butterfly_layer!(Val(Lw), A, selbits, ctx, G)
end

function _butterfly_layer!(::Val{Lw}, A::Vector{GC{L}}, selbits::Vector{Int}, ctx::LayerCtx, G::Int) where {Lw,L}
    D = length(selbits)
    B = Vector{GC{Lw}}(undef, length(A))
    @inbounds for i in eachindex(A)
        B[i] = resize(GC{Lw}, A[i]) << G
    end
    mask = reduce(|, 1 << b for b in selbits)
    phase_mask!(B, mask)                       # S_D
    c_layer!(B, selbits, ctx)                  # C^{⊗D}
    phase_mask!(B, mask)                       # S_D
    # b^D = (-i/2)^{⌊D/2⌋} b^{D mod 2}, with b z = (z - i z)/2
    t = D ÷ 2
    scale_ipow!(B, -t)
    @inbounds for i in eachindex(B)
        z = B[i] >> t
        isodd(D) && (z = (z - mul_i(z)) >> 1)
        A[i] = resize(GC{L}, trunc_shr(z, G))
    end
    return A
end
