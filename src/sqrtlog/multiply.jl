# Exact integer multiplication on the short cyclic axes (tape paper,
# Sections 5.1-5.4).
#
# Digits are placed at the Chinese-remainder addresses y_i = μ_i t mod a_i
# (μ_i = P_i^-1 mod a_i, P_i = ∏_{j<i} a_j), an isomorphism Z/S → ∏ Z/a_i,
# so the cyclic convolution of length S ≥ 2h (no wraparound) is
# A * B = √S U^*((U A) ⊙ (U B)) with U = ⊗ (U_{a_i} ⊕ I).  The real parts
# rounded to the nearest integer are the convolution coefficients, which
# radix-2^b carries turn into the product.
#
# Precision.  Every exact layer is unitary, so errors add.  With ε = 2^-P,
# X0 = √h (2^b - 1) ≥ ‖A‖, λ = number of phase and Walsh layers per
# transform, and c = 3·(blocks) + 2 bounding the error of a combined phase:
#   forward    E_f ≤ λ ε (c (X0 + 1) + √(2N))                  (needs E_f ≤ 1)
#   product    E_p ≤ E_f (2 X0 + 1) + √(2N) ε,  ‖(UA) ⊙ (UB)‖ ≤ X0²
#   adjoint    E_a ≤ E_p + λ ε (c (X0² + E_p + 1) + √(2N))
#   scale      E   ≤ (√S + ε) E_a + ε X0² + ε,
# (each layer: a truncation to the grid costs ≤ √(2N) ε, a phase or the
# constant 2^(-1/2) rounded to P bits costs ≤ c ε ‖x‖).  P is the least
# precision with E < 1/2 (the paper fixes 70k fractional bits instead).

struct Plan{L}
    prm::Params
    tr::Transform{L}
    μ::Vector{Int}
    sqrtS::FW{L}
end

function error_bound(prm::Params, P::Int, λ::Int, nblocks::Int)
    setprecision(BigFloat, 256) do
        ε = BigFloat(2)^-P
        N = BigFloat(2)^prm.k
        X0 = sqrt(BigFloat(prm.h)) * (BigFloat(2)^prm.b - 1)
        c = 3nblocks + 2
        r2N = sqrt(2N)
        Ef = λ * ε * (c * (X0 + 1) + r2N)
        Ef <= 1 || return BigFloat(Inf)
        Ep = Ef * (2X0 + 1) + r2N * ε
        Ea = Ep + λ * ε * (c * (X0^2 + Ep + 1) + r2N)
        return (sqrt(BigFloat(prm.S)) + ε) * Ea + ε * X0^2 + ε
    end
end

function choose_precision(prm::Params, λ::Int, nblocks::Int)
    P = 8
    while error_bound(prm, P, λ, nblocks) >= 0.5
        P += 1
    end
    return P
end

function compile_blocks(prm::Params)
    sds = Dict{Int,ShortDFT}()
    for ax in prm.axes
        haskey(sds, ax.a) || (sds[ax.a] = ShortDFT(ax.a, something(prm.J, min_rounds(ax.a))))
    end
    blocks = [compile_block(prm, blk, sds) for blk in prm.blocks]
    return blocks, sds
end

function Plan(prm::Params)
    blocks, sds = compile_blocks(prm)
    _, nph, nw, dmax = layer_counts(blocks)
    λ = nph + nw
    P = choose_precision(prm, λ, length(blocks))
    # integer bits: products ≤ X0², the unnormalized Walsh sums gain 2^(D/2),
    # the final scale √S ≤ 2^(k/2)
    ib = 2prm.b + lg2ceil(prm.h) + cld(dmax, 2) + cld(prm.k, 2) + 4
    L = cld(P + ib + 2, 64)
    return _plan(Val(L), prm, P, blocks, sds)
end
function _plan(::Val{L}, prm::Params, P::Int, blocks, sds) where {L}
    tr = Transform{L}(prm, P, blocks, sds)
    Pf = [prod(prm.axes[j].a for j in 1:i-1; init=1) for i in eachindex(prm.axes)]
    μ = [invmod(Pf[i] % prm.axes[i].a, prm.axes[i].a) for i in eachindex(prm.axes)]
    sqrtS = setprecision(BigFloat, P + 64) do
        FW{L}(trunc(BigInt, sqrt(BigFloat(prm.S)) * BigFloat(2)^P))
    end
    return Plan{L}(prm, tr, μ, sqrtS)
end

@inline function crt_address(pl::Plan, t::Int)
    idx = 0
    @inbounds for (i, ax) in enumerate(pl.prm.axes)
        idx |= mod(pl.μ[i] * t, ax.a) << ax.off
    end
    return idx
end

# bits [lo, lo+cnt) of the limb array as an Int (cnt ≤ 63)
@inline function getbits(a::Memory{Limb}, ao::Int, nlimbs::Int, lo::Int, cnt::Int)
    li, bi = divrem(lo, 64)
    li += 1
    w = li <= nlimbs ? (@inbounds a[ao+li]) >> bi : zero(Limb)
    if bi + cnt > 64 && li + 1 <= nlimbs
        w |= (@inbounds a[ao+li+1]) << (64 - bi)
    end
    return Int(w & ((one(Limb) << cnt) - 1))
end

function place_digits!(A::Vector{GC{L}}, a::Memory{Limb}, ao::Int, na::Int, pl::Plan{L}) where {L}
    fill!(A, zero(GC{L}))
    prm = pl.prm
    @inbounds for j in 0:prm.h-1
        dig = getbits(a, ao, na, j * prm.b, prm.b)
        dig == 0 && continue
        A[crt_address(pl, j)+1] = GC{L}(FW{L}(dig) << pl.tr.P, zero(FW{L}))
    end
    return A
end

@inline function putbits!(out::Memory{Limb}, pos::Int, v::Int, cnt::Int)
    li, bi = divrem(pos, 64)
    li += 1
    nl = length(out)
    w = Limb(v)
    li <= nl && (@inbounds out[li] |= w << bi)
    if bi + cnt > 64 && li + 1 <= nl
        @inbounds out[li+1] |= w >> (64 - bi)
    end
    return out
end

function carry_out!(out::Memory{Limb}, coeffs::Vector{Int128}, b::Int, n::Int)
    carry = zero(Int128)
    mask = (Int128(1) << b) - 1
    pos = 0
    for c in coeffs
        pos >= 2n && break
        v = c + carry
        putbits!(out, pos, Int(v & mask), b)
        carry = v >> b
        pos += b
    end
    while carry != 0 && pos < 2n
        putbits!(out, pos, Int(carry & mask), b)
        carry >>= b
        pos += b
    end
    return out
end

# r[ro+1 .. ro+2nl] ← a * b, both read as n-bit strings (n = prm.n),
# nl = cld(n, 64).
function multiply!(r::Memory{Limb}, ro::Int, a::Memory{Limb}, ao::Int, na::Int,
                   b::Memory{Limb}, bo::Int, nb::Int, pl::Plan{L}) where {L}
    prm = pl.prm
    P = pl.tr.P
    2prm.b + lg2ceil(prm.h) < 126 || throw(ArgumentError("coefficients exceed Int128"))
    N = 1 << prm.k
    u = Vector{GC{L}}(undef, N)
    v = Vector{GC{L}}(undef, N)
    w = Work(pl.tr)
    place_digits!(u, a, ao, na, pl)
    place_digits!(v, b, bo, nb, pl)
    transform!(u, pl.tr, w)
    transform!(v, pl.tr, w)
    L2 = GC{2L + 1}
    @inbounds for i in eachindex(u)
        u[i] = mul_trunc(u[i], v[i], P, L2)
    end
    transform!(u, pl.tr, w; adjoint=true)
    F2 = FW{2L + 1}
    s = resize(F2, pl.sqrtS)
    ncoef = min(2prm.h - 1, prm.S)
    coeffs = Vector{Int128}(undef, ncoef)
    @inbounds for t in 0:ncoef-1
        x = resize(F2, u[crt_address(pl, t)+1].re) * s
        c = round_shr(x, 2P)
        signbit(c) && error("negative coefficient: the error bound failed")
        coeffs[t+1] = Int128(c)
    end
    nl = cld(prm.n, 64)
    out = Memory{Limb}(undef, 2nl)
    fill!(out, zero(Limb))
    carry_out!(out, coeffs, prm.b, prm.n)
    copyto!(r, ro + 1, out, 1, 2nl)
    return r
end

operand_bits(z::NBig, l::Int) = 64 * (l - 1) + Base.top_set_bit(z.limbs[l])

"""
    mul_sqrtlog(x::NBig, y::NBig; kw...)

The product computed by this construction directly, at any size; keywords go
to `Params`.
"""
function mul_sqrtlog(x::NBig, y::NBig; kw...)
    (iszero(x) || iszero(y)) && return zero(NBig)
    la, lb = abs(x.signlen), abs(y.signlen)
    n = max(operand_bits(x, la), operand_bits(y, lb))
    pl = Plan(Params(n; kw...))
    nl = cld(n, 64)
    r = Memory{Limb}(undef, 2nl)
    multiply!(r, 0, x.limbs, 0, la, y.limbs, 0, lb, pl)
    return nbig_from_limbs(sign(x.signlen) * sign(y.signlen), r, 2nl)
end

# mpn-style entry: r[ro+1 .. ro+m+n] = a[1..m] * b[1..n] for normalized
# nonzero magnitudes, m ≥ n ≥ 1.
function mul_limbs!(r::Memory{Limb}, ro::Int, a::Memory{Limb}, ao::Int, m::Int,
                    b::Memory{Limb}, bo::Int, n::Int; kw...)
    nbits = max(64 * (m - 1) + Base.top_set_bit(@inbounds a[ao+m]),
                64 * (n - 1) + Base.top_set_bit(@inbounds b[bo+n]))
    pl = Plan(Params(nbits; kw...))
    nl = cld(nbits, 64)
    tmp = Memory{Limb}(undef, 2nl)
    multiply!(tmp, 0, a, ao, m, b, bo, n, pl)
    copyto!(r, ro + 1, tmp, 1, m + n)
    return nothing
end
