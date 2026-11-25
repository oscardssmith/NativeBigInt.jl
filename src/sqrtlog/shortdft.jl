# Short Fourier transforms on occupied coordinates (tape paper, Lemma 5.2).
#
# For an axis of length a, let r be the least power of two ≥ 2a - 1.  On
# C^{2r}, whose first a coordinates T hold one fiber and the rest are
# borrowed, the circuit below is exactly U_a ⊕ I with
# U_a = a^{-1/2} (e(jh/a)), e(t) = exp(2πit):
#
#   * V = Dc U_r^* L U_r Dc, where U_r = r^{-1/2} (e(ξh/r)) acts on the first
#     r coordinates, Dc = e(j²/(2a)) on j < a, and L applies
#     L(z) = [z √(1-|z|²); √(1-|z|²) -z̄] to each pair (ξ, r + ξ) with
#     z_ξ = sin ϕ λ_ξ, λ_ξ = a^{-1/2} Σ_{|t|<a} e(-t²/(2a) + ξt/r).  The
#     compression of V to T is sin ϕ U_a (Bluestein).
#   * With R = I - 2P_T, B = ((2V P_T V^* - I) R)^J V = (-1)^J (V R V^* R)^J V
#     equals U_a ⊕ B' once (2J + 1)ϕ = π/2 (amplitude amplification).
#   * With χ(t) = e((t² + (a mod 2) t)/(2a)), a-periodic, U_a = D1 C D3 with
#     D1 = χ(j), D3 = χ(-h) and C the circulant with kernel a^{-1/2} χ̄(t)
#     (e(jh/a) = χ(j)χ(-h)/χ(j-h)); its multipliers are
#     D2(ξ) = a^{-1/2} Σ_h χ̄(h) e(ξh/a).  On T (identity elsewhere),
#     (D1 ⊕ I) B^* (D2 ⊕ I) B (D3 ⊕ I) = U_a ⊕ I, which restores the
#     borrowed values exactly.
#
# The paper proves |λ_ξ| ≤ 40 for every a, ξ and takes J = 64, ϕ = π/258, so
# |z_ξ| < 1/2 uniformly.  Smaller J is equally exact whenever max |z_ξ| < 1/2
# at the given a; `min_rounds` finds the least such J (at most 64), which is
# the default per axis (measured |λ_ξ| is a few units, so J is 2–4).
#
# The circuit is a list of local operations on coordinates 0 .. 2r-1: phase
# diagonals, relabelings (the radix-2 bit reversal), and pair layers.  A pair
# layer applies a 2×2 unitary M to disjoint pairs; on tapes every pair layer
# is three Walsh rounds with phases, M = H Dout H Dmid H Din (paper's three
# common layer types), with M = H taking identity phases.

abstract type LOp end
struct LDiag <: LOp
    φ::Vector{Complex{BigFloat}}            # length 2r
end
struct LPerm <: LOp
    σ::Vector{Int}                          # the value at coordinate c moves to σ[c] (1-based)
end
struct LPairs <: LOp
    pairs::Vector{NTuple{2,Int}}            # 1-based coordinates (low, high)
    M::Vector{NTuple{4,Complex{BigFloat}}}  # row-major 2×2 unitaries
    isH::Bool                               # every M is H (identity phases)
end

# e(num/den), reduced mod 1 exactly before rounding
e_rat(num::Integer, den::Integer) = cispi(2 * BigFloat(mod(big(num), den)) / den)

function bitrev(x::Int, bits::Int)
    y = 0
    for _ in 1:bits
        y = (y << 1) | (x & 1)
        x >>= 1
    end
    return y
end

adjoint_op(op::LDiag) = LDiag(conj.(op.φ))
adjoint_op(op::LPerm) = LPerm(invperm(op.σ))
adjoint_op(op::LPairs) = LPairs(op.pairs, [(conj(m[1]), conj(m[3]), conj(m[2]), conj(m[4])) for m in op.M], op.isH)

struct ShortDFT
    a::Int
    r::Int
    J::Int
    prec::Int
    maxz::BigFloat                  # max |z_ξ|
    ops::Vector{LOp}
    seq::Vector{Int}                # op ids in application order
end

# λ_ξ for ξ = 0 .. r-1
function bluestein_multipliers(a::Int, r::Int)
    s = inv(sqrt(BigFloat(a)))
    λ = Vector{Complex{BigFloat}}(undef, r)
    for ξ in 0:r-1
        acc = zero(Complex{BigFloat})
        for t in -(a - 1):(a - 1)
            # -t²/(2a) + ξt/r over the common denominator 2ar
            acc += e_rat(-t^2 * r + 2a * ξ * t, 2a * r)
        end
        λ[ξ+1] = acc * s
    end
    return λ
end

# The least J ≥ 1 with max|λ_ξ| sin(π/(4J+2)) < 1/2 for axis length a.
function min_rounds(a::Int; prec::Int=128)
    setprecision(BigFloat, prec) do
        r = 1 << lg2ceil(2a - 1)
        m = maximum(abs, bluestein_multipliers(a, r))
        J = 1
        while m * sin(BigFloat(π) / (4J + 2)) >= 0.5
            J += 1
        end
        J
    end
end

function ShortDFT(a::Int, J::Int; prec::Int=256)
    a >= 2 || throw(ArgumentError("axis length must be at least 2"))
    setprecision(BigFloat, prec) do
        _shortdft(a, J, prec)
    end
end

function _shortdft(a::Int, J::Int, prec::Int)
    r = 1 << lg2ceil(2a - 1)
    lr = trailing_zeros(r)
    n2 = 2r
    ops = LOp[]
    add!(op) = (push!(ops, op); length(ops))
    one_ = one(Complex{BigFloat})
    sq2 = inv(sqrt(BigFloat(2)))
    Hm = (sq2 + 0im, sq2 + 0im, sq2 + 0im, -sq2 + 0im)

    # chirp Dc and its adjoint, R, and the global sign
    φc = fill(one_, n2)
    for j in 0:a-1
        φc[j+1] = e_rat(j^2, 2a)
    end
    iDc = add!(LDiag(φc)); iDcs = add!(adjoint_op(ops[iDc]))
    φR = fill(one_, n2); φR[1:a] .= -one_
    iR = add!(LDiag(φR))
    iNeg = add!(LDiag(fill(-one_, n2)))

    # U_r: bit reversal, then lr stages of (twiddle, H pairs); U_r^* reversed
    σ = collect(1:n2)
    for c in 0:r-1
        σ[c+1] = bitrev(c, lr) + 1
    end
    iBR = add!(LPerm(σ))
    stages = Tuple{Int,Int,Int}[]   # (twiddle, twiddle^*, pairs)
    for s in 1:lr
        m = 1 << s
        φt = fill(one_, n2)
        prs = NTuple{2,Int}[]
        for k0 in 0:m:r-1, j in 0:(m ÷ 2 - 1)
            φt[k0+j+m÷2+1] = e_rat(j, m)
            push!(prs, (k0 + j + 1, k0 + j + m ÷ 2 + 1))
        end
        it = add!(LDiag(φt))
        push!(stages, (it, add!(adjoint_op(ops[it])), add!(LPairs(prs, fill(Hm, length(prs)), true))))
    end
    Ur = [iBR; reduce(vcat, [[t, p] for (t, _, p) in stages])]
    Urs = [reduce(vcat, [[p, ts] for (_, ts, p) in reverse(stages)]); iBR]

    # the Bluestein pair layer
    ϕ = BigFloat(π) / (4J + 2)
    λ = bluestein_multipliers(a, r)
    z = sin(ϕ) .* λ
    maxz = maximum(abs, z)
    maxz < 0.5 || throw(ArgumentError("J = $J too small for a = $a: max|z| = $(Float64(maxz)) ≥ 1/2"))
    Ms = NTuple{4,Complex{BigFloat}}[]
    prs = NTuple{2,Int}[]
    for ξ in 0:r-1
        zz = z[ξ+1]
        c = sqrt(1 - abs2(zz)) + 0im
        push!(Ms, (zz, c, c, -conj(zz)))
        push!(prs, (ξ + 1, r + ξ + 1))
    end
    iL = add!(LPairs(prs, Ms, false)); iLs = add!(adjoint_op(ops[iL]))

    V = [iDc; Ur; iL; Urs; iDc]
    Vs = [iDcs; Ur; iLs; Urs; iDcs]
    # B = (-1)^J (V R V^* R)^J V and B^* = (-1)^J V^* (R V R V^*)^J, as lists
    # in application order (rightmost factor first)
    B = copy(V)
    for _ in 1:J
        push!(B, iR); append!(B, Vs); push!(B, iR); append!(B, V)
    end
    isodd(J) && push!(B, iNeg)
    Bs = Int[]
    isodd(J) && push!(Bs, iNeg)
    for _ in 1:J
        append!(Bs, Vs); push!(Bs, iR); append!(Bs, V); push!(Bs, iR)
    end
    append!(Bs, Vs)

    # D1, D2, D3
    χ(t) = e_rat(t^2 + (a % 2) * t, 2a)
    φ1 = fill(one_, n2); φ3 = fill(one_, n2); φ2 = fill(one_, n2)
    sa = inv(sqrt(BigFloat(a)))
    for j in 0:a-1
        φ1[j+1] = χ(j)
        φ3[j+1] = χ(-j)
        acc = zero(Complex{BigFloat})
        for hh in 0:a-1
            acc += conj(χ(hh)) * e_rat(j * hh, a)
        end
        φ2[j+1] = acc * sa
    end
    i1 = add!(LDiag(φ1)); i2 = add!(LDiag(φ2)); i3 = add!(LDiag(φ3))
    seq = [i3; B; i2; Bs; i1]
    return ShortDFT(a, r, J, prec, maxz, ops, seq)
end

# --- the three-round pair decomposition ---------------------------------------

# M = H Dout H Dmid H Din (applied to a vector: Din, H, Dmid, H, Dout, H).
# For M = H the phases are 1 (H³ = H); otherwise Q = H M must have all entries
# nonzero, which |z| < 1/2 guarantees for L(z), and holds for M = I.
function pair_phases(m::NTuple{4,Complex{BigFloat}})
    s2 = inv(sqrt(BigFloat(2)))
    Q11 = (m[1] + m[3]) * s2; Q12 = (m[2] + m[4]) * s2
    Q21 = (m[1] - m[3]) * s2
    c = abs(Q11); s = abs(Q12)
    γ = Q11 / c
    im_ = Complex{BigFloat}(0, 1)
    Din = (one(Complex{BigFloat}), Q12 / (im_ * s * γ))
    Dmid = (c + im_ * s, c - im_ * s)
    Dout = (γ, Q21 / (im_ * s))
    return (Din, Dmid, Dout)
end

function pair_phases_identity()
    o = one(Complex{BigFloat}); z = zero(Complex{BigFloat})
    return pair_phases((o, z, z, o))
end

# --- exact reference (tests) ----------------------------------------------------

# Apply a local op to a Complex{BigFloat} vector, directly from its definition.
function apply_ref!(x::Vector{Complex{BigFloat}}, op::LDiag)
    x .*= op.φ
    return x
end
function apply_ref!(x::Vector{Complex{BigFloat}}, op::LPerm)
    y = similar(x)
    for c in eachindex(x)
        y[op.σ[c]] = x[c]
    end
    copyto!(x, y)
end
function apply_ref!(x::Vector{Complex{BigFloat}}, op::LPairs)
    s2 = inv(sqrt(BigFloat(2)))
    for (k, (p, q)) in enumerate(op.pairs)
        u, v = x[p], x[q]
        if op.isH
            x[p] = (u + v) * s2; x[q] = (u - v) * s2
        else
            m = op.M[k]
            x[p] = m[1] * u + m[2] * v
            x[q] = m[3] * u + m[4] * v
        end
    end
    return x
end
function apply_ref!(x::Vector{Complex{BigFloat}}, sd::ShortDFT)
    for i in sd.seq
        apply_ref!(x, sd.ops[i])
    end
    return x
end
