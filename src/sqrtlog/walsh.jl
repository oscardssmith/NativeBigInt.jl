# Walsh transforms on prime tensor powers (Fourier paper, Section 5, and
# Proposition 5.2), at ℓ = 2.
#
# A row is an array on A = 2d axes of f bits (axis a in bits a f .. a f + f - 1),
# d = m + D - 1: axes 0 .. d-1 form the first half, d .. 2d-1 the second;
# axis j-1 (and d+j-1) is distinguished for query j = 1..m, axes m .. d-1
# (and their second-half partners) are auxiliary.  Column c is the c-th bit
# of every axis, a pair (x_c, y_c) of d-vectors.  With S the unnormalized
# Walsh transform on all Af bits and frequency coordinates (X_c, Z_c),
#   Q_j = S^-1 diag((-1)^{Σ_c (X_cj Z_cj + Σ_aux X_ci Z_ci)}) S,
# and since every auxiliary coordinate occurs m (odd) times, F = ∏ Q_j has
# kernel 2^{-df} (-1)^{(x+s)·(t'+y)}.  Hence the target
#   D_2^{⊗Af} = Swap ∘ 2^{df} diag((-1)^{s·t'}) F diag((-1)^{x·y}),
# Swap exchanging the halves, and F comes from the Section 4 program with
# every pencil stage routed through labels:
#
#   * At label v and query j, the first-half digits (x_j, x_aux) of a column
#     map to X = x_j d_v + Σ x_aux e_v in the label space (e_v a basis of
#     d_v^⊥) and the second half to Y = y_j d_v + Σ y_aux e*_v (the dual
#     basis), so ⟨X, Y⟩ = x_j y_j + x_aux·y_aux and, in these common
#     coordinates, Q_j is the same kernel K = 2^{-D}(-1)^{⟨X+S, T'+Y⟩} for
#     every v and j: a sign, a Walsh transform on the D common axes of each
#     half, the halves exchanged through G^{-1}, a sign.
#   * The identity on labels is a sum of rectangles (labels.jl).  A charged
#     rectangle sums its sources in common coordinates, applies K (2D calls
#     per row), mixes rows by B_j and distributes, for each j separately.
#   * A free rectangle I × J has ⟨d_v, d_w⟩ = 0 on it, so H = span{d_w : w ∈ J}
#     lies in d_v^⊥ for every source.  With D = H ⊕ C, the Walsh transform in
#     K splits into one along H, which at a source touches only auxiliary
#     axes and is shared by all j, and one along C into H^⊥, which at a
#     destination again touches only auxiliary axes and is taken after
#     summing over j.  Between them each j uses only monomial maps (address
#     permutations and signs) and row mixing.
#
# Every Walsh transform along one f-bit axis is a "call", counted, and made
# through `sys.call!` so the recursion (walsh_layer.jl) can supply it.

struct Sec5System <: QSystem
    m::Int
    d::Int
    f::Int
    lab::Labels
    rects::Vector{Rect}
    Mv::Vector{Vector{UInt64}};  Mvi::Vector{Vector{UInt64}}    # [d_v, e_v...] and inverse
    Ms::Vector{Vector{UInt64}};  Msi::Vector{Vector{UInt64}}    # [d_v, e*_v...] and inverse
    calls::Base.RefValue{Int}
    call!::Function                  # (row, axis) -> row, unnormalized D_2^{⊗f} along the axis
end

npos(sys::Sec5System) = 1 << (2sys.d * sys.f)

function walsh_axis_direct!(x::AbstractMatrix, axis::Int, f::Int)
    n = size(x, 1)
    for bit in axis*f:axis*f+f-1
        st = 1 << bit
        for i in 0:n-1
            (i & st) == 0 || continue
            @views begin
                u = x[i+1, :]; v = x[i+st+1, :]
                t = u .+ v
                v .= u .- v
                u .= t
            end
        end
    end
    return x
end

function Sec5System(m::Int, lab::Labels, f::Int; call! = nothing)
    isodd(m) || throw(ArgumentError("m must be odd (m ≡ 1 mod ℓ)"))
    d = m + lab.D - 1
    rects = rectangles(lab)
    Mv = [[lab.dv[v]; lab.E[v]] for v in 1:lab.nlab]
    Ms = [[lab.dv[v]; lab.Es[v]] for v in 1:lab.nlab]
    c! = call! === nothing ? ((x, a) -> walsh_axis_direct!(x, a, f)) : call!
    Sec5System(m, d, f, lab, rects, Mv, f2inv.(Mv), Ms, f2inv.(Ms), Ref(0), c!)
end

function do_call!(sys::Sec5System, x::KRow, axis::Int)
    sys.calls[] += 1
    sys.call!(x, axis)
    return x
end

# --- per-column maps -------------------------------------------------------------

# Column c of an address as a 2d-bit vector, and back.
@inline function getcol(addr::Int, c::Int, A::Int, f::Int)
    u = 0
    for a in 0:A-1
        u |= ((addr >> (a * f + c)) & 1) << a
    end
    return u
end
@inline function putcol(u::Int, c::Int, A::Int, f::Int)
    addr = 0
    for a in 0:A-1
        addr |= ((u >> a) & 1) << (a * f + c)
    end
    return addr
end

# A column map: column vector u ↦ (u', sign bit), the same in every column.
function colmap(fn, A::Int)
    tab = Vector{Tuple{Int,Bool}}(undef, 1 << A)
    for u in 0:(1 << A)-1
        tab[u+1] = fn(u)
    end
    seen = falses(1 << A)
    for (v, _) in tab
        seen[v+1] && error("column map is not a bijection")
        seen[v+1] = true
    end
    return tab
end

function apply_colmap(sys::Sec5System, x::KRow, tab)
    A, f = 2sys.d, sys.f
    y = similar(x)
    for addr in 0:size(x, 1)-1
        na = 0; sg = false
        for c in 0:f-1
            u2, s = tab[getcol(addr, c, A, f)+1]
            na |= putcol(u2, c, A, f)
            sg ⊻= s
        end
        @views y[na+1, :] .= sg ? .-x[addr+1, :] : x[addr+1, :]
    end
    return y
end

@inline bit(u::Int, i::Int) = (u >> i) & 1
@inline function getbits_at(u::Int, pos::Vector{Int})
    v = UInt64(0)
    for (t, p) in enumerate(pos)
        v |= UInt64(bit(u, p)) << (t - 1)
    end
    return v
end
@inline function setbits_at(u::Int, pos::Vector{Int}, v::UInt64)
    for (t, p) in enumerate(pos)
        u = (u & ~(1 << p)) | (Int((v >> (t - 1)) & 1) << p)
    end
    return u
end

# Axis positions (within a half) of query j's D coordinates: j-1, then the
# auxiliary axes.
qpos(sys::Sec5System, j::Int) = [j - 1; collect(sys.m:sys.d-1)]
auxpos(sys::Sec5System) = collect(sys.m:sys.d-1)

# --- spectral conversion and the exponents ----------------------------------------

function spectral!(sys::Sec5System, x::KRow)
    for a in 0:2sys.d-1
        do_call!(sys, x, a)
    end
    return x
end
function inverse_spectral!(sys::Sec5System, x::KRow)
    spectral!(sys, x)
    x .//= big(2)^(2sys.d * sys.f)
    return x
end

function kbits(sys::Sec5System, ν::Int)
    addr = ν - 1
    A, f, d, m = 2sys.d, sys.f, sys.d, sys.m
    k = 0
    for c in 0:f-1
        u = getcol(addr, c, A, f)
        aux = 0
        for i in m:d-1
            aux ⊻= bit(u, i) & bit(u, d + i)
        end
        for j in 1:m
            k ⊻= ((bit(u, j - 1) & bit(u, d + j - 1)) ⊻ aux) << (j - 1)
        end
    end
    return k
end

# Q_j directly (tests): S^-1 diag S.
function apply_q(sys::Sec5System, x::KRow, j::Int, lab::Int)
    y = spectral!(sys, copy(x))
    for ν in 1:size(y, 1)
        (kbits(sys, ν) >> (j - 1)) & 1 == 1 && (@views y[ν, :] .= .-y[ν, :])
    end
    return inverse_spectral!(sys, y)
end

# --- the routed pencil stage ---------------------------------------------------------

# Row mixing: Σ_entries ξ^e g(entry) Y[src], g selecting the Q_j coefficient
# (j ≥ 1) or the constant (j = 0).
function mix_rows(prog::Program, Y::Vector{KRow}, j::Int)
    out = Vector{KRow}(undef, prog.R)
    for i in 1:prog.R
        o = zero(Y[1])
        for en in prog.stage[i]
            g = j == 0 ? en.f.α : en.f.γ[j]
            iszero(g) && continue
            axpy_cyc!(o, g * cyc_eta(prog.dext, en.ξexp), Y[en.src])
        end
        out[i] = o
    end
    return out
end

# S_{v,j} followed by the input sign of K: ordinary v-layout → common.
function charged_in_map(sys::Sec5System, v::Int, j::Int)
    d, G = sys.d, sys.lab.G
    P1 = qpos(sys, j); P2 = P1 .+ d
    colmap(2d) do u
        X = f2apply(sys.Mv[v], getbits_at(u, P1))
        Y = f2apply(sys.Ms[v], getbits_at(u, P2))
        u2 = setbits_at(setbits_at(u, P1, X), P2, Y)
        (u2, pairing(G, X, Y))
    end
end

# After K's Walsh transforms (first half holds G T', second G S): exchange
# through G^{-1}, the output sign, then T_{w,j}^{-1}.
function charged_out_map(sys::Sec5System, w::Int, j::Int)
    d, G, Gi = sys.d, sys.lab.G, sys.lab.Ginv
    P1 = qpos(sys, j); P2 = P1 .+ d
    colmap(2d) do u
        T = f2apply(Gi, getbits_at(u, P1))
        S = f2apply(Gi, getbits_at(u, P2))
        u2 = setbits_at(setbits_at(u, P1, f2apply(sys.Mvi[w], S)), P2, f2apply(sys.Msi[w], T))
        (u2, pairing(G, S, T))
    end
end

# Free rectangle data: bases of H, C and the dual bases.
struct FreeRect
    h::Int
    Bfull::Vector{UInt64}       # [hB; cB]
    Bfi::Vector{UInt64}
    t1B::Vector{UInt64}         # C^⊥, dual to hB
    t2B::Vector{UInt64}         # H^⊥, dual to cB
end

function FreeRect(sys::Sec5System, r::Rect)
    D, G = sys.lab.D, sys.lab.G
    hB, _ = f2basis([sys.lab.dv[w+1] for w in r.J])
    h = length(hB)
    cB = f2complete(hB, [UInt64(1) << i for i in 0:D-1])
    Bfull = [hB; cB]
    # N with ⟨Bfull_k, N_l⟩ = δ: rows of N^-1 ... solve (G Bfull_k)·N_l = δ
    Arows = [f2apply(G, b) for b in Bfull]          # row k as a mask
    Acols = [reduce(|, (UInt64(bit(Int(Arows[k]), i - 1)) << (k - 1) for k in 1:D); init=UInt64(0)) for i in 1:D]
    # A x = e_l with A[k, i] = bit i of Arows[k]: columns Acols
    N = f2inv(Acols)
    return FreeRect(h, Bfull, f2inv(Bfull), N[1:h], N[h+1:D])
end

# Adapted basis at a label: [d_v, hB, complement of hB in d_v^⊥] (columns).
function adapted(sys::Sec5System, v::Int, hB::Vector{UInt64})
    c = f2complete(hB, sys.lab.E[v])
    B = [sys.lab.dv[v]; hB; c]
    return B, f2inv(B)
end

# Stage A at a source: auxiliary sign, then auxiliary digits reindexed to the
# adapted basis (H coordinates on the first h auxiliary axes).
function stageA_map(sys::Sec5System, v::Int, fr::FreeRect, Ad::Vector{UInt64}, Adi::Vector{UInt64})
    d = sys.d
    AX1 = auxpos(sys); AX2 = AX1 .+ d
    colmap(2d) do u
        xa = getbits_at(u, AX1); ya = getbits_at(u, AX2)
        sg = f2dot(xa, ya)
        X = f2apply(sys.Mv[v], xa << 1)          # ∈ d_v^⊥
        Y = f2apply(sys.Ms[v], ya << 1)
        cx = f2apply(Adi, X) >> 1; cy = f2apply(Adi, Y) >> 1
        (setbits_at(setbits_at(u, AX1, cx), AX2, cy), sg)
    end
end

# Source v, query j: stage-A layout → rectangle-common layout
# (first half: X_C coordinates, then θ; second half: Y_C, then θ').
function free_src_map(sys::Sec5System, v::Int, j::Int, fr::FreeRect, Ad::Vector{UInt64})
    d, D, h = sys.d, sys.lab.D, fr.h
    AX = auxpos(sys)
    P1 = qpos(sys, j)
    colmap(2d) do u
        sg = false; u2 = u
        for half in 0:1
            o = half * d
            xj = UInt64(bit(u, o + j - 1))
            auxv = getbits_at(u, AX .+ o)              # θ (h bits), then β
            θ = auxv & ((UInt64(1) << h) - 1)
            β = auxv >> h
            r = f2apply(Ad, xj | (β << (1 + h)))       # x_j d_v + Σ β c'
            ρ = f2apply(fr.Bfi, r)
            ρH = ρ & ((UInt64(1) << h) - 1); ρC = ρ >> h
            sg ⊻= f2dot(ρH, θ)
            u2 = setbits_at(u2, P1 .+ o, ρC | (θ << (D - h)))
        end
        sg ⊻= (bit(u, j - 1) & bit(u, d + j - 1)) == 1
        (u2, sg)
    end
end

# Query j → destination w: rectangle-common layout → pre-stage-B layout
# (first half: s_j, then φ', δ' on the auxiliary axes; second half: t'_j, φ, δ).
function free_dst_map(sys::Sec5System, w::Int, j::Int, fr::FreeRect, Bw::Vector{UInt64}, Bwi::Vector{UInt64})
    d, D, h = sys.d, sys.lab.D, fr.h
    AX = auxpos(sys)
    P1 = qpos(sys, j)
    colmap(2d) do u
        sg = false; u2 = u
        dist = UInt64[0, 0]
        for half in 0:1
            o = half * d
            v = getbits_at(u, P1 .+ o)
            φ = v & ((UInt64(1) << (D - h)) - 1)
            θ = v >> (D - h)
            T1 = f2apply(fr.t1B, θ)
            co = f2apply(Bwi, T1)                    # (t'_j, γ0, δ)
            tj = co & 1
            γ0 = (co >> 1) & ((UInt64(1) << (D - h)) - 1)
            δ = co >> (1 + D - h)
            sg ⊻= f2dot(φ, γ0)
            # first-half data (X side) lands in the second half and vice versa
            oo = (1 - half) * d
            dist[2-half] = tj
            u2 = setbits_at(u2, [oo + j - 1], tj)
            u2 = setbits_at(u2, AX .+ oo, φ | (δ << (D - h)))
        end
        sg ⊻= (dist[1] & dist[2]) == 1             # s_j t'_j
        (u2, sg)
    end
end

# Stage B layout → ordinary w-layout: auxiliary digits (γ, δ) in the basis
# [t2B, c''] back to e_w / e*_w coordinates, and the auxiliary output sign.
function stageB_map(sys::Sec5System, w::Int, fr::FreeRect, Bw::Vector{UInt64})
    d = sys.d
    AX1 = auxpos(sys); AX2 = AX1 .+ d
    colmap(2d) do u
        g1 = getbits_at(u, AX1); g2 = getbits_at(u, AX2)
        S = f2apply(Bw, g1 << 1); T = f2apply(Bw, g2 << 1)
        sa = f2apply(sys.Mvi[w], S) >> 1; ta = f2apply(sys.Msi[w], T) >> 1
        (setbits_at(setbits_at(u, AX1, sa), AX2, ta), f2dot(sa, ta))
    end
end

function pencil!(sys::Sec5System, out, Y, prog::Program)
    nl = sys.lab.nlab
    d, D, m = sys.d, sys.lab.D, sys.m
    scale = big(2)^(D * sys.f)
    for w in 1:nl
        out[w] = mix_rows(prog, Y[w], 0)
    end
    for r in sys.rects
        if !r.free
            for j in 1:m
                any(en -> any(!iszero, en.f.γ[j]), (en for i in 1:prog.R for en in prog.stage[i])) || continue
                acc = [zero(Y[1][1]) for _ in 1:prog.R]
                for v in r.I
                    tab = charged_in_map(sys, v + 1, j)
                    for i in 1:prog.R
                        acc[i] .+= apply_colmap(sys, Y[v+1][i], tab)
                    end
                end
                for i in 1:prog.R, a in [qpos(sys, j); qpos(sys, j) .+ d]
                    do_call!(sys, acc[i], a)
                end
                mixed = mix_rows(prog, acc, j)
                for w in r.J
                    tab = charged_out_map(sys, w + 1, j)
                    for i in 1:prog.R
                        out[w+1][i] .+= (r.ω / scale) .* apply_colmap(sys, mixed[i], tab)
                    end
                end
            end
        else
            fr = FreeRect(sys, r)
            hB = fr.Bfull[1:fr.h]
            # stage A, shared by all j
            GA = Dict{Int,Vector{KRow}}()
            Ads = Dict{Int,Vector{UInt64}}()
            for v in r.I
                Ad, Adi = adapted(sys, v + 1, hB)
                Ads[v] = Ad
                tab = stageA_map(sys, v + 1, fr, Ad, Adi)
                rows = [apply_colmap(sys, Y[v+1][i], tab) for i in 1:prog.R]
                for i in 1:prog.R, t in 0:fr.h-1
                    do_call!(sys, rows[i], m + t)
                    do_call!(sys, rows[i], d + m + t)
                end
                GA[v] = rows
            end
            Bws = Dict{Int,Tuple{Vector{UInt64},Vector{UInt64}}}()
            for w in r.J
                cpp = f2complete(fr.t2B, sys.lab.E[w+1])
                Bw = [sys.lab.dv[w+1]; fr.t2B; cpp]
                Bws[w] = (Bw, f2inv(Bw))
            end
            acc = Dict(w => [zero(Y[1][1]) for _ in 1:prog.R] for w in r.J)
            for j in 1:m
                com = [zero(Y[1][1]) for _ in 1:prog.R]
                for v in r.I
                    tab = free_src_map(sys, v + 1, j, fr, Ads[v])
                    for i in 1:prog.R
                        com[i] .+= apply_colmap(sys, GA[v][i], tab)
                    end
                end
                mixed = mix_rows(prog, com, j)
                for w in r.J
                    tab = free_dst_map(sys, w + 1, j, fr, Bws[w]...)
                    for i in 1:prog.R
                        acc[w][i] .+= apply_colmap(sys, mixed[i], tab)
                    end
                end
            end
            # stage B at each destination, after summing over j
            for w in r.J
                tab = stageB_map(sys, w + 1, fr, Bws[w][1])
                for i in 1:prog.R
                    x = acc[w][i]
                    for t in 0:D-fr.h-1
                        do_call!(sys, x, m + t)
                        do_call!(sys, x, d + m + t)
                    end
                    out[w+1][i] .+= (r.ω / scale) .* apply_colmap(sys, x, tab)
                end
            end
        end
    end
    return out
end

# --- the template: unnormalized D_2^{⊗Af} on a batch -----------------------------------

struct Template
    sys::Sec5System
    prog::Program
end

Template(m::Int, q::Int, L::Int, f::Int; window::Window=paper_window(m), s=nothing, call! = nothing) =
    Template(Sec5System(m, Labels(q, L), f; call!), Program(m, window; s))

batch_width(t::Template) = t.sys.lab.nlab * t.prog.R * t.prog.dext
template_axes(t::Template) = 2t.sys.d

# xs: batch_width(t) arrays of length 2^(A f) (Rational{BigInt}), transformed
# in place to their unnormalized Walsh transforms.
function template_transform!(t::Template, xs::Vector{Vector{Rational{BigInt}}})
    sys, prog = t.sys, t.prog
    d, f, A = sys.d, sys.f, 2sys.d
    N = npos(sys)
    nl, R, dx = sys.lab.nlab, prog.R, prog.dext
    length(xs) == nl * R * dx || throw(ArgumentError("batch width"))
    # the input sign (-1)^{x·y}
    sgn_in = [isodd(sum(count_ones(getcol(a, c, A, f) & (getcol(a, c, A, f) >> d) & ((1 << d) - 1)) for c in 0:f-1)) for a in 0:N-1]
    X = [[Matrix{Rational{BigInt}}(undef, N, dx) for _ in 1:R] for _ in 1:nl]
    for l in 1:nl, i in 1:R, k in 1:dx
        x = xs[((l-1)*R+(i-1))*dx+k]
        @views X[l][i][:, k] .= ifelse.(sgn_in, .-x, x)
    end
    Fx = run_program(sys, prog, X)
    sc = big(2)^(d * f)
    for l in 1:nl, i in 1:R, k in 1:dx
        x = xs[((l-1)*R+(i-1))*dx+k]
        y = @view Fx[l][i][:, k]
        for a in 0:N-1
            # output (s, t') at a, stored at the half-exchanged address
            hi = a >> (d * f); lo = a & ((1 << (d * f)) - 1)
            x[(lo << (d * f) | hi)+1] = (sgn_in[a+1] ? -y[a+1] : y[a+1]) * sc
        end
    end
    return xs
end
