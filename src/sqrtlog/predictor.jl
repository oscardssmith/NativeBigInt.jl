# Prediction and exact spectral repair (Fourier paper, Section 4), at ℓ = 2.
#
# Commuting involutions Q_1 .. Q_m, diagonalized by one change of coordinates
# S (multiplier (-1)^{k_j(ν)} at frequency ν); the program computes
# F = ∏ Q_j on a batch of R rows per label using pencil stages
# A_0 ⊗ I + Σ_j B_j ⊗ Q_j and one spectral table on 2s rows.
#
#   * Shifts β ∈ {0,1}^m, each with a block of rows.  With
#     x_j = (1 - (-1)^{β_j} Q_j)/2 the count y = Σ x_j equals
#     c = Σ_j ((k_j + β_j) mod 2) at each frequency, and on the window
#     u ≤ c ≤ v the predictor
#       P_β = (-1)^{u-|β|} Σ_{h=0}^{D} (-2)^h C(y - u, h),   D = v - u,
#     equals the multiplier (-1)^{Σ k_j} of F (Lemma 4.2: the truncated
#     (1 + T)^{c-u} at T = ζ - 1 = -2).  Lemma 4.2 expands C(y - u, h) in
#     the indicator monomials; here each term stays the product of its h
#     affine factors (y - u - i)/(h!), the same polynomial with D + 1 terms.
#   * Lemma 4.3: with b the least power of two ≥ max(2, D) and ξ a primitive
#     b-th root of unity, the terms padded to b affine factors λ_{i,r} give
#     L = Σ_i Z^{⊗(i-1)} ⊗ S_i ⊗ I, S_i e_r = λ_{i,r} e_{r+1 mod b},
#     Z e_r = ξ^r e_r, with L^b = P_β I.  So b pencil stages apply P_β to the
#     b^(D+1) rows of the shift's block, each an independent input.
#   * Lemma 4.4: g(y) = y - y(y² - 1)/2 has g(z) = z, g'(z) = 0 at z = ±1,
#     and g(y) - z = (y - z)² D_z(y) with D_z(y) = -(y + 2z)/2.  With an
#     s × R Vandermonde check matrix H on the nodes η^i, the 2s rows HPX, HX
#     go to spectral coordinates, where the exceptional rows J(ν) (shifts
#     with c outside the window) are known; e_J = (P - z)X̂ on J is recovered
#     from H(P̂X̂) - zHX̂, a is chosen with (H^T a)_i = D_z(p_i) e_i on J, and
#     the output g(P)X - PZ + FZ (Ẑ = H^T a) is F X on every row.
#
# The paper's window is µ ± B with µ = m/2, B = ⌈√(2mr)⌉, 2^r ≥ 2m (Hoeffding
# leaves at most R/(2m³) exceptional rows per frequency); tests use smaller
# windows with s set to the largest exceptional count.

struct Window
    u::Int
    v::Int
end

function paper_window(m::Int)
    r = lg2ceil(2m)
    B = isqrt(2m * r)
    B * B < 2m * r && (B += 1)
    return Window(fld(m - 2B, 2), cld(m + 2B, 2))
end

gbinom(n::Integer, h::Int) = prod((big(n) - i for i in 0:h-1); init=big(1)) // factorial(big(h))

# P_β evaluated at count c
predictor_value(w::Window, βw::Int, c::Int) =
    (-1)^mod(w.u - βw, 2) * sum((-2)^big(h) * gbinom(c - w.u, h) for h in 0:(w.v - w.u))

struct Affine
    α::Rational{BigInt}
    γ::Vector{Rational{BigInt}}     # coefficient on Q_j
end

struct PencilEntry
    src::Int
    ξexp::Int
    f::Affine
end

struct Program
    m::Int
    win::Window
    D::Int
    b::Int
    H::Int                          # terms (D + 1)
    nblk::Int                       # rows per shift, b^H
    R::Int                          # rows per label
    dext::Int                       # extension degree (η^dext = -1)
    s::Int                          # check rows
    ξexp::Int                       # ξ = η^ξexp
    stage::Vector{Vector{PencilEntry}}   # entries of L, per output row
    nodes::Vector{Cyc}
end

# The affine factor λ_{i,r} of term h = i - 1 for shift bits β.
function term_factor(m::Int, w::Window, β::Int, h::Int, r::Int)
    βw = count_ones(β)
    ch = (-1)^mod(w.u - βw, 2) * (-2)^big(h) // factorial(big(h))
    scale = r == 0 ? ch : big(1) // 1
    if r < h
        # (y - u - r) = (m/2 - u - r) - (1/2) Σ_j (-1)^{β_j} Q_j
        γ = [-(scale // 2) * (((β >> (j - 1)) & 1) == 1 ? -1 : 1) for j in 1:m]
        return Affine(scale * (big(m) // 2 - w.u - r), γ)
    end
    return Affine(scale, zeros(Rational{BigInt}, m))
end

function Program(m::Int, w::Window; s::Union{Nothing,Int}=nothing)
    D = w.v - w.u
    D >= 0 || throw(ArgumentError("empty window"))
    b = max(2, nextpow(2, max(D, 1)))
    H = D + 1
    nblk = b^H
    R = (1 << m) * nblk
    # exceptional rows per frequency: worst case over k of the shifts with
    # c outside [u, v], times the block size
    if s === nothing
        worst = 0
        for kk in 0:(1 << m)-1
            cnt = count(β -> !(w.u <= count_ones(kk ⊻ β) <= w.v), 0:(1 << m)-1)
            worst = max(worst, cnt)
        end
        s = worst * nblk
    end
    # extension: ξ needs b | 2 dext; nodes need 2 dext ≥ R when s > 0
    dext = max(1, b ÷ 2)
    s > 0 && (dext = max(dext, nextpow(2, cld(R, 2))))
    ξexp = (2dext) ÷ b
    stage = Vector{Vector{PencilEntry}}(undef, R)
    for β in 0:(1 << m)-1, idx in 0:nblk-1
        rr = digits(idx; base=b, pad=H)            # r'_1 .. r'_H
        ents = PencilEntry[]
        for i in 1:H
            e = ξexp * sum(rr[1:i-1]; init=0)
            src = copy(rr); src[i] = mod(rr[i] - 1, b)
            sidx = foldr((x, acc) -> acc * b + x, src; init=0)
            push!(ents, PencilEntry(β * nblk + sidx + 1, e, term_factor(m, w, β, i - 1, src[i])))
        end
        stage[β*nblk+idx+1] = ents
    end
    nodes = [cyc_eta(dext, i) for i in 0:R-1]
    return Program(m, w, D, b, H, nblk, R, dext, s, ξexp, stage, nodes)
end

# --- systems -------------------------------------------------------------------
#
# A system provides positions per row, the exponents k_j(ν), the spectral
# conversion and its inverse on a K'-row, and the pencil stage
#   Out = A_0 Y + Σ_j B_j Q_j Y
# on all labels' rows at once (rows[label][i]).

abstract type QSystem end

# Direct pencil: B_j Q_j Y computed as Q_j applied to B_j Y.
function pencil_direct!(sys::QSystem, out, Y, prog::Program)
    for lab in eachindex(Y)
        Yl = Y[lab]
        for i in 1:prog.R
            o = zero(Yl[1])
            for en in prog.stage[i]
                axpy_cyc!(o, en.f.α * cyc_eta(prog.dext, en.ξexp), Yl[en.src])
            end
            out[lab][i] = o
        end
        for j in 1:prog.m
            for i in 1:prog.R
                z = zero(Yl[1]); used = false
                for en in prog.stage[i]
                    g = en.f.γ[j]
                    iszero(g) && continue
                    axpy_cyc!(z, g * cyc_eta(prog.dext, en.ξexp), Yl[en.src]); used = true
                end
                used && (out[lab][i] .+= apply_q(sys, z, j, lab))
            end
        end
    end
    return out
end

function apply_P(sys::QSystem, prog::Program, X)
    Y = X
    for _ in 1:prog.b
        out = [similar(Yl) for Yl in Y]
        pencil!(sys, out, Y, prog)
        Y = out
    end
    return Y
end

function run_program(sys::QSystem, prog::Program, X)
    X1 = apply_P(sys, prog, X)
    prog.s == 0 && return X1
    X2 = apply_P(sys, prog, X1)
    X3 = apply_P(sys, prog, X2)
    s, R, dx = prog.s, prog.R, prog.dext
    nl = length(X)
    hrow(Xl, a) = (o = zero(Xl[1]); for i in 1:R; axpy_cyc!(o, cyc_eta(dx, a * (i - 1)), Xl[i]); end; o)
    C1 = [[spectral!(sys, hrow(X1[l], a)) for a in 0:s-1] for l in 1:nl]
    C0 = [[spectral!(sys, hrow(X[l], a)) for a in 0:s-1] for l in 1:nl]
    A = [[zero(X[1][1]) for _ in 1:s] for _ in 1:nl]
    FA = [[zero(X[1][1]) for _ in 1:s] for _ in 1:nl]
    cache = Dict{Vector{Int},Tuple{Matrix{Cyc},Matrix{Cyc}}}()
    npos = size(X[1][1], 1)
    w = prog.win
    for ν in 1:npos
        k = kbits(sys, ν)
        z = isodd(count_ones(k)) ? -1 : 1
        exc = [β for β in 0:(1 << prog.m)-1 if !(w.u <= count_ones(k ⊻ β) <= w.v)]
        isempty(exc) && continue
        Jrows = reduce(vcat, [collect(β*prog.nblk+1:(β+1)*prog.nblk) for β in exc])
        nj = length(Jrows)
        nj <= s || error("more exceptional rows than check rows")
        Vi, VTi = get!(cache, exc) do
            V = [cyc_eta(dx, a * (Jrows[c] - 1)) for a in 0:nj-1, c in 1:nj]
            (cyc_inv(V), cyc_inv(permutedims(V)))
        end
        pvals = Dict(β => predictor_value(w, count_ones(β), count_ones(k ⊻ β)) for β in exc)
        for l in 1:nl
            # w_a = Ĉ1 - z Ĉ0 at ν, a < nj
            wv = [C1[l][a][ν:ν, :] .- z .* C0[l][a][ν:ν, :] for a in 1:nj]
            e = [zero(wv[1]) for _ in 1:nj]
            for i in 1:nj, a in 1:nj
                axpy_cyc!(e[i], Vi[i, a], wv[a])
            end
            tgt = [(-(pvals[(Jrows[i]-1)÷prog.nblk] + 2z) // 2) .* e[i] for i in 1:nj]
            for a in 1:nj
                acc = zero(wv[1])
                for i in 1:nj
                    axpy_cyc!(acc, VTi[a, i], tgt[i])
                end
                A[l][a][ν, :] .= vec(acc)
                FA[l][a][ν, :] .= z .* vec(acc)
            end
        end
    end
    Zr = [[inverse_spectral!(sys, A[l][a]) for a in 1:s] for l in 1:nl]
    FZr = [[inverse_spectral!(sys, FA[l][a]) for a in 1:s] for l in 1:nl]
    lift(rows) = [(o = zero(rows[1]); for a in 1:s; axpy_cyc!(o, cyc_eta(dx, (a - 1) * (i - 1)), rows[a]); end; o) for i in 1:R]
    Z = [lift(Zr[l]) for l in 1:nl]
    FZ = [lift(FZr[l]) for l in 1:nl]
    PZ = apply_P(sys, prog, Z)
    return [[(3 .* X1[l][i] .- X3[l][i]) .// 2 .- PZ[l][i] .+ FZ[l][i] for i in 1:R] for l in 1:nl]
end

# --- the abstract system (tests): Q_j diagonal, S = I ----------------------------

struct DiagSystem <: QSystem
    m::Int
    k::Vector{Int}          # k[ν] bit mask of exponents
end
kbits(sys::DiagSystem, ν::Int) = sys.k[ν]
function apply_q(sys::DiagSystem, x::KRow, j::Int, lab::Int)
    y = copy(x)
    for ν in axes(x, 1)
        (sys.k[ν] >> (j - 1)) & 1 == 1 && (y[ν, :] .= .-y[ν, :])
    end
    return y
end
spectral!(::DiagSystem, x::KRow) = x
inverse_spectral!(::DiagSystem, x::KRow) = x
pencil!(sys::DiagSystem, out, Y, prog::Program) = pencil_direct!(sys, out, Y, prog)
