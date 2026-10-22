# The phase-cell inverse of the Gaussian matrix N = C T D (the RaD project's
# reviewed construction, CrocSwap/integer-mult-bounds
# references/semantic-bulk/rad20: downstream-phase-cell-inverse.md, with the
# banded solve of review-reusable-banded-inverse.md).
#
# One axis: s < t, σ = t/s, θ = σ - 1, q_j = ⌊σj + 1/2⌋, β_j = σj - q_j = v_j/s,
# u = α², and N_{j,j+δ} = exp(-πu((σδ + β_j)² - β_{j+δ}²)).  On a phase cell
# (a maximal run of j with q_j - j constant) N is diagonally similar to the
# symmetric Toeplitz G_δ = exp(-πuσδ²): N_jl = a_j G_{l-j}/a_l with
# a_j = exp(-πF_j), F_j = u(1/4 - β_j²)/θ.  H keeps the entries of N at cyclic
# distance ≤ w = ⌈√(16p/u)⌉ + 2: within a cell exactly â_j Ĝ_δ/â_l from
# downward P-bit â and Ĝ, elsewhere a downward P-bit approximation; its
# diagonal is exactly one.  It is row diagonally dominant with gap ≥ 1/(8p).
#
# The interior of a cell (all but its first and last w indices) is inverted
# by Gohberg–Semencul, G⁻¹ = (L(x)L(x)ᵀ - L(z)L(z)ᵀ)/x_0 with x = G⁻¹e_0 and
# z = (0, x_{m-1}, …, x_1): four triangular Toeplitz products, each one packed
# integer product (charged, like the packed ring products, to SS-C on
# log n-bit words).  The boundary vertices carry the Schur complement
# S = H_BB - H_BI H_II⁻¹ H_IB, circular-banded of half-width 2w in boundary
# order; rounded to P bits it is solved by a no-pivot LU of its noncyclic band
# A and the Woodbury wrap correction with Z = A⁻¹B, K = I + V Z.  Setup is exact
# rational and every table is rounded once to the P grid; online, products
# are exact and every completed coordinate is rounded once.

# nearest integer to x / 2^k (ties up)
rnd_shr(x::BigInt, k::Int) = k == 0 ? x : (x + (big(1) << (k - 1))) >> k
# nearest integer to a rational times 2^k
rnd_scale(x::Rational{BigInt}, k::Int) = fld(2 * (numerator(x) << k) + denominator(x), 2 * denominator(x))

# --- packed products -------------------------------------------------------------------
#
# Nonnegative values below 2^(64 sl) packed into slots of sl limbs; the product
# of two packings is unpacked limb-aligned, so packing and unpacking are linear.

function pack_slots(vals::AbstractVector{BigInt}, sl::Int)
    mem = Memory{Limb}(undef, max(1, length(vals) * sl))
    fill!(mem, 0)
    for (i, v) in enumerate(vals)
        v == 0 && continue
        x = NBig(v)
        n = abs(x.signlen)
        n <= sl || throw(ArgumentError("value exceeds its slot"))
        copyto!(mem, (i - 1) * sl + 1, x.limbs, 1, n)
    end
    return nbig_from_limbs(1, mem, length(vals) * sl)
end

function unpack_slots(z::NBig, sl::Int, n::Int)
    len = abs(z.signlen)
    out = Vector{BigInt}(undef, n)
    for i in 1:n
        lo = (i - 1) * sl
        k = clamp(len - lo, 0, sl)
        if k == 0
            out[i] = big(0)
        else
            mem = Memory{Limb}(undef, k)
            copyto!(mem, 1, z.limbs, lo + 1, k)
            out[i] = BigInt(nbig_from_limbs(1, mem, k))
        end
    end
    return out
end

# The lower convolution c_i = Σ_{j ≤ i} k_{i-j} a_j, 0 ≤ i < length(a), of signed
# integer vectors: the kernel split into its nonnegative and negative parts
# and the input biased to be nonnegative, two packed products.
function lower_conv(a::Vector{BigInt}, k::Vector{BigInt})
    m = length(a)
    m == 0 && return BigInt[]
    kk = k[1:min(m, length(k))]
    bias = big(1) << (maximum(x -> ndigits(x, base=2), a) + 1)
    ab = [x + bias for x in a]
    kp = [max(x, big(0)) for x in kk]
    kn = [max(-x, big(0)) for x in kk]
    kmax = max(maximum(kp), maximum(kn), big(1))
    bits = ndigits(2bias, base=2) + ndigits(kmax, base=2) + ndigits(m, base=2) + 1
    sl = cld(bits, 64)
    A = pack_slots(ab, sl)
    cp = unpack_slots(A * pack_slots(kp, sl), sl, m)
    cn = unpack_slots(A * pack_slots(kn, sl), sl, m)
    out = Vector{BigInt}(undef, m)
    ksum = big(0)
    for i in 1:m
        i <= length(kk) && (ksum += kk[i])
        out[i] = cp[i] - cn[i] - bias * ksum
    end
    return out
end

# --- exact rational helpers (setup only) ------------------------------------------------

# Doolittle LU without pivoting of a matrix with half-bandwidth bw; returns
# (L, U) with unit-diagonal L.  Diagonal dominance makes every pivot nonzero.
function band_lu(A::Matrix{Rational{BigInt}}, bw::Int)
    n = size(A, 1)
    U = copy(A)
    Lm = zeros(Rational{BigInt}, n, n)
    for k in 1:n
        Lm[k, k] = 1
        U[k, k] == 0 && throw(ArgumentError("zero pivot"))
        for i in k+1:min(n, k + bw)
            U[i, k] == 0 && continue
            l = U[i, k] / U[k, k]
            Lm[i, k] = l
            for j in k:min(n, k + bw)
                U[i, j] -= l * U[k, j]
            end
        end
    end
    return Lm, U
end

function lu_solve(Lm::Matrix{Rational{BigInt}}, U::Matrix{Rational{BigInt}}, b::Vector{Rational{BigInt}})
    n = length(b)
    y = copy(b)
    for i in 1:n, j in 1:i-1
        y[i] -= Lm[i, j] * y[j]
    end
    x = copy(y)
    for i in n:-1:1
        for j in i+1:n
            x[i] -= U[i, j] * x[j]
        end
        x[i] /= U[i, i]
    end
    return x
end

# --- the axis tables ----------------------------------------------------------------------

struct PhaseCells
    s::Int; t::Int; p::Int; u::Int; w::Int
    P::Int                          # work precision
    cells::Vector{UnitRange{Int}}   # vertex ranges, 0-based
    interiors::Vector{UnitRange{Int}}
    bnd::Vector{Int}                # boundary vertices, increasing
    ahat::Vector{BigInt}            # 2^P â_j
    rahat::Vector{BigInt}           # 1/â_j on the P grid
    Ghat::Vector{BigInt}            # 2^P Ĝ_δ, δ = 0..w
    cross::Dict{Tuple{Int,Int},BigInt}   # (j, δ) => 2^P H_{j,j+δ} off the cells
    gs::Dict{Int,Tuple{Vector{BigInt},Vector{BigInt},BigInt}}   # m => (x̂, ẑ, 1/x_0)
    hBI::Vector{Vector{Tuple{Int,BigInt}}}   # boundary j: (interior l, H_jl)
    hIB::Vector{Vector{Tuple{Int,BigInt}}}   # interior j: (boundary l, H_jl)
    # the boundary solve: band factors of A, rounded reciprocal pivots, the
    # wrap rows V of S - A and the Woodbury tables Z = A⁻¹B, K⁻¹
    bw::Int
    Lrows::Vector{Vector{BigInt}}   # L[i, i-bw:i-1] (clipped)
    Urows::Vector{Vector{BigInt}}   # U[i, i+1:i+bw] (clipped)
    rpiv::Vector{BigInt}
    wrows::Vector{Int}
    V::Vector{Vector{Tuple{Int,BigInt}}}
    Z::Matrix{BigInt}
    Kinv::Matrix{BigInt}
end

# cyclic offset of l from j in (-s/2, s/2]
cyc(j::Int, l::Int, s::Int) = (δ = mod(l - j, s); δ > s ÷ 2 ? δ - s : δ)

# The work precision: the displayed error chain of the phase-cell inverse
# with its uniform weight bound 2^(8p) replaced by this axis's R ≥ max 1/â_j:
# local interiors LA = 512pRη, boundary solve SB = 2^60 p^20 η, the recovery
# 1024p²LA + 512p²SB + 2048p⁴η, and the perturbation 32p²‖H - N‖ with
# ‖H - N‖ < 128pR²η + 2^(-46p), all below 2^(-p-10).
function phase_precision(p::Int, Rbits::Int)
    R = big(2)^Rbits
    c = 1024 * big(p)^2 * 512 * p * R + 512 * big(p)^2 * big(2)^60 * big(p)^20 +
        2048 * big(p)^4 + 32 * big(p)^2 * 128 * p * R^2
    tail = 32 * big(p)^2 // big(2)^(46p)
    target = 1 // big(2)^(p + 10) - tail
    P = max(p + 12 + ndigits(c, base=2), Rbits + 4)
    c // big(2)^P < target || throw(ArgumentError("precision search failed"))
    while c // big(2)^(P - 1) < target && P - 1 >= Rbits + 4
        P -= 1
    end
    return P
end

# the band width w = ⌈√(16p/u)⌉ + 2
function phase_width(p::Int, u::Int)
    r = isqrt(16p ÷ u)
    r * r * u < 16p && (r += 1)
    return r + 2
end

# log2 R: π log2 e < 4533/1000 and F_j ≤ u/(4θ) = us/(4(t - s)), so
# 1/a_j < 2^(Rbits - 1), and â_j ≥ a_j/2 once 2^P ≥ 8R
phase_rbits(s::Int, t::Int, u::Int) = cld(4533 * big(u) * s, 4000 * big(t - s)) + 1

function PhaseCells(s::Int, t::Int, p::Int, u::Int)
    p > 100 || throw(ArgumentError("need p > 100"))
    t ÷ 2 < s < t || throw(ArgumentError("need t/2 < s < t"))
    u >= Base.top_set_bit(8p - 1) || throw(ArgumentError("need u ≥ ⌈log2(8p)⌉"))
    4p * (t - s) > s || throw(ArgumentError("need θ > 1/(4p)"))
    w = phase_width(p, u)
    s > 2w + 1 || throw(ArgumentError("need s > 2w + 1"))
    Rbits = Int(phase_rbits(s, t, u))
    P = phase_precision(p, Rbits)
    q = [fld(2t * j + s, 2s) for j in 0:s-1]        # nearest, ties up
    v = [t * j - s * q[j+1] for j in 0:s-1]
    # phase cells and their boundary groups
    cells = UnitRange{Int}[]
    c0 = 0
    for j in 1:s
        if j == s || q[j+1] - j != q[j] - (j - 1)
            push!(cells, c0:j-1); c0 = j
        end
    end
    maximum(length, cells) <= 5p || throw(ArgumentError("cell longer than 5p"))
    cellof = zeros(Int, s)
    for (ci, c) in enumerate(cells), j in c
        cellof[j+1] = ci
    end
    interiors = [length(c) > 2w ? (first(c)+w:last(c)-w) : (first(c):first(c)-1) for c in cells]
    isint = falses(s)
    for r in interiors, j in r
        isint[j+1] = true
    end
    bnd = [j for j in 0:s-1 if !isint[j+1]]
    bpos = zeros(Int, s)
    for (i, j) in enumerate(bnd)
        bpos[j+1] = i
    end
    # the downward tables: â_j, Ĝ_δ and the cross-cell entries
    down(y::BigFloat) = max(big(0), trunc(BigInt, y * big(2)^P) - 2)
    ahat = Vector{BigInt}(undef, s)
    Ghat = Vector{BigInt}(undef, w + 1)
    cross = Dict{Tuple{Int,Int},BigInt}()
    samecell(j, δ) = 0 <= j + δ < s && cellof[j+1] == cellof[j+δ+1]
    setprecision(BigFloat, P + 128) do
        π_ = BigFloat(pi)
        for j in 0:s-1
            F = big(u) * (big(s)^2 - 4 * big(v[j+1])^2) // (4 * big(s) * (t - s))
            ahat[j+1] = down(exp(-π_ * BigFloat(F)))
        end
        Ghat[1] = big(1) << P
        for δ in 1:w
            Ghat[δ+1] = down(exp(-π_ * BigFloat(big(u) * t * δ^2 // s)))
        end
        for j in 0:s-1, δ in -w:w
            (δ == 0 || samecell(j, δ)) && continue
            l = mod(j + δ, s)
            X = big(u) * ((big(t) * δ + v[j+1])^2 - big(v[l+1])^2) // big(s)^2
            cross[(j, δ)] = down(exp(-π_ * BigFloat(X)))
        end
    end
    all(>(0), ahat) || throw(ArgumentError("â underflow"))
    rahat = [rnd_scale(1 // a, 2P) for a in ahat]
    # exact H entries in units (Rational), zero beyond distance w
    function hx(j::Int, l::Int)
        j == l && return big(1) // 1
        δ = cyc(j, l, s)
        abs(δ) > w && return big(0) // 1
        samecell(j, δ) && return ahat[j+1] * Ghat[abs(δ)+1] // (ahat[l+1] << P)
        return cross[(j, δ)] // (big(1) << P)
    end
    # Gohberg–Semencul tables and exact interior inverses, per interior length
    Ginv = Dict{Int,Matrix{Rational{BigInt}}}()
    gs = Dict{Int,Tuple{Vector{BigInt},Vector{BigInt},BigInt}}()
    for r in interiors
        m = length(r)
        (m == 0 || haskey(Ginv, m)) && continue
        G = [abs(i - k) <= w ? Ghat[abs(i-k)+1] // (big(1) << P) : big(0) // 1 for i in 1:m, k in 1:m]
        Gi = inv(G)
        Ginv[m] = Gi
        x = [rnd_scale(Gi[i, 1], P) for i in 1:m]
        z = [i == 1 ? big(0) : x[m-i+2] for i in 1:m]
        gs[m] = (x, z, rnd_scale(1 / Gi[1, 1], P))
    end
    # couplings, rounded
    hBI = [Tuple{Int,BigInt}[] for _ in 1:s]
    hIB = [Tuple{Int,BigInt}[] for _ in 1:s]
    for j in 0:s-1, δ in -w:w
        δ == 0 && continue
        samecell(j, δ) || continue
        l = j + δ
        if !isint[j+1] && isint[l+1]
            push!(hBI[j+1], (l, rnd_scale(hx(j, l), P)))
        elseif isint[j+1] && !isint[l+1]
            push!(hIB[j+1], (l, rnd_scale(hx(j, l), P)))
        end
    end
    # the exact Schur complement on the boundary vertices
    nB = length(bnd)
    S = [hx(bnd[i], bnd[k]) for i in 1:nB, k in 1:nB]
    for (ci, r) in enumerate(interiors)
        m = length(r)
        m == 0 && continue
        Bc = [j for j in cells[ci] if !isint[j+1]]
        Gi = Ginv[m]
        # H_I⁻¹ = D G⁻¹ D⁻¹ on the interior
        Hi = [ahat[first(r)+i+1] * Gi[i+1, k+1] / ahat[first(r)+k+1] for i in 0:m-1, k in 0:m-1]
        HBI = [hx(b, l) for b in Bc, l in r]
        HIB = [hx(l, b) for l in r, b in Bc]
        corr = HBI * Hi * HIB
        for (a, ba) in enumerate(Bc), (c, bc) in enumerate(Bc)
            S[bpos[ba+1], bpos[bc+1]] -= corr[a, c]
        end
    end
    St = [rnd_scale(S[i, k], P) for i in 1:nB, k in 1:nB]
    # the noncyclic band A and the wrap V = S̃ - A
    bw = 2w
    A = [abs(i - k) <= bw ? St[i, k] // (big(1) << P) : big(0) // 1 for i in 1:nB, k in 1:nB]
    wrows = [i for i in 1:nB if any(k -> abs(i - k) > bw && St[i, k] != 0, 1:nB)]
    V = [[(k, St[i, k]) for k in 1:nB if abs(i - k) > bw && St[i, k] != 0] for i in wrows]
    Lm, U = band_lu(A, bw)
    Lrows = [[rnd_scale(Lm[i, k], P) for k in max(1, i - bw):i-1] for i in 1:nB]
    Urows = [[rnd_scale(U[i, k], P) for k in i+1:min(nB, i + bw)] for i in 1:nB]
    rpiv = [rnd_scale(1 / U[i, i], P) for i in 1:nB]
    nw = length(wrows)
    Zx = Matrix{Rational{BigInt}}(undef, nB, nw)
    for (c, i) in enumerate(wrows)
        e = [k == i ? big(1) // 1 : big(0) // 1 for k in 1:nB]
        Zx[:, c] = lu_solve(Lm, U, e)
    end
    K = [a == c ? big(1) // 1 : big(0) // 1 for a in 1:nw, c in 1:nw]
    for (a, row) in enumerate(V), (k, val) in row, c in 1:nw
        K[a, c] += val // (big(1) << P) * Zx[k, c]
    end
    Ki = nw == 0 ? K : inv(K)
    Z = [rnd_scale(Zx[i, c], P) for i in 1:nB, c in 1:nw]
    Kinv = [rnd_scale(Ki[a, c], P) for a in 1:nw, c in 1:nw]
    PhaseCells(s, t, p, u, w, P, cells, interiors, bnd, ahat, rahat, Ghat, cross, gs, hBI, hIB,
               bw, Lrows, Urows, rpiv, wrows, V, Z, Kinv)
end

# --- the online inverse ---------------------------------------------------------------------

# H_I⁻¹ c on one interior (values on the P grid): scale by 1/â, the four
# Gohberg–Semencul products, scale by 1/x_0 and by â, each rounded once.
function interior_solve(pc::PhaseCells, r::UnitRange{Int}, c::Vector{BigInt})
    P = pc.P
    m = length(r)
    x, z, rx0 = pc.gs[m]
    cs = [rnd_shr(pc.rahat[first(r)+i+1] * c[i+1], P) for i in 0:m-1]
    rev = reverse(cs)
    tri(k) = (y1 = reverse(rnd_shr.(lower_conv(rev, k), P)); rnd_shr.(lower_conv(y1, k), P))
    dx, dz = tri(x), tri(z)
    return [rnd_shr(pc.ahat[first(r)+i+1] * rnd_shr((dx[i+1] - dz[i+1]) * rx0, P), P) for i in 0:m-1]
end

# S̃⁻¹ r on the boundary: the band solve of A, then the Woodbury correction.
function band_solve(pc::PhaseCells, r::Vector{BigInt})
    P, nB, bw = pc.P, length(r), pc.bw
    y = Vector{BigInt}(undef, nB)
    for i in 1:nB
        acc = r[i] << P
        k0 = max(1, i - bw)
        for (o, l) in enumerate(pc.Lrows[i])
            acc -= l * y[k0+o-1]
        end
        y[i] = rnd_shr(acc, P)
    end
    x = Vector{BigInt}(undef, nB)
    for i in nB:-1:1
        acc = y[i] << P
        for (o, uu) in enumerate(pc.Urows[i])
            acc -= uu * x[i+o]
        end
        x[i] = rnd_shr(acc * pc.rpiv[i], 2P)
    end
    nw = length(pc.wrows)
    nw == 0 && return x
    vy = [rnd_shr(sum((val * x[k] for (k, val) in row); init=big(0)), P) for row in pc.V]
    kv = [rnd_shr(sum(pc.Kinv[a, c] * vy[c] for c in 1:nw), P) for a in 1:nw]
    return [rnd_shr((x[i] << P) - sum(pc.Z[i, c] * kv[c] for c in 1:nw), P) for i in 1:nB]
end

# x ≈ H⁻¹ b for real b on the P grid (numerators at scale 2^P):
# y_I = H_II⁻¹ b_I, r_B = b_B - H_BI y_I, x_B = S⁻¹ r_B, x_I = H_II⁻¹(b_I - H_IB x_B).
function phase_solve(pc::PhaseCells, b::Vector{BigInt})
    P = pc.P
    y = zeros(BigInt, pc.s)
    for r in pc.interiors
        isempty(r) && continue
        y[r .+ 1] = interior_solve(pc, r, b[r .+ 1])
    end
    rB = [b[j+1] - rnd_shr(sum((h * y[l+1] for (l, h) in pc.hBI[j+1]); init=big(0)), P) for j in pc.bnd]
    xB = band_solve(pc, rB)
    x = zeros(BigInt, pc.s)
    for (i, j) in enumerate(pc.bnd)
        x[j+1] = xB[i]
    end
    for r in pc.interiors
        isempty(r) && continue
        c = [b[j+1] - rnd_shr(sum((h * x[l+1] for (l, h) in pc.hIB[j+1]); init=big(0)), P) for j in r]
        x[r .+ 1] = interior_solve(pc, r, c)
    end
    return x
end
