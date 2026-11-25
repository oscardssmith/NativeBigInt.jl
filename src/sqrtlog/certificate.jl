# The exponent certificate and the size cutoff.
#
# Calls per row of one template batch (walsh.jl, predictor.jl), at ℓ = 2 and
# the paper's window: the program applies P four times (b pencil stages each)
# and converts 4s rows per label (2d calls each).  In one pencil stage a
# charged rectangle costs 2D calls per row for each of the m queries, and a
# free one 2h calls per source row and 2(D - h) per destination row, h ≤ D - 1.
# Per label there are N_ch q^-L charged rectangles (N_ch = Σ_{j≤t} C(L,j) q^j,
# π_j ≠ 0) and Σ_{u odd} C(L,u) (log2 q)^u free incidences on either side, so
#   σ/W ≤ 4b [2Dm N_ch q^-L + 4(D - 1) Σ_{u odd} C(L,u) (log2 q)^u] + 8 (s/R) d,
# with D ≤ 1 + L(q - 1) (Γ = (L+1)J + Σ_i [v_i = w_i] over F_2), s/R ≤ 1/(2m³)
# by Hoeffding at B = ⌈√(2mr)⌉, and A = 2(m + D - 1) ≥ 2m.  The recursion
# T(a) ≤ C + (σ/W) T(a/A) then gives T(a) = O(a^θ) for every θ with
# σ/W < (2m)^θ, and a selected-bit layer of s bits costs O(s^θ) word
# operations per entry.
#
# On the log-RAM the transform has O(log k) global layers, each O(N) for the
# permutations and phases and O(N D^θ) for its Walsh round on D ≈ k/(100 log k)
# bits (one per block); N k = Θ(n), so the multiplication takes
# O(n (log n)^(θ-1) (log log n)^(1-θ)) word operations, i.e. O(n/(log n)^κ)
# for κ < 1 - θ.

# The template: (q, L) minimize the bound at this m (θ is 0.907, 0.805,
# 0.725, 0.667 at m = 2^256, 2^512, 2^1024, 2^2048 + 1; it tends to 1/2 only
# as m → ∞).
const SQRTLOG_M = big(2)^1024 + 1          # queries (odd)
const SQRTLOG_QEXP = 92                    # q = 2^92
const SQRTLOG_L = 19                       # label length
const SQRTLOG_THETA = 7252 // 10^4         # certified: σ/W < (2m)^θ
const SQRTLOG_KAPPA = 2747 // 10^4         # < 1 - θ

# Upper bound on σ/W.  `Dw` (window width v - u) and `sR` (s/R) default to
# the paper's window and the Hoeffding bound 1/(2m³).
function call_bound(m::Integer, qexp::Int, L::Int; Dw=nothing, sR=nothing, prec::Int=4096)
    m = big(m)
    setprecision(BigFloat, prec) do
        q = big(2)^qexp
        t = L ÷ 2
        π = p_binomial_coeffs(L, t)
        Nch = sum(binomial(big(L), j) * q^j for j in 0:t if !iszero(π[j+1]); init=big(0))
        free = sum(binomial(big(L), u) * big(qexp)^u for u in 1:2:L; init=big(0))
        Dmax = 1 + L * (q - 1)
        if Dw === nothing
            r = lg2ceil(2m)                   # 2^r ≥ 2m
            B = isqrt(2m * r); B * B < 2m * r && (B += 1)
            Dw = cld(m + 2B, 2) - fld(m - 2B, 2)
        end
        sR === nothing && (sR = 1 / (2 * BigFloat(m)^3))
        b = nextpow(big(2), max(Dw, 2))
        stage = 2 * Dmax * m * BigFloat(Nch) / BigFloat(q)^L + 4 * (Dmax - 1) * BigFloat(free)
        d = m + Dmax - 1
        return 4 * BigFloat(b) * stage + 8 * BigFloat(sR) * d
    end
end

# Hoeffding at the paper's window: 2 exp(-2B²/m) ≤ 1/(2m³), i.e.
# 2B²/m ≥ log(4m³).
function window_tail_ok(m::BigInt; prec::Int=4096)
    setprecision(BigFloat, prec) do
        r = lg2ceil(2m)
        B = isqrt(2m * r); B * B < 2m * r && (B += 1)
        2 * BigFloat(B)^2 / BigFloat(m) >= log(4 * BigFloat(m)^3) + 1
    end
end

# σ/W < (2m)^θ, compared in log2 with a margin.
function certify_theta(m::BigInt, qexp::Int, L::Int, θ::Rational; prec::Int=4096)
    window_tail_ok(m; prec) || return false
    setprecision(BigFloat, prec) do
        log2(call_bound(m, qexp, L; prec)) + big(2)^-20 < θ * log2(2 * BigFloat(m))
    end
end

# --- the size cutoff -------------------------------------------------------------
#
# At b = ⌈log2 n⌉ (so k ≥ b - ⌈log2 b⌉ + 2 for every n ≤ 2^b), the paper's
# layout l = 20⌈log2 k⌉, blocks of four to seven axes, gives
# ⌊⌊k/l⌋/4⌋ blocks and as many bits per Walsh round; the template engages
# once that is at least 2A, A = 2(m + D - 1) ≤ 2(m + L(q-1)).  With the
# certified template that needs log2 b ≈ 1042, i.e. n ≥ 2^(2^1042): no
# representable input reaches it.  (The prime intervals [x(1 - k^-2), x] hold ⌊k/l⌋ primes there
# by Baker–Harman–Pintz, which the paper invokes for all sufficiently large
# x; this check does not make that explicit.)
function walsh_round_bits(k::Integer)
    l = 20 * lg2ceil(k)
    return (k ÷ l) ÷ 4
end

function size_hypotheses_ok(b::Integer)
    b >= 2 || return false
    k = big(b) - lg2ceil(big(b)) + 2
    k >= 2 || return false
    A = 2 * (SQRTLOG_M + SQRTLOG_L * (big(2)^SQRTLOG_QEXP - 1))
    return walsh_round_bits(k) >= 2A
end

# Smallest b passing size_hypotheses_ok, by bisection on the monotone test.
function cutoff_b()
    lo = big(2); hi = big(2)
    while !size_hypotheses_ok(hi)
        hi *= 2
    end
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        size_hypotheses_ok(mid) ? (hi = mid) : (lo = mid)
    end
    return hi
end
