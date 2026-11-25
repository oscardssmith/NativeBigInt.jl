# Routing labels and rectangles (Fourier paper, Section 5.2), at ℓ = 2.
#
# Labels are V = [q]^L.  Over F_2, Γ(v, w) = 1 - Δ(v, w) (Δ the Hamming
# distance) has rank D = O(q); the quotient of F_2^V by its radical carries a
# nondegenerate symmetric pairing with vectors d_v, ⟨d_v, d_w⟩ = Γ(v, w),
# ⟨d_v, d_v⟩ = 1.  Coordinates on it are taken in a basis d_b, b ∈ B0, of
# labels whose rows span Γ; G = Γ[B0, B0] is the Gram matrix.
#
# The identity on V is a weighted sum of rectangles I × J:
#   * charged: p(k) = ∏_{h=1}^t (1 - k/(2h)), t = ⌊L/2⌋, expanded as
#     Σ_j π_j C(L - k, j) with π_j ∈ Z[1/2]; at k = Δ(v, w) the j-th binomial
#     counts j-subsets of equal positions, so each (subset S, letters on S)
#     gives a rectangle {v : v_S = σ} × {w : w_S = σ} of weight π_j;
#   * free: δ - p(Δ) vanishes unless Δ is odd; at each set U of unequal
#     positions (|U| odd) and common letters elsewhere, every unequal position
#     splits ordered letter pairs by their first differing bit (prefix and
#     orientation), and the products are rectangles of weight -p(|U|) on
#     which Γ = 0.
# Vectors in F_2^n (n ≤ 64) are UInt64 bit masks here.

# --- F_2 linear algebra on bit masks -------------------------------------------

@inline f2dot(a::UInt64, b::UInt64) = isodd(count_ones(a & b))

# Row-reduce a list of vectors; returns (basis, pivot bits).
function f2basis(vs::Vector{UInt64})
    basis = UInt64[]; piv = Int[]
    for v in vs
        for (b, p) in zip(basis, piv)
            (v >> p) & 1 == 1 && (v ⊻= b)
        end
        v == 0 && continue
        p = trailing_zeros(v)
        for i in eachindex(basis)
            (basis[i] >> p) & 1 == 1 && (basis[i] ⊻= v)
        end
        push!(basis, v); push!(piv, p)
    end
    return basis, piv
end
f2rank(vs::Vector{UInt64}) = length(f2basis(vs)[1])

# Matrix as columns: y = M x.
function f2apply(cols::Vector{UInt64}, x::UInt64)
    y = UInt64(0)
    for (i, c) in enumerate(cols)
        (x >> (i - 1)) & 1 == 1 && (y ⊻= c)
    end
    return y
end

# Inverse of an invertible n×n matrix given by columns.
function f2inv(cols::Vector{UInt64})
    n = length(cols)
    # solve M X = I column by column via elimination on [M | I] rows
    rows = [UInt64(0) for _ in 1:n]; aug = [UInt64(0) for _ in 1:n]
    for i in 1:n, j in 1:n
        (cols[j] >> (i - 1)) & 1 == 1 && (rows[i] |= UInt64(1) << (j - 1))
    end
    for i in 1:n
        aug[i] = UInt64(1) << (i - 1)
    end
    for c in 1:n
        p = findfirst(i -> (rows[i] >> (c - 1)) & 1 == 1, c:n)
        p === nothing && error("singular F_2 matrix")
        p += c - 1
        rows[c], rows[p] = rows[p], rows[c]; aug[c], aug[p] = aug[p], aug[c]
        for i in 1:n
            if i != c && (rows[i] >> (c - 1)) & 1 == 1
                rows[i] ⊻= rows[c]; aug[i] ⊻= aug[c]
            end
        end
    end
    # rows now identity; aug rows are the rows of M^-1
    inv = [UInt64(0) for _ in 1:n]
    for i in 1:n, j in 1:n
        (aug[i] >> (j - 1)) & 1 == 1 && (inv[j] |= UInt64(1) << (i - 1))
    end
    return inv
end

# Null space of the functionals x ↦ f·x (f in fs) inside F_2^n.
function f2kernel(fs::Vector{UInt64}, n::Int)
    basis, piv = f2basis(fs)
    free = [i for i in 0:n-1 if i ∉ piv]
    ker = UInt64[]
    for fi in free
        v = UInt64(1) << fi
        for (b, p) in zip(basis, piv)
            (b >> fi) & 1 == 1 && (v |= UInt64(1) << p)
        end
        push!(ker, v)
    end
    return ker
end

# Extend independent vectors `vs` (inside the span of `space`) to a basis of
# span(space): returns the added vectors.
function f2complete(vs::Vector{UInt64}, space::Vector{UInt64})
    have = copy(vs)
    added = UInt64[]
    for s in space
        if f2rank([have; s]) > length(have)
            push!(have, s); push!(added, s)
        end
    end
    return added
end

# --- labels ---------------------------------------------------------------------

struct Labels
    q::Int
    L::Int
    nlab::Int
    D::Int                      # rank of Γ
    G::Vector{UInt64}           # Gram matrix (columns), D × D
    Ginv::Vector{UInt64}
    dv::Vector{UInt64}          # coordinates of d_v
    E::Vector{Vector{UInt64}}   # basis of d_v^⊥
    Es::Vector{Vector{UInt64}}  # its dual basis in d_v^⊥
end

label_letters(v::Int, q::Int, L::Int) = [(v ÷ q^i) % q for i in 0:L-1]
hamming(v::Int, w::Int, q::Int, L::Int) = count(i -> (v ÷ q^i) % q != (w ÷ q^i) % q, 0:L-1)

@inline pairing(G::Vector{UInt64}, x::UInt64, y::UInt64) = f2dot(x, f2apply(G, y))

function Labels(q::Int, L::Int)
    q >= 1 && L >= 2 || throw(ArgumentError("need q ≥ 1, L ≥ 2"))
    nlab = q^L
    nlab <= 64 || throw(ArgumentError("explicit labels need q^L ≤ 64"))
    Γ(v, w) = isodd(1 + hamming(v, w, q, L))   # 1 - Δ mod 2
    rows = [reduce(|, (UInt64(Γ(v, w)) << w for w in 0:nlab-1); init=UInt64(0)) for v in 0:nlab-1]
    # B0: labels whose rows are independent
    B0 = Int[]; acc = UInt64[]
    for v in 0:nlab-1
        if f2rank([acc; rows[v+1]]) > length(acc)
            push!(acc, rows[v+1]); push!(B0, v)
        end
    end
    D = length(B0)
    G = [reduce(|, (UInt64(Γ(B0[i], B0[j])) << (i - 1) for i in 1:D); init=UInt64(0)) for j in 1:D]
    Ginv = f2inv(G)
    # d_v = G^-1 Γ[B0, v]
    dv = [f2apply(Ginv, reduce(|, (UInt64(Γ(B0[i], v)) << (i - 1) for i in 1:D); init=UInt64(0))) for v in 0:nlab-1]
    E = Vector{UInt64}[]; Es = Vector{UInt64}[]
    for v in 0:nlab-1
        f = f2apply(G, dv[v+1])          # x ↦ ⟨x, d_v⟩
        e = f2kernel([f], D)
        push!(E, e)
        # dual basis: Es = E (E^T G E)^-1
        m = length(e)
        gram = [reduce(|, (UInt64(pairing(G, e[i], e[j])) << (i - 1) for i in 1:m); init=UInt64(0)) for j in 1:m]
        gi = m == 0 ? UInt64[] : f2inv(gram)
        push!(Es, [f2apply(e, gi[j]) for j in 1:m])
    end
    return Labels(q, L, nlab, D, G, Ginv, dv, E, Es)
end

# --- rectangles -----------------------------------------------------------------

struct Rect
    I::Vector{Int}
    J::Vector{Int}
    ω::Rational{BigInt}
    free::Bool
end

# p(k) = ∏_{h=1}^t (1 - k/(2h))
p_poly(k::Integer, t::Int) = prod((1 - big(k) // (2h) for h in 1:t); init=big(1) // 1)

# Coefficients π_j of p(k) = Σ_j π_j C(L - k, j), from evaluations at
# k = L, L-1, ..., L-t (a unit triangular system).
function p_binomial_coeffs(L::Int, t::Int)
    π = zeros(Rational{BigInt}, t + 1)
    for i in 0:t                       # k = L - i: C(i, j)
        acc = p_poly(L - i, t)
        for j in 0:i-1
            acc -= π[j+1] * binomial(big(i), j)
        end
        π[i+1] = acc
    end
    return π
end

# Ordered letter pairs (σ, τ), σ ≠ τ, split by first differing bit from the
# top: for each prefix and orientation, the sets of σ and of τ.
function letter_rectangles(q::Int)
    lq = trailing_zeros(q)
    rects = Tuple{Vector{Int},Vector{Int}}[]
    for bit in lq-1:-1:0
        for pre in 0:(1 << (lq - 1 - bit))-1
            base = pre << (bit + 1)
            lo = [base | x for x in 0:(1 << bit)-1]
            hi = [base | (1 << bit) | x for x in 0:(1 << bit)-1]
            push!(rects, (lo, hi)); push!(rects, (hi, lo))
        end
    end
    return rects
end

function label_of(letters::Vector{Int}, q::Int)
    v = 0
    for i in length(letters):-1:1
        v = v * q + letters[i]
    end
    return v
end

function rectangles(lab::Labels)
    q, L = lab.q, lab.L
    ispow2(q) || throw(ArgumentError("q must be a power of two"))
    t = L ÷ 2
    π = p_binomial_coeffs(L, t)
    rects = Rect[]
    allv = 0:lab.nlab-1
    # charged: subsets S with |S| = j ≤ t and letters on S
    for j in 0:t
        iszero(π[j+1]) && continue
        for S in subsets_of(L, j)
            for σ in Iterators.product(fill(0:q-1, j)...)
                I = [v for v in allv if all(label_letters(v, q, L)[S[i]+1] == σ[i] for i in 1:j)]
                push!(rects, Rect(I, I, π[j+1], false))
            end
        end
    end
    # free: odd sets U of unequal positions
    lr = letter_rectangles(q)
    for u in 1:2:L
        w = -p_poly(u, t)
        iszero(w) && continue
        for U in subsets_of(L, u)
            rest = [i for i in 0:L-1 if i ∉ U]
            for common in Iterators.product(fill(0:q-1, length(rest))...)
                for choice in Iterators.product(fill(1:length(lr), u)...)
                    I = Int[]; J = Int[]
                    for srcl in Iterators.product((lr[c][1] for c in choice)...)
                        letters = zeros(Int, L)
                        for (i, p) in enumerate(rest); letters[p+1] = common[i]; end
                        for (i, p) in enumerate(U); letters[p+1] = srcl[i]; end
                        push!(I, label_of(letters, q))
                    end
                    for dstl in Iterators.product((lr[c][2] for c in choice)...)
                        letters = zeros(Int, L)
                        for (i, p) in enumerate(rest); letters[p+1] = common[i]; end
                        for (i, p) in enumerate(U); letters[p+1] = dstl[i]; end
                        push!(J, label_of(letters, q))
                    end
                    push!(rects, Rect(I, J, w, true))
                end
            end
        end
    end
    return rects
end

function subsets_of(L::Int, j::Int)
    out = Vector{Int}[]
    for m in 0:(1 << L)-1
        count_ones(m) == j && push!(out, [i for i in 0:L-1 if (m >> i) & 1 == 1])
    end
    return out
end
