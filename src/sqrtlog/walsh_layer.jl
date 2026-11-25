# Selected-bit Walsh layers by the template recursion (tape paper, Lemma 4.1;
# Fourier paper, Proposition 5.2 and Section 5.4).
#
# A template transforms W independent arrays on A slots of f bits with σ
# calls, each a Walsh transform of one f-bit slot.  For s selected bits,
# write ⌊s/2⌋ = Σ_j b_j A^j and transform b_j pieces of 2A^j bits in turn;
# the remaining bits (the j = 0 digit and the odd bit) take butterflies.  A
# piece of a = 2A^j bits, j ≥ 1, has f = a/A: every setting of the other
# bits is one array, the arrays are batched W at a time (the last batch
# padded with zeros), and each call recurses on its f-bit slot.  With
# T(a) the work per entry, T(a) ≤ C + (σ/W) T(a/A), so T(a) = O(a^θ) once
# σ/W < A^θ; that inequality is what the certificate (certificate.jl) checks
# for the paper-sized template.
#
# The recursion is exact (it runs on Rational{BigInt} entries and computes
# the unnormalized transform); `walsh_bits!` in layers.jl converts a
# fixed-point layer to it and back when a template is engaged.

# Unnormalized H^{⊗s} on the given bits of x.
function walsh_direct!(x::AbstractVector, bits)
    n = length(x)
    for b in bits
        st = 1 << b
        for i in 0:n-1
            (i & st) == 0 || continue
            u = x[i+1]; v = x[i+st+1]
            x[i+1] = u + v; x[i+st+1] = u - v
        end
    end
    return x
end

# A template recursion: the finite construction, rebuilt per slot width f
# (only Sec5System depends on f).
struct Recursion
    m::Int
    q::Int
    L::Int
    window::Window
    s::Union{Nothing,Int}
    templates::Dict{Int,Template}
end
Recursion(m, q, L; window=paper_window(m), s=nothing) = Recursion(m, q, L, window, s, Dict{Int,Template}())

function template_for(rc::Recursion, f::Int)
    get!(rc.templates, f) do
        t = Template(m=rc.m, q=rc.q, L=rc.L, f=f, window=rc.window, s=rc.s, rc=rc)
    end
end

function Template(; m, q, L, f, window, s, rc::Recursion)
    # the template's calls recurse: an f-bit slot of a work row is itself a
    # selected-bit layer on f bits
    call! = (x, axis) -> begin
        bits = collect(axis*f:axis*f+f-1)
        for k in axes(x, 2)
            @views walsh_selected!(x[:, k], bits, rc)
        end
        x
    end
    Template(Sec5System(m, Labels(q, L), f; call!), Program(m, window; s))
end

recursion_arity(rc::Recursion) = 2 * (rc.m + Labels(rc.q, rc.L).D - 1)
engages(rc::Union{Nothing,Recursion}, s::Int) = rc !== nothing && s >= 2recursion_arity(rc)

# Base-A digits of n, least significant first.
function base_digits(n::Int, A::Int)
    ds = Int[]
    while n > 0
        push!(ds, n % A); n ÷= A
    end
    return ds
end

# Unnormalized Walsh transform on the selected bits of x (exact entries).
function walsh_selected!(x::AbstractVector, bits::Vector{Int}, rc::Union{Nothing,Recursion})
    s = length(bits)
    engages(rc, s) || return walsh_direct!(x, bits)
    A = recursion_arity(rc)
    ds = base_digits(s ÷ 2, A)
    pos = 1
    for (j0, bj) in enumerate(ds)
        j = j0 - 1
        w = 2 * A^j
        for _ in 1:bj
            piece = bits[pos:pos+w-1]
            pos += w
            j == 0 ? walsh_direct!(x, piece) : walsh_piece!(x, piece, rc)
        end
    end
    pos <= s && walsh_direct!(x, bits[pos:end])
    return x
end

# One piece of a = 2A^j bits through the template with f = a/A.
function walsh_piece!(x::AbstractVector, piece::Vector{Int}, rc::Recursion)
    A = recursion_arity(rc)
    a = length(piece)
    f = a ÷ A
    t = template_for(rc, f)
    W = batch_width(t)
    n = length(x)
    nb = trailing_zeros(n)
    others = [b for b in 0:nb-1 if b ∉ piece]
    nrows = 1 << length(others)
    # slot t of the template holds piece bits t f .. t f + f - 1, in order
    addr(row, k) = begin
        ad = 0
        for (i, b) in enumerate(others)
            ad |= ((row >> (i - 1)) & 1) << b
        end
        for (i, b) in enumerate(piece)
            ad |= ((k >> (i - 1)) & 1) << b
        end
        ad
    end
    T = eltype(x)
    for r0 in 0:W:nrows-1
        rows = r0:min(r0 + W - 1, nrows - 1)
        xs = [zeros(Rational{BigInt}, 1 << a) for _ in 1:W]
        for (ii, row) in enumerate(rows), k in 0:(1 << a)-1
            xs[ii][k+1] = x[addr(row, k)+1]
        end
        template_transform!(t, xs)
        for (ii, row) in enumerate(rows), k in 0:(1 << a)-1
            x[addr(row, k)+1] = T(xs[ii][k+1])
        end
    end
    return x
end
