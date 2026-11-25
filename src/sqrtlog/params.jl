# Parameters of the tape paper's multiplier at one input length (Section 5.1).
#
# For n-bit operands: radix-2^b digits with b = ⌈log2 n⌉, h = ⌈n/b⌉ digits,
# N = 2^k padded positions with k = ⌈log2(4h)⌉.  The cyclic convolution of
# length S = ∏ a_i ≥ 2h runs on pairwise coprime axes a_i, each with an
# l_i-bit address field (axis 1 in the lowest bits), Σ l_i = k.
#
# The paper takes l = 20⌈log2 k⌉, ⌊k/l⌋ distinct odd primes in
# [x(1-k^-2), x] with x = 2^l, and a last axis 2^(k mod l); axes are grouped
# into consecutive blocks of four to seven.  That needs ⌊k/l⌋ ≥ 4, i.e.
# k ≥ 1040 (N ≥ 2^1040), so no representable input uses it.  Below it,
# `Params` keeps the shape (odd prime axes near 2^l, a power-of-two remainder
# axis, blocks) with a smaller l, the largest admissible primes, blocks of
# fewer axes, and k raised until S ≥ 2h; `paper_choice` records which.  The
# one requirement kept everywhere is Lemma 5.2's borrowing: within a block,
# the other axes of every axis span at least 3 bits (b* ≥ 8 fibers).

lg2ceil(x::Integer) = x <= 1 ? 0 : Base.top_set_bit(x - 1)   # ⌈log2 x⌉

function isprime_small(n::Int)
    n < 2 && return false
    n < 4 && return true
    iseven(n) && return false
    i = 3
    while i * i <= n
        n % i == 0 && return false
        i += 2
    end
    return true
end

struct Axis
    a::Int      # length: an odd prime, or a power of two (at most one axis)
    l::Int      # address bits, 2^l ≥ a
    off::Int    # offset of the field in the global address
end

struct Params
    n::Int
    b::Int                       # digit bits
    h::Int                       # digits per operand
    k::Int                       # address bits, N = 2^k
    axes::Vector{Axis}
    blocks::Vector{UnitRange{Int}}   # consecutive axis ranges
    S::Int                       # ∏ a_i, the cyclic convolution length
    J::Union{Nothing,Int}        # amplitude-amplification rounds; nothing: least valid per axis
    paper_choice::Bool
end

npositions(prm::Params) = 1 << prm.k

# The paper's axis layout at k address bits: (l, number of prime axes,
# remainder bits); it applies once there are at least four prime axes.
function paper_layout(k::Integer)
    l = 20 * lg2ceil(k)
    return l, k ÷ l, k % l
end
paper_layout_applies(k::Integer) = k >= 2 && paper_layout(k)[2] >= 4

# Largest distinct odd primes ≤ 2^l, at most `count` of them.
function largest_primes(l::Int, count::Int, used::Set{Int})
    ps = Int[]
    c = (1 << l) - 1
    while length(ps) < count && c >= 3
        if isprime_small(c) && c ∉ used
            push!(ps, c)
        end
        c -= 2
    end
    return ps
end

# Paper blocks: consecutive groups of four to seven axes.  Fewer than four
# axes form one block.
function paper_blocks(d::Int)
    d < 4 && return [1:d]
    nb = d ÷ 4
    sizes = fill(4, nb)
    for i in 1:(d - 4nb)
        sizes[i] += 1
    end
    starts = cumsum([1; sizes[1:end-1]])
    return [s:s+z-1 for (s, z) in zip(starts, sizes)]
end

function borrowing_ok(axes::Vector{Axis}, blocks)
    for blk in blocks
        tot = sum(axes[i].l for i in blk)
        for i in blk
            tot - axes[i].l >= 3 || return false
        end
    end
    return true
end

# Axes at k bits with prime field width l: ⌊k/l⌋ primes and a power-of-two
# remainder axis; nothing if the primes run out.
function axes_at(k::Int, l::Int)
    np = k ÷ l
    rem = k - np * l
    ps = largest_primes(l, np, Set{Int}())
    # below the paper's sizes the one power-of-two axis may take a whole
    # l-bit field when the primes run out
    if length(ps) == np - 1 && rem == 0 && np >= 2
        rem = l
    elseif length(ps) != np
        return nothing
    end
    axes = Axis[]
    off = 0
    for p in ps
        push!(axes, Axis(p, l, off)); off += l
    end
    rem > 0 && push!(axes, Axis(1 << rem, rem, off))
    return axes
end

"""
    Params(n; l, blocksize, J)

Parameters for n-bit operands.  `l` fixes the prime field width, `blocksize`
the number of axes per block (otherwise the paper's 4–7 grouping), and `J`
the number of amplitude-amplification rounds on every axis.  By default each
axis takes the least J with max|z_ξ| < 1/2 (`min_rounds`), which is exact for
the same reason; Lemma 5.2 fixes J = 64 because |λ_ξ| ≤ 40 for every a.
"""
function Params(n::Int; l::Union{Nothing,Int}=nothing, blocksize::Union{Nothing,Int}=nothing,
                 J::Union{Nothing,Int}=nothing)
    n >= 1 || throw(ArgumentError("n must be positive"))
    J === nothing || J >= 1 || throw(ArgumentError("J must be positive"))
    b = max(lg2ceil(n), 1)
    h = cld(n, b)
    k = max(lg2ceil(4h), 6)
    while true
        ls = l === nothing ? (clamp(lg2ceil(k) + 2, 3, max(3, k ÷ 2)):max(3, k ÷ 2)) : (l:l)
        for li in ls
            li <= k || continue
            axes = axes_at(k, li)
            axes === nothing && continue
            S = prod(ax.a for ax in axes)
            S >= 2h || continue
            d = length(axes)
            blocks = blocksize === nothing ? paper_blocks(d) :
                     [i:min(i + blocksize - 1, d) for i in 1:blocksize:d]
            borrowing_ok(axes, blocks) || continue
            return Params(n, b, h, k, axes, blocks, S, J, false)
        end
        k += 1
        k <= 62 || throw(ArgumentError("no admissible axis layout"))
    end
end
