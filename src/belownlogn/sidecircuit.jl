# The compressed complex network (Colkitt's batched-23 patch: eumemic's
# side circuit, PR #3, with Zhihao Chen's paired producer, PR #7, and the
# stage-1/stage-3 bank sharing of PR #4).
#
# The motif keeps the triple-based complex construction of motifs.jl (data
# banks X_a, Y_a over three-element subsets of [h], h + 1 central wires per
# invocation, the gather G and scatter R, labels in F_2^h), but replaces the
# side wires, one per ordered neighbor pair, by a cancellation-free addition
# circuit that computes, for every target S,
#   (1/2) Σ_{T ∩ S = ∅} x_T  -  (1/2) Σ_{|T ∩ S| = 2} x_T
# as injected pieces:
#   * disjoint sums from the paired weighted-triple producer (PairedTriple),
#     one piece per target, split at injection until it leaves a point
#     outside S uncovered (so its residual has an orthonormal basis);
#   * pair stars: for every pair {a, b}, prefix and suffix sums of x_{abu}.
# Every node is a role: an addition reuses its first input as pivot and
# copies into fresh roles for its further uses, so R = additions + pieces
# roles per invocation run the transparent schedule
#   L, -J, L^-1, -R, V, G, R, L, J, L^-1, G^-1, V^-1      (y ← y + x),
# its inverse for stage 2, and the auxiliary banks of stage 1 invocation
# (A, B) and stage 3 invocation (B, π(A)) are the same roles (π flips every
# point to its partner), joined by an increasing edge of rank m - 2h.
#
# This file ports the producer exactly (iteration orders included, since the
# first decomposition of a support is the one interned) to obtain R, the
# circuit depth and the injection fan-in; the network enters the layer as
# closed-form counts (CompressedCounts).

# --- the paired weighted-triple producer (PR #7) -----------------------------

# lexicographic k-subsets of v, as vectors
function combos(v::Vector{Int}, k::Int)
    out = Vector{Vector{Int}}()
    k == 0 && return [Int[]]
    n = length(v)
    k > n && return out
    idx = collect(1:k)
    while true
        push!(out, v[idx])
        i = k
        while i >= 1 && idx[i] == n - k + i
            i -= 1
        end
        i == 0 && return out
        idx[i] += 1
        for j in i+1:k
            idx[j] = idx[j-1] + 1
        end
    end
end
upto3(pts) = [s for k in 0:3 for s in combos(pts, k)]

# An addition store with supports interned by bitmask: the first
# decomposition of a support is kept.
mutable struct AddStore
    support::Vector{BigInt}                 # node id i is at index i + 1; id 0 is zero
    args::Vector{Union{Nothing,Tuple{Int,Int}}}
    lookup::Dict{BigInt,Int}
end
function add!(st::AddStore, a::Int, b::Int)
    a == 0 && return b
    b == 0 && return a
    sa, sb = st.support[a+1], st.support[b+1]
    iszero(sa & sb) || error("cancellation is forbidden")
    s = sa | sb
    n = get(st.lookup, s, -1)
    n >= 0 && return n
    push!(st.support, s); push!(st.args, (a, b))
    n = length(st.support) - 1
    st.lookup[s] = n
    return n
end
function total!(st::AddStore, vals::Vector{Int})
    isempty(vals) && return 0
    length(vals) == 1 && return vals[1]
    h = length(vals) ÷ 2
    return add!(st, total!(st, vals[1:h]), total!(st, vals[h+1:end]))
end
# total and leave-one-out sums by prefix/suffix chains
function vector1!(st::AddStore, vals::Vector{Int})
    n = length(vals)
    pre = [0]
    for x in vals
        push!(pre, add!(st, pre[end], x))
    end
    suf = zeros(Int, n + 1)
    for i in n:-1:1
        suf[i] = add!(st, vals[i], suf[i+1])
    end
    return pre[end], [add!(st, pre[i], suf[i+1]) for i in 1:n]
end
grouping(pts::Vector{Int}) = [pts[i:min(i + 1, end)] for i in 1:2:length(pts)]

# Weighted pair exclusion on `points`: edge values (keys in combination order
# of `points`) and vertex weights.  Returns the total, the single exclusions
# and the pair exclusions, the latter two in their creation order.
function block!(st::AddStore, points::Vector{Int}, edges::Dict{Tuple{Int,Int},Int}, weights::Dict{Int,Int})
    if length(points) <= 4
        function tot(omit)
            xs = [edges[(p[1], p[2])] for p in combos(points, 2) if isdisjoint(p, omit)]
            append!(xs, [weights[p] for p in points if !(p in omit)])
            return total!(st, xs)
        end
        t = tot(Int[])
        single = [a => tot([a]) for a in points]
        pair = [(p[1], p[2]) => tot(p) for p in combos(points, 2)]
        return t, single, pair
    end
    groups = grouping(points); ng = length(groups)
    e(a, b) = edges[minmax(a, b)]
    coarse = Dict{Tuple{Int,Int},Int}()
    for p in combos(collect(0:ng-1), 2)
        i, j = p
        coarse[(i, j)] = total!(st, [e(a, b) for a in groups[i+1] for b in groups[j+1]])
    end
    wt = Dict{Int,Int}()
    for (i, g) in enumerate(groups)
        wt[i-1] = total!(st, vcat([weights[a] for a in g], [e(p[1], p[2]) for p in combos(g, 2)]))
    end
    t, outside_v, far_v = block!(st, collect(0:ng-1), coarse, wt)
    outside = Dict(outside_v); far = Dict(far_v)
    strips = Dict{Int,Dict{Int,Int}}(); sums = Dict{Int,Int}()
    for (i, g) in enumerate(groups)
        other = [j for j in 0:ng-1 if j != i - 1]
        for a in g
            carry = total!(st, [weights[u] for u in g if u != a])
            vals = [total!(st, [e(u, v) for u in g if u != a for v in groups[j+1]]) for j in other]
            s, one = vector1!(st, vcat([carry], vals))
            strips[a] = Dict(j => z for (j, z) in zip(other, one[2:end]))
            sums[a] = s
        end
    end
    single = Pair{Int,Int}[]
    for (i, g) in enumerate(groups), a in g
        push!(single, a => add!(st, outside[i-1], sums[a]))
    end
    out = Pair{Tuple{Int,Int},Int}[]
    for (i, g) in enumerate(groups), p in combos(g, 2)
        push!(out, (p[1], p[2]) => outside[i-1])
    end
    for p in combos(collect(0:ng-1), 2)
        i, j = p
        for a in groups[i+1]
            left = add!(st, far[(i, j)], strips[a][j])
            for b in groups[j+1]
                cross = total!(st, [e(u, v) for u in groups[i+1] if u != a for v in groups[j+1] if v != b])
                push!(out, (a, b) => add!(st, left, add!(st, strips[b][i], cross)))
            end
        end
    end
    return t, single, out
end

# The degree-three recursion: w maps sorted point tuples (of length ≤ 3) to
# nodes, in insertion order; returns, for every E of at most three points,
# the sum of w over keys avoiding E.
function triple!(st::AddStore, pts::Vector{Int}, w::Vector{Pair{Vector{Int},Int}}, base::Int)
    wd = Dict(w)
    wget(k) = get(wd, k, 0)
    subs = upto3(pts)
    if length(pts) <= base
        return Dict(s => total!(st, [v for (t, v) in w if isdisjoint(s, t)]) for s in subs)
    end
    groups = grouping(pts); ng = length(groups)
    group_of = Dict(u => i - 1 for (i, g) in enumerate(groups) for u in g)
    gkey(t) = sort!(unique([group_of[u] for u in t]))
    parts = Pair{Vector{Int},Vector{Int}}[]; pidx = Dict{Vector{Int},Int}()
    for (t, v) in w
        k = gkey(t)
        i = get!(pidx, k) do
            push!(parts, k => Int[]); length(parts)
        end
        push!(parts[i].second, v)
    end
    coarse = [k => total!(st, xs) for (k, xs) in parts]
    out_coarse = triple!(st, collect(0:ng-1), coarse, base)
    # contract one surviving point and aggregate by the other point groups
    one = Dict{Int,Dict{Vector{Int},Int}}()
    for u in pts
        g = group_of[u]
        others = [j for j in 0:ng-1 if j != g]
        pieces = Pair{Vector{Int},Vector{Int}}[]; pi_ = Dict{Vector{Int},Int}()
        for (t, v) in w
            u in t || continue
            rest = [a for a in t if a != u]
            any(group_of[a] == g for a in rest) && continue
            k = gkey(rest)
            i = get!(pi_, k) do
                push!(pieces, k => Int[]); length(pieces)
            end
            push!(pieces[i].second, v)
        end
        coeff = Dict{Vector{Int},Int}()
        for (k, xs) in pieces
            coeff[k] = total!(st, xs)
        end
        edges = Dict((p[1], p[2]) => get(coeff, p, 0) for p in combos(others, 2))
        weights = Dict(j => get(coeff, [j], 0) for j in others)
        t, single, pair = block!(st, others, edges, weights)
        c0 = get(coeff, Int[], 0)
        d = Dict{Vector{Int},Int}(Int[] => add!(st, c0, t))
        for (j, x) in single
            d[[j]] = add!(st, c0, x)
        end
        for ((a, b), x) in pair
            d[[a, b]] = add!(st, c0, x)
        end
        one[u] = d
    end
    # contract two surviving points; the remaining degree is at most one
    two = Dict{Tuple{Int,Int},Dict{Vector{Int},Int}}()
    for p in combos(pts, 2)
        u, v = p
        i, j = group_of[u], group_of[v]
        i == j && continue
        others = [k for k in 0:ng-1 if k != i && k != j]
        vals = [total!(st, [wget(sort([u, v, a])) for a in groups[k+1]]) for k in others]
        tt, leave = vector1!(st, vcat([wget([u, v])], vals))
        d = Dict{Vector{Int},Int}(Int[] => tt)
        for (k, x) in zip(others, leave[2:end])
            d[[k]] = x
        end
        two[(u, v)] = d
    end
    result = Dict{Vector{Int},Int}()
    for E in subs
        G = sort!(unique([group_of[a] for a in E]))
        survivors = [u for i in G for u in groups[i+1] if !(u in E)]
        length(survivors) <= 3 || error("more than three survivors")
        pieces = Dict{Vector{Int},Int}(Int[] => out_coarse[G])
        for u in survivors
            pieces[[u]] = one[u][[i for i in G if i != group_of[u]]]
        end
        for q in combos(survivors, 2)
            u, v = q
            pieces[[u, v]] = two[(u, v)][[i for i in G if i != group_of[u] && i != group_of[v]]]
        end
        if length(survivors) == 3
            a, b, c = survivors
            pieces[[a, b, c]] = wget([a, b, c])
            order = [Int[], [a], [b], [a, b], [c], [a, c], [b, c], [a, b, c]]
        else
            order = [s for k in 0:length(survivors) for s in combos(survivors, k)]
        end
        result[E] = total!(st, [pieces[s] for s in order])
    end
    return result
end

struct PairedTriple
    st::AddStore
    inputs::Vector{Vector{Int}}             # the triples of [0, n), lexicographic
    outputs::Vector{Pair{Vector{Int},Int}}  # triple S => node summing the triples disjoint from S
    active::Vector{Int}                     # sorted ids of the nodes the outputs use
end
function PairedTriple(n::Int; base::Int=4)
    inputs = combos(collect(0:n-1), 3)
    st = AddStore(BigInt[0; [big(1) << i for i in 0:length(inputs)-1]],
                  fill(nothing, length(inputs) + 1), Dict{BigInt,Int}())
    for (i, s) in enumerate(st.support)
        st.lookup[s] = i - 1
    end
    w = [inputs[i] => i for i in eachindex(inputs)]
    res = triple!(st, collect(0:n-1), w, base)
    outputs = [s => res[s] for s in inputs]
    active = Set{Int}(); stack = [x for (_, x) in outputs]
    while !isempty(stack)
        x = pop!(stack)
        (x == 0 || x in active) && continue
        push!(active, x)
        st.args[x+1] === nothing || append!(stack, collect(st.args[x+1]))
    end
    return PairedTriple(st, inputs, outputs, sort!(collect(active)))
end

# --- the complex side circuit (PR #3) with the paired producer --------------

mutable struct SideCircuit
    h::Int
    triples::Vector{Vector{Int}}
    support::Vector{BigInt}                 # node id i at index i + 1; id 0 is zero
    args::Vector{Union{Nothing,Tuple{Int,Int}}}
    kind::Vector{Symbol}                    # :in, :d0 (disjoint), :d2 (pair star)
    lookup::Dict{Tuple{Symbol,BigInt},Int}
    input::Dict{Vector{Int},Int}
    cover::Dict{Int,Int}                    # ground points covered, as a mask
    pieces::Vector{Tuple{Vector{Int},Int,Rational{Int}}}   # (target, node, ±1/2)
    active::Vector{Int}
    additions::Int
end
function SideCircuit(h::Int)
    h >= 8 || throw(ArgumentError("need at least four points outside every target"))
    triples = combos(collect(0:h-1), 3)
    c = SideCircuit(h, triples, BigInt[0], Union{Nothing,Tuple{Int,Int}}[nothing], [:none],
                    Dict{Tuple{Symbol,BigInt},Int}(), Dict{Vector{Int},Int}(), Dict{Int,Int}(),
                    Tuple{Vector{Int},Int,Rational{Int}}[], Int[], 0)
    for (i, t) in enumerate(triples)
        push!(c.support, big(1) << (i - 1)); push!(c.args, nothing); push!(c.kind, :in)
        c.input[t] = length(c.support) - 1
    end
    # disjoint sums: the paired producer's circuit, re-added in id order
    paired = PairedTriple(h)
    nodes = Dict{Int,Int}(0 => 0)
    for (j, t) in enumerate(paired.inputs)
        nodes[j] = c.input[t]
    end
    for n in paired.active
        a = paired.st.args[n+1]
        a === nothing && continue
        nodes[n] = add!(c, nodes[a[1]], nodes[a[2]], :d0)
    end
    for (S, n) in paired.outputs
        emit!(c, S, nodes[n], 1 // 2)
    end
    # pair stars
    for p in combos(collect(0:h-1), 2)
        a, b = p
        others = [u for u in 0:h-1 if u != a && u != b]
        n = length(others)
        pre = [0]
        for u in others
            push!(pre, add!(c, pre[end], c.input[sort([a, b, u])], :d2))
        end
        suf = zeros(Int, n + 1)
        for i in n:-1:1
            suf[i] = add!(c, c.input[sort([a, b, others[i]])], suf[i+1], :d2)
        end
        for (i, cc) in enumerate(others)
            S = sort([a, b, cc])
            emit!(c, S, pre[i], -1 // 2)
            emit!(c, S, suf[i+1], -1 // 2)
        end
    end
    # prune to the nodes the pieces use
    act = Set{Int}(); stack = [node for (_, node, _) in c.pieces]
    while !isempty(stack)
        x = pop!(stack)
        x in act && continue
        push!(act, x)
        c.args[x+1] === nothing || append!(stack, collect(c.args[x+1]))
    end
    c.active = sort!(collect(act))
    c.additions = count(x -> c.args[x+1] !== nothing, c.active)
    return c
end
function add!(c::SideCircuit, a::Int, b::Int, kind::Symbol)
    a == 0 && return b
    b == 0 && return a
    sa, sb = c.support[a+1], c.support[b+1]
    iszero(sa & sb) || error("cancellation is forbidden")
    key = (kind, sa | sb)
    n = get(c.lookup, key, -1)
    n >= 0 && return n
    push!(c.support, sa | sb); push!(c.args, (a, b)); push!(c.kind, kind)
    n = length(c.support) - 1
    c.lookup[key] = n
    return n
end
function covermask(c::SideCircuit, node::Int)
    get!(c.cover, node) do
        s = c.support[node+1]; mask = 0
        while !iszero(s)
            i = trailing_zeros(s)
            for p in c.triples[i+1]
                mask |= 1 << p
            end
            s &= s - 1
        end
        mask
    end
end
# inject a piece, splitting it until it leaves a point outside S uncovered
function emit!(c::SideCircuit, S::Vector{Int}, node::Int, coef::Rational{Int})
    node == 0 && return
    smask = sum(1 << p for p in S)
    if covermask(c, node) | smask == (1 << c.h) - 1
        a, b = c.args[node+1]
        emit!(c, S, a, coef); emit!(c, S, b, coef)
    else
        push!(c.pieces, (S, node, coef))
    end
end

side_roles(c::SideCircuit) = c.additions + length(c.pieces)
# longest chain of additions from an input to a node
function side_depth(c::SideCircuit)
    dep = Dict{Int,Int}()
    for n in c.active                       # ids are topological
        a = c.args[n+1]
        dep[n] = a === nothing ? 0 : 1 + max(get(dep, a[1], 0), get(dep, a[2], 0))
    end
    return maximum(values(dep))
end
# largest number of pieces injected into one target
side_fanin(c::SideCircuit) = maximum(values(Dict(S => count(p -> p[1] == S, c.pieces) for S in c.triples)))

# Reversible roles: an input gets one role per use (a pivot and copies), an
# addition adds its second input into its first, which becomes the pivot,
# and copies the pivot into fresh roles for its further uses.  Returns the
# role count and the gates (node, input slots, output slots), the input
# slot of every triple and the slot of every piece.
function compile_roles(c::SideCircuit)
    users = Dict(x => Tuple{Symbol,Int,Int}[] for x in c.active)
    for n in c.active
        a = c.args[n+1]
        a === nothing && continue
        push!(users[a[1]], (:gate, n, 1)); push!(users[a[2]], (:gate, n, 2))
    end
    for (i, (_, node, _)) in enumerate(c.pieces)
        push!(users[node], (:output, i, 0))
    end
    edge = Dict{Tuple{Int,Int},Int}(); sources = Dict{Vector{Int},Int}()
    outputs = Dict{Int,Int}(); gates = Tuple{Int,Vector{Int},Vector{Int}}[]; size = 0
    for n in c.active
        a = c.args[n+1]
        if a !== nothing
            ins = [edge[(n, 1)], edge[(n, 2)]]; pivot = ins[1]
        else
            pivot = size; size += 1; ins = [pivot]
            sources[c.triples[n]] = pivot
        end
        outs = vcat([pivot], collect(size:size+length(users[n])-2))
        size += length(users[n]) - 1
        push!(gates, (n, ins, outs))
        for (user, slot) in zip(users[n], outs)
            user[1] === :gate ? (edge[(user[2], user[3])] = slot) : (outputs[user[2]] = slot)
        end
    end
    size == side_roles(c) || error("role count mismatch")
    return (; roles=size, gates, sources, outputs)
end

# One invocation over Q with arbitrary scratch, the transparent schedule:
# forward L, -J, L^-1, -R, V, G, R, L, J, L^-1, G^-1, V^-1 gives y ← y + x;
# the inverse schedule gives x ← x - y.  Values are keyed by triple; the
# center has keys 0..h-1 and -1 for the total.
function simulate_invocation(c::SideCircuit, code, x::Dict, y::Dict, side::Vector, center::Dict; inverse::Bool=false)
    x = copy(x); y = copy(y); side = copy(side); center = copy(center)
    function L(sign)
        order = sign > 0 ? code.gates : reverse(code.gates)
        for (_, ins, outs) in order
            if sign > 0
                length(ins) == 2 && (side[ins[1]+1] += side[ins[2]+1])
                for o in outs[2:end]; side[o+1] += side[outs[1]+1]; end
            else
                for o in outs[2:end]; side[o+1] -= side[outs[1]+1]; end
                length(ins) == 2 && (side[ins[1]+1] -= side[ins[2]+1])
            end
        end
    end
    function J(target, sign)
        for (i, slot) in code.outputs
            S, _, coef = c.pieces[i]
            target[S] += sign * coef * side[slot+1]
        end
    end
    V(source, sign) = for (t, slot) in code.sources; side[slot+1] += sign * source[t]; end
    function G(source, sign)
        for i in 0:c.h-1
            center[i] += sign * sum(source[t] for t in c.triples if i in t)
        end
        center[-1] += sign * sum(values(source))
    end
    R(target, sign) = for t in c.triples
        target[t] += sign * (sum(center[i] for i in t) - center[-1]) / 2
    end
    if !inverse
        L(1); J(y, -1); L(-1); R(y, -1); V(x, 1); G(x, 1); R(y, 1)
        L(1); J(y, 1); L(-1); G(x, -1); V(x, -1)
    else
        V(y, 1); G(y, 1); L(1); J(x, -1); L(-1); R(x, -1); G(y, -1); V(y, -1)
        R(x, 1); L(1); J(x, 1); L(-1)
    end
    return x, y, side, center
end

# --- the network's closed-form counts ---------------------------------------
#
# Per invocation the auxiliary bank has R side roles and h + 1 central roles;
# stage 1 and stage 3 share their banks, so
#   W = 2 v^2 (v + R + h + 1),   L = 3 v^2 h (h + 1),   s = W m - 2N + 2L,
# every side role running from 0 to F^⊗3 through increasing frames and the
# central returns (loss h) the only decreases.  The large-rank edges are the
# joins of shared banks (from F ⊗ ⟨t_A⟩ ⊗ ⟨t_B⟩ to ⟨t_B ⊗ t_π(A)⟩^⟂ ⊗ F,
# rank m - 2h) and the stage-2 exits (from the late frame, dimension h^2, to
# F^⊗3, rank m - h^2), each with B = v^2 (R + h + 1) copies.
struct CompressedCounts
    h::Int
    v::BigInt
    N::BigInt
    m::Int
    R::Int          # side roles per invocation
    depth::Int      # longest addition chain of the side circuit
    fanin::Int      # most pieces injected into one target
    W::BigInt
    L::BigInt
    s::BigInt
end
function CompressedCounts(h::Int, R::Int, depth::Int, fanin::Int)
    iseven(h) || throw(ArgumentError("bank sharing pairs the ground points"))
    v = binomial(big(h), 3); N = v^3; m = h^3
    W = 2v^2 * (v + R + h + 1)
    L = 3v^2 * h * (h + 1)
    CompressedCounts(h, v, N, m, R, depth, fanin, W, L, W * m - 2N + 2L)
end
function CompressedCounts(h::Int)
    c = SideCircuit(h)
    CompressedCounts(h, side_roles(c), side_depth(c), side_fanin(c))
end
motif_deficit(c::CompressedCounts) = (c.W * c.m - c.s) // (c.W * c.m)
bulk_ranks(c::CompressedCounts) =
    Dict(big(c.m - 2c.h) => c.v^2 * (c.R + c.h + 1), big(c.m - c.h^2) => c.v^2 * (c.R + c.h + 1))

# Path-wise bounds.  q = m + 6h as for the side-wire motif (gates give their
# wires one label, the only decreases are the central returns, at most one
# per stage on a path; batched-23, "the weighted arithmetic-path budget").
# Per stage a path meets each of the twelve schedule steps at most once: in
# L or L^-1 a chain of at most depth + 1 nodes, each a pivot gate and a copy
# gate of one term (3 operations each); J and -J one target update of at
# most `fanin` terms; G and G^-1 at most v terms (the total C*); R, -R four
# terms; V, V^-1 one.  With 4 per child and 4 at the endpoints,
#   E = 3 (24(depth + 1) + 2(fanin + 2) + 2(v + 2) + 18) + 4q + 4.
function path_bounds(c::CompressedCounts)
    q = big(c.m) + 6c.h
    stage = 24 * (c.depth + 1) + 2 * (c.fanin + 2) + 2 * (c.v + 2) + 18
    return q, 3stage + 4q + 4
end

# --- the paired-cube network (PR #144 at p = 11, PR #152) ------------------------
#
# icekylinx's paired-cube motif with shared completed cores (Colkitt repo,
# certificates/paired-cube-network.json, Apache-2.0), at eumemic's p = 11
# instance: ports pick one coordinate from each of three of the p = 11
# coordinate pairs of h = 22 (v = 8 C(11,3) = 1320), the identity splits as
# K + H + B with K an involution on the original sources, and one auxiliary
# bank of R = 18473 roles per vertex is shared by the three stages through
# orthogonal h-blocks of the m = 3h = 66 address space.  Invocation vertices
# run over G = O(66, 2), so W = |G| (2v + R).  Only the per-vertex child list
# enters the moment: local internal and data children of width ≤ 20, 2v final
# rank-two complements, and gauge corrections of width 54.  The deficit per
# data pair is 2 - 9/(p - 2) (copied-center loss h(h - 2) per word), so
# p = 11 also maximizes the complex saving alone (p = 12: 1 - 4853/10^7,
# p = 10: ≈ 1 - 4.80·10^-4).  Its scalars lie on a dyadic grid times 3^-K,
# so the closed form has no runnable instance here.
#
# The instance is the producer's own (unchanged modules, compiler and gauge
# selection; a maximum carrier matching, 3472 links like the frozen one)
# composed with compensated birth-cut reuse (jamesyc's operation, PR #124):
# 990 auxiliary roles whose last gate lies in the first center phase, final
# frame E, are reborn as gauged roles B with birth frame σ_B ⊇ E.  B's
# existing negative old-value readout cancels the donor's actual value, the
# virtual program and every response D_B are unchanged, and E ⊆ σ_B is one
# child of rank dim σ_B - dim E for any nested subspaces (the general
# Clifford-frame lemma), so each merge replaces the donor's exits (h - e)×3
# and B's gauge child 3 dim σ_B by (dim σ_B - e)×3 with one role fewer:
# R 18473 → 17483, deficit unchanged.  No scalar coefficient, denominator or
# mixer operation is added, so the semantic guard's inputs only shrink.
struct PairedCubeCounts
    m::Int
    v::Int
    R::Int
    W0::Int                         # roles per vertex, 2v + R
    G::BigInt                       # |O(66, 2)|
    W::BigInt
    children::Dict{Int,Int}         # width => multiplicity per vertex
end
function PairedCubeCounts()
    # |O(2n, 2)| = 2^(2n-1) |Sp(2n-2, 2)|, |Sp(2k, 2)| = 2^(k^2) ∏ (2^(2i) - 1)
    G = big(2)^65 * big(2)^(32^2) * prod(big(2)^(2i) - 1 for i in 1:32)
    ch = Dict(1 => 59343, 2 => 58044, 3 => 23676, 4 => 20757, 5 => 17121, 6 => 5553,
              7 => 3810, 8 => 5208, 9 => 2844, 10 => 3030, 11 => 999, 12 => 4476,
              13 => 2202, 14 => 6297, 15 => 3057, 16 => 2772, 17 => 9318, 18 => 7920,
              19 => 1980, 20 => 66, 54 => 2640)
    v, R = 1320, 17483
    PairedCubeCounts(66, v, R, 2v + R, G, G * (2v + R), ch)
end
# per-vertex rank mass and deficit: W0 m - s = 2v - 3ℓ, ℓ = h(h - 2) = 440
rank_mass(c::PairedCubeCounts) = sum(t * n for (t, n) in c.children)
deficit(c::PairedCubeCounts) = c.W0 * c.m - rank_mass(c)

# Exact check of the side map: per target, the +1/2 pieces partition the
# triples disjoint from S and the -1/2 pieces those meeting S in two points.
function side_map_exact(c::SideCircuit)
    got = Dict{Tuple{Vector{Int},Rational{Int}},BigInt}()
    for (S, node, coef) in c.pieces
        prev = get(got, (S, coef), big(0))
        iszero(prev & c.support[node+1]) || return false
        got[(S, coef)] = prev | c.support[node+1]
    end
    for S in c.triples
        zero = big(0); two = big(0)
        for (i, T) in enumerate(c.triples)
            k = length(intersect(S, T))
            k == 0 && (zero |= big(1) << (i - 1))
            k == 2 && (two |= big(1) << (i - 1))
        end
        get(got, (S, 1 // 2), big(0)) == zero || return false
        get(got, (S, -1 // 2), big(0)) == two || return false
    end
    return true
end
