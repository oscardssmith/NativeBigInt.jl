# The N-point transform U = ⊗_i (U_{a_i} ⊕ I) as global layers (tape paper,
# Lemma 5.2, "Sharing the workspace" and "Three common layer types").
#
# Axes are grouped into blocks of consecutive address fields.  Within a
# block each axis is processed in turn: its fibers (one per setting of the
# block's other fields, b* ≥ 8 of them) are split into eight equal batches
# by the top bits of the fiber index, and the fibers of one batch run the
# axis' ShortDFT circuit side by side, each borrowing its 2r - a extra
# coordinates from fibers of the other seven batches.  Every circuit step
# becomes one block step of the form (permutation, phase diagonal, Walsh
# round on block bit 0):
#   * a pair layer routes every pair to the two ends of bit 0 by a block
#     permutation and runs three Walsh rounds with per-pair phases; pairs not
#     in the circuit (other fibers, unused coordinates) get M = I;
#   * a phase diagonal is a step without a Walsh round;
#   * a relabeling (the radix-2 bit reversal) moves nothing: it changes
#     which entry plays which local coordinate, and the next routing
#     permutation absorbs it;
#   * each segment (axis, batch) ends with the permutation back to the home
#     layout.
# All blocks advance one step per global layer; a block that has finished
# acts by the identity.  A global layer is then a permutation acting
# independently within each block, a diagonal that is a product of one
# factor per block, and a normalized Walsh transform on bit 0 of each block
# with a Walsh round in that step.
#
# On a RAM the per-block permutations and phases are combined over two
# half-address chunks into tables of 2^(k/2 + O(log k)) entries, so a
# permutation or phase layer costs O(1) word operations per entry (the tape
# paper streams them in tape order instead).

struct BStep
    perm::Int32     # 0: none, else index into BlockProg.perms
    kind::UInt8     # 0: no phase, 1: local diagonal, 2: pair phases
    seg::Int32
    op::Int32
    sub::Int8       # pair sub-step 1..3 (Din, Dmid, Dout)
    ρ::Int32        # relabel state (kind 1)
    arr::Int32      # arrangement in force (kind 1)
    walsh::Bool
end

struct Segment
    axis::Int
    v::Int                      # active fibers
    emb::Matrix{Int}            # emb[c+1, f] = home block address of local coordinate c of fiber f
end

struct BlockProg
    axes::UnitRange{Int}
    off::Int                    # global bit offset of the block
    bits::Int
    segs::Vector{Segment}
    steps::Vector{BStep}
    perms::Vector{Vector{Int32}}    # address -> address
    arrs::Vector{Vector{Int}}       # slot (home address) -> address; arrs[1] = identity
    ρs::Vector{Vector{Int}}         # local coordinate -> home local coordinate
end

# Block address of position p on the axis field (offset o, width l) of fiber g.
@inline function fiber_addr(g::Int, p::Int, o::Int, l::Int)
    lo = g & ((1 << o) - 1)
    return lo | (p << o) | ((g >> o) << (o + l))
end

function make_segment(axis::Int, o::Int, l::Int, bits::Int, sd::ShortDFT, batch::Int)
    a, r = sd.a, sd.r
    bstar = 1 << (bits - l)
    v = bstar ÷ 8
    pool = Int[]
    need = v * (2r - a)
    for g in 0:bstar-1
        g ÷ v == batch && continue
        for p in 0:(1 << l)-1
            push!(pool, fiber_addr(g, p, o, l))
            length(pool) == need && break
        end
        length(pool) == need && break
    end
    length(pool) == need || error("not enough coordinates to borrow")
    emb = Matrix{Int}(undef, 2r, v)
    for f in 1:v
        g = batch * v + f - 1
        for c in 0:a-1
            emb[c+1, f] = fiber_addr(g, c, o, l)
        end
        for c in a:2r-1
            emb[c+1, f] = pool[(f - 1) * (2r - a) + (c - a) + 1]
        end
    end
    return Segment(axis, v, emb)
end

function intern!(v::Vector{T}, x::T) where {T}
    i = findfirst(==(x), v)
    i === nothing || return i
    push!(v, x)
    return length(v)
end

function routing_perm(from::Vector{Int}, to::Vector{Int})
    π = Vector{Int32}(undef, length(from))
    @inbounds for s in eachindex(from)
        π[from[s]+1] = to[s]
    end
    return π
end

function compile_block(prm::Params, blk::UnitRange{Int}, sds::Dict{Int,ShortDFT})
    off = prm.axes[first(blk)].off
    bits = sum(prm.axes[i].l for i in blk)
    nb = 1 << bits
    bp = BlockProg(blk, off, bits, Segment[], BStep[], Vector{Int32}[], [collect(0:nb-1)], Vector{Int}[])
    permcache = Dict{Tuple{Int,Int},Int32}()
    arrcache = Dict{Tuple{Int,Int,Int},Int}()     # (seg, op, ρ) -> arrangement
    for ax in blk
        axis = prm.axes[ax]
        sd = sds[axis.a]
        for batch in 0:7
            seg = make_segment(ax, axis.off - off, axis.l, bits, sd, batch)
            push!(bp.segs, seg)
            si = Int32(length(bp.segs))
            ρ = collect(1:2sd.r)
            ρid = intern!(bp.ρs, ρ)
            cur = 1
            for opid in sd.seq
                op = sd.ops[opid]
                if op isa LPerm
                    ρn = similar(ρ)
                    for c in eachindex(ρ)
                        ρn[op.σ[c]] = ρ[c]
                    end
                    ρ = ρn
                    ρid = intern!(bp.ρs, ρ)
                elseif op isa LDiag
                    push!(bp.steps, BStep(0, 1, si, opid, 0, ρid, cur, false))
                else
                    key = (Int(si), opid, ρid)
                    new = get!(arrcache, key) do
                        push!(bp.arrs, pair_arrangement(op, seg, ρ, nb))
                        length(bp.arrs)
                    end
                    pid = get!(permcache, (cur, new)) do
                        push!(bp.perms, routing_perm(bp.arrs[cur], bp.arrs[new]))
                        Int32(length(bp.perms))
                    end
                    push!(bp.steps, BStep(pid, 2, si, opid, 1, ρid, new, true))
                    push!(bp.steps, BStep(0, 2, si, opid, 2, ρid, new, true))
                    push!(bp.steps, BStep(0, 2, si, opid, 3, ρid, new, true))
                    cur = new
                end
            end
            ρ == 1:2sd.r || error("circuit does not end on the home labels")
            if cur != 1
                pid = get!(permcache, (cur, 1)) do
                    push!(bp.perms, routing_perm(bp.arrs[cur], bp.arrs[1]))
                    Int32(length(bp.perms))
                end
                push!(bp.steps, BStep(pid, 0, si, 0, 0, 0, 1, false))
            end
        end
    end
    return bp
end

# Arrangement for a pair layer: the p-th pair of active fiber f at addresses
# 2k, 2k+1 with k = (f-1) np + p - 1, then the remaining slots paired in
# increasing order.
function pair_arrangement(op::LPairs, seg::Segment, ρ::Vector{Int}, nb::Int)
    arr = fill(-1, nb)
    np = length(op.pairs)
    for f in 1:seg.v, (p, (c1, c2)) in enumerate(op.pairs)
        k = (f - 1) * np + p - 1
        arr[seg.emb[ρ[c1], f]+1] = 2k
        arr[seg.emb[ρ[c2], f]+1] = 2k + 1
    end
    nxt = 2 * seg.v * np
    for s in 1:nb
        if arr[s] < 0
            arr[s] = nxt
            nxt += 1
        end
    end
    return arr
end

# --- numerical phase data ---------------------------------------------------------

# Complex{BigFloat} -> GC{L} with P fractional bits, truncated toward zero.
function to_gc(::Type{GC{L}}, z::Complex{BigFloat}, P::Int) where {L}
    s = BigFloat(2)^P
    GC{L}(FW{L}(trunc(BigInt, real(z) * s)), FW{L}(trunc(BigInt, imag(z) * s)))
end

struct AxisPhases{L}
    diag::Dict{Int,Vector{GC{L}}}                 # op -> phases on local coordinates
    diagnz::Dict{Int,Vector{Int}}                 # op -> coordinates with phase ≠ 1
    pair::Dict{Int,Vector{NTuple{6,GC{L}}}}       # op -> (Din, Dmid, Dout) per pair
    pairH::Dict{Int,Bool}
end

function AxisPhases{L}(sd::ShortDFT, P::Int) where {L}
    d = Dict{Int,Vector{GC{L}}}(); nz = Dict{Int,Vector{Int}}()
    pr = Dict{Int,Vector{NTuple{6,GC{L}}}}(); ph = Dict{Int,Bool}()
    setprecision(BigFloat, sd.prec) do
        for (i, op) in enumerate(sd.ops)
            if op isa LDiag
                d[i] = [to_gc(GC{L}, z, P) for z in op.φ]
                nz[i] = [c for c in eachindex(op.φ) if op.φ[c] != 1]
            elseif op isa LPairs
                ph[i] = op.isH
                if !op.isH
                    pr[i] = map(op.M) do m
                        Din, Dmid, Dout = pair_phases(m)
                        (to_gc(GC{L}, Din[1], P), to_gc(GC{L}, Din[2], P),
                         to_gc(GC{L}, Dmid[1], P), to_gc(GC{L}, Dmid[2], P),
                         to_gc(GC{L}, Dout[1], P), to_gc(GC{L}, Dout[2], P))
                    end
                end
            end
        end
    end
    return AxisPhases{L}(d, nz, pr, ph)
end

struct Transform{L}
    prm::Params
    P::Int
    blocks::Vector{BlockProg}
    sds::Dict{Int,ShortDFT}
    phases::Dict{Int,AxisPhases{L}}       # by axis length
    idph::NTuple{6,GC{L}}                 # phases of M = I
    oneph::GC{L}
    nsteps::Int
    chunks::Vector{UnitRange{Int}}        # block ranges
    invsqrt2::FW{L}
    rc::Any                               # Recursion for wide Walsh layers, or nothing
end

# Global layer counts: (layers with a phase, layers with a Walsh round, max
# Walsh width).
function layer_counts(blocks::Vector{BlockProg})
    T = maximum(length(bp.steps) for bp in blocks)
    nph = nw = dmax = 0
    for t in 1:T
        ph = false; w = 0
        for bp in blocks
            t <= length(bp.steps) || continue
            st = bp.steps[t]
            ph |= st.kind != 0
            w += st.walsh
        end
        nph += ph; nw += w > 0; dmax = max(dmax, w)
    end
    return T, nph, nw, dmax
end

function chunk_ranges(blocks::Vector{BlockProg}, k::Int)
    half = cld(k, 2)
    i = 1
    while i < length(blocks) && blocks[i+1].off < half
        i += 1
    end
    return i == length(blocks) ? [1:i] : [1:i, i+1:length(blocks)]
end

function Transform{L}(prm::Params, P::Int, blocks, sds; rc=nothing) where {L}
    phases = Dict(a => AxisPhases{L}(sd, P) for (a, sd) in sds)
    idph = setprecision(BigFloat, 256) do
        Din, Dmid, Dout = pair_phases_identity()
        (to_gc(GC{L}, Din[1], P), to_gc(GC{L}, Din[2], P), to_gc(GC{L}, Dmid[1], P),
         to_gc(GC{L}, Dmid[2], P), to_gc(GC{L}, Dout[1], P), to_gc(GC{L}, Dout[2], P))
    end
    oneph = GC{L}(FW{L}(1) << P, zero(FW{L}))
    T = maximum(length(bp.steps) for bp in blocks)
    s2 = setprecision(BigFloat, P + 64) do
        FW{L}(trunc(BigInt, inv(sqrt(BigFloat(2))) * BigFloat(2)^P))
    end
    return Transform{L}(prm, P, blocks, sds, phases, idph, oneph, T, chunk_ranges(blocks, prm.k), s2, rc)
end

# Dense phases of one block at step t (nothing when the step has none).
function block_phase!(buf::Vector{GC{L}}, tr::Transform{L}, bp::BlockProg, st::BStep) where {L}
    st.kind == 0 && return false
    seg = bp.segs[st.seg]
    axp = tr.phases[tr.prm.axes[seg.axis].a]
    if st.kind == 1
        fill!(buf, tr.oneph)
        φ = axp.diag[st.op]
        ρ = bp.ρs[st.ρ]
        arr = bp.arrs[st.arr]
        @inbounds for f in 1:seg.v, c in axp.diagnz[st.op]
            buf[arr[seg.emb[ρ[c], f]+1]+1] = φ[c]
        end
    else
        # active pairs come first (see pair_arrangement); M = H takes phase 1
        isH = axp.pairH[st.op]
        npairs = length(tr.sds[tr.prm.axes[seg.axis].a].ops[st.op].pairs)
        act = seg.v * npairs
        j = 2 * (st.sub - 1)
        id0, id1 = tr.idph[j+1], tr.idph[j+2]
        @inbounds for x in 0:length(buf)-1
            kk = x >> 1
            hi = (x & 1) == 1
            if kk >= act
                buf[x+1] = hi ? id1 : id0
            elseif isH
                buf[x+1] = tr.oneph
            else
                ph = axp.pair[st.op][kk % npairs + 1]
                buf[x+1] = hi ? ph[j+2] : ph[j+1]
            end
        end
    end
    return true
end

# --- applying the layers -------------------------------------------------------

mutable struct Work{L}
    tmp::Vector{GC{L}}
    ptab::Vector{Vector{Int32}}       # per chunk
    phtab::Vector{Vector{GC{L}}}      # per chunk
    bphase::Vector{Vector{GC{L}}}     # per block
end

function Work(tr::Transform{L}) where {L}
    N = 1 << tr.prm.k
    cb = [chunk_bits(tr, c) for c in tr.chunks]
    Work{L}(Vector{GC{L}}(undef, N),
            [Vector{Int32}(undef, 1 << b) for (b, _) in cb],
            [Vector{GC{L}}(undef, 1 << b) for (b, _) in cb],
            [Vector{GC{L}}(undef, 1 << bp.bits) for bp in tr.blocks])
end

function chunk_bits(tr::Transform, c::UnitRange{Int})
    lo = tr.blocks[first(c)].off
    hi = tr.blocks[last(c)].off + tr.blocks[last(c)].bits
    return hi - lo, lo
end

@inline step_at(bp::BlockProg, t::Int) = t <= length(bp.steps) ? (@inbounds bp.steps[t]) : nothing

# Chunk tables for global step t: permutation (or nothing) and phase (or
# nothing) per chunk.
function chunk_tables!(w::Work{L}, tr::Transform{L}, t::Int, P::Int, L2) where {L}
    anyperm = false; anyph = false
    hasperm = falses(length(tr.chunks)); hasph = falses(length(tr.chunks))
    for (ci, c) in enumerate(tr.chunks)
        cbits, clo = chunk_bits(tr, c)
        pt = w.ptab[ci]; ft = w.phtab[ci]
        for bi in c
            st = step_at(tr.blocks[bi], t)
            st === nothing && continue
            hasperm[ci] |= st.perm != 0
            hasph[ci] |= st.kind != 0
        end
        if hasperm[ci]
            @inbounds for x in 0:(1 << cbits)-1
                y = 0
                for bi in c
                    bp = tr.blocks[bi]
                    sh = bp.off - clo
                    fld = (x >> sh) & ((1 << bp.bits) - 1)
                    st = step_at(bp, t)
                    if st !== nothing && st.perm != 0
                        fld = Int(bp.perms[st.perm][fld+1])
                    end
                    y |= fld << sh
                end
                pt[x+1] = Int32(y)
            end
        end
        if hasph[ci]
            used = Int[]
            for bi in c
                st = step_at(tr.blocks[bi], t)
                (st !== nothing && block_phase!(w.bphase[bi], tr, tr.blocks[bi], st)) && push!(used, bi)
            end
            @inbounds for x in 0:(1 << cbits)-1
                z = tr.oneph
                first_ = true
                for bi in used
                    bp = tr.blocks[bi]
                    fld = (x >> (bp.off - clo)) & ((1 << bp.bits) - 1)
                    f = w.bphase[bi][fld+1]
                    z = first_ ? f : mul_trunc(z, f, P, L2)
                    first_ = false
                end
                ft[x+1] = z
            end
        end
    end
    return hasperm, hasph
end

# Normalized Walsh transform on the given address bits: exact butterflies,
# then one scaling by 2^(-D/2) (an exact shift for even D, otherwise a
# product with 2^(-1/2) rounded to P bits) truncated once.
function walsh_bits!(x::Vector{GC{L}}, bits::Vector{Int}, P::Int, s2::FW{L}, L2, rc=nothing) where {L}
    D = length(bits)
    D == 0 && return x
    N = length(x)
    if engages(rc, D)
        # the template recursion on the exact numerators (integers in, integers out)
        re = [Rational{BigInt}(BigInt(z.re)) for z in x]
        im = [Rational{BigInt}(BigInt(z.im)) for z in x]
        walsh_selected!(re, bits, rc); walsh_selected!(im, bits, rc)
        @inbounds for i in 1:N
            x[i] = GC{L}(FW{L}(numerator(re[i])), FW{L}(numerator(im[i])))
        end
    else
        for bit in bits
            st = 1 << bit
            @inbounds for i in 0:N-1
                (i & st) == 0 || continue
                u = x[i+1]; v = x[i+st+1]
                x[i+1] = u + v
                x[i+st+1] = u - v
            end
        end
    end
    if iseven(D)
        sh = D ÷ 2
        @inbounds for i in 1:N
            x[i] = trunc_shr(x[i], sh)
        end
    else
        sh = (D - 1) ÷ 2
        @inbounds for i in 1:N
            x[i] = mul_trunc(x[i], s2, P + sh, L2)
        end
    end
    return x
end

function walsh_bits_at(tr::Transform, t::Int)
    bits = Int[]
    for bp in tr.blocks
        st = step_at(bp, t)
        st !== nothing && st.walsh && push!(bits, bp.off)
    end
    return bits
end

# x ← U x (adjoint = false) or U^* x.
function transform!(x::Vector{GC{L}}, tr::Transform{L}, w::Work{L}; adjoint::Bool=false) where {L}
    P = tr.P
    L2 = GC{2L + 1}
    N = length(x)
    nch = length(tr.chunks)
    cb = [chunk_bits(tr, c) for c in tr.chunks]
    lomask = (1 << cb[1][1]) - 1
    lob = cb[1][1]
    for t in (adjoint ? (tr.nsteps:-1:1) : (1:tr.nsteps))
        hasperm, hasph = chunk_tables!(w, tr, t, P, L2)
        bits = walsh_bits_at(tr, t)
        adjoint && walsh_bits!(x, bits, P, tr.invsqrt2, L2, tr.rc)
        if !adjoint && any(hasperm)
            apply_perm!(x, w, hasperm, nch, lob, lomask, false)
        end
        if any(hasph)
            @inbounds for i in 0:N-1
                lo = i & lomask
                z = hasph[1] ? w.phtab[1][lo+1] : tr.oneph
                if nch == 2 && hasph[2]
                    f = w.phtab[2][(i >> lob)+1]
                    z = hasph[1] ? mul_trunc(z, f, P, L2) : f
                end
                adjoint && (z = conj(z))
                x[i+1] = mul_trunc(x[i+1], z, P, L2)
            end
        end
        if adjoint && any(hasperm)
            apply_perm!(x, w, hasperm, nch, lob, lomask, true)
        end
        adjoint || walsh_bits!(x, bits, P, tr.invsqrt2, L2, tr.rc)
    end
    return x
end

@inline function dest_index(w::Work, hasperm, nch::Int, lob::Int, lomask::Int, i::Int)
    lo = i & lomask
    d = hasperm[1] ? Int(@inbounds w.ptab[1][lo+1]) : lo
    if nch == 2
        hi = i >> lob
        d |= (hasperm[2] ? Int(@inbounds w.ptab[2][hi+1]) : hi) << lob
    end
    return d
end

function apply_perm!(x::Vector{GC{L}}, w::Work{L}, hasperm, nch, lob, lomask, inverse::Bool) where {L}
    y = w.tmp
    @inbounds for i in 0:length(x)-1
        d = dest_index(w, hasperm, nch, lob, lomask, i)
        if inverse
            y[i+1] = x[d+1]
        else
            y[d+1] = x[i+1]
        end
    end
    copyto!(x, y)
    return x
end
