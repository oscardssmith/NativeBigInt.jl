# Tests for the sub-n-log-n multiplier (src/belownlogn/), layer by layer:
# exact arithmetic, the finite networks and their labels, the frame engine
# and simultaneous butterfly layer, synthetic transforms and ring products,
# Gaussian resampling, and the end-to-end product against Base.BigInt.

const BN = NativeBigInt.BelowNLogN
using .BN: FW, GC, tobig, mul_wide, mul_trunc, trunc_shr, round_shr, magbits, fits, resize, mul_i, mul_ipow,
    F2Space, f2zero_space, f2line, f2unit, f2full_space, f2span, f2dot, f2weight, f2project, f2perp_in,
    f2orthonormal_basis, f2nondegenerate,
    motif_counts, motif_deficit, motif_exponent, PAPER_NETWORK, motif_network, complex_motif_network, run_scalar!, network_edges,
    edge_residual, residual_rank_sum,
    LinearNetwork, Gate, Update, COEF_ONE, COEF_MINUS, LayerCtx, paper_layer_ctx, guard_bits,
    stop_width, STOP_BETA, GUARD_C1, GUARD_C0, guard_c0, path_bounds, GUARD_RHO, GUARD_THETA,
    mpow_rho_floor, bulk_range, aux_central_ranks,
    LOGRAM_EPS, LOGRAM_SIGMA, LOGRAM_LAMBDA, LOGRAM_LAMBDA_P, LOGRAM_KAPPA,
    frame_change!, c_group!, c_kernels!, butterfly_layer!,
    SynthPlan, synth_forward!, synth_convolution!, ring_product!, RingWork, rotate_record!,
    AxisMaps, Box, ChirpData, source_transform!, source_transform_plus!,
    Params, MulPlan, multiply!, mul_belownlogn, mul_limbs!

const CQ = Complex{Rational{BigInt}}

@testset "fixed-width Gaussian dyadics" begin
    rng = MersenneTwister(1)
    for L in (1, 2, 3, 5)
        W = FW{L}
        rb(bits) = (x = rand(rng, big(0):(big(2)^bits-1)); rand(rng, Bool) ? -x : x)
        for _ in 1:100
            a = rb(64L - 2); b = rb(64L - 2)
            A, B = W(a), W(b)
            @test BigInt(A) == a && BigInt(B) == b
            @test BigInt(A + B) == a + b
            @test BigInt(A - B) == a - b
            @test BigInt(-A) == -a
            k = rand(rng, 0:64L-1)
            @test BigInt(A >> k) == a >> k
            @test BigInt(trunc_shr(A, k)) == div(a, big(2)^k)
            @test k == 0 || BigInt(round_shr(A, k)) == fld(a + big(2)^k ÷ 2, big(2)^k)
            s = rand(rng, 0:30)
            @test BigInt(W(a >> s) << s) == (a >> s) << s
            @test cmp(A, B) == cmp(a, b)
            @test BigInt(mul_wide(FW{2L + 1}, A, B)) == a * b
            @test magbits(A) == (a == 0 ? 0 : ndigits(abs(a), base=2))
            @test fits(A, 64L - 1)
            @test BigInt(resize(FW{L + 2}, A)) == a
        end
        p = 64L - 40
        for _ in 1:30
            za = GC{L}(rb(p), rb(p)); zb = GC{L}(rb(p), rb(p))
            (ar, ai) = tobig(za); (br, bi) = tobig(zb)
            w = mul_trunc(za, zb, p, GC{2L + 1})
            @test tobig(w) == (div(ar * br - ai * bi, big(2)^p), div(ar * bi + ai * br, big(2)^p))
            @test tobig(mul_i(za)) == (-ai, ar)
            @test tobig(mul_ipow(za, 3)) == (ai, -ar)
        end
    end
end

@testset "finite networks: counts and the exchange lemma" begin
    # the paper's constants at h = 100
    cb = motif_counts(100, :bit); cc = motif_counts(100, :complex)
    @test cb.v == 161700 && cb.N == 4227952113000000 && cb.I == 78440670000 && cb.m == 1000000
    @test cb.z == 13968 && cc.z == 147731
    @test cb.W == big"177176569091445000000"
    @test cc.W == big"1873807244643542670000"
    @test cb.s == big"177176569088785861287000000"
    @test cc.s == big"1873807244636671267308000000"
    @test motif_deficit(cb) == 339 // 22587335000000
    @test motif_deficit(cc) == 73 // 19906842167500
    @test cb.L // cb.N == 100 // 539 && cc.L // cc.N == 101 // 539
    # Colkitt's constants at h = 46 (patch h46-nonadjacent-78)
    cb = motif_counts(46, :bit); cc = motif_counts(46, :complex)
    @test cb.v == 15180 && cb.N == 3497963832000 && cb.I == 691297200 && cb.m == 97336
    @test cb.z == 2709 && cc.z == 12470
    @test cb.W == 28434979789999200
    @test cc.W == 130865855373752400
    @test cb.s == big"2767747192266968049600"
    @test cc.s == big"12737958894652805035200"
    @test motif_deficit(cb) == 9 // 43518487588
    @test motif_deficit(cc) == 7 // 22253827054
    @test cb.L // cb.N == 23 // 55 && cc.L // cc.N == 47 // 110
    # the rational certificate for τ = σ = 1 - a: both deficits exceed a·L, L > log m
    a = 9 // 500000000000; L = 5743 // 500
    @test log(cb.m) < L
    @test motif_deficit(cb) > a * L && motif_deficit(cc) > a * L
    @test motif_exponent(cc) < 1 - Float64(a)
    # the side-wire motif's best log-RAM size: h = 25 complex (constants as
    # printed in Colkitt's batched-23 patch, "an independently sized complex
    # network"); the layer itself uses the paired-cube network
    cc = motif_counts(25, :complex)
    @test PAPER_NETWORK isa BN.PairedCubeCounts && PAPER_NETWORK.m == 66
    @test cc.m == 15625 && cc.v == 2300 && cc.N == 12167000000
    @test cc.W == 58645352620000 && cc.L == 10315500000
    @test cc.s == 916333630984500000
    @test motif_deficit(cc) == 14 // 3464399375
    # unbatched σ = 1 - 418/10^12: η_c > a_c L with L = 966/100 > log m
    a_c = 418 // 10^12; Lc = 966 // 100
    @test log(big(cc.m)) < Lc && motif_deficit(cc) > a_c * Lc
    @test motif_exponent(cc) < 1 - Float64(a_c)
    # the auxiliary and central edge ranks, closed form against the explicit
    # networks (roles beyond the 2N data wires)
    for h in 3:4
        net = complex_motif_network(h)
        N = Int(motif_counts(h, :complex).N)
        hist = Dict{BigInt,BigInt}()
        for (w, from, to) in network_edges(net)
            (w > 2N && from != to) || continue
            r = abs(first(edge_residual(net, from, to)))
            r > 0 && (hist[r] = get(hist, r, big(0)) + 1)
        end
        @test hist == aux_central_ranks(motif_counts(h, :complex))
    end
    # h = 25 maximizes the complex saving η_c / log m
    sav(h) = (c = motif_counts(h, :complex); BigFloat(motif_deficit(c)) / log(BigFloat(c.m)))
    @test all(sav(25) > sav(h) for h in 22:60 if h != 25)
    # the smallest instance whose complex deficit is positive
    @test motif_deficit(motif_counts(21, :complex)) <= 0
    @test motif_deficit(motif_counts(22, :complex)) > 0
    # (X_a, Y_a) ↦ (-Y_a, X_a), scratch restored, for both constructions
    rng = MersenneTwister(7)
    for h in 3:4, kind in (:bit, :complex)
        net = motif_network(h, kind; labels=false)
        cnt = motif_counts(h, kind)
        @test net.W == cnt.W
        N = Int(cnt.N)
        if kind == :bit
            vals = rand(rng, Bool, net.W); orig = copy(vals)
            run_scalar!(vals, net)
            @test vals[1:N] == orig[N+1:2N] && vals[N+1:2N] == orig[1:N]
        else
            R = Complex{Rational{Int128}}
            vals = [R(rand(rng, -5:5) // rand(rng, 1:4), rand(rng, -5:5) // rand(rng, 1:4)) for _ in 1:net.W]
            orig = copy(vals)
            run_scalar!(vals, net)
            @test vals[1:N] == -orig[N+1:2N] && vals[N+1:2N] == orig[1:N]
        end
        @test vals[2N+1:end] == orig[2N+1:end]
    end
end

@testset "compressed complex network (side circuit)" begin
    # the side map: per target, +1/2 pieces partition the disjoint triples and
    # -1/2 pieces those meeting it in two points, every addition disjoint
    for h in (8, 10, 12)
        c = BN.SideCircuit(h)
        @test BN.side_map_exact(c)
        @test all(iszero(c.support[a[1]+1] & c.support[a[2]+1]) for a in (c.args[n+1] for n in c.active) if a !== nothing)
        # every injected piece leaves a point outside its target uncovered
        @test all(BN.covermask(c, node) | sum(1 << p for p in S) != (1 << h) - 1 for (S, node, _) in c.pieces)
        code = BN.compile_roles(c)
        @test code.roles == BN.side_roles(c)
    end
    @test (BN.SideCircuit(8).additions, length(BN.SideCircuit(8).pieces)) == (282, 584)
    # one invocation over Q with arbitrary scratch: y ← y + x forward,
    # x ← x - y inverse, scratch and center restored
    rng = MersenneTwister(28)
    c = BN.SideCircuit(8); code = BN.compile_roles(c)
    rq() = rand(rng, -9:9) // rand(rng, 1:5)
    x = Dict(t => rq() for t in c.triples); y = Dict(t => rq() for t in c.triples)
    side = [rq() for _ in 1:code.roles]; center = Dict(i => rq() for i in -1:c.h-1)
    x2, y2, side2, center2 = BN.simulate_invocation(c, code, x, y, side, center)
    @test x2 == x && all(y2[t] == y[t] + x[t] for t in c.triples)
    @test side2 == side && center2 == center
    x3, y3, side3, center3 = BN.simulate_invocation(c, code, x, y, side, center; inverse=true)
    @test y3 == y && all(x3[t] == x[t] - y[t] for t in c.triples)
    @test side3 == side && center3 == center
    # h = 28: the producer of PR #7 with PR #3's pair stars and splitting,
    # against the counts printed in Colkitt's batched-23 patch
    c28 = BN.SideCircuit(28)
    @test (c28.additions, length(c28.pieces), BN.side_roles(c28)) == (61022, 32816, 93838)
    @test BN.side_map_exact(c28)
    @test (BN.side_depth(c28), BN.side_fanin(c28)) == (23, 12)
    cc = BN.CompressedCounts(28, 93838, 23, 12)
    @test cc.W == 2085111546336 && cc.L == 26143580736 && cc.s == 45772350635112192
    @test BN.motif_deficit(cc) == 5 // 12693352
    @test BN.bulk_ranks(cc) == Dict(big(21896) => big(1007397164592), big(21168) => big(1007397164592))
end

@testset "paired-cube network (closed form)" begin
    pc = PAPER_NETWORK
    # per vertex: W_0 = 2v + R, rank mass m W_0 - 2v + 3ℓ with ℓ = h(h - 2), h = 22
    @test (pc.m, pc.v, pc.R, pc.W0) == (66, 1320, 9412, 12052)
    @test pc.v == 8 * binomial(11, 3)
    @test BN.rank_mass(pc) == 794112 && BN.deficit(pc) == 1320 == 2pc.v - 3 * 22 * 20
    @test maximum(keys(pc.children)) == 20 < pc.m     # no gauge corrections
    # |O(66, 2)| = 2^(2n-1) |Sp(2n-2, 2)|; |G| has 2145 bits
    @test pc.W == pc.G * pc.W0 && ndigits(pc.G, base=2) == 2145
    @test pc.G % big(2)^(65 + 32^2) == 0 && isodd(pc.G >> (65 + 32^2))
end

@testset "finite networks: labels and residuals" begin
    for h in 3:4
        net = complex_motif_network(h)
        cnt = motif_counts(h, :complex)
        total = 0
        dec = Int[]
        for (_, from, to) in network_edges(net)
            from == to && continue
            d, E = edge_residual(net, from, to)
            total += abs(d)
            d < 0 && push!(dec, d)
            if BN.f2dim(E) > 0 && h >= 4
                # orthonormal residual bases exist once a coordinate outside a
                # triple's support is available (h ≥ 4); at h = 3 the residual
                # P ⊗ t^⟂ is alternating
                ob = f2orthonormal_basis(E)
                @test length(ob) == BN.f2dim(E)
                @test all(f2dot(x, x) for x in ob)
                @test all(!f2dot(ob[i], ob[j]) for i in 1:length(ob) for j in i+1:length(ob))
                @test f2span(E.n, ob) == E
            end
        end
        @test total == cnt.s                               # Σ|Δdim| = W m - 2N + 2L
        @test all(==(-h), dec) && length(dec) == cnt.I * cnt.c  # only the central returns decrease
        @test all(f2nondegenerate, net.labels)
    end
end

# --- the array engine ---------------------------------------------------------------------------

# explicit frame C_U = 2^-m Hd^{⊗m} diag(i^{wt(P_U x)}) Hd^{⊗m}
function bn_hadamard(m)
    H = fill(CQ(1), 1, 1)
    for _ in 1:m
        H = [H H; H -H]
    end
    H
end
bn_bits(x, m) = BitVector([(x >> (k - 1)) & 1 == 1 for k in 1:m])
function bn_frame_matrix(U::F2Space)
    m = U.n; n = 1 << m
    H = bn_hadamard(m)
    D = zeros(CQ, n, n)
    for x in 0:n-1
        D[x+1, x+1] = CQ(im)^(f2weight(f2project(U, bn_bits(x, m))) % 4)
    end
    (H * D * H) .// (big(2)^m)
end
# O^{⊗f} on f columns in the engine's slot-major bit layout
function bn_column_tensor(O, m, f)
    n = 1 << (m * f)
    R = zeros(CQ, n, n)
    col(x, j) = (c = 0; for h in 1:m; ((x >> ((h - 1) * f + j)) & 1 == 1) && (c |= 1 << (h - 1)); end; c)
    for x in 0:n-1, y in 0:n-1
        v = CQ(1)
        for j in 0:f-1
            v *= O[col(x, j)+1, col(y, j)+1]
            iszero(v) && break
        end
        R[x+1, y+1] = v
    end
    R
end
bn_toq(z::GC, G) = CQ(BigInt(z.re) // big(2)^G, BigInt(z.im) // big(2)^G)

# A three-role miniature with the paper's label pattern: X: ⟨e1⟩ → F,
# Y: 0 → ⟨e1⟩^⟂, scratch Z: 0 → F, labels rising and falling along the
# wires so that inverse children and the endpoint corrections are exercised.
function bn_mini_network()
    m = 2
    L0 = f2zero_space(m); Le1 = f2line(f2unit(m, 1)); Le2 = f2line(f2unit(m, 2)); LF = f2full_space(m)
    X, Y, Z = 1, 2, 3
    g(lab, t, s, c) = Gate(lab, [Update(t, [(s, c)])])
    P, M = COEF_ONE, COEF_MINUS
    gates = [g(1, Y, Z, M), g(2, Z, X, P), g(4, Y, Z, P), g(4, Z, X, M),      # Y += X
             g(4, Z, Y, P), g(2, X, Z, M), g(2, Z, Y, M), g(4, X, Z, P),      # X -= Y
             g(4, Y, Z, M), g(4, Z, X, P), g(3, Y, Z, P), g(4, Z, X, M)]      # Y += X
    LinearNetwork(:complex, 3, m, [L0, Le1, Le2, LF], [2, 1, 1], [4, 3, 4], gates, [2, 1, 3], [1, -1, 1],
                  [[1], Int[], Int[]], [Int[], [1], Int[]], [0, 1, 0], ["X", "Y", "Z"])
end
# The same schedule on F_2^3, with Y ending at ⟨e1⟩^⟂ = ⟨e2, e3⟩: its edges
# have residual ranks 1, 2 and 3 < m, so whole-residual children of width
# 2f and mixed widths are exercised.
function bn_mini_network3()
    m = 3
    L0 = f2zero_space(m); Le1 = f2line(f2unit(m, 1)); LF = f2full_space(m)
    Le23 = f2span(m, [f2unit(m, 2), f2unit(m, 3)])
    net2 = bn_mini_network()
    LinearNetwork(:complex, 3, m, [L0, Le1, Le23, LF], net2.src_label, net2.snk_label, net2.gates,
                  net2.rho, net2.route_sign, net2.pre_z, net2.post_z, net2.post_ipow, net2.names)
end

@testset "frame engine and simultaneous layer" begin
    net = bn_mini_network()
    R = Complex{Rational{Int128}}
    vals = [R(1 // 2, 3), R(-2, 1 // 4), R(5 // 3, -7)]
    run_scalar!(vals, net)
    @test vals == [R(2, -1 // 4), R(1 // 2, 3), R(5 // 3, -7)]
    rng = MersenneTwister(3)
    Lt = 2
    ctx = LayerCtx(net, 4, 40; leaf=1)
    # every edge type: C_V C_U^-1 tensored over f columns
    for (from, to) in [(1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (4, 2), (3, 4), (4, 3), (1, 3), (3, 1)], f in 1:2
        m = 2; e = m * f; G = 2e + 2
        O = bn_column_tensor(bn_frame_matrix(net.labels[to]) * inv(bn_frame_matrix(net.labels[from])), m, f)
        Rr = 3; blk = 1 << e
        S = [GC{Lt}(FW{Lt}(rand(rng, -50:50)) << G, FW{Lt}(rand(rng, -50:50)) << G) for _ in 1:Rr*blk]
        ref = [bn_toq(z, G) for z in S]
        frame_change!(S, Rr, e, f, from, to, ctx)
        for g in 0:Rr-1
            @test O * ref[g*blk+1:(g+1)*blk] == [bn_toq(z, G) for z in S[g*blk+1:(g+1)*blk]]
        end
    end
    # the whole network: C^{⊗e} on every role, rows not a multiple of W
    for f in 1:2
        e = 2f; G = 40; Rr = 5
        S = [GC{Lt}(FW{Lt}(rand(rng, -50:50)) << G, FW{Lt}(rand(rng, -50:50)) << G) for _ in 1:Rr*(1<<e)]
        ref = copy(S); c_kernels!(ref, 0:e-1)
        c_group!(S, Rr, e, ctx)
        @test S == ref
    end
    # the normalized layer against exact H_0^{⊗D} with one truncation
    function h0_exact(A::Vector{CQ}, selbits)
        B = copy(A)
        for b in selbits
            step = 1 << b
            for base in 0:2step:length(B)-1, i in base+1:base+step
                u, v = B[i], B[i+step]
                B[i] = (u + v) // 2; B[i+step] = (u - v) // 2
            end
        end
        B
    end
    truncq(q::Rational, p) = div(numerator(q) * big(2)^p, denominator(q))
    p = 40
    # the m = 3 network with whole-residual children forced on rank-2 edges:
    # every edge type against explicit frames, then the whole network on
    # e = 3f and on leftover widths e = 3f + r
    net3 = bn_mini_network3()
    ctx3 = LayerCtx(net3, 4, 40; leaf=1, bulk=(2, 2))
    @test BN.isbulk(ctx3, 2) && !BN.isbulk(ctx3, 1) && !BN.isbulk(ctx3, 3)
    # widths from the guard: G fractional bits, as many again for magnitude
    for (from, to) in [(1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (4, 2), (3, 4), (4, 3), (1, 3), (3, 1)], f in 1:2
        m = 3; e = m * f; G = guard_bits(ctx3, e); L3 = cld(2G + 16, 64)
        O = bn_column_tensor(bn_frame_matrix(net3.labels[to]) * inv(bn_frame_matrix(net3.labels[from])), m, f)
        Rr = 2; blk = 1 << e
        S = [GC{L3}(FW{L3}(rand(rng, -50:50)) << G, FW{L3}(rand(rng, -50:50)) << G) for _ in 1:Rr*blk]
        ref = [bn_toq(z, G) for z in S]
        frame_change!(S, Rr, e, f, from, to, ctx3)
        for g in 0:Rr-1
            @test O * ref[g*blk+1:(g+1)*blk] == [bn_toq(z, G) for z in S[g*blk+1:(g+1)*blk]]
        end
    end
    for bulk in ((2, 2), (4, 3)), e in (3, 4, 5, 6, 7)
        c3 = LayerCtx(net3, 4, 40; leaf=1, bulk)
        G = guard_bits(c3, e); L3 = cld(2G + 16, 64); Rr = 3
        S = [GC{L3}(FW{L3}(rand(rng, -50:50)) << G, FW{L3}(rand(rng, -50:50)) << G) for _ in 1:Rr*(1<<e)]
        ref = copy(S); c_kernels!(ref, 0:e-1)
        c_group!(S, Rr, e, c3)
        @test S == ref
    end
    # every selected bit goes to the network as one group (no row
    # reservation, mixed widths): 10 bits down to f = 1, then 12 bits stopped at 2
    for (ctx2, nb, sel) in [(LayerCtx(net, 8, p; leaf=1), 12, collect(0:9)),
                             (LayerCtx(net, 8, p; leaf=2), 14, [0, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 1]),
                             (LayerCtx(net3, 8, p; leaf=1, bulk=(2, 2)), 12, collect(0:10)),
                             (paper_layer_ctx(8, p), 10, [1, 3, 4, 6, 8])]            # the paper's constants: individual kernels
        A = [GC{Lt}(FW{Lt}(rand(rng, -(big(2)^p):big(2)^p) >> 1), FW{Lt}(rand(rng, -(big(2)^p):big(2)^p) >> 1)) for _ in 1:(1<<nb)]
        Aq = [CQ(BigInt(z.re) // big(2)^p, BigInt(z.im) // big(2)^p) for z in A]
        butterfly_layer!(A, sel, ctx2)
        exact = h0_exact(Aq, sel)
        @test all(tobig(A[i]) == (truncq(real(exact[i]), p), truncq(imag(exact[i]), p)) for i in eachindex(A))
    end
    # stopping at e < d^β, β = 1/1000: e^1000 ≥ d
    @test STOP_BETA == 1 // 1000
    @test stop_width(1) == 1
    @test all(stop_width(d) == 2 for d in (2, 3, 1000, typemax(Int)))
    @test stop_width(big(2)^1000) == 2 && stop_width(big(2)^1000 + 1) == 3
    @test paper_layer_ctx(8, p).leaf == 2
    # the path-wise guard: closed form q = m + 6h, E = 24(T + 2) + 4q + 4
    c25 = motif_counts(25, :complex)
    @test path_bounds(c25) == (15775, 118352)              # T = v = 2300
    # the dynamic program over the explicit networks stays within the closed form
    for h in 3:4
        q, E = path_bounds(complex_motif_network(h))
        qc, Ec = path_bounds(motif_counts(h, :complex))
        @test 0 < q <= qc && 0 < E <= Ec
    end
    @test all(>(0), path_bounds(net))
    # bulk ranks: 2a > q and (q - a)/M + (1 - t)^(6/5) bound ≤ θ̄, M = ⌊m^(6/5)⌋
    M = mpow_rho_floor(c25.m)
    @test M == 107791 && M^5 <= big(c25.m)^6 < (M + 1)^5
    @test bulk_range(15775, c25.m) == (7888, 15602)
    @test BN.bulk_path_moment_ok(15602, 15775, c25.m, M) && !BN.bulk_path_moment_ok(15603, 15775, c25.m, M)
    lo2, hi2 = bulk_range(first(path_bounds(net)), 2)
    @test lo2 > hi2                                         # nothing batched at m = 2
    # the path-wise guard: C_1 = ρ = 6/5, C_0 = ⌈(E + 8m)/((1 - θ̄) M)⌉ + 10
    @test GUARD_RHO == 6 // 5 && GUARD_THETA == 9999 // 10000
    @test 15775 // M <= GUARD_THETA
    @test guard_c0(c25) == 22587
    c28 = BN.CompressedCounts(28, 93838, 23, 12)
    @test path_bounds(c28) == (22120, 110018)
    @test bulk_range(22120, c28.m) == (11061, 21928)
    @test guard_c0(c28) == 17632
    # the layer's network (paired cubes) uses its semantic guard: C_1 = 1 and
    # the certificate's C_0 ≤ 2^210000
    @test GUARD_C1 == 1 && GUARD_C0 == big(2)^210000
end

@testset "log-RAM exponent certificate" begin
    ε, σ, λ, λp, κ = LOGRAM_EPS, LOGRAM_SIGMA, LOGRAM_LAMBDA, LOGRAM_LAMBDA_P, LOGRAM_KAPPA
    β = STOP_BETA
    # side conditions
    r = BN.LOGRAM_R
    @test ε == 99 // 100 && r == 1 // 200
    @test ε * GUARD_C1 < 1                 # guard: Δ = o(p)
    @test ε + r < 1                        # γ = o(b) and u d ≤ p
    @test ε > (1 - r) / 2                  # cells longer than 4w
    @test 0 < r && 0 < β < 1
    # The complex time exponent with whole-residual children:
    # Ξ(σ) = Σ w_i (m/r_i)^(1-σ) ≤ Σ w_i / (1 - (1-σ) ℓ_i) < 1 with rational
    # ℓ_i ≥ log(m/r_i), from e^x ≤ 1/(1-x).  The layer's paired-cube network
    # at σ = 1 - 7002/10^7 (every residual one child), and for the record the
    # compressed h = 28 network at 1 - 728/10^9 (bulk: the bank joins and
    # stage-2 exits) and the side-wire h = 25 network at 1 - 135/10^10.
    @test 1 - σ == 7002 // 10^7
    pc = PAPER_NETWORK
    setprecision(BigFloat, 512) do
        upr(x) = rationalize(BigInt, x; tol=big(2)^-420) + big(1) // big(2)^400
        bound = big(0) // 1
        for (r, k) in pc.children
            ℓ = upr(log(BigFloat(pc.m) / r)); @test ℓ > log(BigFloat(pc.m) / r)
            bound += k * r // (pc.W0 * pc.m) / (1 - (1 - σ) * ℓ)
        end
        @test bound < 1
        @test 1 - bound > 10^-10
    end
    c25 = motif_counts(25, :complex)
    c28 = BN.CompressedCounts(28, 93838, 23, 12)
    for (c, ranks, a, classes, gap) in ((c28, BN.bulk_ranks(c28), 728 // 10^9, [21168, 21896], 10^-10),
                                        (c25, aux_central_ranks(c25), 135 // 10^10, [14977, 15000, 15600], 10^-11))
        lo, hi = bulk_range(first(path_bounds(c)), c.m)
        bulk = [(r, k) for (r, k) in ranks if lo <= r <= hi]
        @test sort(first.(bulk)) == classes
        S = c.s - sum(r * k for (r, k) in bulk)
        @test S > 0
        setprecision(BigFloat, 512) do
            upr(x) = rationalize(BigInt, x; tol=big(2)^-420) + big(1) // big(2)^400
            ℓ0 = upr(log(BigFloat(c.m))); @test ℓ0 > log(BigFloat(c.m))
            Wm = c.W * c.m
            bound = S // Wm / (1 - a * ℓ0)
            for (r, k) in bulk
                ℓ = upr(log(BigFloat(c.m) / r)); @test ℓ > log(BigFloat(c.m) / r)
                bound += k * r // Wm / (1 - a * ℓ)
            end
            @test bound < 1
            @test 1 - bound > gap
        end
    end
    # layer exponents: node overhead O(1) words, so σ < λ < λ' and the leaves
    @test σ < λ < λp < 1
    @test σ + β * (1 - σ) < λp
    # margins of the remaining rows (Gaussian expansion, chirps and the
    # phase-cell compression at 1 - ε and r, packed products at ε), all
    # above κ; the butterflies bind
    g = (ε * (1 - λp), 1 - ε, r, ε)
    @test all(>(κ), g)
    @test minimum(g) == g[1] == 692406 // 10^9
    @test g[1] - κ == 6 // 10^9
    @test 1 // 2^11 < κ < 1 // 2^10
end

# --- synthetic transforms ----------------------------------------------------------------------

function bn_polymul_neg(f::Vector{CQ}, g::Vector{CQ})
    r = length(f); h = zeros(CQ, r)
    for i in 1:r, j in 1:r
        k = i + j - 2
        k < r ? (h[k+1] += f[i] * g[j]) : (h[k-r+1] -= f[i] * g[j])
    end
    h
end
function bn_ypow(f::Vector{CQ}, E)
    r = length(f); E = mod(E, 2r); e, s = divrem(E, r); h = zeros(CQ, r)
    for k in 0:r-1
        t = k + s; z = f[k+1]
        t >= r && (t -= r; z = -z)
        isodd(e) && (z = -z)
        h[t+1] = z
    end
    h
end

@testset "synthetic transforms and ring products" begin
    rng = MersenneTwister(11)
    p = 40; L = 2
    randgrid() = GC{L}(FW{L}(rand(rng, -(big(2)^p):big(2)^p) >> 1), FW{L}(rand(rng, -(big(2)^p):big(2)^p) >> 1))
    toq(z) = CQ(BigInt(z.re) // big(2)^p, BigInt(z.im) // big(2)^p)
    truncq(q::Rational) = div(numerator(q) * big(2)^p, denominator(q))
    ctx = paper_layer_ctx(4, p)
    for _ in 1:10
        r = 8
        A = [randgrid() for _ in 1:r]; E = rand(rng, -40:40)
        ref = bn_ypow([toq(z) for z in A], E)
        rotate_record!(A, 0, r, E, similar(A))
        @test [toq(z) for z in A] == ref
    end
    for r in (2, 4, 16)
        pl = SynthPlan(r, Int[], p, ctx); wk = RingWork(pl)
        for _ in 1:5
            f = [randgrid() for _ in 1:r]; g = [randgrid() for _ in 1:r]; out = similar(f)
            ring_product!(out, 0, f, 0, g, 0, pl, wk)
            ref = bn_polymul_neg([toq(z) for z in f], [toq(z) for z in g]) ./ r
            @test all(tobig(out[k]) == (truncq(real(ref[k])), truncq(imag(ref[k]))) for k in 1:r)
        end
    end
    # normalized convolution (f * g)/(r M) over the cyclic axes with negacyclic records
    for (r, axes) in [(4, [2]), (4, [1, 2]), (8, [3, 2]), (2, [1, 1])]
        pl = SynthPlan(r, axes, p, ctx)
        n = pl.M * r
        A = [randgrid() for _ in 1:n]; g = [randgrid() for _ in 1:n]
        Aq = [toq(z) for z in A]; gq = [toq(z) for z in g]
        D = length(axes); ts = [1 << a for a in axes]; strides = [prod(ts[i+1:end]; init=1) for i in 1:D]
        conv = zeros(CQ, n)
        for j1 in 0:pl.M-1, j2 in 0:pl.M-1
            j = 0
            for i in 1:D
                j += (((j1 ÷ strides[i]) % ts[i] + (j2 ÷ strides[i]) % ts[i]) % ts[i]) * strides[i]
            end
            conv[j*r+1:(j+1)*r] .+= bn_polymul_neg(Aq[j1*r+1:(j1+1)*r], gq[j2*r+1:(j2+1)*r])
        end
        conv ./= (r * pl.M)
        got = copy(A); synth_convolution!(got, g, pl)
        err = maximum(max(abs(real(toq(got[i]) - conv[i])), abs(imag(toq(got[i]) - conv[i]))) for i in 1:n)
        @test err < sqrt(2) * pl.M * (3pl.ell + 1) * 2.0^-p     # Proposition on synthetic convolution
    end
end

# --- resampling -----------------------------------------------------------------------------------

# (R F_s u)_j = (F_s u)_{t j mod s} along each axis, in BigFloat
function bn_direct_RF(u::Vector{Complex{BigFloat}}, t::Vector{Int}, s::Vector{Int}, sgn)
    d = length(t); strides = [prod(t[i+1:end]; init=1) for i in 1:d]
    out = copy(u)
    for i in 1:d
        new = zeros(Complex{BigFloat}, length(u))
        for idx in 0:length(u)-1
            ji = (idx ÷ strides[i]) % t[i]
            ji < s[i] || continue
            base = idx - ji * strides[i]
            freq = mod(t[i] * ji, s[i])
            acc = zero(Complex{BigFloat})
            for k in 0:s[i]-1
                acc += out[base+k*strides[i]+1] * exp(sgn * 2 * BigFloat(pi) * im * freq * k / s[i])
            end
            new[idx+1] = acc / s[i]
        end
        out = new
    end
    out
end

@testset "Gaussian maps by chirped correlation" begin
    rng = MersenneTwister(55)
    p = 160; L = 3
    for (s, t, α) in [(53, 64, 4), (113, 128, 4), (61, 64, 5)]
        ax = AxisMaps{L}(s, t, p, α)
        σ = big(t) // s
        u = [GC{L}(FW{L}(rand(rng, -(big(2)^(p-2)):big(2)^(p-2))), FW{L}(rand(rng, -(big(2)^(p-2)):big(2)^(p-2)))) for _ in 1:s]
        setprecision(BigFloat, 3p) do
            π_ = BigFloat(pi)
            toC(z) = Complex{BigFloat}(BigFloat(tobig(z)[1]) / big(2)^p, BigFloat(tobig(z)[2]) / big(2)^p)
            uc = toC.(u)
            # S' u = (2α)^-1 Σ_{j ∈ Z} e^{-π(σj - k)²/(σα)²} u_{j mod s}, summed far past the window
            out = similar(u, t); BN.expand_line!(out, u, ax)
            err = maximum(0:t-1) do k
                ref = sum(exp(-π_ * BigFloat(σ * j - k)^2 / BigFloat(σ * α)^2) * uc[mod(j, s)+1]
                          for j in fld(k * s, t)-40α:fld(k * s, t)+40α) / (2α)
                abs(toC(out[k+1]) - ref)
            end
            @test err * big(2)^p < 4
            # compression: D 2^(-2α²) N⁻¹ 2^(-j) C, N_{ℓ,j} = Σ e^{-πα²((σ(j-ℓ) + β_ℓ)² - β_j²)}
            β(j) = BigFloat(ax.v[mod(j, s)+1]) / s
            N = [sum(exp(-π_ * α^2 * ((BigFloat(σ) * (j - ℓ + k * s) + β(ℓ))^2 - β(j)^2))
                     for k in -2:2 if abs(j - ℓ + k * s) <= 40; init=zero(BigFloat)) for ℓ in 0:s-1, j in 0:s-1]
            ut = [GC{L}(FW{L}(rand(rng, -(big(2)^(p-2)):big(2)^(p-2))), FW{L}(rand(rng, -(big(2)^(p-2)):big(2)^(p-2)))) for _ in 1:t]
            out = similar(ut, s); BN.compress_line!(out, ut, ax)
            y = N \ [toC(ut[ax.q[j+1]+1]) for j in 0:s-1]
            err = maximum(0:s-1) do j
                ref = exp(π_ * α^2 * β(j)^2) / big(2)^(2α^2) * y[j+1] / big(2)^ax.jn
                abs(toC(out[j+1]) - ref)
            end
            @test err * big(2)^p < 4
        end
    end
end

@testset "phase-cell Gaussian inverse" begin
    rng = MersenneTwister(77)
    # packed lower convolutions against the schoolbook sum
    for (m, bits) in ((1, 5), (7, 70), (20, 200))
        a = [rand(rng, -(big(2)^bits):big(2)^bits) for _ in 1:m]
        k = [rand(rng, -(big(2)^bits):big(2)^bits) for _ in 1:m]
        @test BN.lower_conv(a, k) == [sum(k[i-j+1] * a[j] for j in 1:i) for i in 1:m]
    end
    for (s, t, p, u, hasint) in ((61, 64, 101, 64, true), (29, 32, 101, 16, false))
        pc = BN.PhaseCells(s, t, p, u)
        P, w = pc.P, pc.w
        η = big(1) // big(2)^P
        @test any(!isempty, pc.interiors) == hasint
        # phase cells: maximal runs of constant q_j - j
        q = [fld(2t * j + s, 2s) for j in 0:s-1]
        @test all(allequal(q[j+1] - j for j in c) for c in pc.cells)
        @test all(q[first(c)+1] - first(c) != q[first(c)] - (first(c) - 1) for c in pc.cells[2:end])
        # H rebuilt from the tables: unit diagonal, within-cell similarity, gap ≥ 1/(8p)
        cellof = zeros(Int, s)
        for (ci, c) in enumerate(pc.cells), j in c
            cellof[j+1] = ci
        end
        H = zeros(Rational{BigInt}, s, s)
        for j in 0:s-1
            H[j+1, j+1] = 1
            for δ in -w:w
                δ == 0 && continue
                l = mod(j + δ, s)
                H[j+1, l+1] = 0 <= j + δ < s && cellof[j+1] == cellof[l+1] ?
                    pc.ahat[j+1] * pc.Ghat[abs(δ)+1] // (pc.ahat[l+1] << P) : pc.cross[(j, δ)] // (big(1) << P)
            end
        end
        @test all(1 - sum(abs(H[j, l]) for l in 1:s if l != j) >= 1 // (8p) for j in 1:s)
        # Gohberg–Semencul: (L(x)L(x)ᵀ - L(z)L(z)ᵀ)/x_0 = G⁻¹ exactly
        for m in keys(pc.gs)
            G = [abs(i - k) <= w ? pc.Ghat[abs(i-k)+1] // (big(1) << P) : big(0) // 1 for i in 1:m, k in 1:m]
            Gi = inv(G)
            x = Gi[:, 1]; z = [i == 1 ? x[1] * 0 : x[m-i+2] for i in 1:m]
            Lt(v) = [i >= k ? v[i-k+1] : zero(v[1]) for i in 1:m, k in 1:m]
            @test (Lt(x) * Lt(x)' - Lt(z) * Lt(z)') / x[1] == Gi
        end
        setprecision(BigFloat, P + 128) do
            π_ = BigFloat(pi)
            σ = BigFloat(t) / s
            β(j) = BigFloat(t * j - s * q[mod(j, s)+1] - s * t * fld(j, s)) / s
            N = [sum(exp(-π_ * u * ((σ * (l - j + k * s) + β(j))^2 - β(l)^2)) for k in -2:2 if abs(l - j + k * s) <= 40)
                 for j in 0:s-1, l in 0:s-1]
            R = big(2)^BN.phase_rbits(s, t, u)
            Δ = maximum(sum(abs(N[j, l] - H[j, l]) for l in 1:s) for j in 1:s)
            @test Δ < 128p * R^2 * η + exp2(BigFloat(-46p))
            # ‖x̂ - H⁻¹b‖ ≤ ‖H⁻¹‖ ‖H x̂ - b‖ with ‖H⁻¹‖ ≤ 8p (the gap), the residual exact;
            # ‖H⁻¹ - N⁻¹‖ ≤ ‖H⁻¹‖ Δ ‖N⁻¹‖ ≤ 2(8p)²Δ
            bound_H = 1024 * big(p)^2 * 512p * R * η + 512 * big(p)^2 * big(2)^60 * big(p)^20 * η + 2048 * big(p)^4 * η
            for _ in 1:3
                b = [rand(rng, -(big(1) << P):(big(1) << P)) for _ in 1:s]
                x = BN.phase_solve(pc, b)
                res = maximum(abs, H * (x .// (big(1) << P)) - b .// (big(1) << P))
                @test 8p * res < bound_H
                @test 8p * res + 2 * (8p)^2 * Δ < exp2(BigFloat(-p - 10))
            end
        end
    end
    @test_throws ArgumentError BN.PhaseCells(29, 32, 100, 16)     # p > 100
    @test_throws ArgumentError BN.PhaseCells(29, 32, 101, 8)      # u ≥ ⌈log2(8p)⌉
    @test_throws ArgumentError BN.PhaseCells(23, 32, 400, 12)     # s > 2w + 1
end

@testset "Gaussian resampling with retained permutations" begin
    rng = MersenneTwister(5)
    for (t, s) in [([64], [53]), ([64, 64], [53, 47])]
        d = length(t); b = 12; p = 160; L = 3
        α = 4; γ = BN.resampling_gamma(d, α, p)
        setprecision(BigFloat, p + 40) do
            ctx = paper_layer_ctx(d, p)
            pl = SynthPlan(t[end], [trailing_zeros(x) for x in t[1:end-1]], p, ctx)
            box = Box(t, s)
            axes = [AxisMaps{L}(s[i], t[i], p, α) for i in 1:d]
            cd = ChirpData{L}(box, pl, p)
            x = [zero(GC{L}) for _ in 1:box.size]
            for idx in 0:box.size-1
                all(((idx ÷ box.strides[i]) % t[i]) < s[i] for i in 1:d) || continue
                x[idx+1] = GC{L}(FW{L}(rand(rng, -(big(2)^(p-2)):big(2)^(p-2))), FW{L}(rand(rng, -(big(2)^(p-2)):big(2)^(p-2))))
            end
            toC(z) = Complex{BigFloat}(BigFloat(tobig(z)[1]) / big(2)^p, BigFloat(tobig(z)[2]) / big(2)^p)
            xq = toC.(x)
            T = prod(t); Lg = log2(T)
            Es = big(2)^γ * (2d * p^2 + 8T * Lg)                 # the paper's source error E_s
            for (sgn, f!) in ((-1, source_transform!), (+1, source_transform_plus!))
                ref = bn_direct_RF(xq, t, s, sgn)
                y = copy(x); f!(y, box, axes, cd, γ)
                err = maximum(abs(toC(y[i]) - ref[i]) for i in eachindex(y))
                @test err * big(2)^p < Es
            end
        end
    end
end

# --- the multiplication ------------------------------------------------------------------------------

@testset "multiplication below n log n" begin
    rng = MersenneTwister(2)
    # d = ⌊b^(99/100)⌋, clamped to axes of length ≥ 64
    @test Params(2^40).d == 6
    @test Params(2^40).α > 0
    @test Params(1000).p >= 6 * Params(1000).b
    for n in [1, 2, 3, 5, 8, 13, 31, 64, 100, 257, 1000], d in (nothing, 2, 3)
        x = rand(rng, big(0):big(2)^n-1); y = rand(rng, big(0):big(2)^n-1)
        z = mul_belownlogn(NBig(x), NBig(y); d)
        @test BigInt(z) == x * y
    end
    # extreme digit patterns and signs
    for n in (7, 64, 129, 2000)
        for (x, y) in ((big(2)^n - 1, big(2)^n - 1), (big(2)^(n-1), big(2)^n - 1), (big(1), big(2)^n - 1))
            @test BigInt(mul_belownlogn(NBig(x), NBig(y))) == x * y
            @test BigInt(mul_belownlogn(NBig(-x), NBig(y))) == -x * y
        end
    end
    @test iszero(mul_belownlogn(NBig(0), NBig(12345)))
    # unequal lengths through the mpn entry
    for _ in 1:20
        m = rand(rng, 1:6); n = rand(rng, 1:m)
        a = rand(rng, big(2)^(64m-1):big(2)^(64m)-1); b = rand(rng, big(2)^(64n-1):big(2)^(64n)-1)
        A, B = NBig(a), NBig(b)
        r = Memory{UInt64}(undef, m + n)
        mul_limbs!(r, 0, A.limbs, 0, m, B.limbs, 0, n)
        @test BigInt(NativeBigInt.nbig_from_limbs(1, r, m + n)) == a * b
    end
    # differential sweep over random lengths
    for _ in 1:60
        n = rand(rng, 1:1500)
        x = rand(rng, big(0):big(2)^n-1); y = rand(rng, big(0):big(2)^n-1)
        @test BigInt(mul_belownlogn(NBig(x), NBig(y))) == x * y
    end
end

@testset "dispatch at the log-RAM cutoff" begin
    using NativeBigInt: belownlogn_b, above_belownlogn_cutoff
    using NativeBigInt.BelowNLogN: paper_dimension, pow_ge, Params, size_hypotheses_ok
    rng = MersenneTwister(0x46)
    # b = ⌈log2(64m)⌉ for the m-limb input string, any Integer m
    @test belownlogn_b(1) == 6
    @test belownlogn_b(2) == 7
    @test belownlogn_b(3) == 8
    @test belownlogn_b(2^20) == 26
    @test belownlogn_b(2^20 + 1) == 27
    @test belownlogn_b(big(2)^1000) == 1006
    @test belownlogn_b(big(2)^1000 + 1) == 1007
    # d = ⌊b^(99/100)⌋, the exact 100th root of b^99
    @test LOGRAM_EPS == 99 // 100
    @test all(paper_dimension(b) == 1 for b in 1:2)
    @test paper_dimension(3) == 2                   # 3^99 ≥ 2^100
    @test paper_dimension(big(2)^2000) == big(2)^1980
    @test paper_dimension(big(2)^2000 - 1) == big(2)^1980 - 1
    for _ in 1:200
        b = rand(rng, 1:10^9)
        d = paper_dimension(b)
        @test big(d)^100 <= big(b)^99 < big(d + 1)^100
    end
    for _ in 1:20
        b = rand(rng, big(2)^500:big(2)^2000)
        d = paper_dimension(b)
        @test d^100 <= b^99 < (d + 1)^100
    end
    @test Params(2^20).d == 3                       # clamped to axes of length ≥ 64
    @test Params(2^20; d=3).d == 3
    # exact d^num ≥ k^den with the floor-log fast paths and the band
    for d in 1:120, num in 1:4, k in 1:6, den in 1:14
        @test pow_ge(d, num, k, den) == (big(d)^num >= big(k)^den)
    end
    @test pow_ge(big(6)^(10^6) , 9, 6, 9 * 10^6)          # band: exact powers decide
    @test !pow_ge(big(6)^(10^6) - 1, 9, 6, 9 * 10^6)
    # The size hypotheses above the threshold L = ⌊log2 b⌋ ≥ LOGRAM_CUTOFF_LOG2
    # (assembly.jl): each reduced inequality is checked at L and only gains
    # room as L grows.  x = log2 b ≥ L, ε = 99/100, d ≤ b^ε, u = α² ≤ b^(1/200).
    L = BN.LOGRAM_CUTOFF_LOG2
    ε = LOGRAM_EPS
    # the guard: C_0 b^ε ≤ b once (1 - ε) x ≥ log2 C_0
    @test GUARD_C1 == 1 && GUARD_C0 == big(2)^210000 && (1 - ε) * L >= 210000
    # the error chain: γ ≤ b^ε(2b^(1/200) + x + 10) ≤ b/2, i.e.
    # 2b^(ε+1/200) ≤ b/4 and b^ε(x + 10) ≤ b/4
    @test (1 - ε - 1 // 200) * L >= 3
    @test (1 - ε) * L >= Base.top_set_bit(L + 10) + 2
    # the phase-cell inverse: u ≥ b^(1/200)/4 ≥ ⌈log2(48b)⌉ ≥ ⌈log2(8p)⌉; cells
    # ≥ d ≥ b^ε/2 exceed 4w ≤ 84 b^((1 - 1/200)/2); axes s > 2^(ℓ-2) with
    # ℓ ≥ b^(1-ε)/2 exceed 2w + 1 ≤ 43 b^(1/2)
    @test L ÷ 200 - 2 >= Base.top_set_bit(L + 7)
    @test (ε - (1 - 1 // 200) / 2) * L >= 8
    @test big(2)^(L ÷ 100 - 1) - 2 >= L ÷ 2 + 6
    # the prime intervals, with X = log x ≥ 2^(XL), XL = L/100 - 2 (x ≥ 2^(ℓ-1)):
    # each term of 2E(x) + √x log x log2 x + (d + 1) log x is below x/(16d),
    # given 0.8274 log2 e > 119/100 and 2·9.39 < 2^5
    @test setprecision(() -> 0.8274 * log2(BigFloat(ℯ)), BigFloat, 128) > 119 // 100
    XL = L ÷ 100 - 2
    @test 5 + 2XL + L + 4 <= 119 * big(2)^(XL ÷ 2) ÷ 100     # E(x)/x ≤ 2^-(x+4)
    @test 2XL + 1 + L + 4 <= big(2)^(XL - 1)                  # √x log x log2 x / x
    @test 2L + 5 + XL <= big(2)^XL                           # (d + 1) log x / x
    # the role-split rows: ℓ ≥ bits(W) ⌈x/6⌉ (66 > 2^6)
    @test big(2)^(L ÷ 100 - 1) >= ndigits(PAPER_NETWORK.W, base=2) * cld(L, 6)
    @test size_hypotheses_ok(big(2)^L) && !size_hypotheses_ok(big(2)^L - 1)
    @test !any(size_hypotheses_ok, (1, 2^30, typemax(Int), big(2)^381814))
    # no representable operand reaches the cutoff
    for m in (1, 2, 3, 64, 2^20, 2^40, 2^57, typemax(Int) >> 1, typemax(Int), big(2)^100000)
        @test !above_belownlogn_cutoff(m)
    end
end
