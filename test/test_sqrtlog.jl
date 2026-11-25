# Tests for src/sqrtlog/: integer multiplication with logarithmic exponent 1/2.
using NativeBigInt, Test, Random
const SL = NativeBigInt.SqrtLog
using .SL: FW, GC, tobig, mul_wide, mul_trunc, trunc_shr, round_shr, magbits, fits, resize, mul_i, mul_ipow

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

# Exact unitary DFT of length a (U_a = a^{-1/2} e(jh/a)) on the first a entries.
function dft_ref(x::Vector{Complex{BigFloat}}, a::Int)
    y = copy(x)
    s = inv(sqrt(BigFloat(a)))
    for j in 0:a-1
        acc = zero(Complex{BigFloat})
        for h in 0:a-1
            acc += SL.e_rat(j * h, a) * x[h+1]
        end
        y[j+1] = acc * s
    end
    return y
end

@testset "short transforms on occupied coordinates (Lemma 5.2)" begin
    setprecision(BigFloat, 256) do
        rng = Xoshiro(1)
        for a in (2, 3, 5, 7, 8)
            J = SL.min_rounds(a)
            sd = SL.ShortDFT(a, J; prec=256)
            @test sd.r == 1 << SL.lg2ceil(2a - 1)
            @test sd.maxz < 0.5
            x = [Complex{BigFloat}(randn(rng), randn(rng)) for _ in 1:2sd.r]
            y = SL.apply_ref!(copy(x), sd)
            ref = dft_ref(x, a)
            # U_a on the fiber, the borrowed coordinates restored
            @test maximum(abs, y .- ref) < big(2)^-200
        end
        # the paper's J = 64 at one length, and |λ_ξ| ≤ 40
        sd = SL.ShortDFT(5, 64; prec=256)
        x = [Complex{BigFloat}(i, -i) for i in 1:2sd.r]
        @test maximum(abs, SL.apply_ref!(copy(x), sd) .- dft_ref(x, 5)) < big(2)^-200
        for a in (3, 17, 31, 61)
            r = 1 << SL.lg2ceil(2a - 1)
            @test maximum(abs, SL.bluestein_multipliers(a, r)) <= 40
        end
        # the default J per axis: the least with max|z| < 1/2, far below 64
        Js = Dict(a => SL.min_rounds(a) for a in (2, 3, 5, 7, 8, 13, 31, 61, 127, 251))
        @test all(1 <= J <= 4 for J in values(Js))
        for a in (31, 61)
            @test SL.ShortDFT(a, Js[a]; prec=256).maxz < 0.5
            Js[a] > 1 && @test_throws ArgumentError SL.ShortDFT(a, Js[a] - 1; prec=256)
        end
    end
    # the three-round decomposition M = H Dout H Dmid H Din (below)
end

# Parameters at the default (least valid J per axis).
quick_params(n; kw...) = SL.Params(n; kw...)

# Exact U = ⊗(U_a ⊕ I) on the N-point array.
function U_ref(x::Vector{Complex{BigFloat}}, prm)
    y = copy(x)
    for ax in prm.axes
        z = similar(y)
        for i in 0:length(y)-1
            p = (i >> ax.off) & ((1 << ax.l) - 1)
            if p >= ax.a
                z[i+1] = y[i+1]
                continue
            end
            base = i & ~(((1 << ax.l) - 1) << ax.off)
            acc = zero(Complex{BigFloat})
            for q in 0:ax.a-1
                acc += SL.e_rat(p * q, ax.a) * y[(base | (q << ax.off))+1]
            end
            z[i+1] = acc / sqrt(BigFloat(ax.a))
        end
        y = z
    end
    return y
end

@testset "global layers: U = ⊗(U_a ⊕ I)" begin
    setprecision(BigFloat, 256) do
        rng = Xoshiro(2)
        for (n, kw) in ((40, (;)), (300, (; l=3, blocksize=2)))
            prm = quick_params(n; kw...)
            pl = SL.Plan(prm)
            tr = pl.tr
            L = typeof(tr).parameters[1]
            N = 1 << prm.k
            P = tr.P
            xs = [Complex{BigFloat}(rand(rng, -1000:1000), rand(rng, -1000:1000)) for _ in 1:N]
            x = [SL.GC{L}(SL.FW{L}(BigInt(real(z)) << P), SL.FW{L}(BigInt(imag(z)) << P)) for z in xs]
            w = SL.Work(tr)
            SL.transform!(x, tr, w)
            got = [Complex{BigFloat}(BigInt(g.re), BigInt(g.im)) / BigFloat(2)^P for g in x]
            ref = U_ref(xs, prm)
            @test sqrt(sum(abs2, got .- ref)) < 1e-3
            SL.transform!(x, tr, w; adjoint=true)
            back = [Complex{BigFloat}(BigInt(g.re), BigInt(g.im)) / BigFloat(2)^P for g in x]
            @test sqrt(sum(abs2, back .- xs)) < 1e-3
        end
    end
end

@testset "multiplication (tape paper, Section 5)" begin
    rng = Xoshiro(3)
    for nbits in (1, 7, 64, 200, 700)
        x = big(rand(rng, 1:typemax(Int))) % (big(2)^nbits) + 1
        y = big(2)^nbits - 1 - (x % big(2)^(nbits - 1))
        @test BigInt(SL.mul_sqrtlog(NBig(x), NBig(y))) == x * y
    end
    # several blocks, a power-of-two remainder axis
    x = big(3)^150; y = big(7)^100 + 1
    n = max(ndigits(x, base=2), ndigits(y, base=2))
    @test length(quick_params(n; l=3, blocksize=2).blocks) >= 2
    @test BigInt(SL.mul_sqrtlog(NBig(x), NBig(y); l=3, blocksize=2)) == x * y
    # the paper's uniform J = 64 on a small product
    @test BigInt(SL.mul_sqrtlog(NBig(big(12345)), NBig(big(6789)); J=64)) == 12345 * 6789
end

@testset "labels and rectangles (Fourier paper, Section 5.2)" begin
    for (q, L) in ((1, 2), (2, 2), (2, 3), (4, 2))
        lab = SL.Labels(q, L)
        Γ(v, w) = isodd(1 + SL.hamming(v, w, q, L))
        for v in 0:lab.nlab-1, w in 0:lab.nlab-1
            @test SL.pairing(lab.G, lab.dv[v+1], lab.dv[w+1]) == Γ(v, w)
        end
        for v in 1:lab.nlab
            @test length(lab.E[v]) == lab.D - 1
            @test all(!SL.pairing(lab.G, e, lab.dv[v]) for e in lab.E[v])
            for (i, e) in enumerate(lab.E[v]), (k, es) in enumerate(lab.Es[v])
                @test SL.pairing(lab.G, e, es) == (i == k)
            end
        end
        # the rectangles sum to the identity; free ones have Γ = 0
        M = zeros(Rational{BigInt}, lab.nlab, lab.nlab)
        for r in SL.rectangles(lab)
            for v in r.I, w in r.J
                M[w+1, v+1] += r.ω
                r.free && @test !Γ(v, w)
            end
        end
        @test M == [i == j ? 1 : 0 for i in 1:lab.nlab, j in 1:lab.nlab]
    end
end

@testset "prediction and exact spectral repair (Fourier paper, Section 4)" begin
    rng = Xoshiro(4)
    m = 3
    npos = 16
    for (w, s) in ((SL.Window(0, 3), nothing), (SL.Window(1, 2), nothing), (SL.Window(1, 3), nothing))
        prog = SL.Program(m, w; s)
        sys = SL.DiagSystem(m, rand(rng, 0:(1 << m)-1, npos))
        X = [[Matrix{Rational{BigInt}}(rand(rng, -9:9, npos, prog.dext)) for _ in 1:prog.R]]
        # Lemma 4.3: b pencil stages apply P_β to every row of shift β's block
        PX = SL.apply_P(sys, prog, X)
        for i in 1:prog.R, ν in 1:npos
            β = (i - 1) ÷ prog.nblk
            p = SL.predictor_value(w, count_ones(β), count_ones(sys.k[ν] ⊻ β))
            @test PX[1][i][ν, :] == p .* X[1][i][ν, :]
        end
        # the repaired program is F = ∏ Q_j on every row
        FX = SL.run_program(sys, prog, X)
        @test all(FX[1][i][ν, :] == (isodd(count_ones(sys.k[ν])) ? -1 : 1) .* X[1][i][ν, :]
                  for i in 1:prog.R, ν in 1:npos)
    end
    # the paper's window
    @test SL.paper_window(3) == SL.Window(-4, 7)
end

@testset "routed pencil stages and the Section 5 template" begin
    rng = Xoshiro(5)
    # routing through charged and free rectangles = Q_j applied directly
    for (q, L) in ((1, 2), (2, 2))
        lab = SL.Labels(q, L)
        sys = SL.Sec5System(3, lab, 1)
        prog = SL.Program(3, SL.Window(1, 2); s=0)
        N = SL.npos(sys)
        Y = [[Matrix{Rational{BigInt}}(rand(rng, -5:5, N, prog.dext)) for _ in 1:prog.R] for _ in 1:lab.nlab]
        o1 = [similar(y) for y in Y]; o2 = [similar(y) for y in Y]
        SL.pencil!(sys, o1, Y, prog)
        SL.pencil_direct!(sys, o2, Y, prog)
        @test o1 == o2
    end
    # the template computes D_2^{⊗Af} on its batch
    for (q, L, f) in ((1, 2, 1),)
        t = SL.Template(3, q, L, f; window=SL.Window(1, 2))
        N = SL.npos(t.sys)
        W = SL.batch_width(t)
        xs = [Vector{Rational{BigInt}}(rand(rng, -5:5, N)) for _ in 1:W]
        ref = [copy(x) for x in xs]
        for x in ref
            M = reshape(x, N, 1)
            for a in 0:SL.template_axes(t)-1
                SL.walsh_axis_direct!(M, a, f)
            end
        end
        SL.template_transform!(t, xs)
        @test xs == ref
    end
end

@testset "selected-bit Walsh layers by the template recursion" begin
    rng = Xoshiro(6)
    # a miniature (m = 1, one label, window [0, 1]): A = 2, W = 8, so pieces
    # of 4 and 8 bits engage and their 4-bit calls recurse
    rc = SL.Recursion(1, 1, 2; window=SL.Window(0, 1))
    @test SL.recursion_arity(rc) == 2
    @test SL.batch_width(SL.template_for(rc, 2)) == 8
    for (nb, bits) in ((10, collect(0:9)), (11, [0, 2, 3, 5, 6, 7, 8, 9, 10]), (9, [1, 2, 3, 4, 6]))
        x = Vector{Rational{BigInt}}(rand(rng, -20:20, 1 << nb))
        @test SL.walsh_selected!(copy(x), bits, rc) == SL.walsh_direct!(copy(x), bits)
    end
    # inside a fixed-point layer: bit-identical to the butterflies
    L = 3
    P = 40
    x = [SL.GC{L}(SL.FW{L}(rand(rng, -10^6:10^6)) << 8, SL.FW{L}(rand(rng, -10^6:10^6)) << 8) for _ in 1:1 << 9]
    s2 = SL.FW{L}(trunc(BigInt, inv(sqrt(big(2))) * big(2)^P))
    for bits in ([0, 1, 2, 3, 4], [0, 1, 3, 4, 5, 6, 8])
        @test SL.walsh_bits!(copy(x), bits, P, s2, SL.GC{2L + 1}, rc) ==
              SL.walsh_bits!(copy(x), bits, P, s2, SL.GC{2L + 1})
    end
end

@testset "exponent certificate and cutoff" begin
    # the closed-form bound holds for an instantiated template
    rng = Xoshiro(7)
    t = SL.Template(3, 1, 2, 1; window=SL.Window(1, 2))
    N = SL.npos(t.sys)
    xs = [Vector{Rational{BigInt}}(rand(rng, -5:5, N)) for _ in 1:SL.batch_width(t)]
    t.sys.calls[] = 0
    SL.template_transform!(t, xs)
    per_row = t.sys.calls[] / (t.sys.lab.nlab * t.prog.R)
    @test per_row <= SL.call_bound(3, 0, 2; Dw=1, sR=t.prog.s // t.prog.R, prec=256)
    # D ≤ 1 + L(q - 1)
    for (q, L) in ((2, 2), (2, 3), (4, 2), (2, 5), (8, 2))
        @test SL.Labels(q, L).D <= 1 + L * (q - 1)
    end
    # the certified template
    @test isodd(SL.SQRTLOG_M)
    @test SL.window_tail_ok(SL.SQRTLOG_M)
    @test SL.certify_theta(SL.SQRTLOG_M, SL.SQRTLOG_QEXP, SL.SQRTLOG_L, SL.SQRTLOG_THETA)
    @test SL.SQRTLOG_THETA + SL.SQRTLOG_KAPPA < 1
    # the cutoff lies far beyond representable sizes
    @test !SL.size_hypotheses_ok(typemax(Int))
    @test SL.size_hypotheses_ok(big(2)^1100)
    @test !SL.size_hypotheses_ok(big(2)^1000)
    # b = ⌈log2(64m)⌉ for the m-limb input string, any Integer m
    @test NativeBigInt.sqrtlog_b(1) == 6
    @test NativeBigInt.sqrtlog_b(2^20) == 26
    @test NativeBigInt.sqrtlog_b(2^20 + 1) == 27
    @test NativeBigInt.sqrtlog_b(big(2)^1000 + 1) == 1007
    for m in (1, 64, 2^40, typemax(Int), big(2)^100000)
        @test !NativeBigInt.above_sqrtlog_cutoff(m)
    end
end

@testset "pair decomposition" begin
    setprecision(BigFloat, 256) do
        s2 = inv(sqrt(BigFloat(2)))
        H = [s2 s2; s2 -s2]
        for z in (Complex{BigFloat}(0.3, -0.2), Complex{BigFloat}(-0.1, 0.45), zero(Complex{BigFloat}))
            c = sqrt(1 - abs2(z))
            M = [z c; c -conj(z)]
            for MM in (M, Matrix(M'), Complex{BigFloat}[1 0; 0 1])
                Din, Dmid, Dout = SL.pair_phases((MM[1, 1], MM[1, 2], MM[2, 1], MM[2, 2]))
                P = H * [Dout[1] 0; 0 Dout[2]] * H * [Dmid[1] 0; 0 Dmid[2]] * H * [Din[1] 0; 0 Din[2]]
                @test maximum(abs, P .- MM) < big(2)^-240
                @test all(abs(abs(d) - 1) < big(2)^-240 for d in (Din..., Dmid..., Dout...))
            end
        end
    end
end
