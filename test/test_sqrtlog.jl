# Tests for src/sqrtlog/: integer multiplication with logarithmic exponent 1/2.
using NativeBigInt, Test, Random
const SL = NativeBigInt.SqrtLog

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
    end
    # the three-round decomposition M = H Dout H Dmid H Din (below)
end

# Parameters with the least valid J on every axis (short tests).
function quick_params(n; kw...)
    prm = SL.Params(n; kw...)
    J = maximum(SL.min_rounds(ax.a) for ax in prm.axes)
    return SL.Params(n; J, kw...)
end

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
        prm = quick_params(nbits)
        z = SL.mul_sqrtlog(NBig(x), NBig(y); J=prm.J)
        @test BigInt(z) == x * y
    end
    # several blocks, a power-of-two remainder axis
    x = big(3)^150; y = big(7)^100 + 1
    n = max(ndigits(x, base=2), ndigits(y, base=2))
    prm = quick_params(n; l=3, blocksize=2)
    @test length(prm.blocks) >= 2
    @test BigInt(SL.mul_sqrtlog(NBig(x), NBig(y); l=3, blocksize=2, J=prm.J)) == x * y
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
