# Exact arithmetic in Q(η), η a primitive 2^t-th root of unity (η^d = -1,
# d = 2^(t-1)), and in K' = K[Y]/(Y^d + 1) for a scalar field K.  The
# Fourier paper's constants live in Z[1/2][η] (Theorem 4.1: the
# Vandermonde nodes η^i, the root ξ of Lemma 4.3); a K-valued program acts on
# d independent K-rows packed into one K'-row in the monomial basis, so a
# constant c ∈ Z[1/2][η] becomes a fixed d×d rational matrix on them.

struct Cyc
    c::Vector{Rational{BigInt}}     # coefficients of 1, η, ..., η^(d-1)
end

cyc_zero(d::Int) = Cyc(zeros(Rational{BigInt}, d))
cyc_one(d::Int) = (z = cyc_zero(d); z.c[1] = 1; z)
cyc_const(d::Int, x) = (z = cyc_zero(d); z.c[1] = x; z)
# η^k
function cyc_eta(d::Int, k::Int)
    k = mod(k, 2d)
    z = cyc_zero(d)
    k < d ? (z.c[k+1] = 1) : (z.c[k-d+1] = -1)
    return z
end

Base.:+(a::Cyc, b::Cyc) = Cyc(a.c .+ b.c)
Base.:-(a::Cyc, b::Cyc) = Cyc(a.c .- b.c)
Base.:-(a::Cyc) = Cyc(.-a.c)
Base.:*(x::Union{Integer,Rational}, a::Cyc) = Cyc(x .* a.c)
Base.:(==)(a::Cyc, b::Cyc) = a.c == b.c
Base.iszero(a::Cyc) = all(iszero, a.c)
function Base.:*(a::Cyc, b::Cyc)
    d = length(a.c)
    r = zeros(Rational{BigInt}, d)
    for i in 1:d
        iszero(a.c[i]) && continue
        for j in 1:d
            iszero(b.c[j]) && continue
            k = i + j - 2
            if k < d
                r[k+1] += a.c[i] * b.c[j]
            else
                r[k-d+1] -= a.c[i] * b.c[j]
            end
        end
    end
    return Cyc(r)
end

# Multiplication-by-a matrix on the monomial basis.
function cyc_matrix(a::Cyc)
    d = length(a.c)
    M = zeros(Rational{BigInt}, d, d)
    for j in 1:d
        col = (a * cyc_eta(d, j - 1)).c
        M[:, j] = col
    end
    return M
end

function rat_solve(A::Matrix{Rational{BigInt}}, B::Matrix{Rational{BigInt}})
    n = size(A, 1)
    M = [A B]
    for col in 1:n
        piv = findfirst(i -> !iszero(M[i, col]), col:n)
        piv === nothing && error("singular matrix")
        piv += col - 1
        M[col, :], M[piv, :] = M[piv, :], M[col, :]
        M[col, :] ./= M[col, col]
        for i in 1:n
            i == col && continue
            f = M[i, col]
            iszero(f) || (M[i, :] .-= f .* M[col, :])
        end
    end
    return M[:, n+1:end]
end

function Base.inv(a::Cyc)
    d = length(a.c)
    e1 = zeros(Rational{BigInt}, d, 1); e1[1] = 1
    return Cyc(vec(rat_solve(cyc_matrix(a), e1)))
end

# Inverse of a square matrix over Q(η) by Gauss–Jordan.
function cyc_inv(A::Matrix{Cyc})
    n = size(A, 1)
    d = length(A[1, 1].c)
    M = hcat(copy(A), [i == j ? cyc_one(d) : cyc_zero(d) for i in 1:n, j in 1:n])
    for col in 1:n
        piv = findfirst(i -> !iszero(M[i, col]), col:n)
        piv === nothing && error("singular matrix")
        piv += col - 1
        M[col, :], M[piv, :] = M[piv, :], M[col, :]
        ip = inv(M[col, col])
        M[col, :] = [ip * x for x in M[col, :]]
        for i in 1:n
            i == col && continue
            f = M[i, col]
            iszero(f) || (M[i, :] = [M[i, k] - f * M[col, k] for k in 1:2n])
        end
    end
    return M[:, n+1:end]
end

# --- K'-rows -------------------------------------------------------------------
#
# A K'-row is a matrix with one column per monomial η^k: column k holds the
# k-th of d packed K-rows.

const KRow = Matrix{Rational{BigInt}}

# y += c x for c ∈ Q(η)
function axpy_cyc!(y::KRow, c::Cyc, x::KRow)
    d = size(x, 2)
    for i in 1:d
        ci = c.c[i]
        iszero(ci) && continue
        for k in 1:d
            t = i + k - 2
            if t < d
                @views y[:, t+1] .+= ci .* x[:, k]
            else
                @views y[:, t-d+1] .-= ci .* x[:, k]
            end
        end
    end
    return y
end
