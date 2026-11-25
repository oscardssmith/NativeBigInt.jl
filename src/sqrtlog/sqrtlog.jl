# Integer multiplication with logarithmic exponent 1/2 + o(1) (OpenAI Math
# Release preprints OAI:The-logarithmic-exponent-of-integer-multiplication-
# on-tapes-November-24-2026 and its companion OAI:The-logarithmic-exponent-
# of-finite-Fourier-transforms-November-24-2026), implemented in the RAM
# model.  See README.md, section "Multiplication with logarithmic exponent
# 1/2", for what this is and is not.
module SqrtLog

using ..NativeBigInt: Limb, NBig, nbig_from_limbs
using ..BelowNLogN: FW, GC, resize, trunc_shr, round_shr, mul_trunc, mul_wide

include("params.jl")
include("shortdft.jl")
include("layers.jl")
include("multiply.jl")
include("cyclotomic.jl")
include("labels.jl")
include("predictor.jl")
include("walsh.jl")
include("walsh_layer.jl")
include("certificate.jl")

end
