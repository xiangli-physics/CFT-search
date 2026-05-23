include(joinpath(@__DIR__, "CFT-search-utils.jl"))

using CSV
using DataFrames
using Dates
using LinearAlgebra
using ProgressMeter
using Random

function parse_arg(::Type{T}, args, i, default) where {T}
    return length(args) >= i ? parse(T, args[i]) : default
end

function append_row(file_name, row)
    open(file_name, "a") do file
        CSV.write(file, row; append = true, header = false)
    end
end

## Necessary setup
d = 2
L = 4
orbits2, basis2 = setup_ti(d, L)
nxs = length(basis2)

## Search parameters. Run as:
## julia CFT-search-qubits-100-newton-example.jl [nsamples] [gd_nsteps] [seed] [output_dir]
nsamples = parse_arg(Int, ARGS, 1, 100)
gd_nsteps = parse_arg(Int, ARGS, 2, 200_000)
seed = parse_arg(Int, ARGS, 3, 0)
output_dir = length(ARGS) >= 4 ? ARGS[4] : joinpath(@__DIR__, "results")

if seed != 0
    Random.seed!(seed)
end

CClim = [0.1, 2.0]
gd_ep = 1e-5
gd_tol = 1e-4
gd_gamma = 1e-4
newton_tol = 1e-8
newton_steps = 100
newton_gamma = 1e-2

mkpath(output_dir)
timestamp = Dates.format(now(), "yy-mm-dd-HHMMSS")
sample_label = string(nsamples)
gd_file_name = joinpath(output_dir, "CS-qubits-" * sample_label * "-gd-" * timestamp * ".csv")
newton_file_name = joinpath(output_dir, "CS-qubits-" * sample_label * "-newton-" * timestamp * ".csv")

gd_header = DataFrame(
    sample = Int[],
    ps = Int[],
    CCs = Float64[],
    errs = Float64[],
    xss = Vector{Float64}[],
)
newton_header = DataFrame(
    sample = Int[],
    ps_gd = Int[],
    ps_newton = Int[],
    CCs_gd = Float64[],
    CCs_newton = Float64[],
    errs_gd = Float64[],
    errs_newton = Float64[],
    xss = Vector{Float64}[],
)
CSV.write(gd_file_name, gd_header)
CSV.write(newton_file_name, newton_header)

println("Qubit TI basis size: ", nxs)
println("Running ", nsamples, " samples with gd_nsteps = ", gd_nsteps)

@showprogress dt = 1 desc = "Searching and refining qubit states..." for sample = 1:nsamples
    xs0 = 2 * rand(nxs) .- 1
    p_gd, CC_gd, err_gd, xs_gd = GD_var_C(
        xs0,
        basis2,
        CClim;
        ep = gd_ep,
        tol = gd_tol,
        nsteps = gd_nsteps,
        gamma = gd_gamma,
    )

    gd_row = DataFrame(
        sample = [sample],
        ps = [p_gd],
        CCs = [CC_gd],
        errs = [err_gd],
        xss = [xs_gd],
    )
    append_row(gd_file_name, gd_row)

    if p_gd == 0
        p_newton, CC_newton, err_newton, xs_newton = newton_S_Delta_analytic(
            xs_gd,
            basis2,
            CClim;
            n_newton = newton_steps,
            tol = newton_tol,
            gamma_newton = newton_gamma,
        )

        newton_row = DataFrame(
            sample = [sample],
            ps_gd = [p_gd],
            ps_newton = [p_newton],
            CCs_gd = [CC_gd],
            CCs_newton = [CC_newton],
            errs_gd = [err_gd],
            errs_newton = [err_newton],
            xss = [xs_newton],
        )
        append_row(newton_file_name, newton_row)
    end
end

println("Gradient-descent samples written to: ", gd_file_name)
println("Newton-refined hits written to: ", newton_file_name)
