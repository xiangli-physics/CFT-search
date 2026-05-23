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
## julia CFT-search-qubits-100-example.jl [nsamples] [nsteps] [seed] [output_dir]
nsamples = parse_arg(Int, ARGS, 1, 100)
nsteps = parse_arg(Int, ARGS, 2, 200_000)
seed = parse_arg(Int, ARGS, 3, 0)
output_dir = length(ARGS) >= 4 ? ARGS[4] : joinpath(@__DIR__, "results")

if seed != 0
    Random.seed!(seed)
end

CClim = [0.1, 2.0]
ep = 1e-5
tol = 1e-4
gamma = 1e-4

mkpath(output_dir)
timestamp = Dates.format(now(), "yy-mm-dd-HHMMSS")
sample_label = string(nsamples)
all_file_name = joinpath(output_dir, "CS-qubits-" * sample_label * "-all-" * timestamp * ".csv")
hits_file_name = joinpath(output_dir, "CS-qubits-" * sample_label * "-hits-" * timestamp * ".csv")

header = DataFrame(
    sample = Int[],
    ps = Int[],
    CCs = Float64[],
    errs = Float64[],
    xss = Vector{Float64}[],
)
CSV.write(all_file_name, header)
CSV.write(hits_file_name, header)

println("Qubit TI basis size: ", nxs)
println("Running ", nsamples, " samples with nsteps = ", nsteps)

@showprogress dt = 1 desc = "Searching qubit states..." for sample = 1:nsamples
    xs0 = 2 * rand(nxs) .- 1
    p, CC, vfpe_err, xs = GD_var_C(
        xs0,
        basis2,
        CClim;
        ep = ep,
        tol = tol,
        nsteps = nsteps,
        gamma = gamma,
    )

    row = DataFrame(sample = [sample], ps = [p], CCs = [CC], errs = [vfpe_err], xss = [xs])
    append_row(all_file_name, row)

    if p == 0
        append_row(hits_file_name, row)
    end
end

println("All samples written to: ", all_file_name)
println("Converged hits written to: ", hits_file_name)
