include("CFT-search-utils-v2.jl")
using BenchmarkTools
## Necessary setup
d = 3
orbits3 = get_ti_ind(d)
nxs = length(orbits3)
TI_basis3 = get_ti_basis(d,orbits3);

## This takes 10 seconds in my computer. 
xs0 = 2 * rand(nxs) .- 1
@btime p, CC, err, xs = GD_var_xs(xs0,d,orbits3,TI_basis3,[0.0,10],1e-5,1e-4,1e4,1e-4)


## Usually for nsteps = 2e5, the error will be acceptable 
xs0 = 2 * rand(nxs) .- 1
p, CC, err, xs = GD_var_xs(xs0,d,orbits3,TI_basis3,[0.0,10],1e-5,1e-4,2e5,1e-4)



##
file_name = "CS-" * Dates.format(now(), "yy-mm-dd-HHMMSS") * ".csv"
open(file_name, "w") do file
    CSV.write(file, DataFrame(CCs=Float64[], errs=Float64[],xss=Vector[]))
end

##
# Warning: the current number of samples is for CC in [0.1,2]. 
# If one expands this range and still want to run the following codes in PC, 
# then it's better to first reduce the iter, i.e. say start with nter = 3, 
# then graduately increases it, until the time is okay. 

# for "time safety" reason, I recommand to start with niters = 1e4, 
niters = 1e6
@showprogress dt=1 desc="Searching..." for iter = 1:niters
    xs0 = 2 * rand(nxs) .- 1
    p, CC, err, xs= GD_var_xs(xs0,d,orbits3,[0.1,2],1e-5,1e-4,2e5,1e-4)
    if p == 0
        row = DataFrame(CCs=[CC], errs=[err],xss=[xs])
        open(file_name, "a") do file
            CSV.write(file, row, append=true, header=false)
        end
    end
end
