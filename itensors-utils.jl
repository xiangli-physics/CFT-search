include("qudits-utils.jl")
using ITensors
using ITensorMPS
using ITensorInfiniteMPS
using ITensorInfiniteMPS.ITensors
using GellMannMatrices
using ITensorEntropyTools

include(
  joinpath(
    pkgdir(ITensorInfiniteMPS), "examples", "vumps", "src", "vumps_subspace_expansion.jl"
  ),
)

include(
  joinpath(
    pkgdir(ITensorInfiniteMPS), "examples", "vumps", "src", "entropy.jl"
  ),
)

## model definition: 

function get_qudit_sites(N,d)
    return siteinds("Qudit", N; dim = d)
end


function def_gellmann_op(d)
    gm = gellmann(d; skip_identity = false, normalize = true) / sqrt(2) 
    # with normalization tr(G_i G_j) = delta_ij
    n = length(gm)
    for i = 1:n 
        @eval ITensors.op(::OpName{$(QuoteNode(Symbol("GM$(i)")))},::SiteType"Qudit", ::Int) = $(gm[i])
    end
    return nothing
end

function get_nn_couplings(op2, op1, d; check = true)
    gm = gellmann(d; skip_identity = false, normalize = true) / sqrt(2) 
    n = length(gm)
    JJ = zeros(Complex,(n,n))
    hh = zeros(Complex,n)
    for i = 1:n
        hh[i] = tr(gm[i]*op1)
        for j = 1:n 
        JJ[i,j] = tr(kron(gm[j],gm[i])*op2)
        end
    end

    if check 
        println("nn error = ",norm(sum(JJ[i,j]*kron(gm[j],gm[i]) for i = 1:n for j = 1:n) - op2))
        println("on site error = ",norm(sum(hh[i]*gm[i] for i = 1:n) - op1))
    end

    return JJ, hh

end

function get_nn_hmt_mpo(N, sites, JJ, hh; bc = 0)

    n = length(hh)

    hmt = OpSum()
    for j = 1:N-1 
        for a = 1:n 
            hmt += hh[a], "GM$(a)", j 
            for b = 1:n 
                hmt += JJ[a,b], "GM$(a)", j, "GM$(b)", j+1
            end
        end
    end

    for a = 1:n 
        hmt += hh[a], "GM$(a)", N
        for b = 1:n 
            hmt += bc*JJ[a,b], "GM$(a)", N, "GM$(b)", 1
        end
    end

    H = Base.invokelatest(MPO, hmt, sites)

    return H
end

function get_Hrec_mpo_ti(psi, N, sites; bc = 0, ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2), check_op = false, check_vfe = false)
    d = size(psi)[1]
    def_gellmann_op(d)
    K1 = get_K(psi,[1]; ep = ep1, val = val1)
    K2 = get_K(psi,[1,2]; ep = ep2, val = val2)
    JJ, hh = get_nn_couplings(K2, -K1, d; check = check_op)

    if check_vfe
        N0 = ndims(psi)
        sites0 = siteinds("Qudit", N0; dim = d)
        Hrec = get_nn_hmt_mpo(N0, sites0, JJ, hh; bc = 1)
        psi_mps = MPS(psi,sites0)
        Hrec_psi_mps = Apply(Hrec, psi_mps)
        ave = inner(psi_mps, Hrec_psi_mps)
        println("mps result: ",[sqrt(abs(inner(Hrec_psi_mps, Hrec_psi_mps) - ave^2))/(N0*tan(pi/N0)), ave*3/(N0*log(2*cos(pi/N0)))])
        println("original results: ", get_err_C(psi))
    end

    return get_nn_hmt_mpo(N, sites, JJ, hh; bc = bc)
end

function ITensorInfiniteMPS.unit_cell_terms(::Model"nearest_neighbor"; JJ, hh)

    n = length(hh)
    opsum = OpSum()
    for i = 1:n 
        opsum += hh[i], "GM$(i)", 1
        opsum += hh[i], "GM$(i)", 2
        for j = 1:n 
            opsum += JJ[i,j], "GM$(i)", 1, "GM$(j)", 2
            opsum += JJ[i,j], "GM$(i)", 2, "GM$(j)", 3
        end
    end
    
    return opsum 
end

function get_Hrec_impo(psi, sites; ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2), check =false)

    d = size(psi)[1]
    def_gellmann_op(d)
    K1 = get_K(psi,[1]; ep = ep1, val = val1)
    K2 = get_K(psi,[1,2]; ep = ep2, val = val2)
    JJ, hh = get_nn_couplings(K2, -K1, d; check = check)
    model_params = (JJ = JJ, hh = hh)
    model = Model("nearest_neighbor")
    H =  Base.invokelatest(InfiniteSum{MPO}, model, sites; model_params...)

    return H
end

function get_nn_impo(op2, op1, sites, d)

    JJ, hh = get_nn_couplings(op2, op1, d; check = false)
    model_params = (JJ = JJ, hh = hh)
    model = Model("nearest_neighbor")
    H =  Base.invokelatest(InfiniteSum{MPO}, model, sites; model_params...)

    return H
end

function get_spec_dmrg_obs(H, psi0, m; energy_tol = 1e-7, minsweeps = 3, nsweeps_list = [40], maxdims = [10,50,100,100,200,300], ep = [1E-10], weight_list = [20],outputlevel = 0, output_overlaps = false, noise_list = [0])

    append!(nsweeps_list, fill(nsweeps_list[end], m - length(nsweeps_list)))
    append!(noise_list, fill(noise_list[end], m - length(noise_list)))
    append!(weight_list, fill(weight_list[end], m - length(weight_list)))

    spec = Float64[]
    states = MPS[]
    overlaps = Float64[]
    for i = 1:m 
        obs = DMRGObserver(; energy_tol=energy_tol, minsweeps=minsweeps)
        E, psi_dmrg = dmrg(H,states,psi0;observer=obs,maxdim = maxdims,cutoff = ep,outputlevel = outputlevel,weight = weight_list[i], noise = noise_list[i], nsweeps = nsweeps_list[i]);
        push!(spec, E); 
        push!(states, psi_dmrg); 
    end

    if output_overlaps 
        for i = 1:m
            for j = (i+1):m
                push!(overlaps, abs(inner(states[i]', states[j])))
            end
        end
    end

    return spec, states, overlaps
    
end

function get_spec_dmrg(H, psi0, n; energy_tol = 1e-7, minsweeps = 3, nsweeps_list = [40], maxdims = [10,50,100,100,200,300], ep = [1E-10], check_overlaps = false, weight = 20,outputlevel = 0, output_overlaps = false, noise_list = [0])

    #warning("recommand using %'get_spec_dmrg_obs%'")
    E0, gs = dmrg(H,psi0; nsweeps = nsweeps_list[1], maxdim = maxdims, cutoff = ep, outputlevel = outputlevel, noise = noise_list[1]);
    spec = [E0]
    states = [gs]
    append!(nsweeps_list, fill(nsweeps_list[end], n + 1 - length(nsweeps_list)))
    append!(noise_list, fill(noise_list[end], n + 1 - length(noise_list)))
    for i = 1:n
        obs = DMRGObserver(; energy_tol=energy_tol, minsweeps=minsweeps)
        E, psi_dmrg = dmrg(H,states,psi0; observer=obs, nsweeps = nsweeps_list[i+1], maxdim = maxdims, cutoff = ep, weight = weight, outputlevel = outputlevel, noise = noise_list[i+1]);
        push!(spec, E)
        push!(states, psi_dmrg)
    end
    if check_overlaps 
        for i = 1:length(states)
            for j = (i+1):length(states)
                println("overlap ",i," ",j," = ", abs(inner(states[i]', states[j])))
            end
        end
    end
    overlaps = []
    if output_overlaps 
        for i = 1:length(states)
            for j = (i+1):length(states)
                push!(overlaps, abs(inner(states[i]', states[j])))
            end
        end
    end
    return spec, states, overlaps
end

## 

function get_entropy_imps(ψ::InfiniteCanonicalMPS, b; ep = 1e-7, val = ep)
  #calculate entropy
  C = ψ.C[b]
  _, S, _ = svd(C, inds(C)[1])
  n = size(S)[1]
  svn = sum(S[i,i] > ep ? - S[i,i]^2 * log(S[i,i]^2) : - val^2 * log(val^2) for i = 1:n)   
  return svn
end

function get_transfer_mat_imps(psi::InfiniteCanonicalMPS; eigval = true)
    T = TransferMatrix(psi.AL); 
    Tfull = prod(T)
    if eigval 
        DV = eigen(Tfull, input_inds(T), output_inds(T))
        d = diag(array(DV.D))
        return Tfull, d
    else
        return Tfull
    end
end

function get_c_xi_chi(k)
    return 6 * (k + k^2 - sqrt(2*k^3 + k^4))/k^2 
end

function get_c_xi_chi_fit(chi,xi)
    p, R = linear_fit(log.(chi),log.(xi))
    return get_c_xi_chi(p[1]), R
end

function get_correlation_length_imps(psi::InfiniteCanonicalMPS)
    T = TransferMatrix(psi.AL); 
    Tfull = prod(T)
    DV = eigen(Tfull, input_inds(T), output_inds(T))
    val = Float64.(sort(abs.(diag(array(DV.D)))))
    return -1/log(val[end-1]/val[end]), val, Tfull
end

function get_ent_obc(psi, l; cutoff = 1e-14)
    psi = orthogonalize(psi, l)
    U,S,V = svd(psi[l], (linkinds(psi, l-1)..., siteinds(psi, l)...))
    D = [S[n,n] for n = 1:dim(S,1)]
    SvN = sum([p > 1e-14 ? -2 * p^2 * log(p) : -(1e-14)*log(1e-14) for p in D])
    return SvN, D
end

function get_rho_general_mps(psi::AbstractMPS, region; normalize::Bool=true)
    
    N = length(psi)
    region = sort(unique(region))

    s = siteinds(psi)

    ket = [noprime(psi[i], s[i]) for i in 1:N]

    bra = [dag(ket[i]) for i in 1:N]
    for i in region
        bra[i] = prime(bra[i], s[i])
    end

    rho = contract(ITensor[ket...; bra...])

    if normalize
        Ttr = ITensor[rho]
        for i in region
            push!(Ttr, delta(s[i], prime(s[i])))
        end
        tr_rho = scalar(contract(Ttr))
        abs(tr_rho) > 1e-14  && (rho ./= tr_rho)
    end

    return rho
end

function get_ent_general_mps(psi::AbstractMPS, region; ep = 1e-14)
    rho = get_rho_general_mps(psi, region)
    D, _ = eigen(rho,ishermitian=true)
    D = Array(diag(D))
    s = sum( p > ep ? - p * log(p) : -ep * log(ep) for p in D)
    return s, D
end
