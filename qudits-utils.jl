using LinearAlgebra
using TensorOperations
using NLsolve
using PyPlot
#using Plots
using Statistics
using SpecialFunctions
using Kronecker
using ProgressMeter
using CSV
using DataFrames
using Dates
using Combinatorics
using Clustering

# statistics 
function get_cluster(arr,gap)
    sort!(arr)
    nn = length(arr);
    data_clustered = []
    j = 1 
    for i = 1:nn
        if arr[i] - arr[j] > gap
            push!(data_clustered,arr[j:i-1,:])
            j = i 
        end
    end
    push!(data_clustered,arr[j:nn,:]) 
    
    nc = length(data_clustered)
    CC_stat = []
    for i = 1:nc 
        push!(CC_stat,[mean(data_clustered[i]),std(data_clustered[i]),length(data_clustered[i])])
    end

    return data_clustered, CC_stat 
end

function get_cluster_app(arr,arr_app,gap)
    sort!(arr)
    nn = length(arr);
    data_clustered = []
    data_app = []
    j = 1 
    for i = 1:nn
        if arr[i] - arr[j] > gap
            push!(data_clustered,arr[j:i-1,:])
            push!(data_app,arr_app[j])
            j = i 
        end
    end
    push!(data_clustered,arr[j:nn,:]) 
    push!(data_app,arr_app[j])
    
    nc = length(data_clustered)
    CC_stat = []
    for i = 1:nc 
        push!(CC_stat,[mean(data_clustered[i]),std(data_clustered[i]),length(data_clustered[i])])
    end

    return data_clustered, CC_stat, data_app
end

# matrix and tensor operation
# matrix specifically means a rank 2 tensor 

function logmat(A)
    S, U = eigen(A)
    D = map(x -> abs(x) > 1e-14 ? log(x) : log(1e-14), S)
    return U * diagm(D) * U'
end

function invmat(A,ep = 1e-13,val = 1)
    S, U = eigen(A)
    D = map(x -> abs(x) > ep ? 1/x : val, S)
    return U * diagm(D) * U'
end

function powmat(A,n)
    S, U = eigen(A)
    return U * diagm(Complex.(S).^n) * U'
end


function expmat(A)
    D, U = eigen(A)
    return U*(exp.(Complex.(D)).*inv(U))
end

function commutator(A,B)
    return A*B - B*A
end

function tn2mat(A,left_inds)
    # Given a tensor A_{a_1,a_2,...,a_L} 
    # reshape it to a matrix A_{\mu_L,\mu_R},
    # where mu_L, the row index, labels (a_i,a_j,...,) 
    # with i, j, .., specificed by left 
    shape = size(A)
    L = ndims(A)
    right_inds = setdiff(1:L,left_inds)
    permutation = [left_inds...,right_inds...]
    A_reorder = permutedims(A,permutation)
    dimL = prod([shape[i] for i in left_inds])
    dimR = prod([shape[i] for i in right_inds])
    return reshape(A_reorder,(dimL,dimR))
end

function tn2mat_op(A)
    # a simplified version of tn2mat for operators 
    shape = size(A)
    N = div(ndims(A),2)
    d = prod(shape[1:N])
    return reshape(A,(d,d))
end

function get_gs(H)
    _, vecs = eigen(H)
    return vecs[:,1]
end

## quantum state 

function svd_psi(psi,reg)
    return svd(tn2mat(psi,reg))
end

function get_entropy(psi,reg)
    _, D, _ = svd_psi(psi,reg)
    return sum([p > 1e-14 ? -2 * p^2 * log(p) : 0 for p in D])
end

function get_Kpsi(psi,reg)
    shape = size(psi)
    N = ndims(psi)
    right_inds = setdiff(1:N,reg)
    permutation = [reg..., right_inds...]
    psi_reorder = permutedims(psi,permutation)
    d_reg = prod([shape[i] for i in reg])
    d_R = prod(shape[i] for i in right_inds)
    psi_mat = reshape(psi_reorder, (d_reg,d_R))
    U, S, Vt = svd(psi_mat, full=false)
    D = map(x -> x > 1e-14 ? - 2 * x * log(x) : -2 * 1e-14 * log(1e-14), S)
    Kpsi_mat = U * Diagonal(D) * Vt'
    Kpsi_reorder = reshape(Kpsi_mat,size(psi_reorder))
    return permutedims(Kpsi_reorder, invperm(permutation))
end

function get_K(psi,reg)
    shape = size(psi)
    N = ndims(psi)
    right_inds = setdiff(1:N,reg)
    permutation = [reg..., right_inds...]
    psi_reorder = permutedims(psi,permutation)
    d_reg = prod([shape[i] for i in reg])
    d_R = prod(shape[i] for i in right_inds)
    psi_mat = reshape(psi_reorder, (d_reg,d_R))
    #U, S, _ = svd(psi_mat, full=false)
    #D = map(x -> x > 1e-14 ? - 2 * log(x) : -2 * log(1e-14), S)
    #return U * diagm(D) * U'
    return - logmat(psi_mat * psi_mat')
end

function get_rho(psi,reg)
    shape = size(psi)
    N = ndims(psi)
    right_inds = setdiff(1:N,reg)
    permutation = [reg..., right_inds...]
    psi_reorder = permutedims(psi,permutation)
    d_reg = prod([shape[i] for i in reg])
    d_R = prod(shape[i] for i in right_inds)
    psi_mat = reshape(psi_reorder, (d_reg,d_R))
    #U, S, Vt = svd(psi_mat, full=false)
    #return U * diagm(S.^2) * U'
    return psi_mat * psi_mat'
end

function get_Kext(psi,reg)
    shape = size(psi)
    N = ndims(psi)
    right_inds = setdiff(1:N,reg)
    permutation = [reg..., right_inds...]
    psi_reorder = permutedims(psi,permutation)
    dims_reg = [shape[i] for i in reg]
    dims_R = [shape[i] for i in right_inds]
    d_reg = prod(dims_reg)
    d_R = prod(dims_R)
    psi_mat = reshape(psi_reorder, (d_reg,d_R))
    #U, S, _ = svd(psi_mat, full=false)
    #D = map(x -> x > 1e-14 ? - 2 * log(x) : -2 * log(1e-14), S)
    Kext_reorder = reshape(kron(I(d_R),-logmat(psi_mat * psi_mat')), Tuple([dims_reg;dims_R;dims_reg;dims_R]) )
    return permutedims(Kext_reorder,Tuple([invperm(permutation);(invperm(permutation) .+ N)]))
end

function get_dS(psi,psi_pert,reg)
    # Do perturbation: |psi> --> (|psi> + epsilon * |psi_perp>)/N, 
    # where N = sqrt(1+epsilon^2+2 g \epsilon), 
    # g = Re(< psi | psi_pert >)
    dim = prod(size(psi))
    psi_pert_vec = reshape(psi_pert,(dim,))
    psi_vec = reshape(psi,(dim,))
    g = real(psi_vec' * psi_pert_vec)
    Kpsi_vec = reshape(get_Kpsi(psi,reg),(dim,))
    return 2*real( Kpsi_vec' * (psi_pert_vec - g*psi_vec) )
end

function get_dS_num(psi,psi_pert,reg,ep = 1e-5)
    psi_p = normalize(psi + ep*psi_pert)
    psi_m =  normalize(psi - ep*psi_pert)
    return (get_entropy(psi_p,reg) - get_entropy(psi_m,reg))/(2*ep)
end

function get_d2S_num(psi,psi1,psi2,reg,ep = 1e-5)
    psi_pp = normalize(psi + ep*psi1 + ep*psi2)
    psi_pm = normalize(psi + ep*psi1 - ep*psi2)
    psi_mp = normalize(psi - ep*psi1 + ep*psi2)
    psi_mm = normalize(psi - ep*psi1 - ep*psi2)
    return (get_entropy(psi_pp,reg) - get_entropy(psi_pm,reg) - get_entropy(psi_mp,reg) + get_entropy(psi_mm,reg))/(4*ep^2)
end


## general EB stuff
function get_S_Delta(psi,reg1,reg2)
    return get_entropy(psi,reg1) - get_entropy(psi,reg2)
end

function get_CI(psi,A,B)
    return get_entropy(psi,A) + get_entropy(psi,B) - get_entropy(psi,[A;B])
end

function get_CMI(psi,A,B,C)
    return get_entropy(psi,[A;B]) + get_entropy(psi,[B;C]) - get_entropy(psi,[A;B;C]) - get_entropy(psi,B)
end

function get_A0(psi,B,C)
    return get_entropy(psi,[B;C]) + get_entropy(psi,C) - get_entropy(psi,B)
end

function get_A1(psi,B,C,D)
    return get_entropy(psi,[B;C]) + get_entropy(psi,[C;D]) - get_entropy(psi,B) - get_entropy(psi,D)
end

function get_c_eta_DI(DD,II)
    if DD<10^(-10)||II<10^(-10)
        c=0
        eta=0
    else
        function f!(F,x)
            F[1] = x[1]^(II/DD)+x[1]-1
            #F[1] = log(x[1])/log(1-x[1]) - log(DD)/log(II)
        end
        eta = nlsolve(f!,[10^(-5)]).zero[1]
        c = -6*DD/log(eta)
    end
    return [c, eta]
end

function cross_ratio_S1(L,a,b,c)
    return sin(pi*(a)/L) * sin(pi*(c)/L) / ( sin(pi*(a+b)/L) * sin(pi*(b+c)/L) )
end

function get_c_eta_abc(psi,a,b,c)
    DD = get_A1(psi,a,b,c)
    II = get_CMI(psi,a,b,c)
    return get_c_eta_DI(DD,II)
end

function get_Dpsi(psi,a,b,c)
    return get_Kpsi(psi,[a;b]) + get_Kpsi(psi,[b;c]) - get_Kpsi(psi,a) - get_Kpsi(psi,c)
end

function get_Ipsi(psi,a,b,c)
    return get_Kpsi(psi,[a;b]) + get_Kpsi(psi,[b;c]) - get_Kpsi(psi,[a;b;c]) - get_Kpsi(psi,b)
end

function get_KDpsi(psi,a,b,c)
    _, eta = get_c_eta_abc(psi,a,b,c)
    return eta * get_Dpsi(psi,a,b,c) + (1-eta)*get_Ipsi(psi,a,b,c)
end

function get_var_KD(psi,a,b,c)
    CC, eta = get_c_eta_abc(psi,a,b,c)
    dim = prod(size(psi))
    KD_psi = eta * get_Dpsi(psi,a,b,c) + (1-eta)*get_Ipsi(psi,a,b,c)
    KD_psi_vec = reshape(KD_psi,(dim,))
    psi_vec = reshape(psi,(dim,))
    return [norm(KD_psi)^2 - abs(psi_vec' * KD_psi_vec)^2, CC, eta]
end

function get_dc_num(psi,psi_pert,a,b,c,ep = 1e-5)
    psi_plus = normalize(psi + ep*psi_pert)
    psi_minus =  normalize(psi - ep*psi_pert)
    return (get_c_eta_abc(psi_plus,a,b,c)[1] - get_c_eta_abc(psi_minus,a,b,c)[1])/(2*ep) 
end

function get_d2c_num(psi,psi1,psi2,a,b,c,ep = 1e-5)
    psi_pp = normalize(psi + ep*psi1 + ep*psi2)
    psi_pm = normalize(psi + ep*psi1 - ep*psi2)
    psi_mp = normalize(psi - ep*psi1 + ep*psi2)
    psi_mm = normalize(psi - ep*psi1 - ep*psi2)
    return (get_c_eta_abc(psi_pp,a,b,c)[1] - get_c_eta_abc(psi_pm,a,b,c)[1] - get_c_eta_abc(psi_mp,a,b,c)[1] + get_c_eta_abc(psi_mm,a,b,c)[1])/(4*ep^2)
end

## functions for translation invariant systems 

function cyclic_psi(psi0)
    L = ndims(psi0)
    psi = psi0
    for i = 2:L 
        psi = psi + permutedims(psi0,[mod1(j+i-1, L) for j=1:L])
    end
    return psi 
end

function get_Hrec_psi(psi)
    L = ndims(psi)
    if L < 1
        error("psi has to be a rank n>=2 tensor")
    end
    K12_psi = get_Kpsi(psi,[1,2])
    K1_psi = get_Kpsi(psi,[1])
    return cyclic_psi(K12_psi) - cyclic_psi(K1_psi)
    # Warning! This is un-normalized, since one doesn't use this to compute the spectrum 
end

function get_L0(psi)
    L = ndims(psi)
    Hrec = get_Kext(psi,[L,1]) - get_Kext(psi,[L])
    for i = 1:L-1 
        Hrec += get_Kext(psi,[i,i+1]) - get_Kext(psi,[i])
    end
    return Hrec / (2*pi*cot(pi/L)) 
    # This normalization factor makes the spectrum integer spacing 
end

function get_L0_mat(psi)
    L = ndims(psi)
    d = prod(size(psi))
    Hrec = get_Kext(psi,[L,1]) - get_Kext(psi,[L])
    for i = 1:L-1 
        Hrec += get_Kext(psi,[i,i+1]) - get_Kext(psi,[i])
    end
    return reshape(Hrec,(d,d)) / (2*pi*tan(pi/L)) 
    # This normalization factor makes the spectrum integer spacing 
end

function get_var_Hrec(psi)
    L = ndims(psi)
    d = prod(size(psi)[i] for i = 1:L)
    Hrec_psi_vec = reshape(get_Hrec_psi(psi),(d,))
    psi_vec = reshape(psi,(d,))
    ave = psi_vec' * Hrec_psi_vec 
    return abs.([norm(Hrec_psi_vec)^2 - abs(ave)^2, ave*3/(L*log(2*cos(pi/L)))])
end

function get_var_Hrec2(psi)
    L = ndims(psi)
    d = prod(size(psi)[i] for i = 1:L)
    Hrec_psi_vec = reshape(get_Hrec_psi(psi),(d,))
    psi_vec = reshape(psi,(d,))
    ave = psi_vec' * Hrec_psi_vec 
    return [norm(Hrec_psi_vec)^2 - abs(ave)^2, ave*3/(L*log(2*cos(pi/L)))] 
end

function Schmidt_decompose(psi,reg,d)
    # Currently it is assumed that the shape is (d,d,d,...,d) with length L 
    L = ndims(psi)
    l = length(reg)
    dimL = d^l 
    dimR = d^(L-l)
    U, S, Vt = svd(reshape(psi,dimL,dimR))
    n = length(S)
    vecs = [reshape(U[:,i]*Vt[:,j]',(d^L,)) for i = 1:n, j = 1:n]
    return S, vecs
end

function get_dK_psi(psi,psi_pert,reg,d,tn = true)
    # Currently it is assumed that the shape is (d,d,d,...,d) with length L 
    L = ndims(psi)
    #dim = prod(size(psi))
    S, vecs = Schmidt_decompose(psi,reg,d)
    psi_pert_vec = reshape(psi_pert,(d^L,))
    g = real(psi_pert_vec' * reshape(psi,(d^L,)))
    n = length(S)
    lambdas = [vecs[i,j]' * psi_pert_vec for i = 1:n, j = 1:n]
    dK_psi = zeros(Complex,(d^L,))
    for a = 1:n
        dK_psi += -2*(lambdas[a,a] - g*S[a]) * vecs[a,a] 
        for b = 1:n 
            if a != b 
                if abs(S[a]-S[b]) < 1e-14
                    dK_psi += -(lambdas[a,b]+conj(lambdas[b,a])) * vecs[a,b]
                else
                    dK_psi += -2*S[b]*(log(S[b]) - log(S[a]))/(S[b]^2 - S[a]^2)*(S[b]*lambdas[a,b]+S[a]*conj(lambdas[b,a])) * vecs[a,b]
                end
            end
        end
    end
    if tn == true
        return reshape(dK_psi,size(psi))
    else
        return dK_psi 
    end
end

function get_didj_S(psi,psi_i,psi_j,d,reg)
    # This function is only for the purpose of testing the error of numerical derivatives. 
    # Currently it is assumed the state is of the shape (d,d,d,...,d) with length L 
    # Currently, the region has to be in front 
    dim = prod(size(psi))
    psi_vec = reshape(psi,(dim,))
    psi_i_vec = reshape(psi_i,(dim,))
    psi_j_vec = reshape(psi_j,(dim,))
    K_psi_vec = reshape(get_Kpsi(psi,reg),(dim,))
    g_i = real(psi_vec' * psi_i_vec)
    g_j = real(psi_vec' * psi_j_vec)
    di_psi_vec = psi_i_vec - g_i * psi_vec 
    dj_psi_vec = psi_j_vec - g_j * psi_vec 
    didj_psi_vec = 3*g_i*g_j*psi_vec - g_i*psi_j_vec - g_j*psi_i_vec
    di_K_psi_vec = get_dK_psi(psi,psi_i,reg,d,false)
    Kmat = reshape(get_Kext(psi,reg),(dim,dim))
    out = didj_psi_vec' * K_psi_vec + dj_psi_vec' * di_K_psi_vec + di_psi_vec' * Kmat * dj_psi_vec 
    return 2*real(out)
end

function get_dK_psi_svd(d, L, # L qudits of local dimension d 
    n,S,vecs,                 # from Schmit decomposition of |psi> 
    g,                        # Re( <psi_pert|psi> )
    psi_pert_vec,             # Vector of |psi_pert> 
    tn = true                 # tensor or vector as final output  
    )
    # This method aviod manipulation of |psi>. 
    lambdas = [vecs[i,j]' * psi_pert_vec for i = 1:n, j = 1:n]
    dK_psi = zeros(Complex,(d^L,))
    for a = 1:n
        dK_psi += -2*(lambdas[a,a] - g*S[a]) * vecs[a,a] 
        for b = 1:n 
            if a != b 
                if abs(S[a]-S[b]) < 1e-14
                    dK_psi += -(lambdas[a,b]+conj(lambdas[b,a])) * vecs[a,b]
                else
                    dK_psi += -2*S[b]*(log(S[b]) - log(S[a]))/(S[b]^2 - S[a]^2)*(S[b]*lambdas[a,b]+S[a]*conj(lambdas[b,a])) * vecs[a,b]
                end
            end
        end
    end
    if tn == true
        return reshape(dK_psi,Tuple(d for _ in 1:L))
    else
        return dK_psi 
    end
end

function get_dHrec_psi(psi,psi_pert,d)
    dK1_psi = get_dK_psi(psi,psi_pert,[1],d,true)
    dK12_psi = get_dK_psi(psi,psi_pert,[1,2],d,true)
    return cyclic_psi(dK12_psi) - cyclic_psi(dK1_psi)
    # Notice the Hrec isn't normalized
end

function get_d_var_Hrec(psi,psi_pert,d)
    L = ndims(psi)
    psi_vec = reshape(psi,(d^L,))
    psi_pert_vec = reshape(psi_pert,(d^L,))
    dpsi_vec = psi_pert_vec - real(psi_vec' * psi_pert_vec) * psi_vec 
    dHrec_psi_vec = reshape(get_dHrec_psi(psi,psi_pert,d),(d^L,))
    Hrec_psi_vec = reshape(get_Hrec_psi(psi),(d^L,))
    Hrec = reshape(get_L0(psi)*(2*pi*cot(pi/L)),(d^L,d^L))
    out = Hrec_psi_vec' * Hrec * dpsi_vec + Hrec_psi_vec' * dHrec_psi_vec - 2*(psi_vec'*Hrec_psi_vec)*(Hrec_psi_vec' * dpsi_vec)
    return out + conj(out)
end



## Hamiltonians

function get_cXi(L, i, tn = true)
    cX = [0 1 0; 0 0 1; 1 0 0]
    I_left = Matrix{Float64}(I, 3^(i-1), 3^(i-1))
    I_right = Matrix{Float64}(I, 3^(L-i), 3^(L-i))
    mat = kron(I_left, cX, I_right)
    if tn == true 
        return reshape(mat, Tuple([3 for k=1:2L]))
    else
        return mat 
    end
end

function get_cZi(L, i, tn = true)
    w = exp(2*pi*1im/3)
    cZ = diagm([1,w,w^2])
    I_left = Matrix{Float64}(I, 3^(i-1), 3^(i-1))
    I_right = Matrix{Float64}(I, 3^(L-i), 3^(L-i))
    mat = kron(I_left, cZ, I_right)
    if tn == true 
        return reshape(mat, Tuple([3 for k=1:2L]))
    else
        return mat 
    end
end

function get_Xi(L::Int, i::Int, tn = true)
    if i < 1 || i > L
        error("Index i must be in the range [1, L]")
    end
    sigma_x = [0 1; 1 0]
    I_left = Matrix{Float64}(I, 2^(i-1), 2^(i-1))
    I_right = Matrix{Float64}(I, 2^(L-i), 2^(L-i))
    mat = kron(I_left, sigma_x, I_right)
    if tn == true
        return reshape(mat,Tuple([2 for k=1:2L]))
    else
        return mat
    end
end

function get_Yi(L::Int, i::Int, tn = true)
    if i < 1 || i > L
        error("Index i must be in the range [1, L]")
    end
    sigma_y = [0 -1im; 1im 0]
    I_left = Matrix{Float64}(I, 2^(i-1), 2^(i-1))
    I_right = Matrix{Float64}(I, 2^(L-i), 2^(L-i))
    mat = kron(I_left, sigma_y, I_right)
    if tn == true
        return reshape(mat,Tuple([2 for k=1:2L]))
    else
        return mat
    end
end


function get_Zi(L::Int, i::Int, tn = true)
    if i < 1 || i > L
        error("Index i must be in the range [1, L]")
    end
    sigma_z = [1 0; 0 -1]
    I_left = Matrix{Float64}(I, 2^(i-1), 2^(i-1))
    I_right = Matrix{Float64}(I, 2^(L-i), 2^(L-i))
    mat = kron(I_left, sigma_z, I_right)
    if tn == true
        return reshape(mat,Tuple([2 for k=1:2L]))
    else
        return mat
    end
end

function Heisenberg_Ham(L::Int,Delta,tn = false)
    shape = Tuple([2 for k=1:2L])
    out = zeros(Complex,(2^L, 2^L))
    XX = [get_Xi(L,i,false) for i = 1:L]
    YY = [get_Yi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out = out + XX[i]*XX[i+1] + YY[i]*YY[i+1] + Delta*ZZ[i]*ZZ[i+1]
    end
    out = out + XX[L]*XX[1] + YY[L]*YY[1] + Delta*ZZ[L]*ZZ[1]
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

function XXZ_Ham(L::Int,Delta,tn = false)
    shape = Tuple([2 for k=1:2L])
    out = zeros(Complex,(2^L, 2^L))
    XX = [get_Xi(L,i,false) for i = 1:L]
    YY = [get_Yi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out = out - XX[i]*XX[i+1] - YY[i]*YY[i+1] + Delta*ZZ[i]*ZZ[i+1]
    end
    out = out - XX[L]*XX[1] - YY[L]*YY[1] + Delta*ZZ[L]*ZZ[1]
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

function Heisenberg_Ham3(L::Int,gamma,tn = false)
    fac = - 1/(2*pi) * (L/(2*pi))
    if gamma !=0 
        fac = (-gamma/(2*pi*sin(gamma)))* (L/(2*pi))
    end
    shape = Tuple([2 for k=1:2L])
    out = zeros(Complex,(2^L, 2^L))
    XX = [get_Xi(L,i,false) for i = 1:L]
    YY = [get_Yi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out = out + XX[i]*XX[i+1] + YY[i]*YY[i+1] -cos(gamma)*ZZ[i]*ZZ[i+1]
    end
    out = out + XX[L]*XX[1] + YY[L]*YY[1] -cos(gamma)*ZZ[L]*ZZ[1]
    if tn == true
        return reshape(out,shape) *fac
    else
        return out* fac
    end
end

function modN(n,N)
    out = mod(n,N)
    if out == 0
        out = out + 1
    end
    return out
end

function Heisenberg2_Ham(L::Int,Jc,tn = false)
    shape = Tuple([2 for k=1:2L])
    out = zeros(Complex,(2^L, 2^L))
    XX = [get_Xi(L,i,false) for i = 1:L]
    YY = [get_Yi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]
    for i = 0:L-1
        out = out + XX[i+1]*XX[mod(i+1,L)+1] + YY[i+1]*YY[mod(i+1,L)+1] + ZZ[i+1]*ZZ[mod(i+1,L)+1] + 
             Jc*(XX[i+1]*XX[mod(i+2,L)+1] + YY[i+1]*YY[mod(i+2,L)+1] + ZZ[i+1]*ZZ[mod(i+2,L)+1])
    end
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

function Ising_Ham(L::Int,tn = false)
    shape = Tuple([2 for k=1:2L])
    out = zeros(Complex,(2^L, 2^L))
    XX = [get_Xi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out = out - ZZ[i]*ZZ[i+1] - XX[i]
    end
    out = out - ZZ[L]*ZZ[1] - XX[L]
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

function Ising_Ham_tw(L::Int,tn = false)
    shape = Tuple([2 for k=1:2L])
    out = zeros(Complex,(2^L, 2^L))
    XX = [get_Xi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out = out - ZZ[i]*ZZ[i+1] - XX[i]
    end
    out = out + ZZ[L]*ZZ[1] - XX[L]
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

function Potts_Ham(L,tn = false)
    shape = Tuple([3 for k=1:2L])
    out = zeros(Complex,(3^L, 3^L))
    cXX = [get_cXi(L,i,false) for i = 1:L]
    cZZ = [get_cZi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out = out - cXX[i]*cXX[i+1] - cZZ[i]
    end
    out = out - cXX[L]*cXX[1] - cZZ[L]
    out = (out + out')/2
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

function Ashkin_Teller_Ham(L,lambda,beta,tn = false)
    shape = Tuple([2 for k=1:4L])
    out = zeros(4^L,4^L)
    XX = [get_Xi(2L,i,false) for i =1:2L]
    ZZ = [get_Zi(2L,i,false) for i =1:2L]
    for i = 1:L-1 
        out = out - ZZ[2i-1] - ZZ[2i] - lambda * ZZ[2i-1]*ZZ[2i] -
             beta*(XX[2i-1]*XX[2i+1]+XX[2i]*XX[2i+2]+lambda*XX[2i-1]*XX[2i]*XX[2i+1]*XX[2i+2])
    end
    out = out - ZZ[2L-1] - ZZ[2L] - lambda*ZZ[2L-1]*ZZ[2L] - beta*(XX[2L-1]*XX[1]+XX[2L]*XX[2]+lambda*XX[2L-1]*XX[2L]*XX[1]*XX[2])
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

function Staggered_XXZ_Ham(L,lambda,beta,tn = false)
    shape = Tuple([2 for k=1:4L])
    out = zeros(4^L,4^L)
    XX = [get_Xi(2L,i,false) for i =1:2L]
    YY = [get_Yi(2L,i,false) for i =1:2L]
    ZZ = [get_Zi(2L,i,false) for i =1:2L]
    for i = 1:L-1 
        out = out - XX[2i-1]*XX[2i] - YY[2i-1]*YY[2i] + lambda*ZZ[2i-1]*ZZ[2i] - beta*(XX[2i]*XX[2i+1]+YY[2i]*YY[2i+1]-lambda*ZZ[2i]*ZZ[2i+1])
    end
    out = out - XX[2L-1]*XX[2L] - YY[2L-1]*YY[2L] + lambda*ZZ[2L-1]*ZZ[2L] - beta*(XX[2L]*XX[1]+YY[2L]*YY[1]-lambda*ZZ[2L]*ZZ[1])
    if tn == true
        return reshape(out,shape)
    else
        return out
    end
end

## 



