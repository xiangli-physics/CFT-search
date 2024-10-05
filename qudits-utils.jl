using LinearAlgebra
using TensorOperations
using NLsolve
using PyPlot
using Plots
using Statistics
using SpecialFunctions
using Kronecker
using ProgressMeter
using CSV
using DataFrames
using Dates
using Combinatorics

# matrix and tensor operation
# matrix specifically means a rank 2 tensor 

function logmat(A)
    S, U = eigen(A)
    D = map(x -> abs(x) > 1e-14 ? log(x) : log(1e-14), S)
    return U * diagm(D) * U'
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

## general EB stuff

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
    return get_entropy(psi,[B;C]) + get_entropy(psi,[B;D]) - get_entropy(psi,B) - get_entropy(psi,D)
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

function get_var_Hrec(psi)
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






