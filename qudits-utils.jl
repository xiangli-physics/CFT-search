using LinearAlgebra
using GenericLinearAlgebra
using TensorOperations
using NLsolve
using PyPlot
using JLD2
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
using Polynomials
using LaTeXStrings

## constant 

const sigma_x = [0 1; 1 0];
const sigma_y = [0 -1im; 1im 0];
const sigma_z = [1 0; 0 -1]; 
const id2 = [1 0; 0 1]; 

## math: 

function h(x)
    return - x * log(x) - (1-x) * log(1-x) 
end

function get_cluster_stat(arr,gap)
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

function get_cluster_arr(arr, gap; to_val = false)
    index = [] 
    arr_out = []
    nn = length(arr)
    for i = 1:nn 
        p = 0
        if to_val
            val = string_to_val(arr[i])
        else
            val = arr[i]
        end
        for val_old in arr_out 
            if norm(val .- val_old) < gap 
            p = 1; break 
            end
        end
        if p == 0
            push!(arr_out, val)
            push!(index, i)
        end

    end
    return arr_out, index
end

function polyfitJ(x, y, n)
    A = [ float(x[i])^p for i = 1:length(x), p = 0:n ]
    A \ y
end

function linear_fit(x,y;d = 3)
    p = fit(x, y, 1)
    RSS = sum((y .- p.(x)) .^ 2)
    TSS = sum((y .- mean(y)) .^ 2)

    return p, round(1 - RSS / TSS,digits = d)
end

# matrix and tensor operation
# matrix specifically means a rank 2 tensor 

function log_reg(x;ep = 1e-14, val = log(ep))
    if x > ep 
        return log(x)
    else
        return val
    end
end

function xlog(x;ep = 1e-14, val = ep*log(ep))
    if x > ep 
        return x * log(x)
    else
        return val 
    end
end

function logU(A)
    S, U = eigen(A)
    D = map(x -> abs(log(x)) < 3 ? log(x) : log(x) - 1im * pi, S)
    return U * diagm(D) * U'
end

function logmat(A; ep = 1e-14,val = log(ep))
    S, U = eigen(A)
    D = map(x -> abs(x) > ep ? log(x) : val, S)
    return U * diagm(D) * U'
end

function invmat(A; ep = 1e-13, val = 1/ep)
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

function com_mat(A,B)
    return A*B - B*A 
end

## tensor 

function vec2tn(vec,d,N)
    return reshape(vec, ntuple(_->d,N))
end

function tn2vec(psi)
    dim = prod(size(psi))
    return reshape(psi,dim)
end

function reorder_tn(T, left_inds; N = ndims(T))
    right_inds = setdiff(1:N,left_inds)
    permutation = [left_inds...,right_inds...]
    return permutedims(T,permutation), permutation, right_inds
end

function tn2mat_reorder(A,left_inds; shape = size(A), N = ndims(A))
#=
    Given a tensor A_{a_1,a_2,...,a_N} 
    reshape it to a matrix A_{\mu_L,\mu_R},
    where mu_L, the row index, labels (a_i,a_j,...,) 
    with i, j, .., specificed by left 
=#
    A_reorder, permutation, right_inds = reorder_tn(A, left_inds; N = N)
    dimL = prod([shape[i] for i in left_inds])
    dimR = prod([shape[i] for i in right_inds])
    return reshape(A_reorder,(dimL,dimR)), permutation
end

function tn2mat_op(A)
    # a simplified version of tn2mat for operators 
    shape = size(A)
    N = div(ndims(A),2)
    d = prod(shape[1:N])
    return reshape(A,(d,d))
end

function tr_tn(A, reg)
    # A is an operator in an tensor form, you want to trace out reg; 
    N = ndims(A)
    reg = collect(Int, reg)
    if N % 2 !=0 
        error("The operator isn't a square matrix in the non-tensor form")
    else
        L = div(N,2)
    end
    
    left_ind = collect(1:L)
    right_ind = left_ind  
    remain_ind = setdiff(left_ind,reg) 
    for index in remain_ind 
        left_ind = replace(left_ind,index => - index)
        right_ind = replace(right_ind,index => - index-L)
    end

    return ncon([A],[[left_ind;right_ind]])
end

function extend_tn(T, reg, reg_ext, shape_ext; N = length(shape_ext))
    T_leg = [-reg; (-reg .- N)]
    reg_comp = setdiff(reg_ext,reg)
    comp_legs = [[-k, -k-N] for k in reg_comp]
    legs = [[T_leg]; comp_legs]
    Ids = [I(shape_ext[i]) for i in reg_comp]
    tensors = [[T]; Ids]
    return ncon(tensors,legs)
end

function extend_op(A, reg, shape_full; N = length(shape_full), mat = true)

    right_inds = setdiff(1:N,reg)
    permutation = [reg..., right_inds...]

    dims_reg = [shape_full[i] for i in reg]
    dims_R = [shape_full[i] for i in right_inds]
    d_R = prod(dims_R)

    Aext_reorder = reshape(kron(I(d_R),A), Tuple([dims_reg;dims_R;dims_reg;dims_R]) )

    out = permutedims(Aext_reorder,Tuple([invperm(permutation);(invperm(permutation) .+ N)]))

    if mat 
        d = prod(shape_full)
        return reshape(out,(d,d))
    else
        return out 
    end
end

function apply_ops_psi(ops, psi; N = ndims(psi))
    # ops = [op1, op2, ..., opN]
    # each op_i is an d_i' x d_i matrix. 
    return ncon([ops; [psi]], [[[-i,i] for i = 1:N]; [[i for i = 1:N]]])
end

## entanglement 

function get_S(psi,reg)
    psi_mat = tn2mat_reorder(psi, reg)[1]
    _, D, _ = svd(psi_mat)
    return sum([p > 1e-14 ? -2 * p^2 * log(p) : 0 for p in D])
end

function get_Kpsi(psi,reg; ep = 1e-7, val = log(ep), shape = size(psi), N = ndims(psi))
    psi_mat, p = tn2mat_reorder(psi, reg; shape = shape, N = N)
    U, S, Vt = svd(psi_mat, full=false)
    D = map(x -> x > ep ? - 2 * x * log(x) : -2 * exp(val) * val, S)
    Kpsi_mat = U * Diagonal(D) * Vt'
    Kpsi_reorder = reshape(Kpsi_mat,shape[p])
    return permutedims(Kpsi_reorder, invperm(p))
end

function get_IMF_psi(psi,reg, t; ep = 1e-7, val = log(ep), shape = size(psi), N = ndims(psi))
    psi_mat, p = tn2mat_reorder(psi, reg; shape = shape, N = N)
    U, S, Vt = svd(psi_mat, full=false)
    D = map(x -> x > ep ? x * x^(2im*t) : val^(2im*t) * val, S)
    IMF_psi_mat = U * Diagonal(D) * Vt'
    IMF_psi_reorder = reshape(IMF_psi_mat,shape[p])
    return permutedims(IMF_psi_reorder, invperm(p))
end

function get_var_K(psi,reg; ep = 1e-7, val = log(ep))
    Kpsi = get_Kpsi(psi,reg; ep = ep, val = val)
    S = real(dot(psi,Kpsi))
    return ([norm(Kpsi - S * psi)^2, S])
end

function get_ins_psi(psi,reg,t; shape = size(psi), N = ndims(psi))
    psi_mat, p = tn2mat_reorder(psi, reg; shape = shape, N = N)
    U, S, Vt = svd(psi_mat, full=false)
    D = map(x -> x > 1e-14 ? x * exp(1im*x^2*t) : 1e-14 * exp(1im*t*1e-14), S)
    ins_psi_mat = U * Diagonal(D) * Vt'
    ins_psi_reorder = reshape(ins_psi_mat,shape[p])
    return permutedims(ins_psi_reorder, invperm(p))
end

function get_rho(psi,reg; shape = size(psi), N = ndims(psi))
    psi_mat = tn2mat_reorder(psi, reg; shape = shape, N = N)[1]
    return psi_mat * psi_mat'
end

function get_K(psi,reg; ep = 1e-14, val = log(ep), shape = size(psi), N = ndims(psi), ext = false, mat =true)
    reg = sort(reg) 
    rho = get_rho(psi, reg; shape = shape, N = N)
    K = - logmat(rho; ep = ep, val = val)
    if ext 
        return extend_op(K, reg, shape; N = N, mat = mat)
    else
        return K
    end
end

function get_Kext(psi,reg;mat = true,ep = 1e-14, val = log(ep))
    shape = size(psi)
    N = ndims(psi)
    reg = sort(reg)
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
    Kext_reorder = reshape(kron(I(d_R),-logmat(psi_mat * psi_mat';ep = ep, val = val)), Tuple([dims_reg;dims_R;dims_reg;dims_R]) )

    out = permutedims(Kext_reorder,Tuple([invperm(permutation);(invperm(permutation) .+ N)]))

    if mat 
        d = prod(shape)
        return reshape(out,(d,d))
    else
        return out 
    end
end

function get_psi_mat_full(psi, reg;shape = size(psi), N = ndims(psi))

    psi_reorder, permutation, right_inds = reorder_tn(psi, reg; N = N)
    dims_reg = [shape[i] for i in reg]
    dims_R = [shape[i] for i in right_inds]
    d_reg = prod(dims_reg)
    d_R = prod(dims_R)
    psi_mat = reshape(psi_reorder, (d_reg,d_R))

    return psi_mat, permutation, dims_reg, dims_R, d_reg, d_R

end

function get_reduced_rho(rho,reg; N = div(ndims(rho),2))
    return tr_tn(rho,setdiff(1:N,reg))
end

function get_K_rho(rho,reg; ep = 1e-14, val = log(ep), N = div(ndims(rho),2), shape = size(rho)[1:N], dim = prod(shape[i] for i in reg), ext = false)
    
    rho_reg = get_reduced_rho(rho,reg; N = N) 
    K = - logmat(reshape(rho_reg,(dim,dim)); ep = ep, val = val)
    if ext
        return extend_op(K, reg, shape; N = N, mat = true)
    else
        return K
    end
end

## derivatives 

function get_partial_psi(psi,lambda)
    return lambda - real(dot(psi,lambda)) * psi 
end

function get_partial2_psi(psi,lambda_i,lambda_j) 
    g_i = real(dot(psi,lambda_i))
    g_j = real(dot(psi,lambda_j))
    g_ij = real(dot(lambda_i,lambda_j))
    return (3*g_i*g_j - g_ij)*psi - g_i*lambda_j - g_j*lambda_i 
end

function get_psi_decp(psi,reg; ep = 1e-7, val = ep, shape = size(psi), N = ndims(psi))
    # return S (array of the singular values) and vecs, a matrix, where vecs[a,b] = |a>_L \otimes |b>_R in the original Hilbert space. 
    
    psi_mat, permutation, _, _, d_reg, d_R = get_psi_mat_full(psi, reg; shape = shape, N = N)

    U, S, Vt = svd(psi_mat)
    mus = map(x -> x>ep ? x : val, S)

    n = length(S)
    shape2 = shape[permutation]
    inv_perm = invperm(permutation)

    vecs = [permutedims(reshape(U[:,a]*Vt[:,b]',shape2),inv_perm) for a = 1:n,b = 1:n]

    Kpsi_mat = U * Diagonal(-2 * mus .* log.(mus)) * Vt'
    Kpsi = permutedims(reshape(Kpsi_mat,shape2),inv_perm)

    d = d_reg * d_R
    Kext_reorder = reshape(kron(I(d_R), U * Diagonal(-2 * log.(mus)) * U'), (shape2...,shape2...))
    K_mat = reshape(permutedims(Kext_reorder,Tuple([inv_perm;(inv_perm .+ N)])),(d,d))

    return Kpsi, K_mat, mus, vecs
end

function get_partialK_psi(mus, vecs, lambda; g = real(sum(dot(vecs[a,a],lambda)*mus[a] for a = 1:length(mus))), delta = 1e-14)
    n = length(mus)
    shape = size(lambda)
    out = zeros(Complex,shape)
    for a = 1:n, b = 1:n 
        if a == b 
            out += -2 * (real(dot(vecs[a,a],lambda)) - g*mus[a]) * vecs[a,a]
        else
            if abs(mus[a] - mus[b]) > delta 
                Dab = - 2 * mus[b] * (log(mus[b]) - log(mus[a]))/(mus[b]^2 - mus[a]^2) * (mus[b] * dot(vecs[a,b], lambda) + mus[a]*dot(lambda,vecs[b,a]))
            else
                Dab = - (dot(vecs[a,b], lambda) - dot(lambda,vecs[b,a]))
            end
            out += Dab * vecs[a,b]
        end
    end
    return out 
end

function get_partial_Kpsi(psi,Kpsi,K_mat,mus,vecs,lambda; g = real(sum(dot(vecs[a,a],lambda)*mus[a] for a = 1:length(mus))), delta = 1e-14)

    shape = size(psi)
    dim = prod(shape)

    partialK_psi = get_partialK_psi(mus,vecs,lambda, g = g, delta = delta) 

    return partialK_psi - g * Kpsi + reshape(K_mat*reshape(lambda,dim),shape)
    
end

function get_partial_S(psi,lambda,reg)
    g = real( dot(psi,lambda) )
    Kpsi = get_Kpsi(psi,reg)
    return 2 * real(dot(Kpsi, lambda - g*psi))
end

function get_grad_S(psi, reg; basis = nothing)
    Kpsi = get_Kpsi(psi, reg)
    S = real(dot(psi, Kpsi))
    grad_S = 2 * (Kpsi - S * psi)
    if basis == nothing 
        return grad_S 
    else
        return real.([dot(st, grad_S) for st in basis])
    end
end

function get_partial2_S(psi,Kpsi,K_mat,mus,vecs,lambda_i,lambda_j; g_i = real(sum(dot(vecs[a,a],lambda_i)*mus[a] for a = 1:length(mus))),g_j = real(sum(dot(vecs[a,a],lambda_j)*mus[a] for a = 1:length(mus))), delta = 1e-14)

    g_ij = real(dot(lambda_i,lambda_j))

    partial_ij_psi = (3*g_i*g_j - g_ij)*psi - g_i*lambda_j - g_j*lambda_i 

    partial_j_psi = lambda_j - g_j * psi

    partial_i_Kpsi = get_partial_Kpsi(psi,Kpsi,K_mat,mus,vecs,lambda_i; g = g_i, delta = delta)

    return 2*real(dot(partial_ij_psi, Kpsi)+dot(partial_j_psi,partial_i_Kpsi))

end

function get_Hessian_S(psi,reg,basis; decp = nothing, ep = 1e-7, val = ep, delta = 1e-14, n = length(basis))
    
    # delta is to regulate the possible degenerate spectrum in K 
    # ep and val (if s < ep, then s -> val) is to regulate log(s). 

    Kpsi, K_mat, mus, vecs = decp === nothing ? get_psi_decp(psi, reg; ep=ep, val=val) : decp
    
    return [get_partial2_S(psi,Kpsi,K_mat,mus,vecs,basis[i],basis[j]; delta = delta) for i = 1:n, j = 1:n ]
end

function get_partial_S_num(psi,lambda,reg;delta = 1e-5)
    return (get_S(normalize(psi + delta*lambda),reg) - get_S(normalize(psi - delta*lambda),reg)) / (2*delta)
end

function get_partial2_S_num(psi,lambda1,lambda2,reg; delta = 1e-5)
    return (get_S(normalize(psi + delta*lambda1 + delta*lambda2),reg) - get_S(normalize(psi - delta*lambda1 + delta*lambda2),reg) - get_S(normalize(psi + delta*lambda1 - delta*lambda2),reg) + get_S(normalize(psi - delta*lambda1 - delta*lambda2),reg)) / (4 * delta^2)
end

function get_Hessian_S_num(psi,reg,basis; delta = 1e-5)
    n = length(basis)
    return [get_partial2_S_num(psi,basis[i],basis[j],reg; delta = delta) for i = 1:n,j = 1:n]
end

## EB 

function get_S_Delta(psi,reg1,reg2)
    return get_S(psi,reg1) - get_S(psi,reg2)
end

function get_MI(psi,A,B)
    return get_S(psi,A) + get_S(psi,B) - get_S(psi,[A;B])
end

function get_CMI(psi,A,B,C)
    return get_S(psi,[A;B]) + get_S(psi,[B;C]) - get_S(psi,[A;B;C]) - get_S(psi,B)
end

function get_A0(psi,B,C)
    return get_S(psi,[B;C]) + get_S(psi,C) - get_S(psi,B)
end

function get_A1(psi,B,C,D)
    return get_S(psi,[B;C]) + get_S(psi,[C;D]) - get_S(psi,B) - get_S(psi,D)
end

function get_sigma_A0(psi,B,C)
    A0psi = get_Kpsi(psi,[B;C]) + get_Kpsi(psi,C) - get_Kpsi(psi,B)
    A0 = abs(dot(psi, A0psi)) 
    return norm(A0psi - A0*psi), A0
end

function get_sigma_A1(psi,B,C,D)
    A1psi = get_Kpsi(psi,[B;C]) + get_Kpsi(psi,[C;D]) - get_Kpsi(psi,B) - get_Kpsi(psi,D)
    A1 = abs(dot(psi, A1psi)) 
    return norm(A1psi - A1*psi), A1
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

function cross_ratio_S1(N,a,b,c)
    return sin(pi*(a)/N) * sin(pi*(c)/N) / ( sin(pi*(a+b)/N) * sin(pi*(b+c)/N) )
end

function get_c_eta_D(psi,a,b,c)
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
    _, eta = get_c_eta_D(psi,a,b,c)
    return eta * get_Dpsi(psi,a,b,c) + (1-eta)*get_Ipsi(psi,a,b,c)
end

function get_err_KD(psi,a,b,c)
    CC, eta = get_c_eta_D(psi,a,b,c)
    KD_psi = eta * get_Dpsi(psi,a,b,c) + (1-eta)*get_Ipsi(psi,a,b,c)
    SD = dot(psi, KD_psi)
    return [norm(KD_psi - SD * psi), CC ,eta]
end

function get_partial_cD_num(psi,psi_pert,a,b,c,ep = 1e-5)
    psi_plus = normalize(psi + ep*psi_pert)
    psi_minus =  normalize(psi - ep*psi_pert)
    return (get_c_eta_D(psi_plus,a,b,c)[1] - get_c_eta_D(psi_minus,a,b,c)[1])/(2*ep) 
end

function get_partial2_cD_num(psi,psi1,psi2,a,b,c,ep = 1e-5)
    psi_pp = normalize(psi + ep*psi1 + ep*psi2)
    psi_pm = normalize(psi + ep*psi1 - ep*psi2)
    psi_mp = normalize(psi - ep*psi1 + ep*psi2)
    psi_mm = normalize(psi - ep*psi1 - ep*psi2)
    return (get_c_eta_D(psi_pp,a,b,c)[1] - get_c_eta_D(psi_pm,a,b,c)[1] - get_c_eta_D(psi_mp,a,b,c)[1] + get_c_eta_D(psi_mm,a,b,c)[1])/(4*ep^2)
end

function shift_op_tn(op, l; N = div(ndims(op), 2))
    return permutedims(op, [[mod1(j+l, N) for j = 1:N]; [N + mod1(j+l, N) for j = 1:N]])
end

function sum_op_tn(op; N = div(ndims(op), 2), lmin = 0, lmax = N-1, hs = [1.0 for _=lmin:lmax])
    return sum( hs[l+1] * shift_op_tn(op,l; N = N) for l = lmin:lmax) 
end


"""
Below are functions for translational invariant (ti) systems/states.

Functions involves sum K_{i,i+1} - K_i is are all for ti systems, as otherwise it is not meaningful to compute them.

Some functions have the argument `ti` that can be set to `false` for non translational invariant systems.
"""

function cyclic_psi(psi0; N = ndims(psi0))
    return sum( permutedims(psi0,[mod1(j+i-1, N) for j=1:N]) for i = 1:N )
end

function cyclic_op_tn(op_tn0; N = div(ndims(op_tn0), 2))
    return sum( shift_op_tn(op_tn0,l;N = N) for l = 0:N-1)
end

function get_sum_K21(psi; ti = true, ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2), N = ndims(psi), shape = size(psi), d=shape[1], mat = true)
    
    if ti 
        # One can let N > ndims(psi), to extend the support of the sum K2 - K1
        K1 = get_K(psi,[1]; ep = ep1, val = val1, shape = shape)
        K2 = get_K(psi,[1,2]; ep = ep2, val = val2, shape = shape)
        shape2 = ntuple(_->d, 2*N)
        K1_ext = reshape(kron(I(d^(N-1)), K1), shape2) 
        K2_ext = reshape(kron(I(d^(N-2)), K2), shape2) 

        opsum = cyclic_op_tn(K2_ext - K1_ext; N = N) 

        if mat 
            return reshape(opsum,(d^N,d^N))
        else
            return opsum 
        end
    else
        return sum(get_K(psi,[i,mod1(i+1,N)]; mat = mat, ep = ep2, val = val2, shape = shape, N = N, ext = true) - get_K(psi,[i]; mat = mat, ep = ep1, val = val1, shape = shape, N = N, ext = true) for i = 1:N)
    end
end

function get_sum_K21_psi(psi; ti = true, ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2), N = ndims(psi), shape = size(psi))
    
    if ti 
        K1psi = get_Kpsi(psi,[1]; ep = ep1, val = val1, shape = shape, N = N)
        K2psi = get_Kpsi(psi,[1,2]; ep = ep2, val = val2, shape = shape, N = N)
        return cyclic_psi(K2psi - K1psi)
    else
        return sum(get_Kpsi(psi,[i,mod1(i+1,N)]; ep = ep2,val = val2, shape = shape, N = N) - get_Kpsi(psi,[i]; ep = ep1,val = val1, shape = shape, N = N) for i = 1:N)
    end
end

function get_fac_c(N)
    return 3/(N*log(2*cos(pi/N)))
end

function get_c21(psi; N = ndims(psi))
    return get_S_Delta(psi,[1,2],[1]) * 3/log(2*cos(pi/N)) 
end

function get_Cpsi(psi; ti = true, N = ndims(psi), ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2))

   return get_sum_K21_psi(psi; ti = ti, ep1 = ep1, val1 = val1, ep2 = ep2, val2 = val2, N=N) *3/(N*log(2*cos(pi/N)))

end

function get_err_C(psi; ti = true, ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2))

    Cpsi = get_Cpsi(psi; ti = ti, ep1 = ep1, val1 = val1, ep2 = ep2, val2 = val2) 
    ave = real(dot(psi, Cpsi))

    return [norm(Cpsi - ave*psi), ave]
end

function get_var_C(psi; ti = true, ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2))

    err, c = get_err_C(psi; ti = ti, ep1 = ep1, val1 = val1, ep2 = ep2, val2 = val2)

    return [err^2, c]
end

function get_Hessian_S_Delta(psi, basis, A, B; epA = 1e-7, valA = log(epA), epB = 1e-7, valB = log(epB), deltaA = 1e-14, deltaB = 1e-14)
    return get_Hessian_S(psi, A, basis; ep = epA, val = valA, delta = deltaA) - get_Hessian_S(psi, B, basis; ep = epB, val = valB, delta = deltaB)
end

function get_Hessian_c_Delta(psi,basis; ep1 = 1e-7, val1 = log(ep1), ep2 = 1e-7, val2 = log(ep2), delta1 = 1e-14, delta2 = 1e-14, N = ndims(psi))
    return sum(get_Hessian_S_Delta(psi, basis, [i,mod1(i+1,N)], [i]; epA = ep2, valA = val2, epB = ep1, valB = val1, deltaA = delta2, deltaB = delta1) for i = 1:N) * 3/(N*log(2*cos(pi/N)))
end

function get_Hessian_c_Delta_num(psi,basis;ep = 1e-5)

    # both psi and basis are tensors 

    dim = length(basis)
    out = zeros(dim,dim)
    for i = 1:dim, j = 1:dim 
        out[i,j] = get_err_C(normalize(psi+ep*basis[i]+ep*basis[j]))[2] - 
        get_err_C(normalize(psi-ep*basis[i]+ep*basis[j]))[2] - 
        get_err_C(normalize(psi+ep*basis[i]-ep*basis[j]))[2] +
        get_err_C(normalize(psi-ep*basis[i]-ep*basis[j]))[2] 
    end
    
    return out/(2*ep)^2 
end

function get_L0(psi; ti = true, ep1 = 1e-14,val1 = log(ep1),ep2 = 1e-14,val2 = log(ep2), mat = true, N = ndims(psi))
    
    return get_sum_K21(psi; ti = ti, ep1 = ep1, val1 = val1, ep2 = ep2, val2 = val2, N=N, mat = mat) / (2*pi*tan(pi/N)) 

    # This normalization factor makes the spectrum integer spacing 
end

function get_L0_spec(psi; ti = true, ep1 = 1e-14,val1 = log(ep1),ep2 = 1e-14,val2 = log(ep2))
    L0 = get_L0(psi; ti = ti, ep1 = ep1,val1 = val1,ep2 = ep2, val2 = val2, mat = true)
    EE, _ = eigen(L0)
    return [EE .- EE[1], EE[1]]
end 

function get_M10rec(psi; ep = 1e-14, val = log(ep), N = ndims(psi), shape = size(psi))
    return sum((j+1) * get_K(psi,[j,mod1(j+1,N)]; ep = ep,val = val, shape = shape, N = N, ext = true, mat = true) for j = 1:N)
end

function get_Prec(psi; ep1 = 1e-14, val1= log(ep1),ep2 = 1e-14, val2= log(ep2), fac = 1, N = ndims(psi), shape = size(psi))

    dim = prod(shape)
    out = zeros(Complex,(dim,dim))
    
    K2s = [get_K(psi,[j,mod1(j+1,N)]; ep = ep2,val = val2,shape = shape, N = N, ext = true, mat = true) for j = 1:N]
    K1s = [get_K(psi,[j]; ep = ep1,val = val1,shape = shape, N = N, ext = true, mat = true) for j = 1:N]
    Kps = [K2s[j] - 1/2*K1s[j] - 1/2*K1s[mod1(j+1,N)] for j = 1:N]

    for j = 1:N 
        out -= com_mat(Kps[j], Kps[mod1(j+1,N)])
    end

    return out * 1im / pi^2 * (N/(2*pi))^fac

end

function get_Drec(psi; ep1 = 1e-14, val1= log(ep1),ep2 = 1e-14, val2= log(ep2), N = ndims(psi), shape = size(psi))

    dim = prod(size(psi))
    out = zeros(Complex,(dim,dim))
    
    K2s = [get_K(psi,[j,mod1(j+1,N)]; ep = ep2,val = val2,shape = shape, N = N, ext = true, mat = true) for j = 1:N]
    K1s = [get_K(psi,[j]; ep = ep1,val = val1,shape = shape, N = N, ext = true, mat =true) for j = 1:N]
    Kps = [K2s[j] - 1/2*K1s[j] - 1/2*K1s[mod1(j+1,N)] for j = 1:N]

    for j = 1:N 
        out -= com_mat(Kps[j], Kps[mod1(j+1,N)]) * (mod1(j+3/2,N)) 
        out -= com_mat(K1s[j]+K1s[mod1(j+1,N)], Kps[j]) / 4 
    end

    return out * 1im / pi^2 

end

function get_sigma_L2(psi; ep = 1e-7, val = log(ep), shape = size(psi), N = ndims(psi))
    l = div(N, 4)
    intv = collect(1:l)
    L2psi = (get_Kpsi(psi,intv; ep = ep, val = val, shape = shape, N = N) - get_Kpsi(psi,intv .+ l; ep = ep, val = val, shape = shape, N = N) + get_Kpsi(psi,intv .+ 2*l; ep = ep, val = val, shape = shape, N = N) - get_Kpsi(psi,intv .+ 3*l; ep = ep, val = val, shape = shape, N = N))*3/8
    S2 = dot(L2psi,psi)
    return norm( L2psi - S2*psi )^2
end

function get_alpha(n)
    return n*(n^2-1)^2/192 * (2*polygamma(0,1/2) - polygamma(0,(n+1)/(2*n)) - polygamma(0,(n-1)/(2*n)))
end

function get_c_L2(psi)
    return get_sigma_L2(psi)/get_alpha(2)/2
end

function get_L0_rho(rho; ti = true, ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2), N = div(ndims(rho),2), d = size(rho)[1], shape = ntuple(i -> size(rho, i), N), mat = true)

    if ti 
        K1 = get_K_rho(rho, [1]; ep = ep1, val = val1, N = N, shape = shape, dim = d, ext = false)
        K2 = get_K_rho(rho, [1,2]; ep = ep2, val = val2, N = N, shape = shape, dim = d^2, ext = false)  

        shape2 = ntuple(_->d, 2*N)
        K1_ext = reshape(kron(I(d^(N-1)), K1), shape2) 
        K2_ext = reshape(kron(I(d^(N-2)), K2), shape2) 

        opsum = cyclic_op_tn(K2_ext - K1_ext; N = N) / (2*pi*tan(pi/N)) 
        
        if mat 
            return reshape(opsum,(d^N,d^N))
        else
            return opsum 
        end

    else
        return sum(get_K_rho(rho,[i,mod1(i+1,N)]; ep = ep2, val = val2, N = N ,shape = shape, dim = d^2, ext = true) - get_K_rho(rho,[i]; ep = ep1, val = val1, N = N ,shape = shape, dim = d, ext = true) for i = 1:N) / (2*pi*tan(pi/N))
    end

end

function get_err_C_rho(rho; ep1 = 1e-14, val1 = log(ep1), ep2 = 1e-14, val2 = log(ep2), N = div(ndims(rho),2), d = size(rho)[1])
    
    rho_mat = reshape(rho, (d^N, d^N))

    c_hat = get_L0_rho(rho; ep1 = ep1, val1 = val1, ep2 = ep2, val2 = val2, N = N, d = d, mat = true) * (2*pi*tan(pi/N)) * 3/(N*log(2*cos(pi/N)))

    ave = real(tr(c_hat * rho_mat))

    return [sqrt(abs(tr(c_hat * c_hat * rho_mat) - ave^2)), ave]

end

function get_rs(a,b,c)
    ra = -(cos(c) - cos(b))/(sin(b)*sin(c))
    rb = (cos(c) - cos(a))/(sin(c)*sin(a))
    rc = -(cos(b) - cos(a))/(sin(b)*sin(a))
    return -[ra,rb,rc] /rb
end 

function gauge_fix_psi_ti(psi; N = ndims(psi))
    rho = get_rho(psi,[1])
    _, U = eigen(rho; sortby = real); 
    return ncon([[U' for _ = 1:N]; [psi]], [[[-i, i] for i = 1:N]; [[i for i = 1:N]]])
end

function apply_op_psi_ti(op,psi; N = ndims(psi))
    return ncon([[op for _ = 1:N]; [psi]], [[[-i, i] for i = 1:N]; [[i for i = 1:N]]])
end


## models 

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

function get_Ising_hmt(L; J = -1.0, hx = -1.0, hz = 0.0, bc = 1)
    XX = [get_Xi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]

    out = sum(J * ZZ[i]*ZZ[i+1] + hx * XX[i] + hz * ZZ[i] for i = 1:L-1)
    out += hx*XX[L] + hz*ZZ[L] + bc * J * ZZ[L] * ZZ[1] 
    
    return out 

end

function get_XXZ_hmt(L, Delta; J = 1.0, bc = 1)

    XX = [get_Xi(L,i,false) for i = 1:L]
    YY = [get_Yi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]

    out = sum(J * XX[i]*XX[i+1] + J * YY[i]*YY[i+1] + Delta * ZZ[i]*ZZ[i+1] for i = 1:L-1)

    out += (J * XX[L]*XX[1] + J * YY[L]*YY[1] + Delta*ZZ[L]*ZZ[1]) * bc 
    
    return out

end

function get_Ising_hmt_twisted(L::Int; bdy = 1)
    out = zeros(2^L, 2^L)
    XX = [get_Xi(L,i,false) for i = 1:L]
    ZZ = [get_Zi(L,i,false) for i = 1:L]
    for i = 2:L
        out = out - ZZ[i-1]*ZZ[i] - XX[i]
    end
    if bdy == 1
        out = out - ZZ[L]*ZZ[1] - XX[1]
    elseif bdy == 2
        out = out + ZZ[L]*ZZ[1] - XX[1]
    elseif bdy == 3
        out = out - ZZ[L]*XX[1]
    else
        error("bdy = 1,2,3 for trivial, twisted, non-invertible defect.")
    end
    return out 
end

function get_Potts_hmt(L)
    out = zeros(Complex,(3^L, 3^L))
    cXX = [get_cXi(L,i,false) for i = 1:L]
    cZZ = [get_cZi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out = out - cXX[i]*cXX[i+1] - cZZ[i]
    end
    out = out - cXX[L]*cXX[1] - cZZ[L]
    out = (out + out')/2

    return out 
end

function get_chiral_Potts_hmt(L, h, theta, phi; J = 1)
    out = zeros(Complex,(3^L, 3^L))
    cXX = [get_cXi(L,i,false) for i = 1:L]
    cZZ = [get_cZi(L,i,false) for i = 1:L]
    for i = 1:L-1
        out -= J* exp(1im * theta)*cZZ[i]*cZZ[i+1] + h * exp(1im*phi) * cXX[i]
    end
    out -= J * exp(1im * theta)*cZZ[L]*cZZ[1] + h * exp(1im*phi) * cXX[L]
    out += out'
    return out/2 
end

function get_AT_hmt(L,lambda,beta)
    out = zeros(4^L,4^L)
    XX = [get_Xi(2L,i,false) for i =1:2L]
    ZZ = [get_Zi(2L,i,false) for i =1:2L]
    for i = 1:L-1 
        out = out - ZZ[2i-1] - ZZ[2i] - lambda * ZZ[2i-1]*ZZ[2i] -
             beta*(XX[2i-1]*XX[2i+1]+XX[2i]*XX[2i+2]+lambda*XX[2i-1]*XX[2i]*XX[2i+1]*XX[2i+2])
    end
    out = out - ZZ[2L-1] - ZZ[2L] - lambda*ZZ[2L-1]*ZZ[2L] - beta*(XX[2L-1]*XX[1]+XX[2L]*XX[2]+lambda*XX[2L-1]*XX[2L]*XX[1]*XX[2])
    return out
end

function get_staggered_XXZ_hmt(L,lambda,beta)
    out = zeros(4^L,4^L)
    XX = [get_Xi(2L,i,false) for i =1:2L]
    YY = [get_Yi(2L,i,false) for i =1:2L]
    ZZ = [get_Zi(2L,i,false) for i =1:2L]
    for i = 1:L-1 
        out = out - XX[2i-1]*XX[2i] - YY[2i-1]*YY[2i] + lambda*ZZ[2i-1]*ZZ[2i] - beta*(XX[2i]*XX[2i+1]+YY[2i]*YY[2i+1]-lambda*ZZ[2i]*ZZ[2i+1])
    end
    out = out - XX[2L-1]*XX[2L] - YY[2L-1]*YY[2L] + lambda*ZZ[2L-1]*ZZ[2L] - beta*(XX[2L]*XX[1]+YY[2L]*YY[1]-lambda*ZZ[2L]*ZZ[1])
    return out 
end

function get_ci_JW(L::Int; tn = false)
    XX = [get_Xi(L,i,tn) for i = 1:L]
    YY = [get_Yi(L,i,tn) for i = 1:L]
    ZZ = [get_Zi(L,i,tn) for i = 1:L]
    ci = [[(XX[1]-1im*YY[1])];[reduce(*,ZZ[1:i-1])*(XX[i]-1im*YY[i]) for i = 2:L]]/2
    cidagger = [[(XX[1]+1im*YY[1])];[reduce(*,ZZ[1:i-1])*(XX[i]+1im*YY[i]) for i = 2:L]]/2
    return ci, cidagger
end

function get_TCI_hmt(L::Int,J, U)

    phi = (1 + sqrt(5))/2

    II = I(2^L)
    out = zeros(Complex,(2^L, 2^L))
    XX = [get_Xi(L,i,false) for i = 1:L]
    Ni = [(II - get_Zi(L,i,false))/2 for i = 1:L]

    for i = 1:L
        out += J * (Ni[mod1(i-1,L)] + Ni[mod1(i+1,L)] - II - Ni[mod1(i-1,L)] * Ni[mod1(i+1,L)] * (phi^(-3/2)*XX[i] + phi^(-3) * Ni[i] + (1 + phi^(-2))*II ) ) 

        out += U * ( II - Ni[i] ) * ( II - Ni[mod1(i+1,L)])
    end

    return out
end

function get_toric_octahedron_hmt(; h = 0.0, g = 0.0)
    L = 12

    XX = [get_Xi(L, i, false) for i = 1:L]
    ZZ = [get_Zi(L, i, false) for i = 1:L]

    stars = [
        [1, 2, 3, 4],
        [9, 10, 11, 12],
        [1, 5, 6, 9],
        [4, 5, 8, 12],
        [3, 7, 8, 11],
        [2, 6, 7, 10],
    ]

    faces = [
        [1, 4, 5],
        [4, 3, 8],
        [3, 2, 7],
        [2, 1, 6],
        [9, 12, 5],
        [12, 11, 8],
        [11, 10, 7],
        [10, 9, 6],
    ]

    out = zeros(2^L, 2^L)

    for star in stars
        out -= prod(XX[e] for e in star)
    end

    for face in faces
        out -= prod(ZZ[e] for e in face)
    end

    out -= h * sum(XX)
    out -= g * sum(ZZ)

    return out
end


E_Ising = [0.0, 0.125, 1.0, 1.125, 1.125, 2.0, 2.0, 2.0, 2.0, 2.125, 2.125, 2.125, 3.0, 3.0, 3.0, 3.0, 3.0, 3.125, 3.125, 3.125, 3.125, 3.125, 3.125, 4.0, 4.0, 4.0, 4.0, 4.0, 4.125, 4.125, 4.125, 4.125, 4.125, 5.0, 5.0, 5.0, 5.0, 5.0, 5.125, 5.125, 5.125, 5.125, 6.0, 6.0, 6.0, 6.125, 6.125, 6.125, 6.125, 7.0]

# Free boson Z_circ(r) truncated and expanded
# p_L = m/(2r) + n r,   p_R = m/(2r) - n r
# Z = (1 / (η(q) η( q̄ ))) * ∑ q^(½ p_L^2) q̄^(½ p_R^2)
# with η(q)^(-1) = q^(-1/24) * ∑_{s≥0} p(s) q^s  (p(s) = partition numbers)

# --- integer partition numbers up to S using Euler's pentagonal recurrence
function partitions_up_to(S::Int)
    p = Vector{BigInt}(undef, S + 1)
    p[1] = 1 # p(0) = 1
    for n in 1:S
        acc = big(0)
        k = 1
        while true
            g1 = k * (3k - 1) ÷ 2
            g2 = k * (3k + 1) ÷ 2
            sgn = isodd(k) ? 1 : -1
            if n - g1 < 0; break; end
            acc += sgn * p[n - g1 + 1]
            if n - g2 >= 0
                acc += sgn * p[n - g2 + 1]
            end
            k += 1
        end
        p[n + 1] = acc
    end
    return p  # p[s+1] = p(s) for s = 0..S
end

#=
    freeboson_Zlist(r, N, M; orderL=6, orderR=6, digits=12)

Return a vector of `[f, k, l]` entries for the truncated partition function
of a compact free boson on a circle of radius `r`.

- `(n,m)` are summed with `|n| < N` and `|m| < M`.
- Oscillator factors from `1/(η(q)η(q̄))` are included up to `orderL`/`orderR`
  in the left/right powers respectively.
- Exponents are `k = ½ p_L^2 - 1/24 + s`, `l = ½ p_R^2 - 1/24 + t`
  with `s=0..orderL`, `t=0..orderR`.
- Because `k,l` can be fractional, equal exponents are merged after rounding
  to `digits` decimal places.
=#

function freeboson_Zlist(r::Real, N::Int, M::Int; orderL::Int=6, orderR::Int=6, digits::Int=12)
    # base (k0,l0) from the finite (n,m) sum
    base = Tuple{Float64,Float64}[]
    for n in (-(N-1)):(N-1), m in (-(M-1)):(M-1)
        pL = m/(2r) + n*r
        pR = m/(2r) - n*r
        k0 = 0.5 * pL^2 - 1/24
        l0 = 0.5 * pR^2 - 1/24
        push!(base, (k0, l0))
    end

    # oscillator (1/η) coefficients
    pLcoeff = partitions_up_to(orderL)  # pLcoeff[s+1] = p(s)
    pRcoeff = partitions_up_to(orderR)  # pRcoeff[t+1] = p(t)

    # accumulate coefficients of q^k q̄^l
    prec = 10.0^digits
    counts = Dict{Tuple{Int,Int}, BigInt}()

    for (k0, l0) in base
        for s in 0:orderL, t in 0:orderR
            f = pLcoeff[s+1] * pRcoeff[t+1]
            if f == 0; continue; end
            k = k0 + s
            l = l0 + t
            ks = round(Int, k * prec)   # quantize exponents to merge equal terms
            ls = round(Int, l * prec)
            counts[(ks, ls)] = get(counts, (ks, ls), big(0)) + f
        end
    end

    # convert back to a sorted list [f, k, l]
    out = Vector{Tuple{BigInt,Float64,Float64}}()
    for ((ks, ls), f) in counts
        push!(out, (f, ks/prec, ls/prec))
    end
    sort!(out, by = x -> (x[2], x[3]))
    # return exactly the shape you asked for: Vector{Vector}
    return [[f, k, l] for (f, k, l) in out]
end

function get_free_boson_spec(r, N, M; orderL=6, orderR=6, digits=8)
    list = freeboson_Zlist(r, N, M; orderL=orderL, orderR=orderR, digits=digits)

    spec_analytic = []
    for i = 1:100 
        arr = list[i]
        for _ = 1:Int(arr[1])
            push!(spec_analytic, arr[2] + arr[3] + 1/12)
        end
    end
    sort!(spec_analytic)
    return spec_analytic
end

function get_gs(H)
    _, vecs = eigen(H)
    return vecs[:,1]
end

function get_gs_tn(H,shape)
    _, vecs = eigen(H)
    return reshape(vecs[:,1],shape)
end

function scale_spec(EE,i,j,gap,E0)
    return (EE .- EE[1]) * gap/(EE[j]-EE[i]) .+ E0 
end

function gauge_fix_vector(vec)
    i = findfirst(!iszero, vec)
    if isnothing(i)
        return vec
    else
        return vec / sign(vec[i])
    end
end
