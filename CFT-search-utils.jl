include("qudits-utils.jl") 

function string_to_val(s)
    return eval(Meta.parse(s))
end

function truncate_low(psi,d_new)
    # The state has to be trans. invariant 
    # current it is for 4 sites 
    U, S, _ = svd(tn2mat_reorder(psi, [1])[1])
    d = size(psi)[1]
    # println(U, S)
    U = transpose(U[:, [i for i = (d-d_new+1):d]])
    psi2 = reshape(kron(U, U, U, U) * reshape(psi, d^4), (d_new, d_new, d_new, d_new))
    return normalize(psi2)
end

function truncate_high(psi,d_new)
    # The state has to be trans. invariant 
    # current it is for 4 sites 
    U, S, _ = svd(tn2mat_reorder(psi, [1])[1])
    d = size(psi)[1]
    # println(U, S)
    U = transpose(U[:, [i for i = 1:d_new]])
    psi2 = reshape(kron(U, U, U, U) * reshape(psi, d^4), (d_new, d_new, d_new, d_new))
    return normalize(psi2)
end

# For L = 2 and 3, one can just use TI_ORBITS2, TI_BASIS2 and TI_ORBITS3, TI_BASIS3. 

function setup_ti(d,L = 4;use_old = true)
    if L == 4 && use_old
        if d == 2 
            println("Using old version ti orbits and basis")
            return TI_ORBITS2, TI_BASIS2 
        elseif d == 3
            println("Using old version ti orbits and basis")
            return TI_ORBITS3, TI_BASIS3 
        else
            orbits = get_ti_orbits_L(d,L)
            basis = get_ti_basis_L(d,L,orbits)
        end
    else 
        orbits = get_ti_orbits_L(d,L)
        basis = get_ti_basis_L(d,L,orbits)
    end
    return orbits, basis 
end 

function get_ti_orbits_L(d, L)
    
    index_set = Set(Iterators.product(fill(1:d, L)...))
    orbits = []
    
    while !isempty(index_set)

        t0 = first(index_set)
        arr = [t0]
        delete!(index_set, t0)
        t_new = t0
        
        while true

            t_new = (t_new[2:end]..., t_new[1])
            
            if t_new == t0
                break
            end
            
            if t_new in index_set
                push!(arr, t_new)
                delete!(index_set, t_new)
            else
                break
            end
        end
        
        push!(orbits, [arr,length(arr)])
    end
    return orbits
end

function get_ti_basis_L(d,L,orbits)
    # This gives all the TI state basis states 
    psi0 = zeros(ntuple(i -> d, L))
    n = length(orbits)
    out = []
    for i = 1:n
        indices, m = orbits[i]
        psi = copy(psi0)
        #println("i = ",i)
        for index in indices 
            psi[index...] = 1/sqrt(m)
            #println("index = ",index)
        end
        push!(out,psi)
    end
    return out
end

function get_psi_xs(xs,basis)
    nx = length(xs)
    if nx != length(basis)
        error("The number of xs and basis states do not match")
    end
    return sum(xs[i] * basis[i] for i in 1:nx)
end

function get_xs_psi(psi, basis)
    return [dot(st, psi) for st in basis]
end

## Gradient descent function 

function get_grad_var_C_num(psi, basis; ep = 1e-4, n = length(basis))
    return [get_var_C(normalize(psi + ep*basis[i]))[1] - get_var_C(normalize(psi - ep*basis[i]))[1] for i = 1:n] / (2 * ep)
end

function GD_var_C(xs0,basis,CClim; ep = 1e-4, tol = 1e-5, nsteps = 1e5, gamma = 1e-4, print_info = [1, 100], n = length(xs0))

    xs = normalize(xs0) 
    psi = get_psi_xs(xs, basis)
    err, CC = get_err_C(psi)
    istep = 1

    info, intev = print_info

    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = get_grad_var_C_num(psi, basis; ep = ep, n = n)
        xs = normalize(xs - gamma * grad_var) 
        psi = sum(xs[i]*basis[i] for i =1:n) 
        err, CC = get_err_C(psi)

        if info == 0 && istep % intev == 0
            println([err, CC])
        end

        istep += 1
    end 
    p = 1
    if err < tol && CC > CClim[1] && CC < CClim[2]
        p  = 0
    end
    return [p, CC, err, xs]
end

function GD_var_C_his(xs0,basis,CClim; ep = 1e-4, tol = 1e-5, nsteps = 1e5, gamma = 1e-4, n = length(xs0))
    xs = normalize(xs0) 
    psi = sum(xs[i]*basis[i] for i =1:n) 
    err, CC = get_err_C(psi)
    istep = 1
    his = [[CC,err,xs]]
    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = get_grad_var_C_num(psi, basis; ep = ep, n = n)
        
        xs = normalize(xs - gamma * grad_var) 
        psi = sum(xs[i]*basis[i] for i =1:n) 
        err, CC = get_err_C(psi)
        push!(his,[CC,err,xs])
        istep += 1
    end 
    return his
end

function get_grad_c(psi; N = ndims(psi), ti = true)
    Cpsi = get_Cpsi(psi; N = N, ti = ti)
    cc = real(dot(psi, Cpsi)) 
    psi_perp = Cpsi - cc * psi 
    return [cc, psi_perp]
end

function GD_cc_his(xs0,basis,CClim; ti = true, tol = 1e-3, nsteps = 1e5, gamma = 1e-4, L = ndims(basis[1]))
    xs = normalize(xs0) 
    psi = get_psi_xs(xs, basis)
    CC, grad = get_grad_c(psi; ti = ti, N = L)
    err = norm(grad)
    his = [[CC,err,xs]]
    istep = 1
    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        psi = normalize(psi - gamma * grad)
        CC, grad = get_grad_c(psi; ti = ti, N = L)
        err = norm(grad)
        xs = get_xs_psi(psi,basis)
        push!(his,[CC,err,xs])
        istep += 1
    end 
    return his
end

function GD_cc(xs0,basis,CClim; ti = true, tol = 1e-3, nsteps = 1e5, gamma = 1e-4, L = ndims(basis[1]))
    xs = normalize(xs0) 
    psi = get_psi_xs(xs, basis)
    CC, grad = get_grad_c(psi; ti = ti, N = L)
    err = norm(grad)
    istep = 1
    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        psi = normalize(psi - gamma * grad)
        CC, grad = get_grad_c(psi; ti = ti, N = L)
        err = norm(grad)

        istep += 1
    end 
    p = 1
    if err < tol 
        p = 0 
    end
    xs = get_xs_psi(psi,basis)
    return [p,CC,err,xs]
end

function GD_var_C_btl_his(xs0,basis,CClim; ti = true, ep = 1e-5, tol = 1e-4, nsteps = 1e6, gamma = 1e-2,alpha = 0.2,beta=0.5, n = length(xs0))
    # This utilizes numerical differentiation 
    # This utilizes backtracking line search 
    xs = normalize(xs0)
    psi = sum(xs[i]*basis[i] for i = 1:n)
    err, CC = get_err_C(psi; ti = ti)
    istep = 1
    t = gamma
    his = [[CC,err,t,xs]]
    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        grad_var = get_grad_var_C_num(psi, basis; ep = ep, n = n)
        
        t = gamma 
        xs_new = normalize(xs - t*grad_var)
        psi_new = sum(xs_new[i]*basis[i] for i = 1:n)
        err_new, CC_new = get_err_C(psi_new; ti = ti)
        while err_new^2 > err^2 - t * alpha * norm(grad_var)^2 && t > 1e-5
            t = beta * t
            xs_new = normalize(xs - t*grad_var)
            psi_new = sum(xs_new[i]*basis[i] for i = 1:n)
            err_new, CC_new = get_err_C(psi_new; ti = ti)
        end 
        
        xs = xs_new 
        err = err_new 
        CC = CC_new
        psi = psi_new

        push!(his,[CC,err,t,xs])
        
        istep += 1
    end
    return his
end

function GD_var_C_btl(xs0,basis,CClim; ti = true, ep = 1e-5, tol = 1e-5, nsteps = 1e5, gamma = 1e-2,alpha = 0.5,beta=0.5, print_info = [1,100],n = length(xs0))
    # This utilizes numerical differentiation 
    # This utilizes backtracking line search 
    xs = normalize(xs0)
    psi = get_psi_xs(xs, basis)
    err, CC = get_err_C(psi; ti = ti)
    istep = 1
    t = gamma
    info, interv = print_info

    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        grad_var = get_grad_var_C_num(psi, basis; ep = ep, n = n)
        t = gamma # could be modified. e.g. suppose in n-th steps, the t is selected to be t0, then it is better to set t = t0 afterwards.
        xs_new = normalize(xs - t*grad_var)
        psi_new = sum(xs_new[i]*basis[i] for i = 1:n)
        err_new, CC_new = get_err_C(psi_new; ti = ti)

        while err_new^2 > err^2 - t * alpha * norm(grad_var)^2 && t > 1e-5
            t = beta * t
            xs_new = normalize(xs - t*grad_var)
            psi_new = sum(xs_new[i]*basis[i] for i = 1:n)
            err_new, CC_new = get_err_C(psi_new; ti = ti)
        end 
        
        if info == 0 && istep % interv == 0 
            println([err_new, CC_new, xs_new])
        end

        xs = xs_new 
        err = err_new 
        CC = CC_new
        psi = psi_new
        
        istep += 1
    end
    p = 1 
    if err < tol 
        p = 0
    end
    return [p,CC,err,xs]
end

## Newton's method related: 

function get_S_Delta_decp(psi, A, B; epA = 1e-7, valA = epA, epB = 1e-7, valB = epB, basis = nothing)
    KApsi,KA_mat,musA,vecsA = get_psi_decp(psi,A; ep = epA, val = valA)
    KBpsi,KB_mat,musB,vecsB = get_psi_decp(psi,B; ep = epB, val = valB)
    S_Delta = real(dot(psi, KApsi - KBpsi))
    grad_S_Delta = 2 * ((KApsi - KBpsi) - S_Delta * psi)

    if basis != nothing 
        grad_S_Delta_out = real.([dot(st, grad_S_Delta) for st in basis])
    else
        grad_S_Delta_out = grad_S_Delta
    end

    return [KApsi,KA_mat,musA,vecsA], [KBpsi,KB_mat,musB,vecsB], S_Delta, grad_S_Delta_out
end


function newton_S_Delta_analytic(xs0, basis, CClim; n_newton = 1e2, tol = 1e-8, gamma_newton = 1e-2, ep = 1e-7, lambda = 1e-5, delta = 1e-14, print_info = [1, 100], ncheck = 10, n = length(xs0), L = ndims(basis[1]), fac = 3/log(2*cos(pi/L)))
    
    II = I(n)

    xs = normalize(xs0) 
    psi = get_psi_xs(xs, basis)

    decp2, decp1, S_Delta, grad_S_Delta = get_S_Delta_decp(psi,[1,2],[1]; epA = ep, epB = ep, valA = ep, valB = ep, basis = basis) 

    err_new = err = norm(grad_S_Delta) * fac / 2

    istep = 1
    g = 0
    while err > tol && S_Delta*fac > CClim[1] && S_Delta*fac < CClim[2] && istep <= n_newton 

        Hessian = get_Hessian_S(psi, [1,2], basis; decp = decp2, delta = delta,n = n) - get_Hessian_S(psi, [1], basis; decp = decp1, delta = delta, n = n) + lambda * II

         if print_info[1] == 0 && istep % print_info[2] == 0
            println(real.([S_Delta*fac, err, norm(Hessian)]))
        end
        
        xs = normalize(xs - Hessian \ grad_S_Delta * gamma_newton)
        psi = get_psi_xs(xs, basis)

        decp2, decp1, S_Delta, grad_S_Delta = get_S_Delta_decp(psi,[1,2],[1]; epA = ep, epB = ep, valA = ep, valB = ep, basis = basis) 

        err_new = norm(grad_S_Delta) * fac / 2

        if err_new > err 
            g += 1 
        end
        if g > ncheck 
            break 
        end
        err = err_new
        
        istep += 1 

    end
    p = 1 
    if err_new < tol && S_Delta*fac > CClim[1] && S_Delta*fac < CClim[2]
        p = 0 
    end
    return [p,S_Delta*fac,err_new,xs]
    
end

function print_state(xs, orbits; err = 1e-16)
    for i = 1:length(xs)
        if abs(xs[i]) > err 
            println(xs[i],", ", orbits[i][1])
        end
    end
end

## Predefined TI orbits and basis: 

# These are used for previous search in 2025. 
# after 2025-1-1, we don't need to use them. 

TI_ORBITS2 = [[[(1, 1, 1, 1)], 1], [[(2, 2, 2, 2)], 1], [[(1, 1, 1, 2), (1, 1, 2, 1), (1, 2, 1, 1), (2, 1, 1, 1)], 4], [[(2, 2, 2, 1), (2, 2, 1, 2), (2, 1, 2, 2), (1, 2, 2, 2)], 4], [[(1, 1, 2, 2), (1, 2, 2, 1), (2, 2, 1, 1), (2, 1, 1, 2)], 4], [[(1, 2, 1, 2), (2, 1, 2, 1)], 2]];

TI_ORBITS3 = [[[(1, 1, 1, 1)], 1], [[(2, 2, 2, 2)], 1], [[(3, 3, 3, 3)], 1], [[(1, 1, 1, 2), (1, 1, 2, 1), (1, 2, 1, 1), (2, 1, 1, 1)], 4], [[(1, 1, 1, 3), (1, 1, 3, 1), (1, 3, 1, 1), (3, 1, 1, 1)], 4], [[(2, 2, 2, 1), (2, 2, 1, 2), (2, 1, 2, 2), (1, 2, 2, 2)], 4], [[(2, 2, 2, 3), (2, 2, 3, 2), (2, 3, 2, 2), (3, 2, 2, 2)], 4], [[(3, 3, 3, 1), (3, 3, 1, 3), (3, 1, 3, 3), (1, 3, 3, 3)], 4], [[(3, 3, 3, 2), (3, 3, 2, 3), (3, 2, 3, 3), (2, 3, 3, 3)], 4], [[(1, 1, 2, 2), (1, 2, 2, 1), (2, 2, 1, 1), (2, 1, 1, 2)], 4], [[(1, 1, 3, 3), (1, 3, 3, 1), (3, 3, 1, 1), (3, 1, 1, 3)], 4], [[(2, 2, 3, 3), (2, 3, 3, 2), (3, 3, 2, 2), (3, 2, 2, 3)], 4], [[(1, 2, 1, 2), (2, 1, 2, 1)], 2], [[(1, 3, 1, 3), (3, 1, 3, 1)], 2], [[(2, 3, 2, 3), (3, 2, 3, 2)], 2], [[(1, 1, 2, 3), (1, 2, 3, 1), (2, 3, 1, 1), (3, 1, 1, 2)], 4], [[(1, 1, 3, 2), (1, 3, 2, 1), (3, 2, 1, 1), (2, 1, 1, 3)], 4], [[(2, 2, 1, 3), (2, 1, 3, 2), (1, 3, 2, 2), (3, 2, 2, 1)], 4], [[(2, 2, 3, 1), (2, 3, 1, 2), (3, 1, 2, 2), (1, 2, 2, 3)], 4], [[(3, 3, 1, 2), (3, 1, 2, 3), (1, 2, 3, 3), (2, 3, 3, 1)], 4], [[(3, 3, 2, 1), (3, 2, 1, 3), (2, 1, 3, 3), (1, 3, 3, 2)], 4], [[(1, 2, 1, 3), (2, 1, 3, 1), (1, 3, 1, 2), (3, 1, 2, 1)], 4], [[(2, 1, 2, 3), (1, 2, 3, 2), (2, 3, 2, 1), (3, 2, 1, 2)], 4], [[(3, 1, 3, 2), (1, 3, 2, 3), (3, 2, 3, 1), (2, 3, 1, 3)], 4]];

TI_BASIS2 = get_ti_basis_L(2,4,TI_ORBITS2);
TI_BASIS3 = get_ti_basis_L(3,4,TI_ORBITS3);

println(Dates.format(now(), "yyyy-mm-dd-HH-MM-SS")); 
