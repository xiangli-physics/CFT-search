include("qudits-utils.jl")

# stuff about translation invariant states on 4 sites 
# currently the code is specialized on 4 sites. 

# the translation orbit means: 
# psi, T psi, T^2 psi, T^3 psi, where T is the translation operator 
# T |a,b,c,d> = |b,c,d,a>

function my_truncate2(psi)
    U, S, _ = svd_psi(psi, [1])
    #println(U, S)
    println(S)
    U = transpose(U[:, [2, 3]])
    psi2 = reshape(kron(U, U, U, U) * reshape(psi, 256), (2, 2, 2, 2))
    return psi2 / norm(psi2)
end

function my_truncate3(psi)
    U, S, _ = svd_psi(psi, [1])
    # println(U, S)
    U = transpose(U[:, [2, 3, 4]])
    psi2 = reshape(kron(U, U, U, U) * reshape(psi, 256), (3, 3, 3, 3))
    return psi2 / norm(psi2)
end

function my_truncate32(psi)
    U, S, _ = svd_psi(psi, [1])
    # println(U, S)
    U = transpose(U[:, [1, 2, 3]])
    psi2 = reshape(kron(U, U, U, U) * reshape(psi, 256), (3, 3, 3, 3))
    return psi2 / norm(psi2)
end

# For L = 2 and 3, one can just use TI_ORBITS2, TI_BASIS2 and TI_ORBITS3, TI_BASIS3. 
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

function setup_ti(d,L = 4,use_old = true)
    if L == 4 && use_old
        if d == 2 
            return TI_ORBITS2, TI_BASIS2 
        elseif d == 3
            return TI_ORBITS3, TI_BASIS3 
        else
            error("There is no old pre-defined ti orbits and basis")
        end
    else 
        orbits = get_ti_orbits_L(d,L)
        basis = get_ti_basis_L(d,L,orbits)
        return orbits, basis 
    end
end 

function get_psi_xs(xs,ti_basis)
    nxs = length(xs)
    if nxs != length(ti_basis)
        error("The number of coeffs doesn't match with the number of basis vectors")
    end
    return sum(xs[i]*ti_basis[i] for i = 1:nxs)
end

function get_xs_psi(psi,orbits)
    # compute xs from a TI state psi 
    n = length(orbits)
    xs = zeros(n)
    for i = 1:n
        indices, m = orbits[i]
        xs[i] = psi[indices[1]...] * sqrt(m)
    end
    return xs
end

##
# ===============

function get_Hrec_xs(d,xs,orbits)
    # computes a vector H_rec |psi>, with |psi> specified by xs. 
    psi = init_psi_ti(d,xs,orbits)
    return get_Hrec_psi(psi)
end

# the main search function: 

function GD_var_xs(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, nsteps = 1e5, gamma = 1e-4)
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    var, CC = get_var_Hrec(psi)
    istep = 1
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(normalize(psi + ep*TI_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*TI_basis[i]))[1]) / (2*ep) for i in 1:n]
        
        xs = normalize(xs - gamma * grad_var) 
        psi = sum(xs[i]*TI_basis[i] for i =1:n) 
        var, CC = get_var_Hrec(psi)

        istep += 1
    end 
    p = 1
    if sqrt(var) < tol && CC > CClim[1] && CC < CClim[2]
        p  = 0
    end
    return [p, CC, sqrt(var), xs]
end

function GD_var_xs_his(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, nsteps = 1e5, gamma = 1e-4)
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    var, CC = get_var_Hrec(psi)
    istep = 1
    his = [[CC,sqrt(var),xs]]
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(normalize(psi + ep*TI_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*TI_basis[i]))[1]) / (2*ep) for i in 1:n]
        
        xs = normalize(xs - gamma * grad_var) # This step is questionable 
        psi = sum(xs[i]*TI_basis[i] for i =1:n) 
        #psi = init_psi_ti(d,xs,orbits)
        var, CC = get_var_Hrec(psi)
        push!(his,[CC,sqrt(var),xs])
        istep += 1
    end 
    p = 1
    if sqrt(var) < tol && CC > CClim[1] && CC < CClim[2]
        p  = 0
    end
    return [p, CC, sqrt(var), xs]
end

function GD_var_xs_scale(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, nsteps = 1e5, var_scales = [1,1e-2,1e-3], gammas = [1e-2,1e-3,1e-4])
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    var, CC = abs.(get_var_Hrec(psi))
    istep = 1
    iscale = 1
    nscales = length(var_scales)
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(normalize(psi + ep*TI_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*TI_basis[i]))[1]) / (2*ep) for i in 1:n]

        if var < var_scales[iscale] && iscale < nscales 
            iscale += 1 
        end

        xs = normalize(xs - gammas[iscale] * grad_var)

        psi = sum(xs[i]*TI_basis[i] for i =1:n) 
        #psi = init_psi_ti(d,xs,orbits)
        var, CC = abs.(get_var_Hrec(psi))
        istep += 1
    end 
    p = 1
    if sqrt(var) < tol && CC > CClim[1] && CC < CClim[2]
        p  = 0
    end
    return [p, CC, sqrt(var), xs]
end

function GD_var_xs_scale_his(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, nsteps = 1e5, var_scales = [1,1e-2,1e-3], gammas = [1e-2,1e-3,1e-4])
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    var, CC = abs.(get_var_Hrec(psi))
    his = [[CC,var,xs]]
    grads = []
    istep = 1
    iscale = 1
    nscales = length(var_scales)
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(normalize(psi + ep*TI_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*TI_basis[i]))[1]) / (2*ep) for i in 1:n]
        push!(grads,grad_var)

        if var < var_scales[iscale] && iscale < nscales 
            iscale += 1 
        end

        if var < 1
            xs = normalize(xs - gammas[iscale] * grad_var) 
        else
            xs = normalize(xs - gamma * grad_var) 
        end
        psi = sum(xs[i]*TI_basis[i] for i =1:n) 
        #psi = init_psi_ti(d,xs,orbits)
        var, CC = abs.(get_var_Hrec(psi))
        push!(his,[CC,sqrt(var),xs])
        istep += 1
    end 
    return his, grads
end

function GD_CC_psi_his(xs0,TI_basis,CClim,tol = 1e-3, nsteps = 1e5, gamma = 1e-4)
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    Hrec_psi = get_Hrec_psi(psi)
    Srec = dot(psi,Hrec_psi)
    CC = Srec * 3/(2*log(2))
    psi_perp = Hrec_psi - Srec*psi
    err = norm(psi_perp)
    grad = get_xs_psi(psi_perp,orbits)
    his = [[CC,err,xs,grad]]
    istep = 1
    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        psi = normalize(psi - gamma * psi_perp)
        
        Hrec_psi = get_Hrec_psi(psi)
        Srec = dot(psi,Hrec_psi)
        CC = Srec * 3/(2*log(2))
        psi_perp = Hrec_psi - Srec*psi
        err = norm(psi_perp)

        xs = get_xs_psi(psi,orbits)
        grad = get_xs_psi(psi_perp,orbits)
        push!(his,[CC,err,xs,grad])

        istep += 1
    end 
    return his
end

function GD_CC_psi(xs0,TI_basis,CClim,tol = 1e-3, nsteps = 1e5, gamma = 1e-4)
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    Hrec_psi = get_Hrec_psi(psi)
    Srec = dot(psi,Hrec_psi)
    CC = Srec * 3/(2*log(2))
    psi_perp = Hrec_psi - Srec*psi
    err = norm(psi_perp)
    istep = 1
    while err > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        psi = normalize(psi - gamma * psi_perp)
        
        Hrec_psi = get_Hrec_psi(psi)
        Srec = dot(psi,Hrec_psi)
        CC = Srec * 3/(2*log(2))
        psi_perp = Hrec_psi - Srec*psi
        err = norm(psi_perp)

        istep += 1
    end 
    p = 1
    if err < tol 
        p = 0 
    end
    xs = get_xs_psi(psi,orbits)
    return [p,CC,err,xs]
end

function GD_var_xs_btl_his(xs0,ti_basis,CClim, ep = 1e-5, tol = 1e-4, nsteps = 1e6, gamma = 1e-2,alpha = 0.2,beta=0.5)
    # This utilizes numerical differentiation 
    # This utilizes backtracking line search 
    n = length(xs0)
    xs = normalize(xs0)
    psi = sum(xs[i]*ti_basis[i] for i = 1:n)
    var, CC = get_var_Hrec(psi)
    istep = 1
    t = gamma
    his = [[CC,sqrt(var),t,xs]]
    grad = []
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        grad_var = [( get_var_Hrec(normalize(psi + ep*ti_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*ti_basis[i]))[1] ) / (2*ep) for i = 1:n]
        
        push!(grad,grad_var)

        t = gamma 
        xs_new = normalize(xs - t*grad_var)
        psi_new = sum(xs_new[i]*ti_basis[i] for i = 1:n)
        var_new, CC_new = get_var_Hrec(psi_new)
        while var_new > var - t * alpha * norm(grad_var)^2 && t > 1e-5
            t = beta * t
            xs_new = normalize(xs - t*grad_var)
            psi_new = sum(xs_new[i]*ti_basis[i] for i = 1:n)
            var_new, CC_new = get_var_Hrec(psi_new)
        end 
        
        xs = xs_new 
        var = var_new 
        CC = CC_new
        psi = psi_new

        push!(his,[CC,sqrt(var),t,xs])
        
        istep += 1
    end
    return his, grad
end

function GD_var_xs_btl(xs0,ti_basis,CClim, ep = 1e-5, tol = 1e-5, nsteps = 1e5, gamma = 1e-2,alpha = 0.5,beta=0.5)
    # This utilizes numerical differentiation 
    # This utilizes backtracking line search 
    n = length(xs0)
    xs = normalize(xs0)
    psi = sum(xs[i]*ti_basis[i] for i = 1:n)
    var, CC = get_var_Hrec(psi)
    istep = 1
    t = gamma
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        
        grad_var = [( get_var_Hrec(normalize(psi + ep*ti_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*ti_basis[i]))[1] ) / (2*ep) for i = 1:n]

        t = gamma 
        xs_new = normalize(xs - t*grad_var)
        psi_new = sum(xs_new[i]*ti_basis[i] for i = 1:n)
        var_new, CC_new = get_var_Hrec(psi_new)
        while var_new > var - t * alpha * norm(grad_var)^2 && t > 1e-5
            t = beta * t
            xs_new = normalize(xs - t*grad_var)
            psi_new = sum(xs_new[i]*ti_basis[i] for i = 1:n)
            var_new, CC_new = get_var_Hrec(psi_new)
        end 
        
        xs = xs_new 
        var = var_new 
        CC = CC_new
        psi = psi_new
        
        istep += 1
    end
    p = 1 
    if sqrt(var) < tol 
        p = 0
    end
    return [p,CC,sqrt(var),xs]
end

function get_grad_var_Hrec_ti(d,L,xs,psi,
    Hrec_psi_vec,  # Hrec|psi>
    Hrec2_psi_vec, # Hrec^2|psi> 
    var,           # variance of Hrec under |psi> 
    ave,           # expectation value of Hrec under |psi> 
    ti_basis_vec   
    )
    
    n = length(xs)
    grad_var = zeros(Complex,n)

    S1, vecs1 = Schmidt_decompose(psi,[1],d)
    n1 = length(S1)
    S12, vecs12 = Schmidt_decompose(psi,[1,2],d)
    n2 = length(S12)

    for i = 1:n 
        g = real(xs[i])

        dK1_psi = get_dK_psi_svd(d,L,n1,S1,vecs1,g,ti_basis_vec[i])
        dK12_psi = get_dK_psi_svd(d,L,n2,S12,vecs12,g,ti_basis_vec[i])
        dHrec_psi = reshape(cyclic_psi(dK12_psi - dK1_psi),(d^L,))

        grad_var[i] = Hrec2_psi_vec' * ti_basis_vec[i] + Hrec_psi_vec' * dHrec_psi - 2*ave * Hrec_psi_vec' * ti_basis_vec[i] - g*var + g*ave^2 
    end

    return grad_var + conj(grad_var)

end

function GD_var_Hrec_xs_exact(
    xs0, 
    d, L, orbits, ti_basis_vec,
    CClim,
    err = 1e-5, 
    nsteps = 1e4, 
    gamma = 1e-4
    )
    xs = copy(xs0) / norm(xs0) 
    psi = init_psi_ti(d,xs,orbits)
    psi_vec = reshape(psi,(d^L,))
    Hrec_psi_vec = reshape(get_Hrec_psi(psi),(d^L,))
    Hrec = reshape(get_L0(psi),(d^L,d^L)) * (2*pi*cot(pi/L)) 
    Hrec2_psi_vec = Hrec * Hrec_psi_vec
    ave = abs(psi_vec' * Hrec_psi_vec)
    CC = ave*3/(L*log(2*cos(pi/L)))
    var = norm(Hrec_psi_vec)^2 - ave^2 

    istep = 1
    while sqrt(ave) > err && CC > CClim[1] && CC < CClim[2] && istep < nsteps 

        grad_var = get_grad_var_Hrec_ti(d,L,xs,psi,Hrec_psi_vec,Hrec2_psi_vec,var,ave,ti_basis_vec)

        xs = normalize(xs - gamma * grad_var)

        psi = init_psi_ti(d,xs,orbits)
        psi_vec = reshape(psi,(d^L,))
        Hrec_psi_vec = reshape(get_Hrec_psi(psi),(d^L,))
        Hrec = reshape(get_L0(psi),(d^L,d^L)) * (2*pi*cot(pi/L)) 
        Hrec2_psi_vec = Hrec * Hrec_psi_vec
        ave = abs(psi_vec' * Hrec_psi_vec)
        CC = ave*3/(L*log(2*cos(pi/L)))
        var = norm(Hrec_psi_vec)^2 - ave^2 

        istep += 1
    end
    if sqrt(var) < err && CC > CClim[1] && CC < CClim[2]
        return [0, CC, sqrt(var),xs]
    else
        return [1, CC, sqrt(var),xs]
    end

end

function GD_var_Hrec_xs_exact_old(xs0,d,orbits,CClim, ep = 1e-4, tol = 1e-5, nsteps = 1e6, gamma = 1e-3)
    # This utilizes exact differentiation
    n = length(xs0)
    xs = copy(xs0) / norm(xs0)
    eps = ep * I(n)  
    var, CC = get_var_Hrec(init_psi_ti(d,xs,orbits))
    istep = 1
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]

        grad_var = [get_d_var_Hrec(init_psi_ti(d,xs,orbits),init_psi_ti(d,eps[:,i],orbits),d) for i in 1:n]
        
        xs = normalize(xs - gamma * grad_var)
        #xs = xs / norm(xs)

        var, CC = get_var_Hrec(init_psi_ti(d,xs,orbits))

        istep += 1
    end
    if sqrt(var) < tol && CC > CClim[1] && CC < CClim[2]
        return [0, CC, sqrt(var),xs]
    else
        return [1, CC, sqrt(var),xs]
    end
end

## Newton's method related: 

function Newton_CC_xs(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, n_newton = 1e2, gamma_newton = 1e-2)
    
    n = length(xs0)
    
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
    S_Delta = get_S_Delta(psi,[1,2],[1])
    d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
    
    istep = 1
    while 2*norm(d_S_Delta) > tol && S_Delta*6/(log(2)) > CClim[1] && S_Delta*6/(log(2)) < CClim[2] && istep <= n_newton 
        
        Hassian = [get_S_Delta(normalize(psi+ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi-ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi+ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])+get_S_Delta(normalize(psi-ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])/(4*ep^2) for i=1:n,j=1:n]

        xs = normalize(xs - invmat(Hassian,1e-13,1) * d_S_Delta * gamma_newton)
        psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
        S_Delta = get_S_Delta(psi,[1,2],[1])

        d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
        
        istep += 1 

    end
    p = 1 
    if 2*norm(d_S_Delta) < tol && S_Delta*6/(log(2)) > CClim[1] && S_Delta*6/(log(2)) < CClim[2]
        p = 0 
    end
    return [p,S_Delta*6/(log(2)),2*norm(d_S_Delta),xs]
    
end

function Newton_CC_xs_his(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, n_newton = 1e2, gamma_newton = 1e-0)
    
    n = length(xs0)
    
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
    S_Delta = get_S_Delta(psi,[1,2],[1])
    d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
    
    his = [[S_Delta*6/(log(2)),2*norm(d_S_Delta),xs]]
    istep = 1
    while 2*norm(d_S_Delta) > tol && S_Delta*6/(log(2)) > CClim[1] && S_Delta*6/(log(2)) < CClim[2] && istep <= n_newton 
        
        Hassian = [get_S_Delta(normalize(psi+ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi-ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi+ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])+get_S_Delta(normalize(psi-ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])/(4*ep^2) for i=1:n,j=1:n]

        xs = normalize(xs - invmat(Hassian,1e-13,1) * d_S_Delta * gamma_newton)
        psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
        S_Delta = get_S_Delta(psi,[1,2],[1])

        d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
        
        push!(his,[S_Delta*6/(log(2)),2*norm(d_S_Delta),xs])
        istep += 1 

    end
    return his
end

function GD_Newton_CC_xs(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, ngd = 1e2, gamma_gd = 1e-3, n_newton = 1e2, gamma_newton = 1e-0)
    n = length(xs0)
    
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
    S_Delta = get_S_Delta(psi,[1,2],[1])
    d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
    
    his = []

    igd = 1
    while norm(d_S_Delta) > tol && S_Delta*6/(log(2)) > CClim[2] && igd<=ngd 

        xs = normalize(xs - d_S_Delta * gamma_gd)

        psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
        S_Delta = get_S_Delta(psi,[1,2],[1])

        d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]

        push!(his,[S_Delta*6/(log(2)),norm(d_S_Delta)])
        igd += 1
    end

    istep = 1
    while norm(d_S_Delta) > tol && S_Delta*6/(log(2)) > CClim[1] && S_Delta*6/(log(2)) < CClim[2] && istep <= n_newton 
        
        Hassian = [get_S_Delta(normalize(psi+ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi-ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi+ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])+get_S_Delta(normalize(psi-ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])/(4*ep^2) for i=1:n,j=1:n]

        xs = normalize(xs - invmat(Hassian,1e-13,1) * d_S_Delta * gamma_newton)
        psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
        S_Delta = get_S_Delta(psi,[1,2],[1])

        d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
        
        push!(his,[S_Delta*6/(log(2)),norm(d_S_Delta)])
        istep += 1 

    end
    
    return his
end

## Predefined TI orbits and basis: 

TI_ORBITS2 = [[[(1, 1, 1, 1)], 1], [[(2, 2, 2, 2)], 1], [[(1, 1, 1, 2), (1, 1, 2, 1), (1, 2, 1, 1), (2, 1, 1, 1)], 4], [[(2, 2, 2, 1), (2, 2, 1, 2), (2, 1, 2, 2), (1, 2, 2, 2)], 4], [[(1, 1, 2, 2), (1, 2, 2, 1), (2, 2, 1, 1), (2, 1, 1, 2)], 4], [[(1, 2, 1, 2), (2, 1, 2, 1)], 2]];

TI_ORBITS3 = [[[(1, 1, 1, 1)], 1], [[(2, 2, 2, 2)], 1], [[(3, 3, 3, 3)], 1], [[(1, 1, 1, 2), (1, 1, 2, 1), (1, 2, 1, 1), (2, 1, 1, 1)], 4], [[(1, 1, 1, 3), (1, 1, 3, 1), (1, 3, 1, 1), (3, 1, 1, 1)], 4], [[(2, 2, 2, 1), (2, 2, 1, 2), (2, 1, 2, 2), (1, 2, 2, 2)], 4], [[(2, 2, 2, 3), (2, 2, 3, 2), (2, 3, 2, 2), (3, 2, 2, 2)], 4], [[(3, 3, 3, 1), (3, 3, 1, 3), (3, 1, 3, 3), (1, 3, 3, 3)], 4], [[(3, 3, 3, 2), (3, 3, 2, 3), (3, 2, 3, 3), (2, 3, 3, 3)], 4], [[(1, 1, 2, 2), (1, 2, 2, 1), (2, 2, 1, 1), (2, 1, 1, 2)], 4], [[(1, 1, 3, 3), (1, 3, 3, 1), (3, 3, 1, 1), (3, 1, 1, 3)], 4], [[(2, 2, 3, 3), (2, 3, 3, 2), (3, 3, 2, 2), (3, 2, 2, 3)], 4], [[(1, 2, 1, 2), (2, 1, 2, 1)], 2], [[(1, 3, 1, 3), (3, 1, 3, 1)], 2], [[(2, 3, 2, 3), (3, 2, 3, 2)], 2], [[(1, 1, 2, 3), (1, 2, 3, 1), (2, 3, 1, 1), (3, 1, 1, 2)], 4], [[(1, 1, 3, 2), (1, 3, 2, 1), (3, 2, 1, 1), (2, 1, 1, 3)], 4], [[(2, 2, 1, 3), (2, 1, 3, 2), (1, 3, 2, 2), (3, 2, 2, 1)], 4], [[(2, 2, 3, 1), (2, 3, 1, 2), (3, 1, 2, 2), (1, 2, 2, 3)], 4], [[(3, 3, 1, 2), (3, 1, 2, 3), (1, 2, 3, 3), (2, 3, 3, 1)], 4], [[(3, 3, 2, 1), (3, 2, 1, 3), (2, 1, 3, 3), (1, 3, 3, 2)], 4], [[(1, 2, 1, 3), (2, 1, 3, 1), (1, 3, 1, 2), (3, 1, 2, 1)], 4], [[(2, 1, 2, 3), (1, 2, 3, 2), (2, 3, 2, 1), (3, 2, 1, 2)], 4], [[(3, 1, 3, 2), (1, 3, 2, 3), (3, 2, 3, 1), (2, 3, 1, 3)], 4]];

TI_BASIS2 = get_ti_basis_L(2,4,TI_ORBITS2);
TI_BASIS3 = get_ti_basis_L(3,4,TI_ORBITS3);

println("functions loaded");


## Below are the functions that will not be used frequently 

#=
function GD_var_Newton_CC_xs(xs0,TI_basis,CClim, ep = 1e-4, tol_gd = 1e-3, n_gd = 1e4, gamma_gd = 5e-4, tol_newton, n_newton = 1e2, gamma_newton = 1e-2)
    # First do GD of var 
    # Then do Newton 
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    var, CC = get_var_Hrec(psi)
    i_gd = 1
    his = [[CC,sqrt(var)]]
    while sqrt(var) > tol_gd && i_gd < n_gd && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(normalize(psi + ep*TI_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*TI_basis[i]))[1]) / (2*ep) for i in 1:n]
        
        xs = normalize(xs - gamma * grad_var) 
        psi = sum(xs[i]*TI_basis[i] for i =1:n) 
        var, CC = get_var_Hrec(psi)

        push!(his,[CC,sqrt(var)])

        i_gd += 1
    end 
    
    #psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
    S_Delta = get_S_Delta(psi,[1,2],[1])
    d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
    
    #his = [[S_Delta*6/(log(2)),norm(d_S_Delta)]]
    i_newton = 1
    while norm(d_S_Delta) > tol_newton && S_Delta*6/(log(2)) > CClim[1] && S_Delta*6/(log(2)) < CClim[2] && istep <= n_newton 
        
        Hassian = [get_S_Delta(normalize(psi+ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi-ep*TI_basis[i]+ep*TI_basis[j]),[1,2],[1])-get_S_Delta(normalize(psi+ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])+get_S_Delta(normalize(psi-ep*TI_basis[i]-ep*TI_basis[j]),[1,2],[1])/(4*ep^2) for i=1:n,j=1:n]

        xs = normalize(xs - invmat(Hassian,1e-13,1) * d_S_Delta * gamma_newton)
        psi = sum(xs[i]*TI_basis[i] for i = 1:n)
    
        S_Delta = get_S_Delta(psi,[1,2],[1])

        d_S_Delta = [(get_S_Delta(normalize(psi + ep*TI_basis[i]),[1,2],[1]) - get_S_Delta(normalize(psi - ep*TI_basis[i]),[1,2],[1]))/(2*ep) for i = 1:n]
        
        #push!(his,[S_Delta*6/(log(2)),norm(d_S_Delta)])
        i_newton += 1 

    end
    #=
    p = 1 
    if norm(d_S_Delta) < tol && S_Delta*6/(log(2)) > CClim[1] && S_Delta*6/(log(2)) < CClim[2]
        p = 0 
    end
    return [p,S_Delta*6/(log(2)),norm(d_S_Delta),xs]
    =#
    return his
end

function GD_var_xs_return(xs0,TI_basis,CClim, ep = 1e-4, tol = 1e-5, nsteps = 1e5, gamma = 1e-4)
    n = length(xs0)
    xs = xs0 
    psi = sum(xs[i]*TI_basis[i] for i =1:n) 
    var, CC = get_var_Hrec(psi)
    istep = 1
    while sqrt(abs(var)) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(normalize(psi + ep*TI_basis[i]))[1] - get_var_Hrec(normalize(psi - ep*TI_basis[i]))[1]) / (2*ep) for i in 1:n]
        
        xs = normalize(xs - gamma * grad_var) 
        psi = sum(xs[i]*TI_basis[i] for i =1:n) 
        var, CC = get_var_Hrec(psi)

        istep += 1
    end 
    return [CC, sqrt(abs(var)), xs]
end

function GD_var_xs_btl(xs0,d,orbits,CClim, ep = 1e-4, err = 1e-5, nsteps = 1e6, gamma = 1e-3,beta = 0.5, print_his = false)
    # This utilizes numerical differentiation 
    # This utilizes backtracking line search 
    n = length(xs0)
    xs = copy(xs0) / norm(xs0)
    eps = ep * I(n)  
    var, CC = get_var_Hrec(init_psi_ti(d,xs,orbits))
    istep = 1
    t = gamma
    his = []
    while sqrt(var) > err && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(init_psi_ti(d,normalize(xs + eps[i,:]),orbits))[1] - get_var_Hrec(init_psi_ti(d,normalize(xs - eps[i,:]),orbits))[1]) / (2*ep) for i in 1:n]
        
        #t = gamma 
        xs = normalize(xs - t * grad_var)
        xs_new = xs 
        var_new, CC_new = get_var_Hrec(init_psi_ti(d,xs_new,orbits))

        
        while var_new > var - t/2 * norm(grad_var)^2 && t > 1e-4
            t = beta * t 
            xs_new = normalize(xs - t * grad_var)
            var_new, CC_new = get_var_Hrec(init_psi_ti(d,xs_new,orbits))
        end 
        
        xs = xs_new 
        var = var_new 
        CC = CC_new
        if print_his == true 
            push!(his,[istep,CC,var,t,xs])
        end
        #if his == true 
        #    println(file,string(istep)*", "*string(var)*", "*string(CC)*", "*string(t)*", "*string(xs))
        #    flush(file)
        #    sleep(1)
        #end
        istep += 1
    end
    p = 1
    if sqrt(var) < err && CC > CClim[1] && CC < CClim[2]
        p = 0
    end
    if print_his == true
        return his
    else
        return [p, CC, sqrt(var),xs]
    end
end

# print the history of the main search function 
function GD_var_xs_his(xs0,d,orbits,CClim, ep = 1e-4, tol = 1e-5, nsteps = 1e5, gamma = 1e-4)
    n = length(xs0)
    xs = copy(xs0) / norm(xs0)
    eps = ep * I(n)  
    var, CC = get_var_Hrec(init_psi_ti(d,xs,orbits))
    istep = 1
    his = []
    while sqrt(var) > tol && istep < nsteps && CC > CClim[1] && CC < CClim[2]
        grad_var = [(get_var_Hrec(init_psi_ti(d,normalize(xs + eps[i,:]),orbits))[1] - get_var_Hrec(init_psi_ti(d,normalize(xs - eps[i,:]),orbits))[1]) / (2*ep) for i in 1:n]
        
        xs = normalize(xs - gamma * grad_var) 
        var, CC = get_var_Hrec(init_psi_ti(d,xs,orbits))

        #push!(his,[istep,CC,sqrt(var),xs])
        push!(his,[CC,sqrt(var)])

        istep += 1
    end 
    return his
end

function get_aaaa(n)
    return [[[(a, a, a, a)],1] for a = 1:n]
end

function get_aaab(n)
    return [[[(a,a,a,b),(a,a,b,a),(a,b,a,a),(b,a,a,a)],4] for b=1:n, a = 1:n if a!=b]
end

function get_aabb(n)
    return [[[(a,a,b,b),(a,b,b,a),(b,b,a,a),(b,a,a,b)],4] for a = 1:n-1 for b = a+1:n]
end

function get_abab(n)
    return [[[(a,b,a,b),(b,a,b,a)],2] for a = 1:n-1 for b=a+1:n]
end

function get_aabc(n)
    return [[[(a,a,b,c),(a,b,c,a),(b,c,a,a),(c,a,a,b)],4] for c = 1:n, b=1:n, a = 1:n if a!=b && b!=c && c!=a]
end

function get_abac(n)
    return [[[(a,b,a,c),(b,a,c,a),(a,c,a,b),(c,a,b,a)],4] for c = 1:n, b=1:n, a = 1:n if a!=b && b<c && c!=a]
end

function get_cyclic_tuple(ind)
    return [[(ind[1],ind[2],ind[3],ind[4]),(ind[4],ind[1],ind[2],ind[3]),(ind[3],ind[4],ind[1],ind[2]),(ind[2],ind[3],ind[4],ind[1])],4]
end

function get_abcd(n)
    out = []
    combs = combinations(1:n, 4)
    for comb in combs
        push!(out,get_cyclic_tuple([comb[1],comb[2],comb[3],comb[4]]))
        push!(out,get_cyclic_tuple([comb[2],comb[1],comb[3],comb[4]]))
        push!(out,get_cyclic_tuple([comb[1],comb[3],comb[2],comb[4]]))
        push!(out,get_cyclic_tuple([comb[1],comb[2],comb[4],comb[3]]))
        push!(out,get_cyclic_tuple([comb[4],comb[2],comb[3],comb[1]]))
        push!(out,get_cyclic_tuple([comb[3],comb[2],comb[1],comb[4]]))
    end
    return out
end

function get_ti_orbits(d)
    # This gives the full list of the TI orbits. 
    out = get_aaaa(d)
    append!(out,get_aaab(d))
    append!(out,get_aabb(d))
    append!(out,get_abab(d))
    append!(out,get_aabc(d))
    append!(out,get_abac(d))
    append!(out,get_abcd(d))
    return out
end


function get_ti_basis(d,orbits)
    # This gives all the TI state basis states 
    psi0 = zeros((d,d,d,d))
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

function setup_ti(d)
    orbits = get_ti_orbits(d)
    ti_basis = get_ti_basis(d,orbits)
    return orbits, ti_basis 
end

function init_psi_ti(d,xs,orbits)
    # This initialize a TI state \psi = \sum_i x_i \psi_i, 
    # where \psi_i is the TI basis vector. 
    psi = zeros((d,d,d,d))
    n = length(orbits)
    for i = 1:n
        indices, m = orbits[i]
        for index in indices 
            psi[index...] = xs[i]/sqrt(m)
        end
    end
    return psi / norm(psi)
end

=#
