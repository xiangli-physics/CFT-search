# CFT-search

Update on 11/12/2024: 
- created constant: `TI_ORBITS2`, `TI_BASIS2`,`TI_ORBITS3`, `TI_BASIS3` for 4 sites qubits and qutrits.
- There is are new functions for computing translation invariant (ti) orbits and basis for arbitary length L. They are packed up into a function `setup_ti(d,L,use_old)`. Since the method is changed, if one directly use this method for `d=2,L=4` or `d=3,L=4`, it won't give the same outputs as the previous version do. Therefore, there is an argument `use_old`, if one really wants to use this way to generate the old (i.e. before 11/12/2024) version of the ti_orbits and ti_basis. The recommended way is just to use something like `ti_basis = TI_BASIS2`.
- I added gradient descend on $c$.
- I added backtracking line search in the gradient descend on var(H_rec) = err^2. The function is called `GD_var_Hrec_xs_btl`. This can significantly improve the convergent speed.
- Corrected a wrong coefficient in `get_L0`. (The incorrect coefficient doesn't affect the results for L = 4.) Added a new function `get_L0_mat`, which output a matrix rather than a rank-2L tensor. 
