# CFT-search

This code is used to generate the data for (Li-Lin-McGreevy 2023, A systematic search for conformal field theories in very small spaces)[[Li-Lin](https://arxiv.org/abs/2509.04596v1)]. 

See the `CFT-search-example.jl` for an example of runing search.

Contents of the codes: 
1. The `qudits-utils.jl` contains the basic operations of a quantum state. A quantum state is stored as a multi-dimensional array. Majority of the codes in `qudits-utils.jl` is about computing the entanglement properties of the states, such as entanglement entropies $S(\psi, A)$, entanglment Hamiltonian $K_A$ and its action on the state $K_A\ket{\psi}$.
2. The `CFT-search-v2.jl` is the stable version that powers the CFT search. The main functionality implemented there is running gradient desend on $\sigma(\hat{c}) \propto \sigma(\hat{H}_{\text{rec}})$ and Newton's method on $c$.

The two CSV files contains the results from the search among qutrit states. The table 1 is for $c\leq 2.45$ and table 2 is for $c > 2.45$ (states in table 2 are very unlikely CFT states). The contents of the tables are 
1. $p$ value `ps`. It indicates whether the error if below the threshold `p=0` for `err < 1e-8`, and `p = 1` otherwise.
2. $c$ value `CCs`. This is the $c$ extracted from the expectation value of the vector fixed point equation. It is meant to compute the central charge if the state is CFT state approximately.
3. `errs`. The errors of the vector fixed point equations after running gradient descent and Newton's method.
4. The $\vec{x}$ vector `xfs`. This is the coefficients of the state expanded by the translational invariant basis given in the `CFT-search-utils` file, i.e. $\ket{\psi} = \sum_i x_i \ket{i}$, and `xfs = [x1, x2, ...]`. To access the state, one can run `get_psi_xs`, which will convert the state into the form of a multi-dimensional array so that it can be handled with functions in `qudits-utils.jl`. 


Please email me xil080@ucsd.edu if you spot any bugs or have trouble running the codes.
