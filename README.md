# CFT-search

This code is used to generate the data for (Li-Lin-McGreevy 2023, A systematic search for conformal field theories in very small spaces)[[Li-Lin](https://arxiv.org/abs/2509.04596v1)]. 

See the `CFT-search-example.jl` for an example of runing search.

Contents of the codes: 
1. The `qudits-utils.jl` contains the basic operations of a quantum state. A quantum state is stored as a multi-dimensional array. Majority of the codes in `qudits-utils.jl` is about computing the entanglement properties of the states, such as entanglement entropies $S(\psi, A)$, entanglment Hamiltonian $K_A$ and its action on the state $K_A\ket{\psi}$.
2. The `CFT-search-v2.jl` is the stable version that powers the CFT search. The main functionality implemented there is running gradient desend on $\sigma(\hat{c}) \propto \sigma(\hat{H}_{\text{rec}})$ and Newton's method on $c$.

Please email me xil080@ucsd.edu if you spot any bugs or have trouble running the codes.
