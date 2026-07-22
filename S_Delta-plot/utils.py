import numpy as np
from ncon import ncon
import matplotlib.pyplot as plt
from math import prod
import warnings
from functools import reduce
plt.rcParams['figure.dpi'] = 150

# basic math operations

def my_kron(*ops):
  shape = [op.shape[0] for op in ops]
  return reduce(np.kron, ops).reshape(shape+shape)

def h(eta):
  return - eta * np.log(eta) - (1-eta) * np.log(1-eta)

def get_eta(A, B, C, D):
  L = A+B+C+D
  return np.sin(np.pi * A / L) * np.sin(np.pi * C / L) / np.sin(np.pi * (A+B) / L) / np.sin(np.pi * (B+C) / L)

def trace_op(A):
  N = len(A.shape)//2
  return ncon([A], [[i for i in range(1, N+1)] + [i for i in range(1, N+1)]])

def trace_op_op(A, B):
  N = len(A.shape)//2
  return ncon([A, B], [[i for i in range(1, 2*N+1)], [i for i in range(N+1, 2*N+1)] + [i for i in range(1, N+1)]])

def mul_op_op(A, B):
  N = len(A.shape)//2
  return ncon([A, B], [[i for i in range(1, N+1)] + [-i for i in range(N+1, 2*N+1)], [-i for i in range(1, N+1)] + [i for i in range(1, N+1)]])

def com_op_op(A, B):
  return mul_op_op(A, B) - mul_op_op(B, A)

def mul_op_state(A, v):
  N = len(v.shape)
  return ncon([A, v], [[i for i in range(1, N+1)] + [-i for i in range(1, N+1)], [i for i in range(1, N+1)]])

def mul_state_op(A, v):
  N = len(v.shape)
  return ncon([v, A], [[i for i in range(1, N+1)], [-i for i in range(1, N+1)] + [i for i in range(1, N+1)]])

def expectation_state_state(v1, v2):
  N = len(v1.shape)
  return ncon([v1, v2], [[i for i in range(1, N+1)], [i for i in range(1, N+1)]])

def expectation_op_state(A, v):
  N = len(v.shape)
  return ncon([v.conj(), A, v], [[i for i in range(N+1, 2*N+1)], [i for i in range(1, N+1)] + [i for i in range(N+1, 2*N+1)], [i for i in range(1, N+1)]])

def eye(shape):
  n = len(shape)
  tensors = [np.eye(shape[i]) for i in range(n)]
  connects = [[-(i+1), -(i+1+n)] for i in range(n)]

  return ncon(tensors, connects)

def exp_op(A):
  shape = A.shape
  d = prod(shape[:len(shape)//2])
  A_ = A.reshape(d, d)
  D, U = np.linalg.eigh(A_)
  exp_A = U @ np.diag(np.exp(D)) @ U.T.conj()
  return exp_A.reshape(shape)

def inv_op(A):
  shape = A.shape
  d = prod(shape[:len(shape)//2])
  A_ = A.reshape(d, d)
  D, U = np.linalg.eigh(A_)
  inv_A = U @ np.diag(1/D) @ U.T.conj()
  return inv_A.reshape(shape)

def spectrum_op(A):
  shape = A.shape
  d = prod(shape[:len(shape)//2])
  A_ = A.reshape(d, d)
  _, D, _ = np.linalg.svd(A_)
  return D

def fidelity(psi1, psi2):
  return np.dot(psi1.conj(), psi2) * np.dot(psi2.conj(), psi1) / np.dot(psi1.conj(), psi1) / np.dot(psi2.conj(), psi2)

# basic density matrix operations

def get_eigvals(rho):
  shape = rho.shape
  d = prod(shape[:len(shape)//2])
  rho_ = rho.reshape(d, d)
  return np.linalg.eigvalsh(rho_)

def entropy(rho):
  shape = rho.shape
  d = prod(shape[:len(shape)//2])
  rho_ = rho.reshape(d, d)
  D, U = np.linalg.eigh(rho_)
  return sum(np.where(D > 1e-14, - D * np.log(D), 0))

def K(rho, round_up=False):
  shape = rho.shape
  d = prod(shape[:len(shape)//2])
  rho_ = rho.reshape(d, d)
  D, U = np.linalg.eigh(rho_)
  # if np.any(D <= 0):
  #   warnings.warn('oops, non positive eigenvalue')
  if round_up:
    K_ = U @ np.diag(np.where(D > 1e-14, - np.log(D), 1e6)) @ U.T.conj() # this works when K1 is not singular, but K2 is singular
  else:
    K_ = U @ np.diag(np.where(D > 1e-14, - np.log(D), - np.log(1e-14))) @ U.T.conj()
  return K_.reshape(shape)

def density_matrix(psi, region):
  n = len(psi.shape)
  m = len(region)
  connect1 = [i for i in range(1, n+1)]
  connect2 = [i for i in range(1, n+1)]
  for i in range(m):
    connect1[region[i]] = -(i+1)
    connect2[region[i]] = -(i+1 + m)

  return ncon([psi.conj(), psi], [connect1, connect2])

def density_matrix_rho(rho, region):
  n = len(rho.shape) // 2
  m = len(region)
  connect1 = [i for i in range(1, n+1)]
  connect2 = [i for i in range(1, n+1)]
  for i in range(m):
    connect1[region[i]] = -(i+1)
    connect2[region[i]] = -(i+1 + m)

  return ncon([rho], connect1 + connect2)

def extend(M, region, shape):
  n = len(shape)
  nonregion = [i for i in range(n) if i not in region]
  tensors = [M] + [np.eye(shape[i]) for i in nonregion]
  connectM = [-(i+1) for i in region] + [-(i+1+n) for i in region]
  connects2 = [[-(i+1), -(i+1+n)] for i in nonregion]

  return ncon(tensors, [connectM] + connects2)

def entropy_psi(psi, ind1):
  shape = psi.shape

  # connection that moves ind1 to front
  connect_to_front = []
  serial1 = 1
  serial2 = len(ind1) + 1
  for i in range(len(shape)):
    if i in ind1:
      connect_to_front.append(-serial1)
      serial1 += 1
    else:
      connect_to_front.append(-serial2)
      serial2 += 1

  # psi2: ind1 is at the front
  psi2 = ncon([psi], [connect_to_front])

  # psi3: block ind1 and the rest into two groups
  D = prod(psi2.shape[:len(ind1)])
  psi3 = psi2.reshape(D, -1)

  _, S, _ = np.linalg.svd(psi3, full_matrices=False)

  return sum(np.where(S > 1e-13, - 2 * S**2 * np.log(S), 0))

def K_psi(psi, ind1):
  shape = psi.shape
  ind1 = sorted(ind1)

  # connection that moves ind1 to front
  connect_to_front = []
  serial1 = 1
  serial2 = len(ind1) + 1
  for i in range(len(shape)):
    if i in ind1:
      connect_to_front.append(-serial1)
      serial1 += 1
    else:
      connect_to_front.append(-serial2)
      serial2 += 1

  # connection that moves ind1 to the original
  connect_to_orig = []
  for i in ind1:
    connect_to_orig.append(-i-1)
  for i in range(len(shape)):
    if i not in ind1:
      connect_to_orig.append(-i-1)

  # psi2: ind1 is at the front
  psi2 = ncon([psi], [connect_to_front])

  # psi3: block ind1 and the rest into two groups
  D = prod(psi2.shape[:len(ind1)])
  psi3 = psi2.reshape(D, -1)

  U, S, Vt = np.linalg.svd(psi3, full_matrices=False)

  Kpsi3 = U @ np.diag(np.where(S > 1e-14, - 2 * S * np.log(S), - 2 * 1e-14 * np.log(1e-14))) @ Vt
  Kpsi2 = Kpsi3.reshape(psi2.shape)
  Kpsi = ncon([Kpsi2], [connect_to_orig])

  return Kpsi

# basic physics functions

def cyclic_Hamiltonian(H_local, L):
  d = H_local.shape[0]
  l = len(H_local.shape) // 2
  H_local = extend(H_local, list(range(l)), [d]*L)
  H = np.zeros([d]*(2*L), dtype=H_local.dtype)
  for i in range(L):
    H += H_local
    # shift one step
    H_local = ncon([H_local], [list(range(-2, -L-1, -1)) + [-1] + list(range(-L-2, -2*L-1, -1)) + [-L-1]])

  return H

def cyclic_state(psi_):
  L = len(psi_.shape)
  psi = np.zeros(psi_.shape, dtype=psi_.dtype)
  for i in range(L):
    psi += psi_
    psi_ = np.moveaxis(psi_, 0, -1)
  psi /= np.linalg.norm(psi)
  return psi

def get_c_model(model):
  if model == 'Ising':
    c = 1/2
  elif model == 'Potts':
    c = 4/5
  elif model == 'XX':
    c = 1
  elif model == 'Heisenberg':
    c = 1
  else:
    raise ValueError("model should be one of 'Ising', 'Potts', 'XX', 'Heisenberg'.")

  return c

def gen_Hamiltonian(model, L):
  I = np.array([[1.0, 0], [0, 1.0]])
  X = np.array([[0, 1.0], [1.0, 0]])
  Y = np.array([[0, -1.0 * 1j], [1.0 * 1j, 0]])
  Z = np.array([[1.0, 0], [0, -1.0]])

  w = np.exp(2j*np.pi/3)
  I3 = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
  X3 = np.array([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0]])
  Z3 = np.array([[1.0, 0, 0], [0, w, 0], [0, 0, w**2]])

  if model == 'Ising':
    d = 2
    H_local = - np.real(np.kron(Z, I) + np.kron(X, X))
  elif model == 'Potts':
    d = 3
    H_local = - np.real(np.kron(Z3, I3) + np.kron(Z3.T.conj(), I3) + np.kron(X3, X3.T.conj()) + np.kron(X3.T.conj(), X3))
  elif model == 'XX':
    d = 2
    H_local = np.real(np.kron(X, X) + np.kron(Y, Y))
  elif model == 'Heisenberg':
    d = 2
    H_local = np.real(np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z))
  else:
    raise ValueError("model should be one of 'Ising', 'Potts', 'XX', 'Heisenberg'.")
  H_local = H_local.reshape([d] * 4)

  return cyclic_Hamiltonian(H_local, L)

def state_to_Hamiltonian(psi, L=None):
  d = psi.shape[0]
  if L is None:
    L = len(psi.shape)

  rho1 = density_matrix(psi, [0])
  rho2 = density_matrix(psi, [0,1])

  K1 = K(rho1)
  K2 = K(rho2)
  H_local = (K2 - extend(K1, [0], [d, d])) / np.pi

  return cyclic_Hamiltonian(H_local, L)

def state_to_Hamiltonian2(psi):
  d = psi.shape[0]
  L = len(psi.shape)

  rho1 = density_matrix(psi, [0])
  rho2 = density_matrix(psi, [0,1])

  S1 = entropy(rho1)
  S2 = entropy(rho2)

  K1 = K(rho1)
  K2 = K(rho2)

  H_local = (K2 - extend(K1, [0], [d, d]))
  H_local = ((K2 - extend(K1, [0], [d, d])) - (S2 - S1) * np.eye(d**2).reshape([d]*4)) / (2 * L * np.sin(np.pi / L)**2 / np.sin(2 * np.pi / L))

  return cyclic_Hamiltonian(H_local, L)

def state_to_P(psi, L=None):
  d = psi.shape[0]
  if L is None:
    L = len(psi.shape)

  rho1 = density_matrix(psi, [0])
  rho2 = density_matrix(psi, [0,1])

  K1 = K(rho1)
  K2 = K(rho2)
  K21 = K2 - 0.5 * extend(K1, [0], [d, d]) - 0.5 * extend(K1, [1], [d, d])
  tmp = ncon([K21, K21], [[-5,-6,1,-3],[-4,1,-1,-2]])
  P_local = (tmp - np.transpose(tmp, [3,4,5,0,1,2]).conj()) / np.pi**2

  return 1j * cyclic_Hamiltonian(P_local, L)

def ground_state(H, cyclic=False):
  n = len(H.shape)//2
  shape = H.shape[:n]
  d = prod(shape)
  H_ = H.reshape(d, d)
  psi = np.linalg.eigh(H_)[1][:, 0]
  return psi.reshape(shape)

def excited_states(H, s=1):
  n = len(H.shape)//2
  shape = H.shape[:n]
  d = prod(shape)
  H_ = H.reshape(d, d)
  psis = np.linalg.eigh(H_)[1][:, :s].T.reshape((s,) + shape)
  return psis

def state_to_spectrum(psi, L=None):
  H = state_to_Hamiltonian(psi, L)
  return get_eigvals(H)

def get_c(psi, A, B, C, D):
  eta = get_eta(A, B, C, D)
  d = psi.shape[0]
  psi = psi.reshape(d**A, d**B, d**C, d**D)

  Sa = entropy_psi(psi, [0])
  Sb = entropy_psi(psi, [1])
  Sc = entropy_psi(psi, [2])
  Sd = entropy_psi(psi, [0,1,2])
  Sab = entropy_psi(psi, [0,1])
  Sbc = entropy_psi(psi, [1,2])

  return (Sab + Sbc - eta * Sa - eta * Sc - (1-eta) * Sb - (1-eta) * Sd) * 3 / h(eta)

def get_error(psi, A, B, C, D):
  eta = get_eta(A, B, C, D)
  d = psi.shape[0]
  psi = psi.reshape(d**A, d**B, d**C, d**D)

  psia = K_psi(psi, [0])
  psib = K_psi(psi, [1])
  psic = K_psi(psi, [2])
  psid = K_psi(psi, [0,1,2])
  psiab = K_psi(psi, [0,1])
  psibc = K_psi(psi, [1,2])

  psi1 = psiab + psibc - eta * psia - eta * psic - (1-eta) * psib - (1-eta) * psid

  Psi = psi.flatten()
  Psi1 = psi1.flatten()

  return np.linalg.norm(Psi1 - np.dot(Psi.conj(), Psi1) * Psi)

def get_eta_c(psi, verbose=False):
  from scipy.optimize import root_scalar
  Sa = entropy_psi(psi, [0])
  Sb = entropy_psi(psi, [1])
  Sc = entropy_psi(psi, [2])
  Sab = entropy_psi(psi, [0,1])
  Sbc = entropy_psi(psi, [1,2])
  Sd = entropy_psi(psi, [3])

  Delta = Sab + Sbc - Sa - Sc
  I = Sab + Sbc - Sb - Sd
  if verbose:
    print(Delta/I,Delta,I)

  eta = root_scalar(lambda eta: np.log(eta) / np.log(1-eta) - Delta/I, bracket=(1e-7, 1-1e-7)).root
  c = - Delta / np.log(eta) * 3
  return eta, c

# tools for screening
# always assume cyclic symmetry

def gen_random_psi(d, L):
  psi = np.random.uniform(size=[d]*L, low=-1, high=1) # better
  return cyclic_state(psi)

def step_simple_descent(psi, reverse=False):
  H = state_to_Hamiltonian(psi)
  psi_gnd = ground_state(H)
  if reverse:
    psi_ret = 2 * psi - psi_gnd
    psi_ret /= np.linalg.norm(psi_ret)
  else:
    psi_ret = psi_gnd
  return psi_ret

def converge_simple_descent(psi, reverse=False, max_iter=20, conv_abs=0.25, c_low=0.5, verbose=False):
  if psi is None:
    return None

  error = get_error_cyclic(psi)
  for i in range(max_iter):
    prev_error = error

    psi = step_simple_descent(psi, reverse=reverse)
    error = get_error_cyclic(psi)
    c = get_c_cyclic(psi)
    if prev_error < error < conv_abs:
      if verbose:
        print("converge simple descent!", i, error, c)
      break
    if c < c_low:
      # print("not converge1: over threshold", i, error, c)
      return None
  else:
    # print("not converge1: over max iter", i, error, c)
    return None
  return psi

def decompose(psi, ind1):
  '''Say psi has Schmidt decomposition \sum mu_i |i i>
  then we return [mu_i], [i, j -> |i j>]
  '''

  shape = psi.shape

  # connection that moves ind1 to front
  connect_to_front = []
  serial1 = 1
  serial2 = len(ind1) + 1
  for i in range(len(shape)):
    if i in ind1:
      connect_to_front.append(-serial1)
      serial1 += 1
    else:
      connect_to_front.append(-serial2)
      serial2 += 1

  # connection that moves ind1 to the original
  connect_to_orig = []
  for i in ind1:
    connect_to_orig.append(-i-1)
  for i in range(len(shape)):
    if i not in ind1:
      connect_to_orig.append(-i-1)

  # psi2: ind1 is at the front
  psi2 = ncon([psi], [connect_to_front])

  # psi3: block ind1 and the rest into two groups
  D = prod(psi2.shape[:len(ind1)])
  psi3 = psi2.reshape(D, -1)

  U, S, Vt = np.linalg.svd(psi3, full_matrices=False)
  V = Vt.T
  inds = S > 0
  U = U[:, inds]
  S = S[inds]
  V = V[:, inds]

  states3 = np.einsum("ik,jl->klij", U, V)
  states2 = states3.reshape((len(S),len(S)) + psi2.shape)
  states = ncon([states2], [[-1, -2] + [v-2 for v in connect_to_orig]])

  return (S, states)

def S_order0(mu, states):
  '''return S0, where
  S = S0
    + eps Szbar \dot |d psi>
    + eps Sz \dot |d psi>*
    + 1/2 eps^2 Szbarzbar \dot |d psi> |d psi>
    + 1/2 eps^2 Szbarz \dot |d psi> |d psi>*
    + 1/2 eps^2 Szzbar \dot |d psi>* |d psi>
    + 1/2 eps^2 Szz \dot |d psi>* |d psi>*
  note Szbar = Sz^*
  '''
  return -sum(mu**2 * np.log(mu**2))

def S_order1(mu, states):
  '''return Sz, where
  S = S0
    + eps Szbar \dot |d psi>
    + eps Sz \dot |d psi>*
    + 1/2 eps^2 Szbarzbar \dot |d psi> |d psi>
    + 1/2 eps^2 Szbarz \dot |d psi> |d psi>*
    + 1/2 eps^2 Szzbar \dot |d psi>* |d psi>
    + 1/2 eps^2 Szz \dot |d psi>* |d psi>*
  note Szbar = Sz^*
  '''
  return sum((-mu[i] * np.log(mu[i]**2) * states[i,i] for i in range(len(mu))))

def my_ncon(tensors, connects):
  numbers = list(sorted(set(sum(connects, start=[]))))
  alphabets = [chr(ord('a')+i) for i in range(len(numbers))]

  number_to_alphabet = dict(zip(numbers, alphabets))

  einsum_connects = [''.join([number_to_alphabet[number] for number in connect]) for connect in connects]

  output = []
  for number in numbers:
    if number < 0:
      output.append(number_to_alphabet[number])
  einsum_output = ''.join(reversed(output))

  return np.einsum(','.join(einsum_connects) + '->' + einsum_output, *tensors)

def S_order2(mu, states):
  '''return Szz, Szzbar, where
  S = S0
    + eps Szbar \dot |d psi>
    + eps Sz \dot |d psi>*
    + 1/2 eps^2 Szbarzbar \dot |d psi> |d psi>
    + 1/2 eps^2 Szbarz \dot |d psi> |d psi>*
    + 1/2 eps^2 Szzbar \dot |d psi>* |d psi>
    + 1/2 eps^2 Szz \dot |d psi>* |d psi>*
  note Szz = swap(Szz)
       Szzbar = swap(Szzbar)^*
       Szbarz = Szzbar^*
       Szbarzbar = Szz^*
  '''
  L = len(states.shape) - 2

  def fzz(mu1, mu2):
    if np.abs(mu1 - mu2) > 1e-10:
      return mu1 * mu2 * (np.log(mu1**2) - np.log(mu2**2)) / (mu1**2 - mu2**2)
    else:
      return 1

  coefzz = np.asarray([[-fzz(mu1, mu2) for mu2 in mu] for mu1 in mu])
  connect1 = [1,2] + [-i for i in range(1,L+1)]
  connect2 = [2,1] + [-i for i in range(L+1,2*L+1)]
  Szz = my_ncon([coefzz, states, states], [[1,2], connect1, connect2])

  def fzzbar(mu1, mu2):
    if np.abs(mu1 - mu2) > 1e-10:
      return (mu1**2 * np.log(mu1**2) - mu2**2 * np.log(mu2**2)) / (mu1**2 - mu2**2)
    else:
      mu = (mu1 + mu2) / 2
      return (np.log(mu**2) + 1)

  S0 = S_order0(mu, states)
  coefzzbar = np.asarray([[-fzzbar(mu1, mu2)-S0 for mu2 in mu] for mu1 in mu])
  connect1 = [1,2] + [-i for i in range(1,L+1)]
  connect2 = [1,2] + [-i for i in range(L+1,2*L+1)]
  Szzbar = my_ncon([coefzzbar, states, states.conj()], [[1,2], connect1, connect2])

  return Szz, Szzbar

def cyclic1(v_):
  L = len(v_.shape)
  v = np.zeros(v_.shape, dtype=v_.dtype)
  for i in range(L):
    v += v_
    v_ = np.moveaxis(v_, 0, -1)
  return v

def cyclic2(T_):
  L = len(T_.shape) // 2
  T = np.zeros(T_.shape, dtype=T_.dtype)
  for i in range(L):
    T += T_
    T_ = np.moveaxis(T_, [0, L], [L-1, 2*L-1])
  return T

def S_Delta_order0(psi):
  L = len(psi.shape)
  S1 = entropy_psi(psi, [0])
  S2 = entropy_psi(psi, [0,1])

  return (S2 - S1) * L

def S_Delta_order1(psi):
  mu1, states1 = decompose(psi, [0])
  mu2, states2 = decompose(psi, [0,1])

  return cyclic1(S_order1(mu2, states2) - S_order1(mu1, states1))

def S_Delta_order2(psi):
  mu1, states1 = decompose(psi, [0])
  mu2, states2 = decompose(psi, [0,1])

  Szz1, Szzbar1 = S_order2(mu1, states1)
  Szz2, Szzbar2 = S_order2(mu2, states2)

  return cyclic2(Szz2 - Szz1), cyclic2(Szzbar2-Szzbar1)

def get_c_cyclic(psi):
  L = len(psi.shape)

  S1 = entropy_psi(psi, [0])
  S2 = entropy_psi(psi, [0,1])

  return 3 * (S2 - S1) / np.log(np.sin(2 * np.pi / L) / np.sin(np.pi / L))

def get_error_cyclic(psi):
  L = len(psi.shape)

  K_psi1 = K_psi(psi, [0])
  K_psi2 = K_psi(psi, [0,1])

  K_psi_ = cyclic1(K_psi2 - K_psi1)

  return np.sqrt(np.dot(K_psi_.flatten().conj(), K_psi_.flatten())-np.dot(psi.flatten().conj(), K_psi_.flatten())**2 + 1e-14) / L

def step_modified_Newton(psi, verbose=False):
  S = S_Delta_order0(psi)
  Sz = S_Delta_order1(psi)
  Szz, Szzbar = S_Delta_order2(psi)
  D = prod(psi.shape)
  Sz = Sz.reshape(D, 1)
  Szz = Szz.reshape(D, D)
  Szzbar = Szzbar.reshape(D, D)
  psi_ = psi.reshape(D)

  regulatorA = np.block([[np.tensordot(psi_, psi_.conj(), axes=0), np.zeros((D, D), dtype=psi.dtype)], \
                        [np.zeros((D, D), dtype=psi.dtype), np.tensordot(psi_.conj(), psi_, axes=0)]])
  regulatorb = np.block([[-S * psi_.reshape(D, 1)], [-S * psi_.conj().reshape(D, 1)]])
  A = np.block([[Szzbar, Szz], [Szz.conj(), Szzbar.conj()]]) + regulatorA
  b = np.block([[Sz], [Sz.conj()]]) + regulatorb
  diff = np.linalg.solve(A, b)
  if verbose:
    print('eigvalsh', np.sort(np.abs(np.linalg.eigvalsh(A)))[:10])
    print('diff', np.max(np.abs(diff)))

  psi0 = psi - diff[:D].reshape(psi.shape)
  psi0 /= np.linalg.norm(psi0)

  return psi0

def converge_modified_Newton(psi, max_iter1=10, conv_abs1=0.05, max_iter2=15, error_high=0.5, verbose=False, verbose_inner=False):
  if psi is None:
    return None

  # stage1: determine if the state converges
  for i in range(max_iter1):
    psi = step_modified_Newton(psi, verbose=verbose_inner)

    error = get_error_cyclic(psi)
    c = get_c_cyclic(psi)
    if error < conv_abs1:
      if verbose:
        print("converge modified Newton!", i, error, c)
      break
  else:
    if verbose:
      print("not converge modified Newton: over max iter", i, error, c)
    return psi

  # stage2: try to get higher precision
  i_opt = 0
  psi_opt = psi
  error_opt = error
  for i in range(max_iter2):
    psi = step_modified_Newton(psi, verbose=verbose_inner)

    error = get_error_cyclic(psi)
    if error < error_opt:
      i_opt = i+1
      psi_opt = psi
      error_opt = error
    else:
      break
  if verbose:
    print("higher precision", i_opt, error_opt, get_c_cyclic(psi_opt))
  return psi_opt

# analyze state
def print_test_cricital(psi, A, B, C, D):
  print(f'eta = {get_eta(A, B, C, D)}, c = {get_c(psi, A, B, C, D)}, error = {get_error(psi, A, B, C, D)}')

def print_plot_critical(psi, n=20, filename=None):
  rho1 = density_matrix(psi, [0])
  rho2 = density_matrix(psi, [0,1])
  print('eigvals1', get_eigvals(rho1))
  print('eigvals2', get_eigvals(rho2))

  c = get_c_cyclic(psi)
  print('c', c)
  error = get_error_cyclic(psi)
  print('error', error)
  eigvals = state_to_spectrum(psi)
  print('eigvals', eigvals)

  plt.figure()
  plt.plot(eigvals[:n])
  plt.grid(True)
  if filename:
    plt.savefig(filename, dpi=300)
    plt.close()

  # # larger L
  # H = state_to_Hamiltonian(psi, L=6)
  # psi6 = ground_state(H)

def state_to_plot_spectrum(psi, L=None, n=20):
  eigvals = state_to_spectrum(psi, L)

  plt.plot(eigvals[:n] - eigvals[0])
  plt.grid(True)

# clustering
def get_clusters(points, key=None, abs_eps=0.005):
  if key is None:
    return _get_clusters(points, abs_eps=abs_eps)
  else:
    points_sorted = sorted(points, key=key)
    ref_points = [key(point) for point in points_sorted]
    clustered_ref_points = _get_clusters(ref_points, abs_eps=abs_eps)
    clusters = []
    begin = 0
    for cluster in clustered_ref_points:
      end = begin + len(cluster)
      clusters.append(points_sorted[begin:end])
      begin = end
    return clusters

def _get_clusters(points, abs_eps = 0.005):
  # better to be split into differnt group, than to be seen as the same group
  points_sorted = sorted(points)

  clusters = []
  curr_point = points_sorted[0]
  curr_cluster = [curr_point]
  for point in points_sorted[1:]:
    if point < curr_point + abs_eps:
      curr_cluster.append(point)
    else:
      clusters.append(curr_cluster)
      curr_cluster = [point]
    curr_point = point
  clusters.append(curr_cluster)
  return clusters

# semion states
def get_binary(b):
  for i in range(2**b):
    s = (bin(i)[2:]).zfill(b)
    yield tuple(map(int, s))

def gen_psi(zs):
  '''when len(zs) is odd, interpret it as having a point at infinity'''

  n = len(zs)
  if n%2 == 0:
    N = n
  else:
    N = n + 1

  psi = np.zeros((2,)*N, dtype=complex)
  for string in get_binary(N):
    if sum(string) == N//2:
      val = 1
      for i in range(n):
        for j in range(i+1, n):
          if string[i] == string[j]:
            val *= (zs[j] - zs[i])
      psi[string] = val

  return psi / np.linalg.norm(psi)

def threeD_to_complex(x, y, z):
  tmp_r = (x**2 + y**2 + z**2)**0.5
  x, y, z = x/tmp_r, y/tmp_r, z/tmp_r

  theta = np.arccos(z)
  # print(theta)
  phi = np.arctan2(x, y)

  r = 2 * np.cos(theta/2) / np.sin(theta/2)
  return r * np.exp(phi * 1j)

def threeDs_to_complexes(xyzs):
  return [threeD_to_complex(x, y, z) for (x, y, z) in xyzs]

def J(psi, indab=[0,1], indbc=[1,2]):
  psiab = K_psi(psi, indab)
  psibc = K_psi(psi, indbc)

  return np.dot(psiab.conj().flatten(), psibc.flatten())