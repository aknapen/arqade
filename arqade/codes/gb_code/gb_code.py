import numpy as np
import galois

from qldpc.codes.quantum import CSSCode
from qldpc.circuits import get_memory_experiment
from arqade.noise_models import make_noise_model
from qldpc.objects import Pauli

def get_check_matrices(A_poly: list[tuple[int, int]], B_poly: list[tuple[int, int]], l, m):
    '''
    args:
        A_poly: List of tuples (x_pow, y_pow) indicating terms in the a(x,y) polynomial
        B_poly: List of tuples (x_pow, y_pow) indicating terms in the b(x,y) polynomial
        l: Width of grid
        m: Height of grid
    '''

    # Code Construction
    def permutation_matrix(dim, pow):
        I = galois.GF2.Identity(dim)
        S = np.delete(I, 0, 0)
        return np.linalg.matrix_power(np.vstack((S, I[0])), pow)

    M = [np.kron(permutation_matrix(l, i), galois.GF2.Identity(m)) @ 
                np.kron(galois.GF2.Identity(l) , permutation_matrix(m, j)) 
                for i in range(l) 
                for j in range(m)]
    
    def poly2mat(M_idx, M):
        mat = galois.GF2.Zeros(M[0].shape)
        for term_idx in M_idx:
            mat += M[term_idx]
        return mat

    A_idx = [x * m + y for x,y in A_poly]
    B_idx = [x * m + y for x,y in B_poly]
    
    A = poly2mat(A_idx, M)
    B = poly2mat(B_idx, M)
    
    # Hx, Hz
    return np.hstack((A, B)), np.hstack((B.T, A.T))

def get_code_metadata(params: tuple):
    if params == (72,8,10):
        A_poly = [(0,0), (9,0), (28,0), (31,0)]
        B_poly = [(0,0), (1,0), (21,0), (34,0)]
        l = 36
        m = 1
    elif params == (90,8,10):
        A_poly = [(0,1), (0,2), (9,0)]
        B_poly = [(0,0), (2,0), (7,0),]
        l = 15
        m = 3
    elif params == (96,10,12):
        A_poly = [(0,0), (0,1), (1,1), (9,0)]
        B_poly = [(0,0), (2,0), (7,0), (9,2)]
        l = 12
        m = 4
    elif params == (128,16,8):
        A_poly = [(0,1), (0,2), (0,5), (6,0)]
        B_poly = [(0,2), (2,0), (3,0), (7,0)]
        l = 8
        m = 8
    else:
        raise NotImplementedError(f"[[{params[0]},{params[1]},{params[2]}]] GB code is not supported")
    
    return A_poly, B_poly, l, m

def get_code_and_circuits(params: tuple, p: float, noise_model: str):
    _,_,d = params
    A_poly, B_poly, l, m = get_code_metadata(params)
    Hx, Hz = get_check_matrices(A_poly, B_poly, l, m)

    code = CSSCode(code_x=Hx, code_z=Hz)

    model = make_noise_model(noise_model, p)
    
    x_error_ckt = get_memory_experiment(
        code, num_rounds=d, basis=Pauli.Z, noise_model=model
    )
    z_error_ckt = get_memory_experiment(
        code, num_rounds=d, basis=Pauli.X, noise_model=model
    )

    return code, { Pauli.X: x_error_ckt, Pauli.Z: z_error_ckt }