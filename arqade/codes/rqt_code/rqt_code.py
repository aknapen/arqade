import pickle
from os import path

from qldpc.codes import CSSCode
from qldpc.circuits.memory import get_memory_experiment
from arqade.noise_models import make_noise_model
from qldpc.objects import Pauli

def get_parity_check_matrices(num_qubits: int, d: int):
    '''
        Returns the parity check matrices for the RQT codes
        used in arXiv:2601.17580. The possible code parameters
        are: [[54, 11, 4]], [108, 18, 4]], [[60, 2, 6]]

        Parameters:
            num_qubits (int): number of data qubits in the RQT code
                              to be generated
            d (int): code distance of the RQT code to be generated
    '''
    if d not in [4,6]:
        raise NotImplementedError(f"d = {d} RQT code is not supported")
    
    check_file = path.join(path.dirname(path.abspath(__file__)),
                           f"rqt_d={d}_di={num_qubits}.pkl")
    with open(check_file, "rb") as f:
        data = pickle.load(f)
    return data["Hx"], data["Hz"]

def get_code_and_circuits(params: tuple[int,int,int], p: float, noise_model: str):
    # Constructs the RQT codes used in arXiv:2601.17580
    n,_,d = params
    if not d in [4, 6]:
        raise NotImplementedError(f"d = {d} RQT code is not supported")

    Hx, Hz = get_parity_check_matrices(n, d)
    
    code = CSSCode(Hx, Hz)

    noise_model = make_noise_model(noise_model, p)

    x_error_ckt = get_memory_experiment(code, num_rounds=d, basis=Pauli.Z, noise_model=noise_model)
    z_error_ckt = get_memory_experiment(code, num_rounds=d, basis=Pauli.X, noise_model=noise_model)
    
    return code, { Pauli.X: x_error_ckt, Pauli.Z: z_error_ckt }