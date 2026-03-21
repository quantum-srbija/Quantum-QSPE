"""
QSPE - Quantum Spectral Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
LAMBDA_REG = 0.02
NUM_EIG = 8


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def compute_quantum_kernel():
    n_states = 1 << NUM_QUBITS
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)

    statevectors = []
    for v in range(n_states):
        feat = value_to_features(v)
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        statevectors.append(sv)

    K = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(i, n_states):
            fid = abs(statevectors[i].inner(statevectors[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def quantum_spectral_regression(K, y, n_eig=NUM_EIG, lam=LAMBDA_REG):
    n = K.shape[0]
    eigvals, eigvecs = np.linalg.eigh(K)
    idx = np.argsort(eigvals)[::-1][:n_eig]
    vals = np.maximum(eigvals[idx], 1e-12)
    vecs = eigvecs[:, idx]

    Z = vecs * np.sqrt(vals)
    beta = np.linalg.solve(
        Z.T @ Z + lam * np.eye(n_eig), Z.T @ y)
    pred = Z @ beta

    return pred, vals


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    print(f"\n--- Kvantni kernel (ZZFeatureMap, {NUM_QUBITS}q, reps=1) ---")
    K = compute_quantum_kernel()
    print(f"  Kernel matrica: {K.shape}, rang: {np.linalg.matrix_rank(K)}")

    print(f"\n--- QSPE: spektralna regresija ({NUM_EIG} sopstvenih vrednosti) ---")
    dists = []
    for pos in range(7):
        y = build_empirical(draws, pos)

        pred, eigvals = quantum_spectral_regression(K, y)

        pred = pred - pred.min()
        if pred.sum() > 0:
            pred /= pred.sum()
        dists.append(pred)

        mse = np.mean((pred - y) ** 2)
        ev_str = " ".join(f"{v:.3f}" for v in eigvals[:4])
        top_idx = np.argsort(pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{pred[i]:.3f}" for i in top_idx)
        print(f"  Poz {pos+1}: MSE={mse:.6f}  eig=[{ev_str}...]  {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QSPE, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()



"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel (ZZFeatureMap, 5q, reps=1) ---
  Kernel matrica: (32, 32), rang: 32

--- QSPE: spektralna regresija (8 sopstvenih vrednosti) ---
  Poz 1: MSE=0.001375  eig=[2.312 1.470 1.377 1.333...]  4:0.074 | 5:0.066 | 3:0.061
  Poz 2: MSE=0.000468  eig=[2.312 1.470 1.377 1.333...]  6:0.070 | 7:0.061 | 2:0.060
  Poz 3: MSE=0.000284  eig=[2.312 1.470 1.377 1.333...]  16:0.054 | 21:0.053 | 3:0.052
  Poz 4: MSE=0.000273  eig=[2.312 1.470 1.377 1.333...]  17:0.064 | 22:0.058 | 23:0.056
  Poz 5: MSE=0.000477  eig=[2.312 1.470 1.377 1.333...]  24:0.074 | 18:0.066 | 23:0.056
  Poz 6: MSE=0.000683  eig=[2.312 1.470 1.377 1.333...]  36:0.071 | 32:0.062 | 35:0.058
  Poz 7: MSE=0.001908  eig=[2.312 1.470 1.377 1.333...]  37:0.060 | 38:0.060 | 29:0.054

==================================================
Predikcija (QSPE, deterministicki, seed=39):
[4, 6, 16, 17, 24, 36, 37]
==================================================
"""



"""
QSPE - Quantum Spectral Regression

spektralna regresija (eigendecomposition kernela) koristi samo prvih NUM_EIG sopstvenih vrednosti i vektora
za projekciju na niz brojeva koji predstavljaju frekvencije brojeva na odgovarajucoj poziciji
Zatim se na osnovu ovih vrednosti fituje ridge regresija
Deterministicki, brz
"""
