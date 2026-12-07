"""QuantumFluxProb core library.

Observation maps for edge-coherence reconstruction from population derivatives
under diagonal controls, exact rank tools and graph invariants.

Conventions (as in the manuscript)
  * Edge e = (i, j) with i < j; oriented incidence B[i, e] = +1, B[j, e] = -1.
  * Kick phases: gamma_e = tau (d_i - d_j) / hbar.  With lattice phases
    tau d_i / hbar = (2 pi / L) c_i the weights are functions of (c_i - c_j) mod L.
  * Real-coherence map  Phi^K_m : K -> (B diag(sin gamma^(nu)) K)_nu
  * Current map         Phi^J_m : J -> (B J, (B diag(cos gamma^(nu)) J)_nu)
  * Linearized map      Psi_m   : K -> (B diag(B^T d^(nu)) K)_nu = (L(K) d^(nu))_nu
  * Quench current map  C_m     : J -> (B J, (B diag(g^(nu) o g^(nu)) J)_nu)
"""
from __future__ import annotations

import itertools
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix

# Integer weight tables for lattice phases (value at (c_i - c_j) mod L).
# K, L=4 : sin(pi/2 k)            -> 0, 1, 0, -1
# K, L=6 : (2/sqrt3) sin(pi/3 k)  -> 0, 1, 1, 0, -1, -1   (column scaling, rank-neutral)
# J, L=4 : cos(pi/2 k)            -> 1, 0, -1, 0
# J, L=6 : 2 cos(pi/3 k)          -> 2, 1, -1, -2, -1, 1  (block scaling, rank-neutral)
LUT = {
    ("K", 4): [0, 1, 0, -1],
    ("K", 6): [0, 1, 1, 0, -1, -1],
    ("J", 4): [1, 0, -1, 0],
    ("J", 6): [2, 1, -1, -2, -1, 1],
}


def edges_of(G: nx.Graph) -> list[tuple[int, int]]:
    return sorted(tuple(sorted(e)) for e in G.edges())


def incidence(n: int, E: Sequence[tuple[int, int]]) -> np.ndarray:
    B = np.zeros((n, len(E)), dtype=np.int64)
    for q, (i, j) in enumerate(E):
        B[i, q] = 1
        B[j, q] = -1
    return B


def lattice_matrix(n, E, profiles, kind, lattice=4) -> np.ndarray:
    """Integer stacked matrix for kind in {'K','J','D','C'}.

    K, J: profiles are lattice labels c_i in Z_L.
    D   : integer potential profiles (linearized map Psi_m).
    C   : integer potential profiles (quench current map, weights g^2) with baseline.
    """
    B = incidence(n, E)
    rows = [B] if kind in ("J", "C") else []
    for p in profiles:
        if kind == "D":
            w = np.array([p[i] - p[j] for i, j in E])
        elif kind == "C":
            w = np.array([(p[i] - p[j]) ** 2 for i, j in E])
        else:
            lut = LUT[(kind, lattice)]
            w = np.array([lut[(p[i] - p[j]) % lattice] for i, j in E])
        rows.append(B * w)
    return np.vstack(rows) if rows else np.zeros((0, len(E)), dtype=np.int64)


def exact_rank(A: np.ndarray) -> int:
    if A.size == 0:
        return 0
    return int(DomainMatrix.from_list(A.astype(object).tolist(), ZZ).rank())


def real_matrix(n, E, phases, kind) -> np.ndarray:
    """Floating stacked matrix for real phase profiles (phases = tau d / hbar)."""
    B = incidence(n, E).astype(float)
    rows = [B] if kind == "J" else []
    for ph in phases:
        g = np.array([ph[i] - ph[j] for i, j in E])
        w = np.sin(g) if kind == "K" else np.cos(g)
        rows.append(B * w)
    return np.vstack(rows)


def arboricity(G: nx.Graph) -> int:
    """Nash-Williams formula by exhaustive subset search (small graphs only)."""
    n = G.number_of_nodes()
    if G.number_of_edges() == 0:
        return 0
    best = 1
    nodes = list(G.nodes())
    for k in range(2, n + 1):
        for S in itertools.combinations(nodes, k):
            e = G.subgraph(S).number_of_edges()
            best = max(best, -(-e // (k - 1)))
    return best


def degeneracy(G: nx.Graph) -> int:
    return max(nx.core_number(G).values()) if G.number_of_edges() else 0


def named_graphs() -> list[tuple[str, nx.Graph]]:
    """The thirteen graphs of Table 1, in the certificate order."""
    out = [("Cycle C6", nx.cycle_graph(6))]
    out += [(f"K{n}", nx.complete_graph(n)) for n in range(4, 9)]
    out += [("K3,3", nx.complete_bipartite_graph(3, 3)), ("K4,4", nx.complete_bipartite_graph(4, 4))]
    out += [(f"{n}x{n} grid", nx.convert_node_labels_to_integers(nx.grid_2d_graph(n, n))) for n in (3, 4)]
    out += [("Petersen", nx.petersen_graph()), ("Wheel W7", nx.wheel_graph(7))]
    g = nx.complete_graph(5)
    g.add_edges_from([(0, 5)] + [(i, i + 1) for i in range(5, 14)])
    out.append(("K5 + tail", g))
    return out


def stacked_sigma_min(n, E, phases, kind) -> float:
    A = real_matrix(n, E, phases, kind)
    return float(np.linalg.svd(A, compute_uv=False)[-1])
