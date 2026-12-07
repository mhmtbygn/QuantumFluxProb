"""Bounded, targeted tests of Conjecture 1 (m^K = a(G), m^J = a(G) - 1).

1. Regenerates a lattice certificate for every connected graph with 2 <= N <= 7
   (networkx graph atlas, 995 graphs) and compares with atlas_certificates.json.
   The search is bounded (at most 3000 random lattice profiles per lattice).
   A failure would only mean "no certificate found", never a counterexample;
   none occurred.
2. Classifies each graph by the analytic result that already covers it:
     forest/unicyclic (Theorem 4), q = a (Theorem 5), core reduction with the
     vertex bound m^K <= ceil(n_c/2), m^J <= ceil(n_c/2)-1 on the (a+1)-core
     (Theorems 6 and 7), or certificate only.
3. Random-profile rank tests are NOT used as proofs anywhere.
"""
import json
import os

OUTDIR = os.environ.get("QFP_OUT", "results")
os.makedirs(OUTDIR, exist_ok=True)
import random

import networkx as nx
import numpy as np
from networkx.generators.atlas import graph_atlas_g

import quantumfluxprob as q


def certify(G, kind, m, rng, tries=3000):
    n, E = G.number_of_nodes(), q.edges_of(G)
    if kind == "J" and m == 0:
        return q.exact_rank(q.lattice_matrix(n, E, [], "J", 4)) == len(E)
    for lat in (4, 6):
        for _ in range(tries):
            P = [[rng.randrange(lat) for _ in range(n)] for _ in range(m)]
            A = q.lattice_matrix(n, E, P, kind, lat)
            if np.linalg.matrix_rank(A.astype(float)) < len(E):
                continue
            if q.exact_rank(A) == len(E):
                return True
    return False


def classify(G, a):
    M, N = G.number_of_edges(), G.number_of_nodes()
    if M <= N:
        return "forest or unicyclic (Thm 4)"
    if q.degeneracy(G) == a:
        return "degeneracy = arboricity (Thm 5)"
    core = nx.k_core(G, a + 1)
    nc = core.number_of_nodes()
    if (nc + 1) // 2 <= a and (nc + 1) // 2 - 1 <= a - 1:
        return "core reduction + vertex bound (Thms 6-7), K and J"
    if (nc + 1) // 2 <= a:
        return "core reduction + vertex bound, K only; J by certificate"
    return "certificate only"


def main():
    rng = random.Random(20261202)
    stored = {r["atlas"]: r for r in json.load(open("atlas_certificates.json"))}
    counts, fails = {}, []
    for idx, G in enumerate(graph_atlas_g()):
        if G.number_of_nodes() < 2 or not nx.is_connected(G):
            continue
        a = q.arboricity(G)
        assert stored[idx]["a"] == a
        okK = certify(G, "K", a, rng)
        okJ = certify(G, "J", a - 1, rng)
        if not (okK and okJ):
            fails.append(idx)
        c = classify(G, a)
        counts[c] = counts.get(c, 0) + 1
    assert not fails, fails
    res = {"graphs": sum(counts.values()), "search_failures": fails, "coverage": counts}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(OUTDIR, "results_conjecture.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
