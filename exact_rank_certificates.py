"""Exact re-verification of every stored rank certificate.

Nothing is searched here: each stored profile set is turned into an integer
matrix and its rank is computed exactly over ZZ (SymPy DomainMatrix).

Blocks
  1. The 39 Table-1 certificates (13 graphs x {K, J, D}) in certificates.json.
  2. The explicit K4 matrices printed in equations (102)-(103) of the manuscript.
  3. All 995 connected graphs with 2 <= N <= 7 at the arboricity threshold
     (K with a(G) profiles, J with a(G)-1 profiles plus baseline).
  4. Complete graphs K9..K16: current certificates with a(G)-1 profiles.
  5. Quench-current map C_m (weights g^2 plus baseline) at m = a(G)-1:
     the Table-1 graphs, K9..K16 and all 995 atlas graphs.
  6. Orientation and global-phase invariance spot checks.
"""
import json
import os

OUTDIR = os.environ.get("QFP_OUT", "results")
os.makedirs(OUTDIR, exist_ok=True)
import random

import networkx as nx
import numpy as np

import quantumfluxprob as q

RESULTS = {}


def check_table1():
    data = json.load(open("certificates.json"))
    named = dict(q.named_graphs())
    out = []
    for entry in data:
        G = named[entry["graph"]]
        E = q.edges_of(G)
        assert [tuple(e) for e in entry["edges"]] == E, entry["graph"]
        a = q.arboricity(G)
        assert a == entry["a"], (entry["graph"], a)
        for kind, m_expected in (("K", a), ("J", a - 1), ("D", entry["mD"])):
            c = entry[kind]
            A = q.lattice_matrix(G.number_of_nodes(), E, c["profiles"], kind, c["lattice"])
            assert len(c["profiles"]) == m_expected
            r = q.exact_rank(A)
            assert r == len(E) == c["rank"], (entry["graph"], kind, r)
        out.append({"graph": entry["graph"], "N": G.number_of_nodes(), "M": len(E), "a": a,
                    "degeneracy": q.degeneracy(G), "mK": a, "mJ": a - 1, "mD": entry["mD"]})
    RESULTS["table1"] = {"certificates_verified": 3 * len(data), "graphs": out}
    print(f"[1] Table 1: {3 * len(data)} certificates verified exactly")


def check_k4_equations():
    E = q.edges_of(nx.complete_graph(4))
    A86 = q.lattice_matrix(4, E, [[1, 0, 3, 2], [3, 1, 2, 2]], "K", 4)
    printed86 = np.array([[1, 0, -1, 0, 0, 0], [-1, 0, 0, 1, 0, 0], [0, 0, 0, -1, 0, 1], [0, 0, 1, 0, 0, -1],
                          [0, 1, 1, 0, 0, 0], [0, 0, 0, -1, -1, 0], [0, -1, 0, 1, 0, 0], [0, 0, -1, 0, 1, 0]])
    assert (A86 == printed86).all() and q.exact_rank(A86) == 6
    A87 = q.lattice_matrix(4, E, [[5, 2, 0, 3]], "J", 6)
    printed87 = np.array([[1, 1, 1, 0, 0, 0], [-1, 0, 0, 1, 1, 0], [0, -1, 0, -1, 0, 1], [0, 0, -1, 0, -1, -1],
                          [-2, 1, -1, 0, 0, 0], [2, 0, 0, -1, 1, 0], [0, -1, 0, 1, 0, -2], [0, 0, 1, 0, -1, 2]])
    assert (A87 == printed87).all() and q.exact_rank(A87) == 6
    RESULTS["k4_equations"] = "equations (102) and (103) reproduced entry by entry; rank 6 over ZZ"
    print("[2] K4 matrices of equations (102)-(103) reproduced, rank 6")


def check_atlas():
    data = json.load(open("atlas_certificates.json"))
    byN = {}
    not_covered = 0
    atlas = {i: g for i, g in enumerate(nx.graph_atlas_g()) if len(g) >= 2 and nx.is_connected(g)}
    assert len(data) == len(atlas) and {r["atlas"] for r in data} == set(atlas)
    for rec in data:
        n, E = rec["N"], [tuple(e) for e in rec["edges"]]
        assert n == len(atlas[rec["atlas"]]) and E == q.edges_of(atlas[rec["atlas"]])
        G = nx.Graph(E)
        assert nx.is_connected(G) and G.number_of_nodes() == n
        a = q.arboricity(G)
        assert a == rec["a"]
        cK = rec["K"]
        assert len(cK["profiles"]) == a
        assert q.exact_rank(q.lattice_matrix(n, E, cK["profiles"], "K", cK["lattice"])) == len(E)
        cJ = rec["J"]
        assert len(cJ["profiles"]) == a - 1
        lat = cJ["lattice"] or 4
        assert q.exact_rank(q.lattice_matrix(n, E, cJ["profiles"], "J", lat)) == len(E)
        byN[n] = byN.get(n, 0) + 1
        not_covered += q.degeneracy(G) > a
    RESULTS["atlas"] = {"graphs": len(data), "by_N": byN,
                        "degeneracy_exceeds_arboricity": not_covered,
                        "statement": "m^K = a(G) and m^J = a(G)-1 for every connected graph with 2<=N<=7"}
    print(f"[3] atlas: {len(data)} connected graphs (N<=7) certified for K and J; "
          f"{not_covered} of them not covered by the degeneracy theorem")


def check_complete_currents():
    extra = json.load(open("extra_certificates.json"))["complete_graph_current_certificates"]
    done = []
    for N, c in sorted(extra.items(), key=lambda t: int(t[0])):
        N = int(N)
        E = q.edges_of(nx.complete_graph(N))
        assert len(c["profiles"]) == (N + 1) // 2 - 1
        assert q.exact_rank(q.lattice_matrix(N, E, c["profiles"], "J", c["lattice"])) == len(E)
        done.append(N)
    RESULTS["complete_currents"] = {"N": done, "profiles": "ceil(N/2)-1 plus baseline"}
    print(f"[4] complete-graph current certificates verified for N = {done}")


def check_quench_currents():
    extra = json.load(open("extra_certificates.json"))
    named = dict(q.named_graphs())
    alias = {"C6": "Cycle C6", "K33": "K3,3", "K44": "K4,4", "grid3": "3x3 grid", "grid4": "4x4 grid",
             "W7": "Wheel W7", "K5tail": "K5 + tail", "Petersen": "Petersen"}
    ok = []
    for name, P in extra["quench_current_named"].items():
        G = named.get(alias.get(name, name)) or nx.complete_graph(int(name[1:]))
        E = q.edges_of(G)
        assert len(P) == q_arb(G) - 1
        assert q.exact_rank(q.lattice_matrix(G.number_of_nodes(), E, P, "C")) == len(E)
        ok.append(name)
    cnt = 0
    for rec in extra["quench_current_atlas"]:
        G = nx.graph_atlas(rec["atlas"])
        E = q.edges_of(G)
        assert len(rec["profiles"]) == rec["a"] - 1
        assert q.exact_rank(q.lattice_matrix(G.number_of_nodes(), E, rec["profiles"], "C")) == len(E)
        cnt += 1
    RESULTS["quench_currents"] = {"named": ok, "atlas_graphs": cnt,
                                  "statement": "third-derivative quench current map with a(G)-1 profiles plus baseline is injective"}
    print(f"[5] quench-current certificates: {len(ok)} named graphs and {cnt} atlas graphs")


def q_arb(G):
    if nx.is_isomorphic(G, nx.complete_graph(G.number_of_nodes())):
        return (G.number_of_nodes() + 1) // 2
    return q.arboricity(G)


def check_invariances():
    rng = random.Random(1)
    data = json.load(open("certificates.json"))
    named = dict(q.named_graphs())
    for entry in data[:6]:
        G = named[entry["graph"]]
        E = q.edges_of(G)
        n = G.number_of_nodes()
        flips = np.array([rng.choice([1, -1]) for _ in E])
        reversed_E = [e if f == 1 else e[::-1] for e,f in zip(E,flips)]
        for kind in ("K", "J", "D"):
            c = entry[kind]; lat = c["lattice"] or 4
            A = q.lattice_matrix(n,E,c["profiles"],kind,lat)
            Ar = q.lattice_matrix(n,reversed_E,c["profiles"],kind,lat)
            assert np.array_equal(Ar, A if kind in ("K","D") else A*flips)
            assert q.exact_rank(Ar) == len(E)
            shifted = [[(x + 3) % lat if kind != "D" else x+3 for x in p] for p in c["profiles"]]
            assert np.array_equal(q.lattice_matrix(n,E,shifted,kind,lat),A)
        P=[list(range(n))]
        assert np.array_equal(q.lattice_matrix(n,reversed_E,P,"C"),q.lattice_matrix(n,E,P,"C")*flips)
    RESULTS["invariances"] = "edge-orientation flips and global phase shifts leave ranks/matrices unchanged"
    print("[6] orientation and global-phase invariance confirmed")


if __name__ == "__main__":
    check_table1()
    check_k4_equations()
    check_atlas()
    check_complete_currents()
    check_quench_currents()
    check_invariances()
    json.dump(RESULTS, open(os.path.join(OUTDIR, "results_exact.json"), "w"), indent=1)
