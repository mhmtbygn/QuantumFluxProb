"""Unit and regression tests (pytest). Run from the package root: python -m pytest -q tests"""
import json, os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PAPER = os.path.join(ROOT, 'paper'); sys.path.insert(0, PAPER)
J = lambda f: json.load(open(os.path.join(PAPER, f)))
def test_lmax_upper_is_upper():
    import e2e_certified as ec
    rng = np.random.default_rng(0)
    for _ in range(5):
        A = rng.normal(size=(30, 30)); G = A @ A.T
        assert ec.lmax_upper(G) >= np.linalg.eigvalsh(G)[-1]
        assert ec.lmin_lower(G + np.eye(30)) <= np.linalg.eigvalsh(G + np.eye(30))[0]
def test_splus_dual_certificate_is_upper():
    import e2e_certified as ec
    rng = np.random.default_rng(1)
    for _ in range(5):
        Z = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12)); Y = (Z + Z.conj().T) / 2; w = np.linalg.eigvalsh(Y)
        sp_, est, kf, kfe = ec.splus_cert(Y, 5)
        assert sp_ >= w[w > 0].sum() - 1e-12 and kf >= np.sort(w)[::-1][:5].sum() - 1e-12
def test_supports_six_site():
    import invisibility_structure as st
    H = st.mat(6, st.SIX); assert st.inv_pairs(H) == [(0, 3)]
    S = st.supports(H); assert S[0] == {0, 1, 2} and S[3] == {3, 4, 5}
def test_reck_reproduces_unitary():
    import hardware_protocol as hp
    from scipy.linalg import expm
    U = expm(-1j * 0.9 * hp.H6); d, ops = hp.reck(U); M = np.diag(d)
    for r, g in reversed(ops):
        T = np.eye(6, dtype=complex); T[np.ix_([r - 1, r], [r - 1, r])] = g.conj().T; M = T @ M
    assert np.allclose(M, U)
def test_regression_key_numbers():
    e = J('e2e_certified.json'); f3 = [d for d in e['cases'][0]['designs'] if d['design'] == 'SparseFFPC' and d['L'] == 3][0]
    assert 0.5843 <= f3['sigma_min_exact_design_certified_lower'] < 0.5845
    assert f3['budgets'][1]['per_edge_rms_any_state'] <= 0.0754
    s = J('invisibility_structure.json'); assert s['quadratic_family'][-1]['invisible_pairs'] == 81
    assert all(r['exact'] for r in s['minimum_control'].values())
    o = J('onset_spectral.json'); assert o['onset_summary']['all_within_bounds']
    v = J('verify_independent.json'); assert v['n_failed'] == 0
