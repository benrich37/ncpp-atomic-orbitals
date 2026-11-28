"""End-to-end physics checks of the pseudo-atom solve (need pylibxc).

The references are independent of this solver: ONCVPSP's own all-electron eigenvalues (the ep column of the
embedded input), its total pseudo-atom energy (total_psenergy) and its valence density (PP_RHOATOM).
"""
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip('pylibxc')
from ncpp_atomic_orbitals.solve import solve                # noqa: E402
from ncpp_atomic_orbitals.upf import UPF                    # noqa: E402
from ncpp_atomic_orbitals.checks import rhoatom_check       # noqa: E402
from ncpp_atomic_orbitals import cli                        # noqa: E402

DATA = Path(__file__).parent / 'data'
FILES = {'Li': DATA / 'Li_ONCV_PBE-1.2.upf', 'O': DATA / 'O_ONCV_PBE-1.2.upf'}
# eigenvalues (Ha) from the original research scripts (run on another machine) for the same two files
REGRESSION = {'Li': {'1S': -1.9056225269695126, '2S': -0.10562448844934824},
              'O': {'2S': -0.8805450533585686, '2P': -0.3318779361834514}}


@pytest.fixture(scope='module', params=sorted(FILES))
def solved(request):
    u = UPF(FILES[request.param])
    s, orb = solve(u)
    return request.param, u, s, orb


def test_scf_and_ghosts(solved):
    el, u, s, orb = solved
    assert s['z_pass'] and abs(s['int_n'] - u.z) < 1e-10
    assert s['residual'] < 1e-10
    assert s['ghost_pass'], s['ghosts']


def test_eigenvalues_match_all_electron_reference(solved):
    # the lowest state of each l is the projector reference state; ep = its all-electron eigenvalue (5 decimals)
    el, u, s, orb = solved
    ep = u.inputfile_ep()
    rows = s['orbitals']
    for l in {r['l'] for r in rows}:
        e = min(r['eig'] for r in rows if r['l'] == l)
        assert abs(e - ep[l]) < 1e-4, (l, e, ep[l])


def test_total_energy_matches_oncvpsp(solved):
    el, u, s, orb = solved
    assert abs(s['etot'] - s['total_psenergy']) < 1e-4      # upstream SG15 headers hold Ha


def test_density_matches_pp_rhoatom(solved):
    el, u, s, orb = solved
    d = rhoatom_check(u, s, orb)
    assert d['new'] < 1e-4, d                                # electrons, integrated |n - PP_RHOATOM| on the file grid


def test_orbitals_orthonormal_with_expected_nodes(solved):
    el, u, s, orb = solved
    h = float(orb['r'][1])
    rows = s['orbitals']
    for a in rows:
        for b in rows:
            if a['l'] == b['l']:
                ov = np.sum(orb['chi%d' % a['index']] * orb['chi%d' % b['index']]) * h
                assert abs(ov - (a['index'] == b['index'])) < 1e-10
        c = orb['chi%d' % a['index']]
        big = c[np.abs(c) > 1e-6 * np.abs(c).max()]
        nodes = int(np.sum(np.diff(np.sign(big)) != 0))
        rank = sorted(x['eig'] for x in rows if x['l'] == a['l']).index(a['eig'])
        assert nodes == rank and big[0] > 0, (a['label'], nodes)


def test_regression_against_original_scripts(solved):
    el, u, s, orb = solved
    assert {r['label']: r['eig'] for r in s['orbitals']} == pytest.approx(REGRESSION[el], abs=1e-9)


def test_cli_solve_write_resolve(tmp_path, capsys):
    """solve -> write (orbitals inserted, mesh extended) -> solve the written file: it reproduces its orbitals."""
    src = FILES['Li']
    d1, d2 = tmp_path / 's1', tmp_path / 's2'
    out, out2 = tmp_path / 'Li_ONCV_PBE-1.2.upf', tmp_path / 'again.upf'
    assert cli.main(['solve', str(src), '-o', str(d1)]) == 0
    assert cli.main(['write', str(src), str(d1), str(out)]) == 0
    assert cli.main(['solve', str(out), '-o', str(d2)]) == 0
    s1, _ = cli._load(src, d1)
    s2, orb2 = cli._load(out, d2)
    u = UPF(out)
    assert u.nwfc == 2 and u.mesh == 3001
    for a, b in zip(s1['orbitals'], s2['orbitals']):
        assert abs(a['eig'] - b['eig']) < 1e-8
        assert not b['chi_bad'] and b['eig_pass'] and b['cos'] > 1 - 1e-10
    # written file is self-consistent: sum f chi^2 of its own orbitals = its PP_RHOATOM (solver-independent)
    assert rhoatom_check(u, s2, orb2)['file_orbitals'] < 1e-8
    # second write on a file that already has orbitals: replaced, not extended again
    assert cli.main(['write', str(out), str(d2), str(out2)]) == 0
    assert UPF(out2).mesh == 3001
    assert cli.main(['check-rhoatom', str(out), '-d', str(d2)]) == 0
    assert cli.main(['survey', str(src), str(out)]) == 0
    txt = capsys.readouterr().out
    assert 'changed lines outside allowed: 0' in txt and 'Li_ONCV_PBE-1.2.upf\t0\t' in txt
