"""Writer round trips with synthetic orbitals (no libxc needed)."""
from pathlib import Path
import numpy as np
import pytest
from ncpp_atomic_orbitals.upf import UPF
from ncpp_atomic_orbitals.write import write, verify, fortran_e

DATA = Path(__file__).parent / 'data'
LI = DATA / 'Li_ONCV_PBE-1.2.upf'
H, M = 0.01, 4000


def synthetic(u, a1=2.0, a2=1.0):
    """Normalized 'orbitals' r e^(-a1 r) and r^2 e^(-a2 r) on the solve grid, in the solve() output format."""
    r = H * np.arange(M + 1)
    orb = dict(r=r)
    rows = []
    for i, (lbl, f, occ, e) in enumerate([('1S', r * np.exp(-a1 * r), 2.0, -1.9), ('2S', r ** 2 * np.exp(-a2 * r), 1.0, -0.1)], 1):
        f = f / np.sqrt(np.sum(f ** 2) * H)
        orb['chi%d' % i] = f
        row = dict(index=i, label=lbl, l=0, occ=occ, eig=e, tail_beyond_file_grid=1 - float(np.sum(f[:u.mesh] ** 2 * u.rab)))
        if u.chi:
            c = u.chi[i - 1]
            row.update(file_norm=u.jdftx_norm(c['chi']), target=c['e_ry'] / 2, de=e - c['e_ry'] / 2, chi_bad=False)
        rows.append(row)
    orb['n'] = sum(r_['occ'] * orb['chi%d' % r_['index']] ** 2 for r_ in rows)
    return dict(file=Path(u.path).name, libxc='test', rext=40.0, orbitals=rows), orb


def test_fortran_e_matches_oncvpsp():
    # pseudo_energy strings as ONCVPSP writes them (JDFTx's SG15 Li 1.0 file)
    assert fortran_e(-3.811246034) == '   -0.3811246034E+01'
    assert fortran_e(-0.2112488822) == '   -0.2112488822E+00'
    assert fortran_e(0.0) == '    0.0000000000E+00'


def test_insert_then_replace(tmp_path):
    src = UPF(LI)
    s, orb = synthetic(src)
    dst = tmp_path / 'with_chi.upf'
    info = write(LI, dst, s, orb)
    assert info['inserted'] and info['extended'] and (info['mesh_old'], info['mesh_new']) == (602, 3001)
    assert info['unexpected_changes'] == 0
    b = UPF(dst)
    assert b.nwfc == 2 and b.mesh == 3001 and abs(b.r[-1] - 30.0) < 1e-12
    for r, c in zip(s['orbitals'], b.chi):
        assert (c['label'], c['l'], c['occ']) == (r['label'], r['l'], r['occ'])
        assert c['e_ry'] == pytest.approx(2 * r['eig'], rel=1e-10)
        assert np.allclose(c['chi'], orb['chi%d' % r['index']][:3001], rtol=1e-10, atol=1e-300)
    assert np.allclose(b.rho_atom, orb['n'][:3001], rtol=1e-10, atol=1e-300)
    # original text kept: everything before the note, and every array's original points
    t0, t1 = src.text, b.text
    i = t0.index('  </PP_INFO>')
    assert t1.startswith(t0[:i])
    for name in ['PP_R', 'PP_RAB', 'PP_LOCAL', 'PP_BETA.1', 'PP_BETA.4']:
        old = t0[src.blocks[name].data_span[0]:src.blocks[name].data_span[1]].rstrip()
        assert t1[b.blocks[name].data_span[0]:b.blocks[name].data_span[1]].startswith(old), name
    dij0, dij1 = src.blocks['PP_DIJ'].data_span, b.blocks['PP_DIJ'].data_span
    assert t0[dij0[0]:dij0[1]] == t1[dij1[0]:dij1[1]]
    assert np.allclose(b.vloc_ry[602:] * b.r[602:], -2 * src.z, rtol=1e-9)
    loc = t1[b.blocks['PP_LOCAL'].data_span[0]:b.blocks['PP_LOCAL'].data_span[1]]
    assert 'E+' not in loc and 'E-' not in loc        # appended values keep the block's own 'e' exponent letter

    # second pass on the written file: PP_CHI blocks replaced, attributes kept, no further extension
    s2, orb2 = synthetic(b, a1=2.1, a2=1.1)
    dst2 = tmp_path / 'replaced.upf'
    info2 = write(dst, dst2, s2, orb2)
    assert not info2['inserted'] and not info2['extended'] and info2['unexpected_changes'] == 0
    c = UPF(dst2)
    assert [(x['label'], x['e_ry']) for x in c.chi] == [(x['label'], x['e_ry']) for x in b.chi]
    assert np.allclose(c.chi[0]['chi'], orb2['chi1'][:3001], rtol=1e-10, atol=1e-300)
    assert not np.allclose(c.chi[0]['chi'], b.chi[0]['chi'])
    assert np.array_equal(c.rho_atom, b.rho_atom)     # not extended: PP_RHOATOM untouched


def test_verify_catches_stray_changes(tmp_path):
    src = UPF(LI)
    s, orb = synthetic(src)
    dst = tmp_path / 'with_chi.upf'
    info = write(LI, dst, s, orb)
    t = dst.read_text()
    assert t.count('Documentation with the package') == 1
    dst.write_text(t.replace('Documentation with the package', 'Documentation with this package'))
    out = verify(LI, dst, sorted(s['orbitals'], key=lambda r: r['index']), True, info['mesh_new'], True)
    assert out['unexpected_changes'] == 1


def test_solve_result_must_match_pp_chi(tmp_path):
    src = UPF(LI)
    s, orb = synthetic(src)
    dst = tmp_path / 'with_chi.upf'
    write(LI, dst, s, orb)
    s2, orb2 = synthetic(UPF(dst))
    s2['orbitals'] = s2['orbitals'][:1]
    with pytest.raises(ValueError, match='does not match'):
        write(dst, tmp_path / 'x.upf', s2, orb2)
    with pytest.raises(ValueError, match='overwrite the source'):
        write(dst, dst, s2, orb2)
