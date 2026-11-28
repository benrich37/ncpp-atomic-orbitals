"""UPF reader and input checks (no libxc needed)."""
from pathlib import Path
import numpy as np
import pytest
from ncpp_atomic_orbitals.upf import UPF, check_supported
from ncpp_atomic_orbitals.checks import survey

DATA = Path(__file__).parent / 'data'
LI, O = DATA / 'Li_ONCV_PBE-1.2.upf', DATA / 'O_ONCV_PBE-1.2.upf'


def test_read_li():
    u = UPF(LI)
    assert (u.element, u.z, u.mesh, u.lmax, u.nproj, u.nwfc) == ('Li', 3.0, 602, 1, 4, 0)
    assert u.linear_mesh() and u.r[1] == 0.01 and u.r[-1] == 6.01 and np.all(u.rab == 0.01)
    assert [l for l, _ in u.beta] == [0, 0, 1, 1]
    assert u.dij_ry.shape == (4, 4) and np.allclose(u.dij_ry, np.diag(np.diag(u.dij_ry)))
    assert u.chi == []
    assert u.inputfile_valence() == [(1, 0, 2.0), (2, 0, 1.0)]
    assert u.inputfile_ep() == {0: -1.90562, 1: 0.11292}
    check_supported(u)


def test_read_o_and_survey():
    u = UPF(O)
    assert u.inputfile_valence() == [(2, 0, 2.0), (2, 1, 4.0)]
    r = survey(u)
    assert r['linear'] and r['rab_const'] and r['bad_chi'] == [] and r['chi'] == []
    assert abs(r['vr_end'] - 1) < 1e-5                     # V_loc has reached -2Z/r at the last point
    assert abs(r['int_rhoatom'] - u.z) < 1e-3              # ONCVPSP's valence density holds z (tail cut at 6 bohr)


def test_block_spans_reproduce_text():
    u = UPF(LI)
    for name, b in u.blocks.items():
        assert u.text[b.open_span[0]:b.open_span[0] + len(name) + 1] == '<' + name
        assert u.text[b.close_span[0]:b.close_span[1]] == '</%s>' % name
        assert np.array_equal(np.array(u.text[b.data_span[0]:b.data_span[1]].split(), dtype=float), b.data)


def test_short_block_is_refused(tmp_path):
    t = LI.read_text()
    i = t.index('<PP_LOCAL')
    j = t.index('\n', t.index('>', i)) + 1           # drop the first data line of PP_LOCAL
    bad = tmp_path / 'short.upf'
    bad.write_text(t[:j] + t[t.index('\n', j) + 1:])
    with pytest.raises(ValueError, match='PP_LOCAL has 598 values'):
        UPF(bad)


@pytest.mark.parametrize('old,new,msg', [('has_so="F"', 'has_so="T"', 'fully relativistic'),
                                         ('core_correction="F"', 'core_correction="T"', 'core correction'),
                                         ('functional="PBE"', 'functional="LDA"', 'only PBE'),
                                         ('pseudo_type="NC"', 'pseudo_type="US"', 'not norm-conserving')])
def test_unsupported_files_are_refused(tmp_path, old, new, msg):
    t = LI.read_text()
    assert t.count(old) == 1
    p = tmp_path / 'x.upf'
    p.write_text(t.replace(old, new))
    with pytest.raises(ValueError, match=msg):
        check_supported(UPF(p))
