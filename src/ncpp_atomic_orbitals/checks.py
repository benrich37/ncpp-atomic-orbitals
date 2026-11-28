"""Consistency checks (from survey.py and check_rhoatom.py)."""
import numpy as np

NORM_BAD = 1e-2      # |sum chi^2 rab - 1| above this = broken CHI (JDFTx's warning threshold)


def survey(u):
    """Header facts, grid, PP_CHI norms (JDFTx convention) and the PP_RHOATOM integral of one file."""
    dr = np.diff(u.r)
    ep = u.inputfile_ep()
    norms = [u.jdftx_norm(c['chi']) for c in u.chi]
    return dict(element=u.element, z=u.z, mesh=u.mesh, dr=float(dr[0]), rmax=float(u.r[-1]), linear=u.linear_mesh(),
                rab_const=bool(np.allclose(u.rab, u.rab[0], rtol=1e-10)), rab=float(u.rab[0]), lmax=u.lmax,
                nproj=u.nproj, nlcc=u.core_correction, func=u.functional,
                vr_end=float(u.vloc_ry[-1] * u.r[-1] / (-2 * u.z)),        # 1 if V_loc has reached -2Z/r (Ry)
                int_rhoatom=float(np.sum(u.rho_atom * u.rab)), sum_occ=sum(c['occ'] for c in u.chi),
                bad_chi=[c['label'] for c, n in zip(u.chi, norms) if abs(n - 1) > NORM_BAD],
                input_ep_Ha={l: e for l, e in sorted(ep.items())},
                chi=[dict(label=c['label'], l=c['l'], occ=c['occ'], e_Ha=c['e_ry'] / 2, norm=n)
                     for c, n in zip(u.chi, norms)])


def rhoatom_check(u, s, orb):
    """Integrated |difference| (electrons) between the file's PP_RHOATOM (ONCVPSP's valence density) and
    (a) the new SCF density, (b) sum f chi^2 of the file's own orbitals (solver-independent),
    (c) as (b) with the norm-failing orbitals swapped for the new ones. (b), (c) only if the file has PP_CHI."""
    nf = u.mesh
    w = u.rab
    ra = u.rho_atom
    d = lambda x: float(np.sum(np.abs(x - ra) * w))
    out = dict(new=d(orb['n'][:nf]))
    if u.chi:
        mixed = np.zeros(nf); filed = np.zeros(nf)
        for r in s['orbitals']:
            cf = u.chi[r['index'] - 1]['chi']
            filed += r['occ'] * cf ** 2
            mixed += r['occ'] * (orb['chi%d' % r['index']][:nf] ** 2 if r['chi_bad'] else cf ** 2)
        out.update(file_orbitals=d(filed), file_orbitals_bad_replaced=d(mixed))
    return out
