"""Solve the pseudo-atom of one UPF file and compare the result with the file.

States (labels, l, occupations): the file's PP_CHI blocks; for a file without orbitals (number_of_wfc 0), the
valence states of the reference configuration in its PP_INPUTFILE.
Returns a summary dict (JSON-able) and the orbitals {'r', 'n', 'chi<index>'} on the solve grid k = 0..M.
"""
import os
import time
import numpy as np
import pylibxc
from .upf import UPF
from .atom import PseudoAtom
from .checks import NORM_BAD

REXT = 40.0          # bohr; solve box (files already longer keep their own length)
TOL_E = 1e-4         # Ha, eigenvalue vs pseudo_energy
TOL_OV = 0.9999      # |<chi_new|chi_file>| for files whose CHI is good
LBL = 'spdf'


def sign_rule(chi, r=None):
    """Sign of chi at its innermost lobe (ONCVPSP convention, checked on the good files: chi > 0 near r = 0)."""
    a = np.abs(chi)
    if a.max() == 0:
        return 0
    i = int(np.argmax(a > 1e-3 * a.max()))
    return int(np.sign(chi[i]))


def inputfile_states(u):
    """PP_CHI-like states from PP_INPUTFILE's valence; rank = n - lowest n of that l."""
    val = u.inputfile_valence()
    nmin = {}
    for n, l, f in val:
        nmin[l] = min(nmin.get(l, 99), n)
    return [dict(index=k + 1, l=l, label='%d%s' % (n, LBL[l].upper()), occ=f, e_ry=None, rank=n - nmin[l])
            for k, (n, l, f) in enumerate(val)]


def solve(path, rext=REXT, log=None):
    t0 = time.time()
    u = path if isinstance(path, UPF) else UPF(path)
    if u.chi:
        states = None
    else:
        states = inputfile_states(u)
        # dense lowest eigenvalues of the start potential give the shift position (rank-th state of each l)
        a0 = PseudoAtom(u, rext=rext, states=[dict(s, e_ry=-40.0) for s in states])
        n0 = a0.initial_density()
        veff0 = a0.vloc + a0.hartree(n0) + a0.xc(n0)[0]
        w = {l: a0.lowest_dense(l, veff0, 4) for l in {s['l'] for s in states}}
        for s in states:
            s['e_ry'] = 2 * float(w[s['l']][s.pop('rank')])
    a = PseudoAtom(u, rext=rext, states=states).scf(log=log)
    ghosts = a.ghost_check(nlow=4)
    nf = u.mesh
    h = a.h
    rows, orb = [], dict(r=np.concatenate([[0.], a.r]), n=np.concatenate([[0.], a.n]))
    for s in a.states:
        i = s['index']
        unew = np.concatenate([[0.], a.orb[i]])           # on k = 0..M
        sg = sign_rule(unew)                                 # chi > 0 near r = 0
        unew = unew * (sg if sg else 1)
        orb['chi%d' % i] = unew
        un_f = unew[:nf]
        new_norm_file = float(np.sum(un_f ** 2 * u.rab))
        row = dict(index=i, label=s['label'], l=s['l'], occ=s['occ'], eig=a.eig[i], shift_ref=s['target'],
                   new_norm_on_file_grid=new_norm_file, tail_beyond_file_grid=1.0 - new_norm_file)
        if u.chi:
            cf = u.chi[i - 1]['chi']
            file_norm = u.jdftx_norm(cf)
            ov = float(np.sum(un_f * cf * u.rab))
            cos = abs(ov) / np.sqrt(file_norm * new_norm_file) if file_norm > 0 else 0.0
            # Rayleigh quotient of the file orbital in this SCF Hamiltonian (only meaningful for good files)
            rq = None
            if abs(file_norm - 1) < 0.5:
                H = a.hamiltonian(s['l'], a.veff)
                x = np.zeros(a.M); x[:nf - 1] = cf[1:]
                rq = float(x @ (H @ x) / (x @ x))
            bad = abs(file_norm - 1) > NORM_BAD
            de = a.eig[i] - s['target']
            row.update(target=s['target'], de=de, eig_pass=abs(de) <= TOL_E, file_norm=file_norm, chi_bad=bad,
                       overlap=ov, cos=cos, file_sign=sign_rule(cf), rayleigh_file_chi=rq,
                       ov_pass=(None if bad else cos >= TOL_OV))
        rows.append(row)
    # ghost check (dense lowest eigenvalues per l). Every eigenvalue below the highest valence eigenvalue
    # (+1e-4 Ha) must be either one of that l's states (same value as the SCF eigenvalue to 1e-7 Ha)
    # or the unoccupied reference state of that l's projectors (the ep of the embedded ONCVPSP input, to 1e-3 Ha;
    # e.g. La 4f). Anything else is a ghost.
    ep = u.inputfile_ep()
    e_cut = max(a.eig.values()) + 1e-4
    ghost_list, unocc = [], []
    for l, w in ghosts.items():
        mine = sorted(a.eig[s['index']] for s in a.states if s['l'] == l)
        below = [float(x) for x in w if x < e_cut]
        matched = 0
        for x in below:
            if any(abs(x - e) < 1e-7 for e in mine):
                matched += 1
            elif l in ep and abs(x - ep[l]) < 1e-3:
                unocc.append(dict(l=l, eig=x, input_ep=ep[l]))
            else:
                ghost_list.append(dict(l=l, eig=x))
        if matched != len(mine):
            ghost_list.append(dict(l=l, note='only %d of %d states found below cut' % (matched, len(mine))))
    zint = float(np.sum(a.n) * h)
    summary = dict(element=u.element, file=os.path.basename(u.path), z=u.z, mesh=nf, rmax_file=float(u.r[-1]),
                   M=a.M, rext=float(a.r[-1]), iterations=a.iterations, residual=a.res, etot=a.etot,
                   # header value as written: Ha in the upstream SG15 files, Ry in JDFTx's copies
                   total_psenergy=float(u.header['total_psenergy']),
                   int_n=zint, z_pass=abs(zint - u.z) < 1e-6,
                   ghosts=ghost_list, ghost_pass=not ghost_list, unoccupied_reference_states=unocc,
                   inputfile_ep={str(k): v for k, v in ep.items()},
                   lowest={str(l): list(map(float, w)) for l, w in ghosts.items()},
                   n_bad=sum(bool(r.get('chi_bad')) for r in rows), libxc=pylibxc.util.xc_version_string(),
                   seconds=time.time() - t0, orbitals=rows)
    return summary, orb
