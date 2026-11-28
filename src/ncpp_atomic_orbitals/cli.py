"""Command line: survey, solve, write, check-rhoatom. Run with --help."""
import argparse
import json
import os
import sys
import numpy as np
from .upf import UPF
from .checks import survey, rhoatom_check
from .write import write


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def _load(path, solved):
    stem = os.path.join(solved, _stem(path))
    with open(stem + '.json') as f:
        s = json.load(f)
    return s, dict(np.load(stem + '_orbitals.npz'))


def cmd_survey(a):
    print('file\telement\tz\tmesh\tdr\trmax\tlinear\tlmax\tnproj\tnlcc\tfunc\tVr_end/(-2Z)\tint_rhoatom\tsum_occ'
          '\tbad_chi\tinput_ep_Ha\tchi(label,l,occ,e_Ha,norm)')
    for p in a.files:
        r = survey(UPF(p))
        print('\t'.join([os.path.basename(p), r['element'], '%g' % r['z'], str(r['mesh']), '%.6g' % r['dr'],
                         '%.6g' % r['rmax'], str(r['linear']), str(r['lmax']), str(r['nproj']), r['nlcc'], r['func'],
                         '%.6f' % r['vr_end'], '%.6f' % r['int_rhoatom'], '%.2f' % r['sum_occ'],
                         ','.join(r['bad_chi']) or '-',
                         ' '.join('l%d:%.5f' % le for le in r['input_ep_Ha'].items()) or '-',
                         ' '.join('%s(l%d,f%.2f,e%.6f,n%.3e)' % (c['label'], c['l'], c['occ'], c['e_Ha'], c['norm'])
                                  for c in r['chi']) or '-']))


def cmd_solve(a):
    from .solve import solve           # needs pylibxc
    os.makedirs(a.out, exist_ok=True)
    errors = 0
    for p in a.files:
        try:
            s, orb = solve(p)
        except Exception as ex:
            print('ERROR %s: %r' % (p, ex), file=sys.stderr)
            errors += 1
            continue
        stem = os.path.join(a.out, _stem(p))
        np.savez(stem + '_orbitals.npz', **orb)
        with open(stem + '.json', 'w') as f:
            json.dump(s, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        print('%s  it %d  int_n-z %+.1e  ghosts %s  n_bad %d  %s  (%.0f s)' % (
            s['file'], s['iterations'], s['int_n'] - s['z'], 'none' if s['ghost_pass'] else s['ghosts'], s['n_bad'],
            ' '.join('%s %.7f' % (r['label'], r['eig']) for r in s['orbitals']), s['seconds']))
    return 1 if errors else 0


def cmd_write(a):
    s, orb = _load(a.file, a.solved)
    info = write(a.file, a.out, s, orb)
    print('%s  ext=%s mesh %d -> %d  %s  norms %s  changed lines outside allowed: %d' % (
        s['file'], info['extended'], info['mesh_old'], info['mesh_new'], ','.join(info['labels']),
        ' '.join('%.9f' % x for x in info['norms']), info['unexpected_changes']))
    return 1 if info['unexpected_changes'] else 0


def cmd_check_rhoatom(a):
    print('file\tn_bad_chi\tint|n_new-rhoatom|\tint|sum_f_chi_file^2-rhoatom|\tint|file_chi_with_bad_ones_replaced-rhoatom|')
    for p in a.files:
        s, orb = _load(p, a.solved)
        d = rhoatom_check(UPF(p), s, orb)
        print('%s\t%d\t%.3e\t%s\t%s' % (os.path.basename(p), s['n_bad'], d['new'],
                                        *('%.3e' % d[k] if k in d else '-'
                                          for k in ('file_orbitals', 'file_orbitals_bad_replaced'))))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='ncpp-atomic-orbitals',
                                 description='Pseudo-atomic orbitals (PP_CHI) for norm-conserving UPF files.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('survey', help='header facts, grid and PP_CHI norms (TSV on stdout)')
    p.add_argument('files', nargs='+')
    p.set_defaults(func=cmd_survey)
    p = sub.add_parser('solve', help='self-consistent pseudo-atom -> <out>/<name>.json, <name>_orbitals.npz')
    p.add_argument('files', nargs='+')
    p.add_argument('-o', '--out', default='.', help='output directory (default: .)')
    p.set_defaults(func=cmd_solve)
    p = sub.add_parser('write', help='write a UPF file with the solved orbitals')
    p.add_argument('file', help='the UPF file that was solved')
    p.add_argument('solved', help='directory with the solve output')
    p.add_argument('out', help='new UPF file')
    p.set_defaults(func=cmd_write)
    p = sub.add_parser('check-rhoatom', help='compare PP_RHOATOM with the new density and the file orbitals (TSV)')
    p.add_argument('files', nargs='+')
    p.add_argument('-d', '--solved', default='.', help='directory with the solve output (default: .)')
    p.set_defaults(func=cmd_check_rhoatom)
    a = ap.parse_args(argv)
    return a.func(a) or 0


if __name__ == '__main__':
    sys.exit(main())
