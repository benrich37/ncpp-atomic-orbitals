"""Write a UPF file with the solved orbitals (from write_fixed.py --all and write_b.py, fixed_all_v2 rules).

File with PP_CHI blocks: every PP_CHI block's data is replaced; its attributes (pseudo_energy included) are kept.
File without (number_of_wfc 0, empty <PP_PSWFC>): PP_CHI blocks are inserted, number_of_wfc is set, and
pseudo_energy = the pseudo-atom eigenvalue.
Everything else stays byte-identical, except when an orbital has more than EXT_TOL of its norm beyond the file's
last grid point. Then the mesh is extended at the same spacing to R_WRITE bohr: the original text of every array is
kept and the new points appended (PP_R, PP_RAB; PP_LOCAL = -2 z_valence / r Ry; PP_BETA = 0), PP_RHOATOM is
rewritten from the SCF density, mesh_size and the size attributes are updated, rho_cutoff is left unchanged.
A note is added at the end of PP_INFO. The output is re-read and checked (verify()).
"""
import re
import hashlib
import datetime
import difflib
from pathlib import Path
import numpy as np
from . import __version__
from .upf import UPF

EXT_TOL = 1e-6      # extend the mesh if an orbital loses more than this fraction of its norm beyond the file grid
R_WRITE = 30.0      # bohr, end of an extended mesh (checked: tails beyond it < TAIL_MAX)
TAIL_MAX = 1e-7
NORM_TOL = 1e-6     # |JDFTx norm - 1| of every written orbital
SCRIPT = 'ncpp-atomic-orbitals %s' % __version__


def fmt_for(block):
    """Number format of a block, from its columns attribute (8 columns = mesh, %10.4f; else %20.10E)."""
    ncol = int(block.attrs.get('columns', '4'))
    return ('%10.4f', 8) if ncol == 8 else ('%20.10E', ncol)


def split_data(txt):
    """Data text = lead (up to and incl. first newline) + body + tail (from the last newline)."""
    i = txt.index('\n') + 1
    j = txt.rindex('\n')
    return txt[:i], txt[i:j], txt[j:]


def set_size(open_tag, n):
    m = re.search(r'size="(\s*\d+)"', open_tag)
    w = len(m.group(1))
    return open_tag[:m.start(1)] + ('%*d' % (w, n)) + open_tag[m.end(1):]


def fortran_e(x, nd=10, width=20):
    """Fortran E<width>.<nd> (0.ddddE+ee), the style of pseudo_energy in ONCVPSP-written PP_CHI blocks."""
    if x == 0:
        s = '0.' + '0' * nd + 'E+00'
    else:
        e = int(np.floor(np.log10(abs(x)))) + 1
        m = round(abs(x) / 10 ** e, nd)
        if m >= 1:
            m /= 10
            e += 1
        s = ('-' if x < 0 else '') + ('%.*f' % (nd, m)) + 'E%+03d' % e
    return s.rjust(width)


def chi_block(k, label, l, occ, e_ry, values, size):
    head = ['   <PP_CHI.%d' % k, '       type="real"', '       size="%4d"' % size, '       columns="4"',
            '       index="%d"' % k, '       occupation="%6.3f"' % occ, '       pseudo_energy="%s"' % fortran_e(e_ry),
            '       label="%s"' % label, '       l="%d" >' % l]
    data = [''.join('%20.10E' % v for v in values[i:i + 4]) for i in range(0, len(values), 4)]
    return '\n'.join(head + data) + '\n   </PP_CHI.%d>\n' % k


def write(src, dst, s, orb):
    """Write dst from the UPF file src and the solve result (summary s, orbitals orb). Returns a report dict."""
    if Path(dst).resolve() == Path(src).resolve():
        raise ValueError('refusing to overwrite the source file %s (verify() needs it)' % src)
    u = UPF(src)
    t = u.text
    insert = u.nwfc == 0
    sha = hashlib.sha256(t.encode()).hexdigest()
    today = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')
    h = float(u.r[1] - u.r[0])
    rows = sorted(s['orbitals'], key=lambda r: r['index'])
    if not insert and [r['index'] for r in rows] != list(range(1, u.nwfc + 1)):
        raise ValueError('solve result does not match the PP_CHI blocks of %s' % src)
    ext = max(r['tail_beyond_file_grid'] for r in rows) > EXT_TOL
    nf = u.mesh
    nw = int(round(R_WRITE / h)) + 1 if ext else nf
    if ext and nw <= nf:
        raise ValueError('%s: extension requested but file is already %d points' % (src, nf))
    rs = orb['r']
    if not np.allclose(rs[:nf], u.r, atol=5e-5):
        raise ValueError('solve grid != file grid')
    tails = {}
    for r in rows:
        c = orb['chi%d' % r['index']]
        tails[r['label']] = float(np.sum(c[nw:] ** 2) * h)
        if ext and tails[r['label']] > TAIL_MAX:
            raise ValueError('%s: orbital %s tail beyond %.1f bohr = %.2e' % (src, r['label'], R_WRITE, tails[r['label']]))
    rep = []   # (start, end, new text)

    def put_block(name, new_body, n):
        b = u.blocks[name]
        lead, old_body, tail = split_data(t[b.data_span[0]:b.data_span[1]])
        otag = t[b.open_span[0]:b.open_span[1]]
        if n != nf:
            otag = set_size(otag, n)
        rep.append((b.open_span[0], b.data_span[1], otag + lead + new_body + tail))

    def block_fmt(name):
        b = u.blocks[name]
        fmt, ncol = fmt_for(b)
        body_txt = split_data(t[b.data_span[0]:b.data_span[1]])[1]
        if fmt.endswith('E') and re.search(r'\de[+-]\d', body_txt) and not re.search(r'\dE[+-]\d', body_txt):
            fmt = fmt[:-1] + 'e'     # keep the block's own exponent letter
        return fmt, ncol

    def extend_block(name, extra):
        """Keep the original text of the block and append the values for the new grid points
        (first completing a partial last line, so every line keeps at most `columns` numbers)."""
        b = u.blocks[name]
        fmt, ncol = block_fmt(name)
        old_body = split_data(t[b.data_span[0]:b.data_span[1]])[1]
        last = old_body.split('\n')[-1].split()
        zero_tok = ' 0.' if last and last[-1] == '0.' else None    # ONCVPSP writes trailing zeros as ' 0.'
        f = lambda v: zero_tok if (zero_tok and v == 0) else fmt % v
        vals = list(extra)
        new_body = old_body
        k = (ncol - len(last)) % ncol
        if k and vals:
            new_body += ''.join(f(v) for v in vals[:k])
            vals = vals[k:]
        for i in range(0, len(vals), ncol):
            new_body += '\n' + ''.join(f(v) for v in vals[i:i + ncol])
        check = np.array(new_body.split(), dtype=float)
        assert check.size == nf + len(extra) and np.array_equal(check[:nf], b.data), name
        put_block(name, new_body, nf + len(extra))

    def replace_block(name, values):
        """New data for the whole block (replaced orbitals, new PP_RHOATOM)."""
        fmt, ncol = block_fmt(name)
        put_block(name, '\n'.join(''.join(fmt % v for v in values[i:i + ncol]) for i in range(0, len(values), ncol)),
                  len(values))

    hspan = u.header_span
    htxt = t[hspan[0]:hspan[1]]
    if ext:
        rr = h * np.arange(nw)
        extend_block('PP_R', np.round(rr[nf:], 6))
        extend_block('PP_RAB', np.full(nw - nf, u.rab[0]))
        extend_block('PP_LOCAL', -2 * u.z / rr[nf:])
        for k in range(1, u.nproj + 1):
            extend_block('PP_BETA.%d' % k, np.zeros(nw - nf))
        replace_block('PP_RHOATOM', orb['n'][:nw])
        hm = re.search(r'mesh_size="(\s*\d+)"', htxt)
        a0 = hspan[0] + hm.start(1)
        rep.append((a0, a0 + len(hm.group(1)), '%*d' % (len(hm.group(1)), nw)))
    if insert:
        hw = re.search(r'number_of_wfc="(\s*0)"', htxt)
        a0 = hspan[0] + hw.start(1)
        rep.append((a0, a0 + len(hw.group(1)), '%*d' % (len(hw.group(1)), len(rows))))
        m = re.search(r' <PP_PSWFC>\n( )</PP_PSWFC>\n', t)
        if not (m and t.count('<PP_PSWFC>') == 1):
            raise ValueError('%s: no empty <PP_PSWFC> block in the layout ONCVPSP writes' % src)
        blocks = ''.join(chi_block(r['index'], r['label'], r['l'], r['occ'], 2 * r['eig'], orb['chi%d' % r['index']][:nw], nw)
                         for r in rows)
        rep.append((m.start(1), m.start(1), blocks))
    else:
        for r in rows:
            replace_block('PP_CHI.%d' % r['index'], orb['chi%d' % r['index']][:nw])
    # PP_INFO note
    if insert:
        lines = [' ' + '-' * 70,
                 ' PP_CHI ADDED %s by %s' % (today, SCRIPT),
                 ' This file is %s (sha256 %s),' % (s['file'], sha[:16]),
                 ' which had no pseudo-atomic orbitals (number_of_wfc 0). Added:']
        for r in rows:
            lines.append('   PP_CHI.%d %-3s occupation %6.3f  eigenvalue %.7f Ha (= pseudo_energy)' % (r['index'], r['label'], r['occ'], r['eig']))
        lines += [' Labels, l and occupations: the valence states of the reference configuration in',
                  ' this file\'s own PP_INPUTFILE. pseudo_energy is this file\'s own pseudo-atom eigenvalue.']
    else:
        lines = [' ' + '-' * 70,
                 ' CHI FIX %s by %s' % (today, SCRIPT),
                 ' This file is %s (sha256 %s)' % (s['file'], sha[:16]),
                 ' with all its pseudo-atomic orbitals recomputed. Replaced (norm = sum chi^2 rab before):']
        for r in rows:
            lines.append('   PP_CHI.%d %-3s norm %.3e  new eigenvalue %.7f Ha, pseudo_energy %.7f Ha (diff %+.1e)'
                         % (r['index'], r['label'], r['file_norm'], r['eig'], r['target'], r['de']))
    lines += [' New orbitals: self-consistent non-relativistic, spin-unpolarized PBE pseudo-atom',
              ' (libxc %s gga_x_pbe + gga_c_pbe) with this file\'s PP_LOCAL, PP_BETA, PP_DIJ and the' % s['libxc'],
              ' %s; 8th-order finite differences on this linear mesh, %.0f bohr box.'
              % ('occupations above' if insert else 'PP_CHI occupations', s['rext'])]
    if ext:
        lines += [' Mesh extended from %d to %d points (%.2f to %.2f bohr) at the same spacing, because'
                  % (nf, nw, u.r[-1], (nw - 1) * h),
                  ' the old mesh cut off the orbital tails: beyond the old end PP_LOCAL = -2*z_valence/r Ry',
                  ' and PP_BETA = 0; PP_RHOATOM is the new SCF density; mesh_size and size attributes',
                  ' updated; rho_cutoff left unchanged.']
    lines += [(' number_of_wfc set to %d. ' % len(rows) if insert else ' ') + 'Everything else is unchanged.',
              ' ' + '-' * 70, '']
    note = '\n'.join(lines)
    assert '<' not in note and '&' not in note and '>' not in note
    if t.count('  </PP_INFO>') != 1:
        raise ValueError('%s: no single "  </PP_INFO>" line for the note' % src)
    pi = t.index('  </PP_INFO>')
    rep.append((pi, pi, note))
    rep.sort()
    for x, y in zip(rep, rep[1:]):
        assert x[1] <= y[0], 'overlapping replacements'
    new = t
    for a0, a1, txt in reversed(rep):
        new = new[:a0] + txt + new[a1:]
    with open(dst, 'w', newline='') as f:
        f.write(new)
    info = verify(src, dst, rows, ext, nw, insert)
    info.update(file=str(dst), inserted=insert, extended=ext, mesh_old=nf, mesh_new=nw, labels=[r['label'] for r in rows],
                tails_beyond_written_grid=tails, max_tail_beyond_old_grid=max(r['tail_beyond_file_grid'] for r in rows),
                sha256_source=sha, sha256=hashlib.sha256(new.encode()).hexdigest())
    return info


def verify(src, dst, rows, ext, nw, insert):
    """Re-read the new file: sizes, orbitals and attributes, arrays on the original points, extension values, and
    a line diff in which every changed line must lie in an allowed place."""
    a, b = UPF(src), UPF(dst)
    n = a.mesh
    h = float(a.r[1] - a.r[0])
    assert b.mesh == nw and b.nwfc == len(rows)
    for name, blk in b.blocks.items():
        if name != 'PP_DIJ':
            assert blk.data.size == nw, name
    if insert:
        for r, c in zip(rows, b.chi):
            assert (c['index'], c['label'], c['l'], c['occ']) == (r['index'], r['label'], r['l'], r['occ'])
            assert abs(c['e_ry'] / 2 - r['eig']) < 1e-9 * max(1, abs(r['eig'])), (c['e_ry'], r['eig'])
    else:
        for ca, cb in zip(a.chi, b.chi):
            assert (ca['index'], ca['l'], ca['label'], ca['occ'], ca['e_ry']) == \
                (cb['index'], cb['l'], cb['label'], cb['occ'], cb['e_ry'])
    norms = [b.jdftx_norm(c['chi']) for c in b.chi]
    assert all(abs(x - 1) < NORM_TOL for x in norms), norms
    assert np.array_equal(b.r[:n], a.r) and np.array_equal(b.rab[:n], a.rab)
    assert np.array_equal(b.vloc_ry[:n], a.vloc_ry) and np.array_equal(b.dij_ry, a.dij_ry)
    for (la, ba), (lb, bb) in zip(a.beta, b.beta):
        assert la == lb and np.array_equal(bb[:n], ba) and not bb[n:].any()
    if ext:
        rr = b.r[n:]
        assert np.allclose(rr, h * np.arange(n, nw), atol=1e-9)
        assert np.allclose(b.vloc_ry[n:] * rr / (-2 * a.z), 1, atol=1e-9)
    ha, hb = dict(a.header), dict(b.header)
    hdiff = sorted(k for k in set(ha) | set(hb) if ha.get(k) != hb.get(k))
    assert set(hdiff) <= {'mesh_size', 'number_of_wfc'}, hdiff
    # line diff: allowed = PP_PSWFC content, the PP_INFO note, header mesh_size/number_of_wfc lines, size=
    # attribute lines, appended lines of extended blocks (incl. the completed last line), PP_RHOATOM data
    bt = b.text
    bl = bt.splitlines()
    line_of = lambda pos: bt.count('\n', 0, pos)
    allowed = set()
    s0, s1 = line_of(bt.index('<PP_PSWFC>')), line_of(bt.index('</PP_PSWFC>'))
    allowed |= set(range(s0 + 1, s1))
    n0 = line_of(bt.rindex('PP_CHI ADDED' if insert else 'CHI FIX')) - 1
    if bl[n0 - 1] == bl[n0]:
        n0 -= 1      # an earlier note ends in the same rule line; the line diff may pick either
    allowed |= set(range(n0, line_of(bt.index('  </PP_INFO>'))))
    for i, ln in enumerate(bl):
        if re.match(r'\s+(mesh_size|number_of_wfc)=', ln) or re.search(r'size="\s*%d"' % nw, ln):
            allowed.add(i)
    if ext:
        for name, blk in b.blocks.items():
            if name == 'PP_DIJ' or name.startswith('PP_CHI'):
                continue
            if name == 'PP_RHOATOM':
                allowed |= set(range(line_of(blk.open_span[0]), line_of(blk.close_span[1]) + 1))
                continue
            # first appended value starts inside the line holding original point n-1
            body = bt[blk.data_span[0]:blk.data_span[1]]
            toks = list(re.finditer(r'\S+', body))
            p = blk.data_span[0] + toks[n - 1].start()
            allowed |= set(range(line_of(p), line_of(blk.close_span[0]) + 1))
    sm = difflib.SequenceMatcher(None, a.text.splitlines(), bl, autojunk=False)
    unexpected = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            continue
        if tag == 'delete':
            unexpected += i2 - i1
            continue
        unexpected += sum(1 for j in range(j1, j2) if j not in allowed)
    return dict(norms=norms, unexpected_changes=unexpected, header_changed=hdiff)
