"""Minimal UPF v2 reader for norm-conserving files on a linear mesh (as ONCVPSP writes them).

Reads the blocks the orbital solve needs and remembers each block's character span, so a writer can
replace only the data of selected blocks and keep the rest of the file byte-identical.

Conventions (checked against the SG15 files and JDFTx's SpeciesInfo_readUPF.cpp):
  PP_R, PP_RAB      bohr (linear mesh: r_i = i*dr, rab = dr)
  PP_LOCAL          Ry;  JDFTx: Vloc[Eh] = 0.5*PP_LOCAL
  PP_BETA.i         r*beta(r);  JDFTx divides by r
  PP_DIJ            Ry;  JDFTx: Mnl = 0.5*D
  PP_CHI.i          r*R(r); JDFTx norm check: sum_i chi_i^2 * rab_i
  PP_RHOATOM        4 pi r^2 rho(r)  (JDFTx ignores it)
  pseudo_energy     Ry
JDFTx reads every array with the header's mesh_size (it ignores each block's size attribute).
"""
import re
import numpy as np

ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def _attrs(s):
    return {k: v for k, v in ATTR_RE.findall(s)}


class Block:
    """One numeric UPF block: name, attributes, data, and spans in the file text."""

    def __init__(self, name, attrs, data, open_span, data_span, close_span):
        self.name = name
        self.attrs = attrs
        self.data = data
        self.open_span = open_span    # (start, end) of the opening tag text "<PP_X ... >"
        self.data_span = data_span    # (start, end) of the text between the opening and closing tags
        self.close_span = close_span  # (start, end) of "</PP_X>"


def _find_block(text, name, start=0):
    m = re.compile(r'<' + re.escape(name) + r'(\s[^>]*)?>', re.S).search(text, start)
    if not m:
        return None
    c = text.find('</' + name + '>', m.end())
    if c < 0:
        raise ValueError('unterminated ' + name)
    data_txt = text[m.end():c]
    data = np.array(data_txt.split(), dtype=float)
    return Block(name, _attrs(m.group(1) or ''), data, (m.start(), m.end()), (m.end(), c),
                 (c, c + len(name) + 3))


class UPF:
    def __init__(self, path):
        self.path = str(path)
        with open(path, 'r', newline='') as f:
            self.text = f.read()
        t = self.text
        h = re.search(r'<PP_HEADER(.*?)/>', t, re.S)
        if not h:
            raise ValueError('%s: no <PP_HEADER .../> (UPF v2 needed)' % self.path)
        self.header_span = h.span()
        self.header = _attrs(h.group(1))
        self.element = self.header['element'].strip()
        self.z = float(self.header['z_valence'])
        self.mesh = int(self.header['mesh_size'])
        self.lmax = int(self.header['l_max'])
        self.nproj = int(self.header['number_of_proj'])
        self.nwfc = int(self.header['number_of_wfc'])
        self.core_correction = self.header['core_correction'].strip()
        self.functional = self.header['functional'].strip()
        self.blocks = {}
        for name in ['PP_R', 'PP_RAB', 'PP_LOCAL', 'PP_DIJ', 'PP_RHOATOM']:
            self.blocks[name] = _find_block(t, name)
        for i in range(1, self.nproj + 1):
            self.blocks['PP_BETA.%d' % i] = _find_block(t, 'PP_BETA.%d' % i)
        for i in range(1, self.nwfc + 1):
            self.blocks['PP_CHI.%d' % i] = _find_block(t, 'PP_CHI.%d' % i)
        for name, b in self.blocks.items():
            if b is None:
                raise ValueError('%s: block %s missing' % (self.path, name))
            if name != 'PP_DIJ' and b.data.size != self.mesh:
                raise ValueError('%s: block %s has %d values, mesh_size %d' % (self.path, name, b.data.size, self.mesh))
        self.r = self.blocks['PP_R'].data[:self.mesh]
        self.rab = self.blocks['PP_RAB'].data[:self.mesh]
        self.vloc_ry = self.blocks['PP_LOCAL'].data[:self.mesh]
        self.rho_atom = self.blocks['PP_RHOATOM'].data[:self.mesh]
        D = self.blocks['PP_DIJ'].data
        self.dij_ry = D.reshape(self.nproj, self.nproj) if self.nproj else np.zeros((0, 0))
        self.beta = []   # list of (l, r*beta array)
        for i in range(1, self.nproj + 1):
            b = self.blocks['PP_BETA.%d' % i]
            self.beta.append((int(b.attrs['angular_momentum']), b.data[:self.mesh]))
        self.chi = []    # list of dicts
        for i in range(1, self.nwfc + 1):
            b = self.blocks['PP_CHI.%d' % i]
            self.chi.append(dict(index=i, l=int(b.attrs['l']), label=b.attrs['label'].strip(),
                                 occ=float(b.attrs['occupation']),
                                 e_ry=float(b.attrs['pseudo_energy']), chi=b.data[:self.mesh]))
        m = re.search(r'<PP_INPUTFILE>(.*?)</PP_INPUTFILE>', t, re.S)
        self.inputfile = m.group(1) if m else ''

    def jdftx_norm(self, chi):
        """Norm exactly as JDFTx's setPsi computes it: sum_i chi_i^2 * rab_i."""
        return float(np.sum(chi * chi * self.rab))

    def linear_mesh(self):
        """True if r_i = i*dr (the solver needs this)."""
        dr = np.diff(self.r)
        return bool(np.allclose(dr, dr[0], rtol=0, atol=2e-4) and abs(self.r[0]) < 1e-12)

    def inputfile_ep(self):
        """Parse the 'l, rc, ep, ncon, nbas, qcut' table of the embedded ONCVPSP input (energies in Ha)."""
        lines = self.inputfile.splitlines()
        out = {}
        for i, ln in enumerate(lines):
            if ln.strip().startswith('#   l,   rc,     ep'):
                j = i + 1
                while j < len(lines) and not lines[j].strip().startswith('#'):
                    p = lines[j].split()
                    out[int(p[0])] = float(p[2])
                    j += 1
                break
        return out

    def inputfile_valence(self):
        """Valence (n, l, f) of the reference configuration: last nv rows of the 'n l f' table of PP_INPUTFILE."""
        L = self.inputfile.splitlines()
        i = next(k for k, ln in enumerate(L) if ln.strip().startswith('# atsym'))
        p = L[i + 1].split()
        nc, nv = int(p[2]), int(p[3])
        j = next(k for k, ln in enumerate(L) if ln.strip().startswith('#   n    l    f'))
        rows = [tuple(L[j + 1 + k].split()[:3]) for k in range(nc + nv)]
        return [(int(n), int(l), float(f)) for n, l, f in rows[nc:]]


def check_supported(upf):
    """Refuse files this solver would get wrong: it is NC, scalar/non-relativistic, PBE, no NLCC, linear mesh."""
    h = upf.header
    bad = []
    if h.get('pseudo_type', 'NC').strip() != 'NC' or h.get('is_ultrasoft', 'F').strip() == 'T' \
            or h.get('is_paw', 'F').strip() == 'T':
        bad.append('not norm-conserving')
    if h.get('has_so', 'F').strip() == 'T' or h.get('relativistic', '').strip() == 'full':
        bad.append('fully relativistic (spin-orbit)')
    if upf.core_correction == 'T':
        bad.append('nonlinear core correction')
    if upf.functional.upper() != 'PBE':
        bad.append('functional %r (only PBE)' % upf.functional)
    if not upf.linear_mesh():
        bad.append('mesh is not linear from r = 0')
    if bad:
        raise ValueError('%s: not supported: %s' % (upf.path, ', '.join(bad)))
