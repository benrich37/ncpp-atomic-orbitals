# ncpp-atomic-orbitals

Computes the pseudo-atomic orbitals (the `PP_CHI` blocks inside `PP_PSWFC`) of a norm-conserving UPF
pseudopotential from the file's own potentials, and writes them into the file. It was written for the SG15 ONCV
library, and has been validated on it.

## Why this exists

Pseudo-atomic orbitals do not enter a converged total energy, but plane-wave codes use them as a basis: JDFTx,
for example, builds its LCAO starting guess from them, projects bands onto them, and uses them as DFT+U
projectors. Missing or wrong orbitals therefore break orbital projections and DFT+U, and they spoil the starting
guess, which can steer the SCF into a different state.

- **The SG15 library as distributed upstream has no orbitals.** Every UPF file in the quantum-simulation.org
  tarballs (86 files in the 2015-10-07 release, 219 in the 2020-02-06 release) has `number_of_wfc="0"` and an
  empty `PP_PSWFC`.
- **The SG15 copies distributed with JDFTx have orbitals**, generated with a patched ONCVPSP 2.1.1 from the SG15
  input files.
- **ONCVPSP 2.1.1's pseudo-atom test (`psatom`) fails for 21 of the 86 SG15 inputs.** Upstream's own generation
  logs record it (`psatom: lschvkbb convergence error`, `run_config: ERROR for fully non-local PS atom`). 20 of
  those inputs are files JDFTx ships (19 at version 1.0, plus `Sb_ONCV_PBE-1.1`; the 21st, `Hf_ONCV_PBE-1.1`, is
  not shipped), and these 20 files are exactly the ones with wrong orbitals:
  - 41 of their 72 orbitals have norms far from 1 (from 9e-28 to 2.3), which is what JDFTx's normalization
    warning reports;
  - the other 31 are normalized, but they are not eigenstates of the file's own Hamiltonian (overlap with the
    true orbital 0.884 to 0.99996).

  The potentials are not affected: an ONCVPSP 2.1.1 with `psatom` corrected writes bit-identical potentials.
- **This tool computes the orbitals without ONCVPSP.** It solves the self-consistent pseudo-atom with the file's
  `PP_LOCAL`, `PP_BETA` and `PP_DIJ` on the file's own radial mesh, and writes the eigenstates as `PP_CHI`. It can
  add orbitals to a file that has none (the upstream SG15 files) or replace the orbitals of a file that has them.

## Validation

A run of this package on all 83 SG15 files distributed with JDFTx (69 at version 1.0, 14 at 1.1) gives:

- **It reproduces the good orbitals.** In the 63 files whose orbitals are fine (50 at version 1.0, 13 at 1.1),
  all 184 orbitals are reproduced with |⟨χ_new|χ_file⟩| ≥ 0.99999996. The eigenvalues agree with the files'
  `pseudo_energy` to 1.7e-5 Ha, except Pt 5d (1.9e-4 Ha). That offset is the file's: Pt's own shipped 5d orbital
  has the new eigenvalue, not `pseudo_energy`, in the file's Hamiltonian. The SCF total energy matches the
  header's `total_psenergy` to 1.8e-5 Ha.
- **The density agrees with `PP_RHOATOM`**, ONCVPSP's own valence density: the new Σ f·χ² matches it to 2.7e-5
  electrons in those 63 files (∫|Δn| on the file's mesh). Applied to a file's own orbitals, this check does not
  depend on any solver: in the 63 good files Σ f·χ_file² matches `PP_RHOATOM` to 4.9e-6 electrons, and in the 20
  affected files it misses by 0.94 to 23.8 electrons. With the new orbitals those 20 match to 1.7e-5.
- **It agrees with ONCVPSP itself once ONCVPSP is fixed.** ONCVPSP 2.1.1 with its `psatom` test corrected gives
  the same orbitals for the 20 affected files and three control files (overlap 1.000000000, eigenvalues within
  2.1e-6 Ha). The remaining differences are those between ONCVPSP's logarithmic mesh and the UPF's linear mesh.
- There are no ghost states in any of the 83 files, and every SCF density integrates to `z_valence`.

The test suite checks the same things on two upstream SG15 files (see Tests).

## Scope

- Norm-conserving potentials, solved non-relativistically, spin-unpolarized and spherical. This is the right
  equation for scalar-relativistic and non-relativistic norm-conserving files (the relativistic effects are in the
  potentials). **Not for fully relativistic (spin-orbit) files**: they are refused.
- PBE only (libxc `gga_x_pbe` + `gga_c_pbe`), no nonlinear core correction, and a linear radial mesh starting at
  r = 0, as ONCVPSP writes it. Files outside this are refused.
- The orbitals are those of the states in the file's `PP_CHI` blocks or, for a file without orbitals, the valence
  states of the reference configuration in the embedded ONCVPSP input (`PP_INPUTFILE`). These are occupied states
  only, as ONCVPSP writes them.
- The writer expects the text layout ONCVPSP writes (for example an empty `PP_PSWFC` written as two lines).

## Method

1. **Read the file.** `PP_R`/`PP_RAB` linear (r_i = i·dr), `PP_LOCAL` in Ry, `PP_BETA` holds r·β, `PP_DIJ` in Ry,
   `PP_CHI` holds r·R(r), `pseudo_energy` in Ry.
2. **Grid.** The file's mesh, extended at the same spacing to 40 bohr with V_loc = −Z/r and β = 0.
3. **Self-consistent radial Kohn-Sham equation** with the occupations of the states above:
   H_l = −½ d²/dr² + l(l+1)/2r² + V_loc + V_H + V_xc + Σ_ij |β_i⟩D_ij⟨β_j|.
   - 8th-order central finite differences on u(r_k), k ≥ 1, with u(0) = 0, ghost points by parity
     u(−r) = (−1)^(l+1)·u(r), and a hard wall at 40 bohr. The matrix is symmetric.
   - V_H from an 8th-order finite-difference Poisson solve for r·V_H.
   - V_xc is PBE from libxc in radial form, v = vrho − r⁻² d/dr(r²·2·vsigma·ρ′), set to 0 where
     ρ < 1e-10 bohr⁻³.
   - Eigenstates by sparse shift-invert. Within each l, the n-th state by energy is the n-th eigenstate. The shift
     comes from `pseudo_energy`, or, for a file without orbitals, from a dense diagonalization of the starting
     Hamiltonian.
   - The SCF starts from `PP_RHOATOM`, uses Pulay mixing on n(r), and stops at |Δn| < 1e-10 e and
     |Δε| < 1e-11 Ha.
4. **Ghost check.** Dense diagonalization of the final Hamiltonian for l = 0 … l_max+1. Every eigenvalue below the
   highest valence eigenvalue must be one of the states, or the unoccupied reference state of that l's projectors
   (the `ep` of `PP_INPUTFILE`).
5. **Sign and norm.** χ > 0 at its innermost lobe. χ is normalized on the 40-bohr grid and then cut to the written
   grid.
6. **Write.** Only the `PP_CHI` data change (and, when orbitals are added, `number_of_wfc`); all other bytes are
   kept. If an orbital has more than 1e-6 of its norm beyond the file's last mesh point, the mesh is extended at the
   same spacing to 30 bohr: the original text of every array is kept and the new points are appended
   (`PP_LOCAL` = −2Z/r Ry, `PP_BETA` = 0), `PP_RHOATOM` is rewritten from the SCF density, and `mesh_size` and the
   `size` attributes are updated. When orbitals are replaced, their attributes (`pseudo_energy` included) are kept;
   when they are added, `pseudo_energy` is the new eigenvalue. A note at the end of `PP_INFO` says what changed,
   when, and the sha256 of the original file. The writer re-reads its output and checks that every changed line is
   in an allowed place, that the arrays are unchanged on the original points, and that every orbital has norm
   Σχ²·rab = 1 within 1e-6.

## Install

The solver needs libxc's Python bindings, `pylibxc`, which is not on PyPI. Install it from conda-forge:

```sh
conda create -n ncpp-ao -c conda-forge python=3.12 numpy scipy pylibxc pytest
conda activate ncpp-ao
pip install .
```

Without `pylibxc`, the reader, writer, `survey` and `check-rhoatom` still work; `solve` does not.

## Usage

```sh
ncpp-atomic-orbitals survey Fe_ONCV_PBE-1.0.upf                   # header facts and PP_CHI norms (TSV)
ncpp-atomic-orbitals solve Fe_ONCV_PBE-1.0.upf -o solved/         # -> solved/Fe_ONCV_PBE-1.0.json, _orbitals.npz
ncpp-atomic-orbitals write Fe_ONCV_PBE-1.0.upf solved/ new/Fe_ONCV_PBE-1.0.upf
ncpp-atomic-orbitals check-rhoatom Fe_ONCV_PBE-1.0.upf -d solved/ # PP_RHOATOM vs new density and file orbitals
```

`solve` prints one line per file (SCF iterations, ∫n − Z, ghosts, number of norm-failing file orbitals, the new
eigenvalues). The JSON holds everything per orbital: eigenvalue, the file's norm, the overlap with the file's
orbital (`cos`), its Rayleigh quotient in the new Hamiltonian, the tail beyond the file's mesh, and the pass/fail
flags. `write` prints the new norms and the number of changed lines outside the allowed places (0, or it exits
with status 1).

From Python:

```python
from ncpp_atomic_orbitals.solve import solve
from ncpp_atomic_orbitals.write import write

summary, orbitals = solve('Fe_ONCV_PBE-1.0.upf')
report = write('Fe_ONCV_PBE-1.0.upf', 'Fe_new.upf', summary, orbitals)
```

`total_psenergy` is reported as written in the file. The upstream SG15 files hold it in Ha, the JDFTx copies in Ry
(twice the upstream value in all 69 version-1.0 files).

## Tests

```sh
python -m pytest
```

The tests use two unmodified upstream SG15 files, `Li_ONCV_PBE-1.2.upf` and `O_ONCV_PBE-1.2.upf`, which have no
orbitals (credits in `tests/data/README.md`). They take about 15 s.

- `test_upf.py`: the reader (values, block spans), and the refusal of truncated blocks and unsupported files.
- `test_write.py`: writer round trips with synthetic orbitals: insert into an empty `PP_PSWFC` with mesh
  extension, then replace; original text and arrays kept; the line-diff check catches a stray change.
- `test_solve.py` (skipped without `pylibxc`): against references from ONCVPSP, not from this solver: the lowest
  eigenvalue of each l against the all-electron `ep` of the embedded input (1e-4 Ha), the total energy against
  `total_psenergy` (1e-4 Ha), and the density against `PP_RHOATOM` (1e-4 e). Also orthonormality and node counts,
  no ghosts, eigenvalues equal to those of the research scripts this package was made from (1e-9 Ha), and the
  command line end to end: solve, write, solve the written file again (it reproduces its own orbitals).

## Credits

- SG15: M. Schlipf and F. Gygi, Comput. Phys. Commun. 196, 36 (2015), https://doi.org/10.1016/j.cpc.2015.05.011 ;
  files from http://www.quantum-simulation.org/potentials/sg15_oncv/ under CC BY-SA 4.0. Files written by this
  tool from SG15 files are adaptations of them and stay under CC BY-SA 4.0.
- ONCVPSP: D. R. Hamann, Phys. Rev. B 88, 085117 (2013).
- libxc: S. Lehtola, C. Steigemann, M. J. T. Oliveira and M. A. L. Marques, SoftwareX 7, 1 (2018).

## Licence

TODO: licence. No licence has been chosen for the code yet, because the copyright holder is not confirmed. Until
then, no licence is granted. The test fixtures in `tests/data/` are CC BY-SA 4.0 (see there).
