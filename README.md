# Reproducibility Archive (v2): Divergence-Commuting Local Extensions and Ghost-Free Mixed Stabilization

> **Verified v2.0.0 Archive:** Zenodo DOI [`10.5281/zenodo.25174136`](https://doi.org/10.5281/zenodo.25174136) (Concept DOI [`10.5281/zenodo.25133238`](https://doi.org/10.5281/zenodo.25133238), updated 2026-12-13).


Standalone solver, benchmark, and symbolic verification bundle for:

> G. H. da Silva and A. Lenzi, *Divergence-Commuting Local Extensions and Ghost-Free Mixed Stabilization for Branched Immersed Isogeometric Analysis*.

## Quick Verification

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
python3 audit_arma/verify_manuscript_sympy.py
python3 scripts/verify_commuting_sympy.py
python3 scripts/bench1_local_right_inverse.py
```

## Directory Layout

- `sim/`: Vendored core branched cell-component graph poset and D-THB complex modules (no external repo dependencies).
- `scripts/`: Unified commuting DAG right-inverse (`commuting_core.py`, `commuting_local_utils.py`), mixed D-N, thin-film QR, pocket/D-THB, and $p=1$ lifted weak-gradient solvers and benchmarks (`bench1`--`bench7`).
- `audit_arma/verify_manuscript_sympy.py`: Symbolic Cox--de Boor incidence, overlap coercivity, thin-film $192/8/1437$ derivation, $p=1$ cut stencil, and staggered MAC checks.
- `results/`: Recorded benchmark outputs corresponding to Tables 1--3 and Figures 3--7.
