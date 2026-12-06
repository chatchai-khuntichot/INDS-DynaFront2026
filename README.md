# INDS: Certifiable Contraction Dynamics (Reproducibility Package)

Code and scripts for the paper **"Certifiable Contraction Dynamics: Lyapunov-Stable Neural ODEs with Wasserstein Sensitivity Bounds"** (Sooweechag Wattanasuphinyakit), DynaFront Workshop (Dynamics at the Frontiers of Optimization, Sampling, and Games) at NeurIPS 2026.

---

## Corrections to the workshop paper

After the camera-ready deadline I found errors in my own benchmark script and in the description of the audit. The workshop PDF and this repository differ on the points below. **The numbers in this README and produced by the scripts in this repository are the corrected ones.**

| Quantity | In the workshop PDF | Corrected |
|---|---|---|
| INDS Pre-Auditor CVR (CGM OOD) | 6.69 ± 2.30 % | **5.79 ± 2.41 %** |
| NODE / PINNs / NODE + Spectral Norm CVR | 98.02 / 98.79 / 98.33 % | 97.98 ± 1.00 / 98.81 ± 0.74 / 98.58 ± 1.41 % |
| Relative CVR reduction vs. NODE | approx. 93 %, nearly 15-fold | approx. 94 %, roughly 17-fold |
| INDS κ(P), five-seed mean | 1.418 (a single model) | **1.498 ± 0.069** |
| Ablation, w/o Stability CVR | 98.50 % (no std) | 98.50 ± 0.88 % |
| Ablation, w/o Invariance CVR | not reported | 5.14 ± 2.07 % |

What went wrong:

1. The original script looked for the trained metric `P` on the top-level model object. It lives on `model.auditor`, so the check failed silently and every CVR was evaluated against the identity matrix.
2. The condition number in Table 1(b) was not computed by the five-seed script.
3. Appendix G of the workshop PDF says that CVR is evaluated on pairwise displacements `r = z1 - z2` under one common `P`. The code evaluated `V(z) = zᵀPz` on **single latent states**, and the baselines (which have no trained `P`) were audited with the identity matrix.

What the audit means:

- The auditor in `models/inds_core.py` projects the **single-state** condition `V̇(z) + αV(z) ≤ 0` with `V(z) = zᵀPz`. The pairwise condition that the theorems assume (Assumption 1) is **assumed, not enforced**.
- The **Post-Auditor CVR of 0.00 %** is a single-state audit of the quantity the projection acts on. It checks the projection; it is not an independent empirical finding.
- Under a **pairwise** audit (OOD windows paired by a fixed random permutation per seed; the pairing is an arbitrary choice), INDS has 11.71 ± 9.61 % violations before and 11.05 ± 9.19 % after the auditor, against 91.86–99.91 % for the baselines.
- `INDS_Common_P_Audit.py` audits all models under one common `P` (the INDS metric trained with the same seed) with both definitions. Auditing the baselines under the identity matrix instead changes their single-state CVR by at most 0.25 percentage points.
- The violation threshold is an absolute tolerance, `V̇ + αV > 1e-4`, with α = 0.5, 10 Euler steps of size 0.1. No zero-tolerance variant was run.
- Table 1(a) (OOD RMSE and Sharpe), the exact Wilcoxon p-value (0.0625, the minimum attainable for N = 5), and the Figure 1 values (κ(P) = 1.418, n = 10,696, C = 47.608, Rₙ = 0.485 for the single trained model shown there) are unchanged.

---

## Directory structure

```text
├── README.md
├── requirements.txt
├── data/
│   ├── README.md                                   # How to obtain the OhioT1DM files
│   └── XAUUSD_H1_202305282200_202605280000.csv     # XAUUSD hourly close prices
├── models/
│   ├── __init__.py
│   ├── base_networks.py                            # Baseline Neural ODE & PatchTST
│   └── inds_core.py                                # INDS & DifferentiablePhysicsAuditor
├── cgm_pipeline.py                                 # CGM environment router
├── finance_pipeline.py                             # XAUUSD environment router
├── INDS_Verified_Benchmark_fixed.py                # Five-seed benchmark, Wilcoxon test, ablation
├── INDS_Common_P_Audit.py                          # Common-metric CVR audit (Appendix G)
├── inds_learnedP_retrain.py                        # Warm-up training for the learnable P
├── extract_panel3_values.py                        # Rademacher bound evaluator (Figure 1)
└── docs/                                           # Poster
```

**Not included in this repository**

- `data/559-ws-training.xml` and `data/559-ws-testing.xml` (OhioT1DM, Patient 559). The data use agreement does not allow redistribution; see `data/README.md` for how to request them.
- `weights/` (`INDS_best_weights.pt`, `INDS_learnedP_final.pt`). These are needed only for Step 3 and Step 4 below. Steps 1 and 2 train every model from scratch for each seed and do not need them.

---

## Environment setup

Python 3.11 is recommended.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## How to reproduce

Run every script from the repository root, with the OhioT1DM XML files in `data/`.

**Step 1. Main benchmark** (Table 1, ablation, Wilcoxon test; seeds 42–46)

```bash
python INDS_Verified_Benchmark_fixed.py
```

Prints OOD RMSE, directional Sharpe, Pre/Post-Auditor CVR, κ(P) and the ablation. The CVR it prints for the baselines is the single-state audit with the identity metric; the common-metric values are in Step 2. It also writes `trajectory_contraction.pdf` and `lyapunov_decay.pdf` when the pre-trained weights are available.

**Step 2. Common-metric CVR audit** (Appendix G, the numbers behind the corrected Table 1(b) and the pairwise table)

```bash
python INDS_Common_P_Audit.py
```

Audits NODE, PINNs, NODE + Spectral Norm and INDS under the INDS metric `P` of the same seed, with both the single-state and the pairwise definition, and with the identity metric for comparison. It ends with a check against the values printed by Step 1. Output: console tables and `common_P_audit_results.json`.

**Step 3. Rademacher bound** (Figure 1, panel R; needs `weights/`)

```bash
python extract_panel3_values.py
```

Output: `alpha_rademacher.pdf` and `panel3_metadata.json` (κ(P), n, C, T and Rₙ at α = 0.5 for the single trained model).

**Step 4. Retrain the learnable metric `P`** (optional; needs `weights/INDS_best_weights.pt`)

```bash
python inds_learnedP_retrain.py
```

Starts from `weights/INDS_best_weights.pt` (it is not training from scratch), runs the two-phase warm-up, and writes `weights/INDS_learnedP_final.pt`, `learnedP_curves.pdf`, `alpha_rademacher_learnedP.pdf` and `panel3_metadata_learnedP.json`.

---

## Notes on the ablation

The w/o Stability variant is built with `use_stability=False`, so the auditor is never called during training and its Cholesky parameters keep their initial value (`P = I`). Its CVR in the ablation table is therefore measured under the identity metric, not under a learned one.

---

## Citation

```bibtex
@inproceedings{wattanasuphinyakit2026inds,
  title     = {Certifiable Contraction Dynamics: Lyapunov-Stable Neural ODEs with Wasserstein Sensitivity Bounds},
  author    = {Wattanasuphinyakit, Sooweechag},
  booktitle = {NeurIPS 2026 Workshop on Dynamics at the Frontiers of Optimization, Sampling, and Games (DynaFront)},
  year      = {2026}
}
```
