# Supported claims

Scores are Pearson *r* unless noted. Chance is near zero. All photographs
and EEG are THINGS-EEG2, subject `sub-01`. The 200 test photographs come
from 200 concepts that do not appear in training. PCA, scalers, and ridge
readouts are fit on training photographs only.

The files in `results/published/` are the compact summaries behind these
numbers. They contain no photographs, EEG traces, or spike dumps.

## What the experiments support

| Claim | Score | Source |
| --- | --- | --- |
| DINOv2 64-d features predict held-out EEG | window mean *r* = 0.344; shuffled *r* = −0.025 | `experiment0_summary.json` |
| Untaught class-token Poisson dish loses the EEG code | dish *r* = 0.009; no-dish *r* = 0.360 | `milestone2_summary.json` |
| Teaching that dish with EEG or DINOv3 did not help | taught EEG *r* ≤ 0.016 | `milestone3_summary.json` |
| Clean 8×8 DINOv3 pulses recover their own 64-d code | *r* = 0.346 equal-weighted; 0.837 variance-weighted | `pulse_component_audit.json` |
| Amplitude code, untaught dish, 5 wirings × 3 noise seeds | mean *r* = 0.272; min *r* = 0.260; all above 0.173 | `noise_audit_summary.json` |
| Two-layer dish adapter beats PCA on the official test set | PCA 0.272; dish adapter 0.332; no-dish adapter 0.338 | `adapter_stage3_summary.json` |
| Same spikes, EEG never used in adapter training | PCA 0.325; dish adapter 0.353 | `adapter_stage3_summary.json` |
| Adapter gain is not wiring-specific | dish adapter did not beat the no-dish adapter | `adapter_stage3_summary.json` |
| Picture information crosses the sheet only with recurrence | right quarter 0.156 normal; ≈ 0.000 with connections cut | `side_carry_summary.json` |
| DINOv3 keeps more EEG through the dish than a repaired VAE | no-dish / dish: DINOv3 0.490 / 0.325; VAE 0.175 / 0.077 | `vae_repair_score_summary.json` |

The clean-pulse score of 0.346 is an equal-weighted mean over 64 PCA
targets. The first few components are recovered almost perfectly; later
components are weak. A variance-weighted mean is 0.837.

## What the experiments do not support

- The dish has **not** been taught. Synaptic updates with the tested
  surrogate-gradient rules did not produce a reliable held-out gain.
- The dish **carries** a picture; it did not compress one usefully.
  At *k* = 32 the connected dish lost to PCA and to a random projection
  (`compress_summary.json`).
- Far-side carry at 0.156 missed the pre-set 0.173 mark.
- Category accuracy in `vae_repair_score_summary.json` is ordinary
  accuracy. Chance is not zero. Later no-dish **balanced** accuracy, where
  chance is 10%, was DINOv3 0.360, VAE 0.206, pixel PCA 0.211
  (`balanced_and_match.json`).
- These are simulation results on one Izhikevich sheet. They are not
  measurements from living neurons.

## How to reproduce a published number

After setup and data download:

```bash
source .venv/bin/activate
python scripts/run_adapter_stage3.py --config configs/adapter.yaml
```

Full multi-wiring runs are intended for a Modal A10. See the README.
